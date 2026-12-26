// ============================================================================
// emit_cursor_indep_rewrites.cpp -- Pass 2 of the JIT byte-emit prelude.
// ============================================================================
//
// Substitutions that don't change instruction count or block structure :
//   MOV_RI rd, 0   ->  XOR_RR rd, rd, rd     (3 bytes vs 7, when flags dead)
//   SUB_RI rd, 1   ->  DEC_R  rd             (3 bytes vs 4, when CF dead)
//   ADD_RI rd, 1   ->  INC_R  rd             (3 bytes vs 4, when CF dead)
//
// All flag-deadness gated. Each rewrite that's safe by the flag analysis
// MIGHT still be skipped if a downstream consumer reads the specific flag
// the rewrite would clobber differently from the original (XOR sets flags
// MOV doesn't ; DEC sets ZF/SF/OF/PF but NOT CF unlike SUB).
//
// Runs after emitLowerRuntimeOps so the rewrites can also fire on
// instructions the lowerings produced (e.g., a MOV_RI 0 inside a lowered
// DROP body). Runs before emit2AddrConvert because the rewrites produce
// 3-addr ops (XOR_RR rd, rd, rd) that 2-addr conversion must collapse.

#include <inphorm/instr_table.h>   // rflag::ALL
#include <inphorm/ir_ops.h>
#include <inphorm/operand_constraints.h>   // implicitDefs
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <transphorm/fixup.h>                     // fixupTargetOf: a MOV_RI that is an address
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>              // renderInstr (A.3 decline trace)
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>   // flagsDeadAfter
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/emit_passes.h>

#include <cstdint>
#include <cstdlib>
#include <unordered_set>
#include <vector>

// Debug-trace gates read ONCE -- std::getenv takes a CRT lock + scans the env
// block on every call; inline in the per-instruction rewrite loop it was pure
// overhead (same anti-pattern fixed in jit_emitter_self.cpp / emit_jcc_shorten).
// Lazily read on first use (post-FlagRegistry::init) then memoized -- a flag can't
// be read at static-init time. Still read once, not per-instruction.
static bool cirTraceRewrite()     { static const bool v = kTraceRewrite.asBool();     return v; }
static bool cirEmitRewriteTrace() { static const bool v = kEmitRewriteTrace.asBool(); return v; }

namespace {

// ============================================================================
// EFLAGS classification helpers.
// ============================================================================
//
// EFLAGS-readers, -clobberers, and a single CF-specific helper. The
// flag-deadness scan enumerates known CLOBBERERS ; anything else (MOV /
// LEA / PUSH / POP / FP moves like MOVQ_XR / MOVSD_RR / SIMD ops / etc.)
// is treated CONSERVATIVELY as flag-preserving and the scan continues
// past it.
//
// Conservative-default rationale : a false negative (treating a real
// clobberer as preserving) only causes us to skip a valid rewrite ; a
// false positive (treating a preserver as a clobberer) would let us
// rewrite when flags are still live, breaking correctness. The inverse
// policy (enumerating transparent ops) fails open: one missing entry, such
// as MOVQ_XR, lets the rewrite fire across a still-live TEST_RR / X86_JE
// flag chain.

// EFLAGS dead after instruction `at` within the same block (a flag
// clobberer comes before any flag reader). Block-end with no
// intervening clobberer returns false (conservative : flags may be
// live across the back-edge / fall-through). Used by A.0 (MOV_RI 0
// -> XOR self) which clobbers EFLAGS where MOV didn't.
enum class CfDeadness : uint8_t { UnresolvedRanOff, ResolvedDead, ResolvedLiveCf };

CfDeadness scanCfDead(const InstrVec& ins, size_t startIdx, const Function& fn) {
    for (size_t j = startIdx; j < ins.size(); ++j) {
        if (InstrAccess::readsFlag(ins[j], fn, rflag::ALL)) {
            // A reader that consumes CF specifically keeps CF live ; a
            // ZF/SF-only reader (signed Jcc/SETcc) does not.
            if (InstrAccess::readsFlag(ins[j], fn, rflag::CF)) return CfDeadness::ResolvedLiveCf;
            continue;
        }
        if (InstrAccess::writesFlag(ins[j], fn, rflag::ALL)) return CfDeadness::ResolvedDead;
    }
    return CfDeadness::UnresolvedRanOff;
}

// CF dead at the post-DROP/INC point. Multi-block forward worklist
// (iterative, not recursive ; visited set + 12-block bound for irreducible
// CFGs). The common loop-counter pattern lives across 3-4 blocks
// (advance.sub -> latch.jne -> body.xor), so the in-block scan alone
// misses it.
bool cfDeadAfter(const InstrVec& ins,
                 size_t at,
                 CFGBlock* startBlock,
                 const Function& fn) {
    constexpr size_t kMaxBlocks = 12;
    CfDeadness r = scanCfDead(ins, at + 1, fn);
    if (r == CfDeadness::ResolvedDead) return true;
    if (r == CfDeadness::ResolvedLiveCf) return false;
    if (!startBlock) return false;
    std::unordered_set<CFGBlock*> visited;
    std::vector<CFGBlock*> work;
    visited.insert(startBlock);
    for (CFGBlock* s : startBlock->successors) {
        if (s && !visited.count(s)) { visited.insert(s); work.push_back(s); }
    }
    while (!work.empty()) {
        if (visited.size() > kMaxBlocks) return false;
        CFGBlock* cur = work.back();
        work.pop_back();
        if (!cur->irBlock) return false;
        CfDeadness rc = scanCfDead(cur->irBlock->instructions, 0, fn);
        if (rc == CfDeadness::ResolvedLiveCf) return false;
        if (rc == CfDeadness::ResolvedDead) continue;
        if (cur->successors.empty()) return false;
        for (CFGBlock* s : cur->successors) {
            if (s && !visited.count(s)) {
                visited.insert(s);
                work.push_back(s);
            }
        }
    }
    return true;
}

// ============================================================================
// Subpass A.0 : MOV_RI rd, 0 -> XOR_RR rd, rd, rd.
//
// 7-byte mov-imm form (REX.W + C7 /0 + imm32) becomes 3-byte xor-self
// (REX.W + 31 + ModRM). Blocked at IR level by PHORM_VERIFY's
// use-before-def invariant ; running post-VerifyFinalIr sidesteps that.
// emit2AddrConvert folds the 3-addr XOR_RR rd,rd,rd to 2-addr so the
// encoder just sees `xor rd, rd`.
//
// The flags are asked about ACROSS the block's end (flagsDeadAfter): a zero set up in a
// loop preheader has nothing after it in its own block, and the header it falls into
// overwrites them.
// ============================================================================
bool runA0_MovImm0ToXor(CFG& cfg) {
    static const bool disabled = kNoMovXor.asBool();
    if (disabled) return false;
    if (!cfg.function) return false;
    Function& func = *cfg.function;

    size_t rewritten = 0;
    for (auto& cfgBlk : cfg.blocks) {
        if (!cfgBlk || !cfgBlk->irBlock) continue;
        BasicBlock* blk = cfgBlk->irBlock;
        auto& ins = blk->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            Instruction& mov = ins[i];
            if (mov.op != Op::MOV_RI) continue;
            if (mov.imm != 0) continue;
            if (fixupTargetOf(mov)) continue;   // the 0 is an address fixup's placeholder
            if (mov.rd == NO_REG) continue;
            if (static_cast<size_t>(mov.rd.num()) >= x64::NUM_GPRS) continue;
            if (mov.isRdFP()) continue;
            if (!flagsDeadAfter(*cfgBlk, i, func)) continue;

            mov.op = Op::XOR_RR;
            mov.rs1 = mov.rd;
            mov.rs2 = mov.rd;
            mov.imm = 0;
            // Force size=4 : `xor eax, eax` (2 bytes) auto-zero-extends
            // the upper 32 into rax, matching `xor rax, rax` (3 bytes
            // with REX.W). Saves 1 byte per zero-clear, regardless of
            // whether the original MOV_RI had size=4 (int zero) or
            // size=8 (pointer / size_t zero). Same partial-register-
            // stall safety as A.2 : 32-bit writes fully define
            // the register.
            mov.size = 4;
            ++rewritten;
            if (cirTraceRewrite()) {
                std::fprintf(stderr, "A0 %s blk=%p i=%zu rd=%d size=%d\n",
                    func.name.c_str(), (void*)blk, i, (int)mov.rd.num(), (int)mov.size);
            }
        }
    }
    if (rewritten && cirEmitRewriteTrace()) {
        std::fprintf(stderr,
            "[CursorIndepRewrites] %s : A.0 rewrote %zu mov-imm-0 -> xor-self\n",
            func.name.c_str(), rewritten);
    }
    return rewritten > 0;
}

// ============================================================================
// Subpass A.1 : SUB_RI rd, 1 -> DEC_R rd ; ADD_RI rd, 1 -> INC_R rd.
//
// Saves 1-2 bytes per counter step. dec/inc set ZF/SF/OF/PF identically
// to sub/add but NOT CF, so only safe when no downstream CF reader.
// Dominant target : loop counters `sub rax, 1 ; jne loop` -> `dec rax ;
// jne loop`. JNE reads ZF, not CF -- safe.
// ============================================================================
bool runA1_SubAddToDecInc(CFG& cfg) {
    static const bool disabled = kNoDecInc.asBool();
    if (disabled) return false;
    Function* fn = cfg.function;
    if (!fn) return false;

    size_t rewritten = 0;
    for (auto& cfgBlk : cfg.blocks) {
        if (!cfgBlk || !cfgBlk->irBlock) continue;
        auto& ins = cfgBlk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            Instruction& alu = ins[i];
            const bool isSub = (alu.op == Op::SUB_RI);
            const bool isAdd = (alu.op == Op::ADD_RI);
            if (!isSub && !isAdd) continue;
            if (alu.imm != 1) continue;
            if (alu.rd == NO_REG) continue;
            if (static_cast<size_t>(alu.rd.num()) >= x64::NUM_GPRS) continue;
            if (alu.isRdFP()) continue;
            // dec/inc are 2-operand ; reject 3-addr (rd != rs1) form.
            if (alu.rs1 != NO_REG && alu.rs1 != alu.rd) continue;
            if (!cfDeadAfter(ins, i, cfgBlk.get(), *fn)) continue;

            alu.op  = isSub ? Op::DEC_R : Op::INC_R;
            alu.rs1 = alu.rd;
            alu.imm = 0;
            ++rewritten;
        }
    }
    if (rewritten && cirEmitRewriteTrace()) {
        std::fprintf(stderr,
            "[CursorIndepRewrites] %s : A.1 rewrote %zu sub/add-1 -> dec/inc\n",
            fn->name.c_str(), rewritten);
    }
    return rewritten > 0;
}

// ============================================================================
// Subpass A.3 : <op>SD/SS_RM_MEM with rd != rs1 -> V<op>SD/SS_RM_MEM (3-op VEX).
//
// After coalescing, a scalar SSE arith with a memory source
//   <op>SD_RM_MEM rd, rs1, [rs2 + rs3*sc + disp]
// is either 2-op-happy (rd == rs1 : just `<op>sd rd, [mem]` at emit) or
// requires a MOVAPD prefix (rd != rs1 : normalize_sse_arith_rm in
// emit_prepare.cpp inserts `movapd rd, rs1` before the arith so the
// destructive `<op>sd rd, [mem]` can fire). That prefix costs 4-5 bytes
// AND, when the loop-invariant source register has to stay live for
// subsequent iterations, adds a scheduling stall.
//
// The VEX 3-op scalar SSE family (VMULSD_RM_MEM et al.) does the same
// arith non-destructively : `vmulsd rd, rs1, [mem]` computes
// `rd = rs1 * mem` without touching rs1. When rd != rs1 in the SSA IR,
// switching to VEX drops the MOVAPD entirely -- the arith is a single
// 3-op instruction that reads rs1, reads mem, writes rd.
//
// Applied unconditionally (no flag dependencies to check) : the arith
// has no flag effects in either form (SSE arith doesn't touch EFLAGS).
// When rd == rs1 already, we leave the legacy form -- it's the same
// size and skips the VEX prefix byte.
//
// Off-switch : PHORM_NO_VEX_SCALAR_3OP=1 (`kNoVexScalar3op`).
// ============================================================================
bool runA3_ScalarSseRmMemToVex(Function& func) {
    static const bool disabled = kNoVexScalar3op.asBool();
    if (disabled) return false;
    size_t rewritten = 0;
    for (auto& blk : func.blocks) {
        if (!blk) continue;
        for (auto& in : blk->instructions) {
            // The load-fused scalar arithmetic (the compares share the kind, and have no twin).
            if (desc(in.op).self_emit_kind != SelfEmitKind::SSE_RM_MEM) continue;
            const Op vex = vexTwinOf(in.op);
            if (vex == in.op) continue;
            // Only rewrite when rd != rs1 (the case where the 2-addr
            // convert would otherwise insert a MOVAPD prefix). When
            // they're equal, the legacy 2-op form is smaller ; leave it.
            //
            // Report the DECLINES too, not just the rewrites: a pass that
            // reports "rewrote N" and nothing else cannot answer "why did this
            // op keep its MOVAPD", and the two decline reasons are completely
            // different problems -- rs1 already erased (something ran first) vs
            // rd == rs1 (the copy is upstream, not from the 2-addr convert).
            if (in.rs1 == NO_REG || in.rs1 == in.rd) {
                if (cirEmitRewriteTrace()) {
                    std::fprintf(stderr,
                        "[CursorIndepRewrites] %s : A.3 decline %s rd=%d rs1=%d (%s)\n",
                        func.name.c_str(), renderInstr(in).c_str(),
                        (int)in.rd.num(), (int)in.rs1.num(),
                        in.rs1 == NO_REG ? "rs1 already NO_REG" : "rd == rs1");
                }
                continue;
            }
            in.op = vex;
            ++rewritten;
        }
    }
    if (rewritten && cirEmitRewriteTrace()) {
        std::fprintf(stderr,
            "[CursorIndepRewrites] %s : A.3 rewrote %zu scalar SSE RM_MEM -> VEX 3-op\n",
            func.name.c_str(), rewritten);
    }
    return rewritten > 0;
}

} // namespace

// ============================================================================
// Subpass A.2 : Drop REX.W on `MOV_RI rd, imm` when imm fits in u32.
//
// Current encoding for `mov rax, 42` (size=8) is 7 bytes via the imm32sx
// variant : REX.W + C7 /0 + imm32sx. When the immediate fits in unsigned
// 32-bit (0 <= imm <= 0xFFFFFFFF), the 32-bit form `mov eax, 42` is 5
// bytes : B8+r + imm32, and x86-64's automatic zero-extension writes
// the upper 32 bits to 0 -- SAME final rax value as the 64-bit form
// (which also puts 42 in a zero-extended upper 32). Savings : 2 bytes
// per small positive constant.
//
// Partial-register-stall safety : the 32-bit MOV form FULLY DEFINES the
// register (auto-zero-extends the upper 32), so it does not induce the
// partial-register merge stall class. That class fires on 8-bit or 16-bit
// writes (`mov al, ...` / `mov ax, ...`) followed by full-register reads,
// because 8/16-bit writes DON'T zero-extend. Our rewrite goes from
// 64-bit (size=8) to 32-bit (size=4), never smaller -- always safe.
//
// Skipped :
//   - Negative imm : 32-bit form would zero-extend, dropping the sign
//     bits. `mov eax, -1` gives rax = 0x00000000FFFFFFFF, not
//     0xFFFFFFFFFFFFFFFF -- different value. Keep the 64-bit form.
//   - imm > 0xFFFFFFFF : doesn't fit in the 32-bit encoding at all.
//     Encoder falls back to the 10-byte B8+r imm64 form ; that's the
//     only option.
//   - FP destinations : MOV_RI is a GPR instruction ; xmm regs use MOVQ_XR
//     from a GPR imm chain.
//   - size != 8 : already narrow ; rewriting does nothing.
// ============================================================================
bool runA2_MovImmDropRexW(Function& func) {
    size_t rewritten = 0;
    for (auto& blk : func.blocks) {
        if (!blk) continue;
        auto& ins = blk->instructions;
        for (auto& mov : ins) {
            if (mov.op != Op::MOV_RI) continue;
            if (mov.size != 8) continue;
            if (mov.rd == NO_REG) continue;
            if (mov.isRdFP()) continue;
            if (fixupTargetOf(mov)) continue;   // an address: its field is a full imm64
            // imm is int64 ; require [0, 0xFFFFFFFF] for the zero-extend
            // rewrite to be value-preserving.
            const int64_t imm = mov.imm;
            if (imm < 0 || imm > 0xFFFFFFFFLL) continue;
            mov.size = 4;
            ++rewritten;
            if (cirTraceRewrite()) {
                std::fprintf(stderr, "A2 %s rd=%d imm=%lld -> size=4\n",
                    func.name.c_str(), (int)mov.rd.num(), (long long)imm);
            }
        }
    }
    if (rewritten && cirEmitRewriteTrace()) {
        std::fprintf(stderr,
            "[CursorIndepRewrites] %s : A.2 dropped REX.W on %zu MOV_RI\n",
            func.name.c_str(), rewritten);
    }
    return rewritten > 0;
}

// ============================================================================
// Subpass A.4 : `cmp ; setcc r8 ; movzx r, r8`  ->  `xor r, r ; cmp ; setcc r8`.
//
// A SETcc writes one byte, so its 0 / 1 is widened by a MOVZX on the same register, which
// executes (a same-register MOVZX is never eliminated at rename). Zeroing the register
// AHEAD of the instruction that sets the flags costs nothing to execute (`xor r, r` is
// dropped at rename) and leaves the bare `setcc r8`: what gcc and clang emit. Measured on
// a count-if loop, four elements a trip (scripts/repro/review/setcc_probe.phorm, laptop
// CPU 2): 2,127 us against 1,711, the MOVZX form 24% slower.
//
// The zero has to be in place before the flags are, since XOR writes them. So the register
// must be free from the flag setter down to the SETcc: nothing in between, the setter
// included, reads or writes it (a compare whose operand the allocator then reused for the
// result keeps the MOVZX). The setter itself writes every flag, reads none and defines no
// register: a compare or a test. An arithmetic setter is left alone because the two-address
// pass after this one may expand it around a scratch register chosen without liveness.
//
// This one INSERTS an instruction, unlike the rest of the pass; nothing here keeps an
// instruction index across it, and the bytes do not grow (an XOR is two or three, the
// MOVZX it replaces four).
// ============================================================================
Flag kSetccPrezero{"setcc-prezero", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "zero a setcc's register ahead of its compare instead of widening the byte after it"};

// Why a SETcc keeps its MOVZX, and the words for each.
enum class SetccKept : uint8_t { OtherBlock, CallOrAsm, RegisterBusy, PartialFlags, SetterReadsFlags, SetterWrites, Count };
static const char* const kSetccKeptWhy[static_cast<size_t>(SetccKept::Count)] = {
    "its flags are set in another block",
    "a call or an #asm block lies between",
    "its register is read or written between the flags and it",
    "the flag setter leaves some flags",
    "the flag setter reads flags",
    "the flag setter also writes a register",
};

static bool runA4_SetccIntoZero(Function& func) {
    static const bool on = kSetccPrezero.asBool();
    if (!on) return false;
    size_t rewritten = 0;
    size_t kept[static_cast<size_t>(SetccKept::Count)] = {};
    VRegList scratch;
    for (auto& blk : func.blocks) {
        if (!blk) continue;
        auto& ins = blk->instructions;
        for (size_t s = 0; s < ins.size(); ++s) {
            if (desc(ins[s].op).self_emit_kind != SelfEmitKind::SETCC_ZEXT) continue;
            const VReg rd = ins[s].rd;
            if (rd == NO_REG || static_cast<size_t>(rd.num()) >= x64::NUM_GPRS || ins[s].isRdFP()) continue;
            if (ins[s].hasFlag(FLAG_SETCC_BYTE)) continue;
            // The instruction whose flags it reads: the nearest one above that writes any.
            SetccKept why = SetccKept::OtherBlock;
            size_t f = s;
            bool found = false;
            while (f > 0 && !found) {
                --f;
                const Instruction& w = ins[f];
                if (isCallOp(w.op) || w.op == OpRegistry::CORO_YIELD || w.op == Op::ASM_BLOCK) {
                    why = SetccKept::CallOrAsm;
                    break;
                }
                if (InstrAccess::touchesGprReg(w, rd, scratch)) { why = SetccKept::RegisterBusy; break; }
                const uint16_t defs = InstrAccess::flagDefs(w, func);
                if (!defs) continue;
                if ((defs & rflag::ALL) != rflag::ALL) { why = SetccKept::PartialFlags; break; }
                if (InstrAccess::flagUses(w, func)) { why = SetccKept::SetterReadsFlags; break; }
                if (InstrAccess::getDef(w) != NO_REG || inphorm::implicitDefs(w.core()).fileMask(RegCls::Gpr) != 0) {
                    why = SetccKept::SetterWrites;
                    break;
                }
                found = true;
            }
            if (!found) {
                ++kept[static_cast<size_t>(why)];
                CFG_DEBUG_PRINT("EmitCursorIndepRewrites", "  A.4 %s:%zu `%s` keeps its movzx: %s (at `%s`)\n",
                                blk->label.c_str(), s, renderInstr(ins[s]).c_str(),
                                kSetccKeptWhy[static_cast<size_t>(why)], renderInstr(ins[f]).c_str());
                continue;
            }
            CFG_DEBUG_PRINT("EmitCursorIndepRewrites", "  A.4 %s:%zu `%s`: zeroed ahead of `%s`\n",
                            blk->label.c_str(), s, renderInstr(ins[s]).c_str(), renderInstr(ins[f]).c_str());
            Instruction zero{Op::XOR_RR};
            zero.rd = rd;
            zero.rs1 = rd;
            zero.rs2 = rd;
            zero.size = 4;
            ins[s].setFlag(FLAG_SETCC_BYTE);
            ins.insert(ins.begin() + static_cast<long>(f), zero);
            ++s;   // the SETcc moved down one
            ++rewritten;
        }
    }
    // One line a function, greppable across a whole program: how many, and each reason's count
    // in SetccKept's order.
    size_t keptAll = 0;
    for (size_t n : kept) keptAll += n;
    if ((rewritten || keptAll) && cirEmitRewriteTrace()) {
        std::fprintf(stderr, "[CursorIndepRewrites] %s : A.4 zeroed %zu setcc ahead of the compare, kept %zu movzx"
                             " (other-block %zu, call/asm %zu, register-busy %zu, partial-flags %zu,"
                             " setter-reads-flags %zu, setter-writes %zu)\n",
                     func.name.c_str(), rewritten, keptAll, kept[0], kept[1], kept[2], kept[3], kept[4], kept[5]);
    }
    return rewritten > 0;
}

// ============================================================================
// Subpass A.5 : an ADD / SUB whose flags are read, rd != rs1  ->  MOV rd, rs1 ; op rd, rd, src.
//
// The two-address pass after this one folds such an op into a LEA, which sets no flags: right
// for the value, wrong for a `sub n, 1 ; je`. The fold leaves an op already in place alone, so
// the ones whose flags are read are put in place here, where there is a CFG to follow the flags
// across a block's end. (An ADD_RR with rd == rs2 commutes there and stays an ADD.)
// ============================================================================
static void runA5_KeepFlagSetters(CFG& cfg) {
    const Function& fn = *cfg.function;
    size_t kept = 0;
    for (auto& cfgBlk : cfg.blocks) {
        if (!cfgBlk || !cfgBlk->irBlock) continue;
        auto& ins = cfgBlk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const Op op = ins[i].op;
            if (op != Op::ADD_RI && op != Op::SUB_RI && op != Op::ADD_RR) continue;
            const VReg rd = ins[i].rd, rs1 = ins[i].rs1;
            if (rs1 == NO_REG || rs1 == rd || (op == Op::ADD_RR && ins[i].rs2 == rd)) continue;
            if (flagsDeadAfter(*cfgBlk, i, fn)) continue;
            CFG_DEBUG_PRINT("EmitCursorIndepRewrites", "  A.5 %s:%zu `%s`: its flags are read, no lea\n",
                            cfgBlk->irBlock->label.c_str(), i, renderInstr(ins[i]).c_str());
            ins[i].rs1 = rd;
            Instruction copy = Instr::mov_rr(rd, rs1);
            copy.size = 8;   // the whole register, whatever the op's width
            ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(i), copy);
            ++i;   // the op moved down one
            ++kept;
        }
    }
    if (kept && cirEmitRewriteTrace()) {
        std::fprintf(stderr, "[CursorIndepRewrites] %s : A.5 kept %zu add/sub whose flags are read\n",
                     fn.name.c_str(), kept);
    }
}

void emitCursorIndependentRewrites(Function& func) {
    CFG_DEBUG_FUNC("EmitCursorIndepRewrites", func.name.c_str());
    // A.0, A.1 and A.5 need CFG successors for their cross-block flag lookahead. A fresh CFG:
    // analyses aren't used (only successors are walked), and no rewrite here touches a
    // block or an edge, so it stays the function's shape throughout.
    auto cfg = CFG::build(func);
    runA0_MovImm0ToXor(*cfg);
    runA2_MovImmDropRexW(func);
    // A.3 runs BEFORE emit2AddrConvert so the VEX rewrite prevents the
    // MOVAPD prefix from ever being inserted (normalize_sse_arith_rm's
    // default arm treats VEX 3-op forms as pass-through).
    runA3_ScalarSseRmMemToVex(func);
    // Ahead of A.1, which takes the ops it puts in place.
    runA5_KeepFlagSetters(*cfg);
    runA1_SubAddToDecInc(*cfg);
    // A.4 and A.5 insert; nothing here holds an instruction index across another subpass.
    runA4_SetccIntoZero(func);
}
