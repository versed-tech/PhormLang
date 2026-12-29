#include <transphorm/cfg/analyses/affine_iv.h>

#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>          // isVirtualReg

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>         // cfgPhiArgFrom
#include <transphorm/cfg/cfg_debug.h>          // kUnrollRecognize (via phorm_flags.h)

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


// See the affine_iv.h declaration for why this is shared rather than per-pass.
bool evalConstJcc(Op op, int64_t a, int64_t b, bool& taken) {
    const uint64_t ua = static_cast<uint64_t>(a);
    const uint64_t ub = static_cast<uint64_t>(b);
    switch (op) {
        case Op::X86_JE:  case Op::SETE_R:  taken = (a == b);   return true;
        case Op::X86_JNE: case Op::SETNE_R: taken = (a != b);   return true;
        case Op::X86_JL:  case Op::SETL_R:  taken = (a <  b);   return true;   // signed
        case Op::X86_JLE: case Op::SETLE_R: taken = (a <= b);   return true;
        case Op::X86_JG:  case Op::SETG_R:  taken = (a >  b);   return true;
        case Op::X86_JGE: case Op::SETGE_R: taken = (a >= b);   return true;
        case Op::X86_JB:  case Op::SETB_R:  taken = (ua <  ub); return true;   // unsigned
        case Op::X86_JBE: case Op::SETBE_R: taken = (ua <= ub); return true;
        case Op::X86_JA:  case Op::SETA_R:  taken = (ua >  ub); return true;
        case Op::X86_JAE: case Op::SETAE_R: taken = (ua >= ub); return true;
        // JS / JNS and the non-conditional ops are NOT modelled. Returning false
        // rather than setting `taken` is the point: an unmodelled form has to read
        // as "cannot decide", never as "not taken".
        default: return false;
    }
}

Op latchContinueJcc(const BasicBlock* latch, const BasicBlock* header) {
    for (const Instruction& in : latch->instructions) {
        if (!isCondJumpOp(in.op)) continue;
        return (in.targetBlock() == header) ? in.op : invertJccOp(in.op);
    }
    return OpRegistry::NOP;
}

const Instruction* latchIvCompare(LoopInfo* L, const BasicBlock* latch, VReg ivStepped) {
    const VReg root = resolveCopy(L, ivStepped);
    const Instruction* found = nullptr;
    for (const Instruction& in : latch->instructions) {
        if (in.op != Op::CMP_RR && in.op != Op::CMP_RI) continue;
        if (in.rs1 != ivStepped && resolveCopy(L, in.rs1) != root) continue;
        if (found) return nullptr;
        found = &in;
    }
    return found;
}

bool evalConstCmpJcc(Op op, int64_t a, int64_t b, uint8_t size, bool& taken) {
    const bool sgn = isSignedOrderedJump(op) ||
                     op == Op::SETL_R || op == Op::SETLE_R ||
                     op == Op::SETG_R || op == Op::SETGE_R;
    return evalConstJcc(op, narrowToWidth(a, size, sgn), narrowToWidth(b, size, sgn), taken);
}

// True iff `op` is a SIGNED ordered conditional jump (JL/JLE/JG/JGE), as opposed
// to its unsigned sibling (JB/JBE/JA/JAE). x86 CMP is sign-agnostic — it sets
// EFLAGS once and the Jcc interprets them signed or unsigned — so the compare's
// signedness lives on the JUMP, never on the CMP (IRGen deliberately leaves
// FLAG_SIGNED off CMP_RR/RI). A bound reached through a signed ordered jump with
// a 4-byte compare is therefore a signed int32 quantity (<= INT_MAX): the fact
// the no-overflow / non-negativity proofs need. (Kept separate from
// isRecognizedOrderedJump: recognizer-accepted and signedness mean different
// things.)
bool isSignedOrderedJump(Op op) {
    return op == Op::X86_JL || op == Op::X86_JLE ||
           op == Op::X86_JG || op == Op::X86_JGE;
}

namespace {

// Ordered cond-jump kind: 0=< 1=<= 2=> 3=>= (signed/unsigned share a kind), or
// -1 for a non-ordered jump (JE/JNE etc.). Signed and unsigned share a kind
// because the trip math works on the resolved constants, which are non-negative
// for a counted loop either way. Shared by the latch recognizer and the
// phi-centric one further down.
int orderedCmpKind(Op op) {
    switch (op) {
        case Op::X86_JL:  case Op::X86_JB:  return 0;
        case Op::X86_JLE: case Op::X86_JBE: return 1;
        case Op::X86_JG:  case Op::X86_JA:  return 2;
        case Op::X86_JGE: case Op::X86_JAE: return 3;
        default: return -1;
    }
}

// Find the single (block, index) that defines `v` among the loop's blocks.
// Returns false if `v` has no in-loop def or more than one (the latter cannot
// happen in valid SSA, but the recognizer stays defensive).
bool findDefInLoop(LoopInfo* L, VReg v, CFGBlock*& outBlk, int& outIdx) {
    outBlk = nullptr; outIdx = -1;
    bool found = false;
    for (CFGBlock* B : L->blocks) {
        if (!B->reachable || !B->irBlock) continue;
        const auto& ins = B->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (InstrAccess::getDef(ins[i]) == v) {
                if (found) return false;
                found = true; outBlk = B; outIdx = static_cast<int>(i);
            }
        }
    }
    return found;
}

// Follow MOV_RR/COPY chains (single def per vreg in strict SSA) within the loop
// to the ultimate source vreg. Copy interposition: a user-variable IV step
// `j = j + 1` lowers to copy->ADD->copy -- the phi's latch input is a COPY of the
// ADD result, and the ADD's operand a COPY of the IV phi result. CopyElim only
// runs at the END of the SSA pipeline (post-RegRewrite), AFTER the unroller, so
// the recognizer must see through copies itself -- else the affine IV is
// unrecognizable on any loop whose IV is a user variable (every `while`;
// range-for's IV is compiler-managed and copy-free).
// (resolveCopy is defined BELOW the anonymous namespace -- it is declared in
//  affine_iv.h and used by the unroller's rename-cycle detection, so it needs
//  external linkage. It still calls findDefInLoop, which stays internal.)

// Like resolveCopy but ALSO threads a 32->64 MOVX_RR. A narrow IV's loop-carried
// value picks up an extension in the cycle (the 32-bit increment feeds the 64-bit
// phi via a MOVX); the phi-centric recognizer must see through it to reach the
// affine step. ALL three callers of classifyAffinePhi (unroll's analyzeAffineIV,
// the SCEV/LSR collectAffineIVs and tryAddRecForPhi) pass threadExt=true, so
// an extended-IV loop is recognized uniformly; the trip count still gates on
// SCEV's no-wrap proof.
// WIDTH MATTERS, and threading a MOVX_RR blindly is a miscompile. The op means
// `dst = extend(low `size` bytes of src)`, so it is value-preserving -- and so
// threadable as a copy -- only in the 32->64 shape this was written for, where
// the narrow IV already holds a value that fits. At size 1 or 2 the same opcode
// is a NARROWING cast (`u8(v)`, `i16(v)`) which changes the number, and
// threading it hands back the UNtruncated source:
//
//     int acc = 0; int v = -1234567;
//     for 0..4 : k { acc = acc + u8(v); v = v + 1; }
//     // must fold to 490, the sum of v's low bytes, not -4938262, the sum of v.
static bool isThreadableExt(const Instruction& def) {
    if (InstrAccess::copySource(def) != NO_REG) return true;
    if (def.op != Op::MOVX_RR) return false;
    // Only the 32->64 widening threads; anything narrower changes the value.
    return def.extendSourceBytes() >= 4;
}

VReg resolveCopyExt(LoopInfo* L, VReg v) {
    for (;;) {
        CFGBlock* b = nullptr; int idx = -1;
        if (!findDefInLoop(L, v, b, idx)) return v;
        const Instruction& def = b->irBlock->instructions[idx];
        if (isThreadableExt(def) && def.rs1 != NO_REG)
            v = def.rs1;
        else
            return v;
    }
}

// resolveCopyExt, extended to also collapse PHI COPIES so a step operand carried
// through inner-loop phis threads back to the outer IV phi. Collapses any phi whose
// incoming values ALL resolve (through copies/exts) to one COMMON vreg, ignoring
// self-reference edges (an edge that threads back to the phi). That single rule
// covers three shapes that are all "one underlying value":
//   * single-input phi  `p = phi{x}`            -> x   (an LCSSA / critical-edge
//                                                  exit phi: one predecessor edge)
//   * self-carry phi    `p = phi(init, ext(p))` -> init (an outer value carried
//                                                  through an inner loop and merely
//                                                  re-extended each inner iteration --
//                                                  the nested `for i { for j { int(i) } }`
//                                                  shape; the ext(p) edge threads to p,
//                                                  is ignored, leaving init).
//   * trivial merge     `p = phi(x, x)`         -> x   (an all-equal merge; a full-
//                                                  unroll GUARD-SKIP leaves the outer
//                                                  IV as `phi{i_body, i_guard}`, both
//                                                  the unchanged IV -- CopyProp
//                                                  collapses it post-hoc, but the
//                                                  recognizer must too so a nested
//                                                  OUTER loop is affine-recognizable
//                                                  BEFORE the cleanup passes run).
// The self-carry collapse is value-exact only when the carried value fits the
// extension (sext/zext idempotent); every consumer of the recognized step (the
// unroller's getTripCount, SCEV's no-wrap/range proof) validates that range before
// relying on the step, so collapsing here only turns a REJECT into a proof-GATED
// accept -- it never changes an already-accepted loop. A genuine multi-VALUE merge
// (a real IV phi `phi(init, stepped)`, init != stepped) is left alone. Cycle-guarded.
VReg resolveCopyExtPhi(LoopInfo* L, VReg v) {
    VRegSet visitedPhis;
    for (;;) {
        v = resolveCopyExt(L, v);                    // thread MOV/COPY/MOVX to a phi/leaf
        CFGBlock* b = nullptr; int idx = -1;
        if (!findDefInLoop(L, v, b, idx)) return v;
        const Instruction& def = b->irBlock->instructions[idx];
        if (def.op != OpRegistry::PHI) return v;
        if (!visitedPhis.insert(v).second) return v; // already visited this phi -> stop
        VReg common = NO_REG;
        bool uniform = true;
        for (VReg a : def.callArgs) {
            const VReg r = resolveCopyExt(L, a);
            if (r == v) continue;                    // self-reference edge -> ignore
            if (common == NO_REG) common = r;
            else if (common != r) { uniform = false; break; }
        }
        if (uniform && common != NO_REG) { v = common; continue; }
        return v;                                    // genuine multi-value merge
    }
}

} // namespace

// See the declaration: which ordered jumps the recognizer accepts on an exit test.
bool isRecognizedOrderedJump(Op op) {
    static const bool acceptUnsigned = kAffineIvUnsigned.asBool();
    if (isSignedOrderedJump(op)) return true;
    return acceptUnsigned && orderedCmpKind(op) >= 0;
}

// The facts constDefOf and constDefThroughCopies read from a value's def, from one instruction.
static void recordDefFacts(const CFG& cfg, const Instruction& in, ConstDefIndex::Entry& e) {
    if (in.op == Op::MOV_RI) {
        e.isConst = true;
        e.imm = in.imm;
        e.fillsReg = in.size == 0 || in.size == 8 || in.imm >= 0;
        return;
    }
    if (in.op == OpRegistry::PHI) { e.isPhi = true; e.phiArgs = in.callArgs; return; }
    if (cfg.function) e.copySrc = InstrAccess::valueCopySource(*cfg.function, in);
    // A full-width move copies every bit whatever the two registers' classes, which is all a
    // constant's walk asks; valueCopySource refuses a class change because two names of two
    // classes must not share a register, a register allocator's question. Inlining reaches a
    // loop's `0` init this way (an int-typed literal moved into the size_t IV).
    if (e.copySrc == NO_REG && InstrAccess::isFullWidthMovRR(in) && x64::isVirtualReg(in.rd) &&
        x64::isVirtualReg(in.rs1) && !in.isRdFP() && !in.isRsFP()) {
        e.copySrc = in.rs1;
        e.bitCopy = true;
    }
}

ConstDefIndex::ConstDefIndex(CFG& cfg) {
    if (cfg.function) namesAtBuild = cfg.function->vregWatermark();
    defKind.resize(namesAtBuild, kNoDef);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            if (d.num() >= defKind.size()) defKind.resize(static_cast<size_t>(d.num()) + 1, kNoDef);
            uint32_t& kind = defKind[d.num()];
            if (kind != kNoDef) { kind = kSeveralDefs; continue; }
            Entry e;
            recordDefFacts(cfg, in, e);
            if (!e.isConst && !e.isPhi && e.copySrc == NO_REG) { kind = kPlainDef; continue; }
            e.defs = 1;
            kind = kFirstFact + static_cast<uint32_t>(facts.size());
            facts.push_back(std::move(e));
        }
    }
}

const ConstDefIndex::Entry* ConstDefIndex::onlyDef(VReg v) const {
    static const Entry plain = [] { Entry e; e.defs = 1; return e; }();
    const uint32_t kind = v.num() < defKind.size() ? defKind[v.num()] : kNoDef;
    if (kind == kNoDef || kind == kSeveralDefs) return nullptr;
    return kind == kPlainDef ? &plain : &facts[kind - kFirstFact];
}

bool ConstDefIndex::undefinedAtBuild(VReg v) const {
    return v.num() < namesAtBuild && defKind[v.num()] == kNoDef;
}

namespace {

// The facts of `v`'s first def found by scanning the function (an Entry with defs 0 if none).
static ConstDefIndex::Entry defFactsByScan(CFG& cfg, VReg v) {
    ConstDefIndex::Entry e;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (InstrAccess::getDef(in) == v) {
                e.defs = 1;
                recordDefFacts(cfg, in, e);
                return e;
            }
        }
    }
    return e;
}

// defFactsByScan's answer, from the index where it is exact: a vreg with one def, or one the
// function had, undefined, when the index was built.
static ConstDefIndex::Entry defFactsOf(CFG& cfg, const ConstDefIndex& idx, VReg v) {
    ConstDefIndex::Entry known;
    if (idx.mentions) {
        // The scan's answer exactly: defs() is the walk's order, over a superset of the
        // blocks that name `v`.
        const std::vector<MentionIndex::Def> ds = idx.mentions->defs(v);
        if (!ds.empty()) { known.defs = 1; recordDefFacts(cfg, *ds.front().in, known); }
    } else if (const ConstDefIndex::Entry* e = idx.onlyDef(v)) known = *e;
    else if (!idx.undefinedAtBuild(v)) return defFactsByScan(cfg, v);
    static const bool verify = kVerify.asBool();
    if (verify) {
        CFG_PASS_TIME("Verify::DefFactsScan");
        const ConstDefIndex::Entry scan = defFactsByScan(cfg, v);
        if (scan.isConst != known.isConst || (known.isConst && scan.imm != known.imm) ||
            scan.copySrc != known.copySrc || scan.bitCopy != known.bitCopy || scan.fillsReg != known.fillsReg ||
            scan.isPhi != known.isPhi || scan.phiArgs != known.phiArgs) {
            auto args = [](const ConstDefIndex::Entry& e) {
                std::string s;
                for (VReg a : e.phiArgs) s += " v" + std::to_string(a.num());
                return s;
            };
            std::string stages;   // the pass timer's scope stack, outermost first
            for (const char* s : cfg_pass_timer::scopeStack()) stages += std::string(stages.empty() ? "" : " > ") + s;
            std::string where;    // every def the walk meets, by block, so a duplicate shows
            for (auto& blk : cfg.blocks) {
                if (!blk->irBlock) continue;
                for (auto& in : blk->irBlock->instructions)
                    if (InstrAccess::getDef(in) == v)
                        where += " " + blockId(blk.get()) + (blk->reachable ? "" : "(unreachable)");
            }
            std::string indexed;  // the defs the index found, and whether each block is in the CFG
            if (idx.mentions) {
                for (const MentionIndex::Def& d : idx.mentions->defs(v)) {
                    bool inCfg = false;
                    for (auto& blk : cfg.blocks) inCfg = inCfg || blk.get() == d.block;
                    indexed += " " + blockId(d.block) + (inCfg ? "" : "(not in the CFG)");
                }
            }
            throw std::logic_error(
                "defFactsOf: the index disagrees with the scan for v" + std::to_string(v.num()) + " in " +
                (cfg.function ? cfg.function->name.c_str() : "?") + " (index: const=" +
                std::to_string(known.isConst) + " copySrc=v" + std::to_string(known.copySrc.num()) +
                " phi=" + std::to_string(known.isPhi) + " args" + args(known) + "; scan: const=" +
                std::to_string(scan.isConst) + " copySrc=v" + std::to_string(scan.copySrc.num()) + " phi=" +
                std::to_string(scan.isPhi) + " args" + args(scan) + "; defs in" + where + "; the index's in" + indexed + ") in [" + stages +
                "] (stages named under PHORM_COMPILE_TIMINGS)");
        }
    }
    return known;
}

// Is `v` a compile-time constant (the IV init / bound): a MOV_RI, reached through value
// copies and through phis whose every input is the same constant.
// Jump threading duplicates a loop's exit block for the skip path, so the next loop's
// `for 16..80` init arrives as phi(mov 16, mov 16) under two names; that is the constant 16,
// and missing it leaves such a loop un-unrolled.
// `wide`: a bit copy was crossed, so the constant must be the whole register.
static bool constDefThroughCopies(CFG& cfg, const ConstDefIndex& idx, VReg v, int64_t& outConst,
                                  VRegSet& visiting, bool wide) {
    if (v == NO_REG || !visiting.insert(v).second) return false;
    const ConstDefIndex::Entry e = defFactsOf(cfg, idx, v);
    if (e.isConst) {
        if (wide && !e.fillsReg) return false;
        outConst = e.imm;
        return true;
    }
    if (e.copySrc != NO_REG) return constDefThroughCopies(cfg, idx, e.copySrc, outConst, visiting, wide || e.bitCopy);
    if (!e.isPhi) return false;
    bool have = false;
    int64_t common = 0;
    for (VReg a : e.phiArgs) {
        int64_t c = 0;
        if (a == v) continue;   // self-reference edge
        if (!constDefThroughCopies(cfg, idx, a, c, visiting, wide)) return false;
        if (have && c != common) return false;
        have = true;
        common = c;
    }
    if (!have) return false;
    outConst = common;
    return true;
}

static bool constDefThroughCopies(CFG& cfg, const ConstDefIndex& idx, VReg v, int64_t& outConst) {
    VRegSet visiting;
    return constDefThroughCopies(cfg, idx, v, outConst, visiting, false);
}

// Can the loop bound `v` be made available BEFORE the
// loop? Post-order walk over vreg operands, collecting any IN-loop def chain:
//   returns true  + chain EMPTY  -> the bound's def dominates the preheader
//                                   (defined outside L); use the reg as-is.
//   returns true  + chain FILLED -> the bound is loop-INVARIANT but materialized
//                                   INSIDE L (e.g. `inlen-1` sunk into the rotated
//                                   latch); chain = the in-loop defs in dependency
//                                   order for unrollOne to clone into the guard.
//   returns false                -> a VARIANT dependence (a loop-carried PHI, or a
//                                   memory load we cannot prove invariant): not a
//                                   valid counted-loop bound -> caller rejects.
// Without this, unrollOne hoists a non-dominating bound into the guard/remainder
// -> broken SSA -> the colorer's interference graph misses the overlap -> two
// live values share a register.
bool collectBoundChain(LoopInfo* L, VReg v,
                       std::vector<Instruction>& chain,
                       VRegSet& seen) {
    if (v == NO_REG) return true;
    CFGBlock* blk = nullptr; int idx = -1;
    if (!findDefInLoop(L, v, blk, idx)) return true;   // outside loop -> invariant leaf
    const Instruction& def = blk->irBlock->instructions[idx];
    if (def.op == OpRegistry::PHI) return false;        // loop-carried -> variant
    // A memory-reading def (a load) cannot be proven invariant here -> variant.
    // Stores never define a value; calls are impure+side-effecting (excluded too).
    if (!InstrAccess::isPure(def.op) && !InstrAccess::hasSideEffects(def.op))
        return false;
    if (!seen.insert(v).second) return true;            // already collected this def
    VRegList uses; InstrAccess::getUses(def, uses);
    for (VReg u : uses)
        if (!collectBoundChain(L, u, chain, seen)) return false;
    chain.push_back(def);                               // operands already pushed (dep order)
    return true;
}

} // namespace

VReg resolveCopy(LoopInfo* L, VReg v) {
    // Def-lookup is loop-scoped (single-def-in-loop); the copy-follow logic is
    // shared with TCO / regalloc via InstrAccess::traceCopyOrigin.
    return InstrAccess::traceCopyOrigin(v, [&](VReg r) -> const Instruction* {
        CFGBlock* b = nullptr; int idx = -1;
        return findDefInLoop(L, r, b, idx) ? &b->irBlock->instructions[idx] : nullptr;
    });
}

LoopDefIndex::LoopDefIndex(LoopInfo* L) {
    // findDefInLoop's blocks and its rule: a second def makes the register's answer none
    for (CFGBlock* B : L->blocks) {
        if (!B->reachable || !B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            auto [it, fresh] = def.emplace(d, &in);
            if (!fresh) it->second = nullptr;
        }
    }
}

const Instruction* LoopDefIndex::find(VReg v) const {
    auto it = def.find(v);
    return it == def.end() ? nullptr : it->second;
}

VReg resolveCopy(const LoopDefIndex& defs, VReg v) {
    return InstrAccess::traceCopyOrigin(v, [&](VReg r) { return defs.find(r); });
}

// The state analyzeAffineIV's phases share: the loop's shape as it is found, then the
// latch compare and the IV phi.
struct AffineIVRun {
    CFG& cfg;
    LoopInfo* L;
    AffineIV& out;
    const ConstDefIndex& constDefs;
    bool recTrace = false;
    const char* hlabel = nullptr;
    const char* fnName = nullptr;
    CFGBlock* header = nullptr;
    CFGBlock* latch = nullptr;
    CFGBlock* preheader = nullptr;
    CFGBlock* exit = nullptr;
    int jccIdx = -1;
    int cmpIdx = -1;
    Op cmpOp = {};
    VReg cmpLhs = NO_REG;
    int phiIdx = -1;
    VReg ivPhiResult = NO_REG;
    VReg ivInit = NO_REG;
    VReg ivStepped = NO_REG;
    CFGBlock* advBlk = nullptr;
    int advIdx = -1;
    int64_t step = 0;

    bool reject(const char* why);
    bool findLoopShape();
    bool findLatchJcc();
    bool findLatchCompare();
    bool findIVPhi();
    bool classifyStep();
    bool fillBound();
    void fillConsts();
};

bool AffineIVRun::reject(const char* why) {
    // Narrowed by PHORM_CFG_DEBUG_FN (without needing the CFG firehose) and
    // stamped with the function so each line is attributable in a multi-fn
    // compile.
    if (recTrace && cfgDebugFnMatches(fnName))
        std::printf("[AFFINE-IV-REJ] %s loop@%s : %s\n",
                    fnName, hlabel, why);
    return false;
}

bool AffineIVRun::findLoopShape() {
    // Exactly one back-edge -> one latch.
    if (L->backEdgeSources.size() != 1) return reject("not exactly 1 back-edge");
    header = L->header;
    latch  = L->backEdgeSources[0];
    if (!latch || !latch->irBlock || !latch->reachable) return reject("latch has no/unreachable irBlock");

    // Preheader = the single non-back-edge predecessor of the header, and the
    // header must have exactly the two predecessors {preheader, latch}.
    if (header->predecessors.size() != 2) return reject("header preds != 2 (unrotated? guard block?)");
    for (CFGBlock* pred : header->predecessors) {
        if (pred == latch) continue;
        if (preheader) return reject("header has 2 non-latch preds (no single preheader)");
        preheader = pred;
    }
    if (!preheader || preheader == latch) return reject("no distinct preheader");

    // Single exit as seen from the latch: only the latch leaves the loop,
    // branching header (continue) vs exit. (The unroller additionally verifies
    // no OTHER body block leaves the loop -- that clone-safety gate stays there.)
    for (CFGBlock* s : latch->successors) {
        if (s == header) continue;
        if (exit) return reject("latch has >1 out-of-loop successor");
        exit = s;
    }
    if (!exit || L->contains(exit) || !exit->irBlock) return reject("bad/missing single exit");
    return true;
}

bool AffineIVRun::findLatchJcc() {
    // The latch must end in CMP (RR/RI) + a conditional jump to the header.
    // Locate the conditional jump and the comparison feeding it.
    const auto& lat = latch->irBlock->instructions;
    for (size_t i = 0; i < lat.size(); ++i) {
        if (isCondJumpOp(lat[i].op)) {
            if (jccIdx >= 0) return reject("more than one cond jump in latch");
            jccIdx = static_cast<int>(i);
        }
    }
    if (jccIdx <= 0) return reject("no cond-jump (or no instr before it) in latch");
    // The continue-edge Jcc targets the header; its comparison kind drives the
    // trip-count formula. See orderedCmpKind for why signed and unsigned share
    // one kind. Say WHICH jump was refused: "no cond-jump" for a latch ending in
    // `jbe` would send a reader looking for a missing branch.
    if (!isRecognizedOrderedJump(lat[jccIdx].op)) {
        char why[128];
        std::snprintf(why, sizeof(why), "latch Jcc %s is not a recognized ordered test%s",
                      opToString(lat[jccIdx].op),
                      orderedCmpKind(lat[jccIdx].op) >= 0 ? " (unsigned: affine-iv-unsigned is off)" : "");
        return reject(why);
    }
    const int latchKind = orderedCmpKind(lat[jccIdx].op);
    out.cmpKind = latchKind;
    // INVERTED LATCH: `Jcc exit ; fall through to header`, the mirror of the
    // canonical `Jcc header ; jmp exit`. A short-circuit loop condition produces
    // it -- `while (j < nlen && h[i+j] == n[j])` rotates so the counted test
    // lands in the latch with the EXIT as its Jcc target and the continue as the
    // other edge.
    //
    // The loop is no less counted for it: the continue condition is simply the
    // NEGATION of the branch, so record the negated comparison kind and carry on.
    // Inversion is `invertJccOp` (op_registry.h), the one table -- never a local
    // copy; see its comment for what two copies cost.
    bool invertedLatch = false;
    if (lat[jccIdx].targetBlock() != header->irBlock) {
        CFGBlock* jccSucc = nullptr;
        CFGBlock* other   = nullptr;
        for (CFGBlock* s : latch->successors) {
            if (!s) continue;
            if (s->irBlock == lat[jccIdx].targetBlock()) jccSucc = s;
            else                                        other = s;
        }
        const bool jccLeavesLoop = jccSucc && !L->contains(jccSucc);
        if (!jccLeavesLoop || !other || other != header) {
            // Name the block it DOES target, so the reader need not dump the CFG.
            //
            // LOCAL, not static. `recognize` runs on the compile pool, so one
            // shared buffer means two threads rejecting at once interleave
            // into a single garbled message. `reject` prints and returns within
            // this full expression, so a local outlives it.
            char why[160];
            std::snprintf(why, sizeof(why),
                          "latch Jcc target is %s, not the header %s",
                          lat[jccIdx].targetBlock() ? lat[jccIdx].targetBlock()->label.c_str() : "<none>",
                          blockId(header).c_str());
            return reject(why);
        }
        const Op inv = invertJccOp(lat[jccIdx].op);
        const int invKind = orderedCmpKind(inv);
        if (invKind < 0) return reject("inverted latch cond-jump is not </<=/>/>=");
        out.cmpKind = invKind;
        invertedLatch = true;
    }
    out.latchInverted = invertedLatch;
    out.cmpSigned = isSignedOrderedJump(lat[jccIdx].op);   // inversion keeps signedness
    return true;
}

bool AffineIVRun::findLatchCompare() {
    const auto& lat = latch->irBlock->instructions;
    // The compare immediately precedes the jump (super-instr fusion has not run
    // this early in the pipeline, so CMP and Jcc are still separate).
    cmpIdx = jccIdx - 1;
    cmpOp = lat[cmpIdx].op;
    if (cmpOp != Op::CMP_RR && cmpOp != Op::CMP_RI) return reject("instr before latch Jcc is not CMP_RR/RI");
    // An `int`-typed (32-bit signed) bound is <= INT_MAX -- the fact a widening /
    // non-negativity proof needs even when the bound value is symbolic.
    // Signedness comes from the JUMP, not the CMP: x86 CMP is sign-agnostic and
    // IRGen never stamps FLAG_SIGNED on it (reading it off the CMP always yields
    // false, silently killing the symbolic-int-bound no-wrap proof). A 4-byte
    // compare read through a SIGNED jump is a signed int32 bound (<= INT_MAX); an
    // unsigned latch (affine-iv-unsigned) says nothing about INT_MAX and is false.
    out.boundSignedInt = (lat[cmpIdx].size == 4 && isSignedOrderedJump(lat[jccIdx].op));
    out.cmpWidth = lat[cmpIdx].size;

    // CMP lhs is the compared induction value; rhs is the bound.
    //   CMP_RR rs1, rs2 ; X86_JL -> header   == continue while rs1 < rs2
    //   CMP_RI rs1, imm ; X86_JL -> header   == continue while rs1 < imm
    cmpLhs = lat[cmpIdx].rs1;
    return true;
}

bool AffineIVRun::findIVPhi() {
    // Find the IV phi in the header: a PHI whose back-edge (latch) input is the
    // CMP lhs, and whose latch input is defined by `ADD_RI rs1=phiResult,imm`
    // (the +step increment). Inputs are positional to header->predecessors.
    const auto& hins = header->irBlock->instructions;
    // Through copies, not by name. The back-edge value and the compared value are
    // the same NUMBER but need not be the same vreg: `add v22,v21,1 ; mov v23,v22`
    // carries v23 to the phi while the latch may compare either one, and which it
    // compares is not a property of the loop -- it is whatever the last pass to
    // touch that use left behind. Copy propagation rewriting `cmp v23` to `cmp v22`
    // is a legitimate, value-identical edit, and matching by identity would turn it
    // into "no IV phi whose latch input == CMP lhs": no trip count, no exit value,
    // and a provably dead constant loop surviving to codegen.
    // findIVBound and the equality-exit scan below resolve this same pair
    // through resolveCopyExt for the same reason.
    // isThreadableExt deliberately refuses a NARROWING widen, so resolving can
    // only ever equate values that really are equal.
    const VReg cmpLhsRoot = resolveCopyExt(L, cmpLhs);
    for (size_t i = 0; i < hins.size(); ++i) {
        if (hins[i].op != OpRegistry::PHI) continue;
        const auto& phi = hins[i];
        if (phi.callArgs.size() != header->predecessors.size()) continue;
        const VReg fromPre = cfgPhiArgFrom(phi, header, preheader);
        const VReg fromLatch = cfgPhiArgFrom(phi, header, latch);
        if (fromPre == NO_REG || fromLatch == NO_REG) continue;
        // this phi controls the exit test
        if (fromLatch != cmpLhs && resolveCopyExt(L, fromLatch) != cmpLhsRoot) continue;
        phiIdx = static_cast<int>(i);
        ivPhiResult = phi.rd;
        ivInit = fromPre;
        ivStepped = fromLatch;
        break;
    }
    if (phiIdx < 0) return reject("no IV phi whose latch input reaches the CMP lhs");
    return true;
}

bool AffineIVRun::classifyStep() {
    // The stepped value must be `ivPhiResult + step` with a constant step --
    // classified by the shared phi-affine core. threadExt=true so a widened
    // counter (phi -> MOVX -> ADD_RI, the shape IRGen emits for a range-for IV
    // used at a wider width) is still recognized -- matching the SCEV/LSR-side
    // callers (collectAffineIVs, scev tryAddRecForPhi), which thread the
    // extension too. The trip count still comes from SCEV's no-wrap-backed
    // getTripCount, so broadening recognition here never unrolls an unproven trip.
    AffineStep as;
    if (!classifyAffinePhi(L, header, preheader, latch, phiIdx, /*threadExt=*/true, fnName, as))
        return reject("IV step not ADD_RI/SUB_RI by const");
    advBlk = as.advance;
    advIdx = as.advanceIdx;
    step = as.step;
    // Step direction must match the comparison: ascending loops (i </<= bound)
    // step up, descending loops (i >/>= bound) step down. A mismatch is a
    // non-terminating loop or a shape we don't model -- reject. Any nonzero
    // constant step is fine; the trip count and per-copy IV constant scale by it.
    {
        bool ascending = (out.cmpKind == 0 || out.cmpKind == 1);
        if (ascending  && step <= 0) return reject("ascending latch (</<=) needs step > 0");
        if (!ascending && step >= 0) return reject("descending latch (>/>=) needs step < 0");
    }
    return true;
}

bool AffineIVRun::fillBound() {
    const auto& lat = latch->irBlock->instructions;
    static_cast<LoopShape&>(out) = LoopShape{L, header, preheader, advBlk, latch, exit};
    out.ivPhiIdx = phiIdx;
    out.ivPhiResult = ivPhiResult;
    out.ivInit = ivInit;
    out.ivStepped = ivStepped;
    out.cmpLhs = cmpLhs;
    out.advanceIdx = advIdx;
    out.step = step;
    out.boundRematChain.clear();
    if (cmpOp == Op::CMP_RR) {
        out.boundIsConst = false;
        out.boundReg = lat[cmpIdx].rs2;
        // The bound must be available before the loop. If its def is
        // sunk INSIDE the loop it must be loop-invariant (rematerializable);
        // a loop-VARIANT bound is not a valid counted-loop bound -> reject.
        std::vector<Instruction> chain;
        VRegSet seen;
        if (!collectBoundChain(L, out.boundReg, chain, seen))
            return reject("loop bound is loop-variant (or loads memory) -- unsafe to hoist");
        out.boundRematChain = std::move(chain);
        // Narrowed and function-stamped exactly like the `reject` lambda above.
        // Without both, this prints once per accepted loop across the whole
        // compile carrying only a `rangefor.body#N` label -- a label dozens of
        // functions share -- so the output is a flood AND unattributable.
        if (recTrace && cfgDebugFnMatches(fnName))
            std::printf("[AFFINE-IV-BOUND] %s loop@%s : bound=v%d %s (remat-chain=%zu)\n",
                        fnName, hlabel, (int)out.boundReg.num(),
                        out.boundRematChain.empty() ? "DOMINATES-preheader"
                                                    : "INVARIANT-in-loop(remat)",
                        out.boundRematChain.size());
    } else {
        out.boundIsConst = true;
        out.boundConst = lat[cmpIdx].imm;
        out.boundReg = NO_REG;
    }
    return true;
}

void AffineIVRun::fillConsts() {
    int64_t ic = 0;
    out.initIsConst = constDefThroughCopies(cfg, constDefs, ivInit, ic);
    out.initConst = ic;
    if (!out.initIsConst && recTrace && cfgDebugFnMatches(fnName)) {
        const Instruction* def = nullptr;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (auto& in : blk->irBlock->instructions)
                if (InstrAccess::getDef(in) == ivInit) { def = &in; break; }
            if (def) break;
        }
        std::string args;
        if (def && def->op == OpRegistry::PHI)
            for (VReg a : def->callArgs) args += " v" + std::to_string((int)a.num());
        // The walk's facts at each step, down to where it stopped: which of them refused.
        std::string walk;
        VReg at = ivInit;
        for (int k = 0; k < 8 && at != NO_REG; ++k) {
            const ConstDefIndex::Entry e = defFactsOf(cfg, constDefs, at);
            walk += " v" + std::to_string((int)at.num()) + "{defs " + std::to_string(e.defs) +
                    (e.isConst ? ", const " + std::to_string(e.imm) : "") +
                    (e.copySrc != NO_REG ? std::string(e.bitCopy ? ", bit copy of v" : ", copy of v") +
                                               std::to_string((int)e.copySrc.num()) : "") +
                    (e.isPhi ? ", phi" : "") + "}";
            at = e.copySrc;
        }
        std::fprintf(stderr, "[AFFINE-IV-INIT] %s loop@%s : init=v%d not a constant, def: %s%s%s; walk:%s\n",
                     fnName, hlabel, (int)ivInit.num(), def ? renderInstr(*def).c_str() : "<none>",
                     args.empty() ? "" : " args:", args.c_str(), walk.c_str());
    }
    // Resolve the bound to a constant for the full-unroll trip count. CMP_RI has
    // it inline; CMP_RR with a const-def register (the materialized-literal case)
    // also counts -- trace it through constDefOf, same as initConst.
    if (out.boundIsConst) {
        out.boundResolvesToConst = true;
        out.boundResolvedConst = out.boundConst;
    } else {
        int64_t bc = 0;
        if (constDefThroughCopies(cfg, constDefs, out.boundReg, bc)) {
            out.boundResolvesToConst = true;
            out.boundResolvedConst = bc;
        }
    }
}

int64_t constantTrip(const AffineIV& iv) {
    if (iv.step != 1 || (iv.cmpKind != 0 && iv.cmpKind != 1) || !iv.initIsConst) return -1;
    if (!iv.boundIsConst && !iv.boundResolvesToConst) return -1;
    const int64_t bound = iv.boundIsConst ? iv.boundConst : iv.boundResolvedConst;
    const int64_t trip = bound - iv.initConst + (iv.cmpKind == 1 ? 1 : 0);
    return trip < 0 ? 0 : trip;
}

bool analyzeAffineIV(CFG& cfg, LoopInfo* L, AffineIV& out, const ConstDefIndex& constDefs) {
    if (!L || !L->header || !L->header->irBlock) return false;

    // Diagnostic: under PHORM_UNROLL_RECOGNIZE, report WHY a loop is rejected
    // (which structural precondition failed). Pinpoints recognizer gaps. Shared
    // with the unroller's own [UNROLL-REJ] trace on the unroll-only gates.
    static const bool recTrace = kUnrollRecognize.asBool();
    const std::string hlabelS = blockId(L->header);   // bind: blockId returns by value
    AffineIVRun run{cfg, L, out, constDefs};
    run.recTrace = recTrace;
    run.hlabel = hlabelS.c_str();
    run.fnName = cfg.function ? cfg.function->name.c_str() : "?";
    if (!run.findLoopShape()) return false;
    if (!run.findLatchJcc()) return false;
    if (!run.findLatchCompare()) return false;
    if (!run.findIVPhi()) return false;
    if (!run.classifyStep()) return false;
    if (!run.fillBound()) return false;
    run.fillConsts();
    return true;
}

// ---- Phi-centric affine recognition (shared core) --------------------------

bool classifyAffinePhi(LoopInfo* L, CFGBlock* header, CFGBlock* preheader,
                       CFGBlock* latch, int phiIdx, bool threadExt,
                       const char* fnName, AffineStep& out) {
    if (!header || !header->irBlock) return false;
    const auto& hins = header->irBlock->instructions;
    if (phiIdx < 0 || static_cast<size_t>(phiIdx) >= hins.size()) return false;
    const Instruction& phi = hins[phiIdx];
    if (phi.op != OpRegistry::PHI) return false;
    if (phi.callArgs.size() != header->predecessors.size()) return false;
    VReg phiResult = phi.rd;
    const VReg fromPre = cfgPhiArgFrom(phi, header, preheader);
    const VReg fromLatch = cfgPhiArgFrom(phi, header, latch);
    static const bool tr = kUnrollRecognize.asBool();
    const bool emit = tr && cfgDebugFnMatches(fnName);  // narrow by PHORM_CFG_DEBUG_FN
    if (fromPre == NO_REG || fromLatch == NO_REG) {
        if (emit) std::printf("[CLASSIFY %s v%u] no pre/latch edge (pre=%d latch=%d)\n",
            fnName, (unsigned)phiResult.num(), (int)fromPre.num(), (int)fromLatch.num());
        return false;
    }
    // The back-edge value must be `phiResult + const` (through MOV_RR/COPY
    // interposition -- CopyElim runs after this stage, so the user-var IV step
    // is still copy->ADD->copy; `threadExt` also sees through a 32->64 MOVX).
    // Under threadExt, thread the 32->64 MOVX at BOTH interposition points: the
    // phi's back-edge value (fromLatch -> the step def) AND the step's own operand
    // (stepIn.rs1 -> the phi). A widened counter has the shape phi=v84;
    // v90=MOVX(v84); step=ADD_RI v90,1 -- so rs1(v90) only resolves back to the phi
    // through the extension. Threading just the first point leaves the ADD's rs1
    // check on plain resolveCopy, which still misses v90==v84 and rejects the loop.
    // Under threadExt, also collapse PHI copies (single-input LCSSA phis and
    // self-carry phis) so an outer IV carried through inner-loop phis + re-extended
    // (the nested `for i { for j { ..int(i).. } }` shape) still resolves back to the
    // outer phi. resolveCopyExtPhi is proof-gated downstream, so it only broadens
    // recognition (REJECT -> proof-gated ACCEPT), never alters an accepted loop.
    auto resolveStep = [&](VReg v) -> VReg {
        return threadExt ? resolveCopyExtPhi(L, v) : resolveCopy(L, v);
    };
    VReg steppedSrc = resolveStep(fromLatch);
    CFGBlock* advBlk = nullptr; int advIdx = -1;
    if (!findDefInLoop(L, steppedSrc, advBlk, advIdx)) {
        if (emit) std::printf("[CLASSIFY %s v%u] stepped v%u (src v%u) not defined in loop\n",
            fnName, (unsigned)phiResult.num(), (unsigned)fromLatch.num(), (unsigned)steppedSrc.num());
        return false;
    }
    const Instruction& stepIn = advBlk->irBlock->instructions[advIdx];
    int64_t step = 0;
    if (stepIn.op == Op::ADD_RI && resolveStep(stepIn.rs1) == phiResult)      step = stepIn.imm;
    else if (stepIn.op == Op::SUB_RI && resolveStep(stepIn.rs1) == phiResult) step = -stepIn.imm;
    else {
        if (emit) std::printf("[CLASSIFY %s v%u] step def op=%s rs1=v%u (resolved v%u) not ADD/SUB_RI by phi\n",
            fnName, (unsigned)phiResult.num(), opToString(stepIn.op), (unsigned)stepIn.rs1.num(), (unsigned)resolveStep(stepIn.rs1).num());
        return false;
    }
    out.init = fromPre;
    out.stepped = fromLatch;
    out.advance = advBlk;
    out.advanceIdx = advIdx;
    out.step = step;
    return true;
}

bool phiIsInvariantCarry(LoopInfo* L, CFGBlock* header, int phiIdx, VReg& outSource) {
    if (!L || !header || !header->irBlock) return false;
    const auto& hins = header->irBlock->instructions;
    if (phiIdx < 0 || static_cast<size_t>(phiIdx) >= hins.size()) return false;
    const Instruction& phi = hins[phiIdx];
    if (phi.op != OpRegistry::PHI || phi.callArgs.size() != 2) return false;
    const VReg p = phi.rd, a = phi.callArgs[0], b = phi.callArgs[1];
    // Exactly one incoming edge must thread (through copies/MOVX) back to the phi
    // itself -- the self re-extension carry; the OTHER edge is the carried value.
    const bool aSelf = (resolveCopyExt(L, a) == p);
    const bool bSelf = (resolveCopyExt(L, b) == p);
    if (aSelf == bSelf) return false;
    const VReg src = aSelf ? b : a;
    // The carried value must be loop-INVARIANT (defined outside L): a phi that
    // truly evolves in L is not a pure carry. (Preheader/outer defs are not in
    // L->blocks, so findDefInLoop misses them -> invariant, as intended.)
    CFGBlock* db = nullptr; int di = -1;
    if (findDefInLoop(L, src, db, di)) return false;
    outSource = src;
    return true;
}

namespace {

// Invert an ordered compare: the logical negation of `iv <cmp> bound`. Used to
// state a CONTINUE-when-taken test as the EXIT condition every consumer of
// LoopIV::boundCmpKind expects.
OrderedCmp invertOrderedCmp(OrderedCmp c) {
    switch (c) {
        case OrderedCmp::Lt: return OrderedCmp::Ge;   // continue <   == exit >=
        case OrderedCmp::Le: return OrderedCmp::Gt;   // continue <=  == exit >
        case OrderedCmp::Gt: return OrderedCmp::Le;   // continue >   == exit <=
        case OrderedCmp::Ge: return OrderedCmp::Lt;   // continue >=  == exit <
    }
    throw std::runtime_error("invertOrderedCmp: unknown OrderedCmp");
}

// Find a bound for `iv` from any loop block whose ORDERED cond-jump decides the
// loop exit, with a CMP on the phi or its stepped value right before the jump.
// Skips data-dependent JE/JNE exits (the search-loop latch).
//
// BOTH polarities are accepted. The natural one exits WHEN TAKEN. The other
// CONTINUES when taken and exits by falling through -- which is the shape of
// every loop TRE manufactures (the test sits in the header, the body is the
// latch), because IRGen's rotation marker is what produces the latch-tested
// form and a loop built by a later CFG pass never carries one. Reading only the
// first polarity would leave every TRE loop with no bound at all, so SCEV could
// prove neither no-wrap nor non-negativity and IndVars would not widen the IV.
void findIVBound(LoopInfo* L, LoopIV& iv) {
    FlatSet<BasicBlock*> inLoop;
    for (CFGBlock* B : L->blocks) if (B->irBlock) inLoop.insert(B->irBlock);
    // Thread copies AND the 32->64 MOVX in the IV cycle, so the bound compare on
    // the ADD result matches a `stepped` that is carried as a widened value -- and
    // through an all-equal merge phi, the latch of a loop whose `||` body rejoins
    // before the back edge (ws_skip's skip loop).
    VReg steppedSrc = resolveCopyExtPhi(L, iv.stepped);
    for (CFGBlock* B : L->blocks) {
        if (!B->reachable || !B->irBlock) continue;
        const auto& ins = B->irBlock->instructions;
        for (size_t k = 1; k < ins.size(); ++k) {
            if (!isRecognizedOrderedJump(ins[k].op)) continue;           // ordered Jcc
            if (!ins[k].targetBlock()) continue;
            // Which way out? Taken-exits is the common shape; taken-continues
            // means the exit is the FALL-THROUGH successor, and the recorded
            // kind must then be inverted so it still reads as the EXIT test.
            bool continueWhenTaken = inLoop.count(ins[k].targetBlock()) != 0;
            if (continueWhenTaken) {
                CFGBlock* fallthrough = nullptr;
                bool ambiguous = false;
                for (CFGBlock* s : B->successors) {
                    if (s->irBlock == ins[k].targetBlock()) continue;
                    if (fallthrough) { ambiguous = true; break; }
                    fallthrough = s;
                }
                // Only a two-way branch whose other side genuinely leaves the
                // loop is an exit test; anything else is an internal branch.
                if (ambiguous || !fallthrough || L->contains(fallthrough)) continue;
            }
            const Instruction& cmp = ins[k - 1];
            if (cmp.op != Op::CMP_RR && cmp.op != Op::CMP_RI) continue;
            VReg lhs = resolveCopyExt(L, cmp.rs1);
            bool onPhi  = (lhs == iv.phiResult);
            bool onStep = (lhs == steppedSrc);
            if (!onPhi && !onStep) continue;
            iv.hasBound = true;
            iv.exitingBlock = B;                    // the counted exit's block
            iv.boundOnStepped = onStep && !onPhi;
            OrderedCmp taken = static_cast<OrderedCmp>(orderedCmpKind(ins[k].op));
            iv.boundCmpKind = static_cast<int>(continueWhenTaken ? invertOrderedCmp(taken)
                                                                 : taken);
            if (cmp.op == Op::CMP_RR) { iv.boundReg = cmp.rs2; }
            else { iv.boundReg = NO_REG; iv.boundConst = cmp.imm; }
            // Signedness from the exit JUMP, not the CMP (sign-agnostic; IRGen
            // never sets FLAG_SIGNED on it). The exit Jcc is signed-ordered
            // (isSignedOrderedJump), so a 4-byte compare is a signed int32 bound.
            iv.boundSignedInt = (cmp.size == 4 && isSignedOrderedJump(ins[k].op));
            iv.boundCmpSize   = cmp.size;
            iv.boundSigned    = isSignedOrderedJump(ins[k].op);
            return;   // first ordered bound wins
        }
    }
}

// Find an EQUALITY exit for `iv`: a loop block ending in JE/JNE on a CMP of the
// phi (or its stepped value) against K, where the loop LEAVES on `iv == K`.
// This is the `while (n != 0)` / howFarToZero shape, which findIVBound above
// deliberately skips because it is not an ordered bound.
//
// Both branch polarities mean the same thing and both are accepted:
//   JE  whose target is OUT of the loop   -> leaves when equal
//   JNE whose target is IN  the loop      -> the other successor leaves, on equal
// (JNE-out / JE-in is the opposite loop -- it continues only while `iv == K`, so
// it runs at most one iteration and is not a counted shape; not matched here.)
//
// UNIT STEP ONLY. A unit step visits every value of the type, so it is guaranteed
// to reach K and the loop provably terminates under defined wrap. A step of 2
// starting odd never meets an even K and spins forever, so counting it would be
// unsound rather than merely imprecise.
void findIVEqualityExit(LoopInfo* L, LoopIV& iv) {
    if (iv.step != 1 && iv.step != -1) return;
    FlatSet<BasicBlock*> inLoop;
    for (CFGBlock* B : L->blocks) if (B->irBlock) inLoop.insert(B->irBlock);
    VReg steppedSrc = resolveCopyExtPhi(L, iv.stepped);
    for (CFGBlock* B : L->blocks) {
        if (!B->reachable || !B->irBlock) continue;
        EqualityBranch eb;
        if (!findEqualityBranch(B, eb)) continue;
        // The two accepted polarities collapse to one fact once the branch is
        // decoded: the loop leaves on `== K` and stays on `!= K`. (The opposite
        // loop -- continue only while `iv == K` -- runs at most one iteration and
        // is not a counted shape, so it falls out here.)
        if (!eb.equalTarget->irBlock || inLoop.count(eb.equalTarget->irBlock)) continue;
        if (!eb.notEqualTarget->irBlock || !inLoop.count(eb.notEqualTarget->irBlock)) continue;
        VReg lhs = resolveCopyExt(L, eb.lhs);
        const bool onPhi  = (lhs == iv.phiResult);
        const bool onStep = (lhs == steppedSrc);
        if (!onPhi && !onStep) continue;
        iv.hasEqExit      = true;
        iv.eqOnStepped    = onStep && !onPhi;
        iv.eqCmpSize      = eb.cmpSize;
        iv.eqExitingBlock = B;
        iv.eqBoundReg     = eb.rhsReg;
        iv.eqBoundConst   = eb.rhsConst;
        return;   // first equality exit wins
    }
}

} // namespace

bool findEqualityBranch(CFGBlock* B, EqualityBranch& out) {
    if (!B || !B->irBlock) return false;
    // Exactly two DISTINCT successors: a Jcc to the same block on both edges
    // carries no information, and anything else is not a two-way branch.
    if (B->successors.size() != 2 || B->successors[0] == B->successors[1]) return false;
    const auto& ins = B->irBlock->instructions;
    for (size_t k = 1; k < ins.size(); ++k) {
        const Op jop = ins[k].op;
        if (jop != Op::X86_JE && jop != Op::X86_JNE) continue;
        if (!ins[k].targetBlock()) return false;
        const Instruction& cmp = ins[k - 1];
        if (cmp.op != Op::CMP_RR && cmp.op != Op::CMP_RI) return false;
        CFGBlock* taken = nullptr;
        CFGBlock* other = nullptr;
        for (CFGBlock* s : B->successors) {
            if (!taken && s->irBlock == ins[k].targetBlock()) taken = s;
            else other = s;
        }
        if (!taken || !other) return false;     // the Jcc target is not a successor
        out.lhs      = cmp.rs1;
        out.cmpSize  = cmp.size;
        if (cmp.op == Op::CMP_RR) { out.rhsReg = cmp.rs2; out.rhsConst = 0; }
        else                      { out.rhsReg = NO_REG;  out.rhsConst = cmp.imm; }
        out.equalTarget    = (jop == Op::X86_JE) ? taken : other;
        out.notEqualTarget = (jop == Op::X86_JE) ? other : taken;
        return true;
    }
    return false;
}

bool collectAffineIVs(CFG& cfg, LoopInfo* L, std::vector<LoopIV>& out) {
    const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
    static const bool tr = kUnrollRecognize.asBool();
    const bool emit = tr && cfgDebugFnMatches(fnName);  // narrow by PHORM_CFG_DEBUG_FN
    auto rej = [&](const char* why) -> bool {
        if (emit) std::printf("[COLLECT-IV-REJ] %s loop@%s : %s\n", fnName,
            blockId(L ? L->header : nullptr).c_str(), why);
        return false;
    };
    if (!L || !L->header || !L->header->irBlock) return false;
    if (L->backEdgeSources.size() != 1) return rej("not 1 back-edge");
    CFGBlock* header = L->header;
    CFGBlock* latch  = L->backEdgeSources[0];
    if (!latch || !latch->irBlock) return rej("bad latch");
    if (header->predecessors.size() != 2) return rej("header preds != 2");
    CFGBlock* preheader = nullptr;
    for (CFGBlock* pred : header->predecessors) {
        if (pred == latch) continue;
        if (preheader) return rej("2 non-latch preds");
        preheader = pred;
    }
    if (!preheader || preheader == latch) return rej("no distinct preheader");

    const auto& hins = header->irBlock->instructions;
    size_t before = out.size();
    for (size_t i = 0; i < hins.size(); ++i) {
        if (hins[i].op != OpRegistry::PHI) continue;
        AffineStep as;
        bool ok = classifyAffinePhi(L, header, preheader, latch, static_cast<int>(i), /*threadExt=*/true, fnName, as);
        if (emit) std::printf("[COLLECT-IV] %s loop@%s phi v%u : %s\n", fnName,
            blockId(header).c_str(), (unsigned)hins[i].rd.num(), ok ? "affine" : "NOT-affine");
        if (!ok) continue;
        LoopIV iv;
        iv.loop = L;
        iv.header = header;
        iv.phiIdx = static_cast<int>(i);
        iv.phiResult = hins[i].rd;
        iv.init = as.init;
        iv.stepped = as.stepped;
        iv.advance = as.advance;
        iv.advanceIdx = as.advanceIdx;
        iv.step = as.step;
        findIVBound(L, iv);
        findIVEqualityExit(L, iv);
        out.push_back(iv);
    }
    return out.size() > before;
}
