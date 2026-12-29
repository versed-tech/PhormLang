#include <transphorm/ir_operand_shape.h>

#include <inphorm/encoder_instruction.h>   // InstrCore: rdIsXmm / rs1IsXmm
#include <inphorm/ir_ops.h>

#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace opshape {

using Op = ::Op;

// --- slot constructors (terse) ---------------------------------------------
constexpr Slot def(Cls c)             { return Slot{Role::Def,     c}; }
constexpr Slot use(Cls c)             { return Slot{Role::Use,     c}; }
constexpr Slot useDef(Cls c)          { return Slot{Role::UseDef,  c}; }
constexpr Slot present(Cls c)         { return Slot{Role::Present, c}; }

constexpr Cls G = Cls::Gpr;
constexpr Cls X = Cls::Xmm;
constexpr Cls D = Cls::Dynamic;
constexpr Cls K = Cls::Mask;

// Shorthand builders for the recurring shapes. `f`/`z` = flags/size bytes in
// the wire form.
OperandShape rdRs1(Cls cd, Cls cs, bool f) {
    OperandShape s; s.rd = def(cd); s.rs1 = use(cs); s.flags = f; return s;
}
OperandShape rdRs1Rs2(Cls cd, Cls c1, Cls c2, bool f) {
    OperandShape s; s.rd = def(cd); s.rs1 = use(c1); s.rs2 = use(c2); s.flags = f; return s;
}

OperandShape bespoke(InstrEncoding e) {
    OperandShape s; s.hasBespoke = true; s.bespoke = e; return s;
}

// The shape of `op`, worked out: a ladder over the runtime-registered ops, then the switch.
static OperandShape computeOperandShape(Op op);

// operandShape is a function of the op alone, asked of every instruction by every pass that
// reads operand roles, so each op's answer is kept once worked out. A slot's state: 0 empty,
// 1 being filled, 2 filled. A thread that finds a slot empty fills it; one that loses that
// race, or finds it being filled, returns its own (identical) answer without storing.
static OperandShape g_shapes[MAX_OPS];
static std::atomic<uint8_t> g_shapeState[MAX_OPS];

OperandShape operandShape(Op op) {
    const size_t i = static_cast<size_t>(op);
    if (i < MAX_OPS && g_shapeState[i].load(std::memory_order_acquire) == 2) return g_shapes[i];
    const OperandShape s = computeOperandShape(op);
    uint8_t empty = 0;
    if (i < MAX_OPS && g_shapeState[i].compare_exchange_strong(empty, 1, std::memory_order_acq_rel)) {
        g_shapes[i] = s;
        g_shapeState[i].store(2, std::memory_order_release);
    }
    return s;
}

// valuelessSources' kept answers: 0 empty, else kValuelessKnown with the kSlot bits. The whole
// answer is the one byte, so threads that race to fill it store the same value.
constexpr uint8_t kValuelessKnown = 0x80;
static std::atomic<uint8_t> g_valueless[MAX_OPS];

uint32_t valuelessSources(Op op) {
    const size_t i = static_cast<size_t>(op);
    if (i < MAX_OPS) {
        const uint8_t kept = g_valueless[i].load(std::memory_order_relaxed);
        if (kept != 0) return kept & ~uint32_t{kValuelessKnown};
    }
    const OperandShape s = operandShape(op);
    uint32_t slots = 0;
    if (s.rs1.role == Role::Present) slots |= kSlotRs1;
    if (s.rs2.role == Role::Present) slots |= kSlotRs2;
    if (s.rs3.role == Role::Present) slots |= kSlotRs3;
    if (i < MAX_OPS) g_valueless[i].store(static_cast<uint8_t>(kValuelessKnown | slots), std::memory_order_relaxed);
    return slots;
}

void clearOperandShapeCache() {
    for (auto& st : g_shapeState) st.store(0, std::memory_order_release);
    for (auto& v : g_valueless) v.store(0, std::memory_order_relaxed);
}

static OperandShape computeOperandShape(Op op) {
    using R = OpRegistry;

    // ---- transient runtime ops: no wire form ------------------------------
    // PHI / SPILL / RELOAD are eliminated before the .pmod writer, so they have
    // no serialized form and getInstrEncoding throws on them -- which is the
    // point, it is the guard that catches one reaching the writer.
    //
    // ENUMERATED, not defaulted: PHI does reach here.
    //
    // The empty shape is deliberate, not a description: PHI does have operands (a
    // result plus the incoming vector that `callArgs` exists for), so describing
    // it properly is a change with consumers to check.
    if (op == R::PHI || op == R::SPILL || op == R::RELOAD) {
        OperandShape s; s.serializable = false; return s;
    }

    // ---- runtime-registered / special Ops: bespoke wire form (mirror the
    //      if-ladder at the top of getInstrEncoding) -------------------------
    if (op == R::ENTER_FRAME || op == R::LEAVE_FRAME) return bespoke(InstrEncoding::ENC_IMM);
    if (isFusedCmpRiJcc(op))  return bespoke(InstrEncoding::ENC_RS1_DISP_BLOCK);
    if (isFusedTestRrJcc(op)) return bespoke(InstrEncoding::ENC_RS1_RS2_BLOCK);
    if (op == R::NOP)                  return bespoke(InstrEncoding::ENC_NONE);
    if (op == R::ALLOC_LOCALS)         return bespoke(InstrEncoding::ENC_IMM);
    if (op == R::MOVE_OWNERSHIP)       return bespoke(InstrEncoding::ENC_RD_RS1);
    if (op == R::DEBUG_BOUNDS_CHECK)   return bespoke(InstrEncoding::ENC_RS1_IMM);
    if (op == R::STACK_ALLOC || op == R::CONSUME_SLOT) return bespoke(InstrEncoding::ENC_RD_DISP);
    if (op == R::SCOPE_BEGIN || op == R::SCOPE_END)    return bespoke(InstrEncoding::ENC_IMM);
    if (op == R::PREEMPT_CHECK)        return bespoke(InstrEncoding::ENC_IMM);   // the cost
    // The slot index in imm, its value in rd.
    if (op == R::ACTOR_SLOT_LOAD) {
        OperandShape s; s.hasBespoke = true;
        s.bespoke = InstrEncoding::ENC_RD_IMM;
        s.rd = def(G); s.imm = true;
        return s;
    }
    if (op == R::RETURN)               return bespoke(InstrEncoding::ENC_RETURN);
    if (op == R::GLOBAL_ADDR || op == R::RODATA_ADDR || op == R::TLS_ADDR)
                                       return bespoke(InstrEncoding::ENC_RD_DISP);
    if (op == R::FUNC_ADDR)            return bespoke(InstrEncoding::ENC_FUNC_NAME_RD);
    if (op == R::DROP)                 return bespoke(InstrEncoding::ENC_RD_IMM_DISP);
    // MEM_COPY : rd = scratch temp (DEF, allocator-colored), rs1 = dest addr
    // (use), rs2 = src addr (use), imm = byte count, size = the vector scratch's width where
    // widenBlockMoves chose one. Bespoke ENC_RD_RS1_RS2_IMM_SIZED
    // so both allocators identify + color all three operands AND the size (imm)
    // survives pmod serialization (ENC_RD_RS1_RS2 without the imm drops it to
    // 0, silently no-op'ing every copy-ctor MEM_COPY loaded from a module). rd
    // is a plain def (no is_rd_use), so getDef returns it and the allocator
    // keeps it distinct from the address uses (via forEachEarlyClobberSource).
    // MEM_COPY / MEM_ZERO carry REAL operand roles on top of the bespoke wire
    // form -- a naked bespoke() leaves every slot Role::None, which makes the
    // address reads INVISIBLE to role-based consumers (foldLeaBaseIntoMem's
    // deadAfter, peephole's FP-source GPR marking), so the lea feeding the dest
    // address would be deleted as dead while `mem_zero [base]` still reads it.
    // rd is the scratch temp: GPR for the
    // Scalar tier, XMM for the vector tiers -- per-instruction, by the scratch
    // register's own file, i.e. exactly what Cls::Dynamic means. rs1 = dest addr (GPR use),
    // rs2 = src addr for MEM_COPY only (GPR use; MEM_ZERO leaves it NO_REG,
    // which every consumer skips).
    if (op == R::MEM_COPY) {
        OperandShape s; s.hasBespoke = true;
        s.bespoke = InstrEncoding::ENC_RD_RS1_RS2_IMM_SIZED;
        s.rd = def(D); s.rs1 = use(G); s.rs2 = use(G); s.imm = true;
        return s;
    }
    if (op == R::MEM_ZERO) {
        OperandShape s; s.hasBespoke = true;
        s.bespoke = InstrEncoding::ENC_RD_RS1_RS2_IMM_SIZED;
        s.rd = def(D); s.rs1 = use(G); s.imm = true;
        return s;
    }
    // MEM_FILL: rs1 = dest addr, rs2 = element count, rs3 = the value, `size` = the
    // element width. No def and no scratch: the lowering parks the three in RDI/RCX/RAX
    // itself, saving and restoring them around `rep stos`.
    if (op == R::MEM_FILL) {
        OperandShape s; s.hasBespoke = true;
        s.bespoke = InstrEncoding::ENC_RS1_RS2_RS3_SIZED;
        s.rs1 = use(G); s.rs2 = use(G); s.rs3 = use(G); s.size = true; s.flags = true;
        return s;
    }
    // MEM_COPY_N: rs1 = dest addr, rs2 = src addr, rs3 = byte count. No def and no scratch:
    // it becomes a memcpy call before register allocation (largeCopiesToCalls).
    if (op == R::MEM_COPY_N) {
        OperandShape s; s.hasBespoke = true;
        s.bespoke = InstrEncoding::ENC_RS1_RS2_RS3_SIZED;
        s.rs1 = use(G); s.rs2 = use(G); s.rs3 = use(G); s.size = true; s.flags = true;
        return s;
    }
    if (op == R::CORO_YIELD)          return bespoke(InstrEncoding::ENC_RS1);
    if (op == R::CALL)                 return bespoke(InstrEncoding::ENC_CALL);
    if (op == R::CALL_INDIRECT)        return bespoke(InstrEncoding::ENC_CALL_INDIRECT);
    if (op == R::SWITCH_BR)            return bespoke(InstrEncoding::ENC_SWITCH_BR);
    // Inline-asm block : the ASM_BLOCK op's wire form is the payload index --
    // the payload itself is a function-level side table, emitted separately
    // after the blocks. Serializable, so #asm can live inside library modules.
    if (op == Op::ASM_BLOCK)           return bespoke(InstrEncoding::ENC_ASM_BLOCK);
    // TAIL_JMP reuses the CALL operand shape : callArgs are the (param-reg) uses
    // the arg-setup MOVs feed ; callResult is left NO_REG so it defines nothing
    // (the callee produces the final value and returns to OUR caller). Created
    // post-regalloc, so it is never serialized to a .pmod.
    if (op == R::TAIL_JMP)             return bespoke(InstrEncoding::ENC_CALL);
    switch (op) {
        // A packed op on a vector pool entry (readsVectorPoolConst's): rd, rs1, the constant's bits
        // in imm, the width in size. Cases of this switch, not a test before it: the switch names
        // every op (clang's -Wswitch, -Werror on Linux). VXORPS_SIGNS_RC the same, its imm the
        // dwords whose sign the pool entry flips.
        case Op::VXORPS_SIGNS_RC:
        PHORM_CASES_VECTOR_POOL_CONST: {
            OperandShape s; s.rd = def(X); s.rs1 = use(X); s.imm = true; s.size = true; s.flags = true; return s;
        }
        // ENC_NONE
        case Op::X86_RET: { OperandShape s; return s; }
        // AVX2 VZEROUPPER : 0 operands, side effect is zeroing ymm.hi.
        case Op::VZEROUPPER: { OperandShape s; return s; }
        // rep movsb : 0 explicit operands (implicit RSI/RDI/RCX handled by the
        // lowering). Emit-time-only, but keep a shape so any post-lowering pass
        // that queries operandShape sees an empty (no-color) form, not default.
        case Op::REP_MOVSB: { OperandShape s; return s; }
        // rep stos{b,w,d,q}: the same, implicit RDI/RCX/RAX set up by lower_mem_fill.
        case Op::REP_STOSB: case Op::REP_STOSW:
        case Op::REP_STOSD: case Op::REP_STOSQ: { OperandShape s; return s; }
        // DIVMOD's fixed pieces: emit-time-only, their
        // registers (AL/AX/EAX/RAX, DX/EDX/RDX, AH) implicit in the encoding.
        case Op::CBW: case Op::CWD: case Op::CDQ: case Op::CQO:
        case Op::XOR_AH_AH: case Op::MOVZX_EAX_AH: { OperandShape s; return s; }
        // Direct call: emit-time-only, its target a Direct reloc, not an operand.
        case Op::CALL_REL32: { OperandShape s; return s; }
        // (i)div rd : the sized divisor, read; the dividend / results ride RDX:RAX.
        case Op::IDIV_R: case Op::DIV_R: { OperandShape s; s.rd = use(G); s.size = true; return s; }
        // (i)mul rd : the sized multiplier, read; RAX the other factor, RDX:RAX the product.
        case Op::IMUL_R: case Op::MUL_R: { OperandShape s; s.rd = use(G); s.size = true; return s; }

        // ENC_RD_SIZED : setcc (def, flags-use implicit) / pop. SIZED because a setcc's
        // `size` is its zero-extended RESULT width: an unsized encoding reads it back as the
        // default 8, so `setne al` would come back from a pmod zero-extended.
        case Op::SETE_R: case Op::SETNE_R: case Op::SETL_R: case Op::SETLE_R:
        case Op::SETG_R: case Op::SETGE_R: case Op::SETB_R: case Op::SETBE_R:
        case Op::SETA_R: case Op::SETAE_R: case Op::SETS_R: case Op::SETNS_R:
        case Op::POP_R: { OperandShape s; s.rd = def(G); s.size = true; return s; }

        // ENC_RD_RS1_SIZED : 3-address sized unary arith (neg/not/inc/dec:
        // rd = OP rs1) + the extending move. rd def, rs1 use.
        case Op::NEG_R: case Op::NOT_R: case Op::INC_R: case Op::DEC_R: {
            OperandShape s; s.rd = def(G); s.rs1 = use(G); s.size = true; s.flags = true; return s;
        }
        // BSWAP_R : 3-addr (rd = bswap(rs1)) ; same shape as NEG_R but no
        // flag-modifying behavior (BSWAP doesn't touch RFLAGS).
        case Op::BSWAP_R: {
            OperandShape s; s.rd = def(G); s.rs1 = use(G); s.size = true; return s;
        }
        // CMOVcc family : RMW reg-reg with implicit RFLAGS use (the
        // condition). rd is BOTH read (false-condition path keeps it) AND
        // written ; rs1 is read (true-condition path writes it to rd).
        // The OperandShape captures rd as def + rs1 as use ; the
        // implicit RFLAGS-read is in the kInstrTable row's
        // opcode_flag_uses field.
        PHORM_CASES_CMOVCC_RR: {
            // 3-address CMOVcc : `rd = cond ? rs2 : rs1`. rs1 carries the
            // OLD-rd / false-path value (regalloc coalesces rs1 <-> rd so
            // the emitted x86 `cmov rd, rs2` sees rd already holding rs1's
            // value on the false path). rs2 is the new / true-path source.
            // Interp handler at Op::CMOVE_RR..CMOVNP_RR: `src1 =
            // gpr[rs1]; src2 = gpr[rs2]; gpr[rd] = cond ? src2 : src1;`
            // First consumer : abs(int) NEG + CMOVS sequence in
            // genIntrinsic.
            OperandShape s; s.rd = def(G); s.rs1 = use(G); s.rs2 = use(G);
            s.size = true; return s;
        }
        // SSE2 packed integer compare : RMW XMM with the
        // standard rd-def + rs1-use + rs2-use shape, same as the other
        // SSE_PD_RR ops (ANDPD/ORPD/PXOR/...).
        case Op::PCMPEQB_RR: case Op::PCMPEQW_RR:
        case Op::PCMPEQD_RR: case Op::PCMPEQQ_RR:
        case Op::PCMPGTB_RR: case Op::PCMPGTW_RR:
        case Op::PCMPGTD_RR: case Op::PCMPGTQ_RR:
        case Op::PSHUFB_RR:
            return rdRs1Rs2(X, X, X, true);
        // PMOVMSKB : mixed GPR<-XMM, same shape as MOVD_RX/MOVQ_RX.
        case Op::PMOVMSKB_RR: return rdRs1(G, X, true);
        // AVX2 VPMOVMSKB (ymm-source form) : GPR<-YMM. Same rd/rs1
        // classes as SSE PMOVMSKB ; the encoder handles the YMM.L=1
        // via the FasmKind's captured VEX bytes.
        // SIZED: at size 16 it is `vpmovmskb r32, xmm` (size picks VEX.L), the
        // mask-build idiom's 16-byte movemask, so a module's IR must carry it.
        case Op::VMOVMSKPS_YMM_RR: case Op::VMOVMSKPD_YMM_RR:
        case Op::VPMOVMSKB_YMM_RR: { auto s = rdRs1(G, X, true); s.size = true; return s; }
        // A pool table's address: rd alone, the table in imm.
        case Op::LEA_TABLE_RC: { OperandShape s; s.rd = def(G); s.imm = true; s.size = true; s.flags = true; return s; }
        // PSHUFD : XMM rd-def, XMM rs1-use, imm8. Non-RMW. The first
        // imm-using op in the asm-body surface ; opshape captures the
        // imm slot via `s.imm = true`. PSHUFLW / PSHUFHW share the same
        // shape, differing only in encoding prefix.
        case Op::PSHUFD_RI:
        case Op::PSHUFLW_RI:
        case Op::PSHUFHW_RI:
        // The per-lane shifts by imm8: the same non-RMW shape as PSHUFD_RI, the lane in the
        // op, the vector width in `size`.
        case Op::VPSLLW_RRI: case Op::VPSLLD_RRI: case Op::VPSLLQ_RRI:
        case Op::VPSRLW_RRI: case Op::VPSRLD_RRI: case Op::VPSRLQ_RRI:
        case Op::VPSRAW_RRI: case Op::VPSRAD_RRI: case Op::VPSRAQ_RRI:
        // VROUNDPS/PD : same 2-op RR + imm8 shape.
        // Encoded through a different FasmKind (AVX_2OP_RRI, ymm probe)
        // but the operand topology is identical.
        case Op::VROUNDPS_RI:
        case Op::VROUNDPD_RI:
        case Op::VPERMPD_RRI:
        case Op::VPSHUFD_RI:
        // ROUNDSS/SD scalar (SSE4.1) : same 2-op RR + imm8 non-RMW shape.
        // Encoded via PALIGNR_RI FasmKind (both share the 3-byte-opcode
        // 66 0F 3A xx family) but PALIGNR is RMW and these aren't ; hence
        // the non-RMW opshape lives here rather than in the PALIGNR case.
        case Op::ROUNDSS_RRI:
        case Op::ROUNDSD_RRI: {
            OperandShape s; s.rd = def(X); s.rs1 = use(X); s.imm = true; s.size = true; return s;
        }
        // VBLENDVPS / VBLENDVPD : 4 XMM/YMM operands
        // (rd, rs1, rs2, rs3=mask). No literal imm at the IR level ;
        // the emitter synthesizes the trailing imm8 from rs3 via
        // kMaskInImm4.
        case Op::VBLENDVPS_RR:
        case Op::VBLENDVPD_RR:
        case Op::VPBLENDVB_RR: {
            OperandShape s;
            s.rd = def(X); s.rs1 = use(X); s.rs2 = use(X); s.rs3 = use(X);
            s.size = true;
            return s;
        }
        // BMI VEX 3-op GPR family : `rd = rs1 OP rs2`,
        // non-RMW, all three distinct. Same shape as the regular 3-addr
        // GPR arith (rdRs1Rs2(G, G, G, true)).
        case Op::ANDN_RR:
        case Op::PEXT_RR: case Op::PDEP_RR:
        case Op::SHLX_RR: case Op::SHRX_RR: case Op::SARX_RR:
        case Op::BZHI_RR: {
            // `size` so a 32-bit form keeps its width across a pmod round trip.
            auto s = rdRs1Rs2(G, G, G, true); s.size = true; return s;
        }
        // BLSR : 2-op `blsr rd, rs1` -- rd = rs1 & (rs1-1). Pure dest,
        // writes flags (ZF/CF). Same 2-addr GPR shape as a MOVX-style
        // unary-with-source ; rd = def, rs1 = use.
        case Op::BLSR_RR: {
            // `size`: else `blsr eax, eax` reads back from a pmod as `blsr rax, rax`.
            auto s = rdRs1(G, G, true); s.size = true; return s;
        }
        // PALIGNR : RMW XMM with imm8. Same shape as the SSE arith RMW
        // ops (rdRs1Rs2(X,X,X) with flags) plus the imm slot.
        case Op::PALIGNR_RI: {
            auto s = rdRs1Rs2(X, X, X, true); s.imm = true; return s;
        }
        // SSE2 imm8 shift family : single-reg RMW with imm8. Phorm IR
        // has `rd` (the operand register) + `rs1` (mirror for the RMW
        // form) + imm. No rs2.
        case Op::PSLLDQ_RI: case Op::PSRLDQ_RI:
        case Op::PSLLW_RI:  case Op::PSRLW_RI:  case Op::PSRAW_RI:
        case Op::PSLLD_RI:  case Op::PSRLD_RI:  case Op::PSRAD_RI:
        case Op::PSLLQ_RI:  case Op::PSRLQ_RI: {
            auto s = rdRs1(X, X, true); s.imm = true; return s;
        }
        case Op::MOVX_RR: {
            OperandShape s; s.rd = def(G); s.rs1 = use(G); s.size = true; s.flags = true; return s;
        }
        // BMI1 single-source GPR ops (rd = TZCNT(rs1)). Same shape as
        // MOVX_RR (single GPR def + single GPR use) but no flags param
        // (TZCNT does set flags in hardware ; we don't model EFLAGS as
        // an IR operand for these and the pipeline doesn't depend on
        // it). Size is implicit-64 ; size=true keeps the field present
        // for the encoder's REX.W bit but is always 8.
        case Op::TZCNT_RR:
        // POPCNT/LZCNT have the same shape as TZCNT
        // (BMI single-source GPR : rd = OP(rs1), implicit-64).
        case Op::POPCNT_RR:
        case Op::LZCNT_RR: {
            OperandShape s; s.rd = def(G); s.rs1 = use(G); s.size = true; return s;
        }

        // ENC_RS1
        case Op::PUSH_R: { OperandShape s; s.rs1 = use(G); return s; }

        // ENC_RD_RS1_SIZED : a narrow register move (`mov cl, al`) keeps its width across
        // a pmod round trip; unsized, it would read back as `mov rcx, rax`.
        case Op::MOV_RR: { OperandShape s; s.rd = def(G); s.rs1 = use(G); s.size = true; return s; }
        // A swap: each operand is read and written; flags untouched.
        case Op::XCHG_RR: { OperandShape s; s.rd = useDef(G); s.rs1 = useDef(G); s.size = true; return s; }

        // ENC_RD_RS1_RS2_SIZED : 3-addr int arith / shift / div / cmp / test
        case Op::ADD_RR: case Op::SUB_RR: case Op::IMUL_RR:
        case Op::IDIV_RR: case Op::IMOD_RR: case Op::UDIV_RR: case Op::UMOD_RR:
        case Op::SMULH_RR: case Op::UMULH_RR:
        case Op::AND_RR: case Op::OR_RR: case Op::XOR_RR:
        case Op::SHL_RR: case Op::SHR_RR: case Op::SAR_RR: case Op::ROL_RR: case Op::ROR_RR: {
            OperandShape s; s.rd = def(G); s.rs1 = use(G); s.rs2 = use(G); s.size = true; s.flags = true; return s;
        }
        case Op::CMP_RR: case Op::TEST_RR: case Op::BT_RR: {
            // compares: rd is NOT a def (the flags are); rs1/rs2 are the operands.
            OperandShape s; s.rs1 = use(G); s.rs2 = use(G); s.size = true; s.flags = true; return s;
        }

        // ENC_RD_IMM_SIZED : `mov eax, -1` zero-extends; unsized it would read back as
        // `mov rax, -1`, a different upper half.
        case Op::MOV_RI: { OperandShape s; s.rd = def(G); s.imm = true; s.size = true; return s; }

        // ENC_RD_RS1_IMM_SIZED : 3-addr int arith-with-imm + SSE-with-FP-const
        case Op::ADD_RI: case Op::SUB_RI: case Op::IMUL_RI:
        case Op::AND_RI: case Op::OR_RI: case Op::XOR_RI:
        case Op::SHL_RI: case Op::SHR_RI: case Op::SAR_RI: case Op::ROL_RI: case Op::ROR_RI:
        case Op::ADC_RI: {   // same shape as ADD_RI
            OperandShape s; s.rd = def(G); s.rs1 = use(G); s.imm = true; s.size = true; s.flags = true; return s;
        }
        case Op::ADDSD_RM: case Op::SUBSD_RM: case Op::MULSD_RM: case Op::DIVSD_RM:
        case Op::ADDSS_RM: case Op::SUBSS_RM: case Op::MULSS_RM: case Op::DIVSS_RM:
        case Op::VADDSD_RC: case Op::VSUBSD_RC: case Op::VMULSD_RC: case Op::VDIVSD_RC:
        case Op::VADDSS_RC: case Op::VSUBSS_RC: case Op::VMULSS_RC: case Op::VDIVSS_RC:
        // The pool-constant VFMADD forms: rd, rs1, the constant's bits in imm.
        case Op::VFMADD213SD_RC: case Op::VFMADD213SS_RC:
        case Op::VFMADD231SD_RC: case Op::VFMADD231SS_RC: {
            // (The packed ones on a vector pool entry, readsVectorPoolConst, take the same slots
            // above the switch.)
            OperandShape s; s.rd = def(X); s.rs1 = use(X); s.imm = true; s.size = true; s.flags = true; return s;
        }
        // A broadcast pool constant: rd alone, the bits in imm, the vector's width in size; a
        // scalar one the same.
        case Op::VBROADCASTSD_RC: case Op::VBROADCASTSS_RC:
        case Op::VMOVSD_RC: case Op::VMOVSS_RC: {
            OperandShape s; s.rd = def(X); s.imm = true; s.size = true; s.flags = true; return s;
        }
        // Load-fused SSE arith with a general memory operand: XMM rd (accumulator
        // def) + XMM rs1 (accumulator src) + GPR rs2 (base) + GPR rs3 (index).
        // The GPR address operands MUST be uses so regalloc keeps them live.
        case Op::ADDSD_RM_MEM: case Op::SUBSD_RM_MEM:
        case Op::MULSD_RM_MEM: case Op::DIVSD_RM_MEM:
        // Single-precision siblings, identical shape.
        case Op::ADDSS_RM_MEM: case Op::SUBSS_RM_MEM:
        case Op::MULSS_RM_MEM: case Op::DIVSS_RM_MEM:
        // Memory-operand scalar FMA. Same shape
        // as ADDSS_RM_MEM etc. (rd XMM dst/accumulator, rs1 XMM src,
        // rs2 GPR base, rs3 GPR index). RMW-ness tracked in
        // isReadModifyWrite (rd is both def and 3rd FMA source).
        case Op::VFMADD213SS_RM_MEM: case Op::VFMADD213SD_RM_MEM:
        case Op::VFMADD231SS_RM_MEM: case Op::VFMADD231SD_RM_MEM:
        case Op::VFMADD132SD_RM_MEM:
        case Op::VFMSUB213SS_RM_MEM: case Op::VFMSUB213SD_RM_MEM:
        case Op::VFMSUB231SS_RM_MEM: case Op::VFMSUB231SD_RM_MEM:
        case Op::VFMADD213PD_RM_MEM: case Op::VFMADD213PS_RM_MEM:   // packed: width in size
        case Op::VFMADD231PD_RM_MEM: case Op::VFMADD231PS_RM_MEM:
        case Op::VFMADD132PD_RM_MEM:
        case Op::VFMSUB213PD_RM_MEM: case Op::VFMSUB213PS_RM_MEM:
        case Op::VFMSUB231PD_RM_MEM: case Op::VFMSUB231PS_RM_MEM:
        case Op::VFNMADD231PD_RM_MEM: case Op::VFNMADD231PS_RM_MEM:
        case Op::VFNMADD213SS_RM_MEM: case Op::VFNMADD213SD_RM_MEM:
        case Op::VFNMADD231SS_RM_MEM: case Op::VFNMADD231SD_RM_MEM:
        case Op::VFNMADD213PD_RM_MEM: case Op::VFNMADD213PS_RM_MEM:
        case Op::VPDPBUSD_RM_MEM:
        // VEX 3-op scalar SSE with memory source. Same slot shape as
        // the legacy 2-op ADDSD_RM_MEM.. family (rd XMM def, rs1 XMM
        // src, rs2/rs3 GPR base+index) but NOT RMW -- `xd = xs1 <op>
        // mem` writes rd purely (rs1 is preserved). Absence from
        // isReadModifyWrite is what distinguishes them for regalloc.
        case Op::VMULSS_RM_MEM: case Op::VMULSD_RM_MEM:
        case Op::VADDSS_RM_MEM: case Op::VADDSD_RM_MEM:
        case Op::VSUBSS_RM_MEM: case Op::VSUBSD_RM_MEM:
        case Op::VDIVSS_RM_MEM: case Op::VDIVSD_RM_MEM: {
            OperandShape s;
            s.rd = def(X); s.rs1 = use(X); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.flags = true; return s;
        }
        // The fused multiply-add pseudos: rd = rs2 * rs3 +/- rs1, three XMM sources
        // (rs1 the addend, tied to rd). rs3 makes it the ENC_ARITH_RM wire form, which
        // round-trips every register; scale and disp are carried and stay zero.
        case Op::FMA_SD_RRR: case Op::FMA_SS_RRR:
        case Op::FMS_SD_RRR: case Op::FMS_SS_RRR:
        case Op::FMA_PD_RRR: case Op::FMA_PS_RRR:     // packed: the width in size
        case Op::FMS_PD_RRR: case Op::FMS_PS_RRR:
        case Op::FNMA_SD_RRR: case Op::FNMA_SS_RRR: case Op::FNMA_PD_RRR: case Op::FNMA_PS_RRR: {
            OperandShape s;
            s.rd = def(X); s.rs1 = use(X); s.rs2 = use(X); s.rs3 = use(X);
            s.size = true; s.flags = true; return s;
        }
        // The two-table permute pseudos: rd = the tables (rs2, rs3) by index rs1.
        case Op::PERMT2_PD_RRR: case Op::PERMT2_PS_RRR: {
            OperandShape s;
            s.rd = def(X); s.rs1 = use(X); s.rs2 = use(X); s.rs3 = use(X);
            s.size = true; return s;
        }
        // ... with a pool constant: the addend (RCA, multiplicands in rs2/rs3, the
        // ENC_ARITH_RM_IMM wire form) or a multiplicand (RCM, addend rs1, the other
        // multiplicand rs2). The constant's bits ride in imm.
        case Op::FMA_SD_RCA: case Op::FMA_SS_RCA: case Op::FMA_PD_RCA: case Op::FMA_PS_RCA: {   // packed: width in size
            OperandShape s;
            s.rd = def(X); s.rs2 = use(X); s.rs3 = use(X);
            s.imm = true; s.size = true; s.flags = true; return s;
        }
        case Op::FMA_SD_RCM: case Op::FMA_SS_RCM: case Op::FMA_PD_RCM: case Op::FMA_PS_RCM: {
            OperandShape s;
            s.rd = def(X); s.rs1 = use(X); s.rs2 = use(X);
            s.imm = true; s.size = true; s.flags = true; return s;
        }
        // AVX2 PACKED 256-bit compare/logic with a memory source : same
        // rd/rs1/rs2/rs3 topology as the scalar RM_MEM arith above (rd YMM
        // def, rs1 YMM src = VEX.vvvv, rs2 GPR base, rs3 GPR index) -- the
        // 256-bit width lives in the encoding (VEX.L), not the shape. The
        // `disp`/`scale` flags mark this a memory-form row so
        // resolveAsmMnemonic routes `vpcmpeqb ymm,ymm,[mem]` here (and the
        // register-only `vpcmpeqb ymm,ymm,ymm` to VPCMPEQB_RR). Non-RMW :
        // `rd = rs1 CMPEQ/OR mem` is pure-write.
        case Op::VPCMPEQB_RM_MEM: case Op::VPOR_RM_MEM:
        case Op::VADDPD_RM_MEM: case Op::VSUBPD_RM_MEM: case Op::VMULPD_RM_MEM: case Op::VADDPS_RM_MEM:
        case Op::VSUBPS_RM_MEM: case Op::VMULPS_RM_MEM:
        case Op::VPAND_RM_MEM: case Op::VPXOR_RM_MEM: case Op::VPADDQ_RM_MEM: case Op::VPSUBQ_RM_MEM:
        case Op::VPCMPGTQ_RM_MEM:
        case Op::VPMADDUBSW_RM_MEM: case Op::VPMADDWD_RM_MEM:
        case Op::VPACKSSWB_RM_MEM: case Op::VPACKSSDW_RM_MEM:
        case Op::VPACKUSWB_RM_MEM: case Op::VPACKUSDW_RM_MEM: case Op::VANDNPS_RM_MEM:
        case Op::VMOVHPD_RM_MEM: case Op::VPERMD_RM_MEM:
        case Op::VMASKMOVPD_RM: case Op::VMASKMOVPS_RM:
        case Op::VPMASKMOVD_RM: case Op::VPMASKMOVQ_RM: {
            OperandShape s;
            s.rd = def(X); s.rs1 = use(X); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; return s;
        }
        // A compare into k with its second operand in memory: the k, the register operand, the
        // address, the predicate.
        case Op::VPCMPQ_KRMI: case Op::VPCMPUQ_KRMI: case Op::VPCMPD_KRMI: case Op::VPCMPUD_KRMI:
        case Op::VPCMPB_KRMI: case Op::VPCMPUB_KRMI: case Op::VCMPPD_KRMI: case Op::VCMPPS_KRMI: {
            OperandShape s;
            s.rd = def(K); s.rs1 = use(X); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.imm = true; return s;
        }
        // VINSERTF128 from memory: the same, the imm8 picking the half.
        case Op::VINSERTF128_RM_MEM: {
            OperandShape s;
            s.rd = def(X); s.rs1 = use(X); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.imm = true; return s;
        }
        // UCOMISS/UCOMISD memory-operand form : SAME rs1/rs2/rs3
        // topology as the arith _RM_MEM ops above (rs1 = XMM src, rs2 =
        // GPR base, rs3 = GPR index, +disp/scale) but PURE COMPARE --
        // no rd def ; flag_defs=1 in instr_table sets ZF/PF/CF and does
        // not touch any register. Split from the arith case group so
        // regalloc doesn't see a phantom XMM def.
        case Op::UCOMISS_RM_MEM: case Op::UCOMISD_RM_MEM: {
            OperandShape s;
            s.rs1 = use(X); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.flags = true; return s;
        }

        // ENC_RS1_IMM_SIZED : sized cmp/test against imm
        case Op::CMP_RI: case Op::TEST_RI: {
            OperandShape s; s.rs1 = use(G); s.imm = true; s.size = true; s.flags = true; return s;
        }

        // ENC_MEM : `lea rd, [rs1(base) + rs2(index)*scale + disp]`.
        // rs2 + scale are the SIB half and MUST be in the shape: the shape is
        // what the .pmod serializer derives its encoding from, so omitting them
        // silently drops the index and scale on the module round-trip: `lea
        // r8,[rdx+rdx*2]` would come back from a .pmod as `lea r8,[rdx]`, and
        // `lea rdx,[rdx+rdx*4]` as an identity a later pass deletes -- a
        // wrong-answer miscompile of any imported function using the x*3/5/9
        // LEA strength-reduction rule.
        case Op::LEA_R: {
            OperandShape s;
            s.rd = def(G); s.rs1 = use(G); s.rs2 = use(G);
            s.disp = true; s.scale = true; s.size = true;
            return s;
        }

        // ENC_BLOCK : conditional/unconditional jumps
        case Op::X86_JMP: case Op::X86_JE: case Op::X86_JNE: case Op::X86_JL:
        case Op::X86_JLE: case Op::X86_JG: case Op::X86_JGE: case Op::X86_JB:
        case Op::X86_JBE: case Op::X86_JA: case Op::X86_JAE: case Op::X86_JS: case Op::X86_JNS: {
            OperandShape s; s.blockTarget = true; return s;
        }

        // ENC_ARITH_RM, XMM-valued: an XMM loaded from or stored to [rs1 / rd + rs2*sc + disp].
        // The op fixes the value's register file, so the shape says so: a load's rd and a
        // store's rs1 are XMM, the address registers GPR. Shared with the integer moves below,
        // the value's class would be Dynamic, read off the register alone -- and an op rewritten
        // to one of these (SRA's split copy) would take its file from whatever register it held.
        case Op::MOVSD_RM: case Op::MOVSS_RM: case Op::VMOVSD_RM: case Op::VMOVSS_RM:
        case Op::MOVAPD_RM: case Op::MOVAPS_RM: case Op::VMOVAPD_RM: case Op::VMOVAPS_RM:
        case Op::VMOVUPD_RM: case Op::VMOVUPS_RM: case Op::MOVUPS_RM: case Op::MOVUPD_RM:
        case Op::MOVDQA_RM: case Op::MOVDQU_RM: case Op::VMOVDQA_RM: case Op::VMOVDQU_RM: case Op::VMOVDQU8_RM:
        case Op::VBROADCASTSS_RM: case Op::VBROADCASTSD_RM: case Op::VBROADCASTI128_RM:
        case Op::VPMOVZXBD_RM: case Op::VPMOVSXBD_RM: case Op::VPMOVZXDQ_RM: case Op::VPMOVSXDQ_RM:
        case Op::VPMOVZXBQ_RM: case Op::VPMOVSXBQ_RM:
        case Op::VPMOVZXWD_RM: case Op::VPMOVSXWD_RM: case Op::VPMOVZXWQ_RM: case Op::VPMOVSXWQ_RM:
        case Op::VPMOVZXBD_X_RM: case Op::VPMOVSXBD_X_RM: case Op::VCVTPH2PS_RM:
        case Op::VCVTDQ2PD_RM: {
            OperandShape s;
            s.rd = def(X); s.rs1 = use(G); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.flags = true; return s;
        }
        case Op::MOVSD_MR: case Op::MOVSS_MR: case Op::VMOVSD_MR: case Op::VMOVSS_MR:
        case Op::MOVAPD_MR: case Op::MOVAPS_MR: case Op::VMOVAPD_MR: case Op::VMOVAPS_MR:
        case Op::VMOVUPD_MR: case Op::VMOVUPS_MR: case Op::MOVUPS_MR: case Op::MOVUPD_MR:
        case Op::MOVDQA_MR: case Op::MOVDQU_MR: case Op::VMOVDQA_MR: case Op::VMOVDQU_MR: case Op::VMOVDQU8_MR: {
            // rd is the base: the role stays the shared case's (only presence matters to the
            // wire form; InstrAccess resolves a store's dataflow), its class GPR.
            OperandShape s;
            s.rd = def(G); s.rs1 = use(X); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.flags = true; return s;
        }
        // VCVTPS2PH to memory: a store's shape, the imm8 rounding.
        case Op::VCVTPS2PH_MRI: {
            OperandShape s;
            s.rd = def(G); s.rs1 = use(X); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.imm = true; s.flags = true; return s;
        }
        // ENC_ARITH_RM : memory loads/stores + indexed RMW (full SIB wire form)
        case Op::MOV_RM: case Op::MOVX_RM: case Op::MOV_MR:
        case Op::VCVTTSD2SI_RM:
        case Op::ADD_RM: case Op::SUB_RM: case Op::IMUL_RM:
        case Op::AND_RM: case Op::OR_RM: case Op::XOR_RM:
        // BT_MR : store-shaped bit-test. rd = bit-string base (is_rd_use,
        // no def -- resolved via InstrDesc columns), rs1 = bit-index reg,
        // rs2/rs3 = mem index ; writes CF (flags already set below).
        // CMP_MR : identical wire shape -- rd = mem base, rs1 = the register
        // compared AGAINST it, rs2/rs3 = index ; writes all flags, nothing else.
        case Op::CMP_MR:
        case Op::BT_MR: {
            // Wire form carries rd, rs1, rs2(base/index), rs3(index), disp, scale,
            // size, flags. Dataflow roles are resolved per-instruction (load vs
            // store, which slots are non-NO_REG); for parity only presence matters.
            // Every register here is a GPR (the XMM-valued moves have their own cases above).
            OperandShape s;
            s.rd = def(G); s.rs1 = use(G); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.flags = true; return s;
        }
        // Memory-destination ALU + atomic RMW : `<mn> [rd + rs2*sc + disp], rs1`.
        // Same wire form as BT_MR (base in rd, register operand in rs1, optional
        // index in rs2/rs3) -- the store-shaped family.
        //
        // rd is use(G), NOT def: it is the memory BASE, and the architectural
        // destination is the memory it points at, not the register.
        //
        // rs1 differs across the family. For the plain ALU rows it is a pure
        // use. For XADD and CMPXCHG the instruction WRITES it back (xadd returns
        // the pre-add value; cmpxchg loads the current value into RAX when the
        // compare fails), so it is def+use -- declaring it use-only would let the
        // allocator treat the old value as still live in that register.
        case Op::ADD_MR: case Op::SUB_MR: case Op::AND_MR:
        case Op::OR_MR:  case Op::XOR_MR: {
            OperandShape s;
            s.rd = use(G); s.rs1 = use(G); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.flags = true; return s;
        }
        // VSIB gathers: rd the vector loaded, rs1 the mask (VEX.vvvv; the gather
        // zeroes it, so read then written), rs2 the base GPR, rs3 the VSIB index -- a
        // VECTOR of offsets, which the _RM loads' shape would call a GPR. SIZED: VEX.L.
        case Op::VGATHERDPS_RM: case Op::VGATHERDPD_RM: case Op::VGATHERQPD_RM: case Op::VPGATHERDD_RM: {
            OperandShape s;
            s.rd = def(X); s.rs1 = useDef(X); s.rs2 = use(G); s.rs3 = use(X);
            s.disp = true; s.scale = true; s.size = true; return s;
        }
        // The EVEX gathers: the mask is the k write mask (InstrCore::mask), no rs1.
        case Op::VGATHERDPS_K: case Op::VGATHERDPD_K: case Op::VGATHERQPD_K: case Op::VPGATHERDD_K: {
            OperandShape s;
            s.rd = def(X); s.rs2 = use(G); s.rs3 = use(X);
            s.disp = true; s.scale = true; s.size = true; return s;
        }
        // Masked stores: the store form `[rd + rs2*sc + disp]` of the vector rs1, the mask
        // a vector in rs3. SIZED: VEX.L is `size`.
        case Op::VMASKMOVPD_MR: case Op::VMASKMOVPS_MR:
        case Op::VPMASKMOVD_MR: case Op::VPMASKMOVQ_MR: {
            OperandShape s;
            s.rd = use(G); s.rs1 = use(X); s.rs2 = use(G); s.rs3 = use(X);
            s.disp = true; s.scale = true; s.size = true; return s;
        }

        // Memory-destination IMMEDIATE: no register SOURCE at all. rd is the
        // mem base (a USE -- it supplies the address, it is not written), rs2 /
        // rs3 the index, and the value is the immediate. MOV_MI writes memory
        // and leaves flags alone; CMP_MI writes flags and leaves memory alone.
        // rs1 stays NO_REG, which is what distinguishes this shape from the
        // _MR family for resolveAsmMnemonic's operand matching.
        // ADD_MI / SUB_MI join them: identical operand shape, and like CMP_MI
        // they write flags -- unlike it they also WRITE the addressed memory.
        // That difference is invisible in the operand shape (no register is
        // defined either way) and lives in the table row's is_no_def instead.
        case Op::MOV_MI: case Op::CMP_MI:
        case Op::ADD_MI: case Op::SUB_MI: case Op::OR_MI: {
            OperandShape s;
            s.rd = use(G); s.rs2 = use(G); s.rs3 = use(G);
            s.imm = true; s.disp = true; s.scale = true; s.size = true;
            s.flags = (op != Op::MOV_MI);
            return s;
        }
        case Op::XADD_MR: case Op::CMPXCHG_MR: case Op::XCHG_MR: {
            OperandShape s;
            s.rd = use(G); s.rs1 = useDef(G); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true;
            // XCHG is the one that does not touch flags -- it is a pure swap.
            s.flags = (op != Op::XCHG_MR);
            return s;
        }

        // Fences : no operands at all. The effect is on memory ordering, which
        // the register model cannot represent -- has_side_effects in the
        // InstrDesc row is what keeps them alive through DCE.
        case Op::MFENCE: case Op::LFENCE: case Op::SFENCE: case Op::PAUSE: {
            OperandShape s; return s;
        }

        // Prefetches : a load's address slots (base rs1, index rs2) and no rd.
        case Op::PREFETCHT0_M: case Op::PREFETCHT1_M: case Op::PREFETCHT2_M: case Op::PREFETCHNTA_M: {
            OperandShape s;
            s.rs1 = use(G); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.flags = true; return s;
        }

        case Op::CMP_RM: case Op::TEST_RM: {
            // Like ARITH_RM but rd is unused (flag-only writers) ; rs1 is
            // the surviving GPR operand, rs2/rs3 are the memory base/index.
            OperandShape s;
            s.rs1 = use(G); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.flags = true; return s;
        }

        // ENC_RD_RS1_FLAGS : genuine 2-addr copies / moves / converts
        case Op::COPY:        return rdRs1(D, D, true);
        case Op::MOVSD_RR:    return rdRs1(X, X, true);
        case Op::MOVSS_RR:    return rdRs1(X, X, true);
        case Op::SQRTSD_RR:   return rdRs1(X, X, true);
        case Op::SQRTSS_RR:   return rdRs1(X, X, true);
        case Op::MOVAPD_RR:   return rdRs1(X, X, true);
        case Op::MOVAPS_RR:   return rdRs1(X, X, true);
        case Op::VMOVAPD_RR:  return rdRs1(X, X, true);
        case Op::VMOVDDUP_RR: return rdRs1(X, X, true);   // its width the size's: dups per 128-bit lane
        // SIZED: the 256-bit copy finalizeYmmFunction writes carries size 32.
        case Op::VMOVAPS_RR:  { auto s = rdRs1(X, X, true); s.size = true; return s; }
        case Op::VMOVUPD_RR:  return rdRs1(X, X, true);
        case Op::VMOVUPS_RR:  return rdRs1(X, X, true);
        case Op::MOVUPS_RR:   return rdRs1(X, X, true);
        case Op::MOVUPD_RR:   return rdRs1(X, X, true);
        case Op::MOVDQA_RR:   return rdRs1(X, X, true);
        case Op::MOVDQU_RR:   return rdRs1(X, X, true);
        case Op::VMOVDQA_RR:  return rdRs1(X, X, true);
        case Op::VMOVDQU_RR:  return rdRs1(X, X, true);
        case Op::VBROADCASTSS_RR: { auto s = rdRs1(X, X, true); s.size = true; return s; }
        case Op::VBROADCASTSD_RR: { auto s = rdRs1(X, X, true); s.size = true; return s; }
        case Op::VPMOVZXDQ_RR: case Op::VPMOVSXDQ_RR: case Op::VCVTDQ2PD_RR: {
            auto s = rdRs1(X, X, true);
            s.size = true;
            return s;
        }
        // AVX2 byte broadcast : ymm dest, xmm src -- shape mirrors
        // VBROADCASTSS/SD. Encoder + prephorm distinguish xmm-src from
        // ymm-src by the mnemonic width the row's FasmKind probes with.
        // SIZED: compiler-built ones (the mask-build idiom) choose VEX.128 /
        // VEX.256 by `size`, which a module's IR must carry.
        case Op::VPBROADCASTB_RR: case Op::VPBROADCASTW_RR: case Op::VPBROADCASTD_RR: {
            auto s = rdRs1(X, X, true); s.size = true; return s;
        }
        // AVX2 packed integer 3-op family -- same 3-addr
        // (rd, rs1, rs2) shape as the AVX FP arith ops. All non-RMW. SIZED, as
        // the broadcast above: VEX.L is `size` (16 = xmm, 32 = ymm).
        case Op::VPADDB_RR: case Op::VPADDW_RR:
        case Op::VPADDD_RR: case Op::VPADDQ_RR:
        case Op::VPSUBB_RR: case Op::VPSUBW_RR:
        case Op::VPSUBD_RR: case Op::VPSUBQ_RR:
        case Op::VPMULLW_RR: case Op::VPMULLD_RR:
        case Op::VPMADDUBSW_RR: case Op::VPMADDWD_RR:
        case Op::VPACKSSWB_RR: case Op::VPACKSSDW_RR:
        case Op::VPACKUSWB_RR: case Op::VPACKUSDW_RR:
        case Op::VPSHUFB_RR:
        case Op::VPAND_RR:  case Op::VPANDN_RR:
        case Op::VPOR_RR:   case Op::VPXOR_RR:
        case Op::VPCMPEQB_RR: case Op::VPCMPEQW_RR:
        case Op::VPCMPEQD_RR: case Op::VPCMPEQQ_RR:
        case Op::VPCMPGTB_RR: case Op::VPCMPGTW_RR:
        case Op::VPCMPGTD_RR: case Op::VPCMPGTQ_RR:
        // Vectorization's unsigned-byte and lane ops: the same 3-op shape.
        case Op::VPMINUB_RR: case Op::VPMAXUB_RR: case Op::VPSUBUSB_RR:
        case Op::VUNPCKHPD_RR: case Op::VUNPCKLPD_RR:
        case Op::VUNPCKLPS_RR: case Op::VUNPCKHPS_RR: case Op::VPERMD_RR:
        case Op::VPMULUDQ_RR: case Op::VPMULDQ_RR: case Op::VPMULQ_RR:
        case Op::VPMAXSD_RR: case Op::VPMINSD_RR: case Op::VPMAXUD_RR: case Op::VPMINUD_RR:
        case Op::VPMAXSQ_RR: case Op::VPMINSQ_RR: case Op::VPMAXUQ_RR: case Op::VPMINUQ_RR:
        // The selects by a k register (always masked: the mask slot is InstrCore::mask).
        case Op::VBLENDMPD_RR: case Op::VBLENDMPS_RR: case Op::VPBLENDMQ_RR: case Op::VPBLENDMD_RR:
        case Op::VPBLENDMB_RR: {
            auto s = rdRs1Rs2(X, X, X, true);
            s.size = true;
            return s;
        }
        // Compares into a k register: two vectors and the predicate.
        case Op::VPCMPQ_KRRI: case Op::VPCMPUQ_KRRI: case Op::VPCMPD_KRRI: case Op::VPCMPUD_KRRI:
        case Op::VPCMPB_KRRI: case Op::VPCMPUB_KRRI:
        case Op::VCMPPD_KRRI: case Op::VCMPPS_KRRI: {
            auto s = rdRs1Rs2(K, X, X, true); s.imm = true; s.size = true; return s;
        }
        // A mask as a vector of all-ones lanes.
        case Op::VPMOVM2Q_RK: case Op::VPMOVM2D_RK: {
            auto s = rdRs1(X, K, true); s.size = true; return s;
        }
        // A mask's lanes moved to the bottom (the mask slot is InstrCore::mask).
        case Op::VPCOMPRESSD_RR: case Op::VPCOMPRESSQ_RR: {
            auto s = rdRs1(X, X, true); s.size = true; return s;
        }
        // VSHUFPS: 3-op plus imm8, sized.
        case Op::VSHUFPS_RRRI: case Op::VPBLENDD_RRRI:
        case Op::VPALIGNR_RRRI: case Op::VPERM2I128_RRRI: case Op::VPERM2F128_RRRI: case Op::VSHUFF64X2_RRRI:
        case Op::VCMPPD_RRRI: case Op::VCMPPS_RRRI: {
            auto s = rdRs1Rs2(X, X, X, true); s.imm = true; s.size = true; return s;
        }
        // VCMPSD / VCMPSS: the scalar 3-op plus a predicate imm8; always xmm, so unsized.
        // VROUNDSD / VROUNDSS: the same, the imm8 a rounding mode.
        case Op::VCMPSD_RRRI: case Op::VCMPSS_RRRI:
        case Op::VROUNDSD_RRRI: case Op::VROUNDSS_RRRI: {
            auto s = rdRs1Rs2(X, X, X, true); s.imm = true; return s;
        }
        // VEXTRACTF128: xmm <- one 128-bit half of a ymm, imm8 picks it; the 64X4s a ymm <- a zmm's;
        // VEXTRACTF32X4 an xmm <- one of a zmm's four 128-bit lanes. VCVTPS2PH: half its source's
        // width, the imm8 rounding.
        case Op::VCVTPS2PH_RRI:
        case Op::VEXTRACTF128_RRI: case Op::VEXTRACTI128_RRI:
        case Op::VEXTRACTI64X4_RRI: case Op::VEXTRACTF64X4_RRI: case Op::VEXTRACTF32X4_RRI: {
            OperandShape s; s.rd = def(X); s.rs1 = use(X); s.imm = true; s.size = true; return s;
        }
        // VINSERTF128: rs1 with one 128-bit half replaced by rs2, imm8 picks it; VINSERTF64X4 a
        // zmm's 256-bit half; VINSERTF32X4 one of a zmm's 128-bit lanes.
        case Op::VINSERTF128_RRRI: case Op::VINSERTF64X4_RRRI: case Op::VINSERTF32X4_RRRI: {
            auto s = rdRs1Rs2(X, X, X, true);
            s.imm = true;
            s.size = true;
            return s;
        }
        // VEX GPR->XMM: as MOVD_XR / MOVQ_XR.
        case Op::VMOVD_XR: case Op::VMOVQ_XR: {
            auto s = rdRs1(X, G, true); s.size = true; return s;
        }
        // Asymmetric-width packed float/double conversions. Both XMM at the
        // IR level ; the mnemonic + operand-slot Cls carries the width for
        // the encoder.
        case Op::VCVTPS2PD_RR: case Op::VCVTPH2PS_RR: {   // its 32-byte def's width in size, which a .pmod must keep
            auto s = rdRs1(X, X, true);
            s.size = true;
            return s;
        }
        case Op::VCVTPD2PS_RR: case Op::VCVTTPD2DQ_RR: {   // its 32-byte source's width in size (VEX.L), kept by a .pmod
            auto s = rdRs1(X, X, true);
            s.size = true;
            return s;
        }
        case Op::VSQRTPS_RR:
        case Op::VSQRTPD_RR: {   // its width in size (VEX.L), kept by a .pmod: a widened sqrt (asin's)
            auto s = rdRs1(X, X, true);
            s.size = true;
            return s;
        }
        case Op::VPABSD_RR: {   // width in size, like the other packed integer ops
            auto s = rdRs1(X, X, true);
            s.size = true;
            return s;
        }
        // The packed float / int32 conversions carry their width (16 or 32): the loop vectorizer
        // emits them at 32, and a .pmod must read that back.
        case Op::VCVTPS2DQ_RR: case Op::VCVTTPS2DQ_RR: {
            auto s = rdRs1(X, X, true);
            s.size = true;
            return s;
        }
        case Op::VCVTDQ2PS_RR: {
            // Explicit width=32 (ymm) so the #asm mnemonic resolver
            // routes `vcvtdq2ps xmm, xmm` to the XMM sub-row
            // (VCVTDQ2PS_XMM_RR) instead of matching this ymm row
            // first. Same disambig approach as CVTSI2SS r32 vs r64.
            auto s = rdRs1(X, X, true);
            s.rd.width = 32; s.rs1.width = 32;
            s.size = true;
            return s;
        }
        // Scalar XMM variant. Slot width=16 so the resolver picks
        // this row when the user types `vcvtdq2ps xmm, xmm` and the
        // width=32 (ymm) row above when the user types `vcvtdq2ps
        // ymm, ymm`.
        case Op::VCVTDQ2PS_XMM_RR: {
            auto s = rdRs1(X, X, true);
            s.rd.width = 16; s.rs1.width = 16; return s;
        }
        // `size` on the four GPR<->XMM moves: their width field round-trips exactly (without
        // it, a pmod reads it back as 8 whatever it was).
        case Op::MOVD_XR:     { auto s = rdRs1(X, G, true); s.size = true; return s; }
        case Op::MOVQ_XR:     { auto s = rdRs1(X, G, true); s.size = true; return s; }
        case Op::MOVD_RX:     { auto s = rdRs1(G, X, true); s.size = true; return s; }
        case Op::MOVQ_RX:     { auto s = rdRs1(G, X, true); s.size = true; return s; }
        case Op::VMOVD_RX: case Op::VMOVQ_RX: { auto s = rdRs1(G, X, true); s.size = true; return s; }
        // The opmask moves: all 64 bits, no flags.
        case Op::KMOVQ_KR: return rdRs1(K, G, false);
        case Op::KMOVQ_RK: return rdRs1(G, K, false);
        case Op::KMOVQ_KK: return rdRs1(K, K, false);
        // Mask logic, and the test of two masks' OR (flags only).
        case Op::KANDQ_KKK: case Op::KANDNQ_KKK: case Op::KORQ_KKK: case Op::KXORQ_KKK:
            return rdRs1Rs2(K, K, K, false);
        case Op::KNOTQ_KK: return rdRs1(K, K, false);
        case Op::KSHIFTRQ_KKI: case Op::KSHIFTLQ_KKI: {
            OperandShape s = rdRs1(K, K, false); s.imm = true; return s;
        }
        case Op::KORTESTB_KK: case Op::KORTESTW_KK: {
            OperandShape s; s.rs1 = use(K); s.rs2 = use(K); return s;
        }
        // Their memory forms: a k register loaded from or stored to [base + index*sc + disp],
        // the address registers GPR (the shape of VMOVSD_RM / VMOVSD_MR).
        case Op::KMOVQ_KM: {
            OperandShape s;
            s.rd = def(K); s.rs1 = use(G); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.flags = true; return s;
        }
        case Op::KMOVQ_MK: {
            OperandShape s;
            s.rd = def(G); s.rs1 = use(K); s.rs2 = use(G); s.rs3 = use(G);
            s.disp = true; s.scale = true; s.size = true; s.flags = true; return s;
        }
        // VPEXTRQ: as VMOVQ_RX, the imm8 picking the qword.
        case Op::VPEXTRQ_RRI: { auto s = rdRs1(G, X, true); s.imm = true; return s; }
        // Every CVT with a GPR operand declares `size`, both widths, so its width field
        // round-trips a pmod exactly (the r32 forms carry size 4 and read back as 8 without).
        // CVT r64 forms : GPR operand is 64-bit (REX.W). Setting the
        // Slot.width lets the #asm mnemonic resolver route
        // `cvtsi2ss xmm, rax` here and `cvtsi2ss xmm, eax` to the r32
        // variant below. With width 0 (any) the r32 case would
        // silently miscompile.
        case Op::CVTSI2SD_RR: {
            auto s = rdRs1(X, G, true); s.rs1.width = 8; s.size = true; return s;
        }
        case Op::CVTSI2SS_RR: {
            auto s = rdRs1(X, G, true); s.rs1.width = 8; s.size = true; return s;
        }
        case Op::CVTTSD2SI_RR: {
            auto s = rdRs1(G, X, true); s.rd.width = 8; s.size = true; return s;
        }
        case Op::CVTTSS2SI_RR: {
            auto s = rdRs1(G, X, true); s.rd.width = 8; s.size = true; return s;
        }
        case Op::CVTSD2SI_RR: {
            auto s = rdRs1(G, X, true); s.rd.width = 8; s.size = true; return s;
        }
        case Op::CVTSS2SI_RR: {
            auto s = rdRs1(G, X, true); s.rd.width = 8; s.size = true; return s;
        }
        // CVT r32 variants : Slot.width=4 on the GPR
        // slot ; the resolver picks these when the user typed a
        // 32-bit register.
        case Op::CVTSI2SD_R32_RR: {
            auto s = rdRs1(X, G, true); s.rs1.width = 4; s.size = true; return s;
        }
        case Op::CVTSI2SS_R32_RR: {
            auto s = rdRs1(X, G, true); s.rs1.width = 4; s.size = true; return s;
        }
        case Op::CVTTSD2SI_R32_RR: {
            auto s = rdRs1(G, X, true); s.rd.width = 4; s.size = true; return s;
        }
        case Op::CVTTSS2SI_R32_RR: {
            auto s = rdRs1(G, X, true); s.rd.width = 4; s.size = true; return s;
        }
        case Op::CVTSD2SI_R32_RR: {
            auto s = rdRs1(G, X, true); s.rd.width = 4; s.size = true; return s;
        }
        case Op::CVTSS2SI_R32_RR: {
            auto s = rdRs1(G, X, true); s.rd.width = 4; s.size = true; return s;
        }
        case Op::CVTSD2SS_RR: return rdRs1(X, X, true);
        case Op::CVTSS2SD_RR: return rdRs1(X, X, true);
        // The VEX twins: the same GPR widths; rs1 is the upper-lane source (VEX.vvvv) of the
        // 3-operand forms.
        case Op::VCVTSI2SD_RR: case Op::VCVTSI2SS_RR: {
            auto s = rdRs1Rs2(X, X, G, true); s.rs2.width = 8; s.size = true; return s;
        }
        case Op::VCVTSI2SD_R32_RR: case Op::VCVTSI2SS_R32_RR: {
            auto s = rdRs1Rs2(X, X, G, true); s.rs2.width = 4; s.size = true; return s;
        }
        case Op::VCVTTSD2SI_RR: case Op::VCVTSD2SI_RR:
        case Op::VCVTTSS2SI_RR: case Op::VCVTSS2SI_RR: {
            auto s = rdRs1(G, X, true); s.rd.width = 8; s.size = true; return s;
        }
        case Op::VCVTTSD2SI_R32_RR: case Op::VCVTSD2SI_R32_RR:
        case Op::VCVTTSS2SI_R32_RR: case Op::VCVTSS2SI_R32_RR: {
            auto s = rdRs1(G, X, true); s.rd.width = 4; s.size = true; return s;
        }
        case Op::VCVTSD2SS_RR: case Op::VCVTSS2SD_RR: return rdRs1Rs2(X, X, X, true);
        case Op::XORPS_RR: {
            // Zero idiom: rd is a pure def; rs1 is PRESENT (encoded) but its
            // value is irrelevant — not a dataflow use.
            OperandShape s; s.rd = def(X); s.rs1 = present(X); s.flags = true; return s;
        }
        case Op::VXORPS_ZERO_RR: {   // the same, with VEX.vvvv: rs2 present too
            OperandShape s; s.rd = def(X); s.rs1 = present(X); s.rs2 = present(X);
            s.flags = true; s.size = true; return s;
        }

        // ENC_RD_RS1_RS2_FLAGS : 3-addr SSE arith, UCOMI compares, AVX 3-op
        case Op::ADDSD_RR: case Op::SUBSD_RR: case Op::MULSD_RR: case Op::DIVSD_RR:
        case Op::ADDSS_RR: case Op::SUBSS_RR: case Op::MULSS_RR: case Op::DIVSS_RR:
        case Op::ADDPD_RR: case Op::SUBPD_RR: case Op::MULPD_RR: case Op::DIVPD_RR:
        case Op::ADDPS_RR: case Op::SUBPS_RR: case Op::MULPS_RR: case Op::DIVPS_RR:
        // Scalar FMA + scalar FMSUB :
        // same rdRs1Rs2 shape as packed FMA/FMSUB, RMW-ness tracked
        // in isReadModifyWrite.
        case Op::VFMADD213SS_RR: case Op::VFMADD213SD_RR:
        case Op::VFMADD231SS_RR: case Op::VFMADD231SD_RR:
        case Op::VFMSUB213SS_RR: case Op::VFMSUB213SD_RR:
        case Op::VFMSUB231SS_RR: case Op::VFMSUB231SD_RR:
        case Op::VFNMADD213SS_RR: case Op::VFNMADD213SD_RR:
        case Op::VFNMADD231SS_RR: case Op::VFNMADD231SD_RR:
        // AVX scalar sqrt : 3-op form
        // (rd = merge(rs1 upper, sqrt(rs2 low))). Not RMW -- rd is
        // pure-write ; rs1 provides upper lanes only.
        case Op::VSQRTSS_RR: case Op::VSQRTSD_RR:
        // 3-op VEX scalar SSE add/sub/mul/div. Same rdRs1Rs2
        // shape as VSQRTSS ; non-RMW (rd is pure-write, rs1 = src1 in
        // VEX.vvvv, rs2 = src2 in ModR/M rm ; rd.upper = rs1.upper).
        case Op::VMULSS_RRR: case Op::VMULSD_RRR:
        case Op::VADDSS_RRR: case Op::VADDSD_RRR:
        case Op::VSUBSS_RRR: case Op::VSUBSD_RRR:
        case Op::VDIVSS_RRR: case Op::VDIVSD_RRR:
        case Op::VMAXSD_RRR: case Op::VMINSD_RRR: case Op::VMAXSS_RRR: case Op::VMINSS_RRR: {
            // Plus size: the loop vectorizer's reduction combine stamps the element width
            // (4 for float), which a .pmod must keep.
            auto s = rdRs1Rs2(X, X, X, true);
            s.size = true;
            return s;
        }
        // SSE scalar+packed RMW ops with the same 3-addr (rd, rs1, rs2)
        // shape (XORPS_RR is upstream).
        PHORM_CASES_SSE_MINMAX_BITWISE_RR:
        case Op::PSADBW_RR:  // same XMM RMW shape
            return rdRs1Rs2(X, X, X, true);
        // VEX PACKED 3-op: the same topology, plus SIZE -- it picks VEX.128 or VEX.256
        // (encode_row's L bit), so a 32-byte op that lost it in a .pmod would come back
        // as a 128-bit one and do half the lanes.
        case Op::VADDPD_RR: case Op::VSUBPD_RR: case Op::VMULPD_RR: case Op::VDIVPD_RR:
        case Op::VADDPS_RR: case Op::VSUBPS_RR: case Op::VMULPS_RR: case Op::VDIVPS_RR:
        // YMM packed FP bitwise + MAX/MIN ; AVX_3OP_RR encoding.
        case Op::VANDPD_RR: case Op::VORPD_RR: case Op::VXORPD_RR:
        case Op::VANDPS_RR: case Op::VORPS_RR: case Op::VXORPS_RR: case Op::VANDNPS_RR:
        case Op::VMAXPD_RR: case Op::VMINPD_RR:
        case Op::VMAXPS_RR: case Op::VMINPS_RR:
        case Op::VPSADBW_RR:  // YMM 3-op non-RMW
        // FMA3 -- RMW-semantic (rd is BOTH read and written); the
        // shape reflects operand topology only, RMW-ness is isReadModifyWrite's.
        case Op::VFMADD213PS_RR: case Op::VFMADD213PD_RR:
        case Op::VFMADD231PS_RR: case Op::VFMADD231PD_RR:
        case Op::VFMSUB213PS_RR: case Op::VFMSUB213PD_RR:
        case Op::VFMSUB231PS_RR: case Op::VFMSUB231PD_RR:
        case Op::VFNMADD231PS_RR: case Op::VFNMADD231PD_RR:
        case Op::VFNMADD213PS_RR: case Op::VFNMADD213PD_RR:
        case Op::VPDPBUSD_RR:   // the byte dot product, rd its accumulator
        // The two-table permutes: the same RMW topology (rd the first table, or the index).
        case Op::VPERMT2PD_RR: case Op::VPERMT2PS_RR:
        case Op::VPERMI2PD_RR: case Op::VPERMI2PS_RR: {
            auto s = rdRs1Rs2(X, X, X, true); s.size = true; return s;
        }
        case Op::UCOMISD_RR: case Op::UCOMISS_RR:
        // VPTEST: the compares' shape at the vector's width (always 32 today).
        case Op::VPTEST_RR: {
            OperandShape s; s.rs1 = use(X); s.rs2 = use(X); s.flags = true; s.size = true; return s;
        }
        case Op::VUCOMISD_RR: case Op::VUCOMISS_RR: {
            // compares: no rd def, rs1/rs2 are the operands.
            OperandShape s; s.rs1 = use(X); s.rs2 = use(X); s.flags = true; return s;
        }

        // ---- JIT-only control transfers -------------------------------------
        // `call rd` (FF /2) and `jmp rd` (FF /4), per ir_ops.h. The target is
        // READ, never written, so rd is a USE -- the one place in this table
        // where rd is not a def.
        //
        // NOT serializable, deliberately: both are created after lowering (the
        // CALL / CALL_INDIRECT byte emitters decompose into MOV_RI + MOV_RM +
        // CALL_R; JMP_R comes from tail-call lowering) and must never reach the
        // .pmod writer. getInstrEncoding throws on !serializable and that throw
        // IS the guard enforcing it -- describing the operand must not remove it.
        case Op::CALL_R: case Op::JMP_R: {
            OperandShape s; s.rd = use(G); s.serializable = false; return s;
        }

        // ---- memory forms whose base is in RD --------------------------------
        // All five are `[rd + disp]` per ir_ops.h: push qword (FF /6),
        // stmxcsr (0F AE /3), ldmxcsr (0F AE /2), fnstcw (D9 /7), fldcw (D9 /5).
        // rd holds the ADDRESS and is read; none writes a register. Emitted only
        // by hand-built stubs (context switch, trampoline, marshal) through
        // emit_synth, so likewise not serializable.
        //
        // NOTE for anyone extending this: `mem_base_pos` on their kInstrTable
        // rows is still MemBasePos::None, so accessesMemory() and isMemStore()
        // both answer false for them. That is a SEPARATE defect, and it is NOT
        // fixed by setting the field: MemBasePos conflates position with
        // direction -- isMemStore() is DEFINED as "base in rd" -- yet fldcw and
        // ldmxcsr READ [rd+disp], and push reads [rd+disp] while writing [rsp].
        // Marking them Rd would trade a silent "touches no memory" for a silent
        // "stores here", which alias analysis consumes. Fixing it needs the enum
        // to separate position from direction, not a field assignment.
        case Op::PUSH_M: case Op::STMXCSR_M: case Op::LDMXCSR_M:
        case Op::FNSTCW_M: case Op::FLDCW_M: {
            OperandShape s; s.rd = use(G); s.disp = true; s.serializable = false;
            return s;
        }

        // ---- genuinely shapeless pseudo-ops ----------------------------------
        // ASM_BLOCK carries its payload out of band (inner instructions and
        // constraint operands), ASM_LABEL_DEF and ASM_ALIGN are position markers
        // inside one, UNINIT is a placeholder the pipeline eliminates. No register
        // slots, and none may be serialized.
        case Op::ASM_BLOCK: case Op::ASM_LABEL_DEF: case Op::ASM_ALIGN: case Op::UNINIT: {
            OperandShape s; s.serializable = false; return s;
        }

        // NUM_OPS is the enum's COUNT sentinel, not an instruction. It is listed
        // only so this switch stays exhaustive over the enumeration -- clang's
        // -Wswitch (which is -Werror on Linux) counts it, and MSVC does not
        // warn at all, so omitting it builds on Windows and breaks the Linux
        // build. It deliberately falls through to the throw below rather
        // than returning a shape: asking for the operand shape of the sentinel
        // is a caller bug, and the throw says so by name.
        case Op::NUM_OPS: break;

        // NO CATCH-ALL, deliberately. A `default:` here would return an empty,
        // non-serializable shape for any Op nobody listed -- telling every caller
        // "this instruction has no operands". For ops whose only emitters are
        // hand-built stubs that pass operands positionally, that stays invisible
        // until a consumer that does ask (#asm's mnemonic resolver, which binds
        // user operands against these slots) fails far from the cause. Transient
        // runtime ops (PHI, SPILL, RELOAD) are handled
        // by the OpRegistry ladder above this switch; one arriving here is a
        // real bug and deserves the throw.
    }
    throw std::runtime_error(
        std::string("opshape::operandShape: no operand shape declared for op '")
        + opToString(op)
        + "'. Every Op must declare one -- add a case above. Do NOT reintroduce "
          "a default arm: it reports the op as having no operands, which every "
          "caller then believes.");
}

InstrEncoding deriveEncoding(const OperandShape& s) {
    if (s.hasBespoke) return s.bespoke;

    const bool rd  = s.rd.present(),  rs1 = s.rs1.present();
    const bool rs2 = s.rs2.present(), rs3 = s.rs3.present();

    // Full SIB memory form: the only shape carrying rs3 (index reg).
    // A shape that ALSO declares an immediate needs the wider form -- the
    // plain ENC_ARITH_RM writes no imm, so the memory-destination-immediate
    // ops would lose the very value they store. Same failure the
    // three-registers-plus-imm case hits in the _FLAGS family below.
    if (rs3) {
        return s.imm ? InstrEncoding::ENC_ARITH_RM_IMM
                     : InstrEncoding::ENC_ARITH_RM;
    }

    // SIB with the index in rs2 (LEA_R's addressing form). Must precede the
    // sized/flags/disp families below: those all pick an encoding that writes
    // neither rs2 nor scale, so a shape carrying a scale would lose its SIB
    // half on the .pmod round-trip.
    if (s.scale) return InstrEncoding::ENC_MEM;

    if (s.blockTarget) return InstrEncoding::ENC_BLOCK;

    if (s.size) {                                   // SIZED family (size + flags)
        if (s.imm) {
            if (rd && rs1 && rs2) return InstrEncoding::ENC_RD_RS1_RS2_IMM_SIZED;
            if (rd && rs1) return InstrEncoding::ENC_RD_RS1_IMM_SIZED;
            if (rs1)       return InstrEncoding::ENC_RS1_IMM_SIZED;
            if (rd)        return InstrEncoding::ENC_RD_IMM_SIZED;
        }
        if (rd && rs1 && rs2) return InstrEncoding::ENC_RD_RS1_RS2_SIZED;
        if (rs1 && rs2)       return InstrEncoding::ENC_RD_RS1_RS2_SIZED;  // cmp/test (no rd)
        if (rd && rs1)        return InstrEncoding::ENC_RD_RS1_SIZED;
        if (rd)               return InstrEncoding::ENC_RD_SIZED;
    }

    if (s.flags) {                                  // FLAGS family (flags, no size)
        // An imm alongside three registers has no home in the plain _FLAGS
        // form, which stops at rs2 -- PALIGNR_RI's imm8 selector would be
        // dropped on the round-trip, and an imported palignr would shift by 0.
        if (rd && rs1 && rs2 && s.imm) return InstrEncoding::ENC_RD_RS1_RS2_IMM_FLAGS;
        if (rd && rs1 && rs2) return InstrEncoding::ENC_RD_RS1_RS2_FLAGS;
        if (rs1 && rs2)       return InstrEncoding::ENC_RD_RS1_RS2_FLAGS;  // ucomi (no rd)
        // Same trap one register narrower: the SSE2 imm8 shift family
        // (PSLLDQ/PSRLW/...) is rd+rs1+imm, and plain _FLAGS has no imm slot.
        if (rd && rs1 && s.imm) return InstrEncoding::ENC_RD_RS1_IMM_FLAGS;
        if (rd && rs1)        return InstrEncoding::ENC_RD_RS1_FLAGS;
    }

    if (s.imm) {
        // Two registers and an imm (KSHIFTRQ k, k, imm8): ENC_RD_IMM writes no rs1, so the _FLAGS
        // form with its imm slot (the flags byte unused), as the families above.
        if (rd && rs1) return InstrEncoding::ENC_RD_RS1_IMM_FLAGS;
        if (rd)  return InstrEncoding::ENC_RD_IMM;
        if (rs1) return InstrEncoding::ENC_RS1_IMM;
        return InstrEncoding::ENC_IMM;
    }
    if (s.disp) {
        if (rd && rs1) return InstrEncoding::ENC_RD_RS1_DISP;
        if (rd)        return InstrEncoding::ENC_RD_DISP;
    }

    // Two or three registers with nothing else (the mask logic, KORTEST): the plain forms below
    // stop at rs1, so rs2 takes the three-register form (its flags word unused).
    if (rs2)       return InstrEncoding::ENC_RD_RS1_RS2_FLAGS;
    if (rd && rs1) return InstrEncoding::ENC_RD_RS1;
    if (rd)        return InstrEncoding::ENC_RD;
    if (rs1)       return InstrEncoding::ENC_RS1;
    return InstrEncoding::ENC_NONE;
}

// rd's and rs1's class per static op, from the shapes: a slot the op lacks, or one whose file
// varies per instance (a COPY's), is Dynamic, and the operand there decides.
struct FixedClasses {
    std::array<Cls, static_cast<size_t>(Op::NUM_OPS)> rd{};
    std::array<Cls, static_cast<size_t>(Op::NUM_OPS)> rs1{};
    FixedClasses() {
        auto cls = [](const Slot& s) { return s.role == Role::None ? Cls::Dynamic : s.cls; };
        for (size_t i = 0; i < static_cast<size_t>(Op::NUM_OPS); ++i) {
            const OperandShape sh = operandShape(static_cast<Op>(i));
            rd[i] = cls(sh.rd);
            rs1[i] = cls(sh.rs1);
        }
    }
};

const FixedClasses& fixedClasses() {
    static const FixedClasses table;
    return table;
}

// An op past the static range is the registry's (PHI, SPILL, ...), whose operands carry the class.
Cls fixedRdClass(Op op) {
    const size_t i = static_cast<size_t>(op);
    return i < static_cast<size_t>(Op::NUM_OPS) ? fixedClasses().rd[i] : Cls::Dynamic;
}

Cls fixedRs1Class(Op op) {
    const size_t i = static_cast<size_t>(op);
    return i < static_cast<size_t>(Op::NUM_OPS) ? fixedClasses().rs1[i] : Cls::Dynamic;
}

// A Dynamic slot's file is its register's own: every register
// carries the type its mint recorded, and an absent operand (NO_REG) is no XMM.
bool rdIsXmm(const InstrCore& in) {
    const Cls c = fixedRdClass(in.op);
    return c == Cls::Dynamic ? in.rd.cls == RegCls::Vec : c == Cls::Xmm;
}

bool rs1IsXmm(const InstrCore& in) {
    const Cls c = fixedRs1Class(in.op);
    return c == Cls::Dynamic ? in.rs1.cls == RegCls::Vec : c == Cls::Xmm;
}

// The file a slot of class `fixed` holding `r` names: the fixed class's, else r's own.
RegCls slotRegCls(Cls fixed, VReg r) {
    switch (fixed) {
        case Cls::Gpr:     return RegCls::Gpr;
        case Cls::Xmm:     return RegCls::Vec;
        case Cls::Mask:    return RegCls::Mask;
        case Cls::Dynamic: return r.cls;
    }
    throw std::logic_error("slotRegCls: an operand class out of range");
}

RegCls rdCls(const InstrCore& in) { return slotRegCls(fixedRdClass(in.op), in.rd); }
RegCls rs1Cls(const InstrCore& in) { return slotRegCls(fixedRs1Class(in.op), in.rs1); }

void requireXmmRdRs1(Op op, const char* who) {
    if (fixedRdClass(op) == Cls::Xmm && fixedRs1Class(op) == Cls::Xmm) return;
    throw std::logic_error(std::string(who) + ": " + opToString(op) + " does not fix rd and rs1 as XMM");
}

} // namespace opshape
