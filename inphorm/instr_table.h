#pragma once

// ============================================================================
// Instruction Table -- per-opcode metadata + runtime extension point
// ============================================================================
//
// One `InstrDesc` row per `Op` enum value, indexed by `static_cast<size_t>(op)`.
// Each row holds the HAND-AUTHORED metadata inphorm and its consumers need
// about an instruction : mnemonic, side-effect classification, operand role and
// ABI constraints, register clobbers.
//
// It holds NO encoding bytes. Those live in the parallel `kEncTable[]`
// (`enc_table.h` / `enc_table.gen.cpp`), which prephorm.exe GENERATES from FASM
// output. The split is deliberate and load-bearing: prephorm regenerates only
// that one file and never touches anything here, so a hand-authored column
// cannot be clobbered by a regen. `fasm_mnemonic` / `fasm_kind` below are the
// INPUTS that tell prephorm how to interrogate FASM about this op -- they are
// not generated results.
//
// The static range [0, NUM_OPS) covers real x86-64 instructions only.
// Consumer-specific Ops (RAII drop, name-resolved calls, dispatch-table
// indirection, address sentinels, etc.) register at runtime via
// `registerInstr` -- the consumer hands inphorm an InstrDesc with
// `self_emit_kind = INVARIANT_VIOLATION` (or SKIP for pseudo-ops) and gets
// back an Op value in [MAX_BUILTIN_OPS, MAX_OPS) it can use uniformly with
// the static Ops. The consumer routes the byte-emit through its own
// dispatch BEFORE inphorm's encoder sees the runtime Op ; inphorm itself
// is a pure x86-64 encoder with no knowledge of consumer concepts.
//
// `desc(Op)` partitions by range : static Ops index `kInstrTable[]`, runtime
// Ops index the extension table set up by `registerInstr`. The same accessor
// works for both ranges so consumer code is uniform.

#include <inphorm/ir_ops.h>
#include <inphorm/mem_access.h>   // MemBasePos, the `mem_base_pos` column's type
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

// Self-emitter classification. Co-located with the table to keep per-op
// behaviour in one place. The byte emitter switches on this KIND
// (~15 cases) instead of the Op (~140 cases) -- adding a new Op requires
// picking the right kind on the row, never editing the emitter. The kinds
// are all pure x86-64 encoding shapes ; consumer-specific shapes route
// through INVARIANT_VIOLATION + runtime dispatch above this switch.
enum class SelfEmitKind : uint8_t {
    SKIP,             // pseudo-op : no codegen (NOP, PHI, SPILL, ...)
    INVARIANT_VIOLATION,
                      // Op MUST NOT appear in JIT-mode IR. The fused
                      // super-instructions (CMP_RI_J{cc}, TEST_RR_J{cc})
                      // are an interpreter-dispatch optimisation gated
                      // off by peephole when JIT is on -- if one shows
                      // up the gate is broken. Abort hard so the
                      // upstream bug surfaces ; do NOT decompose.
    DISPATCH,         // table-driven : encode_row(EncRow, instr, mb)
    MOV_COALESCE,     // skip when rd == rs1 ; else DISPATCH
                      // (MOV_RR, COPY, MOVSD_RR, MOVSS_RR)
    LEA_COALESCE,     // skip degenerate `lea rd, [rd]` ; else DISPATCH
    SETCC_ZEXT,       // `setcc r8` then `movzx r64, r8`
    JCC,              // encode opcode + mb.use(targetBlock, Rel32)
    JMP,              // JCC + fall-through-to-next-block elision
    SSE_RM_FP_CONST,  // F2 + opcode + ModR/M(rip-relative) + label use
                      // (ADDSD_RM/SUBSD_RM/MULSD_RM/DIVSD_RM, and the SS forms)
    SSE_RM_MEM,       // F2 [REX] 0F <op> ModR/M(reg=rd, mem) [SIB] disp32 :
                      // load-fused SSE arith with a general memory operand
                      // (ADDSD_RM_MEM..; rs2=base, rs3=index, scale, disp)
    DIVMOD,           // IDIV/IMOD/UDIV/UMOD : mov rax,rs1 ; (cqo|xor rdx,rdx) ;
                      // (i)div rs2 ; mov rd,(rax|rdx)
                      // SMULH/UMULH : mov rax,rs1 ; (i)mul rs2 ; mov rd,rdx
    SSE_NONCOMM_RR,   // SUBSS/SUBSD/DIVSS/DIVSD : non-commutative SSE
                      // binop. After emit_prepare most cases reduce to
                      // 2-addr (handler falls through to DISPATCH). The
                      // rd==rs2!=rs1 case stays 3-addr and needs a
                      // stack-spill sequence.

    ASM_BLOCK,        // #asm directive : a virtual op whose byte output is
                      // the concatenation of `payload.instructions[i]` byte
                      // emissions.
                      // The payload lives on the host Function's
                      // `asmBlockPayloads` side table indexed by the
                      // instr's `asmBlockPayloadIdx` ; both the byte
                      // emitter and the size predictor walk the inner-
                      // instruction list and route each through emit_instr
                      // (table-driven encoder).

    // Consumer-specific Ops (DROP / CORO_YIELD / CALL / CALL_INDIRECT /
    // GLOBAL_ADDR / RODATA_ADDR / FUNC_ADDR) register through inphorm's
    // runtime-extension table with self_emit_kind=INVARIANT_VIOLATION and
    // route their byte-emit through the consumer's own dispatch BEFORE the
    // static SelfEmitKind switch sees them (see runtimeOpEmitters in the
    // consumer ; transphorm/jit_emitter_self.cpp wires every Phorm-runtime
    // handler that way). inphorm itself has no Phorm-specific kinds.
};

// Per-flag bits for InstrDesc::opcode_flag_defs / opcode_flag_uses.
// Layout matches RFlags (execution_context.h). A DEF mask names the flags
// whose prior value does NOT survive the op -- "undefined" per the ISA
// counts as clobbered (its old value is dead), and only genuinely PRESERVED
// flags (e.g. CF across inc/dec, ZF across bt) are excluded. A USE mask
// names the flags an op consumes (the Jcc / SETcc / CMOVcc condition, ADC's
// carry-in). Consumed via InstrAccess::writesFlag / readsFlag.
namespace rflag {
    constexpr uint16_t CF = 1u << 0;
    constexpr uint16_t ZF = 1u << 1;
    constexpr uint16_t SF = 1u << 2;
    constexpr uint16_t OF = 1u << 3;
    constexpr uint16_t PF = 1u << 4;
    constexpr uint16_t ALL = CF | ZF | SF | OF | PF;
}

struct InstrDesc {
    // ---- Identity ---------------------------------------------------------
    Op          op;
    const char* mnemonic;

    // ---- Side-effect classification --------------------------------------
    // `has_side_effects`: true if the instruction cannot be eliminated even
    // when its result is unused. Memory writes, flag writes, branches,
    // calls, frame ops, etc.
    //
    // `is_pure`: stricter than `!has_side_effects` -- memory loads are
    // side-effect-free but not pure (the memory they read could change
    // across a loop iteration; LICM cares). SETcc reads flags implicitly
    // and is likewise not pure for dataflow purposes.
    bool        has_side_effects = false;
    bool        is_pure = false;

    // True iff this opcode emits a call whose ABI clobbers the full
    // caller-saved set. Today exactly four Ops: CALL, CALL_INDIRECT, DROP (lowers to a
    // destructor + phorm_free call), CORO_YIELD (phorm_coro_yield).
    // Shift/div ops also clobber specific registers but only via
    // `getOperandConstraints`'s narrower `gprClobbers` mask; they're
    // not "full caller-saved clobber" call sites.
    bool        is_full_clobber_call = false;

    // ---- ABI/ISA constraints ----------------------------------------------
    // The STATIC part of `InstrAccess::getOperandConstraints` --
    // everything that depends only on Op, not on operand values.
    // The one runtime-dependent bit (SHL_RR/etc.'s RCX clobber gated
    // on `instr.rs1 != RCX`) is added in the wrapper. Platform-
    // conditional masks (Win64 vs SysV caller-saved set, CALL_INDIRECT
    // param-reg forbid) are baked in at constexpr time per build.
    //
    // hint_physreg: soft preferred-physreg for the operand. -1 = none.
    //                DEFAULTED TO -1, and that default is load-bearing:
    //                physreg 0 is RAX, so the zero an `InstrDesc d{}` would
    //                otherwise leave here does not read as "no hint", it reads
    //                as "hint RAX". Every RUNTIME-registered Op is built that
    //                way (op_registry's makeRuntimeEmitDesc), so without these
    //                initializers CALL / DROP / MEM_COPY / MEM_ZERO / PHI /
    //                COPY would each ask for RAX on all three operands --
    //                and ConstraintSplits acts on a hint by SPLITTING the
    //                operand's live range, minting a spurious COPY per
    //                operand.
    // forbidden:     physical registers the operand may NOT hold (the
    //                instruction would clobber that register before
    //                reading the operand).
    // clobbers:      physical registers the instruction writes BEYOND rd,
    //                used with liveness to invalidate cross-vreg state.
    // implicit_uses: physical registers the instruction reads beyond what
    //                getUses reports (X86_RET reads RAX, LEAVE_FRAME reads
    //                RAX+RBP).
    int8_t     rd_hint_physreg  = -1;
    int8_t     rs1_hint_physreg = -1;
    int8_t     rs2_hint_physreg = -1;
    // Each with a default, as every column a row may leave out: clang refuses a designated
    // initializer that omits a field without one (-Wmissing-designated-field-initializers).
    PhysRegSet rd_forbidden{};
    PhysRegSet rs1_forbidden{};
    PhysRegSet rs2_forbidden{};
    PhysRegSet clobbers{};
    PhysRegSet implicit_uses{};

    // ---- prephorm directives ----------------------------------------------
    // Hand-authored alongside the other columns -- THIS row is the single
    // source of truth for what prephorm probes for this Op. No parallel
    // spec table; prephorm iterates kInstrTable[] directly and skips
    // rows with `fasm_kind == UNSUPPORTED`.
    //
    // `fasm_mnemonic`: the FASM mnemonic prephorm passes to the
    // assembler when probing. Different from `mnemonic` above (which is
    // the IR op name like "ADD_RR"). nullptr for ops prephorm doesn't
    // probe (pseudo-ops, super-instructions); should equal nullptr iff
    // `fasm_kind == UNSUPPORTED`. One written `{vex} <mn>` is an op
    // whose EVEX form is all FASM writes (kVexSpelling); `#asm` source
    // names it `<mn>` (asmMnemonic).
    //
    // `fasm_kind`: which inference path prephorm runs for this Op.
    enum class FasmKind : uint8_t {
        UNSUPPORTED,    // no encoding -- dispatcher short-circuits
        RR_SINGLE,      // <mn> reg, reg (single size, 64-bit GPR RMW form)
        RR_BY_SIZE,     // <mn> reg, reg over sizes 1/2/4/8
        RI_BY_SIZE,     // <mn> reg, imm over sizes 1/2/4/8 -- /digit form.
                        // Always emits the FULL-width imm form (imm8 at
                        // size=1, imm16 at size=2, imm32 at sizes 4/8).
                        // No imm8-shortform variant -- use this for Ops
                        // outside x86 Group 1 (e.g. TEST_RI is Group 3,
                        // opcode F6/F7, no 0x83 sibling).

        RI_BY_SIZE_GROUP1,
                        // Group 1 register-immediate Ops (ADD/SUB/AND/
                        // OR/XOR/CMP with imm). Same shape as RI_BY_SIZE
                        // PLUS an IMM_FITS_I8 variant for sizes 2/4/8
                        // using opcode 0x83 (sign-extended imm8 form,
                        // 3-4 bytes instead of 6+). The dispatcher walks
                        // the shortform first ; any imm in [-128, 127]
                        // takes the shorter encoding, larger imms fall
                        // through to the full-width ALWAYS row.
        SHIFT_BY_SIZE,  // <mn> reg, cl over sizes 1/2/4/8 -- shift / rotate
                        // by-CL family (SHL/SHR/SAR/ROL/ROR _RR). Opcode
                        // 0xD2 (size=1) / 0xD3 (sizes 2/4/8); ModR/M.reg
                        // = /digit; rm = rd; no immediate. The CL
                        // constraint lives in the ABI/ISA columns
                        // (gpr_clobbers + rs2_hint_physreg), not the
                        // encoding rule bits.
        UNARY_BY_SIZE,  // <mn> reg over sizes 1/2/4/8 -- single-operand
                        // GPR family (NEG/NOT = Group 3 F6//digit/F7//digit;
                        // INC/DEC = Group 4/5 FE//digit/FF//digit).
                        // ModR/M.reg = /digit (inferred from FASM);
                        // rm = rd; no immediate, no second operand.
        JCC_REL32,      // <mn> -- conditional jump. 12 Ops (X86_JE / JNE /
                        // JL / JLE / JG / JGE / JB / JBE / JA / JAE / JS /
                        // JNS). Two variants, FASM-learned: the short form
                        // 0x7X (Predicate::REL8, EncoderInstruction::rel8)
                        // and the near form 0x0F 0x8X (ALWAYS). The
                        // dispatcher emits ONLY the opcode bytes; the
                        // jit_emitter wraps with mb.use(label, Rel8 / Rel32)
                        // for the placeholder + fixup record.
        SETCC,          // <mn> r8 -- set byte by condition code (SETE /
                        // SETNE / ... 10 Ops). Opcode = 0x0F 0x9X + ModR/M
                        // with /0. Always 8-bit operand; no size variant.
                        // Inference verifies /digit==0 and recovers the
                        // cc from the second opcode byte (0x9X).
        JMP_REL32,      // `jmp` -- unconditional jump. 1 Op (X86_JMP). Two
                        // variants, like JCC_REL32: 0xEB rel8 (REL8) and
                        // 0xE9 rel32 (ALWAYS). Dispatcher emits the opcode
                        // byte only; jit_emitter wraps with mb.use(label,
                        // Rel8 / Rel32).
        CALL_REL32,     // `call near $+offs` -- direct call. 1 Op (CALL_REL32).
                        // Opcode 0xE8 + rel32. Dispatcher emits the opcode
                        // byte only; the rel32 is a Direct call reloc the
                        // code cache stamps. NOT a jump: nothing that walks
                        // JMP_REL32 labels may see it.
        RET_TRIVIAL,    // Any NO-OPERAND op whose whole encoding is 1..3
                        // fixed bytes, learned from a FASM probe of the
                        // mnemonic. Not ret-specific despite the name:
                        // infer_trivial covers RET (C3), 2-byte forms like
                        // FWAIT (9B), 3-byte VEX no-ops like VZEROUPPER
                        // (C5 F8 77), and the fences MFENCE / LFENCE /
                        // SFENCE (0F AE F0 / E8 / F8). The F0/E8/F8 tail
                        // byte IS a ModR/M with mod=11, but it is constant
                        // per mnemonic, so it rides in the opcode bytes
                        // instead of being constructed.
                        // No operands, no rel.
        PUSH_POP_R,     // `<mn> r64` -- 2 Ops (PUSH_R / POP_R). Single-byte
                        // opcode 0x50+r (push) or 0x58+r (pop) with low 3
                        // bits of register packed into opcode byte. The
                        // dispatcher's existing reg_in_opcode bit handles
                        // this. REX.B sources from rd's high bit; no
                        // REX.W (PUSH/POP r64 is the default in 64-bit
                        // mode -- no 32-bit form exists).
        BSWAP_R64,      // `bswap r64` -- byte-swap GPR (SHA-1 / CRC /
                        // endian-conversion kernels). 1 Op (BSWAP_R). Same reg-in-opcode
                        // shape as PUSH_POP_R but with a 2-byte opcode
                        // (`0F C8+r`) AND mandatory REX.W for 64-bit
                        // operand size (the unprefixed form is 32-bit ;
                        // Phorm only surfaces the 64-bit variant). REX.B
                        // sources from rd's high bit.
        BMI_VEX_3OP_RR, // `<bmi> rd, rs1, rs2` -- BMI1/2 VEX-encoded 3-op
                        // GPR family. 6 Ops : ANDN / PEXT / PDEP / SHLX / SHRX / SARX.
                        // Shape : `VEX.LZ.<pp>.0F38.W1 <op> ModR/M(11,
                        // rd.low3, rs2.low3)` with rs1 encoded in VEX.vvvv.
                        // Mandatory prefix (pp) varies per op : ANDN has
                        // none, SHLX = 66, SHRX/PDEP = F2, SARX/PEXT = F3.
                        // prephorm's infer_bmi_vex_3op_rr probes per
                        // mnemonic and reads the prefix from FASM's
                        // emitted bytes.
        BMI_VEX_2OP_DIGIT_RR, // `<bmi> rd, rs1` -- BMI1 VEX-encoded 2-op
                        // GPR with a /digit opcode-group extension in
                        // ModRM.reg and the DEST in VEX.vvvv. 1 Op : BLSR
                        // (`VEX.LZ.0F38.W0 F3 /1` : dest = vvvv, src = r/m).
                        // Same kVvvvFromRd + fixed-/digit shape as the
                        // AVX2 shift-imm family, minus the imm8. W (32 vs
                        // 64) comes from instr.size at emit time.
                        // prephorm's infer_bmi_vex_2op_digit_rr probes
                        // `blsr rax, rcx` and records the /digit + vvvv.
        SSE_SHIFT_IMM_RI, // `<shift> xd, imm8` family (SSE2 imm8
                        // shifts). 10 Ops :
                        //   PSLLDQ / PSRLDQ -- full 128-bit byte shifts
                        //   PSLLW / PSRLW / PSRAW -- 8 x 16-bit lanes
                        //   PSLLD / PSRLD / PSRAD -- 4 x 32-bit lanes
                        //   PSLLQ / PSRLQ          -- 2 x 64-bit lanes
                        // Shape : `66 [REX] 0F 7X /digit ib` -- 2-byte
                        // opcode (7X = 71/72/73 per lane width) +
                        // ModR/M with the reg field carrying an
                        // extension digit (2/3/4/6/7 per shift type)
                        // and rm holding the operand register + imm8.
                        // prephorm's infer_sse_shift_imm_ri probes per
                        // mnemonic and extracts opcode_byte + digit.
        AVX_SHIFT_IMM_RRI, // `<mn> dest, src, imm8`: a VEX per-lane bit
                        // shift by immediate, one op per lane width
                        // (VPSLLW/D/Q_RRI, VPSRLW/D/Q_RRI, VPSRAW/D_RRI),
                        // `size` the vector width. `VEX.L.66.0F 7X /digit
                        // ib`: 7X by lane (71/72/73 W/D/Q), /digit by
                        // kind (2 SRL, 4 SRA, 6 SLL). VEX.vvvv carries the
                        // DESTINATION, ModR/M.rm the source, ModR/M.reg the
                        // /digit. NON-RMW (unlike SSE_SHIFT_IMM_RI).
                        // prephorm's infer_avx_shift_imm_rri probes it.
        PALIGNR_RI,     // `palignr xd, xs1, imm8` -- concatenate-and-shift
                        // (SSSE3). RMW XMM
                        // 3-byte-opcode form : `66 [REX.R][REX.B] 0F 3A
                        // 0F ModR/M(11, rd.low3, rs1.low3) ib`. The
                        // PSHUFD_RI shape extended with the 3rd opcode
                        // byte. 1 Op (PALIGNR_RI).
        PSHUFD_RI,      // `pshufd xd, xs1, imm8` -- packed dword shuffle.
                        // NON-RMW XMM op
                        // with a trailing imm8 selecting the per-lane
                        // dword indices. Encoded `66 0F 70 /r ib` --
                        // 2-byte opcode + standard ModR/M + 1-byte
                        // immediate. PSHUFLW/HW share it via
                        // prefix/opcode dispatch.
                        // 1 Op (PSHUFD_RI).
        PMOVMSKB_R,     // `pmovmskb r32, xmm` -- packed byte mask extract.
                        // Mixed GPR<-XMM
                        // in the standard reg=rd/rm=rs1 form (NOT the
                        // FASM swap form GPR_FROM_XMM uses for MOVD/MOVQ).
                        // 66 prefix, NO REX.W (the result is the 16-bit
                        // byte-mask zero-extended to 32 bits ; the 64-bit
                        // dest variant exists in the ISA but Phorm only
                        // surfaces the 32-bit form). 1 Op (PMOVMSKB_RR).
        CMOVCC_RR,      // `cmovcc r64, r64` -- conditional move family
                        // (branchless lowering of if/else integer-select,
                        // int abs via NEG+CMOVNS, int min/max). 16 Ops :
                        // CMOVE / CMOVNE / CMOVL / CMOVLE / CMOVG /
                        // CMOVGE / CMOVB / CMOVBE / CMOVA / CMOVAE /
                        // CMOVS / CMOVNS / CMOVO / CMOVNO / CMOVP /
                        // CMOVNP. Encoding : `REX.W [REX.R][REX.B] 0F 4X
                        // ModR/M(11, rd.low3, rs1.low3)` where X is the
                        // 4-bit condition code in the second opcode
                        // byte. Reads RFLAGS (the condition). RMW : the
                        // false-condition case keeps rd unchanged.
        INDIRECT_BR_R,  // `<mn> r64` indirect branch through register :
                        // CALL r/m64 (FF /2) and JMP r/m64 (FF /4).
                        // 1 Op currently (CALL_R). Single-byte opcode
                        // 0xFF + ModR/M(mod=11, reg=/digit, rm=rd.low3).
                        // REX.B from rd.hi ; no REX.W (call/jmp default
                        // to 64-bit operand size in 64-bit mode).
                        // Single-size form (size=8 only).
        SSE_SD_RR,      // `<mn> xmm, xmm` with F2 prefix : MOVSD, ADDSD,
                        // SUBSD, MULSD, DIVSD, SQRTSD scalar double.
                        // Opcode: F2 0F XX + ModR/M(reg=rd, rm=rs1).
        SSE_SS_RR,      // F3 prefix: MOVSS, ADDSS, SUBSS, MULSS, DIVSS.
        BMI_RR_F3_64,   // `<mn> r64, r64` with F3 prefix + REX.W : BMI1
                        // single-source GPR ops. Opcode: F3 REX.W 0F XX +
                        // ModR/M(reg=rd, rm=rs1). 1 Op currently (TZCNT_RR
                        // = F3 48 0F BC ModR/M ; future LZCNT_RR / POPCNT_RR
                        // = same family with opcode bytes BD / B8). 64-bit
                        // only (no size variant) -- prephorm infers via
                        // infer_mixed_rr with expect_rex_w=true + GPR regs.
        SSE_PD_RR,      // 66 prefix: UCOMISD.
        SSE_NP_RR,      // no prefix: UCOMISS.
        XMM_FROM_GPR,   // `<mn> xmm, gpr` -- MOVD / MOVQ to XMM. Prefix
                        // 0x66, opcode 0x0F 0x6E, ModR/M(reg=xmm rd,
                        // rm=gpr rs1). Size carried by REX.W (size=4 no
                        // W, size=8 with W).
        GPR_FROM_XMM,   // `<mn> gpr, xmm` -- MOVD / MOVQ from XMM. Prefix
                        // 0x66, opcode 0x0F 0x7E, ModR/M(reg=xmm rs1,
                        // rm=gpr rd). Note FASM still puts the XMM in
                        // the reg field even for the "store" direction.
        CVT_TO_FP,      // `<mn> xmm, gpr32` -- CVTSI2SD / CVTSI2SS with
                        // 32-bit int source. Prefix F2 or F3 (inferred),
                        // opcode 0x0F 0x2A, ModR/M(reg=xmm rd, rm=gpr
                        // rs1). Size=8 source would need REX.W -- not
                        // yet covered.
        CVT_FROM_FP,    // `<mn> gpr64, xmm` -- CVTTSD2SI / CVTTSS2SI with a
                        // 64-bit int destination (REX.W). Prefix F2 or F3,
                        // opcode 0x0F 0x2C, ModR/M(reg=gpr rd, rm=xmm rs1).
                        // Phorm always wants the 64-bit result; a gpr32 dest
                        // truncates doubles >= 2^31.
        CVT_TO_FP_R32,  // `<mn> xmm, gpr32` -- CVTSI2SD_R32_RR /
                        // CVTSI2SS_R32_RR. Same opcode as CVT_TO_FP but no
                        // REX.W ; source treated as signed int32.
                        // Reachable from #asm via mnemonic +
                        // operand-width disambiguation ; the r64 form
                        // would silently miscompile negative int32
                        // sources.
        CVT_FROM_FP_R32,// `<mn> gpr32, xmm` -- CVTTSS2SI_R32_RR /
                        // CVTTSD2SI_R32_RR. No REX.W ; result truncated
                        // to signed int32.
        CVT_FP_FP,      // `<mn> xmm, xmm` cross-precision -- CVTSD2SS,
                        // CVTSS2SD. Just an SSE_*_RR shape; inferred via
                        // the SSE infer path with prefix detection.
        MEM_LOAD_BY_SIZE,
                        // `<mn> reg, [base + disp32]` over sizes 1/2/4/8.
                        // GPR memory-load family (MOV_RM, ADD_RM, SUB_RM,
                        // AND_RM, OR_RM, XOR_RM). ModR/M mod=10 (disp32),
                        // reg=rd, rm=rs1 (base). 4-byte trailing disp.
        MEM_STORE_BY_SIZE,
                        // `<mn> [base + disp32], reg` over sizes 1/2/4/8.
                        // Same shape as MEM_LOAD_BY_SIZE but with rd
                        // (base) in r/m and rs1 (value) in reg. Currently
                        // covers MOV_MR; ADD_MR etc. would slot in here
                        // too if Phorm IR had them.
        MEM_LOAD_BY_SIZE_NO_BYTE,
                        // Same shape as MEM_LOAD_BY_SIZE but skips
                        // size=1 (the byte-sized variant doesn't exist
                        // in x86 for this Op). Used by LEA_R (no byte
                        // form by ISA) and IMUL_RM (the 2-operand
                        // imul r,r/m form has no byte variant -- only
                        // the 1-operand AL-implicit form does). The
                        // size=1 pool slot is filled with a zero
                        // EncRow as a placeholder; production codegen
                        // never reaches it.
        MEM_STORE_BY_SIZE_NO_BYTE,
                        // Store-ORDER (`<mn> [base + disp32], reg`) over
                        // sizes 2/4/8 only -- no byte form. Used by BT_MR :
                        // `bt [mem], reg` is the only valid BT-with-memory
                        // form (the load-order `bt reg, [mem]` is rejected
                        // by the ISA -- the bit-index operand can't be
                        // memory), and BT has no 8-bit variant. Same enc
                        // shape as MEM_LOAD_BY_SIZE (reg in ModRM.reg,
                        // base in r/m) ; the distinct kind exists so
                        // prephorm's FASM probe emits the store operand
                        // order the assembler accepts.
        SSE_SD_MEM_LOAD,
                        // `<mn> xmm, [base + disp32]` -- MOVSD_RM,
                        // ADDSD_RM, SUBSD_RM, MULSD_RM, DIVSD_RM. F2
                        // prefix, 2-byte opcode, mod=10 with disp32.
        SSE_SD_MEM_STORE,
                        // `<mn> [base + disp32], xmm` -- MOVSD_MR. F2
                        // prefix. Different opcode byte than LOAD.
        SSE_SS_MEM_LOAD,
                        // F3 prefix variant : MOVSS_RM.
        SSE_SS_MEM_STORE,
                        // F3 prefix variant : MOVSS_MR.
        MOV_RI_REG_IMM,
                        // `mov reg, imm` reg-in-opcode + imm form.
                        // sizes 1/2/4/8 with opcode 0xB0+r (size=1) or
                        // 0xB8+r (sizes 2/4/8), no ModR/M, trailing
                        // imm of width 1/2/4/8. Single variant per cell.

        MOV_RI_REG_IMM_WITH_IMM32SX,
                        // Same as MOV_RI_REG_IMM PLUS a size=8
                        // IMM_FITS_I32 variant using opcode 0xC7 /0 +
                        // imm32 sign-extended (7 bytes vs the B8+r
                        // imm64 form's 10). The dispatcher picks the
                        // shorter row whenever the 64-bit imm fits in
                        // signed 32-bit. Sizes 1/2/4 are single-variant
                        // (their B8+r imm forms are already minimal).
        IMUL_RR_2OP,    // `imul rd, rs1` two-operand form. Sizes 2/4/8
                        // (no byte form). Opcode 0x0F 0xAF, ModR/M.reg
                        // = rd, ModR/M.rm = rs1. The Phorm dst is the
                        // higher-bit operand in x86's reg field.
        IMUL_RI_3OP,    // `imul rd, rs1, imm32` three-operand form.
                        // Sizes 2/4/8. Opcode 0x69 (always imm32-form
                        // for simplicity; 0x6B imm8 short form is a
                        // future optimization).
        SHIFT_BY_SIZE_IMM,
                        // `<mn> rd, imm8` shift/rotate by literal count.
                        // Sizes 1/2/4/8. Opcode 0xC0 (size=1) / 0xC1
                        // (others), ModR/M.reg = /digit (per op),
                        // trailing imm8. SHL/SHR/SAR/ROL/ROR _RI.
        SSE_PD_MEM_LOAD,
                        // `<mn> xmm, [base+disp32]` packed-double.
                        // 0x66 prefix. MOVAPD_RM.
        SSE_PD_MEM_STORE,
                        // `<mn> [base+disp32], xmm`. MOVAPD_MR.
        SSE_NP_MEM_LOAD,
                        // No prefix. MOVAPS_RM.
        SSE_NP_MEM_STORE,
                        // No prefix. MOVAPS_MR.
        MOVX_RR_SIGNED,
                        // BY_SIZE_SIGNED with 6 sub-rows for MOVX_RR
                        // (sign / zero extend r->r64). The 6 rows are
                        // (src=1,unsigned), (src=1,signed), (src=2,
                        // unsigned), (src=2,signed), (src=4,unsigned),
                        // (src=4,signed). The (src=4,unsigned) form
                        // is just `mov r32, r32` (implicit zero-extend);
                        // the (src=4,signed) form is `movsxd r64, r32`.
                        // Inference uses different FASM mnemonics per
                        // sub-row.
        AVX_2OP_RR,     // `<mn> ymm, ymm` -- AVX 2-operand RR form.
                        // VMOVAPD_RR / VMOVAPS_RR. VEX-encoded (no
                        // legacy prefix / REX / 0x0F); prefix detected
                        // from mnemonic (PD = 0x66 pp=01, PS = no pp).
        AVX_2OP_RR_XMM, // `<mn> xmm, xmm` -- AVX 2-operand RR at XMM
                        // (L=0) width. Same encoding shape as
                        // AVX_2OP_RR but the L bit in the VEX prefix
                        // is 0 (128-bit). VCVTDQ2PS_XMM_RR and future
                        // scalar-XMM 2-op AVX forms. Inference probes
                        // `<mn> xmm1, xmm0`. (Distinct because FASM
                        // and some ops emit different VEX widths for
                        // ymm vs xmm.)
        AVX_3OP_RR,     // `<mn> ymm, ymm, ymm` -- AVX 3-operand RR.
                        // VADDPD/VSUBPD/VMULPD/VDIVPD/_PS. vvvv from
                        // rs1, rm from rs2.
        AVX_MEM_LOAD,   // `<mn> ymm, [base+disp32]` -- AVX memory load.
                        // VMOVAPD_RM / VMOVAPS_RM. 2-op form (no vvvv).
        AVX_MEM_STORE,  // `<mn> [base+disp32], ymm` -- VMOVAPD_MR /
                        // VMOVAPS_MR. 2-op form, swap (xmm/ymm in reg
                        // is the source; gpr base in rm).
        AVX_SCALAR_MEM_LOAD,   // `<mn> xmm, [base+disp32]` -- VMOVSD_RM / VMOVSS_RM,
                               // the VEX scalar load (VEX.LIG; no ymm form).
        AVX_SCALAR_MEM_STORE,  // `<mn> [base+disp32], xmm` -- VMOVSD_MR / VMOVSS_MR.
        AVX_MASK_MEM_STORE,    // `<mn> [base+disp32], ymm_mask, ymm` -- VMASKMOVPD / PS and
                               // VPMASKMOVD / Q: the store layout, the mask (rs3) in vvvv.
        AVX_BROADCAST_RR,
                        // `<mn> ymm, xmm` -- AVX2 register broadcast
                        // (VBROADCASTSS/SD from an XMM source to all
                        // YMM lanes). YMM dest + XMM source distinguishes
                        // this from AVX_2OP_RR (which uses same-width
                        // regs). VEX-encoded with 0F38 escape.
                        // Inference probes `<mn> ymm1, xmm0`.
                        //
                        // The source is the 128-bit form at every width.
        AVX_WIDEN_RR,
                        // `<mn> ymm, xmm` -- a widening op (VCVTPS2PD,
                        // VCVTDQ2PD, VPMOVZXDQ / VPMOVSXDQ): every lane of
                        // the source widened, so the source is HALF the
                        // destination (ymm from xmm, zmm from ymm). The VEX
                        // probe is AVX_BROADCAST_RR's; the operand widths are
                        // what differ (the listing, the EVEX form).
        AVX_GATHER_RM_MEM,
                        // VPGATHERDPS / VPGATHERDPD. VSIB memory
                        // form `<mn> <xmm|ymm dst>, [base + xmm_idx *
                        // scale + disp], <xmm|ymm mask>`. VEX 3-op with
                        // vvvv = mask (rs1) ; ModR/M.reg = dst (rd) ;
                        // rm forces SIB (=100) ; SIB.index = XMM/YMM
                        // gather-index vector (rs3) ; SIB.base = GPR
                        // base (rs2) ; scale + disp32. Distinct from
                        // AVX_SCALAR_3OP_RM_MEM because the semantic
                        // 3rd operand (mask) is a REGISTER (not memory)
                        // and appears syntactically AFTER the memory
                        // operand in FASM. Inference probes
                        // `<mn> xmm1, dword [rcx + xmm2*4 + 0x10000], xmm3`.
        AVX_2OP_ASYM_XMM_YMM,
                        // `<mn> xmm, ymm` -- a narrowing op: the dest is
                        // HALF the source (xmm from ymm, ymm from zmm), the
                        // reverse of AVX_WIDEN_RR. Used by VCVTPD2PS (packed
                        // 4 x f64 -> 4 x f32). VEX.L=1 is still set
                        // (256-bit operation width) even though dest
                        // only writes 128 bits. Inference probes
                        // `<mn> xmm1, ymm0`.
        AVX_SCALAR_3OP_RR,
                        // `<mn> xmm, xmm, xmm` -- AVX scalar 3-op RR.
                        // VSQRTSS / VSQRTSD (and any future
                        // VADDSS/VMULSS/... scalar AVX forms). vvvv
                        // from rs1 (upper-lane pass-through source),
                        // rm from rs2 (scalar computation source).
                        // Distinct from AVX_3OP_RR (which probes with
                        // ymm) because the scalar VEX forms don't
                        // accept ymm width. Inference probes
                        // `<mn> xmm1, xmm3, xmm0`.
        AVX_SCALAR_3OP_RM_MEM,
                        // `<mn> xmm, xmm, [base + disp]` -- AVX scalar
                        // 3-op with a memory operand as src2. Same VEX
                        // prefix / vvvv routing
                        // as AVX_SCALAR_3OP_RR ; only the ModR/M rm
                        // field names memory instead of an XMM. rd in
                        // ModR/M.reg, rs1 in VEX.vvvv, rs2 = mem base
                        // (MemBasePos::Rs2, canonicalised to rs1 by
                        // encode_row), rs3 = mem index,
                        // disp32 trailing. Inference probes
                        // `<mn> xmm1, xmm3, [rcx + 0x10000]`.
        AVX_PACKED_3OP_RM_MEM,
                        // `<mn> ymm, ymm, [base + index + disp]` -- AVX2
                        // PACKED (256-bit, L=1) 3-op with a memory operand
                        // as src2. The ymm/L=1 sibling of
                        // AVX_SCALAR_3OP_RM_MEM (which probes xmm/L=0) :
                        // load-fused VPCMPEQB_RM_MEM / VPOR_RM_MEM for SIMD
                        // scan filters. Identical rd/vvvv/mem routing ; only
                        // the probe register width differs so the learned
                        // VEX prefix carries L=1. rd in ModR/M.reg, rs1 in
                        // VEX.vvvv, rs2 = mem base (MemBasePos::Rs2), rs3 =
                        // index, disp32 trailing. Inference probes
                        // `<mn> ymm1, ymm3, [rcx + 0x10000]`.
        AVX_2OP_RRI,    // `<mn> ymm, ymm, imm8` -- AVX 2-op RR with
                        // imm8 selector (VROUNDPS / VROUNDPD rounding
                        // mode). Distinct from PSHUFD_RI which probes
                        // xmm width. Inference probes `<mn> ymm1, ymm0, 0`.
        AVX_BLENDV_RR,  // `<mn> ymm, ymm, ymm, ymm` -- AVX 4-operand
                        // register form (VBLENDVPS / VBLENDVPD). VEX
                        // vvvv encodes rs1 (upper-lane pass-through),
                        // ModR/M rm encodes rs2 (blend candidate), the
                        // 4th operand (mask, Phorm `rs3`) is encoded
                        // in the upper nibble of a trailing imm8 byte
                        // via the "Is4" convention -- kMaskInImm4 flag
                        // on the row tells the emitter to synthesize
                        // the imm8 from rs3. Inference probes
                        // `<mn> ymm0, ymm1, ymm2, ymm3`.
        MEM_ONLY_FIXED_DIGIT,
                        // `<mn> [base + disp]` -- single memory operand,
                        // ModR/M /digit is fixed by the instruction (not
                        // a register operand). Covers STMXCSR_M /
                        // LDMXCSR_M (0F AE /digit), FNSTCW_M / FLDCW_M
                        // (D9 /digit), PUSH_M (FF /6), base in rd, and
                        // PREFETCH*_M (0F 18 /digit), base in rs1
                        // (mem_base_pos says which). Inference probes
                        // FASM with `[rcx]` / `[rdx]` / `[r9]` (REX.B)
                        // to extract opcode + /digit + REX rules ;
                        // emits the same disp-variant set as
                        // MEM_LOAD_BY_SIZE (DISP_ZERO_BASE_OK / DISP_FITS_I8
                        // / ALWAYS).
        AVX_PMOVMSKB_YMM_R,
                        // `<mn> r32, ymm` -- AVX2 byte-mask extract from
                        // a YMM source into a 32-bit GPR (VPMOVMSKB
                        // ymm-form ; not the SSE PMOVMSKB xmm-form, which
                        // has its own FasmKind PMOVMSKB_R). VEX-encoded ;
                        // dest is GPR (ModR/M.reg = rd), source is YMM
                        // (ModR/M.rm = rs1, mod=11). No vvvv. Standard
                        // reg=rd / rm=rs1, NOT the FASM-swap MOVD/MOVQ
                        // shape. Inference probes `<mn> eax, ymm0`.
        MEM_LOAD_EXTEND,
                        // `movx rd64, <size> [base+idx*s+disp]` -- the
                        // extending memory load MOVX_RM (movzx / movsx /
                        // movsxd of a sub-quad memory operand into the FULL
                        // 64-bit dest). The reg-reg sibling MOVX_RR uses
                        // MOVX_RR_SIGNED ; this is its memory-source form,
                        // the same six BY_SIZE_SIGNED cells (movzx / movsx
                        // at 1 and 2 bytes, `mov r32` / movsxd at 4), each
                        // with the three displacement forms. Also drives the
                        // listing: full-width dest + sized memory operand,
                        // distinct from plain MOV_RM's partial-register
                        // `mov al, [mem]`.
        MI_BY_SIZE,     // `<mn> <size> [base + idx*s + disp], imm` over sizes
                        // 1/2/4/8 -- the memory-destination IMMEDIATE form.
                        // ModR/M.reg is a fixed /digit (there is NO register
                        // source), rm carries the base, and the immediate
                        // trails the displacement. Addressing is
                        // MEM_STORE_BY_SIZE's; the immediate handling is
                        // RI_BY_SIZE's. Always the FULL-width imm form (imm8
                        // at size=1, imm16 at 2, imm32 at 4/8 -- sign-extended
                        // to 64 by the ISA at size=8). Covers MOV_MI (C7 /0,
                        // C6 /0 at size 1), which has no imm8 shortform.
        MI_BY_SIZE_GROUP1,
                        // Same shape as MI_BY_SIZE PLUS an IMM_FITS_I8 variant
                        // for sizes 2/4/8 using opcode 0x83 (sign-extended
                        // imm8). Exactly the MI counterpart of
                        // RI_BY_SIZE_GROUP1, and for the same reason: the
                        // Group-1 ALU ops with a memory destination have the
                        // shorter 0x83 sibling. Dispatcher walks the shortform
                        // first; imms outside [-128,127] fall through to the
                        // full-width ALWAYS row. Covers CMP_MI (81 /7, 83 /7).
        AVX_XMM_FROM_GPR,
                        // `<mn> xmm, r32/r64` -- the VEX GPR->XMM move (VMOVD /
                        // VMOVQ, VEX.66.0F 6E, W from the mnemonic). Probed
                        // `<mn> xmm1, eax|rax`: ModR/M.reg = the XMM (rd),
                        // rm = the GPR (rs1), vvvv unused. The VEX twin of
                        // XMM_FROM_GPR, so AVX code moves a GPR into a vector
                        // register without a legacy-SSE instruction.
        AVX_3OP_RRI,
                        // `<mn> ymm, ymm, ymm, imm8` -- AVX 3-operand RR plus a
                        // trailing imm8 (VSHUFPS). AVX_3OP_RR's operand map
                        // (vvvv = rs1, rm = rs2) with imm_size 1.
        AVX_EXTRACT_RRI,
                        // `<mn> xmm, ymm, imm8` -- the extract direction
                        // (VEXTRACTF128, VEX.66.0F3A 19): the SOURCE ymm (rs1)
                        // in ModR/M.reg and the DESTINATION xmm (rd) in rm, so
                        // the row carries kRegFromRs1, plus a trailing imm8.
        AVX_INSERT_RRI,
                        // `<mn> ymm, ymm, xmm, imm8` -- the insert (VINSERTF128,
                        // VEX.256.66.0F3A 18): AVX_3OP_RRI's operand map with an
                        // xmm in rm, which FASM requires there.
        AVX_SCALAR_3OP_RRI,
                        // `<mn> xmm, xmm, xmm, imm8` -- AVX_3OP_RRI's operand map
                        // for a SCALAR op (VCMPSD / VCMPSS), which FASM accepts
                        // only on xmm registers: the same probe at xmm width.
        XCHG_RR_64,     // `xchg r64, r64` : REX.W 87 + ModR/M(reg=rd, rm=rs1), the
                        // form FASM emits (first operand in reg). Probed without
                        // RAX, whose `90+r` short form is a different encoding.
                        // Single-size (size=8).
        AVX_GPR_FROM_XMM,
                        // `<mn> r32|r64, xmm` -- the VEX XMM->GPR move (VMOVD /
                        // VMOVQ, VEX.66.0F 7E, W from the mnemonic): the SOURCE
                        // xmm (rs1) in ModR/M.reg and the DESTINATION GPR (rd) in
                        // rm, so the row carries kRegFromRs1. The VEX twin of
                        // GPR_FROM_XMM.
        AVX_CVT_TO_FP,  // `<mn> xmm, xmm, r64` -- VCVTSI2SD / VCVTSI2SS: rd in
                        // ModR/M.reg, the upper-lane source rs1 in VEX.vvvv, the
                        // GPR rs2 in rm, VEX.W1. The VEX twin of CVT_TO_FP.
        AVX_CVT_TO_FP_R32,
                        // AVX_CVT_TO_FP with an r32 source (VEX.W0).
        AVX_CVT_FROM_FP,// `<mn> r64, xmm` -- VCVT(T)SD2SI / VCVT(T)SS2SI: the GPR rd
                        // in ModR/M.reg, the xmm rs1 in rm, no vvvv, VEX.W1. The VEX
                        // twin of CVT_FROM_FP.
        AVX_CVT_FROM_FP_R32,
                        // AVX_CVT_FROM_FP with an r32 destination (VEX.W0).
        AVX_CVT_FROM_FP_MEM,
                        // `<mn> r64, [mem]` -- AVX_CVT_FROM_FP with a memory source:
                        // the GPR rd in ModR/M.reg, the address in rm (base rs1),
                        // VEX.W1, one row per displacement form.
        AVX_GPR_FROM_XMM_RI,
                        // `<mn> r64, xmm, imm8` -- VPEXTRQ (VEX.128.66.0F3A.W1 16):
                        // AVX_EXTRACT_RRI's map (the SOURCE xmm rs1 in ModR/M.reg,
                        // the DESTINATION GPR rd in rm, kRegFromRs1) plus the imm8.
        AVX_INSERT_RM_MEM_I,
                        // `<mn> ymm, ymm, [mem], imm8` -- VINSERTF128 from memory:
                        // AVX_PACKED_3OP_RM_MEM's map (rd in reg, rs1 in vvvv, the
                        // address in rm) plus a trailing imm8.
        AVX_PACKED_3OP_RM_MEM_YMM,
                        // AVX_PACKED_3OP_RM_MEM for an op with no xmm form (VPERMD):
                        // the same probe and map, its goldens at ymm alone.
        AVX_NARROW_RRI,
                        // `<mn> xmm, ymm, imm8` -- a narrowing op with an imm8
                        // (VCVTPS2PH, VEX.66.0F3A.W0 1D): AVX_EXTRACT_RRI's map, the
                        // dest HALF the source at every length (as AVX_2OP_ASYM_XMM_YMM),
                        // so it has an xmm-source and an EVEX zmm-source form too.
        AVX_NARROW_STORE_I,
                        // `<mn> [mem], ymm, imm8` -- AVX_NARROW_RRI to memory:
                        // AVX_MEM_STORE's map plus the imm8; half a vector is written.
        EVEX_EXTRACT_256_RRI,
                        // `<mn> ymm, zmm, imm8` -- VEXTRACTI64X4 / F64X4
                        // (EVEX.512.66.0F3A.W1 3B / 1B): AVX_EXTRACT_RRI's map one size
                        // up. EVEX ONLY: no VEX cell (variants_per_cell 0), so the encoder
                        // takes its EVEX cell always; prephorm probes it with the routing
                        // row its EvexForm carries in place of a VEX twin.
        EVEX_SHIFT_IMM_RRI,
                        // `<mn> zd, zs1, imm8` -- VPSRAQ (EVEX.66.0F.W1 72 /4 ib): AVX_SHIFT_IMM_RRI's
                        // map (the destination in vvvv, the source in rm, the /digit in reg, read
                        // off the probe), EVEX only, as EVEX_EXTRACT_256_RRI.
        EVEX_INSERT_256_RRI,
                        // `<mn> zmm, zmm, ymm, imm8` -- VINSERTF64X4 (EVEX.512.66.0F3A.W1
                        // 1A): AVX_INSERT_RRI's map one size up (rd in reg, rs1 in vvvv,
                        // rs2 in rm), EVEX only, as EVEX_EXTRACT_256_RRI.
        EVEX_3OP_RR,
                        // `<mn> zd, zs1, zs2` with no VEX form -- VPMAXSQ / VPMINSQ /
                        // VPMAXUQ / VPMINUQ (EVEX.66.0F38.W1 3D / 39 / 3F / 3B):
                        // AVX_3OP_RR's routing (rd in reg, rs1 in vvvv, rs2 in rm), EVEX
                        // only, as EVEX_EXTRACT_256_RRI.
        KMASK_FROM_GPR,
        GPR_FROM_KMASK,
        KMASK_RR,
                        // The opmask moves `kmovq k, r64` / `kmovq r64, k` / `kmovq k, k`
                        // (VEX.L0.F2.0F.W1 92 / 93, VEX.L0.0F.W1 90): rd in ModR/M.reg,
                        // rs1 in rm, no vvvv, a k register in the mask file's slot.
        KMASK_MEM_LOAD,
        KMASK_MEM_STORE,
                        // `kmovq k, qword [mem]` / `kmovq qword [mem], k` (VEX.L0.0F.W1 90 /
                        // 91): AVX_SCALAR_MEM_LOAD / STORE's map with a k register, a mask's
                        // reload and spill.
        KMASK_3OP,
                        // `<mn> kd, ks1, ks2` -- KANDQ / KANDNQ / KORQ / KXORQ
                        // (VEX.L1.0F.W1 41 / 42 / 45 / 47): rd in reg, rs1 in vvvv, rs2 in rm.
        KMASK_RRI,
                        // `<mn> kd, ks1, imm8` -- KSHIFTRQ / KSHIFTLQ (VEX.L0.66.0F3A.W1 31 / 33):
                        // KMASK_RR's routing (rd in reg, rs1 in rm, no vvvv) and an imm8.
        KMASK_TEST_RR,
                        // `<mn> ks1, ks2` writing only flags -- KORTESTB / KORTESTW
                        // (VEX.L0.66|NP.0F.W0 98): KMASK_RR's map, no destination (the
                        // compared pair moves to rd / rs1 before encoding, as VPTEST's).
        EVEX_CMP_K_RRI,
                        // `<mn> kd, zs1, zs2, imm8` -- a compare into a k register: VPCMP[U]Q /
                        // VPCMP[U]D (EVEX.66.0F3A 1F / 1E), VCMPPD / VCMPPS (EVEX.0F C2).
                        // AVX_3OP_RRI's routing with a k destination; EVEX only.
        EVEX_CMP_K_RMI,
                        // `<mn> kd, zs1, [mem], imm8` -- EVEX_CMP_K_RRI with the second operand in
                        // memory (rs2 / rs3 base and index, MemBasePos::Rs2); EVEX only, disp8*N.
        EVEX_GATHER,
        EVEX_GATHER_HALF_INDEX,
                        // `<mn> zd{k}, [base + idx*sc + disp]` -- the EVEX gathers: rd in reg, the
                        // VSIB index (rs3, a vector of the data's width, or for VGATHERDPD half of it)
                        // in SIB.index with EVEX.X / V', the base (rs2) in SIB.base, the mandatory
                        // write mask in aaa. EVEX only, disp8*N with N the element.
        EVEX_VEC_FROM_K,
                        // `<mn> zd, ks1` -- VPMOVM2Q / VPMOVM2D (EVEX.F3.0F38 38): each lane
                        // all ones where its mask bit is set; rd in reg, the k in rm. EVEX only.
        EVEX_EXTRACT_128_RRI,
                        // `<mn> xmm, zmm, imm8` -- VEXTRACTF32X4 (EVEX.512.66.0F3A.W0 19):
                        // EVEX_EXTRACT_256_RRI's map with an xmm destination, EVEX only.
        EVEX_INSERT_128_RRI,
                        // `<mn> zmm, zmm, xmm, imm8` -- VINSERTF32X4 (EVEX.512.66.0F3A.W0 18):
                        // EVEX_INSERT_256_RRI's map with an xmm inserted, EVEX only.
        EVEX_3OP_RRI,
                        // `<mn> zd, zs1, zs2, imm8` with no VEX form -- VSHUFF64X2
                        // (EVEX.512.66.0F3A.W1 23): EVEX_3OP_RR's routing plus an imm8.
        EVEX_COMPRESS_RR,
                        // `<mn> zd, zs1` -- VPCOMPRESSD / Q (EVEX.66.0F38 8B): EVEX_EXTRACT_256_RRI's
                        // map (the source in reg, the destination in rm), no imm8. EVEX only.
    };
    const char* fasm_mnemonic = nullptr;
    FasmKind    fasm_kind = FasmKind::UNSUPPORTED;
    // The EVEX form's FASM name where it differs from `fasm_mnemonic` (the ops whose EVEX twin
    // names a lane width, `vpand` -> `vpandq`). nullptr: prephorm probes
    // the zmm form under `fasm_mnemonic`, and an op FASM has no zmm form for is VEX-only.
    const char* evex_mnemonic = nullptr;

    // ---- Operand slots, flags, rs3
    //
    // Every column has a default; a row (designated initializers, in
    // instr_table.cpp) names only the ones it changes.
    //
    // `xmm_use_slots`:     which OPERAND SLOTS the op reads as XMM, beyond
    //                      what `getXmmDef` reports -- slots, not registers:
    //                      bit 0 = rs1 is an XMM use ; bit 1 = rs2 is an
    //                      XMM use ; bit 2 = rs3 is an XMM use (the fused
    //                      multiply-add pseudos).
    // `opcode_flag_defs` / `opcode_flag_uses`: per-flag rflag:: masks of
    //                      the flags the OPCODE writes / reads. Almost
    //                      every arithmetic op writes flags, almost no
    //                      SIMD op does ; Jcc / SETcc / CMOVcc / ADC /
    //                      SBB read them. An ASM_BLOCK's flag effects are
    //                      per INSTANCE (its payload's instructions), so
    //                      its row says nothing : a pass asks
    //                      InstrAccess::flagDefs / flagUses of the
    //                      instruction, never these columns.
    // `rs3_hint_physreg` / `rs3_forbidden`:
    //                      operand-3 constraint surface. rs3 exists in
    //                      EncoderInstruction (the 4th operand of
    //                      indexed ARITH_RM and future FMA) ; today no
    //                      op constrains it.
    uint8_t    xmm_use_slots    = 0;
    uint16_t   opcode_flag_defs = 0;
    uint16_t   opcode_flag_uses = 0;
    int8_t     rs3_hint_physreg = -1;
    PhysRegSet rs3_forbidden{};

    // ---- Operand-role classification ----------------------------------
    //
    // Defaults match the bulk-case behaviour ; only the ~50 affected
    // rows specify non-default values.
    //
    // `is_rd_use`     : rd is a USE, not a DEF. Memory stores (MOV_MR
    //                   family) carry the base address in rd, and
    //                   DROP's rd is the value being destroyed. False
    //                   for everything else.
    // `is_no_def`     : this opcode produces no register def. CMP/TEST
    //                   (flags only), Jcc/SETcc/X86_JMP/X86_RET (control
    //                   flow), scope/stack markers, RETURN/CORO_YIELD,
    //                   debug ops, NOP, ENTER/LEAVE_FRAME. False for
    //                   ops that produce an rd or callResult.
    // `mem_base_pos`  : where the memory base operand lives for `[base
    //                   + ... + disp]` ops. Rs1 for loads + LEA, Rd for
    //                   stores, Rs2 for ARITH_RM (load-fused). None for
    //                   non-memory ops.
    bool        is_rd_use         = false;
    bool        is_no_def         = false;
    MemBasePos  mem_base_pos      = MemBasePos::None;

    // Self-emitter classification. The default `DISPATCH` covers
    // most ops (table-driven via encode_row) ; only the special-handler
    // ops (SKIP, MOV_COALESCE, JCC, DIVMOD, CALL_DIRECT, etc.) need an
    // explicit override. See SelfEmitKind above for the per-kind shape ;
    // see `selfEmitKindFor()` in instr_table.cpp for the column read.
    SelfEmitKind self_emit_kind   = SelfEmitKind::DISPATCH;

    // `may_trap`: the op can FAULT on some operands (an integer division by zero, or
    // INT_MIN / -1), and Phorm makes the fault observable -- a [CRASH] report, an
    // actor's ExitReason::Exception. So it is not deleted when its result is unused
    // (InstrAccess::hasSideEffects folds this in) and not evaluated where it would
    // not have run; it is still pure for reuse and folding. gcc's may_trap_p.
    bool        may_trap          = false;

    // `imm_defined_bits`: 0 for an imm8 whose every bit means something; else the low bits it
    // defines, the rest reserved (VROUNDPS / PD: 4). An immediate setting a reserved bit is
    // refused by the encoder and the interpreter alike: the op's EVEX form can read those bits
    // (VRNDSCALE's scale), so the same instruction would differ by its registers.
    uint8_t     imm_defined_bits  = 0;

    // `clobbers_by_operand`: the op also writes a register that depends on the instruction's
    // operands, which `clobbers` cannot name: a shift by register its RCX, a gather its mask.
    // implicitOperands(instr) works out which.
    bool        clobbers_by_operand = false;
};

// The case labels of the FasmKinds with no VEX form (their one cell is EVEX: prephorm's
// evexFormOf), for prephorm's switches that treat them as one family -- nothing to infer or
// collect at VEX, one cell to emit.
#define PHORM_CASES_EVEX_ONLY_FASM_KINDS                         \
    case InstrDesc::FasmKind::EVEX_EXTRACT_256_RRI:              \
    case InstrDesc::FasmKind::EVEX_INSERT_256_RRI:               \
    case InstrDesc::FasmKind::EVEX_EXTRACT_128_RRI:              \
    case InstrDesc::FasmKind::EVEX_INSERT_128_RRI:               \
    case InstrDesc::FasmKind::EVEX_3OP_RRI:                      \
    case InstrDesc::FasmKind::EVEX_SHIFT_IMM_RRI:                \
    case InstrDesc::FasmKind::EVEX_3OP_RR:                       \
    case InstrDesc::FasmKind::EVEX_CMP_K_RRI:                    \
    case InstrDesc::FasmKind::EVEX_CMP_K_RMI:                    \
    case InstrDesc::FasmKind::EVEX_GATHER:                       \
    case InstrDesc::FasmKind::EVEX_GATHER_HALF_INDEX:            \
    case InstrDesc::FasmKind::EVEX_VEC_FROM_K:                   \
    case InstrDesc::FasmKind::EVEX_COMPRESS_RR

// Lookup the SelfEmitKind for `op`. Built around an explicit switch
// so MSVC's C4061 warns when a new Op is added without a case.
SelfEmitKind selfEmitKindFor(Op op);

// The table. Indexed by `static_cast<size_t>(op)`. Defined in
// `instr_table.cpp` as a designated-initializer array.
extern const InstrDesc kInstrTable[];

// `Op::NUM_OPS` sentinel; the table has exactly this many rows.
extern const size_t    kInstrTableSize;

// Rows only the self-emitter's own expansions encode -- rep movsb, DIVMOD's pieces, the
// stack probe's page touch: never IR. `#asm` resolves a mnemonic to one only when
// isAsmSurfaced says so.
bool isEmitTimeOnly(Op op);

// The emit-time rows `#asm` may spell: cbw/cwd/cdq/cqo and single-operand idiv/div and
// imul/mul (the widening multiply, RDX:RAX = RAX * r). Their implicit RAX/RDX are in the row
// (gpr_clobbers / implicit_gpr_uses), which is what #asm's clobber derivation reads, and the
// interpreter has a handler for each. The rest
// stay out: rep movs/stos hide RCX/RSI/RDI, and `xor ah, ah` names AH, which #asm cannot.
bool isAsmSurfaced(Op op);

// ============================================================================
// Runtime-registered Ops
// ============================================================================
//
// inphorm exposes an extension point so consumers (transphorm today, future
// AOT and external compilers tomorrow) can register their OWN Ops without
// adding them to inphorm's static enum. A runtime-registered Op:
//
//   - Gets an `Op` value in `[RUNTIME_OPS_BEGIN, MAX_OPS)`, indistinguishable
//     from a builtin at the type level (still `enum class Op`).
//   - MUST declare `self_emit_kind = SelfEmitKind::INVARIANT_VIOLATION`.
//     The encoder refuses to touch runtime-registered Ops -- the consumer
//     must route them through its own dispatch BEFORE reaching the encoder.
//     This is the layering boundary: inphorm encodes x86-64, the consumer
//     handles its own Op semantics.
//   - Looks up its metadata via `desc(op)` exactly like a builtin, with the
//     dispatcher partitioning builtin vs runtime by Op range.
//
// REGISTRATION ORDER IS THE COMPILER ABI. Cached pmod IR stores Op as a u16
// value, so a reordered registration set produces different runtime Op IDs
// and breaks pmod compatibility. The pmod compiler-hash check already
// invalidates cached pmods whenever the compiler binary changes, which
// catches any reorder as a natural side effect.


// MAX_BUILTIN_OPS pins the upper bound of the static `Op` enum. Builtin
// values fall in `[0, MAX_BUILTIN_OPS)`; runtime-registered values start at
// `MAX_BUILTIN_OPS` and stop at `MAX_OPS`.
inline constexpr size_t MAX_BUILTIN_OPS = static_cast<size_t>(Op::NUM_OPS);

// First Op value available for runtime registration. Cast back to `Op` so
// the rest of the codebase treats runtime Ops uniformly with builtins.
inline constexpr Op     RUNTIME_OPS_BEGIN = static_cast<Op>(MAX_BUILTIN_OPS);

// Register a consumer-owned Op. The descriptor's `self_emit_kind` MUST be
// `SelfEmitKind::INVARIANT_VIOLATION` (the encoder refuses to handle
// runtime-registered Ops; the consumer must intercept them before encoding).
// Returns the assigned Op value, which falls in
// `[RUNTIME_OPS_BEGIN, RUNTIME_OPS_BEGIN + (MAX_OPS - MAX_BUILTIN_OPS))`.
// The descriptor's `op` field is overwritten with the assigned value before
// the descriptor is stored.
//
// Throws `std::runtime_error` on:
//   - `self_emit_kind != INVARIANT_VIOLATION`
//   - the extension table is full (would exceed MAX_OPS)
//
// Not thread-safe -- intended to be called once at compiler startup before
// any IR generation runs.
Op registerInstr(InstrDesc d);

// Clear the runtime extension table. Test-only -- production code never
// unregisters, since pmod IR cached against the runtime IDs would lose its
// meaning. The constants and builtin table are unaffected.
void resetRuntimeInstrs();

// How many Ops have been runtime-registered so far. Useful for tests and for
// callers that want to enumerate the runtime range (e.g. a debug printer).
size_t numRuntimeInstrs();

// The runtime extension table (`registerInstr`): its rows, and how many are filled.
extern InstrDesc g_runtimeInstrs[MAX_OPS - MAX_BUILTIN_OPS];
extern size_t g_runtimeInstrCount;

// Throws: `op` is in neither range.
[[noreturn]] void descOutOfRange(Op op);

// Lookup metadata for `op`. Dispatches by Op value: builtin range reads
// from `kInstrTable`, runtime range reads from the extension table populated
// via `registerInstr`. Throws on out-of-range Op. Inline: every pass asks it
// of every instruction.
inline const InstrDesc& desc(Op op) {
    const size_t i = static_cast<size_t>(op);
    if (i < MAX_BUILTIN_OPS) return kInstrTable[i];
    const size_t rt = i - MAX_BUILTIN_OPS;
    if (rt < g_runtimeInstrCount) return g_runtimeInstrs[rt];
    descOutOfRange(op);
}

// The yes/no columns of an op's row that the passes ask of every instruction, packed: a row is
// 160 bytes, so a walk that reads one flag of each instruction's row misses the cache on most
// of them, where all the packed words fit in 2 KB.
enum OpFact : uint16_t {
    kOpKnown          = 1u << 0,   // the op has a row
    kOpRdUse          = 1u << 1,   // is_rd_use
    kOpNoDef          = 1u << 2,   // is_no_def
    kOpPure           = 1u << 3,   // is_pure
    kOpSideEffects    = 1u << 4,   // has_side_effects or may_trap
    kOpFullClobber    = 1u << 5,   // is_full_clobber_call
    kOpImplicitDefs   = 1u << 6,   // clobbers is not empty, or clobbers_by_operand
    kOpImplicitUses   = 1u << 7,   // implicit_uses is not empty
};
// mem_base_pos, in the bits above them.
constexpr uint32_t kOpMemBaseShift = 8;

// Every op's facts, indexed by Op: 0 for a value no op has. Worked out from the rows, the
// builtin ones at compile time and a runtime op's as registerInstr stores its row.
struct OpFactTable {
    uint16_t of[MAX_OPS];
};
extern OpFactTable g_opFacts;

// The OpFact bits of `op`. Throws on an out-of-range Op, as desc does. Inline for desc's reason.
inline uint32_t opFacts(Op op) {
    const size_t i = static_cast<size_t>(op);
    const uint32_t f = i < MAX_OPS ? g_opFacts.of[i] : 0u;
    if (f == 0) descOutOfRange(op);
    return f;
}

// The assemblers' spelling for the VEX encoding of an instruction they write in EVEX by default
// (GNU as, LLVM). FASM has no such spelling: prephorm's fasm_assemble gives it one.
inline constexpr char kVexSpelling[] = "{vex} ";

// The mnemonic `#asm` source names the row by: its fasm_mnemonic less kVexSpelling (the encoder
// picks VEX or EVEX from the registers and the width). nullptr where the row has none.
const char* asmMnemonic(const InstrDesc& row);

// Whether `imm` sets only bits `op` defines (InstrDesc::imm_defined_bits): what the encoder and the
// interpreter both require of an instruction.
bool immWithinDefinedBits(Op op, int64_t imm);

// ============================================================================
// Result latency, in cycles -- the ONE latency model
// ============================================================================
//
// How many cycles after an instruction issues its RESULT can be consumed by a
// dependent instruction. This is what a consumer needs to reason about a
// dependence chain's height; it is not a throughput or port model.
//
// WORST-CASE ACROSS MODERN x86-64, deliberately, and that direction is not
// arbitrary. A consumer ranks values by when they become ready:
//   - UNDER-estimating a latency makes a value look ready earlier than it is,
//     so it gets scheduled EARLY and the whole chain then waits on it. That is
//     the damaging error.
//   - OVER-estimating schedules it late, where nothing depends on it. Harmless.
// So when the number varies by microarchitecture we store the largest, and a
// mis-rank degrades gracefully.
//
// The variation is real but confined, measured across LLVM's own per-uarch
// scheduling models (SandyBridge, Haswell, Skylake, IceLake, AlderlakeP,
// LunarlakeP, Znver1/2, Atom):
//   simple ALU / shift-by-imm / bswap / mov   1 everywhere, for 15 years
//   rotate-by-imm                             2 SnB, 1 HSW..ICL, 2 ADL/LNL
//                                             (NOT monotonic over time)
//   shift/rotate-by-CL                        3 SnB..ICL, 2 ADL/LNL, 1 Zen
//   popcnt                                    3 Intel, 1 Zen
//   imul r32/r64                              4 Intel big cores, 6/12 Atom
//   L1 load                                   4-5
//   div / idiv                                76-102 on Skylake alone
// The ORDER is invariant even where the values are not, which is what makes a
// single generic table sound for ranking. LLVM does the same thing: `generic`,
// `x86-64` and `x86-64-v2` all use SandyBridgeModel.
//
// A function rather than an InstrDesc column ON PURPOSE: kInstrTable's rows are
// built by ~20 POSITIONAL macros, so a per-op override would need a variant of
// each and could be silently mis-positioned, while ~120 of 140 ops share the
// value 1. Grouping the exceptions by semantic class here is both shorter and
// harder to get wrong. Runtime-registered consumer Ops fall to the default.
uint8_t latencyOf(Op op);

// Latency of the dependent-issue step itself: one cycle for a register-to-
// register ALU op. Named so a consumer chaining N adds does not open-code 1.
inline constexpr uint8_t kAluLatency = 1;

// The element a write mask selects lanes of when `op` is masked: its
// EVEX encoding's lane width, 4 or 8 bytes (VMOVDQU's EVEX form is vmovdqu64: 8). 0 for an op
// the compiler never masks. A function, for latencyOf's reason: the masked ops are a few
// classes among the table's rows.
uint8_t maskLaneBytes(Op op);
