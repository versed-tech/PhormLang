#pragma once

#include <cstdint>

// ============================================================================
// inphorm Op enum -- standalone x86-64 encoder library
// ============================================================================
//
// inphorm encodes x86-64 machine instructions. The values below are real x86
// opcodes : data movement (MOV_RR / MOV_RM / MOV_MR / MOVX_RR / LEA_R),
// integer arithmetic (ADD_RR / SUB_RR / IMUL_RR / ...), bitwise / shift /
// rotate, comparisons (CMP_RR / TEST_RR), branches (X86_JMP / X86_Jcc),
// SETcc, calls (CALL_R, the actual `call r/m64` primitive), stack ops
// (PUSH_R / POP_R), and SSE/AVX (MOVSD_RR / ADDSD_RR / ...).
//
// Consumer-specific concepts (RAII drop, coroutine yield, name-resolved
// function calls, dispatch-table indirection, address sentinels, etc.) are
// NOT in this enum. They register at runtime through `registerInstr` (see
// instr_table.h) with `self_emit_kind = INVARIANT_VIOLATION`, and the
// consumer dispatches them through its own table before inphorm's byte
// emitter sees them. OpRegistry is the first such consumer.
//
// The two non-x86 sentinels :
//   UNINIT  -- index 0, default for a zero-initialised EncoderInstruction ;
//              never a real instruction
//   NUM_OPS -- one past the last enumerator, the upper bound for the static
//              range of Op values (`[0, NUM_OPS) = [0, MAX_BUILTIN_OPS)`).
//              Runtime-registered Ops live in `[MAX_BUILTIN_OPS, MAX_OPS)`.

#include <cstdint>
#include <cstddef>

// ============================================================================
// IR Operations
// ============================================================================

// Serialized width of an Op value in the .pmod byte stream. Track the
// Op enum's numeric range: when MAX_OPS (below) crosses the u16
// boundary, widen this ONE alias and every read/write site follows.
// Silently truncating an Op past this width corrupts every pmod that
// references a late-registered runtime op (CALL / DROP / SWITCH_BR).
using SerializedOp = uint16_t;

// In memory an Op is as wide as on the wire: with four bytes it would push the two tag bytes
// beside it in InstrCore (encoder_instruction.h) into a slot of their own.
enum class Op : uint16_t {
    // NOP / PHI / SPILL / RELOAD / RETURN are runtime-registered through
    // OpRegistry. Their runtime
    // IDs sit in [RUNTIME_OPS_BEGIN, MAX_OPS).

    // Sentinel value at index 0 -- used as the default for EncoderInstruction
    // (no machine-code shape, no interpreter handler ; reaching the encoder
    // or interpreter with this Op is an upstream bug).
    UNINIT,

    // =========================================================================
    // Function Calls
    // =========================================================================
    // CALL / CALL_INDIRECT : runtime-registered through OpRegistry.
    // The Phorm-specific call orchestration (name resolution, sentinel-patched
    // dispatch table, variadic ABI mirror, shadow-space policy) lives in the
    // consumer. The actual x86 primitive is CALL_R below.
    CALL_R,         // Call through register : `call rd` (FF /2). The
                    // consumer-side CALL / CALL_INDIRECT byte emitters
                    // decompose into MOV_RI + MOV_RM + CALL_R so the
                    // dispatcher encodes each primitive (no hand-encoded
                    // bytes).
    // FUNC_ADDR : runtime-registered through OpRegistry.

    // ALLOC_LOCALS / STACK_ALLOC / SCOPE_BEGIN / SCOPE_END / CONSUME_SLOT /
    // DEBUG_BOUNDS_CHECK are runtime-registered through OpRegistry, as are
    // DROP and CORO_YIELD.

    // =========================================================================
    // Closure Operations / Global Variable Operations
    // =========================================================================
    // GLOBAL_ADDR / RODATA_ADDR : runtime-registered.


    // =========================================================================
    // Register Allocation Support (eliminated before JIT/codegen)
    // =========================================================================
    COPY,              // rd = rs1 (CC lowering inserts, copy elimination removes)

    // =========================================================================
    // x86-64 GPR Data Movement
    // =========================================================================
    MOV_RR,            // mov rd, rs1           ; rd = rs1
    // MOVE_OWNERSHIP is runtime-registered through OpRegistry.
    MOV_RI,            // mov rd, imm64         ; rd = immediate

    // Plain sized load (x86 `mov`): rd = [rs1 + disp]. Width selected by
    // `size` (1, 2, 4, or 8 -- 0 is treated as 8). FLAG_SIGNED is ignored;
    // no extension beyond x86's own:
    //   size=1 -> mov rd8,  byte  [..]   (partial write, upper bits kept)
    //   size=2 -> mov rd16, word  [..]   (partial write, upper bits kept)
    //   size=4 -> mov rd32, dword [..]   (x86 zero-extends)
    //   size=8 -> mov rd64, qword [..]
    // The sign/zero-extending load is MOVX_RM; a typed load (Instr::load_rm)
    // is MOV_RM only for an unsigned size 4 or a size 8.
    MOV_RM,

    // Single sized store: [rd + disp] = rs1. Width selected by `size`
    // (1, 2, 4, or 8 — 0 is treated as 8). No FLAG_SIGNED — stores
    // truncate the source to the requested width regardless of
    // signedness; signed/unsigned interpretation only affects how a
    // matching load reads it back.
    MOV_MR,

    // =========================================================================
    // x86-64 GPR Arithmetic
    // =========================================================================
    ADD_RR,            // add rd, rs1           ; rd += rs1
    ADD_RI,            // add rd, imm           ; rd += immediate
    // Add-with-carry, rd + imm + CF -> rd. Reads the
    // carry flag AS WELL AS rd, unlike plain ADD. Encoded via
    // RI_BY_SIZE_GROUP1 (opcode group 80/81/83, /digit=2). Needed by
    // CRT-style logf/expf mantissa rounding : `SHR eax, N ; ADC eax,
    // 0` rounds by adding 1 iff the shifted-off top bit was set.
    ADC_RI,            // adc rd, imm           ; rd += immediate + CF
    SUB_RR,            // sub rd, rs1
    SUB_RI,            // sub rd, imm
    IMUL_RR,           // imul rd, rs1          ; signed multiply
    IMUL_RI,           // imul rd, imm
    IDIV_RR,           // idiv rd, rs1          ; signed divide
    IMOD_RR,           // imod rd, rs1          ; signed modulo
    UDIV_RR,           // udiv rd, rs1          ; unsigned divide
    UMOD_RR,           // umod rd, rs1          ; unsigned modulo
    NEG_R,             // neg rd                ; rd = -rd
    INC_R,             // inc rd
    DEC_R,             // dec rd

    // =========================================================================
    // x86-64 GPR Bitwise
    // =========================================================================
    AND_RR,            // and rd, rs1
    AND_RI,            // and rd, imm
    OR_RR,             // or rd, rs1
    OR_RI,             // or rd, imm
    XOR_RR,            // xor rd, rs1
    XOR_RI,            // xor rd, imm
    NOT_R,             // not rd
    SHL_RR,            // shl rd, rs1
    SHL_RI,            // shl rd, imm
    SHR_RR,            // shr rd, rs1           ; logical
    SHR_RI,            // shr rd, imm
    SAR_RR,            // sar rd, rs1           ; arithmetic
    SAR_RI,            // sar rd, imm
    ROL_RR,            // rol rd, rs1           ; rotate left by CL
    ROL_RI,            // rol rd, imm           ; rotate left by const
    ROR_RR,            // ror rd, rs1           ; rotate right by CL
    ROR_RI,            // ror rd, imm           ; rotate right by const

    // Read-modify-write with memory source: rd op= [rs1 + disp]. Size
    // field selects the operand width (4 = 32-bit, 8 = 64-bit). Emitted
    // by the IRGen fold that recognizes `MOV_RM[_DU] tmp, [base+disp];
    // ARITH_RR rd, tmp` chains and collapses them to a single
    // arith-with-memory instruction. Saves one mov per memory operand
    // and keeps the load addressing mode in the JIT-emitted instruction
    // — same shape as `add eax, dword [rcx + 8]` from production
    // codegen. Skipped for div/mod (IDIV uses RDX:RAX) and for shifts
    // (count comes from CL, never memory in this codegen).
    ADD_RM,            // add rd, [rs1 + disp]
    SUB_RM,            // sub rd, [rs1 + disp]
    IMUL_RM,           // imul rd, [rs1 + disp]
    AND_RM,            // and rd, [rs1 + disp]
    OR_RM,             // or  rd, [rs1 + disp]
    XOR_RM,            // xor rd, [rs1 + disp]

    // =========================================================================
    // x86-64 GPR Comparison (sets RFLAGS)
    // =========================================================================
    CMP_RR,            // cmp rs1, rs2          ; flags = rs1 - rs2
    CMP_RI,            // cmp rs1, imm
    CMP_RM,            // cmp rs1, [rs2 + rs3*scale + disp]
                       //                       ; load-fused, flags = rs1 - [mem]
    TEST_RR,           // test rs1, rs2         ; flags = rs1 & rs2
    TEST_RI,           // test rs1, imm
    TEST_RM,           // test rs1, [rs2 + rs3*scale + disp]
                       //                       ; load-fused, flags = rs1 & [mem]

    // =========================================================================
    // x86-64 Conditional Jumps (test RFLAGS)
    // =========================================================================
    X86_JE,            // je @label             ; jump if equal (ZF=1)
    X86_JNE,           // jne @label            ; jump if not equal
    X86_JL,            // jl @label             ; jump if less (signed)
    X86_JLE,           // jle @label
    X86_JG,            // jg @label
    X86_JGE,           // jge @label
    X86_JB,            // jb @label             ; jump if below (unsigned)
    X86_JBE,           // jbe @label
    X86_JA,            // ja @label
    X86_JAE,           // jae @label
    X86_JS,            // js @label             ; jump if sign
    X86_JNS,           // jns @label

    // =========================================================================
    // x86-64 Conditional Set (SETcc)
    // =========================================================================
    SETE_R,            // sete rd               ; rd = ZF ? 1 : 0
    SETNE_R,           // setne rd
    SETL_R,            // setl rd               ; signed
    SETLE_R,
    SETG_R,
    SETGE_R,
    SETB_R,            // unsigned
    SETBE_R,
    SETA_R,
    SETAE_R,

    // =========================================================================
    // x86-64 Address Calculation
    // =========================================================================
    LEA_R,             // lea rd, [rs1+disp]    ; rd = rs1 + disp

    // =========================================================================
    // x86-64 Control Flow
    // =========================================================================
    X86_JMP,           // jmp @label
    X86_RET,           // ret

    // =========================================================================
    // x86-64 Stack Operations
    // =========================================================================
    PUSH_R,            // push rs1              ; RSP -= 8, [RSP] = rs1
    POP_R,             // pop rd                ; rd = [RSP], RSP += 8
    PUSH_M,            // push qword [rd + disp] ; FF /6. Memory-only ;
                       //   no register source. Used by the context-switch
                       //   stub to push a saved RIP onto a foreign stack.

    // =========================================================================
    // SSE / x87 control-word save & restore  (memory-only, fixed /digit)
    // =========================================================================
    // These ops have ONE memory operand and a hard-coded ModR/M /digit
    // selecting the specific instruction within the opcode group. They're
    // emitted by the context-switch stub (platphorm/context_switch.cpp)
    // to round-trip the SSE MXCSR and x87 control word across fiber
    // switches ; Phorm IR doesn't otherwise reference them.
    STMXCSR_M,         // stmxcsr  dword [rd + disp]    ; 0F AE /3
    LDMXCSR_M,         // ldmxcsr  dword [rd + disp]    ; 0F AE /2
    FNSTCW_M,          // fnstcw   word  [rd + disp]    ; D9    /7
    FLDCW_M,           // fldcw    word  [rd + disp]    ; D9    /5

    // =========================================================================
    // SSE Scalar Operations (XMM, 64-bit double / 32-bit float)
    // =========================================================================
    MOVSD_RR,          // movsd xd, xs1
    MOVSD_RM,          // movsd xd, [rs1+disp]
    MOVSD_MR,          // movsd [rd+disp], xs1
    ADDSD_RR,          // addsd xd, xs1
    SUBSD_RR,          // subsd xd, xs1
    MULSD_RR,          // mulsd xd, xs1
    DIVSD_RR,          // divsd xd, xs1
    // SSE scalar-double with an IMMEDIATE FP-constant operand: `xd = xs1 OP
    // (double)imm`. 3-address SSA (rd=result, rs1=XMM first source,
    // rs2=NO_REG, imm=64-bit constant bit-pattern). The constant has NO
    // register in either file: the JIT emits it as labeled data after the
    // function code and references it RIP-relative (`op xd, [Lc]` — clang
    // folds FP constants the same way); the interpreter reads imm directly.
    // After coalescing rd==rs1 → `addsd rd, [Lc]`. SUBSD_RM/DIVSD_RM: the
    // constant is the subtrahend/divisor.
    ADDSD_RM,          // addsd xd, [const]   (xd = xs1 + (double)imm)
    SUBSD_RM,          // subsd xd, [const]   (xd = xs1 - (double)imm)
    MULSD_RM,          // mulsd xd, [const]   (xd = xs1 * (double)imm)
    DIVSD_RM,          // divsd xd, [const]   (xd = xs1 / (double)imm)
    SQRTSD_RR,         // sqrtsd xd, xs1
    UCOMISD_RR,        // ucomisd xs1, xs2      ; compare, set flags

    MOVSS_RR,          // movss xd, xs1
    MOVSS_RM,          // movss xd, [rs1+disp]
    MOVSS_MR,          // movss [rd+disp], xs1
    ADDSS_RR,          // addss xd, xs1
    SUBSS_RR,          // subss xd, xs1
    MULSS_RR,          // mulss xd, xs1
    DIVSS_RR,          // divss xd, xs1
    SQRTSS_RR,         // sqrtss xd, xs1
    UCOMISS_RR,        // ucomiss xs1, xs2

    // GPR <-> XMM bitcast (no conversion)
    MOVD_XR,           // movd xd, rs1    ; xmm[xd] = zero_extend(gpr[rs1][31:0])
    MOVD_RX,           // movd rd, xs1    ; gpr[rd] = zero_extend(xmm[xs1][31:0])
    MOVQ_XR,           // movq xd, rs1    ; xmm[xd] = bitcast<double>(gpr[rs1])
    MOVQ_RX,           // movq rd, xs1    ; gpr[rd] = bitcast<int64>(xmm[xs1])

    // =========================================================================
    // SSE Packed Operations (XMM, 128-bit vectors)
    // =========================================================================
    MOVAPD_RR,         // movapd xd, xs1        ; aligned packed double
    MOVAPD_RM,         // movapd xd, [rs1+disp]
    MOVAPD_MR,         // movapd [rd+disp], xs1
    ADDPD_RR,          // addpd xd, xs1
    SUBPD_RR,          // subpd xd, xs1
    MULPD_RR,          // mulpd xd, xs1
    DIVPD_RR,          // divpd xd, xs1

    MOVAPS_RR,         // movaps xd, xs1        ; aligned packed single
    MOVAPS_RM,         // movaps xd, [rs1+disp]
    MOVAPS_MR,         // movaps [rd+disp], xs1
    ADDPS_RR,          // addps xd, xs1
    SUBPS_RR,          // subps xd, xs1
    MULPS_RR,          // mulps xd, xs1
    DIVPS_RR,          // divps xd, xs1

    XORPS_RR,          // xorps xd, xs1         ; xd = xd ^ xs1. Used as the
                       // dependency-breaking zero idiom `xorps xd, xd`
                       // inserted before scalar converts / sqrtsd whose
                       // low-lane write merges the destination's upper bits
                       // (a false dep on the prior value). Rename-eliminated.

    // =========================================================================
    // AVX 256-bit Operations (YMM registers)
    // =========================================================================
    VMOVAPD_RR,        // vmovapd yd, ys1
    VMOVAPD_RM,        // vmovapd yd, [rs1+disp]
    VMOVAPD_MR,        // vmovapd [rd+disp], ys1
    VADDPD_RR,         // vaddpd yd, ys1, ys2   ; AVX 3-operand
    VSUBPD_RR,         // vsubpd yd, ys1, ys2
    VMULPD_RR,         // vmulpd yd, ys1, ys2
    VDIVPD_RR,         // vdivpd yd, ys1, ys2

    VMOVAPS_RR,        // vmovaps yd, ys1
    VMOVAPS_RM,        // vmovaps yd, [rs1+disp]
    VMOVAPS_MR,        // vmovaps [rd+disp], ys1
    VADDPS_RR,         // vaddps yd, ys1, ys2
    VSUBPS_RR,         // vsubps yd, ys1, ys2
    VMULPS_RR,         // vmulps yd, ys1, ys2
    VDIVPS_RR,         // vdivps yd, ys1, ys2

    // =========================================================================
    // Type Conversions (x86 encoding)
    // =========================================================================
    CVTSI2SD_RR,       // cvtsi2sd xd, rs1      ; int64 to double
    CVTTSD2SI_RR,       // cvttsd2si rd, xs1     ; double to int64 (truncate)
    CVTSD2SI_RR,        // cvtsd2si  rd, xs1     ; double to int64 (round per MXCSR)
    CVTSI2SS_RR,       // cvtsi2ss xd, rs1      ; int64 to float
    CVTTSS2SI_RR,       // cvttss2si rd, xs1     ; float to int64 (truncate)
    CVTSS2SI_RR,        // cvtss2si  rd, xs1     ; float to int64 (round per MXCSR)
    CVTSD2SS_RR,       // cvtsd2ss xd, xs1      ; double to float
    CVTSS2SD_RR,       // cvtss2sd xd, xs1      ; float to double

    // =========================================================================
    // Single sized register-to-register extension: rd64 = extend(rs1).
    // size selects the source width (1, 2, or 4); FLAG_SIGNED chooses
    // sign-extending (movsx / movsxd) vs zero-extending (movzx / mov
    // r32, r32) semantics. (size=8 is meaningless here -- that's just
    // MOV_RR.)
    MOVX_RR,

    // =========================================================================
    // BMI1/SSE4.2 single-source GPR ops with F3 prefix : rd = op(rs1).
    //   F3 [REX.W] 0F BC /r  -- tzcnt rd, rs1  (count trailing zeros)
    // 64-bit only (size=8 implicit). rd is purely a destination ; rs1 is
    // a pure source. TZCNT (not BSF): rs1 == 0 gives rd = 64, the operand width,
    // where BSF leaves rd undefined.
    TZCNT_RR,           // tzcnt rd, rs1

    // =========================================================================
    // SSE scalar-double arithmetic with a GENERAL memory source operand:
    //   addsd/subsd/mulsd/divsd xd, [base(rs2) + index(rs3)*scale + disp]
    // The load-fused form (foldFpLoadIntoSse) -- distinct from ADDSD_RM..,
    // which fold a RIP-relative CONSTANT-pool operand. Kept separate so each
    // op has a single encoding + operand shape (no imm/mem overload) and the
    // const form's module serialization is untouched. rd is the accumulator
    // (UseDef after emit_prepare's `movsd rd, rs1` 2-address prefix); rs2/rs3
    // are GPR address registers.
    ADDSD_RM_MEM,      // addsd xd, [rs2 + rs3*scale + disp]
    SUBSD_RM_MEM,      // subsd xd, [rs2 + rs3*scale + disp]
    MULSD_RM_MEM,      // mulsd xd, [rs2 + rs3*scale + disp]
    DIVSD_RM_MEM,      // divsd xd, [rs2 + rs3*scale + disp]

    // Single-precision siblings. Same shape / role as the SD forms
    // above ; encoder prefix F3 instead of F2. Enables foldFpLoadIntoSse
    // to fuse a MOVSS_RM constant/table load directly into the consuming
    // scalar-float SSE op, so `movss xmm2, [K]; mulss xmm1, xmm2` becomes
    // `mulss xmm1, [K]`. Load-bearing for math_fast log_f / exp_f whose
    // Horner chains reference 7 FP constants each.
    ADDSS_RM_MEM,      // addss xd, [rs2 + rs3*scale + disp]
    SUBSS_RM_MEM,      // subss xd, [rs2 + rs3*scale + disp]
    MULSS_RM_MEM,      // mulss xd, [rs2 + rs3*scale + disp]
    DIVSS_RM_MEM,      // divss xd, [rs2 + rs3*scale + disp]

    // Scalar SSE ordered compare with a general memory source operand :
    //   ucomiss xs1, [rs2 + rs3*scale + disp]   (32-bit float compare)
    //   ucomisd xs1, [rs2 + rs3*scale + disp]   (64-bit double compare)
    // Non-RMW compare : reads xs1 (in rs1) and a scalar float/double from
    // memory, sets ZF/PF/CF, no register write. CF = (xs1 < mem) for the
    // ordered path ; ZF=PF=CF=1 for unordered (NaN). Lets a compare
    // against memory (`ucomiss xmm2, [r8 + THRESH]`) be one instruction
    // instead of a `movss` into a scratch register plus a register
    // compare.
    UCOMISS_RM_MEM,    // ucomiss xs1, [rs2 + rs3*scale + disp]  ; scalar f32 compare
    UCOMISD_RM_MEM,    // ucomisd xs1, [rs2 + rs3*scale + disp]  ; scalar f64 compare

    // Indirect jump through register : `jmp rd` (FF /4) -- the CALL_R sibling.
    // Used ONLY by the TCO tail-call lowering (lower_tail_jmp) in the post-emit
    // linear IR : `mov r10,[table+id*8] ; jmp r10`. Created at byte-emit time
    // (after block-layout), so it needs no CFG / operand-shape wiring -- the
    // encoder table emits it from the INDIRECT_BR_R FasmKind ("jmp" -> FF /4).
    // A control terminator : unlike CALL_R it does not clobber.
    JMP_R,

    // =========================================================================
    // Inline assembly (#asm directive)
    // =========================================================================
    // One IR Instruction per `#asm { ... }` block. The instruction carries
    // an index into the host Function's `asmBlockPayloads` side table that
    // holds the constraint list + the pre-decoded inner instructions.
    // RegAlloc + verifier see a single opaque instruction with explicit
    // def-set (outs union clobbers) and use-set (ins) ; the marshal-MOV
    // pass synthesizes MOVs around it, and the emitter walks the
    // payload through `emit_synth`.
    ASM_BLOCK,

    // ASM_LABEL_DEF -- label-definition pseudo-op. Only appears
    // inside an ASM_BLOCK's inner-instruction payload ; the ASM_BLOCK
    // emit loop walks the payload, and when it sees ASM_LABEL_DEF it
    // calls `MachBuffer::bind(labelIds[imm])` (no bytes emitted) --
    // `imm` carries the block-local label index the type-checker
    // assigned. Jump instructions (X86_JMP / X86_JE / ...) whose
    // target is a same-block label carry that index in their own
    // `imm` slot, and the emit loop pairs them with
    // `MachBuffer::use(labelIds[imm], Rel32)` after `emit_synth`.
    // The encoder-side dispatch is `SelfEmitKind::SKIP` : bytes for
    // a bare LABEL_DEF are zero. Matches LLVM MC / AsmJit / GAS.
    ASM_LABEL_DEF,

    // ASM_ALIGN -- `ALIGN n[, budget]` inside an `#asm` block: pad to an n-byte
    // boundary with at most `budget` bytes (default n-1). `imm` = n, `disp` =
    // budget. Payload-only, like ASM_LABEL_DEF; the emit loop calls
    // `MachBuffer::align(n, budget)`. A block that states its own alignment owns
    // it: the automatic loop-head padding (asmLoopAlignBudgets) is off for it, so
    // a transcribed listing reproduces its padding exactly.
    ASM_ALIGN,

    // =========================================================================
    // Super-Instructions (peephole-fused sequences)
    // =========================================================================
    // ENTER_FRAME / LEAVE_FRAME / CMP_RI_J* / TEST_RR_J* are runtime-
    // registered through `OpRegistry` (see transphorm/op_registry.h
    // and inphorm's `registerInstr` extension point) ; the runtime IDs
    // sit in `[RUNTIME_OPS_BEGIN, MAX_OPS)`.

    // =========================================================================
    // Broader op coverage for #asm kernels
    // =========================================================================
    // So #asm bodies can use min/max/popcnt/bit-mask SIMD/conditional-
    // move. Each follows the same kInstrTable + opshape + interp + emit
    // wiring as its closest analog (MULSD_RR for the SSE_SD_RR
    // family, TZCNT_RR for the BMI single-source family). Position at the
    // end so only NUM_OPS shifts (kInstrTable is indexed by Op value).
    MAXSD_RR,          // maxsd xd, xs1   ; xd = max(xd, xs1) -- RMW scalar
    MINSD_RR,          // minsd xd, xs1   ; xd = min(xd, xs1) -- RMW scalar
    ANDPD_RR,          // andpd xd, xs1   ; xd &= xs1 (packed double) -- RMW SIMD bit-mask
    // Scalar single-precision (F3 prefix) :
    MAXSS_RR,          // maxss xd, xs1
    MINSS_RR,          // minss xd, xs1
    // Packed-double bitwise (66 prefix) :
    ORPD_RR,           // orpd  xd, xs1   ; xd |= xs1 (packed double bits)
    XORPD_RR,          // xorpd xd, xs1   ; xd ^= xs1
    ANDNPD_RR,         // andnpd xd, xs1  ; xd = (~xd) & xs1
    // Packed-single bitwise (no prefix) -- the AVX-free SSE float bitops.
    // XORPS_RR is earlier (zero-idiom).
    ANDPS_RR,          // andps  xd, xs1  ; xd &= xs1 (packed single bits)
    ORPS_RR,           // orps   xd, xs1
    ANDNPS_RR,         // andnps xd, xs1
    // Packed-integer bitwise (66 prefix, integer-class encoding) :
    PXOR_RR,           // pxor  xd, xs1   ; xd ^= xs1 (integer SIMD)
    PAND_RR,           // pand  xd, xs1   ; xd &= xs1
    POR_RR,            // por   xd, xs1   ; xd |= xs1
    PANDN_RR,          // pandn xd, xs1   ; xd = (~xd) & xs1
    // BMI1 single-source GPR bit-count (F3 + REX.W) :
    POPCNT_RR,         // popcnt rd, rs1  ; population count (set bits in rs1)
    LZCNT_RR,          // lzcnt  rd, rs1  ; leading zero count
    // Byte-swap GPR.
    // Phorm 1-operand RMW : `rd = bswap(rd)`. Direct hardware support for
    // endian conversion ; single-cycle replacement for the typical
    // 4-byte-shift software variant. Encoded `REX.W [REX.B] 0F C8+r` --
    // 2-byte opcode with the register packed into the second byte's low
    // 3 bits ; see FasmKind::BSWAP_R64.
    BSWAP_R,           // bswap rd
    // CMOVcc family. 16 conditional moves.
    // RMW : `if (cond) rd = rs1` -- the false-condition case keeps rd
    // unchanged. Reads RFLAGS. Same FasmKind::CMOVCC_RR shape : `REX.W
    // [REX.R][REX.B] 0F 4X ModR/M(11, rd.low3, rs1.low3)` per variant.
    // Enables branchless lowering of int select / int abs / int min/max.
    CMOVE_RR,          // cmove   rd, rs1  ; if ZF=1 (equal)
    CMOVNE_RR,         // cmovne  rd, rs1  ; if ZF=0 (not equal)
    CMOVL_RR,          // cmovl   rd, rs1  ; signed less than
    CMOVLE_RR,         // cmovle  rd, rs1  ; signed <=
    CMOVG_RR,          // cmovg   rd, rs1  ; signed >
    CMOVGE_RR,         // cmovge  rd, rs1  ; signed >=
    CMOVB_RR,          // cmovb   rd, rs1  ; unsigned <
    CMOVBE_RR,         // cmovbe  rd, rs1  ; unsigned <=
    CMOVA_RR,          // cmova   rd, rs1  ; unsigned >
    CMOVAE_RR,         // cmovae  rd, rs1  ; unsigned >=
    CMOVS_RR,          // cmovs   rd, rs1  ; SF=1 (negative)
    CMOVNS_RR,         // cmovns  rd, rs1  ; SF=0 (non-negative ; used by abs(int))
    CMOVO_RR,          // cmovo   rd, rs1  ; OF=1 (signed overflow)
    CMOVNO_RR,         // cmovno  rd, rs1
    CMOVP_RR,          // cmovp   rd, rs1  ; PF=1 (parity even)
    CMOVNP_RR,         // cmovnp  rd, rs1
    // SSE2 packed integer compare. RMW :
    // `rd = (rd == rs1) ? all-1s : all-0s` per lane. Lane width per
    // suffix : B=16x1B, W=8x2B, D=4x4B, Q=2x8B. Result is the canonical
    // mask form for SIMD scan kernels (Teddy-4 / strchr / regex byte-
    // class match) -- feed it into PMOVMSKB to materialize a 16-bit
    // bitmap, then TZCNT for the first-match position. PCMPEQQ is
    // SSE4.1 ; PCMPGTQ is SSE4.2.
    PCMPEQB_RR,        // pcmpeqb xd, xs1
    PCMPEQW_RR,        // pcmpeqw xd, xs1
    PCMPEQD_RR,        // pcmpeqd xd, xs1
    PCMPEQQ_RR,        // pcmpeqq xd, xs1
    // Signed packed-integer compare-greater (`rd = (rd > rs1) ? -1 : 0`
    // per lane, signed). Companion to PCMPEQ* ; together they cover the
    // SIMD ordered-compare pattern (b > a OR b == a -> b >= a, etc).
    PCMPGTB_RR,        // pcmpgtb xd, xs1
    PCMPGTW_RR,        // pcmpgtw xd, xs1
    PCMPGTD_RR,        // pcmpgtd xd, xs1
    PCMPGTQ_RR,        // pcmpgtq xd, xs1
    // Packed byte mask extract : 16-bit bitmap (one bit per byte) of
    // the source XMM's per-byte MSBs into a GPR. Completes the standard
    // SIMD scan kernel (pcmpeqb -> pmovmskb -> tzcnt). NOT RMW : rd is
    // pure-write GPR. Encoded `66 0F D7 /r` -- same shape as MOVD_RX,
    // reuses FasmKind::GPR_FROM_XMM.
    PMOVMSKB_RR,       // pmovmskb rd, xs1 (GPR <- XMM)
    // Packed byte shuffle (SSSE3). RMW :
    // for each byte i, if rs1.byte[i].MSB set then rd.byte[i] = 0,
    // else rd.byte[i] = rd_old.byte[rs1.byte[i] & 0x0F]. I.e. dst is
    // the 16-entry byte LUT, src is the per-lane index. THE hot lookup
    // in Teddy-4 regex / strchr-style SIMD scan / many crypto kernels.
    // Encoded `66 0F 38 00 /r` -- 3-byte opcode under the 66 prefix,
    // reuses SSE_PD_RR FasmKind (PCMPEQQ uses the same encoding shape
    // transparently). Placed here in the enum to
    // match its position in kInstrTable (right after PMOVMSKB_RR) --
    // the position invariant `kInstrTable[i].op == i` requires the
    // enum order to mirror the table row order.
    PSHUFB_RR,         // pshufb xd, xs1
    // Packed dword shuffle (SSE2). NOT
    // RMW : `rd.dword[i] = rs1.dword[(imm8 >> (i*2)) & 3]` for i=0..3.
    // The parser / type-check / IRGen support for IMM operands is
    // general (any op that takes a trailing imm8 works through the same
    // path). Encoded `66 0F 70 /r ib` ; uses FasmKind PSHUFD_RI.
    PSHUFD_RI,         // pshufd xd, xs1, imm8
    // Concatenate-and-shift (SSSE3). RMW :
    // form the 256-bit concatenation (xd_old << 128) | rs1, shift right
    // by imm8 BYTES, write the low 128 bits back to xd. The standard
    // SIMD sliding-window primitive (regex / string-search / crypto).
    // Encoded `66 0F 3A 0F /r ib` -- 3-byte opcode + imm8. Uses
    // FasmKind PALIGNR_RI (the PSHUFD_RI shape extended with the
    // 3rd opcode byte).
    PALIGNR_RI,        // palignr xd, xs1, imm8
    // SSE2 imm8 shift family. 10 ops
    // sharing one FasmKind SSE_SHIFT_IMM_RI for the `/digit` ModR/M
    // shape : `66 0F 7X /digit ib` where opcode byte 71/72/73 selects
    // lane width (word/dword/qword + dquad) and the /digit selects
    // shift type (2=SRL/SRLDQ, 3=SRLDQ-byte, 4=SRA, 6=SLL/SLLDQ,
    // 7=SLLDQ-byte). All RMW : rd is the operand register, imm is
    // the shift count. Phorm IR has only `rd` + `imm` (no rs2).
    //
    // Full 128-bit byte shifts (treat xmm as a 128-bit int and shift
    // by imm BYTES) :
    PSLLDQ_RI,         // pslldq xd, imm8   ; 66 0F 73 /7 ib
    PSRLDQ_RI,         // psrldq xd, imm8   ; 66 0F 73 /3 ib
    // Per-word (16-bit lane) bit shifts (8 lanes) :
    PSLLW_RI,          // psllw  xd, imm8   ; 66 0F 71 /6 ib
    PSRLW_RI,          // psrlw  xd, imm8   ; 66 0F 71 /2 ib
    PSRAW_RI,          // psraw  xd, imm8   ; 66 0F 71 /4 ib (arithmetic)
    // Per-dword (32-bit lane) bit shifts (4 lanes) :
    PSLLD_RI,          // pslld  xd, imm8   ; 66 0F 72 /6 ib
    PSRLD_RI,          // psrld  xd, imm8   ; 66 0F 72 /2 ib
    PSRAD_RI,          // psrad  xd, imm8   ; 66 0F 72 /4 ib (arithmetic)
    // Per-qword (64-bit lane) bit shifts (2 lanes ; no PSRAQ in SSE,
    // it's AVX-512-only) :
    PSLLQ_RI,          // psllq  xd, imm8   ; 66 0F 73 /6 ib
    PSRLQ_RI,          // psrlq  xd, imm8   ; 66 0F 73 /2 ib
    // Partial-vector word shuffles (SSE2).
    // Same shape as PSHUFD with a different prefix : F2 for the low-4-
    // words variant, F3 for the high-4-words variant. NON-RMW. Reuses
    // FasmKind PSHUFD_RI ; prephorm's infer records whatever prefix
    // FASM emits.
    PSHUFLW_RI,        // pshuflw xd, xs1, imm8  ; F2 0F 70 /r ib
    PSHUFHW_RI,        // pshufhw xd, xs1, imm8  ; F3 0F 70 /r ib
    // BMI1/2 VEX-encoded family.
    // 3-operand GPR ops with the source-1 register encoded in VEX.vvvv
    // and source-2 in ModR/M.rm ; destination in ModR/M.reg.
    //   `rd = rs1 OP rs2`   (non-RMW ; all three operands distinct)
    // All share FasmKind BMI_VEX_3OP_RR.
    ANDN_RR,           // andn rd, rs1, rs2   ; rd = ~rs1 & rs2 (BMI1 ; VEX.LZ.0F38.W1 F2)
    PEXT_RR,           // pext rd, rs1, rs2   ; parallel bit extract (BMI2 ; VEX.LZ.F3.0F38.W1 F5)
    PDEP_RR,           // pdep rd, rs1, rs2   ; parallel bit deposit  (BMI2 ; VEX.LZ.F2.0F38.W1 F5)
    SHLX_RR,           // shlx rd, rs1, rs2   ; flag-preserving SHL (BMI2 ; VEX.LZ.66.0F38.W1 F7)
    SHRX_RR,           // shrx rd, rs1, rs2   ; flag-preserving SHR (BMI2 ; VEX.LZ.F2.0F38.W1 F7)
    SARX_RR,           // sarx rd, rs1, rs2   ; flag-preserving SAR (BMI2 ; VEX.LZ.F3.0F38.W1 F7)
    // AVX2 packed integer 3-op family.
    // 256-bit YMM forms only.
    // All NON-RMW : `rd = rs1 OP rs2`. Share FasmKind::AVX_3OP_RR ;
    // prephorm's infer + the row's mmmmm field handle both
    // the 0F-escape ops (most below) and the 0F38-escape variants
    // (VPCMPEQQ / VPCMPGTQ) transparently from the FASM probe.
    //
    // Lane-wise integer add (VEX.256.66.0F.WIG <op> /r) :
    VPADDB_RR,         // vpaddb ymm, ymm, ymm   ; 32 x i8 add
    VPADDW_RR,         // vpaddw ymm, ymm, ymm   ; 16 x i16 add
    VPADDD_RR,         // vpaddd ymm, ymm, ymm   ; 8 x i32 add
    VPADDQ_RR,         // vpaddq ymm, ymm, ymm   ; 4 x i64 add
    // Lane-wise integer subtract :
    VPSUBB_RR,         // vpsubb ymm, ymm, ymm
    VPSUBW_RR,         // vpsubw ymm, ymm, ymm
    VPSUBD_RR,         // vpsubd ymm, ymm, ymm
    VPSUBQ_RR,         // vpsubq ymm, ymm, ymm
    // Lane-wise i32 multiply, low 32 bits (VEX.256.66.0F38.WIG 40 /r). AVX2 has no
    // packed i64 multiply (VPMULLQ is AVX-512).
    VPMULLD_RR,        // vpmulld ymm, ymm, ymm  ; 8 x i32, wrapping
    // Packed bitwise (full 256-bit) :
    VPAND_RR,          // vpand  ymm, ymm, ymm   ; rd = rs1 & rs2
    VPANDN_RR,         // vpandn ymm, ymm, ymm   ; rd = ~rs1 & rs2
    VPOR_RR,           // vpor   ymm, ymm, ymm
    VPXOR_RR,          // vpxor  ymm, ymm, ymm
    // Packed compare-equal (lane = -1 on match, 0 on miss) :
    VPCMPEQB_RR,       // vpcmpeqb ymm, ymm, ymm
    VPCMPEQW_RR,       // vpcmpeqw ymm, ymm, ymm
    VPCMPEQD_RR,       // vpcmpeqd ymm, ymm, ymm
    VPCMPEQQ_RR,       // vpcmpeqq ymm, ymm, ymm  ; 0F38 escape
    // Signed packed compare-greater :
    VPCMPGTB_RR,       // vpcmpgtb ymm, ymm, ymm
    VPCMPGTW_RR,       // vpcmpgtw ymm, ymm, ymm
    VPCMPGTD_RR,       // vpcmpgtd ymm, ymm, ymm
    VPCMPGTQ_RR,       // vpcmpgtq ymm, ymm, ymm  ; 0F38 escape

    // =========================================================================
    // AVX Unaligned Move
    // =========================================================================
    // Same 3-address shape as VMOVAPD / VMOVAPS (RR/RM/MR) -- only the
    // opcode byte differs (VMOVAPS = 0F 28/29 ; VMOVUPS = 0F 10/11). No
    // alignment check in software ; the interpreter and JIT paths handle
    // unaligned addresses uniformly. Needed for loading polynomial
    // inputs from unaligned buffers in math_fast.
    VMOVUPD_RR,        // vmovupd yd, ys1
    VMOVUPD_RM,        // vmovupd yd, [rs1+disp]
    VMOVUPD_MR,        // vmovupd [rd+disp], ys1
    VMOVUPS_RR,        // vmovups yd, ys1
    VMOVUPS_RM,        // vmovups yd, [rs1+disp]
    VMOVUPS_MR,        // vmovups [rd+disp], ys1

    // =========================================================================
    // AVX / AVX2 Broadcast
    // =========================================================================
    // Splat a scalar (32-bit float or 64-bit double) to all lanes of a
    // YMM. The memory-source forms (AVX) load an m32/m64 ; the
    // register-source forms (AVX2) take an XMM source and broadcast
    // its low lane. Used for loading Horner coefficients into all
    // 8 (PS) / 4 (PD) YMM lanes in math_fast.
    VBROADCASTSS_RM,   // vbroadcastss ymm, [rs1+disp]  ; m32 -> 8x f32
    VBROADCASTSD_RM,   // vbroadcastsd ymm, [rs1+disp]  ; m64 -> 4x f64
    VBROADCASTSS_RR,   // vbroadcastss ymm, xmm         ; AVX2
    VBROADCASTSD_RR,   // vbroadcastsd ymm, xmm         ; AVX2

    // =========================================================================
    // FMA3 Fused Multiply-Add
    // =========================================================================
    // 3-operand YMM form ; encoding matches AVX 3-op RR (VEX + 0F38
    // escape + opcode 0xA8/0xB8/0xA9/0xB9). The "213" and "231" digits
    // encode which two of (dst, src1, src2) form the multiplicands
    // and which is the addend :
    //   VFMADD213PS ymm0, ymm1, ymm2  ; ymm0 = ymm0*ymm1 + ymm2
    //   VFMADD231PS ymm0, ymm1, ymm2  ; ymm0 = ymm1*ymm2 + ymm0
    // Both are RMW (dst is read AND written). See isReadModifyWrite in
    // inphorm/ir_ops.cpp.
    VFMADD213PS_RR,    // vfmadd213ps ymm, ymm, ymm  ; rd = rd*rs1 + rs2 (packed f32)
    VFMADD213PD_RR,    // vfmadd213pd ymm, ymm, ymm  ; rd = rd*rs1 + rs2 (packed f64)
    VFMADD231PS_RR,    // vfmadd231ps ymm, ymm, ymm  ; rd = rs1*rs2 + rd (packed f32)
    VFMADD231PD_RR,    // vfmadd231pd ymm, ymm, ymm  ; rd = rs1*rs2 + rd (packed f64)

    // =========================================================================
    // AVX Square Root
    // =========================================================================
    // Packed forms (YMM, 2-operand) : full-vector sqrt, same shape as
    // VMOVAPS_RR. Scalar forms (XMM, 3-operand) : dst = merge(rs1
    // upper lanes, sqrt(rs2 low lane)) -- VEX-encoded scalar convention.
    VSQRTPS_RR,        // vsqrtps ymm, ymm            ; 8x sqrt(f32)
    VSQRTPD_RR,        // vsqrtpd ymm, ymm            ; 4x sqrt(f64)
    VSQRTSS_RR,        // vsqrtss xmm, xmm, xmm       ; scalar f32 sqrt
    VSQRTSD_RR,        // vsqrtsd xmm, xmm, xmm       ; scalar f64 sqrt

    // =========================================================================
    // AVX Type Conversions
    // =========================================================================
    // Packed float <-> int32 conversions. All 2-op RR (AVX_2OP_RR
    // reuse) ; the prefix byte discriminates the direction / rounding
    // mode :
    //   VCVTPS2DQ  : 66 0F 5B  ; 8x f32 -> 8x i32 (banker's round)
    //   VCVTDQ2PS  : NP 0F 5B  ; 8x i32 -> 8x f32
    //   VCVTTPS2DQ : F3 0F 5B  ; 8x f32 -> 8x i32 (truncated)
    VCVTPS2DQ_RR,      // vcvtps2dq  ymm, ymm  ; float -> int32 (rounded)
    VCVTDQ2PS_RR,      // vcvtdq2ps  ymm, ymm  ; int32 -> float
    VCVTTPS2DQ_RR,     // vcvttps2dq ymm, ymm  ; float -> int32 (truncated)
    // Scalar (XMM, L=0) variant of VCVTDQ2PS. Reads low 4 i32 lanes,
    // converts each to f32, writes to xd (upper 128 zeroed per VEX
    // rule). For an exponent int-to-float step without bouncing
    // through CVTSI2SS. Distinct
    // FasmKind AVX_2OP_RR_XMM probes with xmm operands so the VEX L
    // bit lands at 0.
    VCVTDQ2PS_XMM_RR,  // vcvtdq2ps xmm, xmm   ; 4x i32 -> 4x f32

    // =========================================================================
    // AVX Rounding
    // =========================================================================
    // Packed float rounding with imm8-selected mode :
    //   imm8[3:0] : 00=nearest-even, 01=floor, 10=ceil, 11=trunc,
    //               1XX=use MXCSR RC (with the 100 bit as
    //               "current-rounding-mode")
    // Encoding : VEX + 0F3A escape + opcode (0x08 for PS, 0x09 for PD)
    // + imm8 mode byte. FasmKind AVX_2OP_RRI (probe with ymm).
    VROUNDPS_RI,       // vroundps ymm, ymm, imm8  ; 8x round(f32, mode)
    VROUNDPD_RI,       // vroundpd ymm, ymm, imm8  ; 4x round(f64, mode)

    // =========================================================================
    // AVX Variable Blend
    // =========================================================================
    // 4-operand register form (VEX + 0F3A + opcode + ModR/M + Is4).
    // Selects per-lane between rs1 and rs2 based on the sign bit of
    // the corresponding lane in rs3 (mask). Encoding routes rs3 into
    // the upper nibble of a trailing imm8 byte via kMaskInImm4.
    //   VBLENDVPS ymm_dst, ymm_src1, ymm_src2, ymm_mask
    //     for each 32-bit lane i :
    //       dst[i] = (mask[i] & sign_bit) ? src2[i] : src1[i]
    VBLENDVPS_RR,      // vblendvps ymm, ymm, ymm, ymm  ; per-lane f32 select
    VBLENDVPD_RR,      // vblendvpd ymm, ymm, ymm, ymm  ; per-lane f64 select

    // =========================================================================
    // CVT r32 variants
    // =========================================================================
    // r32 source / dest variants of the CVTSI2* / CVTTSI2* / CVT*SI
    // family. The CVT*_RR ops always emit REX.W = 1 (int64 source
    // or dest) ; `cvtsi2ss xmm, eax` in #asm routed to the int64 form
    // would get zero-extended garbage for negative int32 values.
    //
    // These 4 ops mirror the r64 variants but with REX.W = 0. The
    // mnemonic resolver disambiguates by GPR operand width
    // (`opshape::Slot`'s `width` field).
    CVTSI2SS_R32_RR,   // cvtsi2ss xd, r32     ; int32 -> float
    CVTSI2SD_R32_RR,   // cvtsi2sd xd, r32     ; int32 -> double
    CVTTSS2SI_R32_RR,  // cvttss2si r32, xs1   ; float -> int32 (truncate)
    CVTTSD2SI_R32_RR,  // cvttsd2si r32, xs1   ; double -> int32 (truncate)
    CVTSS2SI_R32_RR,   // cvtss2si  r32, xs1   ; float -> int32 (round per MXCSR)
    CVTSD2SI_R32_RR,   // cvtsd2si  r32, xs1   ; double -> int32 (round per MXCSR)
    ROUNDSS_RRI,       // roundss xd, xs1, imm8 ; xd = round(xs1, imm8-mode) scalar float
    ROUNDSD_RRI,       // roundsd xd, xs1, imm8 ; xd = round(xs1, imm8-mode) scalar double
                       //   imm8 : bit1..0 mode (0=nearest, 1=down/floor,
                       //   2=up/ceil, 3=truncate) ; bit2 = MXCSR override

    // =========================================================================
    // Scalar FMA
    // =========================================================================
    // Scalar single / double FMA. Encoding shape identical to the AVX
    // packed FMA (0x0F38 escape, 66 pp, W bit selects SS/SD) but SCALAR
    // (SS/SD suffix) : only the low lane of the XMM is fused. Complement
    // to the packed YMM VFMADD213/231 PS/PD.
    //
    // Semantic (rd = dst, rs1 = src1 in VEX.vvvv, rs2 = src2 in ModR/M rm) :
    //   VFMADD213xx : rd.low = rd.low  * rs1.low + rs2.low
    //   VFMADD231xx : rd.low = rs1.low * rs2.low + rd.low
    // Reachable from #asm as `vfmadd213ss / vfmadd231ss / vfmadd213sd
    // / vfmadd231sd` ; encoded via AVX_SCALAR_3OP_RR FasmKind.
    VFMADD213SS_RR,    // vfmadd213ss xmm, xmm, xmm  ; scalar single 213
    VFMADD213SD_RR,    // vfmadd213sd xmm, xmm, xmm  ; scalar double 213
    VFMADD231SS_RR,    // vfmadd231ss xmm, xmm, xmm  ; scalar single 231
    VFMADD231SD_RR,    // vfmadd231sd xmm, xmm, xmm  ; scalar double 231
    // Memory-operand scalar FMA. Same VEX
    // encoding as the _RR forms above except the ModR/M rm names a
    // memory operand (SIB+disp32 wire form) instead of a third XMM.
    // Semantic (rd = dst, rs1 = src1 in VEX.vvvv, mem = src2 loaded
    // from [rs2 + rs3*scale + disp]) :
    //   VFMADD213xx : rd.low = rd.low  * rs1.low + mem
    //   VFMADD231xx : rd.low = rs1.low * mem     + rd.low
    // Reachable from #asm as `vfmadd213ss / vfmadd231ss / vfmadd213sd
    // / vfmadd231sd <xmm>, <xmm>, [<base> {+ <index>*<scale>}{+/- <disp>}]`.
    // For a Horner-chain FMA that reads polynomial coefficients from a
    // lookup table instead of an XMM register.
    VFMADD213SS_RM_MEM, // vfmadd213ss xmm, xmm, [rs2 + rs3*scale + disp]
    VFMADD213SD_RM_MEM, // vfmadd213sd xmm, xmm, [rs2 + rs3*scale + disp]
    VFMADD231SS_RM_MEM, // vfmadd231ss xmm, xmm, [rs2 + rs3*scale + disp]
    VFMADD231SD_RM_MEM, // vfmadd231sd xmm, xmm, [rs2 + rs3*scale + disp]
    // Scalar FMSUB (fused multiply-subtract). Same
    // shape as the FMADD family above ; the opcode byte differs
    // (AB / BB for FMSUB vs A9 / B9 for FMADD). For a polynomial
    // reconstruction tail-subtract without a separate XORPS + FMADD.
    //   VFMSUB213xx : rd.low = rd.low  * rs1.low - rs2.low
    //   VFMSUB231xx : rd.low = rs1.low * rs2.low - rd.low
    // Encoded via AVX_SCALAR_3OP_RR (shared with the FMADD family).
    VFMSUB213SS_RR,    // vfmsub213ss xmm, xmm, xmm  ; scalar single 213
    VFMSUB213SD_RR,    // vfmsub213sd xmm, xmm, xmm  ; scalar double 213
    VFMSUB231SS_RR,    // vfmsub231ss xmm, xmm, xmm  ; scalar single 231
    VFMSUB231SD_RR,    // vfmsub231sd xmm, xmm, xmm  ; scalar double 231

    // 3-op VEX scalar SSE add/sub/mul/div. Same VEX shape as
    // VSQRTSS_RR : rd = rs1 <op> rs2 low lane, upper 3 lanes
    // pass through from rs1 (VEX.vvvv-carried src1). Non-RMW -- rd
    // is pure-write, so NOT in isReadModifyWrite (contrast with the
    // 2-op MULSS_RR / ADDSS_RR / SUBSS_RR / DIVSS_RR above, which are
    // RMW `rd = rd <op> rs1`).
    //
    // The 3-op forms let #asm write `VMULSS xmm4, xmm2, xmm2` directly
    // instead of a `MOVAPS scratch, src ; <SSE-op> scratch, src` pair
    // that preserves the source under the RMW 2-op form.
    // Encoded via AVX_SCALAR_3OP_RR (shared with VFMADD213SS_RR and
    // VSQRTSS_RR ; prephorm's FASM probe discovers each mnemonic's
    // opcode bytes independently).
    //   VMULSS/VADDSS/VSUBSS/VDIVSS : rd.low = rs1.low <op> rs2.low
    //                                 rd.upper = rs1.upper
    VMULSS_RRR,        // vmulss xmm, xmm, xmm       ; scalar f32 mul
    VMULSD_RRR,        // vmulsd xmm, xmm, xmm       ; scalar f64 mul
    VADDSS_RRR,        // vaddss xmm, xmm, xmm       ; scalar f32 add
    VADDSD_RRR,        // vaddsd xmm, xmm, xmm       ; scalar f64 add
    VSUBSS_RRR,        // vsubss xmm, xmm, xmm       ; scalar f32 sub
    VSUBSD_RRR,        // vsubsd xmm, xmm, xmm       ; scalar f64 sub
    VDIVSS_RRR,        // vdivss xmm, xmm, xmm       ; scalar f32 div
    VDIVSD_RRR,        // vdivsd xmm, xmm, xmm       ; scalar f64 div

    // AVX packed FP bitwise + MAX/MIN, YMM 4x f64 / 8x f32
    // (non-RMW 3-op form, VEX-encoded). Reuses AVX_3OP_RR FasmKind ;
    // prephorm's infer/emit handles PD (66 prefix) and PS (no
    // prefix) via the FASM probe. Enables vector fastabs_d / fastnegate /
    // fastcopysign (bitwise-mask sign flip on 4-lane doubles) and vector
    // fastclamp / MIN-MAX reductions on 4x f64 or 8x f32.
    VANDPD_RR,         // vandpd  yd, ys1, ys2   ; 4 x f64 bitwise AND
    VORPD_RR,          // vorpd   yd, ys1, ys2   ; 4 x f64 bitwise OR
    VXORPD_RR,         // vxorpd  yd, ys1, ys2   ; 4 x f64 bitwise XOR
    VANDPS_RR,         // vandps  yd, ys1, ys2   ; 8 x f32 bitwise AND
    VORPS_RR,          // vorps   yd, ys1, ys2   ; 8 x f32 bitwise OR
    VXORPS_RR,         // vxorps  yd, ys1, ys2   ; 8 x f32 bitwise XOR
    VMAXPD_RR,         // vmaxpd  yd, ys1, ys2   ; 4 x f64 lane-wise max (NaN -> rs2)
    VMINPD_RR,         // vminpd  yd, ys1, ys2   ; 4 x f64 lane-wise min (NaN -> rs2)
    VMAXPS_RR,         // vmaxps  yd, ys1, ys2   ; 8 x f32 lane-wise max
    VMINPS_RR,         // vminps  yd, ys1, ys2   ; 8 x f32 lane-wise min

    // PSADBW / VPSADBW -- Sum of Absolute Differences of
    // packed unsigned bytes into two 16-bit sums (per XMM half) or four
    // (per YMM half). Key primitive for Muła SIMD popcount and any
    // horizontal-reduction-of-bytes-into-u64 pattern.
    // PSADBW xmm : rd = (sum of |rs1[0..7] - rs2[0..7]|) at word offset 0
    //              plus (sum of |rs1[8..15] - rs2[8..15]|) at word offset 4
    // VPSADBW ymm : two independent 128-bit halves computed the same way.
    // With rs2 = 0, produces a byte-sum-into-u16-words at half boundaries.
    PSADBW_RR,         // psadbw   xd, xs1       ; SSE2 RMW form
    VPSADBW_RR,        // vpsadbw  yd, ys1, ys2  ; AVX2 3-op non-RMW

    // Asymmetric-width packed FP conversions between float and double.
    // Appended at the tail so `kInstrTable[i].op == i` holds after appending the matching rows
    // at the tail of instr_table.cpp. VCVTPS2PD widens : xmm src (4 x f32)
    // -> ymm dst (4 x f64) ; VCVTPD2PS narrows the other direction.
    // Enables vectorized widen/narrow patterns in math kernels (scalar
    // CVTSS2SD/SD2SS already ship via CVT_FP_FP).
    VCVTPS2PD_RR,      // vcvtps2pd  ymm, xmm  ; 4x f32 -> 4x f64
    VCVTPD2PS_RR,      // vcvtpd2ps  xmm, ymm  ; 4x f64 -> 4x f32
    VCVTTPD2DQ_RR,     // vcvttpd2dq xmm, ymm  ; 4x f64 -> 4x i32 (truncated; size = the source's width)

    // Packed move ops -- the aligned/unaligned + FP/int variants.
    // Same shape as MOVAPS/VMOVUPS ; each family has
    // RR / RM / MR forms. Encoder auto-selects VEX.L (128 vs 256) for the
    // AVX variants based on operand register class.
    MOVUPS_RR,     MOVUPS_RM,     MOVUPS_MR,     // SSE unaligned float xmm
    MOVUPD_RR,     MOVUPD_RM,     MOVUPD_MR,     // SSE unaligned double xmm
    MOVDQA_RR,     MOVDQA_RM,     MOVDQA_MR,     // SSE aligned integer xmm
    MOVDQU_RR,     MOVDQU_RM,     MOVDQU_MR,     // SSE unaligned integer xmm
    VMOVDQA_RR,    VMOVDQA_RM,    VMOVDQA_MR,    // AVX aligned integer xmm/ymm
    VMOVDQU_RR,    VMOVDQU_RM,    VMOVDQU_MR,    // AVX unaligned integer xmm/ymm

    // Vector-index (VSIB) masked-gather ops. Load N floats/doubles
    // from [base + xmm_index * scale + disp] where xmm_index carries a
    // packed vector of 32-bit signed offsets. The mask register (VEX.vvvv)
    // selects which lanes actually load ; the mask is zeroed after the
    // gather. Encoder wires : rd = destination (ModR/M.reg), rs1 = mask
    // (VEX.vvvv), rs2 = base GPR (MemBasePos::Rs2), rs3 = VSIB index
    // XMM/YMM (SIB.index). VEX.L flows from computeSize-derived
    // instr.size (16 xmm dst -> L=0 ; 32 ymm dst -> L=1).
    VGATHERDPS_RM,     // vgatherdps <xmm|ymm>, [base+xmm*sc+disp], <xmm|ymm mask>
    VGATHERDPD_RM,     // vgatherdpd <xmm|ymm>, [base+xmm*sc+disp], <xmm|ymm mask>
    VGATHERQPD_RM,     // vgatherqpd <xmm|ymm>, [base+<xmm|ymm>*sc+disp], <xmm|ymm mask>: qword indices

    // VEX 3-op scalar SSE with memory-source second operand. Companion to
    // the RRR forms above (VMULSS_RRR ...) : `v<op>s? xd, xs1, [rs2+rs3*sc+disp]`
    // == `xd.low = xs1.low <op> (double|float)mem`. rd is a PURE def (not
    // RMW) -- distinguishes these from the legacy 2-op ADDSD_RM_MEM..
    // family (`xd = xd <op> mem`, rd is RMW) and lets the emit-time rewrite
    // fold a preceding MOVAPD rename into the VEX 3-op form (killing the
    // rename entirely, since rs1 doesn't have to equal rd).
    // Same xmm_use / MemBasePos::Rs2 / SelfEmitKind::DISPATCH wiring as
    // VFMADD213SD_RM_MEM.
    VMULSS_RM_MEM,     // vmulss xd, xs1, [rs2+rs3*sc+disp]
    VMULSD_RM_MEM,     // vmulsd xd, xs1, [rs2+rs3*sc+disp]
    VADDSS_RM_MEM,     // vaddss xd, xs1, [rs2+rs3*sc+disp]
    VADDSD_RM_MEM,     // vaddsd xd, xs1, [rs2+rs3*sc+disp]
    VSUBSS_RM_MEM,     // vsubss xd, xs1, [rs2+rs3*sc+disp]
    VSUBSD_RM_MEM,     // vsubsd xd, xs1, [rs2+rs3*sc+disp]
    VDIVSS_RM_MEM,     // vdivss xd, xs1, [rs2+rs3*sc+disp]
    VDIVSD_RM_MEM,     // vdivsd xd, xs1, [rs2+rs3*sc+disp]

    // Per-lane bit shift by imm8 (3-op VEX form): `dest = src OP imm8`, NON-RMW. The lane is in
    // the op's name and `size` is the vector width, as for every other vector op (the shifts once
    // carried the lane in `size`, so no zmm form could be expressed). Mula popcount's nibble split, the vectorizers' bit lanes. VPSRAQ is
    // AVX-512's (EVEX only) and joins with the EVEX-only ops.
    VPSLLW_RRI,        // vpsllw dest, src, imm8
    VPSLLD_RRI,        // vpslld
    VPSLLQ_RRI,        // vpsllq
    VPSRLW_RRI,        // vpsrlw
    VPSRLD_RRI,        // vpsrld
    VPSRLQ_RRI,        // vpsrlq
    VPSRAW_RRI,        // vpsraw
    VPSRAD_RRI,        // vpsrad

    // AVX2 byte broadcast + YMM-source byte-mask extract. Enables a
    // Phorm-side 32-byte memchr / memmem inner loop (VPBROADCASTB a
    // target byte across a YMM register, VMOVDQU + VPCMPEQB against
    // the input, VPMOVMSKB the result into a GPR mask). Reuses
    // AVX_BROADCAST_RR for VPBROADCASTB (probe `<mn> ymm1, xmm0` --
    // same shape as VBROADCASTSS/SD). VPMOVMSKB (r32, ymm) needs
    // FasmKind AVX_PMOVMSKB_YMM_R because its shape (GPR dest,
    // YMM source) doesn't match any other FasmKind : SSE
    // PMOVMSKB_R uses XMM source, AVX_BROADCAST_RR has YMM dest.
    VPBROADCASTB_RR,   // vpbroadcastb ymm, xmm
    VPMOVMSKB_YMM_RR,  // vpmovmskb    r32, ymm

    // AVX2 VZEROUPPER. Zero-argument instruction (3 bytes : C5 F8 77)
    // that zeros the upper 128 bits of ymm0..ymm15, retiring the AVX
    // dirty state so subsequent non-VEX SSE code doesn't pay the
    // ~70-cycle SSE/AVX transition penalty (Skylake+). Reuses the
    // RET_TRIVIAL FasmKind (0-operand fixed-byte mnemonic) ; no ops,
    // no side effects visible to the compiler beyond zeroing the upper
    // lanes of the vec regs, which the interpreter mirrors.
    VZEROUPPER,

    // rep movsb : copy RCX bytes [RSI]->[RDI] forward (DF=0 per the x86-64
    // ABI). Fixed 2-byte encoding (F3 A4) via RET_TRIVIAL, like VZEROUPPER.
    // Emit-time-only : produced by lower_mem_copy's large-copy tier AFTER
    // regalloc, so the allocator never models its implicit RSI/RDI/RCX
    // operands -- the lowering stack-saves and restores them. Never appears
    // in user IR / #asm, never serialized, never interpreted (the interp
    // runs MEM_COPY directly), so no interp handler / no getUses wiring.
    REP_MOVSB,

    // The self-emitter's DIVMOD expansion, as rows rather than raw bytes, so the listing
    // renders exactly what it encodes. Emit-time-only,
    // like REP_MOVSB: never IR, never serialized, never interpreted.
    //   CBW / CWD / CDQ / CQO : sign-extend the dividend into (E/R)DX:AX (RET_TRIVIAL)
    //   XOR_AH_AH             : zero AH, the 8-bit unsigned divide's extension
    //   MOVZX_EAX_AH          : the 8-bit remainder, AH -> EAX
    // The two AH forms are FIXED-operand rows: a REX prefix makes byte registers 4-7
    // spl/bpl/sil/dil, so AH cannot be a register operand the encoder names.
    //   IDIV_R / DIV_R        : (i)div rd, sized ; F6/F7 /7 and /6 (UNARY_BY_SIZE)
    CBW,
    CWD,
    CDQ,
    CQO,
    XOR_AH_AH,
    MOVZX_EAX_AH,
    IDIV_R,
    DIV_R,
    // or <size> [base + disp], imm ; 81 /1 (83 /1 imm8). Emit-time-only: the stack
    // probe's page touch (`or qword [rax], 0`), recorded for the listing.
    OR_MI,

    // Sized memory load WITH sign/zero extension to 64 bits -- the
    // memory-source sibling of MOVX_RR (register-source extend). rd = [rs1
    // + disp], the sub-quad value extended per (size, FLAG_SIGNED):
    //   size=1 + FLAG_SIGNED  -> movsx  rd64, byte  [..]
    //   size=1 unsigned       -> movzx  rd64, byte  [..]
    //   size=2 + FLAG_SIGNED  -> movsx  rd64, word  [..]
    //   size=2 unsigned       -> movzx  rd64, word  [..]
    //   size=4 + FLAG_SIGNED  -> movsxd rd64, dword [..]
    //   size=4 unsigned       -> mov    rd32, dword [..] (zero-extends;
    //                            Instr::load_rm builds MOV_RM for this, not MOVX_RM)
    // No size 8: a qword load is plain MOV_RM, and the encoder throws.
    // MOV_RM is the plain load (byte/word = partial-register write
    // preserving the upper bits, per x86 `MOV al, [mem]`). Normal
    // codegen's sub-quad sized loads and `#asm`
    // MOVZX/MOVSX/MOVSXD from memory emit this ; `#asm` plain `MOV reg,
    // [mem]` stays MOV_RM. Encoded from BY_SIZE_SIGNED table cells, like
    // MOVX_RR.
    MOVX_RM,

    // AVX2 byte shuffle (VEX.256) : rd = per-128-lane PSHUFB(rs1 table, rs2
    // control). The Teddy nibble-lookup op -- mirrors the SSE PSHUFB_RR but
    // 256-bit. Appended at the enum end so only NUM_OPS shifts.
    VPSHUFB_RR,        // vpshufb ymm, ymm, ymm

    // AVX2 128->256 broadcast load : `vbroadcasti128 ymm, [rs1+disp]` loads
    // 16 bytes and duplicates them into BOTH YMM lanes. Splats a 16-byte LUT
    // for per-lane VPSHUFB. Memory-source only (no RR form).
    VBROADCASTI128_RM, // vbroadcasti128 ymm, [rs1+disp] ; m128 -> 2x128

    // Bit-test against a memory bit string : `bt [rs2+disp], rs1` sets CF to
    // bit `rs1` of the bit string based at [rs2]. The memory-bit-base form
    // uses the FULL (unmasked) offset : byte accessed = base + (rs1 >> 3),
    // bit = rs1 & 7 -- so a 256-bit class bitmap is tested in one op. NODEF
    // (flag-only writer), mem base in rs2 like CMP_RM, store-order encoding
    // (`bt [mem], reg` : the load-order `bt reg, [mem]` is not a valid form).
    BT_MR,             // bt [rs2+disp], rs1 ; CF = bit rs1 of [rs2]

    // BLSR : reset lowest set bit. `blsr rd, rs1` ; rd = rs1 & (rs1 - 1).
    // BMI1 VEX-encoded 2-op GPR with a /1 opcode-group extension in
    // ModRM.reg and the DEST in VEX.vvvv (kVvvvFromRd), src in r/m.
    // Sets ZF (result == 0) + CF (src == 0) : the clear-lowest-set-bit
    // idiom `blsr m, m ; jnz` replaces MOV/DEC/AND/TEST in a bit walk.
    BLSR_RR,           // blsr rd, rs1 ; rd = rs1 & (rs1 - 1)
    // BMI2: rs1 with every bit from bit rs2[7:0] up cleared (rs1 itself when that index is the
    // width or more). The masked remainder's lane mask: `bzhi m, -1, left` (avx512.md P4a).
    // Sets ZF, SF and CF (index past the width), clears OF.
    BZHI_RR,           // bzhi rd, rs1, rs2 ; VEX.LZ.0F38.W1 F5, rs2 (the index) in vvvv

    // AVX2 packed 256-bit compare/logic with a MEMORY source operand : the
    // load-fused sibling of VPCMPEQB_RR / VPOR_RR. `vpcmpeqb ymm, ymm, [mem]`
    // folds a VMOVDQU load into the compare (2 instrs -> 1, matching what
    // LLVM emits for rust memchr's packedpair) -- halves the uop count of a
    // SIMD scan filter's hot loop. rd = ymm def, rs1 = ymm (VEX.vvvv), rs2 =
    // GPR mem base, rs3 = GPR mem index (MemBasePos::Rs2). Non-RMW (rd is
    // pure-write). Appended at the enum end so only NUM_OPS shifts.
    VPCMPEQB_RM_MEM,   // vpcmpeqb ymm, ymm, [rs2 + rs3*sc + disp]
    VPOR_RM_MEM,       // vpor     ymm, ymm, [rs2 + rs3*sc + disp]
    // Masked loads, the same topology with the MASK in rs1 (VEX.vvvv): a lane whose mask
    // sign bit is set reads its element, the others read nothing (they may sit on an
    // unmapped page) and are zero.
    VMASKMOVPD_RM,     // vmaskmovpd ymm, ymm_mask, [rs2 + rs3*sc + disp]  ; 4 x f64
    VMASKMOVPS_RM,     // vmaskmovps ymm, ymm_mask, [mem]                  ; 8 x f32
    VPMASKMOVD_RM,     // vpmaskmovd ymm, ymm_mask, [mem]                  ; 8 x i32
    VPMASKMOVQ_RM,     // vpmaskmovq ymm, ymm_mask, [mem]                  ; 4 x i64

    // =========================================================================
    // Memory-destination ALU + atomic RMW (`<mn> [rd + rs2*sc + disp], rs1`)
    // =========================================================================
    // All reuse FasmKind::MEM_STORE_BY_SIZE -- the same shape as MOV_MR, whose
    // inference is generic over the mnemonic. rd = mem base (MemBasePos::Rd),
    // rs1 = the register source. Atomicity is NOT a property of these Ops: it
    // comes from FLAG_LOCK on the instruction (XCHG_MR excepted, which the ISA
    // locks implicitly whenever its destination is memory).
    //
    // Appended at the enum end so only NUM_OPS shifts, and their kInstrTable
    // rows sit at the SAME positions -- kInstrTable is indexed by Op value.
    ADD_MR,            // add  [rd + rs2*sc + disp], rs1
    SUB_MR,            // sub  [rd + rs2*sc + disp], rs1
    AND_MR,            // and  [rd + rs2*sc + disp], rs1
    OR_MR,             // or   [rd + rs2*sc + disp], rs1
    XOR_MR,            // xor  [rd + rs2*sc + disp], rs1
    XADD_MR,           // xadd [rd + rs2*sc + disp], rs1  ; 0F C1 -- rs1 gets the OLD value
    CMPXCHG_MR,        // cmpxchg [rd + ...], rs1         ; 0F B1 -- implicit RAX + ZF
    XCHG_MR,           // xchg [rd + rs2*sc + disp], rs1  ; 87 -- implicitly locked on mem

    // =========================================================================
    // Memory-destination IMMEDIATE (`<mn> <size> [rd + rs2*sc + disp], imm`)
    // =========================================================================
    // The immediate siblings of the _MR family above: ModR/M.reg is a fixed
    // /digit (there is no register source) and an immediate trails the
    // displacement. rd = mem base (MemBasePos::Rd), rs2/rs3 = index, imm = the
    // value.
    //
    // No MEM_STORE_* kind covers a memory destination with an IMMEDIATE:
    // each takes a register source, and MEM_ONLY_FIXED_DIGIT has the
    // fixed-/digit machinery but no immediate. So these two carry their own
    // FasmKinds (MI_BY_SIZE / MI_BY_SIZE_GROUP1), mirroring the
    // register-destination pair RI_BY_SIZE / RI_BY_SIZE_GROUP1.
    //
    // Appended at the enum end so only NUM_OPS shifts.
    MOV_MI,            // mov <size> [rd + rs2*sc + disp], imm ; C7 /0 (C6 /0 at size 1)
    CMP_MI,            // cmp <size> [rd + rs2*sc + disp], imm ; 81 /7 + imm8 shortform 83 /7
    // CMP_MR is the store-ORDER sibling of the load-fused CMP_RM. It needs no
    // FasmKind of its own -- MEM_STORE_BY_SIZE covers `<mn> [mem], reg` and
    // is generic over the mnemonic. Without the Op, `#asm` would resolve
    // `cmp [mem], reg` to CMP_RM, which is the operands the OTHER way round.
    CMP_MR,            // cmp <size> [rd + rs2*sc + disp], rs1 ; 39 /r

    // =========================================================================
    // Fences (no operands, fixed bytes -- FasmKind::RET_TRIVIAL)
    // =========================================================================
    MFENCE,            // mfence ; 0F AE F0
    LFENCE,            // lfence ; 0F AE E8
    SFENCE,            // sfence ; 0F AE F8

    // =========================================================================
    // Memory-destination ALU with an IMMEDIATE
    // =========================================================================
    // `bins[k] += 1` fuses to ONE instruction (`add dword [mem], 1`) CONSUMING NO
    // REGISTER. Going through ADD_MR instead would need the constant in a
    // register, which is the wrong trade in exactly the pressure-tight loops
    // this fires in.
    //
    // MI_BY_SIZE_GROUP1 (shared with CMP_MI) carries the 0x83
    // sign-extended-imm8 shortform these want (81 /0, 83 /0
    // for add; 81 /5, 83 /5 for sub). The /digit is learned from the mnemonic by
    // prephorm's FASM probe, so the generated table supplies it.
    //
    // Appended at the END, and their kInstrTable rows appended at the end too:
    // the table is POSITION-indexed by Op value, so the enum position and the row
    // position must match and only NUM_OPS shifts.
    ADD_MI,            // add <size> [rd + rs2*sc + disp], imm ; 81 /0 (83 /0 imm8)
    SUB_MI,            // sub <size> [rd + rs2*sc + disp], imm ; 81 /5 (83 /5 imm8)

    // Direct call `call rel32` (E8), the self-emitter's encoding of a CALL_R tagged
    // FLAG_CALL_DIRECT_REL32 -- as a row, so the listing renders what it encodes
    // The rel32 is a Direct call reloc. Emit-time-
    // only, like CQO: never IR, never serialized, never interpreted. (The tail form is
    // X86_JMP's E9 row.) Appended at the end so only NUM_OPS shifts.
    CALL_REL32,

    // bt rs1, rs2 ; CF = bit (rs2 mod width) of rs1. Register form of BT_MR, flags only,
    // no def. The bit test a chain of equality compares on one value lowers to
    // (`c == 32 || c == 9 || ...` -> `bt mask, c - min`). 64-bit only, like the mask.
    // Appended at the end so only NUM_OPS shifts.
    BT_RR,

    // rep stos{b,w,d,q} : store AL/AX/EAX/RAX to [RDI] RCX times, forward (DF=0 per
    // the x86-64 ABI). Emit-time-only, like REP_MOVSB: produced by lower_mem_fill
    // AFTER regalloc, which saves and restores the implicit RDI/RCX/RAX itself, so
    // the allocator never models them. Never IR, never serialized, never
    // interpreted (the interpreter runs MEM_FILL directly). Appended at the end so
    // only NUM_OPS shifts.
    REP_STOSB,
    REP_STOSW,
    REP_STOSD,
    REP_STOSQ,

    // =========================================================================
    // Vectorization: the VEX ops the byte scans
    // and the f32/f64 loops need, so AVX code never issues legacy SSE. Width is
    // `size` (16 = xmm / VEX.128, 32 = ymm) wherever a ymm form exists.
    // =========================================================================
    VMOVD_XR,          // vmovd xd, r32        ; xd = zext(gpr[rs1][31:0])
    VMOVQ_XR,          // vmovq xd, r64        ; xd = zext(gpr[rs1])
    VPMINUB_RR,        // vpminub yd, ys1, ys2 ; unsigned byte minimum
    VPMAXUB_RR,        // vpmaxub yd, ys1, ys2 ; unsigned byte maximum
    VPSUBUSB_RR,       // vpsubusb yd, ys1, ys2; unsigned saturating byte subtract
    VUNPCKHPD_RR,      // vunpckhpd yd, ys1, ys2 ; high doubles of each 128-bit lane
    VSHUFPS_RRRI,      // vshufps yd, ys1, ys2, imm8 ; per-lane float select
    VEXTRACTF128_RRI,  // vextractf128 xd, ys1, imm8 ; 128-bit half imm&1 of ys1
    // The VEX scalar FP loads and stores: what an 8- or 4-byte XMM value's spill reload
    // and write-back become inside a ymm region (finalizeYmmFunction), where the legacy
    // movsd / movss would pay the AVX/SSE transition. A load zeroes bits 64-255
    // (32-255 for ss), as the legacy load zeroes 64-127.
    VMOVSD_RM,         // vmovsd xd, qword [rs1+disp]
    VMOVSD_MR,         // vmovsd qword [rd+disp], xs1
    VMOVSS_RM,         // vmovss xd, dword [rs1+disp]
    VMOVSS_MR,         // vmovss dword [rd+disp], xs1
    // Masked stores: each lane of xs1 whose mask lane (xs3) has its sign bit set is
    // written, the others are left untouched and never accessed (a predicated store).
    VMASKMOVPD_MR,     // vmaskmovpd [rd+disp], ys3, ys1  ; 4 x f64
    VMASKMOVPS_MR,     // vmaskmovps [rd+disp], ys3, ys1  ; 8 x f32
    VPMASKMOVD_MR,     // vpmaskmovd [rd+disp], ys3, ys1  ; 8 x i32
    VPMASKMOVQ_MR,     // vpmaskmovq [rd+disp], ys3, ys1  ; 4 x i64

    // Scalar FP compare to a MASK (VEX, so it never issues legacy SSE): the low lane
    // of xd becomes all ones where `xs1 <pred> xs2` holds, else zero; bits 64-127
    // (32-127 for ss) come from xs1, bits 128-255 are zeroed. imm8 is the AVX
    // predicate (0..31). If-conversion's FP select: the mask feeds VBLENDVPD.
    VCMPSD_RRRI,       // vcmpsd xd, xs1, xs2, imm8
    VCMPSS_RRRI,       // vcmpss xd, xs1, xs2, imm8
    // Their packed forms, every lane a mask (VEX.L from `size`): a widened select's
    // predicate, feeding VBLENDVPD / VBLENDVPS.
    VCMPPD_RRRI,       // vcmppd ymm, ymm, ymm, imm8
    VCMPPS_RRRI,       // vcmpps ymm, ymm, ymm, imm8

    // SSE scalar-single with an FP constant, the float siblings of ADDSD_RM..: the
    // constant's 32-bit pattern rides in imm (zero-extended) and the JIT reads it from
    // the same per-function pool, whose 8-byte entry holds it in the low half.
    ADDSS_RM,          // addss xd, [const]   (xd = xs1 + (float)imm)
    SUBSS_RM,          // subss xd, [const]   (xd = xs1 - (float)imm)
    MULSS_RM,          // mulss xd, [const]   (xd = xs1 * (float)imm)
    DIVSS_RM,          // divss xd, [const]   (xd = xs1 / (float)imm)

    // Fused multiply-add PSEUDOS, three-address for SSA: rd = rs2 * rs3 + rs1 (FMA_)
    // or rs2 * rs3 - rs1 (FMS_), one rounding. rs1 is the addend, tied to rd as
    // ADDSD_RR's rs1 is. Built by Ssa::FpContract; emit2AddrConvert lowers each to
    // the VFMADD / VFMSUB 231 or 213 form that matches where the allocator put rd.
    // Never encoded as themselves.
    FMA_SD_RRR,        // xd = xs2 * xs3 + xs1   (double)
    FMA_SS_RRR,        // xd = xs2 * xs3 + xs1   (float)
    FMS_SD_RRR,        // xd = xs2 * xs3 - xs1   (double)
    FMS_SS_RRR,        // xd = xs2 * xs3 - xs1   (float)

    // Fused multiply-add with a CONSTANT operand from the per-function FP pool (its bit
    // pattern in imm, `[rip + Lc]`, as ADDSD_RM). The real forms first -- the two
    // VFMADD permutations that can read the constant from memory:
    VFMADD213SD_RC,    // vfmadd213sd xd, xs1, [const]  ; xd = xd * xs1 + const
    VFMADD213SS_RC,    // vfmadd213ss xd, xs1, [const]
    VFMADD231SD_RC,    // vfmadd231sd xd, xs1, [const]  ; xd = xs1 * const + xd
    VFMADD231SS_RC,    // vfmadd231ss xd, xs1, [const]
    // ... and their three-address PSEUDOS (FpConstFold folds a constant into the
    // FMA_/FMS_ pseudos; emit2AddrConvert lowers these to the forms above):
    FMA_SD_RCA,        // xd = xs2 * xs3 + const   (constant ADDEND; FMS folds -const)
    FMA_SS_RCA,
    FMA_SD_RCM,        // xd = xs2 * const + xs1   (constant MULTIPLICAND; xs1 tied)
    FMA_SS_RCM,

    // Memory-operand scalar FMSUB, the VFMADD*_RM_MEM siblings: what a load folded into
    // an FMS pseudo lowers to (emit2AddrConvert, after allocation).
    VFMSUB213SS_RM_MEM, // vfmsub213ss xmm, xmm, [rs2 + rs3*scale + disp]
    VFMSUB213SD_RM_MEM, // vfmsub213sd xmm, xmm, [rs2 + rs3*scale + disp]
    VFMSUB231SS_RM_MEM, // vfmsub231ss xmm, xmm, [rs2 + rs3*scale + disp]
    VFMSUB231SD_RM_MEM, // vfmsub231sd xmm, xmm, [rs2 + rs3*scale + disp]

    // Packed FMSUB, the VFMADD*P[SD]_RR siblings (width in size, VEX.L).
    VFMSUB213PS_RR,    // vfmsub213ps ymm, ymm, ymm  ; rd = rd*rs1 - rs2
    VFMSUB213PD_RR,    // vfmsub213pd ymm, ymm, ymm
    VFMSUB231PS_RR,    // vfmsub231ps ymm, ymm, ymm  ; rd = rs1*rs2 - rd
    VFMSUB231PD_RR,    // vfmsub231pd ymm, ymm, ymm
    VFNMADD231PS_RR,   // vfnmadd231ps ymm, ymm, ymm ; rd = -(rs1*rs2) + rd
    VFNMADD231PD_RR,   // vfnmadd231pd ymm, ymm, ymm
    // The packed fused multiply-add pseudos (Ssa::FpContract over the vectorizer's
    // VMULP*/VADDP*/VSUBP*): rd = rs2 * rs3 +/- rs1 in every lane, the width in size.
    FMA_PD_RRR,
    FMA_PS_RRR,
    FMS_PD_RRR,
    FMS_PS_RRR,
    // Memory-operand packed FMA (256-bit, AVX_PACKED_3OP_RM_MEM): what a load folded
    // into a packed pseudo lowers to after allocation (FLAG_FMA_LOAD_*).
    VFMADD213PD_RM_MEM, // vfmadd213pd ymm, ymm, [rs2 + rs3*scale + disp] ; rd = rd*rs1 + mem
    VFMADD213PS_RM_MEM,
    VFMADD231PD_RM_MEM, // vfmadd231pd ymm, ymm, [mem]                    ; rd = rs1*mem + rd
    VFMADD231PS_RM_MEM,
    VFMSUB213PD_RM_MEM, // rd = rd*rs1 - mem
    VFMSUB213PS_RM_MEM,
    VFMSUB231PD_RM_MEM, // rd = rs1*mem - rd
    VFMSUB231PS_RM_MEM,
    VFNMADD231PD_RM_MEM, // rd = -(rs1*mem) + rd
    VFNMADD231PS_RM_MEM,

    // Extending loads (AVX2, AVX_MEM_LOAD): narrow elements from memory into wider lanes,
    // the vectorizer's mixed widths. Appended at the end so only NUM_OPS shifts.
    VPMOVZXBD_RM,      // vpmovzxbd ymm, [rs1+disp] ; m64  -> 8 x i32, zero-extended
    VPMOVSXBD_RM,      // vpmovsxbd ymm, [rs1+disp] ; m64  -> 8 x i32, sign-extended
    VPMOVZXDQ_RM,      // vpmovzxdq ymm, [rs1+disp] ; m128 -> 4 x i64, zero-extended
    VPMOVSXDQ_RM,      // vpmovsxdq ymm, [rs1+disp] ; m128 -> 4 x i64, sign-extended
    VCVTDQ2PD_RM,      // vcvtdq2pd ymm, [rs1+disp] ; m128 -> 4 x f64
    // The register forms (AVX_BROADCAST_RR shape: ymm from xmm): a lane's half widened.
    VPMOVZXDQ_RR,      // vpmovzxdq ymm, xmm ; 4 x u32 -> 4 x i64
    VPMOVSXDQ_RR,      // vpmovsxdq ymm, xmm ; 4 x i32 -> 4 x i64
    // Interleave groups (the vectorizer's stride-2 accesses of 8-byte elements).
    VUNPCKLPD_RR,      // vunpcklpd ymm, ymm, ymm ; per 128-bit half: rs1.lo, rs2.lo
    VPERMPD_RRI,       // vpermpd ymm, ymm, imm8  ; qword i of rd = qword imm[2i+1:2i] of rs1
    // The i64 multiply AVX2 has: of each qword's low dwords, the full 64-bit product.
    VPMULUDQ_RR,       // vpmuludq ymm, ymm, ymm ; u32 x u32 -> u64 per qword
    VPMULDQ_RR,        // vpmuldq ymm, ymm, ymm  ; i32 x i32 -> i64 per qword
    VCVTDQ2PD_RR,      // vcvtdq2pd ymm, xmm     ; 4 x i32 -> 4 x f64
    // Dword min / max and abs (the vectorizer's selects of the two compared values).
    VPMAXSD_RR,        // vpmaxsd ymm, ymm, ymm ; signed
    VPMINSD_RR,
    VPMAXUD_RR,        // vpmaxud ymm, ymm, ymm ; unsigned
    VPMINUD_RR,
    // Their qword forms (AVX-512F, EVEX only; `size` 16 / 32 / 64 under AVX-512VL).
    VPMAXSQ_RR,        // vpmaxsq zmm, zmm, zmm ; signed
    VPMINSQ_RR,
    VPMAXUQ_RR,        // vpmaxuq zmm, zmm, zmm ; unsigned
    VPMINUQ_RR,
    VPABSD_RR,         // vpabsd ymm, ymm
    // An i64 lane multiply, which AVX2 has no instruction for: a pseudo the vectorizer
    // emits as ONE op, so the SSA passes treat it as any lane op (ParallelAcc splits a
    // product over it); Ssa::LowerVecMulQ expands it to three VPMULUDQ before allocation.
    VPMULQ_RR,         // (pseudo) rd = rs1 * rs2 per qword lane
    // The dword gather, VGATHERDPS's wiring (rd dst, rs1 mask, rs2 base, rs3 VSIB index):
    // the loop vectorizer's `a[idx[i]]` over i32 lanes. It leaves rs1 empty and
    // Ssa::LowerVecGather gives it a fresh all-ones mask, which the gather zeroes.
    VPGATHERDD_RM,     // vpgatherdd <xmm|ymm>, [base+idx*sc+disp], <xmm|ymm mask>
    VPBLENDD_RRRI,     // vpblendd ymm, ymm, ymm, imm8 ; dword i from rs2 where imm bit i, else rs1
    XCHG_RR,           // xchg rd, rs1 ; swaps two GPRs (codegen: one copy-cycle case, see the row)
    SETS_R,           // sets rd  ; SF (for #asm: codegen spells a sign test as a compare)
    SETNS_R,           // setns rd
    VMOVD_RX,          // vmovd rd, xs1   ; MOVD_RX, VEX-encoded
    VMOVQ_RX,          // vmovq rd, xs1   ; MOVQ_RX, VEX-encoded
    // The VEX twins of the scalar converts. int -> fp and fp -> fp take the upper lanes
    // from xs1 (VEX.vvvv) and the source from rs2; fp -> int is 2-operand.
    VCVTSI2SD_RR,      // vcvtsi2sd xd, xs1, r64
    VCVTSI2SS_RR,      // vcvtsi2ss xd, xs1, r64
    VCVTSI2SD_R32_RR,  // vcvtsi2sd xd, xs1, r32
    VCVTSI2SS_R32_RR,  // vcvtsi2ss xd, xs1, r32
    VCVTTSD2SI_RR,     // vcvttsd2si r64, xs1
    VCVTSD2SI_RR,      // vcvtsd2si  r64, xs1
    VCVTTSS2SI_RR,     // vcvttss2si r64, xs1
    VCVTSS2SI_RR,      // vcvtss2si  r64, xs1
    VCVTTSD2SI_R32_RR, // vcvttsd2si r32, xs1
    VCVTSD2SI_R32_RR,  // vcvtsd2si  r32, xs1
    VCVTTSS2SI_R32_RR, // vcvttss2si r32, xs1
    VCVTSS2SI_R32_RR,  // vcvtss2si  r32, xs1
    VCVTSD2SS_RR,      // vcvtsd2ss xd, xs1, xs2
    VCVTSS2SD_RR,      // vcvtss2sd xd, xs1, xs2
    VUCOMISD_RR,       // vucomisd xs1, xs2   ; UCOMISD_RR, VEX-encoded
    VUCOMISS_RR,       // vucomiss xs1, xs2
    VXORPS_ZERO_RR,    // vxorps xd, xd, xd   ; XORPS_RR's zero idiom, VEX.128: a pure def of xd
    VPBROADCASTD_RR,   // vpbroadcastd yd, xs1    ; dword 0 of xs1 into every dword (size 16 / 32)
    VEXTRACTI128_RRI,  // vextracti128 xd, ys1, imm8 ; VEXTRACTF128 for integer data
    // The 256-bit halves of a zmm (AVX-512F, EVEX only: the first ops with no VEX form). `size`
    // is the SOURCE's 64, as VEXTRACTF128's is its ymm source's 32.
    VEXTRACTI64X4_RRI, // vextracti64x4 yd, zs1, imm8 ; 256-bit half imm&1 of zs1
    VEXTRACTF64X4_RRI, // vextractf64x4 yd, zs1, imm8 ; VEXTRACTI64X4 for FP data
    VINSERTF64X4_RRRI, // vinsertf64x4 zd, zs1, ys2, imm8 ; zs1 with 256-bit half imm&1 replaced by ys2
    VPSRAQ_RRI,        // vpsraq dest, src, imm8 ; the qword arithmetic shift AVX2 lacks (EVEX only)
    // Two-table permutes (EVEX only): lane i of rd is lane rs1[i] of the concatenation
    // (rd, rs2) -- rd the first table AND the result (RMW), rs1 the index, rs2 the second
    // table. An interleave group's split and merge at 512 bits.
    VPERMT2PD_RR,      // vpermt2pd zd, zidx, zs2 ; qword lanes, the index's low log2(2n) bits
    VPERMT2PS_RR,      // vpermt2ps zd, zidx, zs2 ; dword lanes
    // The same permute with rd the INDEX and the result (RMW), rs1 / rs2 the two tables.
    VPERMI2PD_RR,      // vpermi2pd zidx, zs1, zs2
    VPERMI2PS_RR,      // vpermi2ps zidx, zs1, zs2
    // Pure pseudos: rd = the permute of tables (rs2, rs3) by index rs1, lowered after allocation
    // (emit_prepare) to VPERMT2 (rd on rs2), VPERMI2 (rd on rs1) or a move and VPERMT2; rd is
    // kept off rs3 (interference_rules).
    PERMT2_PD_RRR,
    PERMT2_PS_RRR,
    // The opmask moves (AVX-512BW, VEX-encoded): all 64 bits of a k
    // register, from or to a GPR, or between two.
    KMOVQ_KR,          // kmovq kd, r64s1
    KMOVQ_RK,          // kmovq r64d, ks1
    KMOVQ_KK,          // kmovq kd, ks1
    KMOVQ_KM,          // kmovq kd, qword [rs1+disp]   ; a mask's reload
    KMOVQ_MK,          // kmovq qword [rd+disp], ks1   ; a mask's spill
    // Mask logic (AVX-512BW, VEX-encoded): all 64 bits. A vectorizer's lane masks at 512 bits:
    // an AND of two conditions, an edge within a block, a complement.
    KANDQ_KKK,         // kandq kd, ks1, ks2   ; ks1 & ks2
    KANDNQ_KKK,        // kandnq kd, ks1, ks2  ; ~ks1 & ks2
    KORQ_KKK,          // korq kd, ks1, ks2
    KXORQ_KKK,         // kxorq kd, ks1, ks2
    KNOTQ_KK,          // knotq kd, ks1
    // A mask's bits shifted by imm8, zeros shifted in (a double pair's two halves of a mask of
    // sixteen lanes: the upper eight down, or one half's eight up to join the other).
    KSHIFTRQ_KKI,      // kshiftrq kd, ks1, imm8  ; ks1 >> imm8
    KSHIFTLQ_KKI,      // kshiftlq kd, ks1, imm8  ; ks1 << imm8
    // Flags from the OR of two masks' low 8 / 16 bits (a vector's 8 or 16 lanes): ZF when it is
    // zero (no lane), CF when all ones (every lane); the others cleared.
    KORTESTB_KK,       // kortestb ks1, ks2
    KORTESTW_KK,       // kortestw ks1, ks2
    // Compares into a k register (AVX-512F, EVEX only), the predicate in imm8: VPCMP's
    // 0 EQ, 1 LT, 2 LE, 4 NE, 5 NLT, 6 NLE; VCMPP's the 32 of VCMPPD_RRRI.
    VPCMPQ_KRRI,       // vpcmpq kd, zs1, zs2, imm8   ; signed qwords
    VPCMPUQ_KRRI,      // vpcmpuq kd, zs1, zs2, imm8  ; unsigned qwords
    VPCMPD_KRRI,       // vpcmpd kd, zs1, zs2, imm8   ; signed dwords
    VPCMPUD_KRRI,      // vpcmpud kd, zs1, zs2, imm8  ; unsigned dwords
    VPCMPB_KRRI,       // vpcmpb kd, zs1, zs2, imm8   ; signed bytes (AVX-512BW)
    VPCMPUB_KRRI,      // vpcmpub kd, zs1, zs2, imm8  ; unsigned bytes
    // The same with the second operand in memory ([rs2 + rs3*sc + disp], as VPCMPEQB_RM_MEM): a
    // single-use whole-vector load folded in (foldVecLoadIntoVex).
    VPCMPQ_KRMI,       // vpcmpq kd, zs1, [mem], imm8
    VPCMPUQ_KRMI,      // vpcmpuq kd, zs1, [mem], imm8
    VPCMPD_KRMI,       // vpcmpd kd, zs1, [mem], imm8
    VPCMPUD_KRMI,      // vpcmpud kd, zs1, [mem], imm8
    VPCMPB_KRMI,       // vpcmpb kd, zs1, [mem], imm8
    VPCMPUB_KRMI,      // vpcmpub kd, zs1, [mem], imm8
    VCMPPD_KRMI,       // vcmppd kd, zs1, [mem], imm8
    VCMPPS_KRMI,       // vcmpps kd, zs1, [mem], imm8
    VCMPPD_KRRI,       // vcmppd kd, zs1, zs2, imm8
    VCMPPS_KRRI,       // vcmpps kd, zs1, zs2, imm8
    // A select by a k register: always masked, rs2's lane where the mask is set, rs1's elsewhere
    // (the merge masking of `rd = rs2` with rs1 the pass-through; every lane written, so rd is
    // free of rs1: InstrAccess::isMergeMasked answers false).
    VBLENDMPD_RR,      // vblendmpd zd{k}, zs1, zs2
    VBLENDMPS_RR,      // vblendmps zd{k}, zs1, zs2
    VPBLENDMQ_RR,      // vpblendmq zd{k}, zs1, zs2
    VPBLENDMD_RR,      // vpblendmd zd{k}, zs1, zs2
    // A mask as a vector (AVX-512DQ): each lane all ones where its bit is set, else zero.
    VPMOVM2Q_RK,       // vpmovm2q zd, ks1
    VPMOVM2D_RK,       // vpmovm2d zd, ks1
    // VMOVDQU whose EVEX form masks BYTES (vmovdqu8, AVX-512BW): a byte loop's masked loads and
    // stores. Unmasked it is VMOVDQU (the VEX cell is the same instruction).
    VMOVDQU8_RM,       // vmovdqu8 zd, [rs1 + rs2*sc + disp]
    VMOVDQU8_MR,       // vmovdqu8 [rd + rs2*sc + disp], zs1
    // The gathers' EVEX forms (AVX-512F): the mask is the k write mask (InstrCore::mask), which
    // the gather clears as each lane completes (a copy of its own per gather: tieGatherMasks);
    // rd the destination (a lane the mask leaves keeps rd's: no zeroing exists), rs2 the base,
    // rs3 the VSIB index, rs1 unused. rd may not be the index (#UD).
    VGATHERDPS_K,      // vgatherdps zd{k}, [base + zidx*sc + disp]   ; dword offsets, floats
    VGATHERDPD_K,      // vgatherdpd zd{k}, [base + yidx*sc + disp]   ; dword offsets (half width), doubles
    VGATHERQPD_K,      // vgatherqpd zd{k}, [base + zidx*sc + disp]   ; qword offsets, doubles
    VPGATHERDD_K,      // vpgatherdd zd{k}, [base + zidx*sc + disp]   ; dword offsets, dwords
    VPSHUFD_RI,        // vpshufd yd, ys1, imm8   ; PSHUFD within each 128-bit lane (size 16 / 32)
    VCVTTSD2SI_RM,     // vcvttsd2si r64, [rs1 + rs2*sc + disp] ; VCVTTSD2SI_RR from memory
    VUNPCKLPS_RR,      // vunpcklps yd, ys1, ys2 ; floats 0 1 of each lane interleaved: a0 b0 a1 b1
    VUNPCKHPS_RR,      // vunpckhps yd, ys1, ys2 ; floats 2 3 of each lane: a2 b2 a3 b3
    VPERMD_RR,         // vpermd yd, ys1, ys2 ; dword i of rd = dword (ys1[i] & 7) of ys2 (ymm only)
    VINSERTF128_RRRI,  // vinsertf128 yd, ys1, xs2, imm8 ; ys1 with 128-bit half imm[0] replaced by xs2
    // The VEX twins of ADDSD_RM .. DIVSS_RM: xd = xs1 OP [const], the constant's bits in imm.
    VADDSD_RC,         // vaddsd xd, xs1, [const]
    VSUBSD_RC,         // vsubsd xd, xs1, [const]
    VMULSD_RC,         // vmulsd xd, xs1, [const]
    VDIVSD_RC,         // vdivsd xd, xs1, [const]
    VADDSS_RC,         // vaddss xd, xs1, [const]
    VSUBSS_RC,         // vsubss xd, xs1, [const]
    VMULSS_RC,         // vmulss xd, xs1, [const]
    VDIVSS_RC,         // vdivss xd, xs1, [const]
    VPALIGNR_RRRI,     // vpalignr ymm, ymm, ymm, imm8 ; per lane, (rs1:rs2) >> imm8 bytes, low 16
    VPERM2I128_RRRI,   // vperm2i128 ymm, ymm, ymm, imm8 ; each half one of rs1/rs2's halves, or 0
    // The VEX scalar max / min, so a ymm function's MAXSD & co. need no VZEROUPPER before
    // them. MAXSD's semantics: rs2 wins on a NaN and on equal values; upper lanes from rs1.
    VMAXSD_RRR,        // vmaxsd xmm, xmm, xmm
    VMINSD_RRR,        // vminsd xmm, xmm, xmm
    VMAXSS_RRR,        // vmaxss xmm, xmm, xmm
    VMINSS_RRR,        // vminss xmm, xmm, xmm
    // The VEX scalar round, so a ymm function's ROUNDSD / ROUNDSS need no VZEROUPPER: the
    // low lane rounded from rs2 by the imm8 mode, the upper lanes from rs1.
    VROUNDSD_RRRI,     // vroundsd xmm, xmm, xmm, imm8
    VROUNDSS_RRRI,     // vroundss xmm, xmm, xmm, imm8
    // A vector of one constant: broadcast from the FP constant pool, the bits in imm (a
    // float's in the low 32). One load where `mov ; vmovq ; vbroadcast` took three, and with
    // no register input it is its own rematerialization (FpConstFold makes it).
    VBROADCASTSD_RC,   // vbroadcastsd ymm, [const]
    VBROADCASTSS_RC,   // vbroadcastss xmm/ymm, [const]  (size 16 / 32)
    // A scalar constant into a register from the same pool: one load, where `mov gpr, imm64 ;
    // vmovq xmm, gpr` took two (one on the shuffle port), and its own rematerialization
    // (fpPoolLoads makes it, for a constant no op can take as its memory operand).
    VMOVSD_RC,         // vmovsd xmm, [const]
    VMOVSS_RC,         // vmovss xmm, [const]
    // A packed op with a vector of one constant as its memory operand: a 32-byte pool entry,
    // the constant's 64 bits in every qword (bits in imm, width in size), read where a
    // VBROADCASTSD_RC into a register was rematerialized for this one use (foldPoolBroadcasts).
    // rd = rs1 OP const; the constant is the second operand (vsubpd's subtrahend).
    VADDPD_RC,         // vaddpd ymm, ymm, [const]
    VSUBPD_RC,         // vsubpd ymm, ymm, [const]
    VMULPD_RC,         // vmulpd ymm, ymm, [const]
    VPAND_RC,          // vpand  ymm, ymm, [const]
    VPOR_RC,           // vpor   ymm, ymm, [const]
    VPXOR_RC,          // vpxor  ymm, ymm, [const]
    VPADDQ_RC,         // vpaddq ymm, ymm, [const]
    VPSUBQ_RC,         // vpsubq ymm, ymm, [const]
    // The packed fused multiply-add with that constant: the pseudos (FMA_SD_RCA / RCM's
    // packed siblings, width in size), and the VFMADD forms they lower to.
    FMA_PD_RCA,        // rd = rs2 * rs3 + const   (constant ADDEND)
    FMA_PD_RCM,        // rd = rs2 * const + rs1   (constant MULTIPLICAND; rs1 tied)
    VFMADD213PD_RC,    // vfmadd213pd ymm, ymm, [const]  ; rd = rd * rs1 + const
    VFMADD231PD_RC,    // vfmadd231pd ymm, ymm, [const]  ; rd = rs1 * const + rd
    // Packed ops with a memory source, VPOR_RM_MEM's shape (rd = rs1 OP [rs2 + rs3*sc +
    // disp], width in size): the #asm forms of the register ops, constants read from memory.
    VADDPD_RM_MEM,     // vaddpd   ymm, ymm, [mem]
    VSUBPD_RM_MEM,     // vsubpd   ymm, ymm, [mem]
    VMULPD_RM_MEM,     // vmulpd   ymm, ymm, [mem]
    VADDPS_RM_MEM,     // vaddps   ymm, ymm, [mem]
    VSUBPS_RM_MEM,     // vsubps   ymm, ymm, [mem]
    VMULPS_RM_MEM,     // vmulps   ymm, ymm, [mem]
    VPAND_RM_MEM,      // vpand    ymm, ymm, [mem]
    VPXOR_RM_MEM,      // vpxor    ymm, ymm, [mem]
    VPADDQ_RM_MEM,     // vpaddq   ymm, ymm, [mem]
    VPSUBQ_RM_MEM,     // vpsubq   ymm, ymm, [mem]
    VPCMPGTQ_RM_MEM,   // vpcmpgtq ymm, ymm, [mem]
    // ZF = (rs1 & rs2) == 0, CF = (~rs1 & rs2) == 0, over 256 bits: whether a mask has a lane
    // set, in one op where vpmovmskb + test take two.
    VPTEST_RR,         // vptest ymm, ymm
    VFMADD132PD_RM_MEM, // vfmadd132pd ymm, ymm, [rs2 + rs3*scale + disp] ; rd = rd*mem + rs1
    // Building a vector from per-lane table reads: a lane's index out to a GPR, a 16-byte
    // row into a ymm's half, a double into an xmm's upper lane.
    VPEXTRQ_RRI,       // vpextrq r64, xmm, imm8 ; rd = qword imm&1 of rs1
    VINSERTF128_RM_MEM, // vinsertf128 ymm, ymm, [mem], imm8 ; rs1 with half imm&1 from mem
    VMOVHPD_RM_MEM,    // vmovhpd xmm, xmm, [mem] ; rs1's low double, then the double at mem
    // A table permute read straight from the table's 32 bytes, holding no register for it.
    VPERMD_RM_MEM,     // vpermd ymm, ymm, [mem] ; dword i of rd = dword (rs1[i] & 7) at mem
    // The f32 / dword lanes' pool-operand ops: VADDPD_RC's shape, the float's (or dword's) 32
    // bits doubled into each qword of imm's pattern, read where a VBROADCASTSS_RC into a register
    // was rematerialized for this one use (foldPoolBroadcasts). rd = rs1 OP const.
    VADDPS_RC,         // vaddps   ymm, ymm, [const]
    VSUBPS_RC,         // vsubps   ymm, ymm, [const]
    VMULPS_RC,         // vmulps   ymm, ymm, [const]
    VPADDD_RC,         // vpaddd   ymm, ymm, [const]
    VPSUBD_RC,         // vpsubd   ymm, ymm, [const]
    VPCMPGTD_RC,       // vpcmpgtd ymm, ymm, [const] ; rd = rs1 > const, per signed dword
    FMA_PS_RCA,        // rd = rs2 * rs3 + const   (constant ADDEND; FMA_PD_RCA's float sibling)
    FMA_PS_RCM,        // rd = rs2 * const + rs1   (constant MULTIPLICAND; rs1 tied)
    VFMADD213PS_RC,    // vfmadd213ps ymm, ymm, [const]  ; rd = rd * rs1 + const
    VFMADD231PS_RC,    // vfmadd231ps ymm, ymm, [const]  ; rd = rs1 * const + rd

    // Fused NEGATED multiply-add, the FMA_ / FMS_ pseudos' third member: rd = -(rs2 * rs3) + rs1,
    // one rounding -- `fma(-a, b, c)` with the negation absorbed, and `c - a * b` contracted
    // (Ssa::FpContract). rs1 the addend, tied to rd; emit2AddrConvert lowers each to the VFNMADD
    // 231 or 213 form, or the memory form of a folded load. No FNMS (-(a * b) - c): nothing
    // writes fma(-a, b, -c).
    FNMA_SD_RRR,       // xd = -(xs2 * xs3) + xs1   (double)
    FNMA_SS_RRR,       // xd = -(xs2 * xs3) + xs1   (float)
    FNMA_PD_RRR,       // every lane, the width in size
    FNMA_PS_RRR,
    VFNMADD213SS_RR,   // vfnmadd213ss xmm, xmm, xmm ; rd = -(rd * rs1) + rs2
    VFNMADD213SD_RR,
    VFNMADD231SS_RR,   // vfnmadd231ss xmm, xmm, xmm ; rd = -(rs1 * rs2) + rd
    VFNMADD231SD_RR,
    VFNMADD213PS_RR,   // vfnmadd213ps ymm, ymm, ymm ; rd = -(rd * rs1) + rs2
    VFNMADD213PD_RR,
    VFNMADD213SS_RM_MEM, // vfnmadd213ss xmm, xmm, [mem] ; rd = -(rd * rs1) + mem
    VFNMADD213SD_RM_MEM,
    VFNMADD231SS_RM_MEM, // vfnmadd231ss xmm, xmm, [mem] ; rd = -(rs1 * mem) + rd
    VFNMADD231SD_RM_MEM,
    VFNMADD213PD_RM_MEM, // vfnmadd213pd ymm, ymm, [mem] ; rd = -(rd * rs1) + mem
    VFNMADD213PS_RM_MEM,
    // VPERM2I128_RRRI's FP-domain twin, for FP data (a transpose's half exchange).
    VPERM2F128_RRRI,   // vperm2f128 ymm, ymm, ymm, imm8 ; each half one of rs1/rs2's halves, or 0

    // The high 64 bits of a 64 x 64 -> 128 product, signed and unsigned: a 64-bit division
    // by a constant as a multiply by its magic reciprocal (strength_reduce.cpp, LLVM's
    // MULHS / MULHU). 8 bytes only. Lowered by the DIVMOD self-emit: mov rax, rs1 ;
    // imul|mul rs2 ; mov rd, rdx -- rs1 hinted to RAX, rd to RDX, RAX and RDX clobbered.
    SMULH_RR,          // rd = (rs1 * rs2) >> 64, signed
    UMULH_RR,          // rd = (rs1 * rs2) >> 64, unsigned
    // Their emit-time-only pieces, as IDIV_R / DIV_R are DIVMOD's: the one-operand
    // multiply, RDX:RAX = RAX * rd ; F6/F7 /5 and /4 (UNARY_BY_SIZE).
    IMUL_R,
    MUL_R,
    // The half-width extending byte loads: an f64 loop's `double(b)` of bytes before VCVTDQ2PD,
    // four bytes into an xmm's i32 lanes (eight into a ymm's at a 512-bit width).
    VPMOVZXBD_X_RM,    // vpmovzxbd xmm/ymm, [rs1+disp] ; half-width: m32 -> 4 x i32 (m64 -> 8), zero-extended
    VPMOVSXBD_X_RM,    // vpmovsxbd xmm/ymm, [rs1+disp] ; half-width: m32 -> 4 x i32 (m64 -> 8), sign-extended

    // Extending loads of bytes into qword lanes (AVX2, AVX_MEM_LOAD), beside VPMOVZXBD_RM's
    // family: a 64-bit sum of byte loads (string_view's traverse).
    VPMOVZXBQ_RM,      // vpmovzxbq ymm, [rs1+disp] ; m32 -> 4 x i64, zero-extended
    VPMOVSXBQ_RM,      // vpmovsxbq ymm, [rs1+disp] ; m32 -> 4 x i64, sign-extended

    // Extending loads of words (AVX2, AVX_MEM_LOAD): a 2-byte element read into i32 or i64
    // lanes (`u32(w[i]) * v` of a u16 array).
    VPMOVZXWD_RM,      // vpmovzxwd ymm, [rs1+disp] ; m128 -> 8 x i32, zero-extended
    VPMOVSXWD_RM,      // vpmovsxwd ymm, [rs1+disp] ; m128 -> 8 x i32, sign-extended
    VPMOVZXWQ_RM,      // vpmovzxwq ymm, [rs1+disp] ; m64 -> 4 x i64, zero-extended
    VPMOVSXWQ_RM,      // vpmovsxwq ymm, [rs1+disp] ; m64 -> 4 x i64, sign-extended

    // Forms gcc emits that #asm must spell to transcribe its code (a codegen ladder): the third
    // scalar FMA order with a memory source, beside
    // VFMADD132PD_RM_MEM's packed one, and the low double duplicated into both lanes of an
    // xmm. Appended at the end so only NUM_OPS shifts.
    VFMADD132SD_RM_MEM, // vfmadd132sd xmm, xmm, [rs2 + rs3*scale + disp] ; rd.low = rd.low*mem + rs1.low
    VMOVDDUP_RR,       // vmovddup xmm, xmm ; both lanes = rs1's low double, the upper half zeroed

    // Byte selects for the loop vectorizer's byte lanes (a select of byte lane data): AVX2's
    // blend on each byte's top bit (VBLENDVPS's Is4 form), and AVX-512BW's on a k register.
    VPBLENDVB_RR,      // vpblendvb ymm, ymm, ymm, ymm ; rs2's byte where rs3's byte is negative, else rs1's
    VPBLENDMB_RR,      // vpblendmb zd{k}, zs1, zs2
    VEXTRACTF32X4_RRI, // vextractf32x4 xd, zs1, imm8 ; 128-bit lane imm&3 of zs1 (VEXTRACTF128 at zmm)
    VINSERTF32X4_RRRI, // vinsertf32x4 zd, zs1, xs2, imm8 ; zs1 with 128-bit lane imm&3 replaced by xs2
    VSHUFF64X2_RRRI,   // vshuff64x2 zd, zs1, zs2, imm8 ; 128-bit lanes 0,1 from zs1 and 2,3 from zs2,
                       // each by its 2-bit field of imm8 (a zmm transpose's lane moves)
    // Lanes negated: the sign bit of dword i flipped where imm bit i is set (a double's is its
    // high dword's), the mask a pool entry of the width in size.
    VXORPS_SIGNS_RC,   // vxorps ymm, ymm, [const]

    // A lane mask as bits, one a lane (VPMOVMSKB_YMM_RR gives one a byte).
    VMOVMSKPS_YMM_RR,  // vmovmskps r32, ymm ; bit i = dword i's sign
    VMOVMSKPD_YMM_RR,  // vmovmskpd r32, ymm ; bit i = qword i's sign
    // The address of one of the compiler's constant tables, a pool entry of its own: imm names it
    // (PoolTable). Pure: the pool is never written.
    LEA_TABLE_RC,      // lea r64, [const]
    // The lanes a k mask selects, moved to the bottom in order (always masked: the mask slot is
    // InstrCore::mask). The lanes above them are zeroed; merging would keep rd's own, not rs1's,
    // and the compiler builds none (InstrAccess::isMergeMasked answers false).
    VPCOMPRESSD_RR,    // vpcompressd zd{k}{z}, zs1
    VPCOMPRESSQ_RR,    // vpcompressq zd{k}{z}, zs1
    // The word forms of VPBROADCASTB / VPBROADCASTD_RR and of VPMULLD_RR.
    VPBROADCASTW_RR,   // vpbroadcastw yd, xs1    ; word 0 of xs1 into every word
    VPMULLW_RR,        // vpmullw yd, ys1, ys2    ; the low 16 bits of each word's product
    // Four u8 * i8 products a dword, added to rd's dword, wrapping. RMW, as VFMADD231PS. In no
    // psABI level: VEX (128 / 256 bits) needs AVX-VNNI, EVEX needs AVX512-VNNI.
    VPDPBUSD_RR,       // vpdpbusd yd, ys1, ys2   ; rs1's bytes unsigned, rs2's signed
    VPDPBUSD_RM_MEM,   // vpdpbusd yd, ys1, [mem] ; the signed bytes from memory
    // The multiply-and-add-neighbours of bytes (rs1's unsigned, rs2's signed; the word sums
    // saturate) and of signed words (the dword sums wrap).
    VPMADDUBSW_RR,     // vpmaddubsw yd, ys1, ys2
    VPMADDUBSW_RM_MEM, // vpmaddubsw yd, ys1, [mem]
    VPMADDWD_RR,       // vpmaddwd yd, ys1, ys2
    VPMADDWD_RM_MEM,   // vpmaddwd yd, ys1, [mem]
    // Half floats to f32, one for each lane of rd; a signaling NaN comes out quiet. F16C, so v3.
    VCVTPH2PS_RR,      // vcvtph2ps ymm, xmm
    VCVTPH2PS_RM,      // vcvtph2ps ymm, [rs1+disp] ; m128 -> 8 x f32
    PAUSE,             // pause ; F3 90, a hint that a loop waits for another thread
    // Hints that [rs1 + rs2*scale + disp]'s cache line will be read. They define nothing and never
    // fault, whatever the address.
    PREFETCHT0_M,      // prefetcht0  [mem] ; 0F 18 /1, into every cache level
    PREFETCHT1_M,      // prefetcht1  [mem] ; 0F 18 /2, into L2 and above
    PREFETCHT2_M,      // prefetcht2  [mem] ; 0F 18 /3, into L3 and above
    PREFETCHNTA_M,     // prefetchnta [mem] ; 0F 18 /0, displacing as little of the caches as it can
    // Signed lanes narrowed to half their width, saturated to the signed (SS) or unsigned (US)
    // range. In each 128-bit half of rd, ys1's lanes come first, then ys2's.
    VPACKSSWB_RR,      // vpacksswb yd, ys1, ys2  ; words to signed bytes
    VPACKSSWB_RM_MEM,  // vpacksswb yd, ys1, [mem]
    VPACKSSDW_RR,      // vpackssdw yd, ys1, ys2  ; dwords to signed words
    VPACKSSDW_RM_MEM,  // vpackssdw yd, ys1, [mem]
    VPACKUSWB_RR,      // vpackuswb yd, ys1, ys2  ; words to unsigned bytes
    VPACKUSWB_RM_MEM,  // vpackuswb yd, ys1, [mem]
    VPACKUSDW_RR,      // vpackusdw yd, ys1, ys2  ; dwords to unsigned words
    VPACKUSDW_RM_MEM,  // vpackusdw yd, ys1, [mem]
    VANDNPS_RR,        // vandnps yd, ys1, ys2   ; ~ys1 & ys2, 8 x f32
    VANDNPS_RM_MEM,    // vandnps yd, ys1, [mem]
    // f32 to half floats, VCVTPH2PS's reverse: size is the SOURCE's width, the halves fill half of
    // it. imm8 rounds: 0 to nearest even, 1 down, 2 up, 3 toward zero, bit 2 as MXCSR says. F16C.
    VCVTPS2PH_RRI,     // vcvtps2ph xmm, ymm, imm8
    VCVTPS2PH_MRI,     // vcvtps2ph [rd+disp], ymm, imm8 ; 8 x f32 -> m128

    // =========================================================================
    // Sentinel
    // =========================================================================
    NUM_OPS
};

// Hard cap on total Ops (builtin + runtime): every Op value is below it, so a
// table indexed by Op is sized by it. It must leave room above MAX_BUILTIN_OPS
// for every runtime registration, or registerInstr overflows. Op values still
// fit comfortably in u16 for pmod serialization, and the cap still catches
// runaway registrations.
inline constexpr size_t MAX_OPS = 1024;

// Convert Op to string for debugging. One-line lookup into
// `kInstrTable[op].mnemonic`; see `instr_table.{h,cpp}` (same project).
const char* opToString(Op op);

// Read-modify-write: rd is both read and written.
// e.g., ADD_RR rd, rs1 means rd = rd + rs1
bool isReadModifyWrite(Op op);

// Integer ALU ops computing a GPR from registers and immediates alone: ADD / SUB / IMUL /
// AND / OR / XOR, the shifts and rotates (RR and RI), NEG / NOT / INC / DEC. Pure, no
// memory access, and -- the property callers rely on -- computed at `size`, so a 32-bit
// form zero-extends its destination and a narrow form reads only its sources' low bytes.
bool isGprIntAluOp(Op op);

// IR ops the DIVMOD self-emit computes through RDX:RAX -- the four divisions and the two
// high multiplies: rs1 moves into RAX, RAX and RDX are clobbered, rs2 is read in place.
bool isRaxRdxPairOp(Op op);

// The case labels of the sixteen CMOVcc reg-reg ops, for a switch that handles them as one
// family (a macro, not a predicate, so a hot dispatch switch stays a single jump table).
#define PHORM_CASES_CMOVCC_RR                                 \
    case Op::CMOVE_RR: case Op::CMOVNE_RR:                    \
    case Op::CMOVL_RR: case Op::CMOVLE_RR:                    \
    case Op::CMOVG_RR: case Op::CMOVGE_RR:                    \
    case Op::CMOVB_RR: case Op::CMOVBE_RR:                    \
    case Op::CMOVA_RR: case Op::CMOVAE_RR:                    \
    case Op::CMOVS_RR: case Op::CMOVNS_RR:                    \
    case Op::CMOVO_RR: case Op::CMOVNO_RR:                    \
    case Op::CMOVP_RR: case Op::CMOVNP_RR

// A CMOVcc reg-reg op: `rd = cond ? rs2 : rs1`.
bool isCmovccRR(Op op);

// The base reg-reg copies: COPY, MOV_RR and the SSE scalar / aligned moves. isRegToRegMove
// adds the unaligned, integer-vector and VEX forms; the if-conversion arm tests take
// exactly these.
#define PHORM_CASES_BASE_REG_MOVE                             \
    case Op::COPY:      case Op::MOV_RR:                      \
    case Op::MOVSD_RR:  case Op::MOVSS_RR:                    \
    case Op::MOVAPD_RR: case Op::MOVAPS_RR

// The SSE min / max and bitwise ops (scalar and packed, FP and integer): XMM read-modify-write,
// `xd = xd OP xs1` in 2-address form.
#define PHORM_CASES_SSE_MINMAX_BITWISE_RR                            \
    case Op::MAXSD_RR: case Op::MINSD_RR:                            \
    case Op::ANDPD_RR:                                               \
    case Op::MAXSS_RR: case Op::MINSS_RR:                            \
    case Op::ORPD_RR: case Op::XORPD_RR: case Op::ANDNPD_RR:         \
    case Op::ANDPS_RR: case Op::ORPS_RR: case Op::ANDNPS_RR:         \
    case Op::PXOR_RR: case Op::PAND_RR: case Op::POR_RR: case Op::PANDN_RR

// The two-operand integer add / subtract / bitwise-logic ops, register and immediate forms.
#define PHORM_CASES_ADD_SUB_LOGIC                             \
    case Op::ADD_RR: case Op::ADD_RI:                         \
    case Op::SUB_RR: case Op::SUB_RI:                         \
    case Op::AND_RR: case Op::AND_RI:                         \
    case Op::OR_RR:  case Op::OR_RI:                          \
    case Op::XOR_RR: case Op::XOR_RI

// Scalar SSE MAX / MIN (MAXSD MINSD MAXSS MINSS): `rd = op(rs1, rs2)`, NOT commutative --
// the second operand wins on a NaN and on equal signed zeros -- and with no memory-source
// form, so the two-address lowering needs rd off rs2.
bool isScalarFpMinMax(Op op);

// Scalar SSE ops that write ONLY the low lane and MERGE the destination's upper
// bits. The merge is a hardware read of the old destination, so the destination
// carries a false dependency on its prior value even when nothing reads it
// (Intel "Partial XMM Register Stall" / "Dependencies on Partial Register
// Updates"). In a loop where the allocator lands the dest on a long chain this
// serializes iterations. A rename-eliminated `xorps dst,dst` before the op
// breaks it (see the BreakConvertDeps pass). LLVM models the same set via
// X86InstrInfo::hasUndefRegUpdate + the BreakFalseDeps pass; GCC via the
// X86_TUNE_SSE_PARTIAL_REG_DEPENDENCY tune bit.
bool hasUndefUpperMerge(Op op);

// The GPR-sourced subset of hasUndefUpperMerge (int->fp converts). Their source
// is a GPR, so the XMM destination is never the merge source -> the false dep is
// UNCONDITIONAL. The FP-sourced members (cvtsd2ss/cvtss2sd/sqrtsd/round) carry it
// only when dst != src (dst==src reuses the real value, so zeroing is both
// unnecessary and would clobber the source). Kept separate because for the
// int converts `rd != rs1` is meaningless (rs1 is a GPR whose index aliases the
// XMM index space).
bool isIntToFpConvert(Op op);

// The VEX members of hasUndefUpperMerge: 3-operand, so the upper lanes come from rs1
// (VEX.vvvv) and the value from rs2. The false dependency is on rs1, and on the
// destination's prior value only where rs1 is the destination.
bool isVexUpperMerge(Op op);

// Register-to-register SSE/AVX copy (movss/movsd/movaps/movapd + the VEX 256-bit
// forms). The FP analogue of MOV_RR/COPY: `xd = xs1`, no computation. CSE must
// NOT value-number these -- copy-propagation and the colourer's coalescer handle
// copies, and value-numbering a copy only lengthens live ranges and lets the
// colourer collapse two distinct FP values onto one register (e.g.
// `addss xmm0, xmm0` = 2*poly instead of `addss xmm2, xmm0`). Mirrors exprKey's MOV_RR/MOV_RI/COPY skip.
bool isFpRegMove(Op op);
// The VEX forms among isFpRegMove's: a VEX.128 one clears the destination's upper half,
// which the SSE ones never do.
bool isVexFpRegMove(Op op);
// A GPR's low bytes into an XMM (MOVQ_XR / MOVD_XR and their VEX forms): how many, 8 or 4;
// 0 for any other op. An FP constant is a MOV_RI lifted by one.
uint8_t gprToXmmLiftBytes(Op op);
// A broadcast from a register: the lowest element of an XMM into every lane, the one packed op
// that takes a scalar (VBROADCASTSS / SD, VPBROADCASTB / W / D).
bool isRegisterBroadcast(Op op);
// A packed op whose memory operand is a vector pool entry: 32 bytes, the 64 bits in imm in
// every qword (VADDPD_RC .. VPSUBQ_RC, VFMADD213 / 231PD_RC). Not the pseudos FMA_PD_RCA /
// RCM, which lower to these.
bool readsVectorPoolConst(Op op);
// A pseudo-op (no encoding of its own) whose lowering names its registers only in VEX or legacy
// forms, so its vector operands stay in registers 0..15 at every target: VPMULQ_RR (a sequence
// of VEX ops). The FMA pseudos, packed and scalar, lower to FMAs that have EVEX forms (the
// scalar ones fixed-128), and are not here.
bool pseudoLowersToVexOnly(Op op);

// The VEX twin of a legacy-SSE scalar op (arithmetic, a convert, sqrt, round, a compare, the
// zero idiom, a sign mask, a scalar load / store, a GPR <-> xmm move), or `op` itself when it
// has none. The op only: the rewrite to it also reshapes some operands (the merging converts,
// the zero idiom, the sign masks' 16-byte width).
Op vexTwinOf(Op op);
// What a fused multiply-add pseudo (FMA_ / FMS_ / FNMA_ SD / SS / PD / PS _RRR) becomes with a
// load folded in after allocation (FLAG_FMA_LOAD_*): the load it absorbs, its 213 form (the load
// the addend) and 231 form (the load a multiplicand), and whether it is packed. False for any
// other op. The one table the marking (markFmaLoadOperands) and the fold (emit_prepare) read.
struct FmaLoadForms {
    Op   load;
    Op   op213;
    Op   op231;
    bool packed;
};
bool fmaLoadForms(Op fma, FmaLoadForms& out);
// Those ops as case labels, for a switch that names every op (operandShape's).
#define PHORM_CASES_VECTOR_POOL_CONST                                       \
    case Op::VADDPD_RC: case Op::VSUBPD_RC: case Op::VMULPD_RC:             \
    case Op::VPAND_RC: case Op::VPOR_RC: case Op::VPXOR_RC:                 \
    case Op::VPADDQ_RC: case Op::VPSUBQ_RC:                                 \
    case Op::VFMADD213PD_RC: case Op::VFMADD231PD_RC:                       \
    case Op::VADDPS_RC: case Op::VSUBPS_RC: case Op::VMULPS_RC:             \
    case Op::VPADDD_RC: case Op::VPSUBD_RC: case Op::VPCMPGTD_RC:           \
    case Op::VFMADD213PS_RC: case Op::VFMADD231PS_RC

