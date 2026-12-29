#pragma once

// ============================================================================
// prephorm inference -- diff FASM byte sequences -> EncRow rule bits
// ============================================================================
//
// The algorithm in two sentences: for each spec entry, probe FASM
// with a small set of (rd, rs1) register pairs chosen so that each
// rule bit (REX.W / REX.R / REX.B / ModR-M reg position / ModR-M rm
// position) varies in EXACTLY ONE probe relative to the baseline.
// XORing each probe against the baseline reveals which byte positions
// carry which rule, and the diff bits within each byte pin down the
// field's location.
//
// For RR_SINGLE (register-register, single size):
//   baseline      = `<mn> rax, rax`     -> bytes B0
//   vary rd_low   = `<mn> rcx, rax`     -> B_rd1   (rcx low bits != rax)
//   vary rd_hi    = `<mn> r9,  rax`     -> B_rdR   (REX.R should fire)
//   vary rs1_low  = `<mn> rax, rcx`     -> B_rs1   (rs1 low bits != rax)
//   vary rs1_hi   = `<mn> rax, r9`      -> B_rs1B  (REX.B should fire)
//
// From the diffs we infer:
//   - REX byte position + REX.W bit (constant across all probes if
//     the op is 64-bit-only) -> rex_rule |= W
//   - REX.R sourced from rd          -> rex_rule |= R_rd
//   - REX.B sourced from rs1         -> rex_rule |= B_rs1
//   - opcode bytes (constant across all probes, not REX)
//   - ModR/M byte: mod=11 (constant), reg field driven by rd's low
//     3 bits, rm field by rs1's low 3 bits -> ModRm::Mod::RegReg
//
// All the above is verified BYTE BY BYTE -- if the probes' lengths
// disagree, the baseline doesn't have a 0x48 REX, or any of the
// expected diff bits don't fire as predicted, inference fails for
// that entry and we record the reason.

#include <inphorm/enc_table.h>
#include <inphorm/instr_table.h>   // MemBasePos (ProbeRecord::base_pos)

#include <cstdint>
#include <string>
#include <vector>

// Records a single FASM probe -- the operand indices we passed in
// and the bytes FASM returned. The self-check feeds (rd_idx, rs1_idx)
// into the dispatcher with the inferred EncRow and compares its
// output to `fasm_bytes` byte-for-byte. If they don't match, the
// inference produced an EncRow that the dispatcher won't lower
// canonically -- a hard error, abort generation.
struct ProbeRecord {
    int                   rd_idx;
    int                   rs1_idx;
    int64_t               imm;        // 0 for RR ops; the probed imm for RI
    int64_t               disp;       // 0 for non-memory ops; probed disp for memory
    std::vector<uint8_t>  fasm_bytes;
    // Which variant this probe was crafted to elicit. The self-check
    // re-encodes through the dispatcher with the corresponding row.
    // For single-variant Ops, always 0.
    uint8_t               variant_idx = 0;
    // 3rd / 4th register operands (VBLENDVPS/PD probe with 4 regs and
    // needs rs2 for the ModR/M rm slot + rs3 for the Is4 byte). -1 =
    // "not set" ; the self-check maps that to NO_REG. Placed LAST with
    // defaults so brace-init sites that omit them still compile.
    int                   rs2_idx = -1;
    int                   rs3_idx = -1;
    // SIB scale (1/2/4/8) probed by FASM. 0 = "not probed / default 1".
    // Needed for the self-check to reconstruct instrs with the same
    // scale FASM used (VSIB gather).
    uint8_t               scale   = 0;
    // WHICH SLOT THIS PROBE PUT THE MEMORY BASE IN.
    //
    // The self-check re-encodes each probe through encode_row, which needs to
    // be told where the base lives -- it drives canonicalize_mem_slots and
    // memBaseReg / memIndexReg (mem_access.h). Probes are NOT uniform: the
    // simple load/store cells record base in rs1 / rd, while the 3-operand
    // mem cells record the semantic layout (base in rs2, index in rs3).
    //
    // Recorded HERE, by the code that builds the probe and therefore knows,
    // rather than re-derived at the check. It is deliberately NOT the Op's
    // declared InstrDesc::mem_base_pos: several rows declare Rs2 (their
    // semantic compiler-facing shape) while their probes are recorded in the
    // encoder-canonical shape, and feeding the declared value back in would
    // canonicalise a second time and shift NO_REG into the base slot.
    //
    // None is right for every non-memory probe (RR / RI / unary), which is why
    // it is the default and why those sites need no annotation.
    MemBasePos            base_pos = MemBasePos::None;
    // The write mask the probe was assembled with (k1..k7), -1 for none: an EVEX gather has
    // one always, and its encoding names it in aaa.
    int                   mask_idx = -1;
};

// One sub-row's inference output : the inferred EncRow VARIANTS plus
// the FASM probes that produced them. Single-variant cells produce a
// vector of length 1 (one row with Predicate::ALWAYS) ; multi-variant
// cells (e.g. SUB_RI size>=2 has both imm8 and imm32 forms) produce
// 2+ rows, ordered MOST-SPECIFIC PREDICATE FIRST so the dispatcher's
// linear walk picks the shortest matching form. The LAST entry MUST
// have Predicate::ALWAYS as the catch-all fallback.
struct SubInfer {
    std::vector<EncRow>      variants;
    std::vector<ProbeRecord> probes;
    uint8_t                  size;     // 1/2/4/8, for diagnostics
};

// Inference result for one spec entry (one Op). For SINGLE kinds
// `subs.size() == 1`; for BY_SIZE kinds `subs.size() == 4` (size
// 1, 2, 4, 8 in that order, indexable as the dispatcher's
// `enc_row(d, size, signed)` expects).
struct InferResult {
    bool                  ok;
    std::vector<SubInfer> subs;        // valid iff ok
    std::string           error;       // populated iff !ok
    // The op's EVEX cells, laid out as `subs` (EncDesc::evex_pool_index); empty when the op
    // has no EVEX form (FASM has no zmm form under its name).
    std::vector<SubInfer> evexSubs;
};

// The EVEX cell of a register-form AVX op whose VEX inference `r` holds (one single-row cell):
// its row is the VEX row's structure (ModR/M rule, immediate, operand routing) with the EVEX
// prefix and opcode FASM gives under `mnemonic` for the first template it accepts at zmm. A
// template spells the operands as width and slot -- `Zd, Z1, Z2` is rd, rs1, rs2 at the full
// length; Z / Y / X are as evex_reg_operands says, `d` / 1 / 2 / 3 the slot, `#` the
// immediate. `r.evexSubs` stays empty when FASM accepts none (the op is VEX-only, D7),
// unless `required` (the table named an EVEX mnemonic: InstrDesc::evex_mnemonic), when that
// fails `r`; so does a probe FASM accepts whose fields do not decode as expected. An EVEX-only
// op has no VEX inference: `evexOnlyRow` (non-null) is then the row whose structure it takes.
// `fixed128`: the form exists at 128 bits only (EvexForm::fixed128), so it is probed there.
void infer_evex_reg(const char* mnemonic, bool required, const std::vector<const char*>& templates,
                    const EncRow* evexOnlyRow, bool fixed128, InferResult& r);

// The operand order of an EVEX memory form: `reg, [mem]`, `[mem], reg`, or `reg, src, [mem]`.
// CmpK: `kd, src, [mem], imm8`, a compare into a k register with a memory source. Gather:
// `data{k1}, [base + idx*8 + disp]`, the index a vector of the data's width; GatherHalf the same
// with an index of half the width (VGATHERDPD's eight dwords for eight doubles). StoreImm:
// `[mem], reg, imm8` (VCVTPS2PH).
enum class EvexMemShape : uint8_t { Load, Store, ThreeOp, CmpK, Gather, GatherHalf, StoreImm };
bool isEvexGatherShape(EvexMemShape s);
bool isEvexStoreShape(EvexMemShape s);
int64_t evexMemImm(EvexMemShape s);   // the imm8 evex_mem_operands writes for the shape, 0 for none

// How an op of a FasmKind is probed for its EVEX form: not at all (no EVEX inference for the
// kind yet, or never), as a register form under `templates` (infer_evex_reg), or as a memory
// form of `memShape` (infer_evex_mem). The one table inference and the encoder-matrix goldens
// both read.
struct EvexForm {
    enum class Kind : uint8_t { None, Reg, Mem };
    Kind                     kind = Kind::None;
    std::vector<const char*> templates;
    EvexMemShape             memShape = EvexMemShape::Load;
    // An EVEX-ONLY kind (no VEX form to take the structure from): the row whose ModR/M rule,
    // immediate and operand routing its EVEX row takes, in place of a VEX twin's.
    bool                     evexOnly = false;
    EncRow                   routing{};
    // The form exists at 128 bits only, whatever the instruction's size (a GPR <-> xmm move:
    // Evex::kFixed128). It is probed there, with every vector register above 15
    // (evex_fixed128_regs), since below 16 FASM encodes it as VEX.
    bool                     fixed128 = false;
};
EvexForm evexFormOf(InstrDesc::FasmKind k);

// A register template's operands at vector length `lengthBytes` (16 / 32 / 64), with `regs`
// for rd, rs1, rs2, rs3, `imm` for `#` and `[rcx]` for `M`. Widths are relative to the length: Z
// is the length, Y half of it (at least an xmm), X an xmm. K is a k register: the slot's
// register within the eight (evex_k_reg), so one probe set serves vector and mask slots. Q and D
// are a GPR, 64 and 32 bits: the slot's register within the sixteen.
std::string evex_reg_operands(const char* tmpl, const int regs[4], int64_t imm, unsigned lengthBytes);
int evex_k_reg(int reg);

// The slots a register template names (`uses`, rd / rs1 / rs2 / rs3), which of them are k
// registers (`k`) and which GPRs (`g`); `reg` is the register a probe set puts in slot `s`, as
// the template spells it.
struct EvexTemplateSlots {
    bool uses[4] = {};
    bool k[4] = {};
    bool g[4] = {};
    int reg(const int regs[4], int s) const;
};
EvexTemplateSlots evex_template_slots(const char* tmpl);

// `regs` with every vector slot's register moved above 15 (bit 4 set), for a fixed-128 form's
// probes: one register above 15 is what makes FASM encode it as EVEX.
void evex_fixed128_regs(const EvexTemplateSlots& ts, const int regs[4], int out[4]);

// The operand template (as evex_reg_operands reads it) of a packed vector kind whose `size` is
// its length, for the length probes; nullptr for any other kind.
const char* vecLengthTemplateOf(InstrDesc::FasmKind k);

// The lengths the op's instruction does not have, marked on its rows (Vex::kNo128 / kNo256 on
// the VEX rows, Evex::kNo128 / kNo256 on the EVEX ones): FASM asked for the kind's template at
// 128 and 256 bits, with low registers for VEX and registers above 15 for EVEX. False, failing
// `r`, when FASM refuses a row's own length (the template is not the kind's).
bool mark_missing_lengths(const InstrDesc& d, InferResult& r);

// `width`mm`reg` (and `width`mm`src` for ThreeOp) with the address `addr`, in `shape`'s order.
std::string evex_mem_operands(EvexMemShape shape, char width, int reg, int src, const std::string& addr);

// The EVEX cell of a memory form, probed at zmm under `mnemonic`: its tuple type (disp8*N)
// read off FASM's encodings at each length, then a row per displacement form ([base],
// [base + N], [base + disp32]). Empty when FASM has no zmm form, unless `required` (as for
// infer_evex_3op_rr). A `fixed128` form (a scalar) is probed at xmm only, with its registers
// above 15 so FASM encodes EVEX there; its N is the element's.
void infer_evex_mem(const char* mnemonic, bool required, EvexMemShape shape, bool fixed128, InferResult& r);

// Infer the EncRow for a register-register single-size op (64-bit
// GPR RMW form). `mnemonic` is the FASM mnemonic (e.g. "xor").
// Returns one SubInfer.
InferResult infer_rr_single(const char* mnemonic);

// Infer four EncRows for a size-polymorphic register-register op
// (one each for size 1, 2, 4, 8). The 4 rows are emitted as 4
// consecutive entries in `kEncodingPool[]`; the dispatcher's
// `enc_row(d, size, signed)` picks the right index via `log2(size)`.
InferResult infer_rr_by_size(const char* mnemonic);

// Infer four EncRows for a size-polymorphic register-immediate op
// (Group 1 GPR family: ADD/SUB/AND/OR/XOR with imm). Emits one row
// per size (1/2/4/8) using the FULL-width imm form (imm8 / imm16 /
// imm32 / imm32-sign-extended). The reg field of ModR/M encodes
// the /digit selecting which arithmetic op; this is inferred from
// FASM's output rather than hard-coded per mnemonic.
InferResult infer_ri_by_size(const char* mnemonic);

// Same as infer_ri_by_size, but ALSO emits the IMM_FITS_I8 variant
// for sizes 2/4/8 using opcode 0x83 (sign-extended imm8 form). Used
// for Group 1 RI Ops (ADD_RI/SUB_RI/AND_RI/OR_RI/XOR_RI/CMP_RI)
// where x86 provides the 0x83 shortform sibling of 0x81. TEST_RI is
// Group 3 (no 0x83 sibling) and must use the plain `infer_ri_by_size`.
InferResult infer_ri_by_size_group1(const char* mnemonic);

// Infer four EncRows for a shift-by-CL op (SHL/SHR/SAR/ROL/ROR _RR).
// The count operand is implicit (always CL); FASM accepts it as `cl`
// literally and emits the same bytes regardless. Structurally similar
// to RI_BY_SIZE but with no imm trailing the ModR/M byte.
InferResult infer_shift_by_size(const char* mnemonic);

// Infer four EncRows for a unary GPR op (NEG/NOT/INC/DEC _R).
// `<mn> <rd>` single-operand form; layout is just
// [prefix?] [REX?] <opcode> <ModR/M>. /digit (ModR/M.reg) selects
// the op and is inferred from FASM.
InferResult infer_unary_by_size(const char* mnemonic);

// Infer the two EncRows of a relative jump -- a Jcc (JE / JNE / ...) or jmp:
// the short form (`<mn> short`, 0x7X / 0xEB, Predicate::REL8) and the near
// form (`<mn> near`, 0x0F 0x8X / 0xE9, ALWAYS). No ModR/M, imm or disp --
// the dispatcher emits only the opcode bytes; the jit_emitter wraps with
// mb.use(label, Rel8 / Rel32) for the displacement.
InferResult infer_branch(const char* mnemonic);

// Infer ONE EncRow for a set-by-condition op (SETE / SETNE / SETL /
// SETLE / SETG / SETGE / SETB / SETBE / SETA / SETAE). Always
// byte-sized; opcode = 0x0F 0x9X (X = cc, inferred from FASM); ModR/M
// has reg=/0 (verified during inference); rm field tracks rd. Inference
// probes `<mn> cl` / `<mn> dl` / `<mn> r9b` only (rule-bit diffs). The
// spl/bpl/sil/dil bank (mandatory REX, low3 ∈ [4,7]) is covered by the
// post-inference byte-REX stress check (stress_check.cpp), not part of
// EncRow inference.
InferResult infer_setcc(const char* mnemonic);

// Infer ONE EncRow for the direct `call near` (0xE8). Probes `<mn> near
// $+0x100`. Layout: opcode 1 byte, rel32 4 bytes. Dispatcher emits the
// opcode byte only; the rel32 is a call reloc.
InferResult infer_call_rel32(const char* mnemonic);

// Infer the EncRow for a trivial no-operand op (currently just RET /
// 0xC3). Probes `<mn>`, verifies exactly 1 byte, records the opcode.
InferResult infer_trivial(const char* mnemonic);

// Infer ONE EncRow for the PUSH/POP r64 family. Single-byte opcode
// 0x50+r (push) or 0x58+r (pop) with the low 3 bits of the register
// packed into the opcode byte itself. Probes `<mn> rax` / `<mn> rcx`
// / `<mn> r9` to verify the reg-in-opcode pattern and the REX.B
// behavior when r9 is selected.
InferResult infer_push_pop_r(const char* mnemonic);

// Infer ONE EncRow for `bswap r64`. Same reg-in-opcode shape as
// PUSH/POP but with a 2-byte opcode (`0F C8+r`) AND mandatory REX.W
// for the 64-bit operand size (the 32-bit form exists but is rarely
// what Phorm asm wants ; we cover only the 64-bit). Probes
// `bswap rax` / `bswap rcx` / `bswap r9` and verifies the REX.W +
// optional REX.B pattern.
InferResult infer_bswap_r(const char* mnemonic);

// Infer ONE EncRow for a `cmovcc r64, r/m64` op (16 variants : CMOVE
// CMOVNE CMOVL CMOVLE CMOVG CMOVGE CMOVB CMOVBE CMOVA CMOVAE CMOVS
// CMOVNS CMOVO CMOVNO CMOVP CMOVNP). Encoding : `REX.W [REX.R][REX.B]
// 0F 4X ModR/M(11, rd.low3, rs1.low3)` where X is the 4-bit condition
// code encoded in the second opcode byte. Same 2-operand reg-reg
// shape as BMI ; delegates to infer_mixed_rr with prefix=0,
// expect_rex_w=true. Reads RFLAGS (the condition).
InferResult infer_cmovcc_rr(const char* mnemonic);

// Infer ONE EncRow for `pshufd xmm, xmm, imm8`. Non-RMW XMM reg-reg-imm shape : `66 [REX] 0F 70 ModR/M ib`.
// Probes `pshufd xmm0, xmm1, 0x12` (low-low) + `pshufd xmm0, xmm9, 0x12`
// (REX.B from rs1.high) + `pshufd xmm9, xmm0, 0x12` (REX.R from rd.high)
// and verifies the prefix + 2-byte opcode + ModR/M + 1-byte imm shape.
// imm_size = 1 in the EncRow ; the encoder emits the imm byte after
// ModR/M from `instr.imm`'s low 8 bits.
InferResult infer_pshufd_ri(const char* mnemonic);

// Infer ONE EncRow for `palignr xmm, xmm, imm8` (SSSE3). 3-byte opcode + imm8 : `66 [REX] 0F 3A 0F ModR/M ib`.
// Same shape as PSHUFD_RI plus a 3rd opcode byte. Probes verify the
// 6/7-byte encoding (low-low / REX.B / REX.R).
InferResult infer_palignr_ri(const char* mnemonic);

// Infer ONE EncRow for the SSE2 imm8 shift family. Shape :
// `66 [REX] 0F 7X /digit ib` -- 2-byte opcode (7X = 71/72/73 per lane
// width) + ModR/M with the reg field carrying an extension digit
// (2/3/4/6/7 per shift type) and rm holding the operand register +
// imm8. Two probes : `<mn> xmm0, 0x12` (low-reg) extracts the opcode
// byte + digit ; `<mn> xmm9, 0x12` (high-reg) verifies REX.B.
InferResult infer_sse_shift_imm_ri(const char* mnemonic);

// Infer ONE EncRow for the BMI1/2 VEX-encoded 3-operand GPR family.
// Shape : `VEX.LZ.<pp>.0F38.W1 <op>
// ModR/M(11, rd.low3, rs2.low3)` with rs1 encoded in VEX.vvvv. 64-bit
// GPR forms only (W=1) ; 32-bit forms can be added later by surfacing
// a separate Op + EncRow per width. Probes
// `<mn> rax, rcx, rdx` so vvvv (rcx -> ~1 = 0xE) is distinguishable
// from "no source" (vvvv = 0xF) and the FASM mandatory prefix is
// captured per mnemonic.
InferResult infer_bmi_vex_3op_rr(const char* mnemonic);
// BMI1 VEX 2-op GPR with a /digit opcode-group extension (dest in
// VEX.vvvv, src in ModR/M.rm). 1 Op : BLSR.
InferResult infer_bmi_vex_2op_digit_rr(const char* mnemonic);

// Infer ONE EncRow for `pmovmskb r32, xmm`. Mixed GPR<-XMM in the standard reg=rd/rm=rs1 form (NOT MOVD's
// swap form ; that's what `infer_gpr_from_xmm` does and why PMOVMSKB
// can't reuse it). 66 prefix, no REX.W (Phorm only surfaces the
// 32-bit-dest variant ; the 16-bit byte-mask result fits trivially).
InferResult infer_pmovmskb_r(const char* mnemonic);

// Infer ONE EncRow for an indirect-branch-through-register op (CALL_R,
// JMP_R). Single fixed encoding `FF /digit ModR/M(mod=11, reg=digit,
// rm=rd.low3)` with optional REX.B from rd's high bit. No REX.W (call
// and jmp default to 64-bit operand in 64-bit mode). Probes `<mn>
// rax` / `<mn> rcx` / `<mn> r9` and recovers the /digit value from the
// ModR/M byte's reg field.
InferResult infer_indirect_br_r(const char* mnemonic);

// Inference for "mixed register-class" RR ops -- SSE scalar,
// MOVD/MOVQ, CVT*. All share the layout:
//
//   [prefix] [REX?] 0x0F <opcode_byte> ModR/M(reg=rd, rm=rs1)
//
// 5 probes vary one operand at a time. The register naming differs
// per Op family (XMM vs GPR32 vs GPR64); the inference is otherwise
// shape-identical to RR_SINGLE.
//
// `prefix` : 0xF2 / 0xF3 / 0x66 / 0 (mandatory prefix before any REX)
// `expect_rex_w` : true for size=8 GPR operand
// `rd_low_*` : FASM register names for rd in (baseline, vary_low, vary_hi)
// `rs1_low_*` : same for rs1
struct InferMixedRRConfig {
    const char* mnemonic;
    uint8_t     prefix;
    bool        expect_rex_w;
    const char* rd_baseline;  const char* rd_low;  const char* rd_hi;
    const char* rs1_baseline; const char* rs1_low; const char* rs1_hi;
    int         rd_baseline_idx, rd_low_idx, rd_hi_idx;
    int         rs1_baseline_idx, rs1_low_idx, rs1_hi_idx;
    // When true: the FASM-text first operand goes in r/m field, the
    // second in reg field. The EncRow gets kRegFromRs1 set and the
    // REX.R/REX.B roles swap. Used for the "GPR ← XMM" direction of
    // MOVD/MOVQ where Phorm IR's rd is the GPR (the move destination)
    // but the x86 encoding still puts the XMM in reg field.
    bool        swap_operands;
};

// Implements the mixed-RR inference and returns the resulting SubInfer
// (one row).
InferResult infer_mixed_rr(const InferMixedRRConfig& cfg);

// Convenience wrappers per FasmKind. Each builds the right config and
// calls infer_mixed_rr.
InferResult infer_sse_sd_rr(const char* mnemonic);   // F2 prefix, both XMM
InferResult infer_sse_ss_rr(const char* mnemonic);   // F3 prefix, both XMM
InferResult infer_bmi_rr_f3_64(const char* mnemonic); // F3 prefix + REX.W, both 64-bit GPR (TZCNT/LZCNT/POPCNT family)
InferResult infer_sse_pd_rr(const char* mnemonic);   // 66 prefix, both XMM
InferResult infer_xchg_rr_64(const char* mnemonic);  // xchg r64, r64 (REX.W 87, rd in reg)
InferResult infer_sse_np_rr(const char* mnemonic);   // no prefix, both XMM
InferResult infer_xmm_from_gpr(const char* mnemonic); // MOVD/MOVQ to XMM
InferResult infer_gpr_from_xmm(const char* mnemonic); // MOVD/MOVQ from XMM
InferResult infer_cvt_to_fp(const char* mnemonic);    // CVTSI2SD/CVTSI2SS
InferResult infer_cvt_from_fp(const char* mnemonic);  // CVTTSD2SI/CVTTSS2SI
// r32 variants : same opcode, no REX.W. Probes with
// eax/ecx/r9d.
InferResult infer_cvt_to_fp_r32(const char* mnemonic);
InferResult infer_cvt_from_fp_r32(const char* mnemonic);
InferResult infer_cvt_fp_fp(const char* mnemonic);    // CVTSD2SS/CVTSS2SD

// Memory-form inference. Probes `<mn> rax, [rcx<disp>]` style snippets at
// sizes 1/2/4/8, each in the three displacement forms (mod=00 / disp8 /
// disp32); reg=rd, rm=rs1.
InferResult infer_mem_load_by_size(const char* mnemonic);
InferResult infer_mem_store_by_size(const char* mnemonic);
// MOVX_RM, the extending load: movzx / movsx / movsxd (and `mov r32` for
// the 4-byte unsigned cell) into the full register. Six BY_SIZE_SIGNED
// cells, each in the three displacement forms.
InferResult infer_mem_load_extend(const char* mnemonic);
// Memory-load with no byte-size form (sizes 2/4/8 only).
// Used by LEA_R (no byte form in ISA) and IMUL_RM (the 2-operand
// r,r/m form has no byte variant). The size=1 sub-row is emitted
// as a zero EncRow placeholder.
InferResult infer_mem_load_no_byte_by_size(const char* mnemonic);
// Store-ORDER (`<mn> [mem], reg`) with no byte form (sizes 2/4/8 only).
// Used by BT_MR : the only valid `bt`-with-memory operand order, and BT
// has no 8-bit variant. The size=1 sub-row is a zero EncRow placeholder.
InferResult infer_mem_store_no_byte_by_size(const char* mnemonic);

// MEM_ONLY_FIXED_DIGIT : single memory operand with a fixed /digit
// (no register operand). Covers STMXCSR_M / LDMXCSR_M (0F AE /digit),
// FNSTCW_M / FLDCW_M (D9 /digit), and PUSH_M (FF /6). Stored at
// size=8 in the table (a single cell ; the operand size is fixed by
// the instruction and doesn't vary with the encoder's size axis).
// `base_pos` is the row's mem_base_pos: Rs1 (the prefetches) puts the
// base in rs1, None or Rd in rd.
InferResult infer_mem_only_fixed_digit(const char* mnemonic, MemBasePos base_pos);

// MI_BY_SIZE / MI_BY_SIZE_GROUP1 : memory destination + immediate, with
// no register source at all (`mov qword [rcx+disp], imm`,
// `cmp dword [rcx], imm`). Store-shaped -- base in rd, fixed /digit in
// ModR/M.reg -- with the disp shape and the immediate width varying
// INDEPENDENTLY, so each cell's variants carry a conjunction Predicate
// mask over both axes. `group1` selects the Group-1 ALU opcodes, which
// additionally offer the sign-extended imm8 short form (0x83 /digit) at
// sizes 2/4/8.
InferResult infer_mi_by_size(const char* mnemonic, bool group1);

// SSE scalar memory ops: <mn> xmm, [base+disp32] (load) or
// <mn> [base+disp32], xmm (store). Mandatory prefix 0xF2 or 0xF3
// inferred from mnemonic (last char 'd' = F2, 's' = F3).
InferResult infer_sse_sd_mem_load(const char* mnemonic);
InferResult infer_sse_sd_mem_store(const char* mnemonic);
InferResult infer_sse_ss_mem_load(const char* mnemonic);
InferResult infer_sse_ss_mem_store(const char* mnemonic);

// MOV reg, imm reg-in-opcode + imm form.
// Sizes 1/2/4/8 with opcode 0xB0+r (size=1) or 0xB8+r (others).
// imm width matches the operand size (1/2/4/8 bytes). No ModR/M.
InferResult infer_mov_ri_reg_imm(const char* mnemonic);

// Same as infer_mov_ri_reg_imm, plus a size=8 IMM_FITS_I32 variant
// using opcode 0xC7 /0 + imm32 sign-extended. See infer.cpp for the
// detailed rationale.
InferResult infer_mov_ri_reg_imm_with_imm32sx(const char* mnemonic);

// IMUL_RR 2-operand form. Sizes 2/4/8 (no byte). Opcode 0x0F 0xAF +
// ModR/M with reg=rd, rm=rs1. size=1 slot is a placeholder.
InferResult infer_imul_rr_2op(const char* mnemonic);

// IMUL_RI 3-operand form: `imul rd, rs1, imm32`. Sizes 2/4/8. Opcode
// 0x69 + ModR/M(reg=rd, rm=rs1) + imm32 (size=2: imm16; sizes 4/8: imm32).
InferResult infer_imul_ri_3op(const char* mnemonic);

// Shift by immediate (SHL_RI / SHR_RI / SAR_RI / ROL_RI / ROR_RI).
// Sizes 1/2/4/8. Opcode 0xC0 (size=1) / 0xC1 (others), ModR/M.reg =
// /digit (per op), trailing imm8.
InferResult infer_shift_by_size_imm(const char* mnemonic);

// SSE packed memory load/store with 0x66 prefix (PD) or no prefix (PS).
InferResult infer_sse_pd_mem_load(const char* mnemonic);
InferResult infer_sse_pd_mem_store(const char* mnemonic);
InferResult infer_sse_np_mem_load(const char* mnemonic);
InferResult infer_sse_np_mem_store(const char* mnemonic);

// MOVX_RR sign/zero-extension. Emits 6 sub-rows (BY_SIZE_SIGNED layout).
// mnemonic unused -- the function picks the right per-sub-row mnemonic
// internally ("movsx" / "movzx" / "movsxd" / "mov").
InferResult infer_movx_rr_signed(const char* mnemonic);

// AVX 2-op RR : VMOVAPD_RR, VMOVAPS_RR.
InferResult infer_avx_2op_rr(const char* mnemonic);
// AVX 3-op RR : VADDPD, VSUBPD, ..., VDIVPS.
InferResult infer_avx_3op_rr(const char* mnemonic);
// AVX per-lane shift by imm8, one op per lane (VPSLLW_RRI .. VPSRAD_RRI): one cell, `size`
// the vector width.
InferResult infer_avx_shift_imm_rri(const char* mnemonic);
// AVX memory load/store : VMOVAPD_RM/MR, VMOVAPS_RM/MR. One variant per
// displacement form (none / disp8 / disp32).
InferResult infer_avx_mem(const char* mnemonic, bool is_store);
InferResult infer_avx_scalar_mem(const char* mnemonic, bool is_store);   // xmm, no ymm form
InferResult infer_kmov_mem(const char* mnemonic, bool is_store);         // KMOVQ k <-> m64
InferResult infer_avx_mask_store(const char* mnemonic);   // `[mem], ymm_mask, ymm`
InferResult infer_avx_store_imm(const char* mnemonic);    // `[mem], ymm, imm8` (VCVTPS2PH)
// AVX/AVX2 register broadcast : VBROADCASTSS_RR / VBROADCASTSD_RR.
// Probes `<mn> ymm1, xmm0` -- YMM dest + XMM source, distinct from
// AVX_2OP_RR which probes ymm+ymm.
InferResult infer_avx_broadcast_rr(const char* mnemonic);
// AVX2 YMM-source byte-mask extract : VPMOVMSKB_YMM_RR. Probes
// `<mn> eax, ymm0` -- GPR32 dest, YMM source. VEX-encoded 256-bit
// form ; distinct from infer_pmovmskb_r which probes xmm-source SSE.
InferResult infer_avx_pmovmskb_ymm_r(const char* mnemonic);
// AVX 2-op asymmetric xmm-dest / ymm-source : VCVTPD2PS_RR. Probes
// `<mn> xmm1, ymm0`.
InferResult infer_avx_2op_asym_xmm_ymm(const char* mnemonic);
// AVX VSIB masked-gather : VPGATHERDPS / VPGATHERDPD. Probes
// `<mn> xmm1, [rcx + xmm2*4<disp>], xmm3` once per displacement form
// (none / disp8 / disp32). Captures VEX prefix + opcode + ModR/M (reg=1
// xmm1 ; rm=100 SIB) + SIB.scale (10 = *4). Encoder wires vvvv from rs1
// (mask), SIB.index from rs3 (XMM idx), SIB.base from rs2 (GPR base).
InferResult infer_avx_gather_rm_mem(const char* mnemonic);
// AVX scalar 3-op RR : VSQRTSS_RR / VSQRTSD_RR (and any future
// VADDSS/VMULSS/...). Probes `<mn> xmm1, xmm3, xmm0`.
InferResult infer_avx_scalar_3op_rr(const char* mnemonic);
// AVX 3-op with memory operand : VFMADD213/231 SS/SD
// and the packed forms. `vec` is "xmm" (scalar) or "ymm" (packed, VEX.L=1);
// `what` names the family in diagnostics. Probes `<mn> v1, v3, [rcx<disp>]`
// once per displacement form. Same VEX prefix + vvvv routing as
// AVX_SCALAR_3OP_RR ; only the ModR/M form changes. `imm8`: a trailing imm8
// follows (VINSERTF128's memory form, AVX_INSERT_RM_MEM_I).
InferResult infer_avx_3op_rm_mem(const char* mnemonic, const char* vec, const char* what, bool imm8);
// AVX 2-op RR with imm8 : VROUNDPS / VROUNDPD. Probes
// `<mn> ymm1, ymm0, 0`. Distinct from PSHUFD_RI which uses xmm.
InferResult infer_avx_2op_rri(const char* mnemonic);
// VEX GPR->XMM move (VMOVD / VMOVQ): probes `<mn> xmm1, eax|rax`.
InferResult infer_avx_xmm_from_gpr(const char* mnemonic);
InferResult infer_avx_gpr_from_xmm(const char* mnemonic);
// The opmask two-register forms (KMOVQ, KNOTQ, KORTEST): `operands` (e.g. "k1, rax") with rd's
// index `rdIdx` and rs1's `rs1Idx` (a no-def op's first and second), VEX.W `w1`.
InferResult infer_kmov_rr(const char* mnemonic, const char* operands, int rdIdx, int rs1Idx, bool w1);
// The mask shifts `<mn> k1, k2, imm8` (KSHIFTRQ / KSHIFTLQ).
InferResult infer_kmask_rri(const char* mnemonic);
// The mask logic `<mn> k1, k2, k3` (KANDQ / KANDNQ / KORQ / KXORQ).
InferResult infer_kmask_3op(const char* mnemonic);
// VEX scalar converts: `<mn> xmm1, xmm3, rax|eax` (int -> fp) and `<mn> rax|eax, xmm1`
// (fp -> int); `r64` picks the GPR width and the VEX.W it must carry.
InferResult infer_avx_cvt_to_fp(const char* mnemonic, bool r64);
InferResult infer_avx_cvt_from_fp(const char* mnemonic, bool r64);
InferResult infer_avx_cvt_from_fp_mem(const char* mnemonic);   // `<mn> r64, [mem]`
// AVX 3-op RR with imm8: probes `<mn> W1, W3, R0, 0`, W at register width `width` and the rm
// operand R at `rmWidth` -- "ymm"/"ymm" for VSHUFPS (AVX_3OP_RRI), "xmm"/"xmm" for the scalar
// VCMPSD / VCMPSS (AVX_SCALAR_3OP_RRI), which FASM accepts only on xmm, "ymm"/"xmm" for
// VINSERTF128 (AVX_INSERT_RRI).
InferResult infer_avx_3op_rri(const char* mnemonic, const char* width, const char* rmWidth);
// AVX extract: probes `<mn> <operands>` -- `xmm0, ymm1, 0` for VEXTRACTF128 and VCVTPS2PH,
// `rax, xmm1, 0` for VPEXTRQ -- source in ModR/M.reg, destination in rm.
InferResult infer_avx_extract_rri(const char* mnemonic, const char* operands);
// AVX 2-op RR at XMM (L=0) width : VCVTDQ2PS_XMM_RR
// and future scalar-XMM AVX ops. Same shape as infer_avx_2op_rr
// except the probe is `<mn> xmm1, xmm0` so FASM emits the VEX with
// L=0 instead of L=1.
InferResult infer_avx_2op_rr_xmm(const char* mnemonic);
// AVX 4-op register form via Is4 : VBLENDVPS / VBLENDVPD. Probes
// `<mn> ymm0, ymm1, ymm2, ymm3` -- FASM emits the 4th register
// in the trailing imm8's upper nibble (Is4 convention). Sets
// kMaskInImm4 so the emitter synthesizes imm8 from rs3.
InferResult infer_avx_blendv_rr(const char* mnemonic);
