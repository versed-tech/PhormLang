#pragma once

// ============================================================================
// EncoderInstruction -- minimal instruction view the encoder consumes
// ============================================================================
//
// The encoder dispatcher (`encode_dispatch.cpp`), the row emitter
// (`encode_row.cpp`), and the synth helpers (`emit_synth` / `emit_instr`)
// all need just a handful of fields to lay down bytes : the opcode, the
// register operand IDs, the immediate, the displacement, the operand
// size, the SIB scale, a flag bitset (FLAG_SIGNED governs sized-load
// extension; FLAG_PROLOGUE_SAVE labels callee-save stores ; etc.), and
// the variadic-call XMM-mirror mask the marshal stub reads.
//
// Splitting this out of `transphorm/ir_instruction.h` is the layering
// boundary: inphorm.lib stays a self-contained x86-64 emitter library
// that any consumer (Phorm's compiler, another JIT, a binary patcher,
// prephorm's self-check) can link against without dragging in
// compiler-side concepts (`CallableInfo`, `BasicBlock*`, `ISymbol`,
// drop elaboration, the SSA pipeline). The compiler's `Instruction` shares
// only `InstrCore` (below) with this struct and is NOT convertible to it by
// upcast: it reaches the encoder through transphorm's `toEncoder`.
//
// What does NOT belong here :
//   - `callTarget` / `callArgs` / `callArgTypes` / `funcName` / etc.
//   - `targetBlock` (jump destinations for compiler IR ; it rides on
//     transphorm's Instruction because it is compiler-only pointer state)
//   - source-location, allocScopeId, returnPoint, the rest
//   These live on transphorm's `Instruction` proper.
//
// What DOES ride in the existing operand slots :
//   - `#asm` label references. A jump instruction targeting an
//     internal `#asm`-block label carries the block-local label index
//     (uint32_t widened to int64_t) in `imm` -- the same slot the
//     encoder ignores for JMP_REL32 / JCC_REL32 rows (where target
//     resolution is a caller-side MachBuffer::use() concern). Label
//     DEFINITIONS ride as the pseudo-op
//     `Op::ASM_LABEL_DEF` with its block-local index in `imm` ; the
//     encoder skips it (zero-byte emit) and the ASM_BLOCK loop calls
//     `MachBuffer::bind()` on it. This matches LLVM MC / AsmJit / GAS
//     -- labels are operands, not parallel side-channels.

#include <inphorm/ir_ops.h>
#include <inphorm/vreg.h>   // VReg, NO_REG

#include <cstddef>   // offsetof: the layout asserts
#include <cstdint>

// _BitScanReverse64 / _BitScanForward64 / __popcnt64 for the bit-count helpers
// below. GCC and clang use their __builtin_ forms and need no header.
#if defined(_MSC_VER)
#  include <intrin.h>
#endif

// 32-bit flag bitset. Layout is the encoder-relevant subset of transphorm's
// InstrFlags ; encoder code reads only the bits it understands
// (FLAG_SIGNED governs sized-load extension, FLAG_LOCK emits the LOCK
// prefix). Compiler-only flags (FLAG_TAIL_CALL, FLAG_PARALLEL_COPY,
// FLAG_PM_LAST, FLAG_PROLOGUE_SAVE, ...) ride along in the same field but
// are invisible to the encoder. Widen this type when the compiler-side
// enum runs out of bits; transphorm's flagBitsAreDistinct lists the map.
using InstrFlagBits = uint32_t;

// FLAG_SIGNED is the one flag the encoder consumes directly :
// predicate_matches reads it to pick the sign-extending vs zero-
// extending sized-load row (MOVSX/MOVSXD vs MOV/MOVZX). All other
// flag bits in the bitset are compiler-side concepts (FLAG_RESULT_FP,
// FLAG_TAIL_CALL, FLAG_PARALLEL_COPY, FLAG_PROLOGUE_SAVE, …) defined
// in transphorm/ir_instruction.h. The two sides share the
// `flags` field by ALLOCATING NON-OVERLAPPING BITS -- bit 7 here
// must agree with FLAG_SIGNED's value in the transphorm InstrFlags
// enum (see the comment there).
constexpr InstrFlagBits FLAG_SIGNED = 1 << 7;

// FLAG_LOCK is the SECOND flag the encoder consumes directly : encode_row
// emits the 0xF0 LOCK prefix ahead of everything else when it is set.
//
// A prefix BIT rather than distinct LOCK_* Ops. Locking is a one-bit
// property of an instruction, not a different instruction: `lock add
// [m], r` and `add [m], r` share an opcode, a shape, an operand layout
// and an interpreter handler. Doubling the row count to encode one bit
// would also force every consumer to know both spellings of each op.
//
// Bit 19 : past the highest transphorm InstrFlags bit (18), which shares
// this field. Same non-overlapping-allocation contract as FLAG_SIGNED --
// keep the two definitions in agreement.
constexpr InstrFlagBits FLAG_LOCK = 1u << 19;

// FLAG_SETCC_BYTE is the THIRD flag the encoder consumes directly : on a SETcc, the
// destination register is already zero where the condition is computed, so the
// instruction is the bare `setcc r8` and the widening MOVZX is not emitted (nor counted
// by the size predictor). Set only by the emit prelude, which places the `xor r, r`
// ahead of the instruction that sets the flags (emit_cursor_indep_rewrites.cpp, A.4);
// the canonical IR never carries it, so a SETcc there always defines its whole register.
// Bit 20, free on the transphorm side; the same non-overlapping contract as the two above.
constexpr InstrFlagBits FLAG_SETCC_BYTE = 1u << 20;

// InstrCore::evexBits. kEvexZeroing: the lanes a write mask clears are zeroed (EVEX.z, `{z}`),
// not merged from the pass-through. Embedded broadcast (EVEX.b) is the next bit, when built.
constexpr uint8_t kEvexZeroing = 1;

// The fields every instruction has, whatever layer it lives in: the opcode, the
// register operands, flags, width, immediate. Shared by the encoder's instruction
// (below) and the compiler's (transphorm Instruction), which differ in how they hold an
// ADDRESS: here a resolved byte displacement, there a typed operand. An API that only
// reads registers takes this; an API that emits bytes takes EncoderInstruction, so a
// compiler instruction reaches the encoder only through its explicit conversion.
struct InstrCore {
    Op       op  = Op::UNINIT;      // opcode (default sentinel ; never executes)

    // The compiler Instruction's tags for the two unions it adds to these fields: which
    // operand it holds, and which detail (transphorm/ir_instruction.h). They live here because
    // these are the only bytes of the core that would otherwise be padding; the encoder never
    // reads them.
    uint8_t  operandKind = 0;
    uint8_t  detailKind  = 0;

    // Register operands (NO_REG = unused), each carrying its register file (vreg.h).
    VReg     rd  = NO_REG;
    VReg     rs1 = NO_REG;
    VReg     rs2 = NO_REG;
    VReg     rs3 = NO_REG;          // 3-source ops (indexed ARITH_RM, future FMA)
    // The AVX-512 write mask: a MASK register (k1..k7), NO_REG when the
    // op is unmasked. A use. Only the lanes it sets are computed, loaded or stored; the others
    // are zeroed (kEvexZeroing) or keep rs1's lane (merge masking: rs1 is the pass-through, and
    // the emitter ties rd to it as a two-address op's).
    VReg     mask = NO_REG;

    InstrFlagBits flags = 0;        // bitset, see InstrFlags in transphorm
    uint8_t  size  = 8;             // operand size (1/2/4/8)
    uint8_t  evexBits = 0;          // the EVEX operand bits a masked op carries (kEvexZeroing)

    // Variadic-call XMM mirror mask. Bit i set = arg i is float/double
    // and gets mirrored into XMMi by the marshal stub. Set by CC
    // lowering ; encoder-side because the marshal stub reads it.
    uint16_t xmmArgMask = 0;

    int64_t  imm   = 0;             // ALU immediate (arith / cmp / mov)

    bool hasFlag(InstrFlagBits f) const { return (flags & f) != 0; }
    void setFlag(InstrFlagBits f) { flags |= f; }
    void clearFlag(InstrFlagBits f) { flags &= ~f; }
};

struct EncoderInstruction : public InstrCore {
    int8_t   scale = 0;             // SIB scale (1/2/4/8)

    // Segment override for THIS instruction's memory operand : 0 = none,
    // else the legacy prefix byte (0x64 = FS, 0x65 = GS).
    //
    // It cannot ride the encoder table's `row.prefix` slot, which is a
    // PER-ROW constant carrying an opcode's mandatory 0x66 / 0xF2 / 0xF3. A
    // segment override is a property of this instruction's addressing, not
    // of the opcode, so the same row must encode with and without it.
    //
    // Lives here beside `disp` / `scale` because that is where the rest of
    // the memory-operand state already is.
    uint8_t  segOverride = 0;

    // The memory operand is `[rip + disp32]`: base and index are NO_REG, and the
    // displacement is relative to the end of the instruction (a constant-pool entry,
    // a label). Distinct from a missing base WITHOUT this, which is the absolute
    // `[disp32]` form -- the two share "no base register" and nothing else.
    bool     ripRelative = false;

    // A relative branch whose displacement (written by MachBuffer::use) is one byte:
    // selects the short form. The caller's branch relaxation decides it.
    bool     rel8 = false;

    int32_t  disp  = 0;             // memory displacement, resolved to bytes
};

// THE LAYOUT EVERY OBJECT LINKED TOGETHER MUST AGREE ON. An object compiled against an older
// layout and never rebuilt (its MSBuild tracker record cut short: tools/check_tracking.bat)
// reads every field past the change at the wrong offset, and runs: on 2026-12-04 one wrote a
// flag into InstrCore::mask, which had taken flags' old place. So the layout is stated twice:
// as asserts, which fail the compile when a field moves, and as a string every object records.
// A change to these structs must update both; an object compiled before it then carries the
// old string, and the MSVC linker refuses to link it beside the new ones (LNK2038) instead of
// building an image that disagrees with itself. GCC's make dependencies record whole include
// lists, so the Linux build has no record to lose; it keeps the asserts.
static_assert(sizeof(InstrCore) == 40 && offsetof(InstrCore, operandKind) == 2 &&
                  offsetof(InstrCore, detailKind) == 3 &&
                  offsetof(InstrCore, rd) == 4 && offsetof(InstrCore, rs1) == 8 &&
                  offsetof(InstrCore, rs2) == 12 && offsetof(InstrCore, rs3) == 16 &&
                  offsetof(InstrCore, mask) == 20 && offsetof(InstrCore, flags) == 24 &&
                  offsetof(InstrCore, size) == 28 && offsetof(InstrCore, evexBits) == 29 &&
                  offsetof(InstrCore, xmmArgMask) == 30 && offsetof(InstrCore, imm) == 32,
              "InstrCore's layout changed: update these offsets AND its detect_mismatch string below");
static_assert(sizeof(EncoderInstruction) == 48,
              "EncoderInstruction's layout changed: update its size AND its detect_mismatch string below");
#if defined(_MSC_VER)
#pragma detect_mismatch("phorm_layout_InstrCore", "40: op0 operandKind2 detailKind3 rd4 rs1_8 rs2_12 rs3_16 mask20 flags24 size28 evexBits29 xmmArgMask30 imm32")
#pragma detect_mismatch("phorm_layout_EncoderInstruction", "48: InstrCore scale segOverride ripRelative rel8 disp")
#endif

// ============================================================================
// Operand-width narrowing -- the ONE place a value is reduced to `size` bytes
// ============================================================================
//
// A GPR is modelled as one canonical int64 whose upper bytes agree with the low
// `size`, so anything producing a narrow value has to re-establish that: an
// unsigned result zero-extends, a signed one sign-extends. The interpreter's
// `canonicalizeNarrowWidth` and sized-load / sized-mask arms, const_prop's shift
// folds and scev's bit-width extend may not disagree without producing a
// fold-vs-runtime divergence, so the arithmetic lives in one place.
//
// Lives HERE, beside `size` and FLAG_SIGNED, because those are what it is about
// and this header is the common ancestor of the encoder, the interpreter and the
// CFG passes.
//
// `size == 0` means "full register" throughout this codebase, so it is a no-op,
// as is any size >= 8.
inline int64_t narrowUnsigned(int64_t v, uint8_t size) {
    if (size == 0 || size >= 8) return v;
    return static_cast<int64_t>(static_cast<uint64_t>(v) &
                                (~0ULL >> (64 - size * 8)));
}

inline int64_t narrowSigned(int64_t v, uint8_t size) {
    if (size == 0 || size >= 8) return v;
    const int shift = 64 - size * 8;
    return (v << shift) >> shift;
}

inline int64_t narrowToWidth(int64_t v, uint8_t size, bool isSigned) {
    return isSigned ? narrowSigned(v, size) : narrowUnsigned(v, size);
}

// Does a signed value FIT in `size` bytes? This is the question x86 `(i)div` asks
// of its QUOTIENT before producing one -- it raises #DE instead when the answer is
// no, which is what makes `INT32_MIN / -1` a trap at size 4 and `INT64_MIN / -1`
// one at size 8.
inline bool fitsSigned(int64_t v, uint8_t size) {
    if (size == 0 || size >= 8) return true;
    return narrowSigned(v, size) == v;
}

// ---------------------------------------------------------------------------
// Bit-count semantics: LZCNT / TZCNT / POPCNT, one definition each
// ---------------------------------------------------------------------------
//
// Here for the reason the width helpers above are here, and with the same hazard:
// a CONSTANT FOLD that answers "what does LZCNT do" differently from the runtime
// is a fold-vs-runtime divergence. One each, used by both the runtime arm and the
// fold.
//
// THE ZERO CASE matters most. BMI1 defines LZCNT(0) == TZCNT(0) == the operand
// width (64 here), where the older BSR/BSF leave the destination UNDEFINED for a
// zero source. `bits.phorm`'s `ilog2` is `63 ^ LZCNT(x)`, so ilog2(0) is
// 63 ^ 64 == 127; a fold that "corrected" it would make constant-argument calls
// disagree with runtime ones.
inline int64_t lzcnt64(uint64_t v) {
    if (v == 0) return 64;
#if defined(_MSC_VER)
    unsigned long idx;
    _BitScanReverse64(&idx, v);
    return static_cast<int64_t>(63 - static_cast<int>(idx));
#else
    return static_cast<int64_t>(__builtin_clzll(v));
#endif
}

inline int64_t tzcnt64(uint64_t v) {
    if (v == 0) return 64;
#if defined(_MSC_VER)
    unsigned long idx;
    _BitScanForward64(&idx, v);
    return static_cast<int64_t>(idx);
#else
    return static_cast<int64_t>(__builtin_ctzll(v));
#endif
}

inline int64_t popcnt64(uint64_t v) {
#if defined(_MSC_VER)
    return static_cast<int64_t>(__popcnt64(v));
#else
    return static_cast<int64_t>(__builtin_popcountll(v));
#endif
}
