#pragma once

// ============================================================================
// inphorm/vreg.h -- a register operand: its number and its type
// ============================================================================
//
// A VReg is 32 bits of bit fields: the register's
// number and its type (register file, natural width, signedness), the type set
// once where the register is minted. Identity is the NUMBER alone: `==`, `<`
// and std::hash read num(), never the type fields, so a register's type is a
// property of its number that the verifier checks, not part of what it is.
// Physical operands keep type fields after allocation, and two operands naming
// one physical register at two widths are the same register.
//
// There is no implicit conversion to or from an integer, on purpose: every
// place that indexed a table by a register or built one from a number has to
// say so (num() / VRegId / Function::vregOf / VReg::phys), so none can be
// missed when the numbering changes.
//
// The bit-field layout is the compiler's choice. Nothing may depend on it:
// a VReg crosses a byte boundary (module IR, the serializers) only through
// vregPack / vregUnpack.

#include <cstddef>
#include <cstdint>
#include <functional>   // std::hash

// The register file a register belongs to. Invalid is NO_REG's, and no real
// register has it.
enum class RegCls : uint32_t { Gpr = 0, Vec = 1, Mask = 2, Invalid = 3 };

// A register NUMBER, for the dense analyses (liveness rows, union-find, per-id
// tables) that hold registers as indices and never need their type. The way back
// to an operand is Function::vregOf for a virtual register, VReg::phys for a
// physical one.
struct VRegId {
    uint32_t n = 0;
};

constexpr uint32_t kVRegIdBits = 26;
constexpr uint32_t kVRegIdMask = (1u << kVRegIdBits) - 1;   // NO_REG's id: all ones

struct VReg {
    uint32_t id       : 26 = 0;            // the number; all ones is NO_REG
    RegCls   cls      : 2  = RegCls::Gpr;
    uint32_t widthLog : 3  = 0;            // 0 unknown, else bytes = 1 << (widthLog - 1)
    uint32_t isSigned : 1  = 0;            // upper bits hold a sign extension

    constexpr VReg() = default;            // register number 0, as `VReg{}` always was
    // No VReg from an integer, by any spelling: without this, C++20's parenthesized
    // aggregate initialization accepts `static_cast<VReg>(n)` and `(VReg)-1`
    // silently. A number becomes a register through a Function's mint, phys* or
    // Function::vregOf only.
    template <typename T> VReg(T) = delete;

    // The register's 32-bit number as it was before the struct: the 26-bit id
    // SIGN-EXTENDED, so NO_REG reads 0xFFFFFFFF and the other negative sentinels
    // code built with `static_cast<VReg>(-k)` (the allocator's -2 / -3) read
    // exactly as before. Every former integer use reads this, not `id`: code
    // stores a register as `int` and tests `< 0`, and relies on NO_REG + 1
    // wrapping to 0. Inline: read on every comparison.
    constexpr uint32_t num() const {
        return static_cast<uint32_t>(static_cast<int32_t>(id << (32 - kVRegIdBits)) >> (32 - kVRegIdBits));
    }

    constexpr VRegId vid() const { return VRegId{num()}; }

    // A physical register of file `c` with register number `n` (physGpr / physVec / physByNumber
    // supply the number from a hardware index), width unknown.
    static constexpr VReg phys(RegCls c, uint32_t n);

    // A marker no register has, for a register-valued slot that must say "conflict" or
    // "clobbered": a negative number below -1 (NO_REG is -1), e.g. the allocator's -2 / -3.
    // Its num() is `n` sign-extended, as such sentinels always read.
    static constexpr VReg sentinel(int32_t n);

    // A virtual register: number `n` (kFirstVirtualNum or above) of file `c`, `bytes` wide
    // (0 = unknown), its upper bits a sign extension when isSigned. Only a Function's mint
    // builds one; everything else gets its registers from a mint or Function::vregOf.
    static constexpr VReg virt(uint32_t n, RegCls c, uint32_t bytes, bool isSigned);

    // The natural width in bytes, 0 when unknown.
    constexpr uint32_t bytes() const { return widthLog == 0 ? 0u : 1u << (widthLog - 1); }
};
static_assert(sizeof(VReg) == 4, "VReg must stay 32 bits: every field is uint32_t-typed");
// The field layout every object must agree on (inphorm/encoder_instruction.h: why). Bit fields
// have no offsetof, so a change to them must change this string by hand.
#if defined(_MSC_VER)
#pragma detect_mismatch("phorm_layout_VReg", "id26 cls2 widthLog3 isSigned1")
#endif

// NO_REG: every field all ones. Its class, Invalid, is no register's.
constexpr VReg NO_REG = [] {
    VReg v;
    v.id = kVRegIdMask;
    v.cls = RegCls::Invalid;
    v.widthLog = 7;
    v.isSigned = 1;
    return v;
}();

// A number too large for the id field. Out of line: it throws.
[[noreturn]] void vregNumberOutOfRange(uint32_t n);

constexpr VReg VReg::phys(RegCls c, uint32_t n) {
    VReg v;
    v.id = n;
    v.cls = c;
    return v;
}

// A width no register has (not 0, 1, 2, 4, 8, 16, 32 or 64). Out of line: it throws.
[[noreturn]] void vregWidthInvalid(uint32_t bytes);

// The width field for `bytes`: 0 (unknown), else log2(bytes) + 1.
constexpr uint32_t vregWidthLog(uint32_t bytes) {
    switch (bytes) {
    case 0:  return 0;
    case 1:  return 1;
    case 2:  return 2;
    case 4:  return 3;
    case 8:  return 4;
    case 16: return 5;
    case 32: return 6;
    case 64: return 7;
    default: vregWidthInvalid(bytes);
    }
}

// Vector widths. Every vector width test reads one of these, so
// a width the compiler does not build throws instead of falling through to "the other one".
//
// Whether `bytes` is a vector operation's width: 16 (an xmm), 32 (a ymm) or 64 (a zmm, EVEX).
constexpr bool isVecWidth(uint32_t bytes) { return bytes == 16 || bytes == 32 || bytes == 64; }
// A vector operation's width that is not one. Out of line: it throws.
[[noreturn]] void vecWidthInvalid(uint32_t bytes);
// `bytes`, a vector operation's width; anything else throws.
constexpr uint32_t vecWidth(uint32_t bytes) {
    if (!isVecWidth(bytes)) vecWidthInvalid(bytes);
    return bytes;
}
// Whether a value or a write `bytes` wide (any register width, 0 unknown) has bits above the
// low 128: what an ABI call does not preserve and VZEROUPPER clears.
constexpr bool widerThanXmm(uint32_t bytes) { return vregWidthLog(bytes) > vregWidthLog(16); }
// The widest vector the compiler builds (a zmm): the largest vector spill slot.
constexpr uint32_t kMaxVecBytes = 64;
// An xmm, which is also one 128-bit lane of a wider vector (AVX2's in-lane shuffles, the
// 128-bit extract / insert folds), a ymm, which is also half of a zmm, and a zmm.
constexpr uint8_t kXmmBytes = 16;
constexpr uint8_t kYmmBytes = 32;
constexpr uint8_t kZmmBytes = 64;

constexpr VReg VReg::sentinel(int32_t n) {
    if (n >= -1 || n < -(1 << (kVRegIdBits - 1))) vregNumberOutOfRange(static_cast<uint32_t>(n));
    VReg v;
    v.id = static_cast<uint32_t>(n) & kVRegIdMask;
    v.cls = RegCls::Invalid;
    return v;
}

// The register numbering: each file has its own numbers, so
// a number alone says what it names. GPRs 0..31 (16..31 for APX's), vector registers
// 32..63 (16..31 of them AVX-512's), mask registers 64..71, virtual registers from 128.
constexpr uint32_t kGprBase       = 0;
constexpr uint32_t kVecBase       = 32;
constexpr uint32_t kMaskBase      = 64;
constexpr uint32_t kFileSpan      = 32;    // numbers each file owns
constexpr uint32_t kFirstVirtualNum = 128;

// A file's first register number, and how many registers it has (k0..k7 for masks).
constexpr uint32_t regFileBase(RegCls c) {
    return c == RegCls::Gpr ? kGprBase : c == RegCls::Vec ? kVecBase : kMaskBase;
}
constexpr uint32_t regFileSize(RegCls c) {
    return c == RegCls::Mask ? 8u : kFileSpan;
}
// Whether register number `n` is one of file `c`'s.
constexpr bool inRegFile(RegCls c, uint32_t n) {
    return n >= regFileBase(c) && n < regFileBase(c) + regFileSize(c);
}

constexpr VReg VReg::virt(uint32_t n, RegCls c, uint32_t bytes, bool isSigned) {
    if (n < kFirstVirtualNum || n >= (1u << (kVRegIdBits - 1))) vregNumberOutOfRange(n);
    VReg v;
    v.id = n;
    v.cls = c;
    v.widthLog = vregWidthLog(bytes);
    v.isSigned = isSigned ? 1u : 0u;
    return v;
}

// A hardware index asked of something that is not a physical register. Out of line: it throws.
[[noreturn]] void vregNotPhysical(uint32_t n);

// The physical operands of each file from a hardware index (x64_regs.h's RAX..,
// XMM0..), and the hardware index an encoder writes for one.
constexpr VReg physGpr(int hw) { return VReg::phys(RegCls::Gpr, kGprBase + static_cast<uint32_t>(hw)); }
constexpr VReg physVec(int hw) { return VReg::phys(RegCls::Vec, kVecBase + static_cast<uint32_t>(hw)); }
constexpr VReg physMask(int hw) { return VReg::phys(RegCls::Mask, kMaskBase + static_cast<uint32_t>(hw)); }
constexpr uint8_t hwIndex(VReg reg) {
    const uint32_t n = reg.num();
    if (n >= kFirstVirtualNum) vregNotPhysical(n);
    return static_cast<uint8_t>(n % kFileSpan);
}

// The physical register a number below kFirstVirtualNum names, built in the file its
// range is (the numbering makes the file a function of the number). A dense analysis
// walking every register number turns a physical one back into a register with this;
// a virtual one goes through Function::vregOf / Function::regOf. Throws on a virtual
// number or on one in a file's unused range.
VReg physByNumber(uint32_t n);

// Whether a number names any register: a virtual number, or one inside a physical file's
// range. A walk over every index of a dense table skips the others (the numbering's holes).
constexpr bool isRegisterNumber(uint32_t n) {
    return n >= kFirstVirtualNum || inRegFile(RegCls::Gpr, n) || inRegFile(RegCls::Vec, n) ||
           inRegFile(RegCls::Mask, n);
}

// The register field the encoder's row predicates and size predictor read. Real code
// only ever has physical registers there (hwIndex); a LISTING of IR before allocation
// (renderInstr -> formatInstr) runs the same predicates over virtual registers, whose
// field has no meaning, and reads the number's low bits as the encoder always did.
constexpr uint8_t encIndex(VReg reg) {
    const uint32_t n = reg.num();
    return n < kFirstVirtualNum ? static_cast<uint8_t>(n % kFileSpan) : static_cast<uint8_t>(n);
}

constexpr bool operator==(VReg a, VReg b) { return a.num() == b.num(); }
constexpr bool operator<(VReg a, VReg b) { return a.num() < b.num(); }

constexpr bool operator==(VRegId a, VRegId b) { return a.n == b.n; }
constexpr bool operator<(VRegId a, VRegId b) { return a.n < b.n; }

// Exactly std::hash<uint32_t> of the number, so every VReg-keyed hash container
// iterates as it did when VReg was a uint32_t (MSVC's hash is FNV-1a, libstdc++'s
// the identity; returning the id itself would reorder them on Windows).
template <>
struct std::hash<VReg> {
    size_t operator()(VReg v) const noexcept { return std::hash<uint32_t>{}(v.num()); }
};
template <>
struct std::hash<VRegId> {
    size_t operator()(VRegId v) const noexcept { return std::hash<uint32_t>{}(v.n); }
};

// The wire form: four bytes, laid out by shifts (id low, then class, width,
// signedness), independent of the bit-field layout.
uint32_t vregPack(VReg v);
VReg vregUnpack(uint32_t bits);
