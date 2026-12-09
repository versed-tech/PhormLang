#pragma once

// ============================================================================
// Frame Slot -- symbolic stack-object handle
// ============================================================================
//
// A FrameSlotId is an abstract handle for a stack-resident object whose
// concrete byte offset isn't yet known. cc_lowering, IRGen, BeladySpill,
// and RegAlloc emit loads/stores referencing slot IDs; the FrameFinalize
// pass (last CFG transform before lowering) walks the IR replacing each
// slot reference with concrete `[RBP+disp]` or `[RSP+disp]` addressing
// once the callee-save count, spill area, and outgoing-arg size are
// fully known.
//
// This separation is what production compilers (LLVM, GCC, MSVC, V8,
// Cranelift) do.
//
// Encoding: 32-bit ID with a 4-bit kind tag in the high nibble and a
// 28-bit index in the low bits. The all-zero ID is reserved as the
// "invalid" sentinel (no slot kind starts at 0 — we shift indices by
// +1 before packing).
//
// Instructions referencing a slot hold it as their OpndSlot operand
// (ir_instruction.h), with a byte offset within it. The base reg in the relevant operand
// position (rs1 for loads, rd for stores, rs2 for ARITH_RM) is NO_REG
// pre-FrameFinalize; FrameFinalize substitutes RBP or RSP as
// appropriate.

#include <inphorm/vreg.h>   // kMaxVecBytes

#include <cstdint>

enum class FrameSlotKind : uint32_t {
    Invalid       = 0,
    StackParam    = 1,  // nth stack-passed param; resolves to RBP+positive
    Local         = 2,  // IRGen-allocated stack local
    Spill         = 3,  // RegAlloc-allocated spill slot
    // 4 is a reserved gap that keeps the ParamHome/OutgoingArg/Shadow
    // encodings stable. XMM callee-saves are not slot-form: like GPR CSRs
    // they're carried in `frameBuilder.xmmCsr` (reg, RBP-offset) pairs that
    // `registerJitFunc` reads directly, at concrete offsets.
    ParamHome     = 5,  // BeladySpill-allocated home for a spilled reg-passed param
    OutgoingArg   = 6,  // nth overflow arg at a call site; RSP-relative
    Shadow        = 7,  // Win64 caller-allocated shadow space (rare)
    VecSpill      = 8,  // vecSpillSlotBytes spill slot for a vector value, below the Spill area
    // 9..15 reserved for future kinds (4-bit tag space).
};
// The highest kind in use, for a range check over the tag space.
constexpr FrameSlotKind kLastFrameSlotKind = FrameSlotKind::VecSpill;

// A VecSpill slot's size and stride in a function whose widest vector value is `vectorBytes`
// (Function::vectorBytes): 64 where it holds a zmm value, else 32 (a narrower value uses the
// low bytes), so a function without one keeps the frame it had before 64-byte vectors.
constexpr int32_t vecSpillSlotBytes(uint8_t vectorBytes) {
    return vectorBytes > 32 ? static_cast<int32_t>(kMaxVecBytes) : 32;
}

// FrameSlotId — opaque packed (kind, index) handle.
//
// Wire format (`raw`):
//   bits 31..28:  kind (FrameSlotKind)
//   bits 27..0:   1 + index   (zero means "invalid slot")
//
// Construction goes through `makeFrameSlot(kind, index)`; decoding
// through `frameSlotKind` / `frameSlotIndex`. The +1 shift ensures
// FrameSlotId{0} is always the invalid sentinel — useful for
// initialise-to-zero idioms.
struct FrameSlotId {
    uint32_t raw = 0;

    constexpr bool valid() const { return raw != 0; }
    constexpr bool operator==(FrameSlotId rhs) const { return raw == rhs.raw; }
    constexpr bool operator!=(FrameSlotId rhs) const { return raw != rhs.raw; }
};

inline FrameSlotId makeFrameSlot(FrameSlotKind kind, uint32_t index) {
    // index <= 0x0FFFFFFE so (index + 1) fits in 28 bits.
    constexpr uint32_t MAX_INDEX = (1u << 28) - 2;
    (void)MAX_INDEX;  // bounds-check at the assignment sites; helper stays cheap
    return FrameSlotId{(static_cast<uint32_t>(kind) << 28) | (index + 1u)};
}

inline FrameSlotKind frameSlotKind(FrameSlotId id) {
    return static_cast<FrameSlotKind>(id.raw >> 28);
}

inline uint32_t frameSlotIndex(FrameSlotId id) {
    // The low 28 bits hold `index + 1`; subtract back. Caller checks
    // valid() first if the all-zero sentinel matters.
    return (id.raw & 0x0FFFFFFFu) - 1u;
}

// A `Local` id is a BYTE ADDRESS, not an object number: FrameFinalize resolves index
// N to `[RBP - N]`, so two ids two apart name two adjacent bytes, often of one object.
// Every other kind is an object number. So two Locals compare in the RBP-relative byte
// coordinate, and any other pair of slots compares by id.
inline bool isLocalFrameSlot(FrameSlotId id) {
    return id.valid() && frameSlotKind(id) == FrameSlotKind::Local;
}

// The RBP-relative byte a Local id names -- the coordinate two Locals compare in.
inline int64_t localFrameSlotByte(FrameSlotId id) {
    return -static_cast<int64_t>(frameSlotIndex(id));
}

inline const char* frameSlotKindName(FrameSlotKind k) {
    switch (k) {
        case FrameSlotKind::Invalid:     return "Invalid";
        case FrameSlotKind::StackParam:  return "StackParam";
        case FrameSlotKind::Local:       return "Local";
        case FrameSlotKind::Spill:       return "Spill";
        case FrameSlotKind::ParamHome:   return "ParamHome";
        case FrameSlotKind::OutgoingArg: return "OutgoingArg";
        case FrameSlotKind::Shadow:      return "Shadow";
        case FrameSlotKind::VecSpill:    return "VecSpill";
    }
    return "?";
}
