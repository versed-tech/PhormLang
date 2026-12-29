// ============================================================================
// Frame Slot -- Instruction factory definitions
// ============================================================================
//
// Out-of-line definitions for the `Instr::*_slot` factory functions
// declared in `ir_instruction.h`. These produce loads/stores/LEA that
// reference an abstract FrameSlotId rather than a concrete
// `[base+disp]`; the FrameFinalize pass resolves them to concrete
// addressing once the per-kind offset tables are known.
//
// See `transphorm/frame_slot.h` for the FrameSlotId encoding.

#include <transphorm/frame_slot.h>

#include <inphorm/vreg.h>

#include <transphorm/ir_instruction.h>

#include <stdexcept>
#include <string>

namespace Instr {

// VEX at 16 and 32 (size 16 selects VEX.128), EVEX at 64, so vector code never issues a
// legacy-SSE move -- one executed while a ymm upper half is dirty pays the SSE/AVX
// transition.
Op vecMoveOp(uint8_t bytes, bool load) {
    if (isVecWidth(bytes)) return load ? Op::VMOVDQU_RM : Op::VMOVDQU_MR;
    throw std::runtime_error("vector slot move of " + std::to_string(bytes)
                             + " bytes; a vector is 16, 32 or 64");
}

Instruction vec_rm_slot(VReg xd, FrameSlotId slot, uint8_t bytes) {
    Instruction i{vecMoveOp(bytes, /*load=*/true)};
    i.rd = xd;
    i.rs1 = NO_REG;
    i.size = bytes;
    i.setOperand(OpndSlot{slot});
    return i;
}

Instruction vec_mr_slot(FrameSlotId slot, VReg xs, uint8_t bytes) {
    Instruction i{vecMoveOp(bytes, /*load=*/false)};
    i.rd = NO_REG;
    i.rs1 = xs;
    i.size = bytes;
    i.setOperand(OpndSlot{slot});
    return i;
}

Instruction load_rm_slot(VReg rd, FrameSlotId slot, uint8_t size, bool isSigned) {
    // Same plain-vs-extend split as Instr::load_rm : a sub-quad slot load
    // that must extend to 64 bits emits MOVX_RM ; dword-unsigned / qword
    // are the plain MOV_RM.
    bool needExtend = (size == 1) || (size == 2) || (size == 4 && isSigned);
    Instruction i{needExtend ? Op::MOVX_RM : Op::MOV_RM};
    i.rd = rd;
    i.rs1 = NO_REG;
    i.setOperand(OpndSlot{slot});
    i.size = size;
    if (isSigned) i.setFlag(FLAG_SIGNED);
    return i;
}

// Store `src` at `byteOffset` bytes INTO the slot, with no base register.
//
// The base-register-free form is required: a multi-eightbyte home has to be
// filled from the arrival registers before anything defines a pointer to it:
// emitting `lea base, [home]` first and storing through it lets the allocator
// colour `base` into one of those very arrival registers, and the LEA then
// destroys the argument it was about to store. With no base there is nothing
// to clobber.
Instruction mov_mr_slot_at(FrameSlotId slot, VReg src, uint8_t size,
                           int32_t byteOffset) {
    Instruction i = mov_mr_slot(slot, src, size);
    i.setOperand(OpndSlot{slot, byteOffset});   // FrameFinalize folds the offset into the resolved disp
    return i;
}

// Load from `byteOffset` bytes INTO the slot, with no base register -- the exact
// mirror of `mov_mr_slot_at` above.
//
// LICM's store promotion needs BOTH halves: it preloads a location once before the
// loop and writes it back at the exits. For a FIELD of a stack object -- an
// iterator's `node` at +0, `depth` at +336 -- without this load form promotion
// declines every slot-form candidate.
//
// Synthesising a base with `lea` instead is what that decline protects against, for
// the reason `mov_mr_slot_at` gives: the allocator may colour the base into a
// register the access is about to read. Passing `NO_REG` through the BASED builders
// does not work either: it produces a RIP-relative load of the wrong address.
Instruction load_rm_slot_at(VReg rd, FrameSlotId slot, uint8_t size, bool isSigned,
                            int32_t byteOffset) {
    Instruction i = load_rm_slot(rd, slot, size, isSigned);
    i.setOperand(OpndSlot{slot, byteOffset});   // FrameFinalize folds the offset into the resolved disp
    return i;
}

Instruction mov_mr_slot(FrameSlotId slot, VReg src, uint8_t size) {
    Instruction i{Op::MOV_MR};
    i.rd = NO_REG;
    i.rs1 = src;
    i.setOperand(OpndSlot{slot});
    i.size = size;
    return i;
}

Instruction lea_r_slot(VReg rd, FrameSlotId slot) {
    Instruction i{Op::LEA_R};
    i.rd = rd;
    i.rs1 = NO_REG;
    i.setOperand(OpndSlot{slot});
    return i;
}

Instruction movsd_rm_slot(VReg xd, FrameSlotId slot) {
    Instruction i{Op::MOVSD_RM};
    i.rd = xd;
    i.rs1 = NO_REG;
    i.setOperand(OpndSlot{slot});
    return i;
}

Instruction movss_rm_slot(VReg xd, FrameSlotId slot) {
    Instruction i{Op::MOVSS_RM};
    i.rd = xd;
    i.rs1 = NO_REG;
    i.setOperand(OpndSlot{slot});
    i.size = 4;   // the bytes it touches, as Instr::movss_rm
    return i;
}

Instruction movsd_mr_slot(FrameSlotId slot, VReg xs) {
    Instruction i{Op::MOVSD_MR};
    i.rd = NO_REG;
    i.rs1 = xs;
    i.setOperand(OpndSlot{slot});
    return i;
}

Instruction movss_mr_slot(FrameSlotId slot, VReg xs) {
    Instruction i{Op::MOVSS_MR};
    i.rd = NO_REG;
    i.rs1 = xs;
    i.setOperand(OpndSlot{slot});
    i.size = 4;
    return i;
}

Instruction kmovq_rm_slot(VReg kd, FrameSlotId slot) {
    Instruction i{Op::KMOVQ_KM};
    i.rd = kd;
    i.rs1 = NO_REG;
    i.setOperand(OpndSlot{slot});
    return i;
}

Instruction kmovq_mr_slot(FrameSlotId slot, VReg ks) {
    Instruction i{Op::KMOVQ_MK};
    i.rd = NO_REG;
    i.rs1 = ks;
    i.setOperand(OpndSlot{slot});
    return i;
}

// A double (`bytes` 8) or a float (4) at `byteOffset` bytes INTO the slot, with no base
// register: the FP halves of `load_rm_slot_at` / `mov_mr_slot_at`, for the same reason.
// LICM promotes an FP field of a stack object -- a lane of a `double<16>` accumulator --
// through them, and without them declined every one.
Instruction fp_rm_slot_at(VReg xd, FrameSlotId slot, uint8_t bytes, int32_t byteOffset) {
    if (bytes != 8 && bytes != 4)
        throw std::logic_error("fp_rm_slot_at: an FP scalar is 4 or 8 bytes, not " + std::to_string(bytes));
    Instruction i = bytes == 8 ? movsd_rm_slot(xd, slot) : movss_rm_slot(xd, slot);
    i.setOperand(OpndSlot{slot, byteOffset});
    return i;
}

Instruction fp_mr_slot_at(FrameSlotId slot, VReg xs, uint8_t bytes, int32_t byteOffset) {
    if (bytes != 8 && bytes != 4)
        throw std::logic_error("fp_mr_slot_at: an FP scalar is 4 or 8 bytes, not " + std::to_string(bytes));
    Instruction i = bytes == 8 ? movsd_mr_slot(slot, xs) : movss_mr_slot(slot, xs);
    i.setOperand(OpndSlot{slot, byteOffset});
    return i;
}

Instruction movaps_rm_slot(VReg xd, FrameSlotId slot) {
    Instruction i{Op::MOVAPS_RM};
    i.rd = xd;
    i.rs1 = NO_REG;
    i.setOperand(OpndSlot{slot});
    return i;
}

Instruction movaps_mr_slot(FrameSlotId slot, VReg xs) {
    Instruction i{Op::MOVAPS_MR};
    i.rd = NO_REG;
    i.rs1 = xs;
    i.setOperand(OpndSlot{slot});
    return i;
}

} // namespace Instr
