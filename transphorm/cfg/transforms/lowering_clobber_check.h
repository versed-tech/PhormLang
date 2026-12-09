#pragma once

#include <inphorm/phys_reg_set.h>

#include <string>

struct Instruction;
struct LowerCtx;

// The code a runtime op's lowering produced (LowerCtx's record of it), checked as the
// lowering is done.
//
// Clobber masks (ipa-clobber) are computed from the IR before emitLowerRuntimeOps runs, so
// they count a runtime op by what the op declares it writes (InstrAccess::writtenPhysRegs;
// for a CALL, what its caller's allocator assumed: InstrAccess::callClobbers*Reg). Its
// lowering may use other registers as scratch only if it gives them back: every other
// register must hold, at every exit of the lowering's code, the value it held on entry.

// Marks every instruction of the lowering FLAG_LOWERED (the emitter's clobber audit leaves
// them to checkLoweringClobbers, which can see a register restored).
void markLowered(LowerCtx& ctx);

// What a lowering leaves changed beyond what its op declares.
struct LoweringClobbers {
    PhysRegSet changed{};         // registers not holding their entry value at some exit
    bool ymmUppersLost = false;   // a VZEROUPPER (or a call) the op does not declare
    std::string stackLost;        // why the stack does not balance, empty if it does
    bool clean() const { return changed.empty() && !ymmUppersLost && stackLost.empty(); }
};

// The verdict on the lowering of `op` (a copy of the op, taken before lowering). A symbolic
// walk over the lowering's own code: a register holds an XOR of entry values and a constant,
// a known call target, or an unknown value; push / pop and `[rsp + disp]` go through a
// symbolic stack; a fixpoint over the lowering's blocks.
LoweringClobbers analyzeLoweringClobbers(const LowerCtx& ctx, const Instruction& op);

// Under PHORM_VERIFY: records an `emit-lower` `lowering-clobber` finding for a lowering whose
// analyzeLoweringClobbers is not clean.
void checkLoweringClobbers(const LowerCtx& ctx, const Instruction& op);
