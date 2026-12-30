#pragma once

// ============================================================================
// Parallel moves: the ordering of a run of copies that all read the values from
// before any of them executes. Shared by the register-level resolver
// (CopyEliminationSsa, copy_elim_ssa.cpp, which also breaks cycles without a free
// register) and by the exit from SSA of a target that keeps virtual registers
// (promoteFrameLocals, promote_locals.cpp).
//
// A REGISTER IS (INDEX, CLASS). After the vreg -> physreg rewrite GPRs and XMMs
// share the index space 0..15 (RAX and xmm0 are both 0), so every comparison
// takes the class too. Without it a GPR move and an XMM move read as one
// register: a false conflict, and a cycle break that redirects the XMM reader to
// the GPR scratch's index (a lost copy).
// ============================================================================

#include <transphorm/ir_instruction.h>

#include <cstdint>
#include <vector>


struct ParallelMove {
    VReg src;
    VReg dst;
    bool isXmm;
    bool emitted = false;
    // >= 0 once a memory cycle break redirected this move to read the saved value
    // from a spill slot; it then reads no register (`src` is NO_REG).
    int32_t reloadSlot = -1;
    // Set once a cycle break found `src` holding a constant its block defined before the group
    // (pmRematSource): the move re-emits that definition into `dst` and reads no register.
    // `rematOf` is the register it stands for, which the transfer check reads it as.
    bool remat = false;
    Instruction rematDef{};
    VReg rematOf = NO_REG;
};

// Whether `m`, not yet emitted, still reads register (`reg`, `isXmm`).
bool pmReads(const ParallelMove& m, VReg reg, bool isXmm);

// Whether emitting the moves IN ORDER would overwrite a register a later move
// reads -- the test for "this group needs resolving at all".
bool pmNeedsOrdering(const std::vector<ParallelMove>& moves);

// The first unemitted move whose destination no other unemitted move reads, or
// -1 when every remaining move is on a cycle.
int pmNextSafe(const std::vector<ParallelMove>& moves);

// After `m` is emitted with its old destination saved in `scratch`: every
// unemitted reader of that destination reads `scratch` instead.
void pmRedirectReaders(std::vector<ParallelMove>& moves, const ParallelMove& m, VReg scratch);
