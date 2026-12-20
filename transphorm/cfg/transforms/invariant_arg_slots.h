#pragma once

// ============================================================================
// InvariantArgSlots -- the bytes of a stack-passed by-value aggregate parameter
// that nothing in the function writes
// ============================================================================
//
// A SysV MEMORY-class aggregate arrives in the caller's outgoing area as the callee's own
// copy (Function::stackAggParams). When no store, call or other write can reach a byte of
// it, a load of that byte reads the same value at every point of the body, so the load is
// a rematerialization ROOT: the spiller recomputes it at a use as it would reload a spill,
// with no store and no spill slot. LLVM rematerializes a load of an immutable fixed stack
// object the same way (isDereferenceableInvariantLoad); GCC's lra-remat takes a
// MEM_READONLY_P load.
//
// COMPUTED ONCE, on the pre-spill IR (argSlotForm), and KEYED BY SLOT AND BYTES, never by
// instruction or vreg. The spiller's reloads and the remat clones are new instructions
// reading the same bytes, and a fact derived again after them could no longer see which
// address each came from: Function::stackAggParams names the pre-spill vregs, which
// BeladyRename and the reloads do not update.

#include <transphorm/frame_slot.h>

#include <cstdint>
#include <vector>

struct Instruction;

struct InvariantArgSlots {
    // Bytes [lo, hi) of the object that some instruction writes.
    struct Written {
        int64_t lo;
        int64_t hi;
    };
    using WrittenVec = std::vector<Written>;

    struct Param {
        FrameSlotId slot;       // the object's first StackParam slot
        bool anyByte;           // its address left the function, or an unbounded write may
                                // reach it: no byte of it is invariant
        WrittenVec written;     // otherwise, the bytes exact writes touch
    };
    using ParamVec = std::vector<Param>;

    ParamVec params;
};

// Is `d` a load that reads only bytes `facts` proves unwritten: a slot-form load of a
// parameter's StackParam slot, unmasked, with a register result, overlapping no written
// range? Such a load is a remat root (remat.h).
bool isInvariantArgLoad(const InvariantArgSlots& facts, const Instruction& d);
