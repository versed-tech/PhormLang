#pragma once

// What SSA if-conversion can hoist out of a diamond's arm, shared so a pass that must
// leave if-convertible diamonds alone (the rejoin unroller: unrolling a would-be select
// as branches loses the cmov) asks the same question if-conversion answers.

#include <transphorm/cfg/cfg.h>

#include <cstddef>

// True iff `blk`'s non-terminator instructions are all hoistable AND the block ends with
// an unconditional JMP. `nonJmp` receives the count of hoistable ops. `cfg` bounds a load
// from a global (its context's global segments).
bool ssaArmIsHoistable(const CFG& cfg, const CFGBlock& blk, size_t& nonJmp);

// How many phis open `merge`.
size_t ssaLeadingPhiCount(const CFGBlock& merge);

// Why if-conversion keeps the branch into `merge`, or null when the merge's phis allow
// selects: one leading phi, or (ifconv-multi-phi) two at a two-predecessor merge,
// each becoming its own select. A phi left unconverted would read the arm-local values
// the conversion deletes, so it is all of them or none.
const char* ssaMergeSelectRefusal(const CFGBlock& merge);
