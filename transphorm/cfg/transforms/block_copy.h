#pragma once

// ============================================================================
// Copying one block onto one incoming edge, with the SSA repair
// ============================================================================
//
// `copyBlockForPred(P, M)`: P stops entering M and enters a copy of M instead. The
// copy reads P's phi inputs through COPYs and re-defines every other value of M under
// the SAME name; the shared SSA updater (ssa_rename.h) then renames M's values and
// places phis where the two copies meet -- call splitting's shape, a value given a
// second def and repaired.
//
// Two clients, one operation:
//   JumpThread   copies a merge block for the predecessor that decides its branch.
//   LoopRotate   copies a loop's exiting header for its preheader (LLVM's rotateLoop):
//                the old header is then entered only from the latch and becomes the
//                loop's bottom test.

#include <transphorm/cfg/cfg.h>

class AnalysisManager;
class VRegMinter;
struct MentionIndex;

// A copy's size: its instructions other than phis, NOPs, jumps and -- under
// jump-thread-dup-free-copies -- the register copies and constant materializations
// LLVM IR does not have as instructions.
int copyCost(const BasicBlock& bb);

// The price, itemized under `tag`, for a decline trace.
void traceCopyCost(const CFGBlock* b, const char* tag);

// blockCopyDecline's size reason, compared by identity: a trace itemizes the price then.
extern const char* const kCopyOverSizeBound;

// May `M` be copied for its predecessor `P` at most `maxInstrs` (copyCost)? nullptr when
// it may, else why not: the copier refuses one of M's instructions, M branches to itself,
// P ends in a switch, or a phi of M has no value on P's edge.
const char* blockCopyDecline(CFGBlock* P, CFGBlock* M, int maxInstrs);

// Copy `M` for `P` (see above); the copy's label is M's plus `suffix`. Traces under `tag`.
// Leaves Loop and Dominance current and instruction-keyed analyses invalidated; `mentions`
// is kept covering the function.
void copyBlockForPred(CFG& cfg, AnalysisManager& am, MentionIndex& mentions, VRegMinter& minter,
                      CFGBlock* P, CFGBlock* M, const char* suffix, const char* tag);
