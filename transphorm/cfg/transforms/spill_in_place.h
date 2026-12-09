#pragma once

// ============================================================================
// spillVregInPlace -- incremental in-place SSA spill of a single vreg.
// ============================================================================
//
// Splits one vreg `v`'s live range to memory, in place, without
// rebuilding the pipeline:
//   - `SPILL v -> slot` immediately AFTER v's def (store-after-def),
//   - a fresh `RELOAD t_i <- slot` immediately BEFORE each using
//     instruction, with that instruction's read of v rewritten to t_i
//     (reload-at-use, dead right after the use).
//
// Result: v is live only def→store (~1 program point); each t_i is
// live only reload→use (~1). v's contribution to register pressure
// collapses to ~1 -- the monotone convergence lever of the iterated
// spill/recolor net. This is the canonical IN-PLACE incremental
// spill; it deliberately does NOT restore+rerun the pipeline, which
// does not converge.
//
// Strict SSA is preserved: v keeps its single def (then a SPILL that
// reads it); each t_i is single-def (its RELOAD) / single-use (the
// rewritten instruction).
//
// Uses handled:
//   - non-phi uses: fresh RELOAD immediately before the use.
//   - phi-operand uses: RELOAD at the tail of the matching
//     predecessor (before its branch to the phi block) into a fresh
//     temp, with that phi callArg rewritten — v is never live across
//     the edge. No critical-edge splitting (the reload is a dead temp
//     on sibling edges; phi/predecessor alignment preserved).
//
// Rejected (returns false, NO mutation) — caller picks another victim:
//   - a non-virtual reg, or a vreg with no def here;
//   - a vreg DEFINED by a PHI (a *spilled phi* -- owned by
//     SpilledPhiLower).

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/vreg_minter.h>

#include <cstdint>


// Spill `v` in place. Returns true and mutates the IR; returns false
// with NO mutation if `v` is unspillable here (not virtual, no def
// found, or defined by a phi).
//
//  - `slot`      : abstract spill slot id to store/reload through
//                  (caller-managed, e.g. continuing BeladySpiller's
//                  slot space).
//  - `minter`    : the CALLER's VRegMinter, for the fresh reload temps. Each one
//                  takes `v`'s whole class, and the minter publishes
//                  `Function::frameMaxValueId` itself. It must be the one minter
//                  the calling pass uses -- a second one constructed per call
//                  would rescan the IR and can collide (cfg/vreg_minter.h).
//  - `numReloads`: out — count of reload temps inserted (= non-phi
//                  use sites of `v`).
bool spillVregInPlace(CFG& cfg, VReg v, int32_t slot,
                      VRegMinter& minter, uint32_t& numReloads);

