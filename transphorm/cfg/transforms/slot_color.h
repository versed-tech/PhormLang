#pragma once

// ============================================================================
// slot_color.h — stack-slot coloring (spill-slot reuse). Mirrors LLVM's
// StackSlotColoring pass (a post-allocation frame-size reduction driven by
// LiveStack): two spill slots whose occupied ranges never overlap can share
// one physical stack location.
// ============================================================================
//
// BeladySpiller and SpilledPhiLower assign one ABSTRACT slot id per spilled
// value / routed phi (monotonically increasing — no reuse). SpillLower then
// lowers slot id N to RBP - (N+1)*8, so the frame grows with the number of
// distinct ids. But a slot is only OCCUPIED between a store (SPILL) and its
// last load (RELOAD); two slots whose occupied ranges are disjoint can be
// overlaid on the same RBP offset.
//
// `colorSpillSlots` computes per-slot occupancy liveness (SPILL = def,
// RELOAD = use; standard backward dataflow), builds an interference graph
// (two slots interfere iff simultaneously occupied at any program point —
// recorded conservatively as all-pairs-co-live, so it never UNDER-counts and
// can never overlay two live values), greedy-colors it, and rewrites every
// SPILL/RELOAD `disp` to its colour. Genuinely simultaneous spills (e.g. the
// N all-live loop-carried accumulators of a force-routed reduction) keep
// distinct colours — that's correct; the win is the transient temps whose
// ranges don't overlap. Returns the number of physical slots after coloring.
//
// Runs AFTER all SPILL/RELOAD are placed (BeladySpiller + SpilledPhiLower +
// any in-place net) and BEFORE SpillLower assigns byte offsets.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>


// Off-switch (env PHORM_SLOT_COLOR=0) for A/B and bisection; default ON.
bool slotColoringEnabled();

// Remap SPILL/RELOAD `disp` (abstract slot ids) onto a minimal set of
// physical slots via interference coloring. Returns the physical slot count
// (max colour + 1, or 0 if there are no spill slots). No-op when disabled or
// when there are < 2 distinct slots.
uint32_t colorSpillSlots(CFG& cfg, AnalysisManager& am);

