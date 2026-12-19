#pragma once

// ============================================================================
// The register file the allocator colors with, and the budget the passes' pressure
// heuristics judge a loop against: read from one place (defined in ssa_pipeline.cpp, beside
// the allocator they describe), declared here so a pass asking needs nothing else of it.
// ============================================================================

#include <cstdint>

// Number of allocatable GPR colors under the current frame-pointer policy:
// 14 normally, 15 under frame-pointer omission (6b) where RBP rejoins the
// allocatable pool. The production SsaPipeline must be constructed with this
// (not a hardcoded 14) so the colorer's `k` matches its caller-saved mask --
// otherwise `haveMask` is false and live-across-CALL -> callee-saved forcing
// is silently skipped, clobbering call-live values. Tests that pass a tighter
// budget (e.g. k_gpr=2 to force spilling) bypass this intentionally.
uint32_t allocatableGprCount(bool useRsp);

// Number of allocatable XMM colors: the whole vector file (no reserved scratch; the colorer's
// k_xmm), 16 below x86-64-v4 and 32 at it. The XMM twin of allocatableGprCount, for the same
// reason: the allocator's k, read from one place. A loop whose vector values are all zmm (every
// op EVEX) has all of it.
uint32_t allocatableXmmCount();

// The vector-register budget the passes' PRESSURE heuristics judge a loop against (constant
// folding into memory operands, LICM-style hoists, accumulator splits, load reuse, remat
// hoists): 16 on every target. At v4 the 16 extra registers serve only values free of D7's
// low-sixteen rule, and a heuristic counting them would keep scalars in registers they cannot
// have (values touched by VEX-only ops see sixteen). Whether a
// vector-only loop's heuristics should see 32 is P3's to measure.
uint32_t xmmPressureBudget();
