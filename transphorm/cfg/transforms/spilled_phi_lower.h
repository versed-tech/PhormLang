#pragma once

// ============================================================================
// SpilledPhiLower -- pre-coloring lowering of Belady-spilled phis.
// ============================================================================
//
// Runs AFTER BeladyRename and BEFORE colouring (and before CssaIsolate, which
// runs only under `cssa-isolate`, default OFF). This is the production-aligned
// (libFirm/Hack) treatment of a phi whose result Belady decided to
// spill: the phi value lives ONLY in its spill slot; it never occupies
// a register across an edge. Only tiny fresh temporaries do — one
// store-source per incoming edge, one reload-result per use — and
// those, being created before coloring, have minimal live ranges, keep
// the interference graph chordal, and never form the back-edge-tail
// clique that the maximal CssaIsolate would otherwise build out of
// per-edge isolation copies (and fail to colour).
//
// For each phi `a = phi(s1..sn)` at block B that Belady spilled
// (a store-after-def `SPILL a, S` exists):
//
//   1. Per predecessor edge i: materialise the incoming value into a
//      fresh vreg if `s_i` is itself spilled (`t = RELOAD slot(s_i)`),
//      else use `s_i` directly; emit `SPILL <that>, S` on the edge
//      (critical edges are split, mirroring PhiDestruct).
//   2. Per use of `a`: insert `u = RELOAD S` (fresh `u`) immediately
//      before the using instruction and rewrite the operand `a -> u`.
//   3. Delete the phi and its store-after-def `SPILL a, S`.
//
// This is exactly libFirm's Belady "STORE-after-def + reload-at-use"
// semantics, generalised to the phi case (a phi has no single def
// point, so the store is one-per-incoming-edge), and is the universal
// production "live-range splitting as the constraint fallback"
// pattern. The colourer then sees only register phis and the tiny fresh
// temporaries; PhiDestruct's parallel-move machinery never has to reason
// about a memory-resident phi.
//
// Kill switch: PHORM_NO_SPILLED_PHI_LOWER=1 makes this pass a no-op -- spilled
// phis then reach colouring as phis. "Clique-fails on the SIMD pressure kernels
// but is correct everywhere else" was measured with the maximal CssaIsolate on,
// and has not been re-measured since `cssa-isolate` went off. Used for A/B
// attribution.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>


// SSA-pipeline-internal helper. See BeladySpiller for the rationale.
class SpilledPhiLower {
public:
    bool run(CFG& cfg, AnalysisManager& am);

    uint32_t numPhisLowered() const { return numPhisLowered_; }
    uint32_t numEdgeStores()  const { return numEdgeStores_; }
    uint32_t numUseReloads()  const { return numUseReloads_; }
    // Edge stores NOT emitted because the source already occupies the phi's
    // slot (BeladySpiller's phi-congruence slot classes). Each is a
    // reload+spill pair that would go dead when colorSpillSlots overlaid
    // the two slots.
    uint32_t numEdgeStoresElided() const { return numEdgeStoresElided_; }
    // Every name this pass mints (a reload of a spilled phi at a use or on an edge, the
    // temp of a slot-to-slot copy) mapped to the value it carries, so a verifier can
    // name what each of those RELOADs is supposed to read back.
    const VRegToVReg& freshToOrig() const { return freshToOrig_; }

    uint32_t numPhisLowered_        = 0;
    uint32_t numEdgeStores_         = 0;
    uint32_t numUseReloads_         = 0;
    uint32_t numEdgeStoresElided_   = 0;
    VRegToVReg freshToOrig_;
};

