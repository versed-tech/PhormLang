// Shared test helper: query per-point liveness in the representation the
// regional gate selects.
//
// Under PHORM_REGIONAL_ALLOC=1 production builds the per-region compressed
// liveness (RegionalLivenessResult) and the FLAT per-PP buffer is NOT built.
// A liveness cross-check test must therefore query whichever representation
// is active: regional (isVRegLiveAt) when the gate is on, flat (isLive)
// otherwise. Running the same test gate-OFF validates the flat oracle and
// gate-ON validates the regional path -- coverage appropriate to the gate.
#pragma once

#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>

// Is vreg v live at program point pp of block b, in the active liveness
// representation? cfg/am are needed to lazily materialise the regional view.
inline bool gateLiveAt(SsaLivenessResult& L, CFG& cfg, AnalysisManager& am,
                       const CFGBlock* b, size_t pp, VReg v) {
    if (regionalAllocEnabled()) {
        const RegionalLivenessResult* R = L.ensureRegional(cfg, am);
        return R && R->isVRegLiveAt(b, pp, v);
    }
    return L.isLive(b, pp, v);
}

// Whole-vector form: the set of vregs live at (b, pp), as an owned
// numVars-wide BitVector, reconstructed from the active representation.
// Lets a test that did `liveBefore(b,pp).test(v)` / `.size()` / `==`
// keep that shape under both gates (regional has no flat per-PP view).
inline BitVector gateLiveVec(SsaLivenessResult& L, CFG& cfg, AnalysisManager& am,
                             const CFGBlock* b, size_t pp) {
    BitVector bv(L.numVars);
    if (regionalAllocEnabled()) {
        const RegionalLivenessResult* R = L.ensureRegional(cfg, am);
        if (R) {
            for (size_t v = 0; v < L.numVars; ++v)
                if (isRegisterNumber(static_cast<uint32_t>(v)) &&
                    R->isVRegLiveAt(b, pp, cfg.function->regOf(VRegId{static_cast<uint32_t>(v)}))) bv.set(v);
        }
    } else {
        BitVectorView view = L.liveBefore(b, pp);
        for (size_t v = 0; v < L.numVars; ++v)
            if (view.test(v)) bv.set(v);
    }
    return bv;
}

// liveIn(b) / liveOut(b) in the active representation, whole-vector form.
inline BitVector gateLiveIn(SsaLivenessResult& L, CFG& cfg, AnalysisManager& am,
                            const CFGBlock* b) {
    return gateLiveVec(L, cfg, am, b, 0);
}
// The block-level live-out set, NOT the row after the last instruction: the two differ
// under the edge rule (ssa_liveness.h walkBlockLiveBefore).
inline BitVector gateLiveOut(SsaLivenessResult& L, CFG& cfg, AnalysisManager& am,
                             const CFGBlock* b) {
    BitVector bv(L.numVars);
    const RegionalLivenessResult* R =
        regionalAllocEnabled() ? L.ensureRegional(cfg, am) : nullptr;
    forEachLiveOutVReg(L, R, b, [&](VReg v) {
        if (v.num() < L.numVars) bv.set(v.num());
    });
    return bv;
}
