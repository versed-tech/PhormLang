#pragma once

// ============================================================================
// Loop-carried load promotion -- delete the reload of a value the loop just stored
// ============================================================================
//
// `dst[i] = dst[i-1] + src[i]`, unrolled 8x, ends each iteration having stored
// dst[i+7] and begins the next by LOADING dst[i+7] back. Same-block store-to-load
// forwarding (store_to_load.h) removes seven of the eight reloads; the eighth
// crosses the BACK EDGE and it cannot see it. What is left is one store-to-load
// round trip per iteration -- about 5 cycles against the 8 the eight
// register-carried adds cost, which is the remaining gap to gcc.
//
// gcc has no such reload: it keeps the running value in a register across the
// entire loop. This pass produces that shape by carrying the stored value in a
// PHI instead of round-tripping it through memory.
//
// NOT general load-PRE, and deliberately so. The addresses are already normalised
// to `IV + constant` by the cancelling-add fold, so the proof that iteration
// k+1's load reads iteration k's store is integer arithmetic on those constants:
//
//     load index  = IV + c1        (c1 = -1)
//     store index = IV + c2        (c2 = +7)
//     IV step     = s              (s  = +8)
//     promote iff  c1 + s == c2    (-1 + 8 == 7)
//
// No SCEV, no phi translation, no dependence-distance machinery. When that
// equality does not hold there is simply no transform.
//
// The conservative frame: the load must be the FIRST memory access in the header
// and the store the LAST, the loop body must be the header plus a latch that
// touches no memory, and every use of the loaded value must be narrow (so the
// extension the load performed is not observable and the raw stored value can be
// carried). Anything else declines.

#include <transphorm/cfg/analysis.h>

class LoopCarriedLoad : public TransformBase {
public:
    const char* name() const override { return "LoopCarriedLoad"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;
};
