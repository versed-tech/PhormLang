#pragma once

// ============================================================================
// Store-to-load forwarding over MemorySSA
// ============================================================================
//
// The store->load direction, beside load-CSE (load->load, two loads sharing a
// clobber) and DSE (store->store). When the clobbering access of a load IS a
// MustAlias store, the loaded value is the stored value: replace the load's
// result with the store's source register and the memory access is gone.
//
// `dst[i] = dst[i-1] + src[i]` (`bench/kernels/array1d.phorm:prefix_sum`)
// carries its recurrence THROUGH MEMORY -- store dst[i], then reload exactly that
// slot next element -- so the loop-carried chain costs a store-to-load forwarding
// round trip (~4-5 cycles) where gcc keeps the value in a register (1 cycle).
// The dependence chain is the cost, so unrolling alone does not help.
//
// Scope: the load's clobber is a Def in the same block or a dominating one,
// MustAlias, non-wildcard, and the load is a plain or extending GPR load. The
// loop-carried case (the clobbering store is in the PREVIOUS iteration, reached
// only by phi-translating the address across the back-edge) needs load-PRE and
// is not handled; in an unrolled body that is 1 element in 8, the other 7 land
// here.
//
// Also a load lying wholly INSIDE a wider integer register store (`stl-narrow-load`): a small
// struct or enum that arrived in a register is stored whole and read back a field at a
// time, and each field is the stored register shifted down by the field's offset, then read
// as the load would have read it. The store then has no reader and DSE removes it.

#include <transphorm/cfg/analysis.h>

class StoreToLoad : public TransformBase {
public:
    const char* name() const override { return "StoreToLoad"; }
    // Rewrites forwarded loads to reg-copies (+ relies on later CopyProp/DCE).
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;
};
