#pragma once

// ============================================================================
// Dead-Store Elimination -- over MemorySSA
// ============================================================================
//
// A store is dead if its location is overwritten by a later MustAlias store with
// no intervening MayAlias load (or call) -- the value it wrote is never observed.
// Reuses the same MustAlias proof as load-CSE (load_cse.h).
//
// Phase 1 (same-block): within a straight-line block the killing store
// definitely executes after the dead one with no branch between, so "overwritten
// on every path with no intervening read" reduces to a linear scan. Escape is
// handled for free: any external read goes through a CALL, which clears the
// tracker.
//
// Phase 2 (cross-block): a store live-out of its block is dead if every path
// from that block reaches a MustAlias overwrite before any may-aliasing
// read/call/partial-store and before a function exit. PostDominance is the cheap
// necessary pre-check (some MustAlias store must post-dominate the start, else a
// path escapes to exit); a forward CFG walk over successor blocks -- classifying
// each instruction through MemorySSA's accessFor -- does the read-check. Paths
// looping back to the start block are bailed conservatively.

#include <transphorm/cfg/analysis.h>

class DeadStoreElimination : public TransformBase {
public:
    const char* name() const override { return "DeadStoreElimination"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;
};
