#pragma once

// ============================================================================
// SRA -- scalar replacement of frame locals
// ============================================================================
//
// A frame local whose address never escapes, and whose every access is an
// exact load or store, stops being memory: each (offset, size) partition becomes a
// scalar vreg, its stores become copies into it, its loads copies out of it, and the
// shared SSA updater (placePhisAtIDF + renameDominatorTree) rebuilds SSA.
//
// Why it exists: member access on a small register-held struct goes through a frame
// slot per level (store / lea / reload). StoreToLoad + DSE remove those, but only AFTER
// the early load-CSE, so the facts that dissolve the uset/umap lookup's exit merge
// arrive after the passes that need them. This runs
// at SSA entry, before that load-CSE, and again after full unrolling (Ssa::LateSra), where a
// local buffer indexed by the unrolled counter first has constant offsets.
//
// Separate from LICM's loop-scoped promotion on purpose: LICM keeps memory the source
// of truth (preload, register in the loop, writeback) and serves locations SRA can
// never touch; SRA removes the memory and needs no loop.
//
// Deliberately narrow; each limit declines the whole location, traced:
//   * the location is a non-escaping, non-sret, non-destructor-read frame local, and not
//     suspend-observed (read by a frame destructor the runtime calls);
//   * EVERY access in the function that may touch it is a MustAlias exact access:
//     qword or dword GPR load/store (MOV_RM / MOV_MR / MOV_MI) or MOVSD / MOVSS load/store, or a
//     MEM_ZERO whose precise extent contains it;
//   * no call can reach it (MemorySSAResult::callCanReach), no MEM_COPY's source or
//     destination may touch it, and no opaque #asm exists in the function;
//   * every load is preceded by a def on every path -- a read of an uninitialised
//     local is not given an invented value.

#include <transphorm/cfg/analysis.h>

class ScalarReplacement : public TransformBase {
public:
    const char* name() const override { return "SRA"; }
    // Rewrites loads/stores to copies and adds phis; block structure is unchanged.
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;
};
