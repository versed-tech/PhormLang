#pragma once

// ============================================================================
// SSA phi destruction.
// ============================================================================
//
// Lowers PHI instructions into MOV instructions placed on the
// appropriate edges. After this pass, the IR contains no PHIs and the
// SSA-validity invariant is intentionally broken (multiple defs per
// name once parallel copies write into a single SSA name from
// multiple predecessors).
//
// ----- Cycle-break temporary -----
//
// Boissinot's parallel-copy sequencer needs a temporary to break
// cycles (e.g. a swap `[a<-b, b<-a]`). Production uses scratch-free /
// dynamically chosen dead physregs at the *post-rewrite* copy-elim
// stage (`CopyEliminationSsa`) rather than fixed physregs (R11 /
// XMM15); this pass still accepts ctor scratch vreg/physreg defaults
// for its own sequentialization when needed. Do not reintroduce a
// permanent R11/XMM15 reservation in the colorer's allocatable set
// without reading the current phi_destruct / copy_elim_ssa / pipeline
// comments.
//
// ----- Phi -> parallel copies -----
//
// Each phi `v = phi(p1, p2, ..., pn)` with the convention that
// `callArgs[i]` is the value flowing in from `block->predecessors[i]`
// becomes, conceptually, a per-edge parallel copy `[v <- pi]`. We
// gather the copies for each (pred, succ) edge.
//
// ----- Critical-edge splitting -----
//
// An edge `(P -> S)` is CRITICAL iff P has multiple successors AND S
// has multiple predecessors. Placing the parallel-copy at the end of
// P would execute it on the wrong successors; placing it at the start
// of S would execute it on the wrong predecessors. The fix: insert an
// empty block X between P and S, with the parallel-copy in X. Then
// rewrite P's branch to target X, and X jumps unconditionally to S.
//
// ----- Boissinot sequentialization -----
//
// A parallel copy `[d1<-s1, d2<-s2, ...]` is converted to a sequence
// of MOV instructions. The algorithm:
//   while copies remain:
//     if some copy (d, s) has d not used as a source of any other
//       pending copy: emit `mov d, s`, remove from set.
//     else (all dsts are also srcs — there's a cycle):
//       pick any copy (a, b); emit `mov scratch, a`;
//       replace all pending (x, a) with (x, scratch);
//       continue.
//
// The cycle-break case uses the scratch GPR. For an XMM cycle we'd
// need an XMM scratch -- the constructor takes both. (XMM cycles are
// rare in practice but the algorithm doesn't care about class.)
//
// ----- Output -----
//
// After this pass:
//   - No PHI instructions remain in any block.
//   - validateSsa() WILL FAIL (multiple defs per name) -- this is
//     intentional. PhiDestruction runs at the end of the SSA
//     pipeline; downstream non-SSA users (DCE, peephole, the
//     existing linear-scan allocator) accept the relaxed shape.
//   - Critical edges, if any, have been split — `cfg.numBlocks()`
//     may grow.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>


// The physreg indices the parallel-copy sequencer reserves for cycle-breaking:
// R11 and XMM15, both caller-saved with no ABI role beyond scratch. Named so a
// construction site reads as a choice rather than two magic numbers.
static constexpr int8_t kPhiScratchGpr = 11;
static constexpr int8_t kPhiScratchXmm = 15;

// SSA-pipeline-internal helper. See BeladySpiller for the rationale.
class PhiDestruction {
public:
    // `gprScratch` and `xmmScratch` are physreg indices reserved for
    // cycle-breaking in the parallel-copy sequencer.
    explicit PhiDestruction(int8_t gprScratch, int8_t xmmScratch)
        : gprScratch_(gprScratch), xmmScratch_(xmmScratch) {}

    bool run(CFG& cfg, AnalysisManager& am);

    // A "mem-resident phi-arg at edge X->Y" is handled by SpilledPhiLower
    // + the POST-color fixPhiReloadSlots; phi_destruct emits regular
    // parallel copies for all surviving edges.

    uint32_t numPhisLowered() const { return numPhisLowered_; }
    uint32_t numEdgesSplit() const { return numEdgesSplit_; }
    uint32_t numScratchUses() const { return numScratchUses_; }
    uint32_t numCopiesEmitted() const { return numCopiesEmitted_; }

private:
    [[maybe_unused]] int8_t gprScratch_;   // ctor-provided scratch regs, reserved for future use
    [[maybe_unused]] int8_t xmmScratch_;
    uint32_t numPhisLowered_ = 0;
    uint32_t numEdgesSplit_ = 0;
    uint32_t numScratchUses_ = 0;
    uint32_t numCopiesEmitted_ = 0;
};

