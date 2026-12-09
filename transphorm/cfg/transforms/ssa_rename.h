#pragma once

// ============================================================================
// SSA construction primitives — phi placement and dominator-tree renaming.
// ============================================================================
//
// Two reusable building blocks of SSA construction
// (Cytron-Ferrante-Rosen-Wegman-Zadeck, TOPLAS 1991):
//
//   placePhisAtIDF        — Step 2 of the algorithm. Insert OpRegistry::PHI nodes
//                           at the iterated dominance frontier of each
//                           variable's def-block set.
//
//   renameDominatorTree   — Step 3. Walk the dominator tree, rewriting
//                           every def to a fresh SSA name and every use to
//                           the dominator-most-recent def via per-vreg
//                           stacks. Phi inputs are filled as we leave a
//                           block (one input per successor edge).
//
// Two clients use these primitives:
//
//   SsaConstructor (cfg/transforms/ssa_construct.{h,cpp}) — the standard
//     IRGen→SSA path. Collects all virtual defs, calls both primitives
//     with no participation filter.
//
//   BeladyRename (the post-spill rename in cfg/transforms/belady_spill.cpp)
//     -- After BeladySpiller emits SPILL/RELOAD on the
//     existing SSA names (so a spilled vreg now has multiple defs:
//     original + each RELOAD site), this pass rebuilds strict SSA on
//     just that subset by collecting only-spilled-vregs def-blocks and
//     calling both primitives with a filter. Non-spilled vregs retain
//     their first-pass SSA names.
//
// Primitives rather than a "filter" mode on SsaConstructor: both clients
// exercise the same code paths, so phi-placement or rename bug fixes
// benefit both; the decomposition mirrors how the algorithm is presented
// in the literature; and other passes can reuse the primitives without
// knowing about SsaConstructor's orchestration.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/vreg_minter.h>

#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>


// Result of phi placement: per-block ordered list of "original"
// (unrenamed) vregs that the inserted phis correspond to. The rename
// pass uses this to identify each phi when filling its inputs from a
// predecessor's exit-name stack.
//
// Multiple phis can be placed in the same block (one per multi-defined
// vreg whose IDF includes that block); they are stored in placement
// order. The rename pass walks them in IR order, which is the REVERSE
// of placement order because each phi was inserted at the head of its
// block (push-front semantics).
struct PhiPlacement {
    std::unordered_map<CFGBlock*, VRegList> origVars;
    uint32_t numPhisPlaced = 0;
};

// Insert PHI instructions at the iterated dominance frontier of each
// vreg's def-block set. Each phi's `rd` field is set to the ORIGINAL
// (unrenamed) vreg name — the rename pass relies on this to identify
// which variable the phi corresponds to during the dominator-tree DFS.
//
// `defBlocks` maps each virtual register to a BitVector of block ids
// where that vreg is defined. Indexed by VReg ; an empty (size 0)
// entry means the vreg has no defs (e.g. a parameter that's never
// written). Callers populate this from the IR by scanning every def
// with `InstrAccess::getDef`.
//
// Pre: ReachabilityAnalysis + DominanceAnalysis computed on `cfg` (the
// caller is responsible — this primitive only consumes the analyses,
// it does not request them). Phis are only inserted in reachable
// blocks; unreachable IDF entries are skipped.
// `shouldPlace`, when non-empty, gates placement to pruned SSA: a phi
// for `v` is inserted at block `b` only if `shouldPlace(v, b)` is true
// (the caller supplies a live-in test). Minimal SSA (an EMPTY
// predicate) over-places phis for values consumed only on a back-edge
// — e.g. a spilled per-iteration update reloaded in the loop latch:
// its def-set spans {body, latch}, the IDF includes the loop header
// via the back-edge, yet the value is dead on entry to the header (the
// loop-carried phi already merges it). Such a phi is spurious. The
// initial SsaConstructor passes an empty predicate (minimal SSA; its
// dead phis are removed later by PruneDeadPhis). BeladyRename passes a
// live-in predicate because it has no post-pass dead-phi pruning, so a
// spurious phi would survive into coloring (inflating register
// pressure) and phi destruction.
PhiPlacement placePhisAtIDF(
    CFG& cfg,
    const std::vector<BitVector>& defBlocks,
    const std::function<bool(VReg, const CFGBlock*)>& shouldPlace);

// placePhisAtIDF for a few variables: only the rows that exist, as (vreg, def blocks)
// SORTED by vreg so the phis go in exactly as the dense table's walk places them. A
// caller with a handful of values among many vregs (a block copy's SSA repair) would
// otherwise build a table with a row per vreg number.
PhiPlacement placePhisAtIDFSparse(
    CFG& cfg,
    const std::vector<std::pair<VReg, BitVector>>& rows,
    const std::function<bool(VReg, const CFGBlock*)>& shouldPlace);

// The pruned-SSA `shouldPlace`: is `v` live into `b`? Asks `regional` when the
// caller has one -- with regional liveness on (the default) the flat per-point
// buffer is never built, so `liveness->liveIn` would read a null buffer. A value
// the analysis does not cover, or a missing `liveness`, answers true (place).
// The caller keeps `liveness` alive across the placement.
struct SsaLivenessResult;
struct RegionalLivenessResult;
std::function<bool(VReg, const CFGBlock*)> phiLiveInGate(
    const SsaLivenessResult* liveness, const RegionalLivenessResult* regional);

// Cytron-style dominator-tree rename (Cytron-FRWZ TOPLAS 1991, fig 5).
// Walks the dominator tree DFS, maintaining per-vreg stacks of fresh
// SSA names. For each instruction:
//
//   - Uses are rewritten to the dominator-most-recent def via the
//     stacks (top-of-stack lookup; no-op when the stack is empty,
//     which is precisely how non-participating vregs pass through).
//
//   - Defs of participating vregs get a fresh name from the shared
//     `nextVReg` counter; the original→fresh mapping is pushed onto
//     the vreg's stack and popped when the dominator-tree subtree
//     completes.
//
//   - Phis whose `rd` matches a participating vreg are processed as
//     defs (their pre-rename rd holds the original name from
//     placePhisAtIDF). Phi inputs are filled when leaving each block,
//     keyed by the predecessor's successor-slot index.
//
// `isParticipating` gates which vregs the rename touches:
//   - SsaConstructor passes a predicate that returns true for every
//     virtual reg.
//   - BeladyRename passes one that returns true only for spilled
//     vregs (those with at least one RELOAD).
//
// `onFreshName` is an OPTIONAL notification, invoked once per fresh name with
// the original vreg and its replacement. It is NOT where the vreg class is
// carried: every fresh name here RENAMES `orig`, so the minter allocates it with
// `mintLike` and the class (XMM-file membership via `Function::xmmVirtuals`, plus
// the natural width) comes across on its own. Pass `{}` unless the caller keeps
// its own parallel map -- BeladySpiller records reconstruction provenance here.
//
// `minter` is the caller's own VRegMinter, and it must be the ONE the surrounding
// pass uses for everything else it mints: it seeds above the physreg boundary,
// publishes `Function::frameMaxValueId` on every mint, and has NO rollback -- so
// a second one constructed mid-pass would rescan the IR while already-minted
// names sit in pending vectors, and hand out colliding ids. See
// cfg/vreg_minter.h.
//
// `phiPlacement` MUST come from a `placePhisAtIDF` call on the same
// CFG; the rename uses its `origVars` map to identify phis during the
// successor-input fill phase.
//
// Pre: ReachabilityAnalysis + DominanceAnalysis computed on `cfg`.
// Returns the number of fresh names allocated (= participating defs
// renamed); 0 means nothing changed.
struct RenameResult {
    uint32_t numFreshNames = 0;
    // Phi operands materialised as an edge RELOAD because the
    // participating (spilled) value had no register def reaching that
    // predecessor (its value lives only in its spill slot there).
    uint32_t numEdgeReloads = 0;
};

// Per-vreg "implicit def" record. The function entry block is the
// def-site for values that arrive via the ABI (parameters, hidden
// return pointer) — they have no IR-level def yet because CC-lowering
// runs AFTER the SSA pipeline. The standard SsaConstructor build path
// doesn't need to mint fresh names for these (originals are already
// valid SSA names and never need re-naming). BeladyRename, however,
// MUST split their pre-spill live range when they get spilled — and
// that split requires a fresh name allocated at entry-block start.
//
// For each entry in `entryImplicitDefs`, when the rename DFS first
// visits the entry block, it mints a fresh SSA name, pushes it on
// `stacks[orig]`, and (if `onImplicitDefRenamed` is non-null) invokes
// the callback so the caller can update parallel metadata such as
// `Function::paramVirtRegs` and `Function::hiddenRetPtrVReg`.
//
// The implicit-def vreg must also appear in the `defBlocks` map passed
// to `placePhisAtIDF` (with entry's block id set) so that phis are
// correctly inserted at the IDF of the joined def-block set.
struct ImplicitDefSeed {
    VReg orig;
    std::function<void(VReg fresh)> onImplicitDefRenamed;
};

RenameResult renameDominatorTree(
    CFG& cfg,
    const PhiPlacement& phiPlacement,
    VRegMinter& minter,
    const std::function<bool(VReg)>& isParticipating,
    const std::function<void(VReg orig, VReg fresh)>& onFreshName,
    const std::vector<ImplicitDefSeed>& entryImplicitDefs);

// The rename renameDominatorTree performs, visiting only `scope` instead of the whole
// dominator tree: for an SSA repair after a LOCAL edit (a block copy), where the
// participating values are few and every block that defines or names one is in `scope`
// (each placed phi's block included). A use takes the nearest def above it -- earlier in
// its block, else the last def in the deepest def block strictly dominating it -- which is
// the top of renameDominatorTree's stack there; fresh names are minted in that DFS's order
// (preorder, children in cfg.blocks order), so the result is the same, names included.
// No implicit entry defs. Throws where renameDominatorTree would materialise an edge
// RELOAD (a participating value with a spill slot and no def reaching a phi's
// predecessor) -- its mint order is not reproduced. Pre: Dominance current.
RenameResult renameDominatorTreeSparse(
    CFG& cfg,
    const PhiPlacement& phiPlacement,
    VRegMinter& minter,
    const std::function<bool(VReg)>& isParticipating,
    const std::function<void(VReg orig, VReg fresh)>& onFreshName,
    const std::vector<CFGBlock*>& scope);

