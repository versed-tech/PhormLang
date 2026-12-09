#pragma once

// ============================================================================
// Reaching Definitions Analysis for IRGen2 Register-Based IR
// ============================================================================
//
// Determines which definitions may reach each program point.
// Uses forward dataflow analysis with union.
//
// Equations:
//   reachIn[B] = Union(reachOut[P]) for all predecessors P
//   reachOut[B] = gen[B] | (reachIn[B] - kill[B])
//
// SPARSE WHERE IT CAN BE. A variable with one real definition D (plus, maybe, the
// synthetic entry definition S) needs no dataflow: the equations reduce to
//   D in reachIn[B]  iff  B is reachable from D's block by a path of length >= 1
//   S in reachIn[B]  iff  some reachable predecessor of B is not dominated by D's block
// and the dominator tree answers both in O(1) per predecessor, with a forward walk
// from D's block only when no predecessor is dominated by it. Solving them densely for
// every definition is blocks x definitions bits, which makes the analysis quadratic in
// function size while nearly every vreg in the SSA pipeline has a single definition.
// Only variables with two or more real definitions go through the bitvector dataflow,
// over their own definitions. Under PHORM_VERIFY the full dense solution is computed
// as well and every sparse answer is checked against it.
//
// Cacheable like the other analyses: it is `Analysis<shared_ptr<const
// ReachingDefsResult>>`, so `am.getResult<ReachingDefsAnalysis>(cfg)` runs it
// once and reuses the result until a transform's changeKind invalidates it. The
// result answers from what it recorded at build time (the dense rows, and the
// dominator intervals and edges the sparse rule reads), never from the live CFG.
//
// Dependencies: ReachabilityAnalysis, DominanceAnalysis

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <vector>
#include <unordered_map>
#include <memory>
#include <utility>


// Represents a single definition point
// The instrIndex of a SYNTHETIC entry definition -- a value that arrives at the
// function rather than being computed by an instruction. Deliberately a value no
// real instruction index can equal: the block walk in `getDefsReachingUse`
// re-gens a definition whose recorded index it steps past, so a synthetic
// sharing an index with a real instruction would come back to life after being
// killed.
const size_t ENTRY_DEF_INDEX = static_cast<size_t>(-1);

struct Definition {
    size_t defId;           // Unique ID for this definition
    VReg varId;             // Register being defined
    CFGBlock* block;        // Block containing the definition
    size_t instrIndex;      // Index of instruction within block, or ENTRY_DEF_INDEX

    // A value arriving at the function: a parameter, or anything else live-in.
    // It has no computed value, which is what makes a merge with a conditional
    // constant report two definitions instead of one.
    bool isEntryDef() const { return instrIndex == ENTRY_DEF_INDEX; }
};

// Cached, queryable result. The per-variable def tables live here (not on the
// analysis object) so the AnalysisManager can hand them back from getResult and
// reuse them across passes.
struct ReachingDefsResult {
    static constexpr uint32_t kNoSlot = UINT32_MAX;

    std::vector<Definition> allDefs;
    std::unordered_map<VReg, std::vector<size_t>> varToDefs;
    // A variable's real definitions in one block are one run of varToDefs[var], in
    // instruction order (the collection walks block by block): keyed by
    // runKey(var, block id), the run's [begin, end) in that list.
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> blockRuns;
    // A slotted variable's slots are contiguous, one per def in varToDefs order: its
    // [begin, end). Every variable has an entry, empty when it is not slotted.
    std::unordered_map<VReg, std::pair<uint32_t, uint32_t>> varSlots;
    static uint64_t runKey(VReg var, size_t blockId) {
        return (static_cast<uint64_t>(var.num()) << 32) |
               static_cast<uint32_t>(blockId);
    }

    // Dense part: a definition of a multiply-defined variable has a slot, and
    // denseReachIn[block id] holds the slots reaching that block's entry.
    std::vector<uint32_t> slotOf;                 // defId -> slot, or kNoSlot (sparse)
    std::vector<BitVector> denseReachIn;          // by block id

    // What the sparse rule reads, recorded at build time and indexed by block id.
    std::vector<uint32_t> domPre, domPost;
    std::vector<char> reachable;
    std::vector<std::vector<size_t>> preds, succs;
    // defId -> block id of its variable's real definition, for a synthetic entry
    // definition; kNoSlot for a real one, or an entry definition without a real one.
    std::vector<uint32_t> realBlockOf;
    // Blocks reachable from a definition's block by a path of length >= 1, by block
    // id; empty until the first query that needs it.
    mutable std::vector<std::vector<char>> reachFrom;

    const std::vector<Definition>& definitions() const { return allDefs; }

    // Does definition `defId` reach the entry of `block`?
    bool reachesBlockEntry(size_t defId, const CFGBlock* block) const;

    // Definitions that reach the entry of a block for a specific VReg.
    std::vector<const Definition*> getReachingDefs(const CFGBlock* block, VReg varId) const;

    // varId's last real definition in `block` before instruction `instrIndex`, or
    // nullptr: a binary search of its run there.
    const Definition* lastDefBefore(const CFGBlock* block, size_t instrIndex, VReg varId) const;

    // Appends varId's definitions (`defs`, its varToDefs list) that reach `block`'s entry,
    // in that list's order.
    void appendDefsReachingEntry(const CFGBlock* block, VReg varId, const std::vector<size_t>& defs,
                                 std::vector<const Definition*>& out) const;

    // Definitions that reach a specific use point within a block.
    std::vector<const Definition*> getDefsReachingUse(const CFGBlock* block,
                                                      size_t instrIndex,
                                                      VReg varId) const;

    bool sparseReaches(const Definition& d, size_t b) const;
    const std::vector<char>& reachableFrom(size_t from) const;
};

class ReachingDefsAnalysis : public Analysis<std::shared_ptr<const ReachingDefsResult>> {
public:
    const char* name() const override { return "ReachingDefs"; }

    static std::vector<DependencyRunner> dependencies();

    std::shared_ptr<const ReachingDefsResult> runAnalysis(CFG& cfg, AnalysisManager& am) override;

private:
    void collectDefinitions(CFG& cfg, ReachingDefsResult& r);
};
