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

#include <inphorm/vreg.h>

#include <platphorm/small_vector.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/bit_matrix.h>
#include <transphorm/cfg/cfg.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>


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

// The definitions a query answers with: one, nearly always.
using DefinitionList = SmallVector<const Definition*, 4>;

// Cached, queryable result. The per-variable def tables live here (not on the
// analysis object) so the AnalysisManager can hand them back from getResult and
// reuse them across passes.
struct ReachingDefsResult {
    static constexpr uint32_t kNoSlot = UINT32_MAX;

    struct Range { uint32_t begin = 0, end = 0; };

    // The real definitions block by block, in instruction order, then the synthetic ones.
    std::vector<Definition> allDefs;
    std::vector<Range> blockDefs;                 // by block id: its real definitions' defIds
    uint32_t firstEntryDef = 0;                   // the synthetic ones: from here to the end
    // By register number: where the variable's defIds, ascending, are in defsOfVars. Nearly
    // every register has one definition, so the table is flat rather than a list each.
    std::vector<Range> varDefs;
    std::vector<uint32_t> defsOfVars;
    std::span<const uint32_t> defsOf(VReg var) const;

    // Dense part: a definition of a multiply-defined variable has a slot, and
    // denseReachIn[block id] holds the slots reaching that block's entry. A variable's
    // slots are contiguous, one per def in defsOf order.
    std::vector<uint32_t> slotOf;                 // defId -> slot, or kNoSlot (sparse)
    BitMatrix denseReachIn;                       // by block id

    // What the sparse rule reads, recorded at build time and indexed by block id.
    std::vector<uint32_t> domPre, domPost;
    std::vector<char> reachable;
    std::vector<Range> preds, succs;              // where the neighbours' ids are in edgeIds
    std::vector<uint32_t> edgeIds;
    std::span<const uint32_t> edgesOf(const Range& r) const;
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
    DefinitionList getReachingDefs(const CFGBlock* block, VReg varId) const;

    // varId's last real definition in `block` before instruction `instrIndex`, or
    // nullptr: a binary search of its definitions.
    const Definition* lastDefBefore(const CFGBlock* block, size_t instrIndex, VReg varId) const;

    // Appends varId's definitions that reach `block`'s entry, in defsOf order.
    void appendDefsReachingEntry(const CFGBlock* block, VReg varId, DefinitionList& out) const;

    // Definitions that reach a specific use point within a block.
    DefinitionList getDefsReachingUse(const CFGBlock* block, size_t instrIndex, VReg varId) const;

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
    void addEntryDefinitions(CFGBlock* entry, ReachingDefsResult& r);
};
