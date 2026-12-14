#pragma once

// ============================================================================
// SSA interference graph.
// ============================================================================
//
// Two virtual registers INTERFERE if their live ranges overlap at any
// program point. The interference graph captures these conflicts: nodes
// are virtuals (filtered by register class), edges are conflict pairs.
//
// On SSA, the interference graph is CHORDAL (Hack thesis ch.3,
// Theorem 3.1 — every cycle of length ≥ 4 has a chord). Chordal graphs
// admit a Perfect Elimination Ordering (PEO), and greedy coloring along
// the PEO uses the optimal number of colors. That's the foundation
// the biased greedy coloring sits on.
//
// We build per-class graphs (GPR and XMM) — the two classes don't
// interfere with each other (different physreg files), so coloring
// each class independently is correct.
//
// Construction:
//   For each program point pp, the set of vregs live at pp forms a
//   CLIQUE in the interference graph. Building the graph = union of
//   per-pp cliques. We use SsaLivenessAnalysis's per-program-point
//   bitvecs as the source of truth for "live at pp."
//
// Storage:
//   `nodes_` is a BitVector indexed by VReg -- bit set iff the vreg
//   participates. `adj_` is std::vector<BitVector> indexed by VReg -- each
//   row is a BitVector(numVars) of v's interfering neighbors. addEdge is
//   ~4 bit-ops (vs 6 hash-ops on unordered_map<VReg, unordered_set<VReg>>),
//   and interferes() is one array index + one bit test. On ast.phorm's
//   `_read_node` ~435k edges cost ~80ms of hashing; bit ops take ~5ms.
//
// Rows are lazy-initialised on first edge: addEdge resizes adj_[v] to
// numVars when the vreg becomes a node. Most vregs never participate, so
// the storage stays close to the sparse representation's footprint.
//
// Complexity:
//   O(P × L²) where P = program points, L = max live set per point.
//   On a k-pressure-bounded function (post-spill), L <= k.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <memory>
#include <vector>


// The allocator's register classes: GPR, the vector file (XMM), and the AVX-512 opmask file
// (MASK, k1..k7).
enum class RegFile : uint8_t { GPR, XMM, MASK };

// "gpr", "xmm" or "mask".
const char* regFileName(RegFile file);

// Whether `v` is a value of class `file` in `fn`: an XMM or a mask virtual by its mint, a GPR
// every other register. With no function, only GPR answers yes (no file is recorded).
bool vregInFile(VReg v, RegFile file, const Function* fn);

class InterferenceGraph {
public:
    // Build the per-class interference graph from a CFG. Walks
    // SsaLivenessAnalysis's per-program-point sets, adding clique
    // edges. `cls` filters virtuals: only virtuals of that class
    // become nodes.
    //
    // For correctness, the input IR should be strict SSA — chordal
    // coloring's `omega = max-pp-live` invariant requires it.
    static InterferenceGraph build(CFG& cfg, AnalysisManager& am,
                                   RegFile cls);

    // Set of nodes (vregs of the chosen class). Iterate via
    // `for (auto n : g.nodes())` -- BitVector's SetBitIterator yields
    // size_t; consumers cast to VReg.
    const BitVector& nodes() const { return nodes_; }

    size_t numNodes() const { return nodes_.count(); }

    // Neighbors of a node. Returns an empty static BitVector if the
    // vreg has no participating row (defensive -- nodes in `nodes_`
    // always have a row).
    const BitVector& neighbors(VReg v) const;

    // Membership check.
    bool hasNode(VReg v) const { return nodes_.test(v.num()); }

    // Edge query.
    bool interferes(VReg u, VReg v) const;

    // Total edge count (for diagnostics / chordality checks).
    size_t numEdges() const;

    // The register a node bit (from nodes() or neighbors()) stands for.
    VReg nodeReg(size_t bit) const;

private:
    const Function* fn_ = nullptr;   // the function the graph was built over (nodeReg)
    RegFile cls_ = RegFile::GPR;
    size_t numVars_ = 0;
    BitVector nodes_;
    std::vector<BitVector> adj_;  // indexed by VReg; rows lazy-sized to numVars_

    void addEdge(VReg u, VReg v);
    void ensureNode(VReg v);  // lazy-init adj_[v] and nodes_.set(v)
};

// ============================================================================
// Cached per-class interference graphs (avoid redundant rebuilds).
// ============================================================================
//
// The graph is READ-ONLY during colouring (tryColorOnce takes a const ref), so
// it can be cached and reused across the GPR/XMM colour passes and the
// phi-alignment recolour — which all run on the SAME, unmutated IR. The cache
// lives in the AnalysisManager; affectedBy = Cfg|Instrs mirrors
// SsaLivenessAnalysis (the graph is derived from liveness), so any
// spill/fold/structural invalidation drops it and the next getResult rebuilds
// against the new IR. Two distinct types give the type-keyed cache a slot per
// register class. Result is a shared_ptr so reuse is pointer-cheap (no copy of
// the adjacency map).
class GprInterferenceAnalysis
    : public Analysis<std::shared_ptr<InterferenceGraph>> {
public:
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg | ChangeKind::Instrs;
    const char* name() const override { return "GprInterference"; }
    static std::vector<DependencyRunner> dependencies() { return {}; }
    std::shared_ptr<InterferenceGraph> runAnalysis(CFG& cfg,
                                                   AnalysisManager& am) override {
        return std::make_shared<InterferenceGraph>(
            InterferenceGraph::build(cfg, am, RegFile::GPR));
    }
};
class XmmInterferenceAnalysis
    : public Analysis<std::shared_ptr<InterferenceGraph>> {
public:
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg | ChangeKind::Instrs;
    const char* name() const override { return "XmmInterference"; }
    static std::vector<DependencyRunner> dependencies() { return {}; }
    std::shared_ptr<InterferenceGraph> runAnalysis(CFG& cfg,
                                                   AnalysisManager& am) override {
        return std::make_shared<InterferenceGraph>(
            InterferenceGraph::build(cfg, am, RegFile::XMM));
    }
};
class MaskInterferenceAnalysis
    : public Analysis<std::shared_ptr<InterferenceGraph>> {
public:
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg | ChangeKind::Instrs;
    const char* name() const override { return "MaskInterference"; }
    static std::vector<DependencyRunner> dependencies() { return {}; }
    std::shared_ptr<InterferenceGraph> runAnalysis(CFG& cfg,
                                                   AnalysisManager& am) override {
        return std::make_shared<InterferenceGraph>(
            InterferenceGraph::build(cfg, am, RegFile::MASK));
    }
};

// ============================================================================
// Chordality validator.
// ============================================================================
//
// Returns "" if the graph is chordal, otherwise a one-line description
// of a violating cycle. SSA guarantees chordality, so this should
// always return "" for graphs built from valid SSA + post-spill IR.
// A non-empty result indicates either a spill escape (spilling
// produced over-pressure IR) or an SSA-construction bug.
//
// Implementation: for each node v in some elimination order, check
// that the set of unprocessed neighbors of v forms a clique. If not,
// the graph has a chordless cycle ≥ 4. (Standard PEO verification —
// O(|V| * max-deg²).)
std::string verifyChordality(const InterferenceGraph& g);

// Maximum Cardinality Search (Tarjan-Yannakakis 1984) over `g`: each node in the order it is
// selected, the one with the most already-selected neighbours first. Reversed, it is a perfect
// elimination ordering when the graph is chordal -- and SSA interference graphs are (Hack
// Theorem 3.1), so greedy colouring along this order is optimal without depending on the IR's
// RPO matching the live-range ordering.
VRegList maxCardinalityOrder(const InterferenceGraph& g);

