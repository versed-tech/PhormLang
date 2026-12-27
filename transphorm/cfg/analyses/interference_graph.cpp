#include <transphorm/cfg/analyses/interference_graph.h>

#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // kOldPeo

#include <transphorm/cfg/analyses/interference_rules.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>


namespace {

inline bool inClass(VReg v, RegFile cls, const Function* fn) { return vregInFile(v, cls, fn); }

// Static empty BitVector returned when neighbors() is asked for a non-node.
const BitVector& emptyBitVector() {
    static const BitVector empty;
    return empty;
}

} // anonymous namespace

bool vregInFile(VReg v, RegFile file, const Function* fn) {
    if (v == NO_REG) return false;
    switch (file) {
        case RegFile::XMM:  return InstrAccess::isXmmVirtual(v, fn);
        case RegFile::MASK: return InstrAccess::isMaskVirtual(v, fn);
        case RegFile::GPR:  return !InstrAccess::isXmmVirtual(v, fn) && !InstrAccess::isMaskVirtual(v, fn);
    }
    throw std::logic_error("vregInFile: a register file out of range");
}

const char* regFileName(RegFile file) {
    switch (file) {
        case RegFile::GPR:  return "gpr";
        case RegFile::XMM:  return "xmm";
        case RegFile::MASK: return "mask";
    }
    throw std::logic_error("regFileName: a register file out of range");
}

InterferenceGraph InterferenceGraph::build(CFG& cfg, AnalysisManager& am,
                                            RegFile cls) {
    // Probe : accumulate total V*V build time across every call site
    // (Coalesce, CssaIsolate, IntegratedSpillColor, PHORM_VERIFY).
    // Compare against `Ssa::Color::IFGBuild` (colorer-side wall time
    // including cache hits) to see how much V*V work InterferenceQuery
    // would eliminate.
    CFG_PASS_TIME("Ssa::IFG::buildTotal");

    InterferenceGraph g;
    g.fn_ = cfg.function;
    g.cls_ = cls;

    am.getResult<ReachabilityAnalysis>(cfg);
    auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);
    const RegionalLivenessResult* regional =
        liveness ? liveness->regionalIfEnabled(cfg, am) : nullptr;

    if (!liveness || liveness->numVars == 0) return g;

    Function* fn = cfg.function;

    // Size storage for the vreg universe. nodes_ is a BitVector with one bit
    // per possible vreg; adj_ is a vector<BitVector> with one slot per vreg
    // (rows are lazy-resized to numVars on first edge in ensureNode).
    g.numVars_ = liveness->numVars;
    g.nodes_ = BitVector(g.numVars_);
    g.adj_.resize(g.numVars_);

    // 1) Discover nodes: any vreg of `cls` that's live at any program
    //    point becomes a node.
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        size_t n = blk->irBlock->instructions.size();
        for (size_t i = 0; i <= n; ++i) {
            forEachLiveVReg(*liveness, regional, blk.get(), i, [&](VReg reg) {
                if (!x64::isVirtualReg(reg)) return;
                if (!inClass(reg, cls, fn)) return;
                g.ensureNode(reg);
            });
        }
    }

    // 1b) Defs that never appear in any liveness bitvector — i.e. dead
    // results that no later instruction reads — STILL need a node so
    // the colorer assigns them a physreg. Otherwise the IR emitter
    // sees a leftover virtual operand and the runtime crashes on it.
    // (DCE catches most of these but only when DCE is enabled
    // by the active opt level; a register allocator can't rely on a
    // pre-pass it doesn't own. They're trivial to color — no
    // interferences — so the cost is essentially zero.)
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& instr : blk->irBlock->instructions) {
            VReg def = InstrAccess::getDef(instr);
            if (!x64::isVirtualReg(def)) continue;
            if (!inClass(def, cls, fn)) continue;
            g.ensureNode(def);
        }
    }

    // 2) Add edges: at each program point, every pair of co-live
    //    nodes-of-class forms an edge.
    //
    // Plus a crucial extra rule for *dead defs*: the def at instr i
    // must interfere with everything in liveBefore[i+1] (= values
    // that need to survive past i). Standard liveness drops a vreg
    // from `live` the moment its last use is past, and a vreg with
    // ZERO uses never enters `live` at all — yet the instruction
    // physically writes a register, clobbering whatever lived there.
    // If we don't add this edge set, the colorer happily assigns the
    // dead-def vreg to a physreg currently holding a live value, the
    // MOV is still emitted, and the live value is silently destroyed
    // (e.g. an unused `old_count = m.count` load coloured to RAX while RAX
    // holds the next call's argument).
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        size_t n = blk->irBlock->instructions.size();
        VRegList live;
        for (size_t i = 0; i <= n; ++i) {
            live.clear();
            forEachLiveVReg(*liveness, regional, blk.get(), i, [&](VReg reg) {
                if (!x64::isVirtualReg(reg)) return;
                if (!inClass(reg, cls, fn)) return;
                live.push_back(reg);
            });
            // All pairs in `live` interfere.
            for (size_t a = 0; a < live.size(); ++a) {
                for (size_t b = a + 1; b < live.size(); ++b) {
                    g.addEdge(live[a], live[b]);
                }
            }

            // Dead-def edges: for the def at instr i (i.e., the
            // instruction whose program point is liveBefore[i+1]), add
            // an interference edge to everything in `live` here at
            // i+1. Skip when i == n (no instruction at the trailing
            // boundary).
            //
            // Parallel-copy members get NO dead-def edges (gated by
            // ifrules::participatesInDeadDefEdges). SsaLiveness stamps the
            // pre-run live set at every interior position (correct parallel
            // semantics -- dsts only appear post-run), which would otherwise
            // make each intermediate dst look "dead" and add spurious
            // dst<->src edges across the run. The pair-loop at the position
            // AFTER the run (where all dsts are live) already adds the
            // dst<->external and dst<->dst edges that this step would
            // otherwise produce.
            if (i < n && ifrules::participatesInDeadDefEdges(
                            blk->irBlock->instructions[i])) {
                VReg def = InstrAccess::getDef(blk->irBlock->instructions[i]);
                // Only fix the dead case: if `def` is already in the
                // future `live` set we'll re-visit it next iteration
                // and the pair-loop above will cover its edges. We
                // care here about vregs that the standard liveness
                // drops on the floor.
                if (x64::isVirtualReg(def) && inClass(def, cls, fn) &&
                    !isLiveVReg(*liveness, regional, blk.get(), i + 1, def)) {
                    forEachLiveVReg(*liveness, regional, blk.get(), i + 1, [&](VReg other) {
                        if (!x64::isVirtualReg(other)) return;
                        if (!inClass(other, cls, fn)) return;
                        g.addEdge(def, other);
                    });
                }
            }

            // ARITH_RM early-clobber edges (ifrules::forEachEarlyClobberSource).
            // Cost only the rare rd==base coalescing; correctness first. See
            // the shared rule's comment for the lowering rationale.
            if (i < n) {
                const Instruction& in = blk->irBlock->instructions[i];
                if (x64::isVirtualReg(in.rd) && inClass(in.rd, cls, fn)) {
                    ifrules::forEachEarlyClobberSource(in, [&](VReg src) {
                        if (x64::isVirtualReg(src) && inClass(src, cls, fn))
                            g.addEdge(in.rd, src);
                    });
                }
            }
        }
    }

    // 2b) Phi-parallel-group edges: all PHI results in a block are
    //     evaluated as one parallel copy at block entry (each incoming
    //     edge carries one copy per phi into that phi's assigned
    //     register). Two phis sharing a physical register make that
    //     per-edge copy ill-formed -- both copies target the same dest,
    //     and SSA-destruction's dup-dest resolution keeps a different
    //     one per edge, corrupting the live phi with a sibling's value.
    //     Live phis already interfere pairwise via the co-live loop
    //     above; a DEAD phi (no uses) never enters any live set and the
    //     dead-def rule only reaches values live *before* the next phi,
    //     never the sibling phi's own (defined, not live-in) result. So
    //     same-block phi results must be made to interfere explicitly
    //     (else a full unroll's dead loop-index merge phi can alias the
    //     live reduction phi, and the return reads the index, not the sum).
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        VRegList phiDefs;
        for (const Instruction& instr : blk->irBlock->instructions) {
            if (instr.op != OpRegistry::PHI) continue;
            VReg def = instr.rd;
            if (!x64::isVirtualReg(def) || !inClass(def, cls, fn)) continue;
            phiDefs.push_back(def);
        }
        for (size_t a = 0; a < phiDefs.size(); ++a)
            for (size_t b = a + 1; b < phiDefs.size(); ++b)
                g.addEdge(phiDefs[a], phiDefs[b]);
    }

    if (cfgDebugActive()) {
        CFG_DEBUG_PRINT("InterferenceGraph",
                        "%s class=%s: %zu nodes, %zu edges\n",
                        cfg.function->name.c_str(),
                        cls == RegFile::XMM ? "xmm" : "gpr",
                        g.numNodes(), g.numEdges());
    }

    return g;
}

ifrules::CopyValues ifrules::buildCopyValues(const CFG& cfg) {
    CopyValues cv;
    const Function* fn = cfg.function;
    if (!fn) return cv;
    cv.fn = fn;

    // Defs per vreg, saturating at 2: only "exactly one" is asked.
    std::vector<uint8_t> defs;
    auto noteDef = [&](VReg v) {
        if (!x64::isVirtualReg(v)) return;
        const size_t i = v.num();
        if (i >= defs.size()) defs.resize(i + 1, 0);
        if (defs[i] < 2) ++defs[i];
    };
    for (VReg p : fn->paramVirtRegs) noteDef(p);   // the entry value is a def
    noteDef(fn->hiddenRetPtrVReg);
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) noteDef(InstrAccess::getDef(in));
    }
    auto singleDef = [&](VReg v) {
        const size_t i = v.num();
        return i < defs.size() && defs[i] == 1;
    };

    // A union-find over register NUMBERS (every index, registers or not); only a real copy's
    // source, always a virtual register, becomes a VReg again (cv.root below).
    std::vector<uint32_t> parent(defs.size());
    for (size_t i = 0; i < parent.size(); ++i) parent[i] = static_cast<uint32_t>(i);
    size_t fpMoves = 0;   // movsd / movss sharing their source's value (valueCopySource)
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            // NOT a parallel copy: CssaIsolate's isolation copies exist so the phi can be
            // coloured apart from the source; sharing the source's register undoes that and
            // pushes the phi off its web (binary_search's `k`: +1.2%, a phi.split per exit).
            if (in.hasFlag(FLAG_PARALLEL_COPY)) continue;
            const VReg src = InstrAccess::valueCopySource(*fn, in);
            if (src == NO_REG || !singleDef(in.rd) || !singleDef(src)) continue;
            parent[in.rd.num()] = src.num();
            if (in.op == Op::MOVSD_RR || in.op == Op::MOVSS_RR) ++fpMoves;
        }
    }
    if (fpMoves)
        CFG_DEBUG_PRINT("InterferenceGraph", "%s: %zu FP register move(s) share their source's value\n",
                        fn->name.c_str(), fpMoves);

    // Each copy points at a def that dominates it, so the chains are acyclic; a cycle
    // means a use ahead of its only def.
    cv.root.assign(parent.size(), NO_REG);
    for (size_t v = 0; v < parent.size(); ++v) {
        uint32_t r = static_cast<uint32_t>(v);
        size_t steps = 0;
        while (parent[r] != r) {
            if (++steps > parent.size())
                throw std::runtime_error(std::string("buildCopyValues: copy cycle through v") +
                                         std::to_string(v) + " in " + fn->name.c_str());
            r = parent[r];
        }
        for (uint32_t x = static_cast<uint32_t>(v); parent[x] != r; ) {
            const uint32_t next = parent[x];
            parent[x] = r;
            x = next;
        }
        if (r != v) cv.root[v] = fn->vregOf(VRegId{r});
    }
    return cv;
}

void InterferenceGraph::ensureNode(VReg v) {
    if (v.num() >= numVars_) return;  // defensive
    if (nodes_.test(v.num())) return;                       // already initialised
    nodes_.set(v.num());
    adj_[v.num()] = BitVector(numVars_);
}

void InterferenceGraph::addEdge(VReg u, VReg v) {
    if (u == v) return;  // self-loops don't model interference.
    ensureNode(u);
    ensureNode(v);
    adj_[u.num()].set(v.num());
    adj_[v.num()].set(u.num());
}

const BitVector& InterferenceGraph::neighbors(VReg v) const {
    if (v.num() >= numVars_) return emptyBitVector();
    return adj_[v.num()];
}

bool InterferenceGraph::interferes(VReg u, VReg v) const {
    if (u.num() >= numVars_) return false;
    return adj_[u.num()].test(v.num());
}

VReg InterferenceGraph::nodeReg(size_t bit) const {
    return fn_->regOf(VRegId{static_cast<uint32_t>(bit)});
}

size_t InterferenceGraph::numEdges() const {
    size_t total = 0;
    for (const auto& row : adj_) total += row.count();
    return total / 2;  // each edge counted twice in adjacency.
}

// ============================================================================
// Chordality validator
// ============================================================================
//
// A graph is chordal iff there exists a Perfect Elimination Ordering
// (PEO) — a node order v_1, v_2, ..., v_n such that, for each v_i, the
// set of neighbors of v_i appearing later in the order forms a clique.
//
// We approximate chordality by trying a greedy elimination order
// (heuristic: lowest-degree-first / Tarjan-Yannakakis MCS) and
// checking that every node's "later neighbors" form a clique. If the
// check holds for SOME order, the graph is chordal.
//
// For the SSA case, reverse RPO of vreg defs is a valid PEO (Hack
// Theorem 3.1). The verifier here is independent of that — it tries
// MCS (Maximum Cardinality Search) and verifies. This catches bugs
// in SSA construction or live-range computation that would manifest
// as a non-chordal graph.

VRegList maxCardinalityOrder(const InterferenceGraph& g) {
    VRegList mcsOrder;
    const size_t N = g.numNodes();
    if (N == 0) return mcsOrder;
    mcsOrder.reserve(N);

    // PHORM_OLD_PEO -- A/B knob: an O(V^2) hash-order MCS. Kept as a permanent
    // regression probe (tools/bench_peo_ab.bat toggles it) so the bucket-MCS
    // tie-break's effect on coalescing/codegen vs that order stays measurable
    // (runtime-neutral: the static MOV-count delta is off the hot path). Off the
    // default path, so zero production cost.
    if (kOldPeo) {
        VRegSet remaining;
        g.nodes().forEachSetBit([&](size_t b) {
            remaining.insert(g.nodeReg(b));
        });
        size_t maxV = 0;
        for (VReg v : remaining) maxV = std::max(maxV, static_cast<size_t>(v.num()));
        VRegToU32 weight(maxV + 1, 0u);
        while (!remaining.empty()) {
            VReg picked = NO_REG; int64_t bestW = -1;
            for (VReg v : remaining) {
                int64_t w = static_cast<int64_t>(weight[v.num()]);
                if (w > bestW) { bestW = w; picked = v; }
            }
            if (picked == NO_REG) break;
            remaining.erase(picked);
            mcsOrder.push_back(picked);
            g.neighbors(picked).forEachSetBit([&](size_t b) {
                VReg n = g.nodeReg(b);
                if (remaining.count(n)) weight[n.num()]++;
            });
        }
        return mcsOrder;
    }

    // Bucket-MCS: maintain buckets keyed by current cardinality (count of
    // already-selected neighbours); repeatedly take a node from the highest
    // non-empty bucket and bump each still-unselected neighbour up one bucket.
    // O(V+E), where scanning all remaining nodes for the max is O(V^2) and
    // dominates SpillColor/Sweep/PhiAlignColor on large low-pressure functions.
    //
    // SSA interference graphs are chordal (Hack Thm 3.1), so EVERY MCS tie-
    // break yields a valid PEO, and the integrated colourer is order-robust.
    // So any deterministic tie-break is sound -- we use plain vector buckets
    // with lazy deletion (a node bumped to a higher bucket leaves a stale entry
    // behind, skipped on pop). Nodes are seeded in ascending VReg order for a
    // reproducible PEO (an unordered_set walk would be hash-order).
    uint32_t maxV = 0;
    g.nodes().forEachSetBit([&](size_t b) {
        uint32_t v = static_cast<uint32_t>(b);
        if (v > maxV) maxV = v;
    });
    const size_t SZ = static_cast<size_t>(maxV) + 1;

    VRegToU32 weight(SZ, 0u);
    std::vector<uint8_t> live(SZ, 0);         // 1 = node, still unselected
                                              // (no typedef -- distinct semantic from VReg-keyed maps)

    // BitVector::forEachSetBit already yields bits in ascending order, so the
    // seed is sorted by construction -- no separate std::sort needed.
    VRegList seed;
    g.nodes().forEachSetBit([&](size_t b) {
        seed.push_back(g.nodeReg(b));
    });
    for (VReg v : seed) live[v.num()] = 1;

    std::vector<VRegList> buckets(1);
    buckets[0] = std::move(seed);             // all weight 0, ascending
    int curMax = 0;

    for (size_t cnt = 0; cnt < N; ++cnt) {
        VReg pick = NO_REG;
        while (curMax >= 0) {
            auto& b = buckets[curMax];
            while (!b.empty()) {
                VReg c = b.back();
                if (live[c.num()] && weight[c.num()] ==static_cast<uint32_t>(curMax)) { pick = c; break; }
                b.pop_back();                 // stale (selected or re-bucketed)
            }
            if (pick != NO_REG) break;
            --curMax;                         // bucket exhausted
        }
        if (pick == NO_REG) break;            // defensive -- all selected
        buckets[curMax].pop_back();
        live[pick.num()] = 0;
        mcsOrder.push_back(pick);
        g.neighbors(pick).forEachSetBit([&](size_t b) {
            VReg n = g.nodeReg(b);
            if (n.num() >= SZ || !live[n.num()]) return;
            uint32_t nw = ++weight[n.num()];
            if (static_cast<size_t>(nw) >= buckets.size())
                buckets.resize(static_cast<size_t>(nw) + 1);
            buckets[nw].push_back(n);
            if (static_cast<int>(nw) > curMax) curMax = static_cast<int>(nw);
        });
    }
    return mcsOrder;
}

std::string verifyChordality(const InterferenceGraph& g) {
    // The MCS order, reversed, is a candidate PEO; verify it.
    VRegList order = maxCardinalityOrder(g);
    if (order.empty()) return {};
    std::reverse(order.begin(), order.end());

    // Verify: for each v at position i, the neighbors of v that appear
    // AFTER position i must form a clique.
    VRegMap<size_t> pos;
    for (size_t i = 0; i < order.size(); ++i) pos[order[i]] = i;

    for (size_t i = 0; i < order.size(); ++i) {
        VReg v = order[i];
        VRegList later;
        g.neighbors(v).forEachSetBit([&](size_t b) {
            VReg n = g.nodeReg(b);
            auto it = pos.find(n);
            if (it != pos.end() && it->second > i) {
                later.push_back(n);
            }
        });
        for (size_t a = 0; a < later.size(); ++a) {
            for (size_t b = a + 1; b < later.size(); ++b) {
                if (!g.interferes(later[a], later[b])) {
                    std::ostringstream err;
                    err << "verifyChordality: PEO violation at v"
                        << static_cast<int>(v.num()) << " — later neighbors v"
                        << static_cast<int>(later[a].num()) << " and v"
                        << static_cast<int>(later[b].num())
                        << " do not interfere (not a clique)";
                    return err.str();
                }
            }
        }
    }
    return {};
}

