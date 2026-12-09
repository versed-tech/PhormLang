#include <transphorm/cfg/transforms/recon_equiv.h>

#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/cfg_access.h>   // sweepToFixpoint
#include <transphorm/cfg/verify.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>


VReg reconOrigOf(const VRegToVReg& freshToOrig, VReg v) {
    // Chase transitively: a remat clone maps (remat) to the value it
    // recomputes, which itself may map (rename) to a further original.
    for (int guard = 0; guard < 100000; ++guard) {
        auto it = freshToOrig.find(v);
        if (it == freshToOrig.end() || it->second == v) break;
        v = it->second;
    }
    return v;
}

PreSpillSnapshot snapshotPreSpill(const CFG& cfg) {
    CFG_PASS_TIME("Verify::ReconSnapshot");
    PreSpillSnapshot s;
    const size_t n = cfg.numBlocks();
    s.ir.assign(n, {});
    s.preds.assign(n, {});
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || blk->id >= n) continue;
        s.ir[blk->id] = blk->irBlock->instructions;
        s.preds[blk->id].assign(blk->predecessors.begin(), blk->predecessors.end());
    }
    return s;
}

PhiSnapshot snapshotPhis(const CFG& cfg) {
    PhiSnapshot out;
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const auto& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) break;   // phis lead the block
            if (in.rd == NO_REG) continue;
            PhiRecord rec{in.rd, {}};
            for (size_t p = 0; p < blk->predecessors.size() && p < in.callArgs.size(); ++p)
                rec.argFrom[blk->predecessors[p]] = in.callArgs[p];
            out[blk.get()].push_back(std::move(rec));
        }
    }
    return out;
}

VReg argFromEdge(const PhiRecord& phi, const CFGBlock* p) {
    while (p) {
        auto it = phi.argFrom.find(p);
        if (it != phi.argFrom.end()) return it->second;
        p = p->predecessors.size() == 1 ? p->predecessors[0] : nullptr;
    }
    return NO_REG;
}

void verifySpillSlotValues(CFG& cfg, const PhiSnapshot& phis, const VRegToVReg& freshToOrig,
                           const std::unordered_map<VReg, int32_t>& entrySlots,
                           const char* phaseTag) {
    CFG_PASS_TIME("Verify::SpillSlotValues");
    using SlotValues = std::unordered_map<int32_t, std::set<VReg>>;
    auto orig = [&](VReg v) { return reconOrigOf(freshToOrig, v); };
    const size_t nb = cfg.numBlocks();
    std::vector<SlotValues> in(nb), out(nb);
    std::vector<bool> known(nb, false);

    // What `p`'s out-state guarantees on entry to `b`: the phis rename along the edge.
    auto acrossEdge = [&](CFGBlock* p, CFGBlock* b) -> SlotValues {
        SlotValues st = out[p->id];
        auto pit = phis.find(b);
        if (pit == phis.end()) return st;
        for (const PhiRecord& phi : pit->second) {
            const VReg arg = argFromEdge(phi, p);
            if (arg == NO_REG) continue;
            const VReg a = orig(arg);
            for (auto& [slot, held] : st)
                if (held.count(a)) held.insert(orig(phi.rd));
        }
        return st;
    };
    // PHORM_RECON_TRACE names a function whose findings are EXPLAINED: what each incoming
    // edge guarantees for the slot, and every store into it with the original it carries --
    // which is what says which path lost the value, rather than only that one did.
    static const std::string trEnv = kReconTrace.asStr();
    const bool traceFn = !trEnv.empty() && cfg.function &&
                         std::string(cfg.function->name.c_str()).find(trEnv) != std::string::npos;
    auto heldText = [&](const SlotValues& st, int32_t slot) -> std::string {
        auto it = st.find(slot);
        if (it == st.end()) return " (absent)";
        std::string s;
        for (VReg v : it->second) s += " v" + std::to_string(static_cast<int>(v.num()));
        return s.empty() ? std::string(" (empty)") : s;
    };
    std::function<SlotValues(CFGBlock*, CFGBlock*)> edgeOf;
    auto explain = [&](CFGBlock* b, int32_t slot) {
        fprintf(stderr, "[SLOTVAL] %s: slot %d at entry of %s\n",
                cfg.function->name.c_str(), (int)slot, blockId(b).c_str());
        for (CFGBlock* p : b->predecessors) {
            if (!p) continue;
            fprintf(stderr, "[SLOTVAL]   from %s%s:%s\n", blockId(p).c_str(),
                    known[p->id] ? "" : " (never reached)",
                    known[p->id] ? heldText(edgeOf(p, b), slot).c_str() : "");
        }
        for (auto& bp : cfg.blocks) {
            const CFGBlock* sb = bp.get();
            if (!sb->irBlock) continue;
            const auto& ins = sb->irBlock->instructions;
            for (size_t k = 0; k < ins.size(); ++k)
                if (ins[k].op == OpRegistry::SPILL && ins[k].spillSlot() == slot)
                    fprintf(stderr, "[SLOTVAL]   store %s[%zu]: v%d (orig v%d)\n",
                            blockId(sb).c_str(), k, static_cast<int>(ins[k].rs1.num()), static_cast<int>(orig(ins[k].rs1).num()));
        }
        for (auto& bp : cfg.blocks) {
            CFGBlock* sb = bp.get();
            if (!sb->irBlock || !known[sb->id]) continue;
            std::string preds;
            for (CFGBlock* p : sb->predecessors) if (p) preds += " " + blockId(p);
            fprintf(stderr, "[SLOTVAL]   in %s:%s   <-%s\n", blockId(sb).c_str(),
                    heldText(in[sb->id], slot).c_str(), preds.c_str());
        }
    };
    auto transfer = [&](CFGBlock* b, SlotValues st, bool report) -> SlotValues {
        const auto& ins = b->irBlock->instructions;
        for (size_t k = 0; k < ins.size(); ++k) {
            const Instruction& x = ins[k];
            if (x.op == OpRegistry::SPILL) { st[x.spillSlot()] = {orig(x.rs1)}; continue; }
            if (x.op != OpRegistry::RELOAD || !report) continue;
            const VReg want = orig(x.rd);
            auto it = st.find(x.spillSlot());
            if (it != st.end() && it->second.count(want)) continue;
            std::string held;
            if (it != st.end())
                for (VReg v : it->second) held += " v" + std::to_string(static_cast<int>(v.num()));
            phorm_verify::record(std::string("spill-slot-value/") + (phaseTag ? phaseTag : ""),
                cfg.function ? cfg.function->name.c_str() : "?",
                blockId(b) + "[" + std::to_string(k) + "]", "spill-slot-value",
                "RELOAD of v" + std::to_string(static_cast<int>(want.num())) + " (as v" +
                std::to_string(static_cast<int>(x.rd.num())) + ") from slot " + std::to_string(x.spillSlot()) +
                ", which is only guaranteed to hold {" +
                (held.empty() ? std::string(" nothing") : held) + " }");
            if (traceFn) explain(b, x.spillSlot());
        }
        return st;
    };
    edgeOf = acrossEdge;

    sweepToFixpoint(cfg, [&](CFGBlock* b) {
        SlotValues st;
        bool any = false;
        if (b == cfg.entry) {
            for (const auto& [v, slot] : entrySlots) st[slot].insert(orig(v));
            any = true;
        }
        const bool renames = phis.count(b) != 0;
        SlotValues renamed;
        for (CFGBlock* p : b->predecessors) {
            if (!p || !p->reachable || !known[p->id]) continue;
            // Without phis an edge hands over p's out-state as it is.
            if (renames) renamed = acrossEdge(p, b);
            if (!any) {
                if (renames) st = std::move(renamed);
                else st = out[p->id];
                any = true;
                continue;
            }
            const SlotValues& e = renames ? renamed : out[p->id];
            for (auto it = st.begin(); it != st.end(); ) {
                auto f = e.find(it->first);
                if (f == e.end()) { it = st.erase(it); continue; }
                std::set<VReg> both;
                for (VReg v : it->second) if (f->second.count(v)) both.insert(v);
                it->second = std::move(both);
                ++it;
            }
        }
        if (!any) return false;
        SlotValues o = transfer(b, st, false);
        if (known[b->id] && o == out[b->id] && st == in[b->id]) return false;
        out[b->id] = std::move(o);
        in[b->id] = std::move(st);
        known[b->id] = true;
        return true;
    });
    for (auto& bp : cfg.blocks) {
        CFGBlock* b = bp.get();
        if (!b->reachable || !b->irBlock || !known[b->id]) continue;
        transfer(b, in[b->id], true);
    }
}

// The set of genuine definitions a value can carry, following its value edges (phi
// operands, moves, reloads) to the leaves. Every member of a cycle reaches the same
// set, so the sets are computed per strongly connected component: Tarjan's algorithm
// finishes a component after every component it reaches, so a component's set is its
// members' own leaves plus the sets of the components they reach, computed once.
struct ReconLeafExpansion {
    // Appends v's value edges to `succ` and its own leaves to `leaves`.
    std::function<void(VReg, std::vector<VReg>&, std::set<int64_t>&)> edges;
    std::unordered_map<VReg, size_t> comp;
    std::deque<std::set<int64_t>> sets;   // a deque: a returned reference survives later calls

    const std::set<int64_t>& of(VReg root) {
        auto done = comp.find(root);
        if (done != comp.end()) return sets[done->second];
        struct Node { size_t index = 0, low = 0, next = 0; std::set<int64_t> acc; std::vector<VReg> succ; };
        std::unordered_map<VReg, Node> nodes;   // element references survive rehashing
        std::vector<VReg> stack, path;
        size_t counter = 0;
        auto open = [&](VReg v) {
            Node& n = nodes[v];
            n.index = n.low = counter++;
            edges(v, n.succ, n.acc);
            stack.push_back(v);
            path.push_back(v);
        };
        open(root);
        while (!path.empty()) {
            const VReg v = path.back();
            Node& n = nodes.at(v);
            if (n.next < n.succ.size()) {
                const VReg w = n.succ[n.next++];
                auto c = comp.find(w);
                if (c != comp.end()) { n.acc.insert(sets[c->second].begin(), sets[c->second].end()); continue; }
                auto seen = nodes.find(w);
                if (seen == nodes.end()) { open(w); continue; }
                n.low = std::min(n.low, seen->second.index);   // visited, unfinished: on the stack
                continue;
            }
            path.pop_back();
            if (n.low == n.index) {
                const size_t id = sets.size();
                sets.emplace_back();
                VReg m;
                do {
                    m = stack.back();
                    stack.pop_back();
                    const Node& mn = nodes.at(m);
                    sets[id].insert(mn.acc.begin(), mn.acc.end());
                    comp[m] = id;
                } while (m != v);
            }
            if (!path.empty()) {
                Node& parent = nodes.at(path.back());
                auto c = comp.find(v);
                if (c != comp.end()) parent.acc.insert(sets[c->second].begin(), sets[c->second].end());
                else parent.low = std::min(parent.low, n.low);
            }
        }
        return sets[comp.at(root)];
    }
};

// ============================================================================
// Reconstruction-equivalence verifier (PHORM_VERIFY).
//
// Ground truth: the IR snapshotted at the spill pass's ENTRY (strict SSA, no
// SPILL/RELOAD). Equivalence is checked by `expand`: the set of REAL (non-phi,
// non-spill, non-reload) pre-def-ids a value can carry, following phi operands
// and reloads/copies TRANSPARENTLY and terminating at real defs (loop-safe — real
// defs end the chain; ReconLeafExpansion handles phi cycles). For each REAL post instruction
// (matched 1:1 to its pre-spill counterpart by real-instruction ordinal, since
// spilling/reconstruction only INSERT phis/spills/reloads and never reorder real
// instructions), every operand's post `expand` must equal its pre `expand`. A
// real-def-id is the stable original vreg (origOf), so a remat clone maps to the
// original it recomputes and a renamed name maps to its pre-rename original.
// The verifier's state, and its steps as methods (verifyReconstructionEquivalence below is
// the driver). Members are the original function's locals under their original names.
struct ReconEquivRun {
    CFG& cfg;
    const PreSpillSnapshot& snap;
    const VRegToVReg& freshToOrig;
    const std::vector<InstrVec>& preSpill;
    std::string fname{};
    std::string phase{};
    size_t nb{};
    bool TR{};
    std::unordered_map<VReg, std::pair<size_t, size_t>> preDef{};     // V -> (b, preIdx)
    std::vector<std::vector<size_t>> preNoDefGen{};
    std::unordered_map<VReg, std::pair<size_t, size_t>> defLoc{};     // F -> (b, postIdx)
    std::vector<std::vector<size_t>> postNoDefGen{};
    ReconLeafExpansion preX{};
    ReconLeafExpansion postX{};
    int flagged{};

    VReg origOf(VReg v) const;
    std::string lbl(size_t b) const;
    void buildDefMaps();
    void traceGenuine();
    void collectFromTail(size_t pb, int32_t S, std::set<VReg>& out, std::set<size_t>& seen);
    std::set<VReg> reachingSlotSources(size_t b, size_t idx, int32_t S);
    void memPhiEdgeSources(VReg phiRd, size_t b, size_t k, std::vector<VReg>& out);
    void wireExpansions();
    std::set<int64_t> memPhiEdgeExpand(VReg phiRd, size_t b, size_t k);
    void dumpPostChain(VReg F, int depth);
    void compareOps(const Instruction& preI, const Instruction& postI, size_t b, size_t postIdx);
    void checkMatchedInstrs();
    void checkPhiEdges();
};

// "genuine" = a real computation/store -- NOT a value-transparent reg-reg
// move/copy, phi, spill or reload. Spilling / CssaIsolate / reconstruction
// only INSERT phis/spills/reloads/copies (never a genuine instr, never
// reorder them), so the k-th genuine instruction of a block is the SAME
// instruction pre and post -> a STABLE (block, genuineOrdinal) identity.
// Moves/reloads/phis are followed TRANSPARENTLY by `expand` to their source. A NOP computes
// nothing and the allocator's stages change how many there are, so counting one would shift
// the def-less ordinals onto the wrong store.
bool isGenuine(const Instruction& in) {
    return in.op != OpRegistry::PHI && in.op != OpRegistry::SPILL && in.op != OpRegistry::RELOAD &&
           in.op != OpRegistry::NOP && !isRegToRegMove(in.op);
}

std::string fmtSet(const std::set<int64_t>& s) {
    std::ostringstream o; o << "{";
    for (int64_t d : s) o << " v" << d;
    o << " }"; return o.str();
}

// origOf: the pre-spill (original) vreg a name reconstructs. STABLE identity
// that survives spill/remat insertion (positional ordinals don't -- remat
// inserts genuine MOV_RIs). A genuine def's identity is origOf(its def vreg).
VReg ReconEquivRun::origOf(VReg v) const { return reconOrigOf(freshToOrig, v); }

// Index-keyed wrapper over `blockId`: this pass addresses blocks by their
// position in cfg.blocks, so a trace site holds an index, not a pointer.
// The two agree -- CFG::getBlock(id) indexes blocks[id] -- so the id
// blockId appends is that same number, and no site needs to print it twice.
std::string ReconEquivRun::lbl(size_t b) const {
    return b < cfg.blocks.size() ? blockId(cfg.blocks[b].get()) : std::string("?");
}

void ReconEquivRun::buildDefMaps() {
    // Pre-spill: V -> its defining instruction; no-def genuine instrs in order
    // (stores/cmp -- these are NOT remat-duplicated, so the k-th matches 1:1).
    preNoDefGen.resize(nb);
    for (size_t b = 0; b < nb; ++b) {
        for (size_t i = 0; i < preSpill[b].size(); ++i) {
            const Instruction& in = preSpill[b][i];
            const VReg d = InstrAccess::getDef(in);
            if (x64::isVirtualReg(d)) preDef[d] = {b, i};
            else if (isGenuine(in)) preNoDefGen[b].push_back(i);
        }
    }

    // Post: def location of every name; no-def genuine instrs in order.
    postNoDefGen.resize(nb);
    for (auto& bp : cfg.blocks) {
        if (!bp->reachable) continue;
        const size_t b = bp->id;
        auto& ins = bp->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const VReg d = InstrAccess::getDef(ins[i]);
            // defLoc indexes the POST (current) IR via cfg.blocks[b] (full-size),
            // so it MUST cover critical-edge SPLIT blocks (id >= nb) too. A vreg
            // defined inside a SpilledPhiLower/PhiDestruct split block (e.g. the
            // per-edge `RELOAD slot=S` that feeds the spilled-phi slot store) is
            // otherwise absent from defLoc, so postX expands it to {} and the
            // slot expansion silently drops that edge's value -> a FALSE
            // "reconstruct-wrong-reaching". (reachingSlotSources already walks
            // split blocks structurally; defLoc was the missing half.)
            if (x64::isVirtualReg(d)) defLoc[d] = {b, i};
            // postNoDefGen is sized `nb`; only original blocks index it.
            else if (isGenuine(ins[i]) && b < nb) postNoDefGen[b].push_back(i);
        }
    }
}

void ReconEquivRun::traceGenuine() {
    for (size_t b = 0; b < nb; ++b) {
        // pre-spill genuine instrs of block b
        size_t pr = 0;
        for (size_t i = 0; i < preSpill[b].size(); ++i)
            if (isGenuine(preSpill[b][i]))
                fprintf(stderr, "[GEN] PRE  %s:r%zu op=%d def=v%d rs1=v%d rs2=v%d\n",
                        lbl(b).c_str(), pr++, (int)preSpill[b][i].op,
                        static_cast<int>(InstrAccess::getDef(preSpill[b][i]).num()),
                        static_cast<int>(preSpill[b][i].rs1.num()), static_cast<int>(preSpill[b][i].rs2.num()));
        if (b < cfg.blocks.size() && cfg.blocks[b]->reachable) {
            auto& pins = cfg.blocks[b]->irBlock->instructions;
            size_t qr = 0;
            for (size_t i = 0; i < pins.size(); ++i)
                if (isGenuine(pins[i]))
                    fprintf(stderr, "[GEN] POST %s:r%zu op=%d def=v%d rs1=v%d rs2=v%d\n",
                            lbl(b).c_str(), qr++, (int)pins[i].op,
                            static_cast<int>(InstrAccess::getDef(pins[i]).num()),
                            static_cast<int>(pins[i].rs1.num()), static_cast<int>(pins[i].rs2.num()));
        }
    }
}

// All SPILL sources of slot S that REACH a read at (b, idx) -- the reaching
// definitions of the memory slot. A single dominating-spill chase under-
// approximates a MEMORY-RESIDENT PHI: SpilledPhiLower lowers a spilled phi
// to a slot written by one SPILL per phi operand (initial value at entry,
// loop update in the body), none of which dominates a post-loop read, so
// the dominating-spill walk only finds the initial operand. Backward CFG
// walk instead: within a block the first SPILL of S scanning backward is
// the UNIQUE in-block reaching def (straight-line); if none precedes the
// read, the value arrives through predecessors -- recurse into each, scanning
// its full tail. `seen` guards loop back-edges. The START block is NOT
// pre-seeded into `seen`, so a loop back-edge can still scan its tail (a
// value spilled later in the same block reaches the read on the next
// iteration). Returns the union over all reaching paths.
void ReconEquivRun::collectFromTail(size_t pb, int32_t S, std::set<VReg>& out,
                                    std::set<size_t>& seen) {
    if (!seen.insert(pb).second) return;
    auto& ins = cfg.blocks[pb]->irBlock->instructions;
    for (size_t j = ins.size(); j-- > 0; )
        if (ins[j].op == OpRegistry::SPILL && ins[j].spillSlot() == S &&
            x64::isVirtualReg(ins[j].rs1)) {
            if (TR) fprintf(stderr,
                "      [REACH-tail] %s slot=%d -> SPILL v%d (this path's def)\n",
                lbl(pb).c_str(), (int)S, static_cast<int>(ins[j].rs1.num()));
            out.insert(ins[j].rs1);
            return;                          // first spill backward = this path's def
        }
    if (TR) fprintf(stderr,
        "      [REACH-tail] %s slot=%d -> no in-block SPILL, recurse %zu preds\n",
        lbl(pb).c_str(), (int)S, cfg.blocks[pb]->predecessors.size());
    for (CFGBlock* p : cfg.blocks[pb]->predecessors)
        if (p && p->reachable) collectFromTail(p->id, S, out, seen);
}

std::set<VReg> ReconEquivRun::reachingSlotSources(size_t b, size_t idx, int32_t S) {
    std::set<VReg> out; std::set<size_t> seen;
    auto& ins = cfg.blocks[b]->irBlock->instructions;
    size_t start = std::min(idx, ins.size());
    bool inBlock = false;
    for (size_t j = start; j-- > 0; )                 // unique in-block reaching def
        if (ins[j].op == OpRegistry::SPILL && ins[j].spillSlot() == S &&
            x64::isVirtualReg(ins[j].rs1)) {
            out.insert(ins[j].rs1);
            inBlock = true;
            break;
        }
    if (!inBlock)
        for (CFGBlock* p : cfg.blocks[b]->predecessors)   // else: through predecessors
            if (p && p->reachable) collectFromTail(p->id, S, out, seen);
    if (TR) {
        std::string ps, os;
        if (!inBlock)
            for (CFGBlock* p : cfg.blocks[b]->predecessors)
                ps += blockId(p) + " ";
        for (VReg v : out) os += "v" + std::to_string(static_cast<int>(v.num())) + " ";
        fprintf(stderr,
            "    [REACH] slot=%d @%s[%zu] %s preds={ %s} -> srcs={ %s}\n",
            (int)S, lbl(b).c_str(), idx,
            inBlock ? "in-block" : "via-preds", ps.c_str(), os.c_str());
    }
    return out;
}

// A phi operand callArgs[k] that is NO_REG (memory-resident on edge k; such edges are
// materialised at the predecessor tail): the value is supplied by a `RELOAD phiRd, slot=S` at predecessor
// k's tail. Find that reload and append the slot's reaching sources at its position.
void ReconEquivRun::memPhiEdgeSources(VReg phiRd, size_t b, size_t k, std::vector<VReg>& out) {
    auto& preds = cfg.blocks[b]->predecessors;
    if (k >= preds.size()) return;
    CFGBlock* p = preds[k];
    if (!p || !p->reachable) return;
    auto& pins = p->irBlock->instructions;
    for (size_t j = pins.size(); j-- > 0; )
        if (pins[j].op == OpRegistry::RELOAD && pins[j].rd == phiRd) {
            for (VReg X : reachingSlotSources(p->id, j, pins[j].spillSlot()))
                if (x64::isVirtualReg(X)) out.push_back(X);
            break;                           // the edge's reload for this phi
        }
}

// expand: set of REAL pre-def-ids a value can carry (phis/reloads transparent).
void ReconEquivRun::wireExpansions() {
    preX.edges = [this](VReg V, std::vector<VReg>& succ, std::set<int64_t>& leaves) {
        auto it = preDef.find(V);
        if (it == preDef.end()) return;
        const Instruction& D = preSpill[it->second.first][it->second.second];
        if (D.op == OpRegistry::PHI) {
            for (VReg op : D.callArgs) if (x64::isVirtualReg(op)) succ.push_back(op);
        } else if (isRegToRegMove(D.op)) {
            if (x64::isVirtualReg(D.rs1)) succ.push_back(D.rs1);
        } else {
            leaves.insert(static_cast<int64_t>(origOf(V).num()));   // genuine def (pre: V is original)
        }
    };
    postX.edges = [this](VReg F, std::vector<VReg>& succ, std::set<int64_t>& leaves) {
        auto it = defLoc.find(F);
        if (it == defLoc.end()) return;
        const size_t b = it->second.first, pi = it->second.second;
        const Instruction& D = cfg.blocks[b]->irBlock->instructions[pi];
        if (D.op == OpRegistry::PHI) {
            for (size_t k = 0; k < D.callArgs.size(); ++k) {
                const VReg op = D.callArgs[k];
                if (x64::isVirtualReg(op)) succ.push_back(op);
                else if (op == NO_REG) memPhiEdgeSources(F, b, k, succ);   // mem-resident edge
            }
        } else if (D.op == OpRegistry::RELOAD) {
            for (VReg X : reachingSlotSources(b, pi, D.spillSlot()))
                if (x64::isVirtualReg(X)) succ.push_back(X);
        } else if (isRegToRegMove(D.op)) {
            if (x64::isVirtualReg(D.rs1)) succ.push_back(D.rs1);
        } else {
            leaves.insert(static_cast<int64_t>(origOf(F).num()));   // genuine def
        }
    };
}

std::set<int64_t> ReconEquivRun::memPhiEdgeExpand(VReg phiRd, size_t b, size_t k) {
    std::vector<VReg> srcs;
    memPhiEdgeSources(phiRd, b, k, srcs);
    std::set<int64_t> r;
    for (VReg X : srcs) { const auto& s = postX.of(X); r.insert(s.begin(), s.end()); }
    return r;
}

// TRACE: dump F's POST def instruction + the structural `expand` chain it
// walks, so a SUBSET/disjoint post-expand reveals exactly which operand's
// chain terminates early (the structural feature the model can't follow).
void ReconEquivRun::dumpPostChain(VReg F, int depth) {
    if (depth > 12) { fprintf(stderr, "%*s...(depth cap)\n", depth*2, ""); return; }
    auto it = defLoc.find(F);
    if (it == defLoc.end()) {
        fprintf(stderr, "%*sv%d: NO DEF in post IR (orig v%d)\n",
                depth*2, "", static_cast<int>(F.num()), static_cast<int>(origOf(F).num()));
        return;
    }
    const size_t b = it->second.first, pi = it->second.second;
    const Instruction& D = cfg.blocks[b]->irBlock->instructions[pi];
    if (D.op == OpRegistry::PHI) {
        fprintf(stderr, "%*sv%d = PHI(", depth*2, "", static_cast<int>(F.num()));
        for (VReg op : D.callArgs) fprintf(stderr, "v%d ", static_cast<int>(op.num()));
        fprintf(stderr, ") @%s[%zu] origOf=v%d\n", lbl(b).c_str(), pi, static_cast<int>(origOf(F).num()));
        for (size_t k = 0; k < D.callArgs.size(); ++k) {
            const VReg op = D.callArgs[k];
            if (x64::isVirtualReg(op)) dumpPostChain(op, depth+1);
            else if (op == NO_REG) {     // mem-resident edge -> pred-tail reload
                auto& preds = cfg.blocks[b]->predecessors;
                fprintf(stderr, "%*sedge[%zu]=NO_REG (mem-resident via pred-tail RELOAD)\n",
                        (depth+1)*2, "", k);
                if (k < preds.size() && preds[k] && preds[k]->reachable) {
                    auto& pins = preds[k]->irBlock->instructions;
                    for (size_t j = pins.size(); j-- > 0; )
                        if (pins[j].op == OpRegistry::RELOAD && pins[j].rd == F) {
                            auto srcs = reachingSlotSources(preds[k]->id, j, pins[j].spillSlot());
                            fprintf(stderr, "%*spred %s RELOAD v%d slot=%d srcs={",
                                    (depth+2)*2, "", lbl(preds[k]->id).c_str(),
                                    static_cast<int>(F.num()), pins[j].spillSlot());
                            for (VReg X : srcs) fprintf(stderr, "v%d ", static_cast<int>(X.num()));
                            fprintf(stderr, "}\n");
                            for (VReg X : srcs) if (x64::isVirtualReg(X)) dumpPostChain(X, depth+3);
                            break;
                        }
                }
            }
        }
    } else if (D.op == OpRegistry::RELOAD) {
        auto srcs = reachingSlotSources(b, pi, D.spillSlot());
        fprintf(stderr, "%*sv%d = RELOAD slot=%d -> srcs={", depth*2, "", static_cast<int>(F.num()), D.spillSlot());
        for (VReg X : srcs) fprintf(stderr, "v%d ", static_cast<int>(X.num()));
        fprintf(stderr, "} @%s[%zu]\n", lbl(b).c_str(), pi);
        for (VReg X : srcs) if (x64::isVirtualReg(X)) dumpPostChain(X, depth+1);
    } else if (isRegToRegMove(D.op)) {
        fprintf(stderr, "%*sv%d = MOVE(op=%d) <- v%d @%s[%zu]\n",
                depth*2, "", static_cast<int>(F.num()), (int)D.op, static_cast<int>(D.rs1.num()), lbl(b).c_str(), pi);
        if (x64::isVirtualReg(D.rs1)) dumpPostChain(D.rs1, depth+1);
    } else {
        fprintf(stderr, "%*sv%d = GENUINE(op=%d rs1=v%d rs2=v%d) @%s[%zu] origOf=v%d\n",
                depth*2, "", static_cast<int>(F.num()), (int)D.op, static_cast<int>(D.rs1.num()),
                static_cast<int>(D.rs2.num()),
                lbl(b).c_str(), pi, static_cast<int>(origOf(F).num()));
    }
}

// Compare a matched (pre, post) instruction's operands by `expand` equality.
void ReconEquivRun::compareOps(const Instruction& preI, const Instruction& postI,
                               size_t b, size_t postIdx) {
    VRegList qu, pu;
    InstrAccess::getUses(preI, qu); InstrAccess::getUses(postI, pu);
    if (qu.size() != pu.size()) return;                  // shape changed: skip
    for (size_t u = 0; u < qu.size(); ++u) {
        const VReg V = qu[u], F = pu[u];
        if (!x64::isVirtualReg(V) || !x64::isVirtualReg(F)) continue;
        const std::set<int64_t>& pre = preX.of(V);
        const std::set<int64_t>& post = postX.of(F);
        if (pre.empty() || post.empty()) continue;       // param/undef: skip
        if (TR && (V != F || pre != post))
            fprintf(stderr, "[RECON] %s[%zu] V=v%d F=v%d pre=%s post=%s -> %s\n",
                lbl(b).c_str(), postIdx, static_cast<int>(V.num()), static_cast<int>(F.num()), fmtSet(pre).c_str(),
                fmtSet(post).c_str(), pre == post ? "OK" : "MISMATCH");
        if (TR && pre != post) {
            fprintf(stderr, "  [CHAIN @%s] post v%d def-chain:\n", phase.c_str(), static_cast<int>(F.num()));
            dumpPostChain(F, 2);
        }
        // A PHI-DEFINED ORIGINAL LEGITIMATELY CARRIES A DIFFERENT VALUE PER
        // PATH, so set EQUALITY is the wrong test for one. `pre` here is path-
        // INSENSITIVE -- preX unions every operand of the defining phi
        // whatever edge reaches this use -- while `post` is path-SENSITIVE:
        // reachingSlotSources answers what the slot actually holds HERE. So
        // comparing them flags the spiller for being MORE precise than the
        // expansion.
        //
        // Both reference compilers verify this per-EDGE, and both permit values
        // to differ at exactly one construct, a phi:
        //   * LLVM MachineVerifier -- "Only PHI-defs can take different
        //     predecessor values": `if (!IsPHI && PVNI != VNI) report(...)`,
        //     comparing per-segment value numbers per predecessor.
        //   * gcc verify_ssa -- a phi argument is checked by
        //     `verify_use (e->src, ...)`, against the predecessor of ITS OWN
        //     edge rather than the phi's block.
        // Hence the tolerance is conditioned on the original being phi-defined
        // and on `post` being a SUBSET, not a blanket "subsets are fine": a
        // foreign def (one `pre` never held) is still real wrong-epoch wiring,
        // and for a non-phi original any difference at all still is.
        const bool preIsPhi = [&]() -> bool {
            auto it = preDef.find(V);
            return it != preDef.end() &&
                   preSpill[it->second.first][it->second.second].op == OpRegistry::PHI;
        }();
        if (pre != post && preIsPhi &&
            std::includes(pre.begin(), pre.end(), post.begin(), post.end()))
            continue;
        if (pre != post) {
            ++flagged;
            std::ostringstream loc; loc << lbl(b) << "[" << postIdx << "]";
            if (!phase.empty()) loc << "@" << phase;
            std::ostringstream det;
            det << "use of original v" << static_cast<int>(V.num()) << " -> v" << static_cast<int>(F.num())
                << " preDefs=" << fmtSet(pre) << " postDefs=" << fmtSet(post)
                << " -- spill+reconstruction delivers a DIFFERENT original def"
                   " (wrong-epoch / wrong spill-reload wiring)";
            phorm_verify::record("ssa-reconstruct", fname, loc.str(),
                                 "reconstruct-wrong-reaching", det.str());
        }
    }
}

void ReconEquivRun::checkMatchedInstrs() {
    for (auto& bp : cfg.blocks) {
        if (!bp->reachable || bp->id >= nb) continue;
        const size_t b = bp->id;
        auto& ins = bp->irBlock->instructions;
        // (1) def'd genuine instrs → match to pre via origOf(def) → preDef. A remat
        //     clone matches its original (same computation; const remats have no
        //     virtual operand to compare anyway).
        for (size_t i = 0; i < ins.size(); ++i) {
            if (!isGenuine(ins[i])) continue;
            const VReg F = InstrAccess::getDef(ins[i]);
            if (!x64::isVirtualReg(F)) continue;                     // no-def handled in (2)
            auto pit = preDef.find(origOf(F));
            if (pit == preDef.end()) continue;               // no pre original: skip
            const Instruction& preI = preSpill[pit->second.first][pit->second.second];
            if (!isGenuine(preI)) continue;
            compareOps(preI, ins[i], b, i);
        }
        // (2) no-def genuine instrs (stores/cmp — preserved 1:1) → match by ordinal.
        const size_t n = std::min(preNoDefGen[b].size(), postNoDefGen[b].size());
        for (size_t k = 0; k < n; ++k)
            compareOps(preSpill[b][preNoDefGen[b][k]], ins[postNoDefGen[b][k]], b, postNoDefGen[b][k]);
    }
}

void ReconEquivRun::checkPhiEdges() {
    // (3) Per-edge phi-operand check. The set-based `expand` is edge-INSENSITIVE
    // (a phi's value set is unchanged by swapping which operand feeds which
    // predecessor), so it misses a wrong-EPOCH routing. Match a renamed-original
    // phi (its result's origOf is a pre phi AT THE SAME BLOCK) and compare operand
    // k (from predecessor k) against the pre phi's operand k. A phi reconstructing
    // a STRAIGHT-LINE value must carry that value on every edge.
    for (auto& bp : cfg.blocks) {
        if (!bp->reachable || bp->id >= nb) continue;
        const size_t b = bp->id;
        auto& ins = bp->irBlock->instructions;
        for (size_t pi = 0; pi < ins.size() && ins[pi].op == OpRegistry::PHI; ++pi) {
            const Instruction& postPhi = ins[pi];
            if (!x64::isVirtualReg(postPhi.rd)) continue;
            const VReg origV = origOf(postPhi.rd);
            auto dit = preDef.find(origV);
            if (dit == preDef.end()) continue;
            const Instruction& preI = preSpill[dit->second.first][dit->second.second];
            const bool preIsPhi = (preI.op == OpRegistry::PHI);
            // New phi (origin is a phi at a DIFFERENT block) — per-edge pre value
            // isn't this phi's operands; the set-expand at its consumers covers it.
            if (preIsPhi && dit->second.first != b) continue;
            for (size_t k = 0; k < postPhi.callArgs.size(); ++k) {
                const VReg postOp = postPhi.callArgs[k];
                // Edge k's post value: a virtual operand expands directly; a NO_REG
                // operand (memory-resident on the edge) is supplied by the pred-tail RELOAD into the phi
                // result (this is where a wrong-EPOCH slot routing surfaces).
                if (x64::isPhysicalIndex(postOp)) continue;
                const std::set<int64_t>* pre = nullptr;
                if (preIsPhi) {
                    // Operand k comes from predecessor k NOW; compare it with the pre phi's
                    // operand from the SAME predecessor block. A block minted on an edge since
                    // the snapshot (id past it, one predecessor) stands for the predecessor it
                    // replaced.
                    if (k >= bp->predecessors.size()) continue;
                    const CFGBlock* P = bp->predecessors[k];
                    while (P && P->id >= preSpill.size() && P->predecessors.size() == 1)
                        P = P->predecessors[0];
                    size_t kp = SIZE_MAX;
                    if (b < snap.preds.size())
                        for (size_t q = 0; q < snap.preds[b].size(); ++q)
                            if (snap.preds[b][q] == P) { kp = q; break; }
                    if (kp == SIZE_MAX) {
                        if (TR) fprintf(stderr, "[RECON] %s:phi v%d op[%zu]: predecessor has no pre-spill edge, skipped\n",
                                        lbl(b).c_str(), static_cast<int>(postPhi.rd.num()), k);
                        continue;
                    }
                    if (kp >= preI.callArgs.size() || !x64::isVirtualReg(preI.callArgs[kp])) continue;
                    pre = &preX.of(preI.callArgs[kp]);
                } else {
                    pre = &preX.of(origV);          // straight-line: every edge carries origV
                }
                const std::set<int64_t> post = x64::isVirtualReg(postOp)
                    ? postX.of(postOp)
                    : memPhiEdgeExpand(postPhi.rd, b, k);
                const std::set<int64_t>& preSet = *pre;
                if (preSet.empty() || post.empty()) continue;
                if (TR && preSet != post) {
                    fprintf(stderr, "[RECON] %s:phi v%d op[%zu]=v%d pre=%s post=%s -> MISMATCH\n",
                        lbl(b).c_str(), static_cast<int>(postPhi.rd.num()), k, static_cast<int>(postOp.num()),
                        fmtSet(preSet).c_str(), fmtSet(post).c_str());
                    if (x64::isVirtualReg(postOp)) {
                        fprintf(stderr, "  [CHAIN @%s] phi-op v%d def-chain:\n",
                                phase.c_str(), static_cast<int>(postOp.num()));
                        dumpPostChain(postOp, 2);
                    }
                }
                if (preSet != post) {
                    ++flagged;
                    std::ostringstream loc; loc << lbl(b) << ":phi[op" << k << "]";
                    if (!phase.empty()) loc << "@" << phase;
                    std::ostringstream det;
                    det << "phi v" << static_cast<int>(postPhi.rd.num()) << " (orig v"
                        << static_cast<int>(origV.num()) << ") operand[" << k << "] = v"
                        << static_cast<int>(postOp.num()) << " preDefs=" << fmtSet(preSet)
                        << " postDefs=" << fmtSet(post)
                        << " -- wrong-epoch: phi operand carries a DIFFERENT value than the"
                           " original on this predecessor edge";
                    phorm_verify::record("ssa-reconstruct", fname, loc.str(),
                                         "reconstruct-wrong-reaching", det.str());
                }
            }
        }
    }
}

void verifyReconstructionEquivalence(
    CFG& cfg,
    const PreSpillSnapshot& snap,
    const VRegToVReg& freshToOrig,
    const char* phaseTag)
{
    const std::vector<InstrVec>& preSpill = snap.ir;
    Function* fn = cfg.function;
    if (!fn || preSpill.empty()) return;
    CFG_PASS_TIME("Verify::ReconEquivalence");
    ReconEquivRun r{cfg, snap, freshToOrig, preSpill};
    r.fname = fn->name.c_str();
    r.phase = phaseTag ? phaseTag : "";
    // Bound the pre-spill-indexed work by the SNAPSHOT block count: a later stage
    // (phi_destruct) can split critical edges, growing cfg.numBlocks() beyond the
    // snapshot. Those new blocks hold only edge copies/reloads/jumps -- they are
    // never match-sites (no pre counterpart) but ARE walked structurally as
    // predecessors by reachingSlotSources, so clamping is safe and complete for
    // the original blocks. (Without this clamp the whole function would be
    // skipped whenever any critical edge exists -- exactly the loop-heavy ones.)
    r.nb = std::min(preSpill.size(), cfg.numBlocks());

    static const std::string trEnv = kReconTrace.asStr();
    r.TR = !trEnv.empty() && r.fname.find(trEnv) != std::string::npos;

    r.buildDefMaps();
    if (r.TR) r.traceGenuine();
    r.wireExpansions();
    r.checkMatchedInstrs();
    r.checkPhiEdges();
    if (r.TR || r.flagged)
        fprintf(stderr, "[RECON] %s%s%s flagged=%d\n", r.fname.c_str(),
                r.phase.empty() ? "" : " @", r.phase.c_str(), r.flagged);
}
