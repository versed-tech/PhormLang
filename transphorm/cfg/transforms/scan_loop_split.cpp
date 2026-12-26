#include <transphorm/cfg/transforms/scan_loop_split.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/affine_iv.h>     // findEqualityBranch
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>   // collapseTrivialPhis's index
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>
#include <transphorm/cfg/transforms/loop_invariance.h>   // DefInstrMap, defThroughCopies
#include <transphorm/cfg/transforms/wide_scan.h>        // readScanLatch
#include <transphorm/cfg/vreg_minter.h>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

static const char* const kTag = "ScanLoopSplit";

static Flag kScanHitRare{"scan-hit-rare", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "in a scan loop the split leaves whole, mark the edge a non-zero vector compare mask takes as rarely taken"};

static Flag kScanClamp{"scan-clamp-outer", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "send a scan loop's last window, moved back to end with the text, around an outer loop, so the split takes the rest"};

// nullptr when `b` calls nothing and has no effect but its jumps and compares, else why.
static const char* scanBlockImpurity(const CFGBlock* b) {
    for (const Instruction& in : b->irBlock->instructions) {
        if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP) continue;
        if (isCallOp(in.op)) return "the scan path calls";
        if (InstrAccess::hasSideEffects(in.op) && !isJumpOp(in.op) &&
            !InstrAccess::isCompareOnly(in.op))
            return "the scan path has a side effect";
    }
    return nullptr;
}

const char* scanPathOf(LoopInfo* L, CFGBlock*& test, std::vector<CFGBlock*>& path) {
    test = nullptr;
    path.clear();
    CFGBlock* H = L->header;
    CFGBlock* b = H;
    for (int steps = 0; steps < 16 && b && L->contains(b); ++steps) {
        if (const char* why = scanBlockImpurity(b)) return why;
        path.push_back(b);
        if (b->successors.size() == 2) { test = b; return nullptr; }
        if (b->successors.size() != 1) return "the scan path does not reach a two-way test";
        b = b->successors[0];
        if (b != H && b->predecessors.size() != 1) return "the scan path is entered from the side";
    }
    return "no mask test on the scan path";
}

// The value each phi of `merges` -- (block, the predecessor the scan cycle enters it from) --
// takes on the scan cycle.
static std::unordered_map<VReg, VReg> valuesAlongScan(
    const std::vector<std::pair<const CFGBlock*, const CFGBlock*>>& merges) {
    std::unordered_map<VReg, VReg> along;
    for (const auto& [block, from] : merges)
        for (const Instruction& in : block->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) continue;
            for (size_t k = 0; k < in.callArgs.size() && k < block->predecessors.size(); ++k)
                if (block->predecessors[k] == from) along[in.rd] = in.callArgs[k];
        }
    return along;
}

// The scan cycle as the wide scan will read it after the split: one IV, stepped and tested by
// `Lt`, which branches to `again` to go on; every other header phi of `L` handed back
// unchanged. `back` is the predecessor of H the cycle comes back from. nullptr, or why not.
static const char* readScanCycle(LoopInfo* L, const CFGBlock* back, const CFGBlock* Lt, const BasicBlock* again,
                                 const std::unordered_map<VReg, VReg>& alongScan, const DefInstrMap& defIns, int U) {
    VReg iv = NO_REG, ivNext = NO_REG;
    for (const Instruction& in : L->header->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) continue;
        VReg next = NO_REG;
        for (size_t k = 0; k < in.callArgs.size() && k < L->header->predecessors.size(); ++k)
            if (L->header->predecessors[k] == back) next = in.callArgs[k];
        // A value the scan cycle hands back unchanged collapses after the split; the IV is
        // the one it steps; anything else stays a second header phi the wide scan refuses.
        VReg v = next;
        bool unchanged = false;
        for (int k = 0; k < 16 && !unchanged; ++k) {
            if (v == in.rd) { unchanged = true; break; }
            if (auto a = alongScan.find(v); a != alongScan.end()) { v = a->second; continue; }
            const Instruction* d = defThroughCopies(v, defIns, false);
            if (!d || d->op != OpRegistry::PHI) break;
            if (d->rd == in.rd) { unchanged = true; break; }
            auto a = alongScan.find(d->rd);
            if (a == alongScan.end()) break;
            v = a->second;
        }
        if (unchanged) continue;
        if (iv != NO_REG) return "the scan cycle changes a value besides its IV";
        iv = in.rd;
        ivNext = next;
    }
    if (iv == NO_REG) return "the scan cycle has no IV";
    ScanLatch sl;
    if (const char* why = readScanLatch(again, Lt, iv, ivNext, defIns, alongScan, U, sl)) return why;
    for (CFGBlock* b : L->blocks)
        for (const Instruction& in : b->irBlock->instructions)
            if (InstrAccess::getDef(in) == sl.bound) return "the latch bound varies in the loop";
    return nullptr;
}

struct ScanSplitPlan {
    CFGBlock* header = nullptr;      // H: becomes the scan loop's header
    CFGBlock* preheader = nullptr;   // P
    CFGBlock* latch = nullptr;       // Lt: the shared latch, kept by the scan loop
    CFGBlock* test = nullptr;        // T: `m == 0` goes to Lt, `m != 0` to the candidate path
    CFGBlock* step = nullptr;        // S, or null: a block between T's `m == 0` edge and Lt
    CFGBlock* exit = nullptr;        // X: the latch's exit
    std::vector<CFGBlock*> candidateReturns;   // the candidate path's edges into Lt
};

// nullptr when `L` has the shape, else why not. Query only: every decline is here.
static const char* planScanSplit(CFG& cfg, LoopInfo* L, const DefInstrMap& defIns, int U,
                                 std::optional<MentionIndex>& mentions, ScanSplitPlan& p) {
    CFGBlock* H = L->header;
    CFGBlock* Lt = nullptr;
    CFGBlock* P = nullptr;
    if (const char* why = singleLatchAndPreheader(L, Lt, P)) return why;
    // A latch phi -- a count or an output position the candidate path updates -- is
    // allowed: its candidate-path inputs move to the copied latch, and the scan latch,
    // left with the test's input alone, collapses (applySplit).
    if (Lt->successors.size() != 2) return "the latch is not a two-way branch";
    CFGBlock* X = Lt->successors[0] == H ? Lt->successors[1] : Lt->successors[0];
    if (!X || L->contains(X)) return "the latch does not branch back and out";

    // The scan path: free of side effects -- the split exists to give a scan that can be
    // WIDENED, i.e. run ahead of its own exit, which a store or a call forbids.
    CFGBlock* T = nullptr;
    std::vector<CFGBlock*> path;
    if (const char* why = scanPathOf(L, T, path)) return why;
    EqualityBranch eb;
    if (!findEqualityBranch(T, eb) || eb.rhsReg != NO_REG || eb.rhsConst != 0)
        return "the test is not `m == 0`";
    // The `m == 0` edge may reach the latch through one STEP block: the scan's own IV step,
    // where the candidate path computes the next position differently and the latch merges
    // the two (`_batch_region`: `if (mask == 0) { cur += 32; continue; } cur = take(..)`).
    // It becomes part of the scan cycle, and the split folds it into the latch.
    CFGBlock* S = nullptr;
    if (eb.equalTarget != Lt) {
        S = eb.equalTarget;
        if (!L->contains(S) || S->predecessors.size() != 1 || S->successors.size() != 1 ||
            S->successors[0] != Lt)
            return "the `m == 0` edge reaches the latch through more than one step block";
        for (const Instruction& in : S->irBlock->instructions)
            if (in.op == OpRegistry::PHI) return "the step block has a phi";
        if (const char* why = scanBlockImpurity(S)) return why;
    }
    if (!L->contains(eb.notEqualTarget)) return "the candidate edge leaves the loop";

    for (CFGBlock* q : Lt->predecessors) {
        if (q == (S ? S : T)) continue;
        if (!L->contains(q)) return "the latch is entered from outside the loop";
        p.candidateReturns.push_back(q);
    }
    if (p.candidateReturns.empty()) return "nothing but the scan reaches the latch";

    // The latch's values may be read only by its own instructions, the header's phis and
    // the exit's phis: the copied latch defines them again, and only a phi merges two defs.
    std::unordered_set<VReg> latchDefs;
    VRegList latchDefList;
    for (const Instruction& in : Lt->irBlock->instructions) {
        const VReg d = InstrAccess::getDef(in);
        if (x64::isVirtualReg(d) && latchDefs.insert(d).second) latchDefList.push_back(d);
    }
    // Only the blocks naming a latch value can read one (the index is the caller's, built at
    // its first question: the plans are all made before any split).
    if (!mentions) mentions.emplace(cfg);
    for (CFGBlock* blk : mentions->blocksNaming(latchDefList)) {
        if (!blk->reachable || !blk->irBlock || blk == Lt) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::PHI && (blk == H || blk == X)) continue;
            VRegList us;
            InstrAccess::getAllUses(in, us);
            for (VReg u : us)
                if (latchDefs.count(u)) return "a latch value is read past the header and exit phis";
        }
    }
    // ONLY A SPLIT THE WIDE SCAN WILL WIDEN. The split alone buys nothing -- an outer loop
    // and a copied latch around the same scan -- and costs: seventeen regex loops split and
    // were left, one of them `_cac_fastpath_find`'s, where `\d+-\d+` over logs spends its
    // time (0.88x of the unsplit scan). So the latch is read here as the wide scan will read
    // it after the split, the scan cycle's values taken through the latch's merge.
    if (!kWideScan.asBool()) return "the wide scan is off, and a split alone only adds a loop";
    CFGBlock* scanPred = S ? S : T;
    if (const char* why = readScanCycle(L, Lt, Lt, H->irBlock, valuesAlongScan({ { Lt, scanPred } }), defIns, U))
        return why;

    p.header = H;
    p.preheader = P;
    p.latch = Lt;
    p.test = T;
    p.step = S;
    p.exit = X;
    return nullptr;
}

static void applySplit(CFG& cfg, const ScanSplitPlan& p, VRegMinter& minter) {
    BasicBlock* hdr = p.header->irBlock;
    BasicBlock* pre = p.preheader->irBlock;
    BasicBlock* lat = p.latch->irBlock;
    // The header's and the exit's phis, by predecessor.
    std::vector<PhiFixup> fixups;
    recordPhiFixups({ p.header, p.exit, p.latch }, kTag, fixups);

    NewCfgBlock HO = cfgMakeBlock(cfg, "scan.outer");
    NewCfgBlock OL = cfgMakeBlock(cfg, "scan.outer.latch");

    // The candidate path's latch: a copy of the scan loop's, branching back to the outer
    // header, with its definitions under fresh names. Its phis take the candidate
    // returns' inputs; the scan latch's keep only the test's.
    std::unordered_map<VReg, VReg> M;
    for (const Instruction& in : lat->instructions) cfgMintDef(in, M, minter);
    std::unordered_set<BasicBlock*> returns;
    for (CFGBlock* q : p.candidateReturns) returns.insert(q->irBlock);
    std::vector<PhiFixup> latchPhis;
    for (size_t i = 0; i < lat->instructions.size(); ++i) {
        const Instruction& in = lat->instructions[i];
        if (in.op == OpRegistry::PHI) {
            std::vector<std::pair<BasicBlock*, VReg>> fromReturns;
            for (PhiFixup& f : fixups) {
                if (f.block != lat || f.idx != static_cast<int>(i)) continue;
                std::vector<std::pair<BasicBlock*, VReg>> kept;
                for (const auto& e : f.edges)
                    (returns.count(e.first) ? fromReturns : kept).push_back(e);
                f.edges.swap(kept);
            }
            addPhiFixup(latchPhis, OL.ir, static_cast<int>(OL.ir->instructions.size()),
                        "scan-outer-latch", fromReturns);
            OL.ir->instructions.push_back(Instr::phi(M.at(in.rd), {}));
            continue;
        }
        Instruction c = cfgCloneRemap(in, M);
        if (c.targetBlock == hdr) c.targetBlock = HO.ir;
        OL.ir->instructions.push_back(c);
    }

    // The header's phis now take their entry value from the outer header, whose own phis
    // merge the preheader's value with the copied latch's.
    struct OuterPhi { VReg rd, entry, back; };
    std::vector<OuterPhi> outerPhis;
    for (PhiFixup& f : fixups) {
        if (f.block != hdr) continue;
        OuterPhi o{ minter.mintLike(hdr->instructions[static_cast<size_t>(f.idx)].rd), NO_REG, NO_REG };
        for (auto& e : f.edges) {
            if (e.first == lat) o.back = e.second;
            if (e.first == pre) { o.entry = e.second; e.first = HO.ir; e.second = o.rd; }
        }
        if (o.entry == NO_REG || o.back == NO_REG)
            throw std::logic_error(std::string("scan-loop-split: ") + cfg.function->name.c_str() +
                                   ": a header phi lacks its preheader or latch value at " +
                                   blockId(p.header));
        outerPhis.push_back(o);
    }
    for (const OuterPhi& o : outerPhis) HO.ir->instructions.push_back(Instr::phi(o.rd, {}));
    HO.ir->instructions.push_back(Instr::jmp(hdr));
    std::vector<PhiFixup> outer;
    for (size_t i = 0; i < outerPhis.size(); ++i)
        addPhiFixup(outer, HO.ir, static_cast<int>(i), "scan-outer-header",
                    { { pre, outerPhis[i].entry }, { OL.ir, cfgRemapReg(outerPhis[i].back, M) } });
    // The exit gains the copied latch's edge, with the copied value.
    for (PhiFixup& f : fixups) {
        if (f.block != p.exit->irBlock) continue;
        VReg fromLatch = NO_REG;
        for (const auto& e : f.edges)
            if (e.first == lat) fromLatch = e.second;
        f.edges.push_back({ OL.ir, cfgRemapReg(fromLatch, M) });
    }

    // Retarget: the preheader enters the outer header; the candidate path's returns enter
    // the copied latch.
    for (Instruction& in : pre->instructions)
        if (in.targetBlock == hdr) in.targetBlock = HO.ir;
    for (CFGBlock* q : p.candidateReturns)
        for (Instruction& in : q->irBlock->instructions)
            if (in.targetBlock == lat) in.targetBlock = OL.ir;

    cfg.rebuildEdges();
    applyPhiFixups(fixups);
    applyPhiFixups(outer);
    applyPhiFixups(latchPhis);
    // The scan latch's phis now have the test's input alone, and a header phi carrying a
    // value only the candidate path changes reads [outer value, itself]: both are trivial,
    // and with them gone the scan loop carries its IV alone -- the value lives in the
    // outer header's phi.
    // Two calls, in that order: a collapse rewrites its uses after the whole scan, so the
    // header phi only reads itself once the latch's is gone.
    MentionIndex mentions(cfg);
    collapseTrivialPhis(cfg, { p.latch }, mentions);
    collapseTrivialPhis(cfg, { p.header }, mentions);

    // A step block is now the scan latch's one predecessor: fold it in, so the latch steps
    // the IV itself, as memmem's does -- the shape the wide scan reads.
    if (p.step) {
        BasicBlock* st = p.step->irBlock;
        for (const Instruction& in : lat->instructions)
            if (in.op == OpRegistry::PHI)
                throw std::logic_error(std::string("scan-loop-split: ") + cfg.function->name.c_str() +
                                       ": the scan latch kept a phi past its step block at " +
                                       blockId(p.latch));
        std::vector<Instruction> code;
        for (const Instruction& in : st->instructions)
            if (!isJumpOp(in.op)) code.push_back(in);
        lat->instructions.insert(lat->instructions.begin(), code.begin(), code.end());
        st->instructions.clear();
        for (Instruction& in : p.test->irBlock->instructions)
            if (in.targetBlock == st) in.targetBlock = lat;
        cfgTerminateCleared(cfg, cfgPruneUnreachable(cfg));
    }
}

// A latch that only merges: the scan steps its IV and tests it in E, and past the last whole
// window C sets the IV back, or leaves.
//
//   H: ..; m == 0 -> E     E: i' = i + S; i' <= last -> M, else C
//   M: i'' = phi(E: i', C: last) -> H
//
// E's edge then goes straight to H, a loop that only steps, and M's to a new header around it:
// the shape the split takes, its exit C. Moving the edges reorders nothing.
struct ClampPlan {
    CFGBlock* header = nullptr;
    CFGBlock* preheader = nullptr;
    CFGBlock* step = nullptr;       // E
    CFGBlock* clamp = nullptr;      // C, entered from E alone
    CFGBlock* merge = nullptr;      // M
    std::unordered_set<const CFGBlock*> tail;   // C up to M, M included: out of the new inner loop
};

// nullptr when `L` has the shape and what the edge leaves is a scan the split and the wide
// scan take, else why not.
static const char* planClamp(LoopInfo* L, const DefInstrMap& defIns, int U, ClampPlan& p) {
    CFGBlock* M = nullptr;
    CFGBlock* P = nullptr;
    if (const char* why = singleLatchAndPreheader(L, M, P)) return why;
    if (M->successors.size() != 1) return "the latch branches";
    for (const Instruction& in : M->irBlock->instructions)
        if (in.op != OpRegistry::PHI && in.op != OpRegistry::NOP && in.op != Op::X86_JMP)
            return "the latch does more than merge";
    CFGBlock* T = nullptr;
    std::vector<CFGBlock*> path;
    if (const char* why = scanPathOf(L, T, path)) return why;
    EqualityBranch eb;
    if (!findEqualityBranch(T, eb) || eb.rhsReg != NO_REG || eb.rhsConst != 0) return "the test is not `m == 0`";
    CFGBlock* E = eb.equalTarget;
    if (!L->contains(E) || E == M || E->successors.size() != 2 || E->successors[0] == E->successors[1])
        return "the `m == 0` edge does not go to a step and a test";
    if (const char* why = scanBlockImpurity(E)) return why;
    if (E->successors[0] != M && E->successors[1] != M) return "the step does not go on to the latch";
    CFGBlock* C = E->successors[0] == M ? E->successors[1] : E->successors[0];
    if (!L->contains(C) || C->predecessors.size() != 1) return "the step's other edge leaves the loop, or shares its block";

    p.tail = { M };
    std::vector<CFGBlock*> work{ C };
    while (!work.empty()) {
        CFGBlock* b = work.back();
        work.pop_back();
        if (!L->contains(b) || !p.tail.insert(b).second) continue;
        for (CFGBlock* s : b->successors) work.push_back(s);
    }
    if (p.tail.count(E) || p.tail.count(L->header)) return "the clamp goes back into the scan";
    for (const CFGBlock* b : p.tail)
        for (const CFGBlock* q : b->predecessors)
            if (q != E && !p.tail.count(q)) return "the clamp is entered from the side";
    if (const char* why = readScanCycle(L, M, E, M->irBlock, valuesAlongScan({ { M, E }, { E, T } }), defIns, U))
        return why;
    p.header = L->header;
    p.preheader = P;
    p.step = E;
    p.clamp = C;
    p.merge = M;
    return nullptr;
}

static void applyClamp(CFG& cfg, const LoopInfo* L, const ClampPlan& p, VRegMinter& minter) {
    BasicBlock* hdr = p.header->irBlock;
    BasicBlock* pre = p.preheader->irBlock;
    BasicBlock* step = p.step->irBlock;
    BasicBlock* merge = p.merge->irBlock;
    const std::unordered_map<VReg, VReg> alongStep = valuesAlongScan({ { p.merge, p.step } });

    // E's values are read past the new inner loop through phis at C, its one exit: the split
    // gives C a second edge, from the copy of E on the candidates' way back.
    std::unordered_set<VReg> stepDefs;
    for (const Instruction& in : step->instructions)
        if (const VReg d = InstrAccess::getDef(in); x64::isVirtualReg(d)) stepDefs.insert(d);
    std::unordered_map<VReg, VReg> atClamp;
    std::vector<std::pair<VReg, VReg>> clampPhis;   // (phi, E's value), in the order met
    auto pastLoop = [&](VReg v) -> VReg {
        if (!stepDefs.count(v)) return v;
        auto [it, fresh] = atClamp.emplace(v, NO_REG);
        if (fresh) {
            it->second = minter.mintLike(v);
            clampPhis.push_back({ it->second, v });
        }
        return it->second;
    };
    for (auto& blk : cfg.blocks) {
        CFGBlock* b = blk.get();
        if (!b->reachable || !b->irBlock || b == p.merge || (L->contains(b) && !p.tail.count(b))) continue;
        for (Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                if (b != p.clamp)   // C's own phis read E's values on E's edge
                    for (auto& a : in.callArgs) a = pastLoop(a);
                continue;
            }
            VRegList us;
            InstrAccess::getAllUses(in, us);
            for (VReg u : us)
                if (const VReg to = pastLoop(u); to != u) replaceVRegUse(in, u, to);
        }
    }

    std::vector<PhiFixup> fixups;
    recordPhiFixups({ p.header, p.merge }, "scan-clamp", fixups);
    NewCfgBlock HO = cfgMakeBlock(cfg, "scan.clamp.outer");
    std::vector<PhiFixup> added;
    for (PhiFixup& f : fixups) {
        if (f.block == merge) {
            std::vector<std::pair<BasicBlock*, VReg>> kept;
            for (const auto& e : f.edges)
                if (e.first != step) kept.push_back({ e.first, pastLoop(e.second) });
            f.edges.swap(kept);
            continue;
        }
        VReg entry = NO_REG, back = NO_REG;
        for (const auto& e : f.edges) (e.first == pre ? entry : back) = e.second;
        if (entry == NO_REG || back == NO_REG)
            throw std::logic_error(std::string("scan-loop-split: ") + cfg.function->name.c_str() +
                                   ": a header phi lacks its preheader or latch value at " + blockId(p.header));
        const VReg o = minter.mintLike(hdr->instructions[static_cast<size_t>(f.idx)].rd);
        addPhiFixup(added, HO.ir, static_cast<int>(HO.ir->instructions.size()), "scan-clamp-outer",
                    { { pre, entry }, { merge, pastLoop(back) } });
        HO.ir->instructions.push_back(Instr::phi(o, {}));
        const auto onStep = alongStep.find(back);
        f.edges = { { HO.ir, o }, { step, onStep == alongStep.end() ? back : onStep->second } };
    }
    HO.ir->instructions.push_back(Instr::jmp(hdr));
    auto& cins = p.clamp->irBlock->instructions;
    for (size_t i = 0; i < clampPhis.size(); ++i) {
        cins.insert(cins.begin() + static_cast<std::ptrdiff_t>(i), Instr::phi(clampPhis[i].first, {}));
        addPhiFixup(added, p.clamp->irBlock, static_cast<int>(i), "scan-clamp-exit", { { step, clampPhis[i].second } });
    }

    cfgRetargetEdges(*pre, hdr, HO.ir);
    cfgRetargetEdges(*merge, hdr, HO.ir);
    cfgRetargetEdges(*step, merge, hdr);
    cfg.rebuildEdges();
    applyPhiFixups(fixups);
    applyPhiFixups(added);
}

// Every clamped scan of the function, one at a time: each edit moves the loops the next is
// read from. The result has no merging latch, so none is met twice.
static size_t openClampedScans(CFG& cfg, AnalysisManager& am, int U) {
    size_t done = 0;
    for (bool again = true; again;) {
        again = false;
        am.getResult<LoopAnalysis>(cfg);
        const DefInstrMap defIns = buildDefInstrMap(cfg);
        for (auto& Lp : cfg.loops) {
            ClampPlan p;
            if (const char* why = planClamp(Lp.get(), defIns, U, p)) {
                CFG_DEBUG_PRINT(kTag, "%s: loop %s: no clamp to move out -- %s\n", cfg.function->name.c_str(),
                                blockId(Lp->header).c_str(), why);
                continue;
            }
            CFG_DEBUG_PRINT(kTag, "%s: loop %s: its clamp at %s moved out, to a header around the scan\n",
                            cfg.function->name.c_str(), blockId(p.header).c_str(), blockId(p.clamp).c_str());
            VRegMinter minter(cfg);
            applyClamp(cfg, Lp.get(), p, minter);
            am.invalidate(ChangeKind::Cfg);
            ++done;
            again = true;
            break;
        }
    }
    return done;
}

// A scan loop the split leaves whole (its latch clamps the last window, say) still finds
// nothing in nearly every window. The heuristics rate its `m != 0` edge likely, for it enters
// the loop that walks the candidates, and that puts the walk on the scan's fall-through path.
// Only a vector compare's mask counts: a guard before a counted loop has the same shape and
// nearly always passes. Returns whether it marked the test.
static bool markHitRare(LoopInfo* L, const DefInstrMap& defIns) {
    CFGBlock* T = nullptr;
    std::vector<CFGBlock*> path;
    if (scanPathOf(L, T, path)) return false;
    EqualityBranch eb;
    if (!findEqualityBranch(T, eb) || eb.rhsReg != NO_REG || eb.rhsConst != 0) return false;
    // An edge out of the loop is rated cold already, and a zero mask that leaves is no scan.
    if (!L->contains(eb.equalTarget) || !L->contains(eb.notEqualTarget)) return false;
    const Instruction* mask = defThroughCopies(eb.lhs, defIns, true);
    if (!mask || mask->op != Op::VPMOVMSKB_YMM_RR) return false;
    for (Instruction& in : T->irBlock->instructions) {
        if (in.op != Op::X86_JE && in.op != Op::X86_JNE) continue;
        if (in.hasFlag(FLAG_BRANCH_LIKELY) || in.hasFlag(FLAG_BRANCH_UNLIKELY)) return false;
        in.setFlag(in.op == Op::X86_JE ? FLAG_BRANCH_LIKELY : FLAG_BRANCH_UNLIKELY);
        return true;
    }
    throw std::logic_error(std::string("scan-hit-rare: no equality jump in ") + blockId(T));
}

size_t splitScanLoops(CFG& cfg, AnalysisManager& am) {
    static const bool on = kScanLoopSplit.asBool();
    static const bool markOn = kScanHitRare.asBool();
    if (!cfg.function) return 0;
    // Recognition also runs with the flag off under PHORM_CFG_DEBUG, so a decline can be
    // read before the split is ever enabled.
    if (!on && !markOn && !cfgDebugActive()) return 0;
    const char* fname = cfg.function->name.c_str();
    static const int U = static_cast<int>(kWideScanWindows.asInt());
    static const bool clampOn = on && kScanClamp.asBool() && kWideScan.asBool();
    const size_t opened = clampOn ? openClampedScans(cfg, am, U) : 0;
    am.getResult<LoopAnalysis>(cfg);
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    std::optional<MentionIndex> latchMentions;   // planScanSplit's, built at its first question
    std::vector<ScanSplitPlan> plans;
    size_t marked = 0;
    for (auto& Lp : cfg.loops) {
        ScanSplitPlan p;
        if (const char* why = planScanSplit(cfg, Lp.get(), defIns, U, latchMentions, p)) {
            CFG_DEBUG_PRINT(kTag, "%s: loop %s declined -- %s\n", fname, blockId(Lp->header).c_str(), why);
            if (markOn && markHitRare(Lp.get(), defIns)) {
                ++marked;
                CFG_DEBUG_PRINT(kTag, "%s: loop %s: its window's hit marked rare\n", fname,
                                blockId(Lp->header).c_str());
            }
            continue;
        }
        CFG_DEBUG_PRINT(kTag, "%s: loop %s: scan %s..%s%s%s, latch %s, exit %s, %zu candidate return(s)%s\n",
                        fname, blockId(p.header).c_str(), blockId(p.header).c_str(),
                        blockId(p.test).c_str(), p.step ? ", step " : "",
                        p.step ? blockId(p.step).c_str() : "", blockId(p.latch).c_str(),
                        blockId(p.exit).c_str(), p.candidateReturns.size(),
                        on ? "" : " -- flag off, not applied");
        plans.push_back(p);
    }
    if (!on || plans.empty()) {
        if (marked) am.invalidate(ChangeKind::Cfg);   // the branch probabilities changed
        return opened + marked;
    }
    // A split edits its loop's preheader, header, latch, exit and candidate returns; two
    // plans of one nest can share one of those (an inner loop's preheader inside the outer
    // loop's scan path), and the later plan was read before the earlier edit. Only plans
    // touching disjoint blocks run this round; the rest are declined, traced, and found
    // again by a later run of the pass. The CFGBlock pointers survive rebuildEdges.
    VRegMinter minter(cfg);
    std::unordered_set<CFGBlock*> touched;
    size_t done = 0;
    for (const ScanSplitPlan& p : plans) {
        std::vector<CFGBlock*> mine{ p.preheader, p.header, p.latch, p.test, p.exit };
        if (p.step) mine.push_back(p.step);
        mine.insert(mine.end(), p.candidateReturns.begin(), p.candidateReturns.end());
        bool clash = false;
        for (CFGBlock* b : mine) clash = clash || touched.count(b);
        if (clash) {
            CFG_DEBUG_PRINT(kTag, "%s: loop %s deferred -- shares a block with a split already made\n",
                            fname, blockId(p.header).c_str());
            continue;
        }
        touched.insert(mine.begin(), mine.end());
        applySplit(cfg, p, minter);
        ++done;
        CFG_DEBUG_PRINT(kTag, "%s: loop %s split: scan loop at %s, outer header scan.outer\n",
                        fname, blockId(p.header).c_str(), blockId(p.header).c_str());
    }
    am.invalidate(ChangeKind::Cfg);
    return opened + done + marked;
}
