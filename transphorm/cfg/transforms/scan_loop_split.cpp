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

#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static const char* const kTag = "ScanLoopSplit";

static Flag kScanHitRare{"scan-hit-rare", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "in a scan loop the split leaves whole, mark the edge a non-zero vector compare mask takes as rarely taken"};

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
    std::unordered_map<VReg, VReg> alongScan;
    CFGBlock* scanPred = S ? S : T;
    for (const Instruction& in : Lt->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) continue;
        for (size_t k = 0; k < in.callArgs.size() && k < Lt->predecessors.size(); ++k)
            if (Lt->predecessors[k] == scanPred) alongScan[in.rd] = in.callArgs[k];
    }
    VReg iv = NO_REG, ivNext = NO_REG;
    for (const Instruction& in : H->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) continue;
        VReg back = NO_REG;
        for (size_t k = 0; k < in.callArgs.size() && k < H->predecessors.size(); ++k)
            if (H->predecessors[k] == Lt) back = in.callArgs[k];
        // A value the scan cycle hands back unchanged collapses after the split; the IV is
        // the one it steps; anything else stays a second header phi the wide scan refuses.
        VReg v = back;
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
        ivNext = back;
    }
    if (iv == NO_REG) return "the scan cycle has no IV";
    ScanLatch sl;
    if (const char* why = readScanLatch(H, Lt, iv, ivNext, defIns, alongScan, U, sl)) return why;
    for (CFGBlock* b : L->blocks)
        for (const Instruction& in : b->irBlock->instructions)
            if (InstrAccess::getDef(in) == sl.bound) return "the latch bound varies in the loop";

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
    am.getResult<LoopAnalysis>(cfg);
    static const int U = static_cast<int>(kWideScanWindows.asInt());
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
        return marked;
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
    return done + marked;
}
