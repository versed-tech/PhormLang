#include <transphorm/cfg/transforms/block_copy.h>

#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>             // kJumpThreadDupFreeCopies + kVerify

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>                // phi snapshot / realign, isNonClonableOp, collapseTrivialPhis
#include <transphorm/cfg/transforms/ssa_rename.h>              // the SSA repair

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Does copying `in` cost nothing? LLVM's getJumpThreadDuplicationCost skips phis, the
// terminator and every instruction TTI calls TCC_Free. Our IR carries two kinds LLVM IR
// does not have at all (irOnlyArtifact): a REGISTER COPY (LLVM uses the SSA value itself)
// and a CONSTANT MATERIALIZATION (a constant is an operand there, not an instruction).
// Counting them prices an inlined `len`/`capacity` merge at 10-13 where LLVM prices the
// same block lower; jump-thread-dup-free-copies prices them as free.
static bool irOnlyArtifact(const Instruction& in) {
    if (in.op == Op::COPY) return true;
    if (in.op == Op::MOV_RR && x64::isVirtualReg(in.rd) && x64::isVirtualReg(in.rs1)) return true;
    if (in.op == Op::MOV_RI && x64::isVirtualReg(in.rd)) return true;
    return false;
}
static bool freeToCopy(const Instruction& in) {
    if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP || isJumpOp(in.op)) return true;
    static const bool freeArtifacts = kJumpThreadDupFreeCopies.asBool();
    return freeArtifacts && irOnlyArtifact(in);
}

int copyCost(const BasicBlock& bb) {
    int n = 0;
    for (const Instruction& in : bb.instructions)
        if (!freeToCopy(in)) ++n;
    return n;
}

// Every instruction the copy would carry, marked counted (+1) or free -- and, where it is
// counted only because jump-thread-dup-free-copies is off, what LLVM's cost would say --
// so a declined copy can be read, not just its total.
void traceCopyCost(const CFGBlock* b, const char* tag) {
    if (!b->irBlock) return;
    for (const Instruction& in : b->irBlock->instructions) {
        if (in.op == OpRegistry::PHI || isJumpOp(in.op)) continue;
        const char* mark = freeToCopy(in) ? "free      "
                         : irOnlyArtifact(in) ? "+1 (LLVM free)" : "+1        ";
        CFG_DEBUG_PRINT(tag, "      %s %s: %s\n", blockId(b).c_str(), mark,
                        renderInstr(in).c_str());
    }
}

const char* const kCopyOverSizeBound = "over the size bound";

const char* blockCopyDecline(CFGBlock* P, CFGBlock* M, int maxInstrs) {
    if (!M->irBlock || !P->irBlock) return "no IR block";
    for (CFGBlock* s : M->successors) if (s == M) return "self edge";
    size_t fromIdx = M->predecessors.size();
    for (size_t i = 0; i < M->predecessors.size(); ++i)
        if (M->predecessors[i] == P) { fromIdx = i; break; }
    if (fromIdx == M->predecessors.size()) return "not a predecessor";
    for (const Instruction& in : P->irBlock->instructions)
        if (in.op == OpRegistry::SWITCH_BR) return "predecessor ends in a switch";
    for (const Instruction& in : M->irBlock->instructions) {
        if (isNonClonableOp(in.op)) return "holds a call, drop, switch or #asm";
        if (in.op == OpRegistry::PHI &&
            (fromIdx >= in.callArgs.size() || in.callArgs[fromIdx] == NO_REG))
            return "a phi has no value on the edge";
    }
    if (copyCost(*M->irBlock) > maxInstrs) return kCopyOverSizeBound;
    return nullptr;
}

// "Is v live into block b" for each v in `vars`, on the IR as it stands -- the only
// question copyBlockForPred asks of liveness, answered without rebuilding a
// whole-function SSA liveness per copied block. This is ordinary per-variable liveness
// with SsaLiveness's conventions: a non-phi use is getUses, a use and a def in one
// instruction leave the value live, a phi input is live out of its edge's predecessor
// (the first index of that predecessor, as phiInputsFromPred resolves it), and the value
// is propagated backward through blocks that do not define it. Reachable blocks only, as liveness covers.
//
// Only the blocks naming one of `vars` are scanned (the index's superset): no other block
// uses or defines them, and the propagation stops at their defs.
struct VarLiveIn {
    std::unordered_map<VReg, std::unordered_set<const CFGBlock*>> in;
    bool test(VReg v, const CFGBlock* b) const {
        auto it = in.find(v);
        return it != in.end() && it->second.count(b) != 0;
    }
};

static VarLiveIn computeVarLiveIn(const MentionIndex& mentions,
                                  const std::unordered_set<VReg>& vars) {
    VarLiveIn R;
    std::unordered_map<VReg, std::unordered_set<const CFGBlock*>> defines;
    for (VReg v : vars) { R.in[v]; defines[v]; }
    std::vector<std::pair<VReg, CFGBlock*>> liveInWork;    // v live into the block
    std::vector<std::pair<VReg, CFGBlock*>> liveOutSeeds;  // v live out of the block
    VRegList uses;
    for (CFGBlock* X : mentions.blocksNaming(VRegList(vars.begin(), vars.end()))) {
        if (!X->reachable || !X->irBlock) continue;
        std::unordered_set<VReg> definedHere;
        for (const Instruction& in : X->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                for (size_t i = 0; i < in.callArgs.size() && i < X->predecessors.size(); ++i) {
                    const VReg a = in.callArgs[i];
                    if (!vars.count(a)) continue;
                    CFGBlock* pred = X->predecessors[i];
                    bool first = true;
                    for (size_t j = 0; j < i; ++j)
                        if (X->predecessors[j] == pred) { first = false; break; }
                    if (first) liveOutSeeds.push_back({a, pred});
                }
                const VReg d = InstrAccess::getDef(in);
                if (vars.count(d)) { defines[d].insert(X); definedHere.insert(d); }
                continue;
            }
            uses.clear();
            InstrAccess::getUses(in, uses);
            for (VReg u : uses)
                if (vars.count(u) && !definedHere.count(u) && R.in[u].insert(X).second)
                    liveInWork.push_back({u, X});
            const VReg d = InstrAccess::getDef(in);
            if (vars.count(d)) { defines[d].insert(X); definedHere.insert(d); }
        }
    }
    // Live out of Y and not defined there: live into Y.
    auto liveOut = [&](VReg v, CFGBlock* Y) {
        if (!Y->reachable || !Y->irBlock) return;
        if (defines[v].count(Y)) return;
        if (!R.in[v].insert(Y).second) return;
        liveInWork.push_back({v, Y});
    };
    for (const auto& [v, Y] : liveOutSeeds) liveOut(v, Y);
    while (!liveInWork.empty()) {
        const auto [v, X] = liveInWork.back();
        liveInWork.pop_back();
        for (CFGBlock* Y : X->predecessors) liveOut(v, Y);
    }
    return R;
}

void copyBlockForPred(CFG& cfg, AnalysisManager& am, MentionIndex& mentions, VRegMinter& minter,
                      CFGBlock* P, CFGBlock* M, const char* suffix, const char* tag) {
    // Taken BEFORE the edit: a phi for M's value is needed at a join exactly when
    // the value was live into it, and every join already exists (the copy has one
    // predecessor, so it is never one).
    // Only M's values are asked about, so only their liveness is computed (VarLiveIn).
    std::unordered_set<VReg> mDefs;
    for (const Instruction& in : M->irBlock->instructions) {
        const VReg d = (in.op == OpRegistry::PHI) ? in.rd : InstrAccess::getDef(in);
        if (d != NO_REG && x64::isVirtualReg(d)) mDefs.insert(d);
    }
    std::optional<cfg_pass_timer::Scope> liveTimer;
    liveTimer.emplace("BlockCopy.Liveness");
    const VarLiveIn varLive = computeVarLiveIn(mentions, mDefs);
    // PHORM_VERIFY: every answer is checked against the whole-function liveness it replaced.
    static const bool verifyLive = kVerify.asBool();
    std::shared_ptr<SsaLivenessResult> fullLiveness;
    std::function<bool(VReg, const CFGBlock*)> fullLiveIn;
    if (verifyLive) {
        CFG_PASS_TIME("Verify::BlockCopyLiveness");
        fullLiveness = am.getResult<SsaLivenessAnalysis>(cfg);
        if (!fullLiveness) throw std::runtime_error("copyBlockForPred: no liveness");
        const RegionalLivenessResult* regional = fullLiveness->regionalIfEnabled(cfg, am);
        fullLiveIn = phiLiveInGate(fullLiveness.get(), regional);
    }
    liveTimer.reset();
    const std::function<bool(VReg, const CFGBlock*)> liveIn = [&](VReg v, const CFGBlock* b) {
        const bool live = varLive.test(v, b);
        if (verifyLive && live != fullLiveIn(v, b))
            throw std::logic_error("copyBlockForPred: per-value liveness of v" + std::to_string(v.num()) +
                                   " at " + blockId(b) + " disagrees with SSA liveness");
        return live;
    };
    const size_t blocksBefore = cfg.blocks.size();
    size_t fromIdx = M->predecessors.size();
    for (size_t i = 0; i < M->predecessors.size(); ++i)
        if (M->predecessors[i] == P) { fromIdx = i; break; }
    if (fromIdx == M->predecessors.size())
        throw std::runtime_error("copyBlockForPred: " + blockId(P) + " is not a predecessor of " + blockId(M));

    std::unordered_set<VReg> defs = mDefs;   // grows in the debug footprint below

    const bool dbg = cfgDebugActive();
    // The copied block, its predecessor, its successors, and every block reading a
    // value it defines: the whole footprint of the SSA repair.
    auto dumpFootprint = [&](const char* when, CFGBlock* copy) {
        std::vector<CFGBlock*> show{P, M};
        if (copy) show.push_back(copy);
        for (CFGBlock* s : M->successors) show.push_back(s);
        for (auto& bp : cfg.blocks) {
            if (!bp->irBlock) continue;
            for (const Instruction& in : bp->irBlock->instructions) {
                VRegList uses;
                if (in.op == OpRegistry::PHI) uses.assign(in.callArgs.begin(), in.callArgs.end());
                else InstrAccess::getUses(in, uses);
                bool reads = false;
                for (VReg u : uses) if (defs.count(u)) reads = true;
                if (reads) { show.push_back(bp.get()); break; }
            }
        }
        std::unordered_set<CFGBlock*> seen;
        for (CFGBlock* b : show) {
            if (!seen.insert(b).second || !b->irBlock) continue;
            std::string preds;
            for (CFGBlock* p : b->predecessors) { preds += blockId(p); preds += " "; }
            CFG_DEBUG_PRINT(tag, "    %s %s  preds=[ %s]\n", when, blockId(b).c_str(), preds.c_str());
            for (const Instruction& in : b->irBlock->instructions) {
                std::string args;
                for (VReg a : in.callArgs) { args += " v"; args += std::to_string(a.num()); }
                CFG_DEBUG_PRINT(tag, "      %s%s%s\n", renderInstr(in).c_str(),
                                args.empty() ? "" : "  args:", args.c_str());
            }
        }
    };
    if (dbg) dumpFootprint("before", nullptr);

    std::optional<cfg_pass_timer::Scope> editTimer;
    editTimer.emplace("BlockCopy.Edit");
    // P's edge moves from M to the copy, and the copy takes M's out-edges: only M and
    // M's successors change predecessors.
    std::vector<CFGBlock*> touched = M->successors;
    touched.push_back(M);
    std::vector<PhiArgsByPred> caps = cfgSnapshotPhisOf(touched);
    std::vector<CFGBlock*> copyTargets = M->successors;
    const std::string label = std::string(M->irBlock->label.c_str()) + suffix;
    NewCfgBlock c = cfgMakeBlock(cfg, label.c_str());
    for (const Instruction& in : M->irBlock->instructions) {
        if (in.op == OpRegistry::PHI)
            c.ir->instructions.push_back(
                Instr::copy(in.rd, in.callArgs[fromIdx]));
        else
            c.ir->instructions.push_back(in);
    }
    // The copy leaves along M's edges with M's values.
    for (PhiArgsByPred& cap : caps) {
        auto it = cap.in.find(M);
        if (it != cap.in.end()) { const VReg v = it->second; cap.in[c.cfgb] = v; }
    }
    cfgRetargetEdges(*P->irBlock, M->irBlock, c.ir);
    copyTargets.push_back(c.cfgb);
    cfg.rebuildEdgesOf({P, c.cfgb}, copyTargets);
    cfgRealignPhis(caps, [](CFGBlock*) { return true; });
    editTimer.reset();

    editTimer.emplace("BlockCopy.Analyses");
    am.invalidate(ChangeKind::Cfg);
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    editTimer.reset();
    editTimer.emplace("BlockCopy.DefBlocks");
    const size_t numBlocks = cfg.blocks.size();
    // One row per value of M, sorted by vreg (the order a table indexed by vreg places
    // phis in): a table with a row for every vreg number up to M's highest cost a
    // vreg-count allocation per copy for a handful of rows.
    std::vector<std::pair<VReg, BitVector>> defBlocks;
    defBlocks.reserve(defs.size());
    for (VReg v : defs) {
        BitVector bv(numBlocks);
        bv.set(M->id);
        bv.set(c.cfgb->id);
        defBlocks.emplace_back(v, std::move(bv));
    }
    std::sort(defBlocks.begin(), defBlocks.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    auto liveInGate = [&](VReg v, const CFGBlock* b) -> bool {
        return b->id < blocksBefore && liveIn(v, b);
    };
    editTimer.reset();
    std::optional<cfg_pass_timer::Scope> renameTimer;
    renameTimer.emplace("BlockCopy.Rename");
    PhiPlacement pp = [&]{ CFG_PASS_TIME("BlockCopy.Rename.PlacePhis");
                           return placePhisAtIDFSparse(cfg, defBlocks, liveInGate); }();
    std::unordered_map<VReg, VReg> fresh;   // for the footprint dump: a renamed def still names M's value
    // Every block that can name one of M's values: those the index lists (M itself,
    // its readers, the successors whose phis took M's value), the copy, and the
    // placed phis' blocks -- the rename's whole footprint, not the dominator tree.
    std::vector<CFGBlock*> scope = mentions.blocksNaming(VRegList(defs.begin(), defs.end()));
    scope.push_back(c.cfgb);
    for (const auto& kv : pp.origVars) scope.push_back(kv.first);
    renameDominatorTreeSparse(cfg, pp, minter, [&](VReg v) { return defs.count(v) != 0; },
                              [&](VReg orig, VReg f) { fresh[f] = orig; }, scope);
    renameTimer.reset();
    if (dbg) {
        for (const auto& kv : fresh) defs.insert(kv.first);
        for (const auto& kv : pp.origVars)
            for (VReg v : kv.second)
                CFG_DEBUG_PRINT(tag, "    phi for v%d placed at %s\n", (int)v.num(), blockId(kv.first).c_str());
        dumpFootprint("after", c.cfgb);
    }
    // What the copy wrote: the copy itself, the placed phis, and each fresh name
    // wherever the rename may have put it in place of M's value.
    mentions.noteBlock(c.cfgb);
    for (const auto& kv : pp.origVars) mentions.noteBlock(kv.first);
    for (const auto& kv : fresh) mentions.alias(kv.first, kv.second);

    // The edges last changed before BlockCopy.Analyses rebuilt dominance; the rename,
    // the placed phis and the collapse below edit instructions only. So the loops are
    // built on that dominance, and only instruction-keyed analyses are dropped at the
    // end: invalidating Cfg here threw away a current dominator tree and loop nest, and
    // the next scan rebuilt both (twice per copy).
    { CFG_PASS_TIME("BlockCopy.Loops");
      am.getResult<LoopAnalysis>(cfg); }
    { CFG_PASS_TIME("BlockCopy.Collapse");
      collapseTrivialPhis(cfg, {M}, mentions); }
    am.invalidate(ChangeKind::Instrs);
}
