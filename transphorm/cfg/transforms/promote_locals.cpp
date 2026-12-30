#include <transphorm/cfg/transforms/promote_locals.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/copy_forward.h>
#include <transphorm/cfg/transforms/copy_prop.h>
#include <transphorm/cfg/transforms/dce.h>
#include <transphorm/cfg/transforms/dead_store.h>
#include <transphorm/cfg/transforms/erase_nops.h>
#include <transphorm/cfg/transforms/load_cse.h>
#include <transphorm/cfg/transforms/parallel_move.h>
#include <transphorm/cfg/transforms/phi_destruct.h>
#include <transphorm/cfg/transforms/prune_dead_phis.h>
#include <transphorm/cfg/transforms/sra.h>
#include <transphorm/cfg/transforms/ssa_construct.h>
#include <transphorm/cfg/transforms/ssa_validate.h>
#include <transphorm/cfg/transforms/store_to_load.h>
#include <transphorm/cfg/vreg_minter.h>

#include <stdexcept>
#include <string>
#include <vector>

// One edge's copies in an order that reads every source before it is overwritten; a cycle
// (a swap) saves the value it is about to overwrite in a fresh register.
static void appendOrdered(std::vector<ParallelMove>& moves, VRegMinter& minter, InstrVec& out) {
    if (!pmNeedsOrdering(moves)) {
        for (const ParallelMove& m : moves) out.push_back(Instr::copy(m.dst, m.src));
        return;
    }
    for (size_t left = moves.size(); left; --left) {
        int at = pmNextSafe(moves);
        if (at < 0) {
            at = 0;
            while (moves[static_cast<size_t>(at)].emitted) ++at;
            const ParallelMove& m = moves[static_cast<size_t>(at)];
            const VReg saved = minter.mintLike(m.dst);
            out.push_back(Instr::copy(saved, m.dst));
            pmRedirectReaders(moves, m, saved);
        }
        ParallelMove& m = moves[static_cast<size_t>(at)];
        out.push_back(Instr::copy(m.dst, m.src));
        m.emitted = true;
    }
}

// Every parallel group phi destruction left (FLAG_PARALLEL_COPY up to FLAG_PM_LAST) as copies
// that run one after the other.
static void orderPhiCopies(CFG& cfg) {
    VRegMinter minter(cfg);
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        auto& list = block->irBlock->instructions;
        InstrVec out;
        std::vector<ParallelMove> group;
        for (const Instruction& in : list) {
            if (!in.hasFlag(FLAG_PARALLEL_COPY)) {
                if (!group.empty()) throw std::logic_error("promoteFrameLocals: a phi's copies without an end");
                out.push_back(in);
                continue;
            }
            group.push_back({in.rs1, in.rd, InstrAccess::isXmmVirtual(in.rd, cfg.function)});
            if (!in.hasFlag(FLAG_PM_LAST)) continue;
            appendOrdered(group, minter, out);
            group.clear();
        }
        list = std::move(out);
    }
}

bool promoteFrameLocals(CFG& cfg, AnalysisManager& am) {
    if (!cfg.function->stackSize) return false;
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    SsaConstructor construct;
    construct.run(cfg, am);
    am.invalidate(ChangeKind::Instrs);
    PruneDeadPhis prune;
    prune.run(cfg, am);
    am.invalidate(ChangeKind::Instrs);
    if (const std::string err = validateSsa(cfg); !err.empty())
        throw std::logic_error("promoteFrameLocals: " + std::string(cfg.function->name.c_str()) + ": " + err);

    // The native order (SsaPipeline::earlyScalarPasses): the values behind a struct's fields, then
    // the loads they make redundant, then the stores nothing reads.
    am.runTransform<ScalarReplacement>(cfg);
    if (!kSkipLoadCse) am.runTransform<LoadCSE>(cfg);
    if (!kSkipStoreToLoad) am.runTransform<StoreToLoad>(cfg);
    if (!kSkipDse) {
        am.runTransform<CopyForward>(cfg);
        am.runTransform<DeadStoreElimination>(cfg);
    }
    if (!kSkipCopyProp) am.runTransform<CopyPropagation>(cfg);
    // To the end: a pass that removes the last reader of a comparison leaves the comparison to
    // the next, and Wasm can only emit one together with its reader.
    while (am.runTransform<DeadCodeElimination>(cfg)) {}

    PhiDestruction leave(kPhiScratchGpr, kPhiScratchXmm);
    leave.run(cfg, am);
    orderPhiCopies(cfg);
    for (auto& block : cfg.blocks) eraseNops(block->irBlock->instructions);   // the dead stores
    am.invalidate(ChangeKind::Cfg);
    return true;
}
