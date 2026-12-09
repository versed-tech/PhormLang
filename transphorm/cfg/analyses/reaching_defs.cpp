#include <transphorm/cfg/analyses/reaching_defs.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>   // kVerify

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/gen_kill.h>   // solveForwardGenKill
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>


std::vector<DependencyRunner> ReachingDefsAnalysis::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

// Solve reachIn over the definitions that have a slot (`slotOf[defId] != kNoSlot`),
// writing one row per block id. A variable is either wholly slotted or not at all, so
// a slotted definition's kills are exactly the slotted definitions of its variable.
static void solveDenseReachIn(CFG& cfg, const ReachingDefsResult& r,
                              const std::vector<uint32_t>& slotOf, size_t numSlots,
                              const std::vector<std::vector<size_t>>& defsByBlock,
                              const std::vector<size_t>& entryDefs,
                              std::vector<BitVector>& reachIn) {
    const size_t nb = cfg.numBlocks();
    reachIn.assign(nb, BitVector(numSlots));
    if (numSlots == 0) return;
    std::vector<BitVector> reachOut(nb, BitVector(numSlots));
    std::vector<BitVector> gen(nb, BitVector(numSlots));
    std::vector<BitVector> kill(nb, BitVector(numSlots));

    { CFG_PASS_TIME("ReachingDefs::Init");
    // A slotted variable's slots in THIS numbering (the result's, or the VERIFY check's
    // own): every numbering gives a variable's defs consecutive slots in varToDefs order,
    // so the range runs from its first def's slot through its last's. Checked, since the
    // kill below sets the whole range.
    std::unordered_map<VReg, std::pair<uint32_t, uint32_t>> rangeOf;
    auto slotRangeOf = [&](VReg v) {
        auto [it, fresh] = rangeOf.try_emplace(v);
        if (!fresh) return it->second;
        const std::vector<size_t>& defs = r.varToDefs.at(v);
        const uint32_t begin = slotOf[defs.front()];
        for (size_t k = 0; k < defs.size(); ++k)
            if (slotOf[defs[k]] != begin + k)
                throw std::logic_error("ReachingDefs: v" + std::to_string(v.num()) +
                                       "'s slots are not consecutive in its def order");
        it->second = {begin, begin + static_cast<uint32_t>(defs.size())};
        return it->second;
    };
    std::unordered_map<VReg, size_t> lastDefInBlock;
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        lastDefInBlock.clear();
        // The synthetic entry definitions come BEFORE every instruction, so they seed
        // the entry block's last-def map and are then overwritten by any real
        // definition below -- which also kills them, through the same loop that kills
        // every other definition of a variable this block defines. A variable the
        // entry block leaves alone keeps its synthetic and gens it, which is what
        // carries "this value arrived from outside" into the dataflow.
        if (block->isEntry())
            for (size_t defId : entryDefs)
                if (slotOf[defId] != ReachingDefsResult::kNoSlot && r.allDefs[defId].block == block.get())
                    lastDefInBlock[r.allDefs[defId].varId] = defId;
        // A def kills every other def of its variable: the variable's whole slot range.
        // The def itself in that range changes nothing, since the variable's last def here
        // is in gen and out = gen | (in - kill); walking the variable's defs per def instead
        // is quadratic on pre-SSA IR (a def per assignment).
        for (size_t defId : defsByBlock[block->id]) {
            if (slotOf[defId] == ReachingDefsResult::kNoSlot) continue;
            const VReg v = r.allDefs[defId].varId;
            const auto range = slotRangeOf(v);
            kill[block->id].setRange(range.first, range.second);
            lastDefInBlock[v] = defId;
        }
        for (auto& [v, defId] : lastDefInBlock) { (void)v; gen[block->id].set(slotOf[defId]); }
    }
    }   // ReachingDefs::Init

    CFG_PASS_TIME("ReachingDefs::Dataflow");
    // Forward dataflow with union, through the shared solver (gen_kill.h), which commits
    // reachIn on every visit: gated on a reachOut change, a loop latch whose own gen/kill
    // fully shapes its reachOut (`r = r + 1` kills the init def and gens the new one) keeps
    // the same reachOut on every revisit, its reachIn stays frozen at the first visit, and
    // ConstProp takes the loop-carried value for its initial constant.
    solveForwardGenKill(cfg, numSlots, GenKillMeet::Union, "ReachingDefs", gen, kill,
                        reachIn, reachOut);
}

std::shared_ptr<const ReachingDefsResult>
ReachingDefsAnalysis::runAnalysis(CFG& cfg, AnalysisManager& am) {
    CFG_PASS_TIME("ReachingDefs::Build");
    CFG_DEBUG_PRINT("ReachingDefs", "%s: starting\n", cfg.function->name.c_str());
    am.getResult<DominanceAnalysis>(cfg);

    auto result = std::make_shared<ReachingDefsResult>();
    ReachingDefsResult& r = *result;
    { CFG_PASS_TIME("ReachingDefs::Collect");
      collectDefinitions(cfg, r); }

    const size_t nb = cfg.numBlocks();
    r.domPre.assign(nb, 0);
    r.domPost.assign(nb, 0);
    r.reachable.assign(nb, 0);
    r.preds.assign(nb, {});
    r.succs.assign(nb, {});
    std::vector<std::vector<size_t>> defsByBlock(nb);
    std::vector<size_t> entryDefs;
    for (auto& block : cfg.blocks) {
        const size_t id = block->id;
        r.domPre[id] = block->domPre;
        r.domPost[id] = block->domPost;
        r.reachable[id] = block->reachable ? 1 : 0;
        for (CFGBlock* p : block->predecessors) r.preds[id].push_back(p->id);
        for (CFGBlock* s : block->successors) r.succs[id].push_back(s->id);
    }
    for (const Definition& d : r.allDefs) {
        if (d.isEntryDef()) entryDefs.push_back(d.defId);
        else defsByBlock[d.block->id].push_back(d.defId);
    }

    // A variable with two or more real definitions takes the dense dataflow.
    r.slotOf.assign(r.allDefs.size(), ReachingDefsResult::kNoSlot);
    r.realBlockOf.assign(r.allDefs.size(), ReachingDefsResult::kNoSlot);
    r.reachFrom.assign(nb, {});
    // Each variable once, at its first def: its real defs counted in one walk, and a
    // slotted variable's slots made contiguous, in varToDefs order (a per-def walk of the
    // variable's defs is quadratic on pre-SSA IR). A synthetic entry def records the block
    // of its variable's last real def.
    uint32_t numSlots = 0;
    r.varSlots.clear();
    for (const Definition& first : r.allDefs) {
        if (r.varSlots.count(first.varId)) continue;
        const std::vector<size_t>& defs = r.varToDefs.at(first.varId);
        size_t real = 0;
        uint32_t lastRealBlock = ReachingDefsResult::kNoSlot;
        for (size_t id : defs) {
            if (r.allDefs[id].isEntryDef()) continue;
            ++real;
            lastRealBlock = static_cast<uint32_t>(r.allDefs[id].block->id);
        }
        const uint32_t begin = numSlots;
        for (size_t id : defs) {
            if (r.allDefs[id].isEntryDef() && real > 0) r.realBlockOf[id] = lastRealBlock;
            if (real >= 2) r.slotOf[id] = numSlots++;
        }
        r.varSlots.emplace(first.varId, std::make_pair(begin, numSlots));
    }
    solveDenseReachIn(cfg, r, r.slotOf, numSlots, defsByBlock, entryDefs, r.denseReachIn);

    static const bool verify = kVerify.asBool();
    if (verify && !r.allDefs.empty()) {
        CFG_PASS_TIME("Verify::ReachingDefs");
        // A sparse variable has one real definition. That definition is generated in its
        // block and killed by nothing; the variable's synthetic entry definition is
        // generated at the entry and killed only in that block. So every sparse real
        // definition of one block has the same dense column and the same sparse answer,
        // and so does every sparse entry definition whose real one is in that block. One
        // of each stands for its block; the dense definitions are each checked.
        std::vector<size_t> checked;
        std::vector<char> realRep(nb, 0), entryRep(nb, 0);
        for (const Definition& d : r.allDefs) {
            if (r.slotOf[d.defId] != ReachingDefsResult::kNoSlot) {
                checked.push_back(d.defId);
                continue;
            }
            const uint32_t realBlock = d.isEntryDef() ? r.realBlockOf[d.defId]
                                                      : static_cast<uint32_t>(d.block->id);
            if (realBlock == ReachingDefsResult::kNoSlot) { checked.push_back(d.defId); continue; }   // sparseReaches reports it
            std::vector<char>& rep = d.isEntryDef() ? entryRep : realRep;
            if (rep[realBlock]) continue;
            rep[realBlock] = 1;
            checked.push_back(d.defId);
        }
        // The dense solution over the checked definitions and every other definition of
        // their variables, which are what kill them.
        std::vector<uint32_t> denseSlot(r.allDefs.size(), ReachingDefsResult::kNoSlot);
        uint32_t numDense = 0;
        for (size_t id : checked)
            for (size_t other : r.varToDefs.at(r.allDefs[id].varId))
                if (denseSlot[other] == ReachingDefsResult::kNoSlot) denseSlot[other] = numDense++;
        std::vector<BitVector> full;
        solveDenseReachIn(cfg, r, denseSlot, numDense, defsByBlock, entryDefs, full);
        for (auto& block : cfg.blocks) {
            for (size_t id : checked) {
                if (r.reachesBlockEntry(id, block.get()) != full[block->id].test(denseSlot[id])) {
                    const Definition& d = r.allDefs[id];
                    throw std::logic_error("ReachingDefs: sparse answer disagrees with the dense solution in " +
                                           std::string(cfg.function->name.c_str()) + " for v" + std::to_string(d.varId.num()) +
                                           " def#" + std::to_string(d.defId) + " at block " +
                                           blockId(block.get()));
                }
            }
        }
    }

    CFG_DEBUG_PRINT("ReachingDefs", "  %zu definitions across %zu variables, %u dense\n",
                    r.allDefs.size(), r.varToDefs.size(), numSlots);
    return result;
}

const std::vector<char>& ReachingDefsResult::reachableFrom(size_t from) const {
    if (!reachFrom[from].empty()) return reachFrom[from];
    CFG_PASS_TIME("ReachingDefs::ReachFrom");
    std::vector<char> seen(reachable.size(), 0);
    std::vector<size_t> stack;
    // Unreachable blocks never run in the dataflow, so they carry nothing onward.
    for (size_t s : succs[from]) if (reachable[s] && !seen[s]) { seen[s] = 1; stack.push_back(s); }
    while (!stack.empty()) {
        const size_t b = stack.back();
        stack.pop_back();
        for (size_t s : succs[b]) if (reachable[s] && !seen[s]) { seen[s] = 1; stack.push_back(s); }
    }
    reachFrom[from] = std::move(seen);
    return reachFrom[from];
}

// The definition is its variable's only real one, possibly with the synthetic entry
// definition beside it; see the header for the two rules. A block that is reachable
// but has no immediate dominator reads as dominated by everything, so it never
// stands in for "dominated by D's block".
bool ReachingDefsResult::sparseReaches(const Definition& d, size_t b) const {
    auto inTree = [&](size_t x) { return domPre[x] != 0 && domPre[x] != UINT32_MAX; };
    auto dominates = [&](size_t a, size_t x) {
        return domPre[a] <= domPre[x] && domPost[x] <= domPost[a];
    };
    if (d.isEntryDef()) {
        const uint32_t realBlock = realBlockOf[d.defId];
        if (realBlock == kNoSlot)
            throw std::logic_error("ReachingDefs: a synthetic entry definition without a real one");
        for (size_t p : preds[b])
            if (reachable[p] && !dominates(realBlock, p)) return true;
        return false;
    }
    const size_t db = d.block->id;
    for (size_t p : preds[b]) {
        if (!reachable[p]) continue;
        if (p == db) return true;
        if (inTree(db) && inTree(p) && dominates(db, p)) return true;
    }
    return reachableFrom(db)[b] != 0;
}

bool ReachingDefsResult::reachesBlockEntry(size_t defId, const CFGBlock* block) const {
    const size_t b = block->id;
    if (b >= reachable.size() || !reachable[b]) return false;
    if (slotOf[defId] != kNoSlot) return denseReachIn[b].test(slotOf[defId]);
    return sparseReaches(allDefs[defId], b);
}

std::vector<const Definition*> ReachingDefsResult::getReachingDefs(const CFGBlock* block, VReg varId) const {
    std::vector<const Definition*> result;
    auto it = varToDefs.find(varId);
    if (it == varToDefs.end()) return result;
    appendDefsReachingEntry(block, varId, it->second, result);
    return result;
}

const Definition* ReachingDefsResult::lastDefBefore(const CFGBlock* block, size_t instrIndex,
                                                    VReg varId) const {
    auto run = blockRuns.find(runKey(varId, block->id));
    if (run == blockRuns.end()) return nullptr;
    const std::vector<size_t>& ids = varToDefs.at(varId);
    // The first of the run at or past instrIndex; the one before it is the answer.
    auto first = ids.begin() + run->second.first;
    auto pos = std::lower_bound(first, ids.begin() + run->second.second, instrIndex,
                                [&](size_t defId, size_t idx) {
                                    return allDefs[defId].instrIndex < idx;
                                });
    return pos == first ? nullptr : &allDefs[*(pos - 1)];
}

std::vector<const Definition*> ReachingDefsResult::getDefsReachingUse(
    const CFGBlock* block, size_t instrIndex, VReg varId) const
{
    std::vector<const Definition*> result;
    auto it = varToDefs.find(varId);
    if (it == varToDefs.end()) return result;

    // A definition of varId earlier in the block kills every other one and gens
    // itself, so only the LAST such definition before the use matters, and the
    // definitions reaching the block entry matter only when there is none. Read off
    // the variable's run of definitions in this block: rescanning the block up to
    // the use is linear in the block per query, and once jump threading has merged
    // a function into one block, quadratic in the function (101M instructions
    // scanned for a 4,000-statement function in LateConstProp). Walking all the
    // variable's definitions instead is quadratic on pre-SSA IR, where a variable
    // has one per assignment.
    if (const Definition* last = lastDefBefore(block, instrIndex, varId)) {
        result.push_back(last);
        return result;
    }
    appendDefsReachingEntry(block, varId, it->second, result);
    return result;
}

void ReachingDefsResult::appendDefsReachingEntry(const CFGBlock* block, VReg varId,
                                                 const std::vector<size_t>& defs,
                                                 std::vector<const Definition*>& out) const {
    // A slotted variable: the block's reach-in bits over the variable's slot range, in
    // slot order, which is varToDefs order. Testing each of the variable's defs instead is
    // quadratic on pre-SSA IR.
    auto slots = varSlots.find(varId);
    if (slots != varSlots.end() && slots->second.first != slots->second.second) {
        const size_t b = block->id;
        if (b >= reachable.size() || !reachable[b]) return;
        const auto [begin, end] = slots->second;
        denseReachIn[b].forEachSetBitIn(begin, end, [&](size_t slot) {
            out.push_back(&allDefs[defs[slot - begin]]);
        });
        return;
    }
    for (size_t defId : defs)
        if (reachesBlockEntry(defId, block)) out.push_back(&allDefs[defId]);
}

void ReachingDefsAnalysis::collectDefinitions(CFG& cfg, ReachingDefsResult& r) {
    r.allDefs.clear();
    r.varToDefs.clear();
    r.blockRuns.clear();

    CFGBlock* entry = nullptr;
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        if (!entry && block->isEntry()) entry = block.get();

        size_t instrIdx = 0;
        for (const Instruction& instr : block->irBlock->instructions) {
            VReg def = InstrAccess::getDef(instr);
            if (def != NO_REG) {
                size_t defId = r.allDefs.size();
                r.allDefs.push_back(Definition{defId, def, block.get(), instrIdx});
                std::vector<size_t>& ids = r.varToDefs[def];
                ids.push_back(defId);
                // Blocks are walked one at a time, so this block's defs of `def` are
                // the tail of its list: open the run, or extend it.
                auto [run, opened] = r.blockRuns.try_emplace(
                    ReachingDefsResult::runKey(def, block->id),
                    static_cast<uint32_t>(ids.size() - 1), static_cast<uint32_t>(ids.size()));
                if (!opened) run->second.second = static_cast<uint32_t>(ids.size());
            }
            ++instrIdx;
        }
    }

    // A VALUE ARRIVING AT THE FUNCTION IS A DEFINITION, and it has no
    // instruction. Without one recorded, a parameter that is conditionally
    // reassigned looks like it has exactly ONE definition -- the conditional
    // one -- and every consumer of this analysis reads "one reaching def" as
    // "the value is known":
    //
    //     function f(i32 w) { if (w < 0) { w = 0; } ... use w ... }
    //
    // The path that does not take the branch carries the incoming argument and
    // contributes no def record, so `getDefsReachingUse` answers with only the
    // `MOV_RI w, 0`, and ConstProp folds every later use of `w` to zero -- a
    // silent miscompile of the ordinary clamp idiom. `copy_prop.cpp` makes the
    // identical assumption.
    //
    // So the entry block gains a synthetic definition per such variable. It has
    // no constant value attached, which is exactly the point: it makes the
    // merge answer "two definitions", and a consumer that wanted one declines.
    //
    // ONLY for variables the entry block does not define. Entry dominates every
    // block, so a definition there already reaches every later use and a
    // synthetic would be killed on every path before it could be read -- pure
    // cost. This keeps the added definitions to the values that genuinely
    // arrive from outside, rather than one per virtual register.
    if (!entry) return;

    std::unordered_set<VReg> definedInEntry;
    for (const Instruction& instr : entry->irBlock->instructions) {
        VReg def = InstrAccess::getDef(instr);
        if (def != NO_REG) definedInEntry.insert(def);
    }

    std::vector<VReg> needsEntryDef;
    needsEntryDef.reserve(r.varToDefs.size());
    for (const auto& [var, defs] : r.varToDefs) {
        (void)defs;
        if (definedInEntry.count(var) == 0) needsEntryDef.push_back(var);
    }
    // Sorted so the synthetic defIds are stable run to run: these end up in
    // BitVector positions, and an unordered_map's iteration order is not a
    // thing to hang reproducible compiler output on.
    std::sort(needsEntryDef.begin(), needsEntryDef.end());

    for (VReg var : needsEntryDef) {
        size_t defId = r.allDefs.size();
        // ENTRY_DEF_INDEX rather than 0: it has no instruction, and an index shared
        // with a real one would read as a definition at that position in the entry
        // block. `getDefsReachingUse` skips it as an in-block definition
        // (isEntryDef) and reaches it only through the block-entry bits.
        r.allDefs.push_back(Definition{defId, var, entry, ENTRY_DEF_INDEX});
        r.varToDefs[var].push_back(defId);
    }
}
