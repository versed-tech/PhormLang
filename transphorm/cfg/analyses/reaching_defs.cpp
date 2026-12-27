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
#include <span>
#include <stdexcept>
#include <string>
#include <vector>


std::vector<DependencyRunner> ReachingDefsAnalysis::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

// Solve reachIn over the definitions that have a slot (`slotOf[defId] != kNoSlot`),
// writing one row per block id. A variable is either wholly slotted or not at all, so
// a slotted definition's kills are exactly the slotted definitions of its variable.
static void solveDenseReachIn(CFG& cfg, const ReachingDefsResult& r,
                              const std::vector<uint32_t>& slotOf, size_t numSlots,
                              BitMatrix& reachIn) {
    const size_t nb = cfg.numBlocks();
    reachIn.reset(nb, numSlots);
    if (numSlots == 0) return;
    BitMatrix reachOut, gen, kill;
    for (BitMatrix* m : { &reachOut, &gen, &kill }) m->reset(nb, numSlots);

    { CFG_PASS_TIME("ReachingDefs::Init");
    // A slotted variable's slots in THIS numbering (the result's, or the VERIFY check's
    // own): every numbering gives a variable's defs consecutive slots in defsOf order,
    // so the range runs from its first def's slot through its last's. Checked, since the
    // kill below sets the whole range.
    std::vector<char> rangeChecked(r.varDefs.size(), 0);
    auto killSlotsOf = [&](VReg v, size_t inBlock) {
        const std::span<const uint32_t> defs = r.defsOf(v);
        const uint32_t begin = slotOf[defs.front()];
        if (!rangeChecked[v.num()]) {
            rangeChecked[v.num()] = 1;
            for (size_t k = 0; k < defs.size(); ++k)
                if (slotOf[defs[k]] != begin + k)
                    throw std::logic_error("ReachingDefs: v" + std::to_string(v.num()) +
                                           "'s slots are not consecutive in its def order");
        }
        kill.setRange(inBlock, begin, begin + defs.size());
    };
    // By register number: 1 + the id of the block whose last def of it was met last.
    std::vector<size_t> metIn(r.varDefs.size(), 0);
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        // True for the first slotted def of its variable the walk meets in this block, which
        // is the one the block gens: the walk goes from the last def to the first.
        auto meetsFirst = [&](size_t defId) {
            if (slotOf[defId] == ReachingDefsResult::kNoSlot) return false;
            size_t& met = metIn[r.allDefs[defId].varId.num()];
            if (met == block->id + 1) return false;
            met = block->id + 1;
            gen.set(block->id, slotOf[defId]);
            return true;
        };
        // A def kills every other def of its variable: the variable's whole slot range.
        // The def itself in that range changes nothing, since the variable's last def here
        // is in gen and out = gen | (in - kill); walking the variable's defs per def instead
        // is quadratic on pre-SSA IR (a def per assignment).
        const ReachingDefsResult::Range own = r.blockDefs[block->id];
        for (size_t defId = own.end; defId-- > own.begin;)
            if (meetsFirst(defId)) killSlotsOf(r.allDefs[defId].varId, block->id);
        // The synthetic entry definitions come BEFORE every instruction, so the walk meets
        // them last, and any real definition above stands in their place -- which also kills
        // them, with every other definition of a variable this block defines. A variable the
        // entry block leaves alone keeps its synthetic and gens it, which is what
        // carries "this value arrived from outside" into the dataflow.
        if (block->isEntry())
            for (size_t defId = r.firstEntryDef; defId < r.allDefs.size(); ++defId)
                if (r.allDefs[defId].block == block.get()) meetsFirst(defId);
    }
    }   // ReachingDefs::Init

    CFG_PASS_TIME("ReachingDefs::Dataflow");
    // Forward dataflow with union, through the shared solver (gen_kill.h), which commits
    // reachIn on every visit: gated on a reachOut change, a loop latch whose own gen/kill
    // fully shapes its reachOut (`r = r + 1` kills the init def and gens the new one) keeps
    // the same reachOut on every revisit, its reachIn stays frozen at the first visit, and
    // ConstProp takes the loop-carried value for its initial constant.
    solveForwardGenKill(cfg, GenKillMeet::Union, "ReachingDefs", gen, kill, reachIn, reachOut);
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
    size_t numEdgeEnds = 0;
    for (auto& block : cfg.blocks) numEdgeEnds += block->predecessors.size() + block->successors.size();
    r.edgeIds.reserve(numEdgeEnds);
    auto record = [&](const std::vector<CFGBlock*>& neighbours) {
        ReachingDefsResult::Range edges;
        edges.begin = static_cast<uint32_t>(r.edgeIds.size());
        for (const CFGBlock* n : neighbours) r.edgeIds.push_back(static_cast<uint32_t>(n->id));
        edges.end = static_cast<uint32_t>(r.edgeIds.size());
        return edges;
    };
    for (auto& block : cfg.blocks) {
        const size_t id = block->id;
        r.domPre[id] = block->domPre;
        r.domPost[id] = block->domPost;
        r.reachable[id] = block->reachable ? 1 : 0;
        r.preds[id] = record(block->predecessors);
        r.succs[id] = record(block->successors);
    }

    // A variable with two or more real definitions takes the dense dataflow.
    r.slotOf.assign(r.allDefs.size(), ReachingDefsResult::kNoSlot);
    r.realBlockOf.assign(r.allDefs.size(), ReachingDefsResult::kNoSlot);
    r.reachFrom.assign(nb, {});
    // Each variable once, at its first def: its real defs counted in one walk, and a
    // slotted variable's slots made contiguous, in defsOf order (a per-def walk of the
    // variable's defs is quadratic on pre-SSA IR). A synthetic entry def records the block
    // of its variable's last real def.
    uint32_t numSlots = 0;
    for (const Definition& first : r.allDefs) {
        const std::span<const uint32_t> defs = r.defsOf(first.varId);
        if (defs.front() != first.defId) continue;
        size_t real = 0;
        uint32_t lastRealBlock = ReachingDefsResult::kNoSlot;
        for (size_t id : defs) {
            if (r.allDefs[id].isEntryDef()) continue;
            ++real;
            lastRealBlock = static_cast<uint32_t>(r.allDefs[id].block->id);
        }
        for (size_t id : defs) {
            if (r.allDefs[id].isEntryDef() && real > 0) r.realBlockOf[id] = lastRealBlock;
            if (real >= 2) r.slotOf[id] = numSlots++;
        }
    }
    solveDenseReachIn(cfg, r, r.slotOf, numSlots, r.denseReachIn);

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
            for (size_t other : r.defsOf(r.allDefs[id].varId))
                if (denseSlot[other] == ReachingDefsResult::kNoSlot) denseSlot[other] = numDense++;
        BitMatrix full;
        solveDenseReachIn(cfg, r, denseSlot, numDense, full);
        for (auto& block : cfg.blocks) {
            for (size_t id : checked) {
                if (r.reachesBlockEntry(id, block.get()) != full.test(block->id, denseSlot[id])) {
                    const Definition& d = r.allDefs[id];
                    throw std::logic_error("ReachingDefs: sparse answer disagrees with the dense solution in " +
                                           std::string(cfg.function->name.c_str()) + " for v" + std::to_string(d.varId.num()) +
                                           " def#" + std::to_string(d.defId) + " at block " +
                                           blockId(block.get()));
                }
            }
        }
    }

    CFG_DEBUG_PRINT("ReachingDefs", "  %zu definitions, %u dense\n", r.allDefs.size(), numSlots);
    return result;
}

std::span<const uint32_t> ReachingDefsResult::defsOf(VReg var) const {
    const size_t n = var.num();   // NO_REG and the sentinels read as numbers past any table
    if (n >= varDefs.size()) return {};
    return {defsOfVars.data() + varDefs[n].begin, defsOfVars.data() + varDefs[n].end};
}

std::span<const uint32_t> ReachingDefsResult::edgesOf(const Range& r) const {
    return {edgeIds.data() + r.begin, edgeIds.data() + r.end};
}

const std::vector<char>& ReachingDefsResult::reachableFrom(size_t from) const {
    if (!reachFrom[from].empty()) return reachFrom[from];
    CFG_PASS_TIME("ReachingDefs::ReachFrom");
    std::vector<char> seen(reachable.size(), 0);
    std::vector<size_t> stack;
    // Unreachable blocks never run in the dataflow, so they carry nothing onward.
    for (size_t s : edgesOf(succs[from])) if (reachable[s] && !seen[s]) { seen[s] = 1; stack.push_back(s); }
    while (!stack.empty()) {
        const size_t b = stack.back();
        stack.pop_back();
        for (size_t s : edgesOf(succs[b])) if (reachable[s] && !seen[s]) { seen[s] = 1; stack.push_back(s); }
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
        for (size_t p : edgesOf(preds[b]))
            if (reachable[p] && !dominates(realBlock, p)) return true;
        return false;
    }
    const size_t db = d.block->id;
    for (size_t p : edgesOf(preds[b])) {
        if (!reachable[p]) continue;
        if (p == db) return true;
        if (inTree(db) && inTree(p) && dominates(db, p)) return true;
    }
    return reachableFrom(db)[b] != 0;
}

bool ReachingDefsResult::reachesBlockEntry(size_t defId, const CFGBlock* block) const {
    const size_t b = block->id;
    if (b >= reachable.size() || !reachable[b]) return false;
    if (slotOf[defId] != kNoSlot) return denseReachIn.test(b, slotOf[defId]);
    return sparseReaches(allDefs[defId], b);
}

DefinitionList ReachingDefsResult::getReachingDefs(const CFGBlock* block, VReg varId) const {
    DefinitionList result;
    appendDefsReachingEntry(block, varId, result);
    return result;
}

const Definition* ReachingDefsResult::lastDefBefore(const CFGBlock* block, size_t instrIndex,
                                                    VReg varId) const {
    const std::span<const uint32_t> ids = defsOf(varId);
    if (ids.empty() || block->id >= blockDefs.size()) return nullptr;
    // DefIds ascend through the block's instructions, so the variable's definitions before
    // the use are the ids below this block's plus its own before instrIndex. The last of
    // them is the answer when it is this block's.
    const Range own = blockDefs[block->id];
    auto pos = std::partition_point(ids.begin(), ids.end(), [&](uint32_t defId) {
        return defId < own.begin || (defId < own.end && allDefs[defId].instrIndex < instrIndex);
    });
    if (pos == ids.begin() || *(pos - 1) < own.begin) return nullptr;
    return &allDefs[*(pos - 1)];
}

DefinitionList ReachingDefsResult::getDefsReachingUse(
    const CFGBlock* block, size_t instrIndex, VReg varId) const
{
    DefinitionList result;

    // A definition of varId earlier in the block kills every other one and gens
    // itself, so only the LAST such definition before the use matters, and the
    // definitions reaching the block entry matter only when there is none. Read off
    // the variable's own definitions by binary search: rescanning the block up to
    // the use is linear in the block per query, and once jump threading has merged
    // a function into one block, quadratic in the function (101M instructions
    // scanned for a 4,000-statement function in LateConstProp). Walking all the
    // variable's definitions instead is quadratic on pre-SSA IR, where a variable
    // has one per assignment.
    if (const Definition* last = lastDefBefore(block, instrIndex, varId)) {
        result.push_back(last);
        return result;
    }
    appendDefsReachingEntry(block, varId, result);
    return result;
}

void ReachingDefsResult::appendDefsReachingEntry(const CFGBlock* block, VReg varId,
                                                 DefinitionList& out) const {
    const std::span<const uint32_t> defs = defsOf(varId);
    if (defs.empty()) return;
    // A slotted variable: the block's reach-in bits over the variable's slot range, in
    // slot order, which is defsOf order. Testing each of the variable's defs instead is
    // quadratic on pre-SSA IR.
    const uint32_t begin = slotOf[defs.front()];
    if (begin != kNoSlot) {
        const size_t b = block->id;
        if (b >= reachable.size() || !reachable[b]) return;
        const uint32_t end = begin + static_cast<uint32_t>(defs.size());
        denseReachIn.view(b).forEachSetBitIn(begin, end, [&](size_t slot) {
            out.push_back(&allDefs[defs[slot - begin]]);
        });
        return;
    }
    for (size_t defId : defs)
        if (reachesBlockEntry(defId, block)) out.push_back(&allDefs[defId]);
}

void ReachingDefsAnalysis::collectDefinitions(CFG& cfg, ReachingDefsResult& r) {
    size_t numInstrs = 0;
    for (const auto& block : cfg.blocks)
        if (block->reachable) numInstrs += block->irBlock->instructions.size();
    r.allDefs.reserve(numInstrs);
    r.blockDefs.assign(cfg.numBlocks(), {});

    CFGBlock* entry = nullptr;
    size_t numRegs = 0;   // one past the highest register number defined
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        if (!entry && block->isEntry()) entry = block.get();

        ReachingDefsResult::Range& own = r.blockDefs[block->id];
        own.begin = static_cast<uint32_t>(r.allDefs.size());
        size_t instrIdx = 0;
        for (const Instruction& instr : block->irBlock->instructions) {
            VReg def = InstrAccess::getDef(instr);
            if (def != NO_REG) {
                if (def.num() > kVRegIdMask)
                    throw std::logic_error("ReachingDefs: an instruction in " +
                                           std::string(cfg.function->name.c_str()) +
                                           " defines a register sentinel");
                r.allDefs.push_back(Definition{r.allDefs.size(), def, block.get(), instrIdx});
                numRegs = std::max<size_t>(numRegs, def.num() + 1);
            }
            ++instrIdx;
        }
        own.end = static_cast<uint32_t>(r.allDefs.size());
    }
    r.firstEntryDef = static_cast<uint32_t>(r.allDefs.size());
    r.varDefs.assign(numRegs, {});
    addEntryDefinitions(entry, r);

    // Each variable's defIds, ascending: counted, given their place, then written in order.
    for (const Definition& d : r.allDefs) ++r.varDefs[d.varId.num()].end;
    uint32_t next = 0;
    for (ReachingDefsResult::Range& v : r.varDefs) {
        const uint32_t count = v.end;
        v.begin = v.end = next;
        next += count;
    }
    r.defsOfVars.resize(r.allDefs.size());
    for (const Definition& d : r.allDefs)
        r.defsOfVars[r.varDefs[d.varId.num()].end++] = static_cast<uint32_t>(d.defId);
}

void ReachingDefsAnalysis::addEntryDefinitions(CFGBlock* entry, ReachingDefsResult& r) {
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

    // By register number: the variable to give a definition, NO_REG where it needs none.
    std::vector<VReg> needsEntryDef(r.varDefs.size(), NO_REG);
    for (const Definition& d : r.allDefs) needsEntryDef[d.varId.num()] = d.varId;
    const ReachingDefsResult::Range inEntry = r.blockDefs[entry->id];
    for (uint32_t id = inEntry.begin; id < inEntry.end; ++id)
        needsEntryDef[r.allDefs[id].varId.num()] = NO_REG;

    // In register order, so the synthetic defIds, which end up in BitVector positions, are
    // stable run to run.
    for (VReg var : needsEntryDef) {
        if (var == NO_REG) continue;
        // ENTRY_DEF_INDEX rather than 0: it has no instruction, and an index shared
        // with a real one would read as a definition at that position in the entry
        // block. `getDefsReachingUse` never finds it as an in-block definition (its
        // defId is past every block's) and reaches it only through the block-entry bits.
        r.allDefs.push_back(Definition{r.allDefs.size(), var, entry, ENTRY_DEF_INDEX});
    }
}
