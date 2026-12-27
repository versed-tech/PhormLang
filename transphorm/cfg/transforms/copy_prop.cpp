#include <transphorm/cfg/transforms/copy_prop.h>

#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>    // CFG_PASS_TIME : the pass's phases
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>       // kCopyPropLimit

#include <transphorm/cfg/analyses/liveness.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/reaching_defs.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/loop_invariance.h>   // blockInLoop (parent-chain membership)
#include <transphorm/cfg/verify.h>                       // phorm_verify: the liveness index's oracle

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>


Flag kCopyPropRetire{"copyprop-retire", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "copy propagation retires a value's copies when each can be rewritten everywhere it is read in its block. Default ON; =0 declines them"};

std::vector<DependencyRunner> CopyPropagation::dependencies() {
    // LoopAnalysis for the loop-boundary guard in run(): `block->loop` must be
    // current to tell an in-loop copy from an out-of-loop use. LivenessAnalysis for
    // the call guard: whether the copy's source is already live at the use.
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
             CFG2_ANALYSIS_DEP(LoopAnalysis),
             CFG2_ANALYSIS_DEP(LivenessAnalysis) };
}

// Is there a FULL-CLOBBER CALL anywhere on a path from (defBlock, defIdx) to
// (useBlock, useIdx)?
//
// A copy taken before a call and read after it is the carry-across-the-call shape:
// the copy is WHY the value survives, so rewriting the later use back to the
// pre-call name undoes what CallSplits / computeLiveAcrossCall arranged. The
// same-block case is a straight scan; across blocks it needs the walk, because the
// call can sit in any block between.
//
// Conservative by construction: any call on ANY path counts, reachable or not from
// this particular execution. Declining a propagation is only ever a missed
// optimization.
//
// Consulted only when the source is NOT live at the use. When it is, it is live at
// every point between the copy and the use (no redefinition: isRedefinedBetween), so
// it already crosses every call there and the rewrite lengthens nothing; declining
// then keeps a second name for one value alive across the call, which the spiller
// counts and spills as two (tree_sum: each array pointer and its inline copy).
// Whether a full-clobber call sits at an index in [from, to) of `b`: a binary search of
// the block's call positions, gathered at its first question (this pass rewrites operands
// only, so they hold for the whole pass). A scan of the range per query would be quadratic
// in a long block, a copy at its top read near its bottom.
struct CopyPropCallIndex {
    FlatMap<const CFGBlock*, std::vector<size_t>> positions;
    bool inRange(CFGBlock* b, size_t from, size_t to);
};

bool CopyPropCallIndex::inRange(CFGBlock* b, size_t from, size_t to) {
    if (!b || !b->irBlock || from >= to) return false;
    auto [it, fresh] = positions.try_emplace(b);
    if (fresh) {
        const auto& ins = b->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i)
            if (InstrAccess::isFullClobberCall(ins[i].op)) it->second.push_back(i);
    }
    auto pos = std::lower_bound(it->second.begin(), it->second.end(), from);
    return pos != it->second.end() && *pos < to;
}

// LivenessAnalysis::isLiveBefore for this pass's queries, which are all at the walk's current
// instruction: the first liveness event of `v` from there on, else the block's live-out. The
// walk rewrites operands only in its current instruction, so every later position is as the
// block's first question found it -- those are indexed then, each register's first event per
// instruction in position order -- and the current one is read as it now stands. A scan to
// the block's end per query was quadratic in a long block: 151 of the 178 ms copy
// propagation spent in math.powf_rare at -O2 (2026-11-08).
struct CopyPropLiveIndex {
    // Per block, its events in ascending order: by register, a register's by position. One
    // sorted buffer for the block, since a list per register would be a few entries each.
    FlatMap<const CFGBlock*, std::vector<uint64_t>> events;
    // Register number, position, then the def bit.
    static uint64_t event(VReg v, size_t pos, bool isDef) {
        return static_cast<uint64_t>(v.num()) << 32 | static_cast<uint64_t>(pos) << 1 | (isDef ? 1 : 0);
    }
    bool isLiveBefore(const CFGBlock* b, size_t idx, VReg v);
};

bool CopyPropLiveIndex::isLiveBefore(const CFGBlock* b, size_t idx, VReg v) {
    const size_t numVars = b->liveOut.size();
    if (v == NO_REG || static_cast<size_t>(v.num()) >= numVars) return false;
    const auto& ins = b->irBlock->instructions;
    auto [it, fresh] = events.try_emplace(b);
    std::vector<uint64_t>& ev = it->second;
    if (fresh) {
        if (ins.size() > INT32_MAX)
            throw std::length_error("CopyProp: a block of " + std::to_string(ins.size()) +
                                    " instructions does not fit the liveness index's positions");
        ev.reserve(ins.size() * 3);
        VRegList seenHere;   // an instruction's few registers: its first event each
        for (size_t i = 0; i < ins.size(); ++i) {
            seenHere.clear();
            forEachLivenessEventAt(ins[i], numVars, [&](VReg reg, bool isDef) {
                if (std::find(seenHere.begin(), seenHere.end(), reg) != seenHere.end()) return;
                seenHere.push_back(reg);
                ev.push_back(event(reg, i, isDef));
            });
        }
        std::sort(ev.begin(), ev.end());
    }
    auto answer = [&]() -> bool {
        enum { None, Use, Def } first = None;
        if (idx < ins.size())
            forEachLivenessEventAt(ins[idx], numVars, [&](VReg reg, bool isDef) {
                if (reg == v && first == None) first = isDef ? Def : Use;
            });
        if (first != None) return first == Use;
        const auto next = std::upper_bound(ev.begin(), ev.end(), event(v, idx, true));
        if (next != ev.end() && *next >> 32 == v.num()) return (*next & 1) == 0;
        return b->liveOut.test(static_cast<size_t>(v.num()));
    };
    const bool live = answer();
    // Oracle: the scan to the block's end this index replaces.
    if (phorm_verify::enabled() && live != LivenessAnalysis::isLiveBefore(b, idx, v))
        throw std::logic_error("CopyProp: the liveness index disagrees with the block scan for v" +
                               std::to_string(v.num()) + " at [" + std::to_string(idx) + "]");
    return live;
}

static bool crossesFullClobberCall(CopyPropCallIndex& calls, CFGBlock* defBlock, size_t defIdx,
                                   CFGBlock* useBlock, size_t useIdx) {
    auto callInRange = [&](CFGBlock* b, size_t from, size_t to) {
        return calls.inRange(b, from, to);
    };
    if (defBlock == useBlock && defIdx < useIdx)
        return callInRange(defBlock, defIdx + 1, useIdx);

    // After the copy in its own block, and before the use in its own block.
    if (defBlock && defBlock->irBlock &&
        callInRange(defBlock, defIdx + 1, defBlock->irBlock->instructions.size()))
        return true;
    if (callInRange(useBlock, 0, useIdx)) return true;

    // Every block strictly between, by forward walk from the copy's successors.
    FlatSet<CFGBlock*> seenBlk;
    std::vector<CFGBlock*> work;
    if (defBlock) for (CFGBlock* s : defBlock->successors) work.push_back(s);
    while (!work.empty()) {
        CFGBlock* b = work.back();
        work.pop_back();
        if (!b || b == useBlock || !seenBlk.insert(b).second) continue;
        if (!b->irBlock) continue;
        if (callInRange(b, 0, b->irBlock->instructions.size())) return true;
        for (CFGBlock* s : b->successors) work.push_back(s);
    }
    return false;
}

// `lea r, [b + 0]` is a copy: a first field's address is its struct's. IRGen emits one
// for every offset-0 field access, and left as an LEA it gives the same pointer a
// second name that LoadCSE's and the branch folds' copy-follow cannot see through.
// Rewritten before the copy map below so the rest of this pass propagates it; the
// defs are unchanged, so the reaching-defs result stays valid.
bool copyPropZeroLeaToCopy(CFG& cfg) {
    static const bool zeroLea = kCopyPropZeroLea.asBool();
    if (!zeroLea) return false;
    bool modified = false;
    for (auto& block : cfg.blocks) {
        if (!block->reachable || !block->irBlock) continue;
        for (Instruction& in : block->irBlock->instructions) {
            if (in.op != Op::LEA_R) continue;
            const MemOperand addr = memOperand(in);
            const RegAddr* r = std::get_if<RegAddr>(&addr);
            if (!r || r->disp != 0 || r->index != NO_REG || r->base == NO_REG ||
                !x64::isVirtualReg(in.rd) || !x64::isVirtualReg(r->base))
                continue;
            CFG_DEBUG_PRINT("CopyProp", "  zero lea -> copy: v%d <- v%d\n",
                            static_cast<int>(in.rd.num()), static_cast<int>(in.rs1.num()));
            dropMemOperand(in);   // the base stays in rs1 as the source
            in.op = Op::MOV_RR;
            in.size = 8;
            modified = true;
        }
    }
    return modified;
}

// Build map: defId -> copy source VReg (for COPY definitions)
FlatMap<size_t, VReg> copyPropBuildCopySourceMap(CFG& cfg, const ReachingDefsResult& rda) {
    FlatMap<size_t, VReg> defToCopySource;
    size_t fpMoves = 0;   // movsd / movss taken as value copies (valueCopySource)
    for (const auto& def : rda.definitions()) {
        if (!def.block->reachable) continue;
        if (def.instrIndex >= def.block->irBlock->instructions.size()) continue;

        const Instruction& instr = def.block->irBlock->instructions[def.instrIndex];
        // A MOV_RR that is EXPLICITLY 8 bytes wide is as much a value copy as COPY
        // is: the inlined `len()` hands its result back through `mov v68, v67`, so
        // the bounds compare reads v68 and, unpropagated, the copy survives into
        // the hot loop, where unrolling replicates it per element (32 -> 25
        // instructions per 4 elements on a bounds-checked traverse).
        //
        // `size == 8` ONLY, NOT `isFullWidthMovRR`. That predicate also admits
        // `size == 0`, which is correct where peephole uses it -- post-regalloc,
        // where widths are stamped -- but PRE-regalloc 0 means UNSET, not 64-bit,
        // and treating an unset width as a full copy substitutes a value that
        // differs in its upper bits.
        //
        // The bisect handles are the right tools if a propagation defect
        // appears: `copyprop-limit` stops after N rewrites in the
        // `cfg-debug-fn` function, `copyprop-skip` performs all but rewrite N.
        // PHORM_FORCE_RECOMPILE=1 is REQUIRED with either: copyprop-limit is in the
        // pmod fingerprint while cfg-debug-fn is RuntimeOnly, so without it two runs
        // sharing a limit reuse each other's modules and the narrowing reports
        // nonsense.
        // A MOV_RR is a value copy too, but `size == 8` DOES NOT MEAN the value is
        // 8 bytes: ir_core.h states it is "the width of the COPY, i.e. the whole
        // register". The value's width is the vreg's
        // VRegClass, recorded at creation and NOT derivable from the instructions.
        //
        // So substituting across a CLASS CHANGE is a miscompile, not a copy: `t` is
        // a u32 (class 4) assigned from a 64-bit sum (class 8). The move copies all
        // 64 bits, so the two agree at that instant, but it is `t`'s CLASS that
        // makes its spill/reload truncate to 32 bits -- which is how the u32 wrap
        // is materialised. Substituting the wide name deletes the wrap.
        // Require the SAME class on both sides, which is the contract
        // inheritVRegClass exists to preserve.
        // The gate is InstrAccess::valueCopySource, shared with SSA CSE's copy
        // look-through, and both of its conditions are load-bearing: `size == 8`
        // because PRE-regalloc 0 means UNSET rather than 64-bit, and the same class
        // because a size-8 MOV_RR can cross a VReg CLASS change, where substituting
        // the wide name deletes a narrowing the class was carrying (the two notes
        // above).
        const VReg src = InstrAccess::valueCopySource(*cfg.function, instr);
        // A declined size-8 MOV_RR says which side had no class, or which classes
        // differed: an unclassed vreg reads as -1, and that is what separated two
        // otherwise identical compiles of one function when IRGen lost its classes.
        if (instr.op == Op::MOV_RR && instr.size == 8 && src == NO_REG) {
            const Function::VRegType a = cfg.function->typeOf(instr.rd);
            const Function::VRegType b = cfg.function->typeOf(instr.rs1);
            CFG_DEBUG_PRINT("CopyProp", "  not a copy (class): v%d<-v%d rd=%d/%d rs=%d/%d\n",
                            static_cast<int>(instr.rd.num()), static_cast<int>(instr.rs1.num()),
                            a.known ? (int)a.bytes : -1, a.known ? (int)a.isSigned : -1,
                            b.known ? (int)b.bytes : -1, b.known ? (int)b.isSigned : -1);
        }
        // Physical registers (prologue/epilogue) are excluded by the shared gate too.
        if (src != NO_REG) defToCopySource[def.defId] = src;
        if (src != NO_REG && (instr.op == Op::MOVSD_RR || instr.op == Op::MOVSS_RR)) ++fpMoves;
    }
    if (fpMoves)
        CFG_DEBUG_PRINT("CopyProp", "%s: %zu FP register move(s) taken as value copies\n",
                        cfg.function->name.c_str(), fpMoves);
    return defToCopySource;
}

// Recorded for the trace: WHICH instruction licensed the rewrite,
// and at what width. The renderer shows neither, and width is the
// whole question for a narrowing move.
struct CopyPropCopyInfo {
    Op op = OpRegistry::NOP;
    int size = -1;
    uint32_t flags = 0;
};

// Whether rewriteUse rewrites the use slot `u` of `in`.
static bool copyPropRewrites(const Instruction& in, const VReg& u, bool liveSource) {
    if (in.op == OpRegistry::PHI) return false;
    if (&u == &in.rs1) return in.rs1 != in.rd;
    if (&u == &in.rs2) return true;
    if (!liveSource || !isCallOp(in.op) || in.callArgs.empty()) return false;
    return std::any_of(in.callArgs.begin(), in.callArgs.end(), [&](const VReg& a) { return &a == &u; });
}

// The copies this pass can retire outright: every use in the copy's own block, after it, in a
// slot the pass rewrites, and one definition each of the copy and its source. The source then
// takes the copy's place over the copy's whole range, one name for one, so no point holds
// more values than before and neither the call rule nor the use-block rule (isRedefinedBetween)
// has anything to protect. Taken where one value has two or more of them, which become one
// name: a table's rows each copy the constants they share, and held apart the live set at the
// table's allocation was the row count.
//
// An only copy stays. A load and a store of one address each read it through a copy, which is
// what lets the address fold into both operands; FpContract tells a loop-carried chain, and SLP
// matches its lanes, by code that still has them.
static VRegSet copyPropRetired(const CFG& cfg, const ReachingDefsResult& rda, bool liveSource) {
    struct Copy {
        VReg source;
        const CFGBlock* block;
        size_t at;
        const char* kept;   // why it cannot be retired
        VReg root;
    };
    VRegMap<Copy> copies;
    std::vector<VReg> order;
    // The one real definition of v, null for none (a parameter); false for more than one.
    auto onlyDef = [&](VReg v, const Definition*& def) {
        def = nullptr;
        for (size_t id : rda.defsOf(v)) {
            if (rda.allDefs[id].isEntryDef()) continue;
            if (def) return false;
            def = &rda.allDefs[id];
        }
        return true;
    };
    for (const auto& b : cfg.blocks) {
        if (!b->reachable || !b->irBlock) continue;
        const auto& ins = b->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const VReg src = InstrAccess::valueCopySource(*cfg.function, ins[i]);
            const Definition* copyDef = nullptr;
            const Definition* srcDef = nullptr;
            if (src == NO_REG || !onlyDef(ins[i].rd, copyDef) || !onlyDef(src, srcDef)) continue;
            if (srcDef && srcDef->block == b.get() && srcDef->instrIndex > i) continue;
            copies.emplace(ins[i].rd, Copy{src, b.get(), i, nullptr, NO_REG});
            order.push_back(ins[i].rd);
        }
    }
    VRegSet retired;
    if (copies.size() < 2) return retired;
    for (const auto& b : cfg.blocks) {
        if (!b->reachable || !b->irBlock) continue;
        const auto& ins = b->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i)
            InstrAccess::forEachUseSlot(ins[i], [&](const VReg& u) {
                auto it = copies.find(u);
                if (it == copies.end() || it->second.kept) return;
                Copy& c = it->second;
                if (c.block != b.get()) c.kept = "read in another block";
                else if (i <= c.at) c.kept = "read before it";
                else if (!copyPropRewrites(ins[i], u, liveSource)) c.kept = "a use is not rewritable";
            });
    }
    // A copy of a retired copy is a copy of what that one names; it comes later in its block.
    VRegMap<size_t> names;
    for (VReg v : order) {
        Copy& c = copies.at(v);
        if (c.kept) continue;
        auto from = copies.find(c.source);
        c.root = from != copies.end() && from->second.root != NO_REG ? from->second.root : c.source;
        ++names[c.root];
    }
    for (VReg v : order) {
        const Copy& c = copies.at(v);
        const bool taken = !c.kept && names[c.root] >= 2;
        if (taken) retired.insert(v);
        CFG_DEBUG_PRINT("CopyProp", "  copy v%u of v%u: %s\n", v.num(), c.source.num(),
                        taken ? "retired" : c.kept ? c.kept : "its source's only one");
    }
    CFG_PASS_COUNT("CopyProp::Retired(1ms=1)", retired.size());
    return retired;
}

// The state one run() shares across its per-block and per-use phases.
struct CopyPropRun {
    CFG& cfg;
    const ReachingDefsResult& rda;
    const FlatMap<size_t, VReg>& defToCopySource;
    CopyPropCallIndex calls{};
    bool liveSource = false;
    bool limitThisFn = false;
    bool skipThisFn = false;
    int copyPropLimit = 0;
    int copyPropSkip = 0;
    int& seen;
    int& done;
    bool modified = false;
    size_t propagations = 0;
    CopyPropLiveIndex live{};
    VRegSet retired{};   // copyPropRetired
};

bool CopyPropagation::run(CFG& cfg, AnalysisManager& am) {
    // Bisect handle, scoped to ONE function and counted WITHIN it. A
    // process-global counter is useless here: it also counts the rewrites made
    // while compiling the std modules, and because this flag is in the pmod
    // fingerprint the first run at a given limit is cold and later ones warm, so
    // the same N cuts at a different place each time. That is what made an
    // earlier bisect report a boundary that did not reproduce.
    static const int copyPropLimit = kCopyPropLimit.asInt();
    static const int copyPropSkip  = kCopyPropSkip.asInt();
    static const bool liveSource   = kCopyPropLiveSource.asBool();
    const bool bisectThisFn =
        cfg.function && cfgDebugFnMatches(cfg.function->name.c_str());
    const bool limitThisFn = bisectThisFn && copyPropLimit >= 0;
    const bool skipThisFn  = bisectThisFn && copyPropSkip  >= 0;
    // Counts CANDIDATES, not rewrites, so a skipped one still advances the number
    // and the numbering matches the trace whether or not a skip is active.
    //
    // PERSISTS ACROSS INVOCATIONS of the bisected function. This pass runs several
    // times per function, and a per-call counter would make `copyprop-limit=N` mean "at
    // most N per invocation" rather than "the function's first N rewrites" -- so the
    // boundary it reports would not be the rewrite it appears to name.
    static int seenPersist = 0;
    static int donePersist = 0;
    int localSeen = 0;
    int localDone = 0;
    int& seen = bisectThisFn ? seenPersist : localSeen;
    int& done = bisectThisFn ? donePersist : localDone;
    CFG_DEBUG_PRINT("CopyProp", "%s: starting\n", cfg.function->name.c_str());

    // Reaching definitions (cached by the AnalysisManager, invalidated by
    // changeKind).
    std::optional<cfg_pass_timer::Scope> phase;
    phase.emplace("CopyProp::ReachingDefs");
    auto rdaPtr = am.getResult<ReachingDefsAnalysis>(cfg);
    const ReachingDefsResult& rda = *rdaPtr;

    phase.emplace("CopyProp::Prepare");
    bool modified = copyPropZeroLeaToCopy(cfg);

    const FlatMap<size_t, VReg> defToCopySource = copyPropBuildCopySourceMap(cfg, rda);
    phase.emplace("CopyProp::Propagate");

    CopyPropRun r{cfg, rda, defToCopySource, {}, liveSource, limitThisFn, skipThisFn,
                  copyPropLimit, copyPropSkip, seen, done, modified, 0};
    static const bool retire = kCopyPropRetire.asBool();
    if (retire) {
        CFG_PASS_TIME("CopyProp::Retire");
        r.retired = copyPropRetired(cfg, rda, liveSource);
    }

    // Process each reachable block
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        propagateBlock(r, block.get());
    }

    CFG_DEBUG_PRINT("CopyProp", "  %zu copies propagated\n", r.propagations);
    return r.modified;
}

// Walk one block, rewriting each use to the source of the copy that defines it, and
// tracking the block's local copies as they are made and killed.
void CopyPropagation::propagateBlock(CopyPropRun& r, CFGBlock* block) {
    // Track local copies: dest VReg -> source VReg
    VRegToVReg localCopies;

    size_t instrIdx = 0;
    for (Instruction& instr : block->irBlock->instructions) {
        // Collect uses for this instruction
        VRegList uses;
        InstrAccess::getUses(instr, uses);

        // Try to propagate copies into each use
        for (VReg use : uses) {
            if (use == NO_REG) continue;

            CopyPropCopyInfo info;
            const VReg replacement = findReplacement(r, block, instrIdx, instr, use, localCopies, info);
            if (replacement == NO_REG || replacement == use) continue;
            rewriteUse(r, block, instrIdx, instr, use, replacement, info);
        }

        // Track copies (skip physical registers). Same test as the reaching-defs
        // map above, the SAME-CLASS requirement included, or the local and global
        // halves would recognise different instructions as copies.
        const bool localSameClass = [&] {
            const Function::VRegType a = r.cfg.function->typeOf(instr.rd);
            const Function::VRegType b = r.cfg.function->typeOf(instr.rs1);
            if (!a.known || !b.known) return false;
            return a.bytes == b.bytes && a.isSigned == b.isSigned;
        }();
        if ((instr.op == Op::COPY ||
             (instr.op == Op::MOV_RR && instr.size == 8 && localSameClass)) &&
            instr.rd != NO_REG && instr.rs1 != NO_REG
            && instr.rd.num() >= x64::kFirstVirtualReg
            && instr.rs1.num() >= x64::kFirstVirtualReg) {
            localCopies[instr.rd] = instr.rs1;
        }

        // Kill copies when source or dest is redefined
        VReg def = InstrAccess::getDef(instr);
        if (def != NO_REG) {
            CFG_PASS_TIME("CopyProp::Kill");
            // Remove any copy that has def as its source
            VRegList toErase;
            for (auto& [dest, src] : localCopies) {
                if (src == def) {
                    toErase.push_back(dest);
                }
            }
            for (VReg d : toErase) {
                localCopies.erase(d);
            }
            // Remove copy TO this variable (it's being redefined)
            localCopies.erase(def);
        }

        ++instrIdx;
    }
}

// The VReg `use` should be rewritten to (NO_REG for none), from a local copy or from the
// single reaching definition; `info` records the copy that licensed it.
VReg CopyPropagation::findReplacement(CopyPropRun& r, CFGBlock* block, size_t instrIdx,
                                      Instruction& instr, VReg use, VRegToVReg& localCopies,
                                      CopyPropCopyInfo& info) {
    VReg replacement = NO_REG;
    // Check local copies first
    auto localIt = localCopies.find(use);
    if (localIt != localCopies.end()) {
        replacement = localIt->second;
    } else {
        // Check reaching definitions
        auto defs = r.rda.getDefsReachingUse(block, instrIdx, use);
        if (defs.size() == 1) {
            // READ THE DEFINING INSTRUCTION NOW, and only use the
            // pre-pass map to decide the def WAS a copy. This pass
            // rewrites operands IN PLACE as it walks, so a source
            // recorded before the walk can already be stale:
            //   @blk[1] v45 -> v47 in mov v44, v47   (v44 now reads v47)
            //   @blk[4] v44 -> v45 in mov v20, v45   (map still said v45)
            // Taking rs1 from the live instruction keeps the substitution
            // consistent with what the def actually holds.
            auto it = r.defToCopySource.find(defs[0]->defId);
            const auto& dinstrs = defs[0]->block->irBlock->instructions;
            if (it != r.defToCopySource.end() &&
                defs[0]->instrIndex < dinstrs.size()) {
                const Instruction& dins = dinstrs[defs[0]->instrIndex];
                VReg sourceVar = dins.rs1;
                if (sourceVar == NO_REG) return NO_REG;
                info.op = dins.op;
                info.size = dins.size;
                info.flags = dins.flags;
                // The walk may have renamed the copy's source since: it still has to be
                // unchanged here.
                if (r.retired.count(use)) {
                    const Definition* last = r.rda.lastDefBefore(block, instrIdx, sourceVar);
                    if (!last || last->instrIndex < defs[0]->instrIndex) return sourceVar;
                }
                // NEVER OUT OF THE LOOP THE COPY LIVES IN. A copy inside a
                // loop whose destination is read AFTER it is the loop's
                // accumulator update, and its source is the value BEFORE
                // that update. The two are equal at the exit only because
                // the copy is the last write, which is an accident of the
                // current instruction order rather than a property of the
                // value -- so the rewrite pins the exit to an INTERMEDIATE.
                // Reassociate then legitimately restructures the body's add
                // chain into a closed form and the exit no longer names the
                // sum at all:
                //   do.body: add v27, v24 ... add v56, v55, 28 ; mov v57, v56
                //   do.end:  mov rax, v27          <- the intermediate
                // (`do { s += i; ++i; } while (i < n)` would return 0
                // instead of 45.) It also
                // lengthens a loop-carried live range, which is a
                // pessimization even where it happens to stay correct.
                CFGBlock* defBlk = defs[0]->block;
                const bool pLoop = defBlk && defBlk->loop &&
                    !blockInLoop(block, defBlk->loop);
                bool crosses = false;
                if (!pLoop) {
                    CFG_PASS_TIME("CopyProp::CrossesCall");
                    crosses = crossesFullClobberCall(r.calls, defBlk, defs[0]->instrIndex, block, instrIdx);
                }
                bool liveAt = false;
                if (crosses && r.liveSource) {
                    CFG_PASS_TIME("CopyProp::LiveBefore");
                    liveAt = r.live.isLiveBefore(block, instrIdx, sourceVar);
                }
                const bool pCall = crosses && !liveAt;
                bool pRedef = false;
                if (!pLoop && !pCall) {
                    CFG_PASS_TIME("CopyProp::Redefined");
                    pRedef = isRedefinedBetween(r.rda, r.calls, r.live, defs[0], block, instrIdx, sourceVar);
                }
                if (pLoop || pCall || pRedef)
                    CFG_DEBUG_PRINT("CopyProp",
                                    "    declined v%d -> v%d @%s[%zu] (%s) in %s\n",
                                    static_cast<int>(use.num()), static_cast<int>(sourceVar.num()),
                                    blockId(block).c_str(), instrIdx,
                                    pLoop ? "leaves loop" : pCall ? "crosses call"
                                                                  : "source redefined",
                                    renderInstr(instr).c_str());
                if (pLoop || pCall) return NO_REG;
                if (!pRedef) {
                    replacement = sourceVar;
                }
            }
        }
    }
    return replacement;
}

// Rewrite `use` to `replacement` in `instr` (subject to the bisect handles), counting and
// tracing the rewrite.
void CopyPropagation::rewriteUse(CopyPropRun& r, CFGBlock* block, size_t instrIdx,
                                 Instruction& instr, VReg use, VReg replacement,
                                 const CopyPropCopyInfo& info) {
    // BISECT HANDLE. With `cfg-debug-fn` naming one function,
    // binary-search `copyprop-limit` against a value oracle: the first
    // N that fails names rewrite N WITHIN that function, which the
    // trace below identifies exactly. Default -1 disables it.
    // NOT INTO AN INSTRUCTION THAT REDEFINES THE SOURCE. This is the
    // last instruction at which the copy still holds, and inside a LOOP
    // it is exactly where the two names diverge: the next iteration
    // reads the value this instruction just wrote, while the copy's
    // destination still holds the original.
    //
    // The local-copies path cannot see this on its own -- it kills a
    // copy when the source is redefined, but that kill runs AFTER this
    // instruction's uses have been rewritten, so the one instruction
    // where it matters is already rewritten.
    //
    // E.g. a self-referential address step:
    //   correct     lea rcx, [rbx + rdi + 4]   ; rd=v1 rs2=v7
    //   miscompiled lea rcx, [rbx + rcx + 4]   ; rd=v1 rs2=v1
    // The pointer then advances every iteration instead of being
    // recomputed.
    if (replacement == InstrAccess::getDef(instr)) return;
    ++r.seen;
    if (r.limitThisFn && r.done >= r.copyPropLimit) return;
    if (r.skipThisFn && r.seen == r.copyPropSkip) {
        CFG_DEBUG_PRINT("CopyProp", "    SKIP #%d v%d -> v%d in %s\n",
                        r.seen, static_cast<int>(use.num()), static_cast<int>(replacement.num()),
                        renderInstr(instr).c_str());
        return;
    }
    // Never propagate physical registers
    if (replacement.num() < x64::kFirstVirtualReg) return;
    if (use.num() < x64::kFirstVirtualReg) return;

    // Replace the use in the instruction. Post-3-address all
    // sources live in rs1/rs2; rd is purely a def and is never
    // replaced here.
    bool replaced = false;

    // NOT rs1 WHEN IT ALIASES rd: that is the TWO-ADDRESS form this IR
    // uses (`rd op= rs2`, rs1 required to equal rd), and breaking the tie
    // turns the instruction into a three-address one. `not v49` with
    // rd=rs1=v49 and `rol v54, v54, 5` are the shapes in the SHA-1 round.
    if (instr.rs1 == use && instr.rs1 != instr.rd) {
        instr.rs1 = replacement;
        replaced = true;
    }
    if (instr.rs2 == use) {
        instr.rs2 = replacement;
        replaced = true;
    }
    // A call's arguments are uses too, and an inlined body's copy of a
    // parameter is often read ONLY as one. Not a PHI's: those are edge uses,
    // which a reaching-def query at this instruction does not describe.
    if (r.liveSource && isCallOp(instr.op)) {
        for (VReg& a : instr.callArgs) {
            if (a != use) continue;
            a = replacement;
            replaced = true;
        }
    }

    if (replaced) {
        r.modified = true;
        ++r.propagations;
        ++r.done;
        // Per-propagation trace. The count alone cannot say WHICH
        // rewrite broke a program, which is the only question that
        // matters once one has.
        CFG_DEBUG_PRINT("CopyProp",
                        "    #%d %s @%s[%zu] v%d -> v%d in %s "
                        "| copy: %s size=%d flags=0x%x\n",
                        r.seen,
                        r.cfg.function ? r.cfg.function->name.c_str() : "?",
                        blockId(block).c_str(), instrIdx,
                        static_cast<int>(use.num()), static_cast<int>(replacement.num()),
                        renderInstr(instr).c_str(),
                        opToString(info.op), (int)info.size,
                        (unsigned)info.flags);
    }
}

bool CopyPropagation::isRedefinedBetween(const ReachingDefsResult& rda,
                                          CopyPropCallIndex& calls,
                                          CopyPropLiveIndex& live,
                                          const Definition* def,
                                          CFGBlock* useBlock,
                                          size_t useInstrIdx,
                                          VReg varId) {
    // Same block: check instructions between def and use.
    //
    // FALLS THROUGH to the reaching-def identity check below rather than
    // returning false, because a straight-line scan between two points in ONE
    // block does not see the BACK EDGE. A copy and a use in the same loop block
    // are re-executed every iteration, and a redefinition of the source anywhere
    // else in the loop reaches the use through the latch without ever appearing
    // between the two indices (a `while.cond` compare would read the value as
    // it is NOW instead of the copy taken before the loop).
    //
    // Both questions are indexed, not scanned (a scan is O(distance) per use): the last
    // def of `varId` before the use, from the reaching-defs result, and the block's calls.
    if (def->block == useBlock && def->instrIndex + 1 < useInstrIdx) {
        const Definition* last = rda.lastDefBefore(useBlock, useInstrIdx, varId);
        if (last && last->instrIndex > def->instrIndex) return true;
        // A call in between redefines nothing: this is a restriction on live ranges. A
        // retired copy does not come here (findReplacement).
        if (calls.inRange(useBlock, def->instrIndex + 1, useInstrIdx)) return true;
    }

    // ALL cases: the def of `varId` reaching the USE must be the SAME def that
    // reached the COPY. Reaching-defs is a fixpoint over the CFG, so unlike the
    // straight-line scan above it accounts for back edges.
    //
    // Asking only whether MORE THAN ONE def reaches is a different question, and
    // answers this one wrong in the commonest case: when `varId` is reassigned
    // EXACTLY ONCE between the copy and the use, the new def KILLS the old, so
    // exactly one still reaches and that test reports "not redefined" -- then
    // substitutes a value that has since changed. It tests AMBIGUITY, not CHANGE.
    //
    // E.g. a SHA-1 round's rotation is a parallel assignment `e = d; d = c;
    // c = c1; b = a; a = t`: the copy `e = d` would license rewriting a later use
    // of `e` to `d`, but `d = c` has already run, so the round would add `c`
    // where it must add `e`.
    {
        auto atCopy = rda.getDefsReachingUse(def->block, def->instrIndex, varId);
        auto atUse  = rda.getDefsReachingUse(useBlock, useInstrIdx, varId);
        // NO def at either point is the ENTRY value at both: a parameter, which the IR
        // never defines. It cannot have changed in between. Treating "none" as "not
        // exactly one" would decline every copy of a parameter -- ensure_capacity's
        // `mov v243, v16 ; mov v244, v243` chains, inlined bodies' argument bindings.
        if (atCopy.empty() && atUse.empty()) return false;
        // EXACTLY ONE def at BOTH points, and the same one. Comparing the two SETS
        // is not enough: around a back edge both points see the same set (the
        // pre-loop def plus the in-loop one), so a set comparison reports "same"
        // while the VALUE differs per iteration. Requiring a singleton is what
        // pins the source to one definition at both ends.
        if (atCopy.size() != 1 || atUse.size() != 1) return true;
        if (atCopy[0]->defId != atUse[0]->defId) return true;
    }

    // NOT A CORRECTNESS CHECK, and kept as a deliberate RESTRICTION. A redefinition
    // between the copy and the use is caught above (the straight-line scan in one block,
    // the identity check otherwise), so what this adds is: decline when the SOURCE is
    // defined anywhere in the use block before the use -- including the source's own def
    // ahead of the copy (`lea v232 ; mov v234, v232 ; use v234`), which cannot change.
    // Without it ~8 more copies per function propagate, each lengthening the source's live
    // range, and on the memmem-verify shape (framed -O2, test_shallow_fold_pressure) peak
    // GPR pressure goes 14 -> 15 and a parameter spills -- cumulatively, not from any single
    // rewrite, and in the SSA runs alone too. Lift it only together with a pressure-aware
    // decision.
    //
    // Read off the reaching-defs result, not a scan from the block's start: that scan
    // would be quadratic in a long block (837M steps for an 8,000-statement one).
    //
    // Lifted where it cannot lengthen anything (copyprop-live-in-block): the source still
    // live at the use, its range already spans the copy and the use, so reading it there
    // only retires the copy's name. memmem-verify's shape (`lea v232 ; mov v234, v232 ;
    // use v234`, v232 dying at the copy) stays declined. Liveness is from before this run,
    // whose rewrites only make a source more live: a stale answer declines, never admits.
    // The copies this takes are IRGen's two-address artifacts in front of a scalar SSE op
    // whose source stays live: kept, each is a register copy in the emitted loop (float
    // pow: seven per element).
    if (rda.lastDefBefore(useBlock, useInstrIdx, varId) == nullptr) return false;
    static const bool liveInBlock = kCopyPropLiveInBlock.asBool();
    return !(liveInBlock && live.isLiveBefore(useBlock, useInstrIdx, varId));
}

