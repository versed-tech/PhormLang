#include <transphorm/cfg/analyses/ssa_liveness.h>

#include <inphorm/operand_constraints.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/compile_function.h>    // t_currentCompileFn
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/region_map.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

void throwStaleLivenessQuery(const char* who, size_t blockId, size_t idx, size_t rows) {
    const char* fn = t_currentCompileFn;
    throw std::runtime_error(
        std::string(who) + " in '" + (fn ? fn : "<no function in compile>") +
        "': (block " + std::to_string(blockId) + ", idx " + std::to_string(idx) +
        ") past this block's " + std::to_string(rows) +
        " rows -- the analysis is STALE for this block (a pass grew it without "
        "invalidating Instrs)");
}


void StreamSig::mix(uint64_t x) {
    value ^= x + 0x9e3779b97f4a7c15ULL;
    value *= 1099511628211ULL;
}

void StreamSig::step(const Instruction& instr, VReg def, const VRegList& uses) {
    mix(uint64_t(instr.op) * 131 + 7);
    mix(uint64_t(int64_t(def.num())) + 3);
    if (instr.op == OpRegistry::PHI) {
        for (VReg pv : instr.callArgs) mix(uint64_t(int64_t(pv.num())) + 9);
        mix(0xB0Du);  // instruction boundary
        return;
    }
    if (instr.hasFlag(FLAG_PARALLEL_COPY)) mix(instr.hasFlag(FLAG_PM_LAST) ? 13 : 11);
    if (isJumpOp(instr.op)) mix(reinterpret_cast<uintptr_t>(instr.targetBlock()));
    for (VReg u : uses) mix(uint64_t(int64_t(u.num())) + 5);
    mix(0xE0Du);  // instruction boundary so [a][b] != [ab]
}

uint64_t phiStreamSig(const std::vector<Instruction>& instrs) {
    StreamSig sig;
    const VRegList none;
    for (const Instruction& instr : instrs) {
        if (instr.op != OpRegistry::PHI) break;   // phis lead the block
        sig.step(instr, InstrAccess::getDef(instr), none);
    }
    return sig.value;
}

size_t parallelCopyRunStart(const std::vector<Instruction>& instrs, size_t last) {
    size_t s = last;
    while (s > 0 && instrs[s - 1].hasFlag(FLAG_PARALLEL_COPY) && !instrs[s - 1].hasFlag(FLAG_PM_LAST)) --s;
    return s;
}

std::vector<DependencyRunner> SsaLivenessAnalysis::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

// Marks `regs`' GPRs live (or dead) in a live set, where a register's number is its index. Only
// the GPRs: the implicit operands liveness tracks are GPRs.
void markGprsLive(BitVector& bv, PhysRegSet regs, size_t numVars, bool live) {
    regs.onlyFile(RegCls::Gpr).forEach([&](VReg r) {
        if (r.num() >= numVars) return;
        if (live) bv.set(r.num()); else bv.clear(r.num());
    });
}

// Step a `live` set BACKWARD across a non-PHI instruction. After the step,
// `live` reflects the set of vregs live IMMEDIATELY BEFORE the instruction.
//
// Order matters:
//   1. Remove the explicit def (it's not live before — it doesn't exist yet).
//   2. Remove implicit clobbers (same reason — values held in those regs
//      pre-instruction don't survive across, so they aren't live BEFORE
//      from this instruction's POV unless something earlier in the block
//      reads them).
//   3. Add explicit uses + implicit uses (these ARE live before this
//      instruction — the instruction needs them).
// Clears what `instr` defines from `live`: its own def and the GPRs it implicitly writes.
void killDefsLive(BitVector& live, const Instruction& instr, size_t numVars) {
    const VReg def = InstrAccess::getDef(instr);
    if (def != NO_REG && def.num() < numVars) live.clear(def.num());
    markGprsLive(live, inphorm::implicitDefs(instr.core()), numVars, false);
}

void ssaStepBackwardNonPhi(BitVector& live, const Instruction& instr,
                           size_t numVars) {
    killDefsLive(live, instr, numVars);

    VRegList uses;
    InstrAccess::getUses(instr, uses);
    for (VReg u : uses) {
        if (u != NO_REG && u.num() < numVars) {
            live.set(u.num());
        }
    }

    markGprsLive(live, inphorm::implicitUses(instr.core()), numVars, true);
}

namespace {

// `live` is scratch shared across blocks: all clear on entry, and left all clear (only
// the bits this block set are cleared, so a block costs its own size, not numVars).
// `defSeen` dedupes the kill list: a vreg already listed for this block holds bid + 1.
void computeBlockGenKill(SsaLivenessResult& R, CFGBlock& block, BitVector& live,
                         std::vector<uint32_t>& defSeen) {
    const size_t bid = block.id;
    const auto& instrs = block.irBlock->instructions;
    const size_t numVars = R.numVars;
    const uint32_t seenMark = static_cast<uint32_t>(bid) + 1;

    // Walk forward to compute kill (defs + implicit clobbers + phi defs).
    auto addDef = [&](VReg d) {
        if (defSeen[d.num()] == seenMark) return;
        defSeen[d.num()] = seenMark;
        R.defsList_[bid].push_back(d);
    };
    for (const Instruction& instr : instrs) {
        VReg def = InstrAccess::getDef(instr);
        if (def != NO_REG && def.num() < numVars) {
            addDef(def);
        }
        inphorm::implicitDefs(instr.core()).onlyFile(RegCls::Gpr).forEach([&](VReg r) {
            if (r.num() < numVars) addDef(r);
        });
    }
    std::sort(R.defsList_[bid].begin(), R.defsList_[bid].end());

    // Walk BACKWARD to compute useBeforeDef. Skip PHI instructions —
    // their inputs are not block-local uses (they belong to the
    // predecessor's liveOut). Phi defs ARE killed at the top of the
    // block, so when we reach a phi during the backward walk we just
    // remove its def from the running set.
    //
    // The SAME backward walk accumulates streamSig[bid] -- the (op, def, uses)
    // fingerprint that is the exact intra-block liveness determinant -- for free
    // (getDef/getUses are already called here). PHI inputs (callArgs) ARE hashed
    // (they seed liveness at predecessors) even though they are not block-local
    // uses. Backward order is fine: streamSig is only compared to itself across
    // builds.
    StreamSig sig;
    VRegList everSet;   // every register the walk set: the final set is among them
    VRegList uses;
    auto addUses = [&](const Instruction& instr) {
        uses.clear();
        InstrAccess::getUses(instr, uses);
        sig.step(instr, InstrAccess::getDef(instr), uses);
        for (VReg u : uses) {
            if (u != NO_REG && u.num() < numVars) {
                live.set(u.num());
                everSet.push_back(u);
            }
        }
        inphorm::implicitUses(instr.core()).onlyFile(RegCls::Gpr).forEach([&](VReg r) {
            if (r.num() >= numVars) return;
            live.set(r.num());
            everSet.push_back(r);
        });
    };
    for (size_t i = instrs.size(); i-- > 0; ) {
        const Instruction& instr = instrs[i];
        if (instr.op == OpRegistry::PHI) {
            uses.clear();
            VReg def = InstrAccess::getDef(instr);
            sig.step(instr, def, uses);
            if (def != NO_REG && def.num() < numVars) {
                live.clear(def.num());
            }
            continue;
        }
        const size_t first = instr.hasFlag(FLAG_PARALLEL_COPY) ? parallelCopyRunStart(instrs, i) : i;
        for (size_t j = first; j <= i; ++j) killDefsLive(live, instrs[j], numVars);
        for (size_t j = i + 1; j-- > first; ) addUses(instrs[j]);
        i = first;
    }
    R.streamSig_[bid] = sig.value;
    R.phiSig_[bid] = phiStreamSig(instrs);
    std::sort(everSet.begin(), everSet.end());
    everSet.erase(std::unique(everSet.begin(), everSet.end()), everSet.end());
    for (VReg v : everSet) {
        if (live.test(v.num())) R.useBeforeDefList_[bid].push_back(v);
        live.clear(v.num());   // only set bits are among everSet: the scratch is clear again
    }
}

} // anonymous namespace

BitVector SsaLivenessResult::phiInputsFromPred(const CFGBlock* succ,
                                                const CFGBlock* pred) const {
    BitVector result(numVars);
    forEachPhiInputFrom(succ, pred, [&](VReg input) {
        if (input.num() < numVars) result.set(input.num());
    });
    return result;
}

bool SsaLivenessResult::definesIn(size_t bid, VReg v) const {
    return std::binary_search(defsList_[bid].begin(), defsList_[bid].end(), v);
}

bool SsaLivenessResult::usesBeforeDefIn(size_t bid, VReg v) const {
    return std::binary_search(useBeforeDefList_[bid].begin(),
                              useBeforeDefList_[bid].end(), v);
}

void SsaLivenessResult::stampDefBlocks(VReg v, std::vector<uint32_t>& stamp,
                                       uint32_t epoch) const {
    for (uint32_t bid : defBlocks_[v.num()]) stamp[bid] = epoch;
}

// 1) Per-block local data: useBeforeDef (gen), defs (kill).
//
//    Important: gen does NOT include phi inputs. Phi inputs flow up
//    to the corresponding predecessor's liveOut during the merge.
void ssaComputeGenKillAll(SsaLivenessResult& R, CFG& cfg, size_t nblocks) {
    cfg_pass_timer::Scope _gk("SsaLiveness::GenKill");
    BitVector live(R.numVars);
    std::vector<uint32_t> defSeen(R.numVars, 0);
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable) continue;
        computeBlockGenKill(R, *blkPtr, live, defSeen);
    }
    // Invert the kill lists.
    R.defBlocks_.build(R.numVars, [&](auto&& add) {
        for (size_t bid = 0; bid < nblocks; ++bid)
            for (VReg v : R.defsList_[bid]) add(v.num(), static_cast<uint32_t>(bid));
    });
}

// 2) Block-level dataflow via Boissinot (CGO 2008) per-variable upward
//    propagation rather than an iterative worklist fixpoint over
//    liveIn[]/liveOut[].
//
//    For each variable v, walk backward from each use of v through the
//    CFG predecessor chain, marking each visited block as live-out for
//    v ; if the visited block does not also define v, mark it live-in
//    too and recurse into its predecessors. A def of v stops further
//    propagation through that block (the def-block is live-out for v
//    but not live-in). liveOut[B][v] doubles as the "visited" marker --
//    each block is touched at most once per variable.
//
//    Use sites :
//      - Local use : v appears in useBeforeDefList_[B] (i.e. read in B
//        before any def of v inside B). v is live-in at B ; propagate
//        to each predecessor.
//      - Phi input : phi at S with v as the i-th input. v is live-out
//        at S->predecessors[i] (phi inputs are conceptually used at the
//        exit of the corresponding predecessor). Propagate from there.
//
//    The recursion is converted to an explicit stack to avoid C-stack
//    overflow on deep CFGs (some Phorm IR functions have CFGs many
//    hundreds of blocks deep -- e.g. ast.phorm's _read_node).
//
//    Each block is touched at most ONCE per variable, no convergence
//    iteration needed (a worklist fixpoint averages ~1.27-1.33 pops/block
//    across 30k functions in 5 codebases).
void ssaPropagateBlockLiveness(SsaLivenessResult& R, CFG& cfg, size_t nblocks,
                               std::vector<BitVector>& liveIn,
                               std::vector<BitVector>& liveOut) {
    // Explicit stack for the per-variable propagation walk ; reused
    // across all (var, use-site) starts.
    std::vector<CFGBlock*> propStack;
    propStack.reserve(nblocks);
    std::vector<uint32_t> defStamp(nblocks, 0);
    uint32_t defEpoch = 0;

    auto propagate = [&](VReg v) {
        R.stampDefBlocks(v, defStamp, ++defEpoch);
        while (!propStack.empty()) {
            CFGBlock* B = propStack.back();
            propStack.pop_back();
            if (liveOut[B->id].test(v.num())) continue;   // already visited for v
            liveOut[B->id].set(v.num());
            if (defStamp[B->id] == defEpoch) continue;  // def kills upward propagation
            liveIn[B->id].set(v.num());
            for (CFGBlock* P : B->predecessors) {
                if (P->reachable && !liveOut[P->id].test(v.num())) {
                    propStack.push_back(P);
                }
            }
        }
    };

    // --- Local uses : for each block B, every v in useBeforeDefList_[B] is
    //     live-in at B and propagates to B's predecessors.
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable) continue;
        CFGBlock* B = blkPtr.get();
        for (VReg v : R.useBeforeDefList_[B->id]) {
            if (liveIn[B->id].test(v.num())) continue;     // already established
            liveIn[B->id].set(v.num());
            for (CFGBlock* P : B->predecessors) {
                if (P->reachable) propStack.push_back(P);
            }
            propagate(v);
        }
    }

    // --- Phi inputs : phi at S with input v from predecessors[i] means v
    //     is live-out at predecessors[i]. Propagate from there.
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        CFGBlock* S = blkPtr.get();
        for (const Instruction& instr : S->irBlock->instructions) {
            if (instr.op != OpRegistry::PHI) break;  // phis sit at head
            for (size_t pi = 0; pi < instr.callArgs.size(); ++pi) {
                VReg v = instr.callArgs[pi];
                if (pi >= S->predecessors.size()) continue;
                CFGBlock* P = S->predecessors[pi];
                if (!P || !P->reachable) continue;
                // A NO_REG callArg is a mem-resident edge: the phi's
                // value on this edge is materialised by an inline RELOAD into
                // the phi RESULT (instr.rd) at P's tail, so phiDst -- not a
                // distinct input vreg -- is live-out of P. Skipping NO_REG
                // outright would leave phiDst invisible at P, and the colorer
                // would overlay co-reloaded phis on one register at the back-edge.
                VReg liveAtPred = (v == NO_REG) ? instr.rd : v;
                if (liveAtPred == NO_REG ||
                    liveAtPred.num() >= R.numVars) continue;
                // NO_REG mem-resident input: the reload materialises the phi
                // RESULT (instr.rd) at the reload site. That site is P's tail --
                // making rd genuinely live-out of P -- ONLY when P->S is P's sole
                // out-edge (the rotated loop's back edge).
                // When P has MULTIPLE successors the reload cannot sit at P's tail
                // (it would also run on the sibling edges); it goes at S's head /
                // an edge split, so rd is live-IN of S, not block-wide live-out of
                // P. Propagating rd onto a multi-succ P smears it across the sibling
                // edges and manufactures a SPURIOUS interference with values live on
                // them (a loop-exit phi vs an invariant param on the disjoint
                // back-edge). The allocator's def-point colouring is
                // immune; the all-points InterferenceGraph is not -> the two diverge
                // and PHORM_VERIFY false-positives. S's own liveness already carries
                // rd as its phi def, so skipping the propagation loses nothing.
                if (v == NO_REG && P->successors.size() > 1) continue;
                propStack.push_back(P);
                propagate(liveAtPred);
            }
        }
    }
}

// 3) Per-program-point pass.
//
//    For each block, walk instructions backward starting from
//    liveOut[B]. At each program point i (i in [0, instrCount]),
//    save liveBefore_[B][i] = "set live just before instr i".
//
//    PHI handling inside the walk: a phi-def is "killed" but its
//    inputs are NOT added back as gens at the phi position (they
//    are already accounted for in the predecessor's liveOut via
//    the merge above).
//
//    Parallel-copy run handling: a contiguous run of instructions
//    carrying FLAG_PARALLEL_COPY (emitted by CssaIsolate and by
//    CC-lowering for the param/arg shuffles) executes semantically
//    in parallel -- all srcs read, all dsts written atomically.
//    Serial backward stepping would treat each copy as a separate
//    program point and inflate the apparent co-liveness across the
//    run by up to 2x (each src and the corresponding dst both
//    "live" through the interior). At chordal coloring time this
//    looks like a clique that exceeds the register file even
//    though the parallel-copy itself fits trivially. We collapse
//    the run: a single atomic transition (kill all dsts, add all
//    srcs), stamped at every interior position.
void ssaFillProgramPointRows(SsaLivenessResult& R, CFG& cfg, size_t nblocks,
                             const std::vector<BitVector>& liveIn,
                             const std::vector<BitVector>& liveOut) {
    // Allocate the flat per-program-point store. rowBase_[bid] = first row of
    // block bid; a reachable block has (instrCount+1) rows, an unreachable one
    // has zero. liveWords_ is one zero-initialised buffer (no per-point alloc).
    R.rowBase_.assign(nblocks + 1, 0);
    for (auto& blkPtr : cfg.blocks) {
        R.rowBase_[blkPtr->id + 1] = blkPtr->reachable
            ? blkPtr->irBlock->instructions.size() + 1 : 0;  // counts
    }
    for (size_t bid = 0; bid < nblocks; ++bid)
        R.rowBase_[bid + 1] += R.rowBase_[bid];  // prefix-sum to row bases
    R.liveWords_.assign(R.rowBase_[nblocks] * R.wordsPerRow_, 0ULL);
    R.liveOutWords_.assign(nblocks * R.wordsPerRow_, 0ULL);
    for (size_t bid = 0; bid < nblocks; ++bid)
        std::memcpy(R.liveOutWords_.data() + bid * R.wordsPerRow_, liveOut[bid].words(),
                    R.wordsPerRow_ * sizeof(uint64_t));

    auto storeRow = [&](size_t bid, size_t idx, const BitVector& bv) {
        std::memcpy(R.liveWords_.data() + (R.rowBase_[bid] + idx) * R.wordsPerRow_,
                    bv.words(), R.wordsPerRow_ * sizeof(uint64_t));
    };

    for (auto& blkPtr : cfg.blocks) {
        size_t bid = blkPtr->id;
        if (!blkPtr->reachable) continue;  // zero rows; nothing to fill

        // n+1 rows: [0..n-1] = before-instr-i, [n] = liveOut. The walk (parallel-copy
        // runs as one atomic transition, a phi killing only its def) is shared with
        // consumers that need the same per-point answer locally; see walkBlockLiveBefore.
        const CFGBlock* B = blkPtr.get();
        auto edgeNeeds = [&](const BasicBlock* target, BitVector& into) {
            const CFGBlock* S = B->requireSuccessor(cfg, target);
            into |= liveIn[S->id];
            forEachPhiInputFrom(S, B, [&](VReg v) {
                if (v.num() < R.numVars) into.set(v.num());
            });
            return true;
        };
        walkBlockLiveBefore(blkPtr->irBlock->instructions, liveOut[bid], R.numVars, edgeNeeds,
                            [&](size_t idx, const BitVector& cur) { storeRow(bid, idx, cur); });
    }
}

void ssaDebugPrintLiveBefore(const SsaLivenessResult& R, CFG& cfg) {
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable) continue;
        CFG_DEBUG_PRINT("SsaLiveness", "Block %s:\n",
                        blockId(blkPtr.get()).c_str());
        size_t n = blkPtr->irBlock->instructions.size();
        for (size_t i = 0; i <= n; ++i) {
            std::string bits;
            R.liveBefore(blkPtr.get(), i).forEachSetBit(
                [&](size_t v) { bits += " v" + std::to_string(v); });
            CFG_DEBUG_PRINT("SsaLiveness", "  liveBefore[%zu]:%s\n",
                            i, bits.c_str());
        }
    }
}

std::shared_ptr<SsaLivenessResult> SsaLivenessAnalysis::runAnalysis(
    CFG& cfg, AnalysisManager& /*am*/)
{
    // Timed because it is the SHARED substrate under half the backend, and an
    // analysis with no timer of its own reports its cost as whichever pass
    // happened to trigger the rebuild. Dense per-block bitvector rows of
    // O(numVars/64) words cost ~n^1.3 to n^1.95 in its consumers on a
    // straight-line chain, where numVars scales with instruction count.
    CFG_PASS_TIME("Ssa::Liveness");
    auto R = std::make_shared<SsaLivenessResult>();
    R->fn = cfg.function;
    R->numVars = computeMaxVReg(cfg);
    CFG_DEBUG_PRINT("SsaLiveness", "%s: numVars=%zu\n",
                    cfg.function->name.c_str(), R->numVars);
    static const bool livenessTrace = kLivenessTrace.asBool();
    if (livenessTrace)   // PHORM_LIVENESS_TRACE : count liveness rebuilds/fn
        std::fprintf(stderr, "[LIVE-REBUILD] fn=%s\n",
                     cfg.function ? cfg.function->name.c_str() : "?");

    const size_t nblocks = cfg.numBlocks();
    R->wordsPerRow_ = (R->numVars + 63) / 64;
    R->defsList_.assign(nblocks, {});
    R->useBeforeDefList_.assign(nblocks, {});
    R->streamSig_.assign(nblocks, 0);
    R->phiSig_.assign(nblocks, 0);

    if (R->numVars == 0) return R;

    ssaComputeGenKillAll(*R, cfg, nblocks);

    // Under PHORM_REGIONAL_ALLOC=1, skip the V*P flat liveness build.
    // Consumers route through ensureRegional which builds regional
    // storage directly from IR.
    //
    // The pre-SSA consumer (SsaConstructor's pruned-SSA gate) queries
    // regional liveness, which is correct on pre-SSA multi-def IR : the
    // region universe is derived from propagation output (not an
    // NCA-of-defs heuristic, which under-reports multi-def vregs), and
    // gen/kill is computeBlockGenKill's full-universe per-block sets,
    // shared here. Verified 0 divergence vs flat across the [ssa] suite
    // (PHORM_REGIONAL_PROBE_PROPAGATION), so regional pruning places
    // exactly the flat phi set -- no unpruned-SSA bloat.
    //
    // PHORM_REGIONAL_VERIFY=1 forces BOTH builds so vreg_audit's
    // native-vs-flat mismatch check has live data to compare against.
    static const bool verifyMode =
        kRegionalVerify.asBool();
    if (regionalAllocEnabled() && !verifyMode) {
        // Flat liveness is intentionally NOT built under the gate --
        // consumers route through ensureRegional(). The flat buffers stay
        // empty (liveWordsEmpty() reports it). We deliberately do NOT
        // allocate a zero-filled stub : a stray flat accessor
        // (liveBefore/liveOut/liveIn) under the gate is a bug to fix at the
        // call site, not to paper over with an all-dead buffer that hands
        // the consumer silently-wrong liveness. Flat-path unit tests query
        // the gate-selected representation (conphorm/regional_test_query.h),
        // so they validate regional here. (PHORM_REGIONAL_VERIFY forces both
        // builds for the audit.)
        return R;
    }

    cfg_pass_timer::Scope _flatBuild("SsaLiveness::FlatBuild");
    // Per-block liveIn/liveOut working sets.
    std::vector<BitVector> liveIn(nblocks, BitVector(R->numVars));
    std::vector<BitVector> liveOut(nblocks, BitVector(R->numVars));

    ssaPropagateBlockLiveness(*R, cfg, nblocks, liveIn, liveOut);
    ssaFillProgramPointRows(*R, cfg, nblocks, liveIn, liveOut);

    if (cfgDebugActive()) {
        ssaDebugPrintLiveBefore(*R, cfg);
    }

    // Regional storage is built lazily via ensureRegional() ; runAnalysis itself does
    // not pre-build it. This keeps PHORM_REGIONAL_ALLOC=1 cheap when
    // no consumer asks for the regional view.

    return R;
}


bool livenessEdgeRuleEnabled() {
    static const bool on = kLivenessEdgeRule.asBool();
    return on;
}

bool regionalAllocEnabled() {
    // Default ON. Region-based liveness compiles the monolithic ast.phorm
    // `_read_node` FASTER than the hand-factored ast2 does under flat (ast
    // regional ~192ms < ast2 flat ~211ms < ast flat ~266ms), so regional is the
    // production path; PHORM_REGIONAL_PROBE_PROPAGATION/MATERIAL check it against
    // flat. PHORM_REGIONAL_ALLOC=0 is the off-switch for bisection / fallback to
    // the flat dataflow.
    static const bool on = kRegionalAlloc.asBool();   // default ON (=0 disables)
    return on;
}

