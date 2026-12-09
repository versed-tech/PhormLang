#include <transphorm/cfg/transforms/cssa_isolate.h>

#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/interference_graph.h>
#include <transphorm/cfg/analyses/interference_query.h>
#include <transphorm/cfg/analyses/regional_liveness.h>   // forEachLiveOutVReg -- where an isolation copy is born
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>   // cfgEdgeInsertPoint
#include <transphorm/cfg/transforms/live_range_split.h>   // insertOnSplitEdges
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>



// Minimal-isolation gate. CssaIsolate uses Boissinot interference-driven
// minimal isolation (only isolate a phi operand that actually
// interferes with the phi result or a sibling operand) instead of the
// maximal "one fresh copy per (phi, predecessor), unconditionally"
// form. Default ON: minimal isolation is correct (Boissinot) and
// removes the N-wide preheader isolation-copy clique (`pressure(N)`).
// The maximal form remains available for A/B / bisection via
// `PHORM_CSSA_MIN_ISOLATE=0` (opt-out), like PHORM_NO_SPILLED_PHI_LOWER.
static bool minIsolateEnabled() {
    return kCssaMinIsolate.asBool();   // default ON (=0 disables); see phorm_flags.h
}

// Value-refinement sub-gate. The value-based interference refinement
// (skip isolation when the IG-overlapping names are copy-value-equal)
// sits behind its OWN gate, default OFF, so the minimal path
// (PHORM_CSSA_MIN_ISOLATE alone) pays *zero* cost (the value-number union-find
// isn't even built), while the refinement stays available to A/B on
// phi-heavy workloads. Only meaningful together with PHORM_CSSA_MIN_ISOLATE.
static bool minIsolateVnEnabled() {
    static const bool on = kCssaMinIsolateVn.asBool();
    return on;
}

// The isolation copy of `src`: a fresh value holding src's VALUE, so of src's width, in the
// phi result's register class.
static Instruction isolationCopy(VReg src, RegCls resultCls, VRegMinter& minter) {
    const VReg fresh = minter.mintWidthOf(src, resultCls);
    Instruction cp = Instr::copy(fresh, src);
    cp.setFlag(FLAG_PARALLEL_COPY);
    return cp;
}

// Isolate phi `pidx` of `blk`'s operand `pi` behind a fresh copy in its predecessor.
// The phi is re-indexed AFTER the insert, never held across it: when the predecessor
// is `blk` itself (a one-block loop), the insert reallocates the very vector the phi
// lives in, and writing `callArgs` through a held reference would write freed memory.
static void insertIsolationCopy(CFGBlock* blk, size_t pidx, size_t pi, VReg src, RegCls resultCls,
                         VRegMinter& minter) {
    CFGBlock* pred = blk->predecessors[pi];
    auto& predInstrs = pred->irBlock->instructions;
    // Before the branch that TAKES this edge, never before a trailing JMP: in
    // `JE blk ; JMP other` the copy must precede the JE (cfgEdgeInsertPoint).
    size_t at = cfgEdgeInsertPoint(*pred->irBlock, blk->irBlock);
    if (pred == blk && at <= pidx)
        throw std::runtime_error("CssaIsolate: isolation copy would land before its own phi");
    const Instruction cp = isolationCopy(src, resultCls, minter);
    predInstrs.insert(predInstrs.begin() + at, cp);
    blk->irBlock->instructions[pidx].callArgs[pi] = cp.rd;
}

// One interference structure per register file (InterferenceQuery or InterferenceGraph), the
// one asked about a phi being its result's.
template <class I>
struct CssaFileInterference {
    const I& gpr;
    const I& xmm;
    const I& mask;
    const I& of(RegCls c) const { return c == RegCls::Vec ? xmm : c == RegCls::Mask ? mask : gpr; }
};

// The state one CssaIsolate::run shares across its phases.
struct CssaIsolateRun {
    CFG& cfg;
    AnalysisManager& am;
    Function* fn = nullptr;
    // ONE minter for the pass. Both copy sites below take their WIDTH from the
    // phi's source but their REGISTER CLASS from the phi RESULT, which is exactly
    // the split `mintWidthOf` exists for -- the class stays at the call site
    // because `resultCls`, not the source, decides it (vreg_minter.h).
    VRegMinter minter;
    uint32_t& numCopiesInserted;
    uint32_t& numCopiesSkipped;

    bool modified = false;
    // Minimal isolation. Only build the interference oracle +
    // congruence-chain maps when the minimal rule is active AND the
    // function actually has phis. Off path ((void)am) keeps the maximal
    // behaviour bit-for-bit.
    bool minIsolate = false;
    bool hasPhi = false;
    bool minIsolateVn = false;
    VRegToVReg vnParent;
    uint32_t numVnSuppress = 0;  // isolations the value test elided that
                                 // the interference test alone would emit.
    // Each operand's decision and what decided it: the totals alone cannot say
    // whether a particular operand was isolated, and a phi web that interferes
    // with itself downstream is invisible without that.
    std::string why;
    VReg whyWith = NO_REG;
    // Liveness of the IR as it was before any isolation copy, fetched after the interference
    // build (which may recompute it) and read at block level only, which the copies inserted
    // below do not make stale (they add no use of an original operand). Under regional
    // allocation the flat rows are not built, so it is read through whichever was.
    std::shared_ptr<SsaLivenessResult> live;
    const RegionalLivenessResult* regional = nullptr;
    // Isolation copies placed on a SPLIT edge (onSplitEdge), one entry per edge, inserted
    // together once every phi is decided.
    std::vector<EdgeInsertion> splits;
    std::unordered_map<const CFGBlock*, std::unordered_map<const CFGBlock*, size_t>> splitOf;
    bool splitAny = false;

    CssaIsolateRun(CFG& cfg_, AnalysisManager& am_, uint32_t& inserted_, uint32_t& skipped_)
        : cfg(cfg_), am(am_), fn(cfg_.function), minter(cfg_),
          numCopiesInserted(inserted_), numCopiesSkipped(skipped_) {}

    VReg vnFind(VReg v);
    void vnUnite(VReg a, VReg b);
    bool sameValue(VReg a, VReg b);
    void scanPhisAndValueNumbers();
    void traceDecision(const CFGBlock* blk, VReg result, size_t pi, VReg src, bool iso);
    void fetchLiveness();
    bool liveAtCopy(VReg src, const CFGBlock* blk, size_t j);
    const CFGBlock* onSplitEdge(VReg src, const CFGBlock* blk, size_t pi);
    void insertSplitCopies();
    template <class I>
    bool interferesWithResult(const I& q, VReg src, VReg result);
    template <class I>
    bool mustIsolate(const I& q, VReg src, const CFGBlock* blk,
                     const Instruction& phi, size_t pi, const std::vector<uint8_t>& forced);
    template <class I>
    void isolatePhi(const CssaFileInterference<I>& files, CFGBlock* blk, size_t pidx);
    template <class I>
    void isolateAll(const CssaFileInterference<I>& files);
    void runIsolation();
    void logResults();
};

// Path-compressing find over the copy-equivalence union-find.
VReg CssaIsolateRun::vnFind(VReg v) {
    auto it = vnParent.find(v);
    if (it == vnParent.end()) return v;     // singleton
    if (it->second == v) return v;
    VReg r = vnFind(it->second);
    it->second = r;                          // path compression
    return r;
}

void CssaIsolateRun::vnUnite(VReg a, VReg b) {
    if (vnParent.find(a) == vnParent.end()) vnParent[a] = a;
    if (vnParent.find(b) == vnParent.end()) vnParent[b] = b;
    VReg ra = vnFind(a), rb = vnFind(b);
    if (ra != rb) vnParent[ra] = rb;
}

bool CssaIsolateRun::sameValue(VReg a, VReg b) {
    if (a == b) return true;
    if (!minIsolateVn || vnParent.empty()) return false;
    return vnFind(a) == vnFind(b);
}

// Value numbering (copy-equivalence union-find).
// `x = COPY/MOV_RR/MOVSD_RR/MOVAPS_RR/VMOVAPS_RR y` proves x and y
// hold the *same value*. Boissinot's value-based interference:
// two SSA names interfere only if their live ranges overlap AND
// they may hold *different* values -- so a phi source that is
// copy-equal to the phi result (or to a sibling source) need not
// be isolated even when the plain SSA InterferenceGraph reports an
// overlap (the colourer/biaser coalesces them; the would-be
// isolation copy is exactly the redundant move maximal isolation
// emits). PHI is NOT unioned with its args -- a phi defines a new
// (merged) value. Built once over the pre-CssaIsolate IR.
void CssaIsolateRun::scanPhisAndValueNumbers() {
    minIsolate = minIsolateEnabled();
    // The value-number union-find is built ONLY under its own
    // sub-gate, so the minimal path (PHORM_CSSA_MIN_ISOLATE alone) pays
    // zero cost. hasPhi is detected regardless (needed for the IG).
    minIsolateVn = minIsolate && minIsolateVnEnabled();
    if (minIsolate) {
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (auto& in : blk->irBlock->instructions) {
                if (in.op == OpRegistry::PHI) { hasPhi = true; continue; }
                if (minIsolateVn && isRegToRegMove(in.op) &&
                    in.rd != NO_REG && in.rs1 != NO_REG) {
                    vnUnite(in.rd, in.rs1);
                }
            }
        }
    }
}

void CssaIsolateRun::traceDecision(const CFGBlock* blk, VReg result, size_t pi, VReg src, bool iso) {
    if (!cfgDebugActive()) return;
    const std::string with = whyWith != NO_REG ? " v" + std::to_string(static_cast<int>(whyWith.num())) : "";
    CFG_DEBUG_PRINT("CssaIsolate", "  phi v%d in %s arg[%zu]=v%d from %s: %s%s%s\n",
                    static_cast<int>(result.num()), blockId(blk).c_str(), pi, static_cast<int>(src.num()),
                    blockId(blk->predecessors[pi]).c_str(),
                    iso ? "ISOLATE -- " : "skip -- ", why.c_str(), with.c_str());
}

void CssaIsolateRun::fetchLiveness() {
    if (!(minIsolate && hasPhi)) return;
    live = am.getResult<SsaLivenessAnalysis>(cfg);
    regional = live->regionalIfEnabled(cfg, am);
}

// Is `src` live where an isolation copy for the operand from `blk`'s predecessor
// `j` is born -- the edge insert point, through the predecessor's end?
bool CssaIsolateRun::liveAtCopy(VReg src, const CFGBlock* blk, size_t j) {
    const CFGBlock* pred = blk->predecessors[j];
    bool used = false;
    forEachLiveOutVReg(*live, regional, pred, [&](VReg v) { if (v == src) used = true; });
    if (used) return true;
    const auto& ins = pred->irBlock->instructions;
    for (size_t i = cfgEdgeInsertPoint(*pred->irBlock, blk->irBlock); i < ins.size() && !used; ++i)
        InstrAccess::forEachUseSlot(ins[i], [&](VReg u) { if (u == src) used = true; });
    return used;
}

// Must the isolation copy for operand `pi` of a phi in `blk` go on a split edge? On a
// critical edge pred -> blk, a copy placed in pred before the branch is live on pred's OTHER
// out-edges too, up to the branch: a register it holds for nothing there. That costs one
// only where src itself stays live into another successor, the copy then holding a second
// register beside it -- which is LLVM's test for splitting a phi's edge (PHIElimination,
// SplitPHIEdges: the incoming value is live out of the predecessor past the phis). This runs
// after the spiller, which budgeted pred's end without the copy, so a copy that is not on
// its own edge can leave one more value live than there are registers. Returns the
// successor src is live into, or null.
const CFGBlock* CssaIsolateRun::onSplitEdge(VReg src, const CFGBlock* blk, size_t pi) {
    if (!live) return nullptr;
    const CFGBlock* pred = blk->predecessors[pi];
    if (pred == blk || pred->successors.size() < 2 || blk->predecessors.size() < 2) return nullptr;
    for (const CFGBlock* s : pred->successors)
        if (s != blk && s->irBlock && isLiveVReg(*live, regional, s, 0, src)) return s;
    return nullptr;
}

// The copies onSplitEdge sent to split edges, on their own blocks ("cssa.edge"). The phis
// already name the copies; insertOnEdges re-keys them to the new predecessor.
void CssaIsolateRun::insertSplitCopies() {
    if (splits.empty()) return;
    insertOnSplitEdges(cfg, splits, "cssa.edge", "CssaIsolate");
    splitAny = true;
}

template <class I>
bool CssaIsolateRun::interferesWithResult(const I& q, VReg src, VReg result) {
    if (!q.interferes(src, result)) return false;
    if (sameValue(src, result)) { ++numVnSuppress; return false; }
    return true;
}

// Decide whether the (phi, predecessor) source `src` must be
// isolated.
//
//   Minimal rule OFF : always (maximal).
//   Minimal rule ON  : isolate iff `src` *actually* interferes
//                      with the phi result or a sibling source,
//                      even when `src` is itself a phi result or
//                      feeds >1 phi. That chained class is a
//                      *destruction-triviality* property, not a
//                      correctness one: strict SSA is preserved
//                      (not inserting a copy never breaks SSA),
//                      and any per-edge physreg cycle this leaves
//                      is resolved by phi_destruct's
//                      sequentialize() + reserved scratch.
//
// PHORM_SPARSE_IFG=1 routes
// through the Boissinot point-query adapter ; the legacy path
// builds the V*V graph. The two paths are written as two clear
// top-level blocks in runIsolation ; the per-block isolation loop is
// intentionally duplicated rather than shared via a callback so
// the static dispatch on the typed graph stays visible to the
// optimiser and the reader.
//
// `forced[j]`: operand j interferes with the result, so it is isolated whatever else
// holds, and its COPY, not the operand, joins the phi's class. A sibling interfering
// only with such an operand need not be isolated as well -- isolating both would put a copy
// on a vector loop's back edge, for a hoisted invariant start that only the preheader
// operand overlapped -- unless it is live where that copy is born.
template <class I>
bool CssaIsolateRun::mustIsolate(const I& q, VReg src, const CFGBlock* blk,
                                 const Instruction& phi, size_t pi,
                                 const std::vector<uint8_t>& forced) {
    whyWith = NO_REG;
    if (!minIsolate) { why = "maximal isolation (minIsolate off)"; return true; }
    if (forced[pi]) { why = "interferes with the phi result"; return true; }
    for (size_t j = 0; j < phi.callArgs.size(); ++j) {
        if (j == pi) continue;
        VReg sj = phi.callArgs[j];
        if (sj != NO_REG && sj != src && q.interferes(src, sj)) {
            if (sameValue(src, sj)) { ++numVnSuppress; continue; }
            if (j < forced.size() && forced[j] && !liveAtCopy(src, blk, j)) continue;
            why = "interferes with sibling operand";
            whyWith = sj;
            return true;
        }
    }
    why = "no interference with the result or a sibling operand";
    return false;
}

// Isolate every operand of phi `pidx` in `blk` that interferes with its result or a sibling
// operand, by either interference structure (InterferenceQuery / InterferenceGraph: the same
// `interferes` question, answered sparse or materialized).
template <class I>
void CssaIsolateRun::isolatePhi(const CssaFileInterference<I>& files, CFGBlock* blk, size_t pidx) {
    auto& instrs = blk->irBlock->instructions;
    VReg result = instrs[pidx].rd;
    if (result == NO_REG) return;
    const RegCls resultCls = InstrAccess::isXmmVirtual(result, fn) ? RegCls::Vec
                           : InstrAccess::isMaskVirtual(result, fn) ? RegCls::Mask : RegCls::Gpr;
    const I& q = files.of(resultCls);
    const size_t nPreds = std::min(blk->predecessors.size(),
                                   instrs[pidx].callArgs.size());
    std::vector<uint8_t> forced(nPreds, 0u);
    if (minIsolate) {
        for (size_t pi = 0; pi < nPreds; ++pi) {
            const VReg src = instrs[pidx].callArgs[pi];
            if (src == NO_REG || !blk->predecessors[pi]->reachable) continue;
            forced[pi] = interferesWithResult(q, src, result) ? 1u : 0u;
        }
    }
    for (size_t pi = 0; pi < nPreds; ++pi) {
        const Instruction& phi = instrs[pidx];   // re-read: an insert may move it
        VReg src = phi.callArgs[pi];
        if (src == NO_REG) continue;
        if (!blk->predecessors[pi]->reachable) continue;
        const bool iso = mustIsolate(q, src, blk, phi, pi, forced);
        const CFGBlock* liveInto = iso ? onSplitEdge(src, blk, pi) : nullptr;
        if (liveInto) {
            why += ", on a split edge: v" + std::to_string(static_cast<int>(src.num())) + " is live into " + blockId(liveInto);
        }
        traceDecision(blk, result, pi, src, iso);
        if (!iso) {
            ++numCopiesSkipped;
            continue;
        }
        if (liveInto) {
            CFGBlock* pred = blk->predecessors[pi];
            const Instruction cp = isolationCopy(src, resultCls, minter);
            auto [it, fresh] = splitOf[pred].emplace(blk, splits.size());
            if (fresh) splits.push_back({pred, blk, {}});
            splits[it->second].instrs.push_back(cp);
            instrs[pidx].callArgs[pi] = cp.rd;
        } else {
            insertIsolationCopy(blk, pidx, pi, src, resultCls, minter);
        }
        ++numCopiesInserted;
        modified = true;
    }
}

template <class I>
void CssaIsolateRun::isolateAll(const CssaFileInterference<I>& files) {
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& instrs = blk->irBlock->instructions;
        for (size_t pidx = 0; pidx < instrs.size(); ++pidx) {
            if (instrs[pidx].op != OpRegistry::PHI) break;
            isolatePhi(files, blk.get(), pidx);
        }
    }
}

void CssaIsolateRun::runIsolation() {
    // The mask file's structure only where a mask exists.
    const bool masks = fn && fn->holdsMasks;
    if (sparseIfgEnabled()) {
        InterferenceQuery gprIQ;
        InterferenceQuery xmmIQ;
        InterferenceQuery maskIQ;
        if (minIsolate && hasPhi) {
            CFG_PASS_TIME("Ssa::Spill::CssaIsolate::IGBuild");
            gprIQ = InterferenceQuery::build(cfg, am, RegFile::GPR);
            xmmIQ = InterferenceQuery::build(cfg, am, RegFile::XMM);
            if (masks) maskIQ = InterferenceQuery::build(cfg, am, RegFile::MASK);
        }
        fetchLiveness();
        isolateAll(CssaFileInterference<InterferenceQuery>{gprIQ, xmmIQ, maskIQ});
        insertSplitCopies();
    } else {
        InterferenceGraph gprIG;
        InterferenceGraph xmmIG;
        InterferenceGraph maskIG;
        if (minIsolate && hasPhi) {
            CFG_PASS_TIME("Ssa::Spill::CssaIsolate::IGBuild");
            gprIG = InterferenceGraph::build(cfg, am, RegFile::GPR);
            xmmIG = InterferenceGraph::build(cfg, am, RegFile::XMM);
            if (masks) maskIG = InterferenceGraph::build(cfg, am, RegFile::MASK);
        }
        fetchLiveness();
        isolateAll(CssaFileInterference<InterferenceGraph>{gprIG, xmmIG, maskIG});
        insertSplitCopies();
    }
}

void CssaIsolateRun::logResults() {
    if (cfgDebugActive() && (modified || numCopiesSkipped > 0)) {
        CFG_DEBUG_PRINT("CssaIsolate",
                        "%s: inserted %u isolation copies, skipped %u "
                        "(minIsolate=%d vnNodes=%zu vnSuppress=%u)\n",
                        cfg.function ? cfg.function->name.c_str() : "?",
                        numCopiesInserted, numCopiesSkipped,
                        minIsolate ? 1 : 0, vnParent.size(), numVnSuppress);
    }
    // Value-refinement trace: NOT behind CFG_DEBUG. Only emitted
    // when the value sub-gate is on AND the value test actually
    // changed an isolation decision for this function -- so a full
    // suite run with PHORM_CSSA_MIN_ISOLATE_VN=1 is cheap and shows exactly
    // when/where the Boissinot value refinement is non-inert.
    if (minIsolateVn && numVnSuppress > 0) {
        fprintf(stderr,
                "[cssa-vn-fire] %s: vnSuppress=%u vnNodes=%zu "
                "inserted=%u skipped=%u\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                numVnSuppress, vnParent.size(),
                numCopiesInserted, numCopiesSkipped);
    }
}

bool CssaIsolate::run(CFG& cfg, AnalysisManager& am) {
    numCopiesInserted_ = 0;
    numCopiesSkipped_ = 0;

    CssaIsolateRun r(cfg, am, numCopiesInserted_, numCopiesSkipped_);
    r.scanPhisAndValueNumbers();
    r.runIsolation();
    splitEdges_ = r.splitAny;

    // No FLAG_PM_LAST is needed between the isolation copies (`cssa_k <- src`)
    // and PhiDestruct's later per-edge copies (`phi_result <- cssa_k`): no such
    // chain survives to copy_elim. PhiDestruct's collapse (findCssaSource +
    // cssaCopiesToRemove) removes every cssa copy whose rd is a phi callArg,
    // and CssaIsolate sets `phi.callArgs[pi] = fresh` for exactly the copies it
    // inserts, so every cssa copy is deleted before copy_elim. A surviving one
    // (a FLAG_PARALLEL_COPY COPY whose rd is a phi callArg the collapse did not
    // remove) would be a gap in PhiDestruct's collapse coverage.

    // No high-water publish here: the minter does it on every mint.

    r.logResults();
    return r.modified;
}

