// ============================================================================
// regional_liveness_build.cpp -- native SESE regional liveness
// (production via `regional-alloc`)
// ============================================================================
//
// Builds `RegionalLivenessResult` directly from the IR + RegionMap, without
// materialising a flat V*P liveness buffer. Every bitvector in the dataflow is
// REGION-LOCAL (width = `localNumVars(region)`), so on functions like
// `ast.phorm:_read_node` (~7k vregs, regions averaging ~100 vregs) the
// per-PP bitvector work drops by ~70x relative to flat. The win compounds
// across SpillColor / IFG / CssaIsolate / RegRewrite -- all of which scale
// with bitvec width.
//
// Algorithm
//   1. Per-block LOCAL gen / kill bitvecs (width = localNumVars(region(B))).
//      Mirrors `computeBlockGenKill` from ssa_liveness.cpp but uses each
//      region's localIdOfVReg map to compress the bits.
//   2. Per-variable backward propagation (Boissinot CGO 2008, same algorithm
//      ssa_liveness.cpp uses for flat). Each vreg is walked once across the
//      CFG ; visited-set marker = "is this block live-out for v in its
//      region". Cross-region propagation : when we cross a block boundary
//      and the predecessor is in a different region, we use the predecessor's
//      region's local id for v -- vreg ids stay global, but each region has
//      its own local-id space.
//   3. Per-PP materialisation : for each block, walk instructions backward
//      starting from liveOut. Every PP gets a per-region local bitvec row
//      written into the region's flat word buffer. Parallel-copy runs are
//      handled identically to the flat path (atomic transition over the run).

#include <inphorm/operand_constraints.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <transphorm/bump_arena.h>
#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/region_map.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <cstring>
#include <unordered_set>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>




// Binary search on the SORTED vregOfLocalId array. Returns SIZE_MAX if v
// isn't in this region's universe (vreg's NCA dom-subtree doesn't intersect
// this region).
inline size_t lookupLid(const VReg* sortedVregs, size_t n, VReg v) {
    const VReg* end = sortedVregs + n;
    const VReg* it  = std::lower_bound(sortedVregs, end, v);
    if (it == end || *it != v) return SIZE_MAX;
    return static_cast<size_t>(it - sortedVregs);
}

// Marks an instruction's implicit GPR operands `regs` live (or dead) in a REGION-LOCAL live
// set, by binary-searching each register's local id (ssa_liveness.cpp's markGprsLive on the
// whole-function set). Templated so one definition serves both BitVector and LiveSet: each
// only ever calls set/clear, so there is nothing here that depends on the representation, and
// a second copy for the new type is exactly the divergence to avoid.
template <class BV>
inline void markGprsLiveLocal(BV& bv, PhysRegSet regs, const VReg* sortedVregs, size_t n, bool live) {
    regs.onlyFile(RegCls::Gpr).forEach([&](VReg r) {
        const size_t lid = lookupLid(sortedVregs, n, r);
        if (lid == SIZE_MAX) return;
        if (live) bv.set(lid); else bv.clear(lid);
    });
}

// A live set that can be ENUMERATED in O(live) rather than O(universe/64).
//
// The dense bitmap alone cannot: with sparse rows of ~30 ids against a 402-word
// bitmap, scanning the bitmap to FIND those ids moves the O(points x universe) work
// from the allocation into the walk, and Regional::Materialise stays superlinear.
//
// So the bitmap is kept for O(1) membership -- which is what lets set/clear know
// whether the id list actually changes -- and the sorted id list is what a chunk is
// written from. `track` is false for dense regions, where the list would be pure
// overhead and the row is a memcpy of the words anyway: narrow-universe regions
// (ast's ~3,000 regions at ~100 wide) must not start paying ~30-element memmoves
// per set to serve a representation they do not use.
//
// A tracked set also keeps the rows each id is live at in the chunk being built
// (RegionalLivenessResult::LiveRows). The walk stores a block's rows from the last up, each
// the set as it stands, and only what enters or leaves the set does any work between chunks.
struct LiveSet {
    using Result = RegionalLivenessResult;
    BitVector             bits;
    std::vector<uint32_t> ids;     // SORTED ASCENDING; maintained only if track
    bool                  track;
    int64_t               stored = 0;   // the lowest row stored so far; rows go down
    std::vector<int64_t>  top;          // by id in the set: the highest row of this chunk it is live at
    std::vector<uint32_t> rows;         // by id: the chunk's rows noted so far; all 0 between chunks
    std::vector<uint32_t> left;         // ids that left the set with rows noted

    LiveSet(size_t n, bool trackIds)
        : bits(n), track(trackIds), top(trackIds ? n : 0), rows(trackIds ? n : 0) {}

    void set(size_t lid) {
        if (!track) { bits.set(lid); return; }
        if (bits.test(lid)) return;
        bits.set(lid);
        top[lid] = stored - 1;
        const uint32_t k = static_cast<uint32_t>(lid);
        ids.insert(std::lower_bound(ids.begin(), ids.end(), k), k);
    }
    void clear(size_t lid) {
        if (!track) { bits.clear(lid); return; }
        if (!bits.test(lid)) return;
        bits.clear(lid);
        const uint32_t k = static_cast<uint32_t>(lid);
        if (noteRows(k)) left.push_back(k);
        auto it = std::lower_bound(ids.begin(), ids.end(), k);
        if (it != ids.end() && *it == k) ids.erase(it);
    }
    // Emptied for a walk from `lastRow` down. A tracked set clears just the ids it holds; an
    // untracked one (a small universe, by the layout's choice) its few words.
    void restart(size_t lastRow) {
        if (!track) { bits.clearAll(); return; }
        for (uint32_t id : ids) bits.clear(id);
        ids.clear();
        stored = static_cast<int64_t>(lastRow) + 1;
    }
    // The set as row `row`'s, the one below the last stored. At a chunk's first row its list
    // is appended to `out` and described in `chunk`.
    void storeRow(size_t row, std::vector<Result::LiveRows>& out, Result::RowChunk* chunks) {
        if (static_cast<int64_t>(row) != stored - 1)
            throw std::logic_error("regional liveness: rows stored out of order");
        stored = static_cast<int64_t>(row);
        if (row % Result::kChunkRows != 0) return;
        std::sort(left.begin(), left.end());
        const size_t start = out.size();
        auto emit = [&](uint32_t id) {
            if (!rows[id]) return;   // in both lists (it left and came back), emitted already
            out.push_back({id, rows[id]});
            rows[id] = 0;
        };
        size_t l = 0;
        for (uint32_t id : ids) {
            noteRows(id);
            top[id] = stored - 1;
            while (l < left.size() && left[l] < id) emit(left[l++]);
            emit(id);
        }
        while (l < left.size()) emit(left[l++]);
        left.clear();
        chunks[row / Result::kChunkRows] = {static_cast<uint32_t>(start), static_cast<uint32_t>(out.size() - start)};
    }

private:
    // Notes the rows `id` has been live at since it entered the set or the chunk began;
    // whether it has any.
    bool noteRows(uint32_t id) {
        if (top[id] >= stored) {
            const uint32_t lo = static_cast<uint32_t>(stored % static_cast<int64_t>(Result::kChunkRows));
            const uint32_t n = static_cast<uint32_t>(top[id] - stored);   // rows after the first
            rows[id] |= ((2u << n) - 1u) << lo;
        }
        return rows[id] != 0;
    }
};



// Phase 0 : assign blocks to regions and compute per-block rowBase
// (where each block's PP rows start in its region's flat liveWords).
// Does NOT populate vregOfLocalId / liveWords -- those depend on the
// region universe, which is derived from propagation output in Phase 3.
void setupRegionLayout(RegionalLivenessResult& r,
                       const RegionMap&         rmap,
                       CFG&                     cfg,
                       std::vector<size_t>&     regionRowsOut)
{
    const size_t nblocks = cfg.blocks.size();
    r.numRegions = rmap.numRegions();
    r.regions.resize(r.numRegions);
    r.blockRegion.assign(nblocks, SIZE_MAX);
    r.rowBaseByBlock.assign(nblocks, SIZE_MAX);
    r.rowCountByBlock.assign(nblocks, 0);

    // Shared with the flat-derived build: one layout, so rowCountByBlock cannot be
    // populated by one path and left zero by the other.
    regionRowsOut = r.layoutBlockRows(cfg, rmap);
}

// Phase 3 : derive each region's universe from per-vreg live-extent
// rows in the contiguous arena buffers, then allocate per-region storage.
//
// A vreg v belongs to region R iff its LOCAL bit needs to be touched at
// any PP in any block of R during materialisation. That covers :
//   (a) v in liveOut[B] for some B in R       -- initial cur for B
//   (b) v defined in some B in R              -- kill during backward walk
//   (c) v used in some B in R                 -- set during backward walk
//
// Exact for any cfg shape, unlike a RegionMap NCA-based universe (which
// under-reports for pre-SSA multi-def).
// Above this row width a region stores live LOCAL IDS instead of a bitmap. See the
// choice at the allocation site for the break-even arithmetic.
static constexpr size_t kSparseMinWordsPerRow = 15;

void deriveRegionUniversesAndAllocateStorage(
    RegionalLivenessResult&             r,
    CFG&                                cfg,
    const SsaLivenessResult&            flat,
    const std::vector<std::vector<uint32_t>>& liveOutOfBlock,
    const std::vector<size_t>&          regionRows,
    size_t                              numVars,
    size_t                              /*nblocks*/)
{
    BumpArena& arena = *r.arena_;

    // A vreg belongs to region R's universe iff it is live at some PP in some
    // block of R : liveIn(B) U liveOut(B) U localDefs(B) over R's blocks.
    // Since liveIn(B) is a subset of liveOut(B) U useBeforeDef(B) (the only way
    // to be live-in is to be live-out or used-before-def there), the universe
    // is exactly liveOut U useBeforeDef U defs -- liveIn never contributes a
    // vreg the other three don't. So we absorb liveOut (per-vreg rows below),
    // plus useBeforeDef (gen) and defs (kill) block-major -- no liveIn buffer.
    // Duplicates are removed by sort+unique below.
    //
    // The per-region accumulators (one growable list each, NR of them, every
    // build) back their growth on a scratch arena rather than the heap : the
    // single forward scan stays single (count-then-fill would double the
    // dense V*B bit-scan, measured ~10% slower), and the push-driven regrows
    // bump-allocate (deallocate is a no-op) instead of malloc/free-churning.
    //
    // The arena is a per-thread singleton reset() (not constructed) each call :
    // reset retains the last slab, so after warmup there is NO malloc/free of
    // the (large -- it holds every region x vreg pair) scratch slabs. A fresh
    // per-call `BumpArena scratch;` instead frees its slabs at return and re-
    // mallocs them next call -- under parallel compile that alloc/free churn
    // inflates ~22x and dominates DeriveUniverses.
    static thread_local BumpArena scratch;
    scratch.reset();
    using ArenaVRegVec = std::vector<VReg, BumpAlloc<VReg>>;
    std::vector<ArenaVRegVec> regionUniverse(
        r.numRegions, ArenaVRegVec(BumpAlloc<VReg>{scratch}));
    // SPLIT THREE WAYS (Scan / GenKill / Alloc, each timed). Both halves read
    // LISTS -- the block-major live-out lists propagation produced, and
    // computeBlockGenKill's def / use-before-def lists -- rather than scanning
    // a vregs x blocks buffer and two numVars-wide rows per block, almost all
    // zero, which is quadratic in program length. The universe is the same set
    // (sorted and deduplicated below).
    {
        CFG_PASS_TIME("Regional::Univ::Scan");
        for (size_t bid = 0; bid < liveOutOfBlock.size() && bid < r.blockRegion.size(); ++bid) {
            const size_t rid = r.blockRegion[bid];
            if (rid >= r.numRegions) continue;
            for (uint32_t vi : liveOutOfBlock[bid])
                if (vi < numVars) regionUniverse[rid].push_back(cfg.function->regOf(VRegId{vi}));
        }
    }
    {
        CFG_PASS_TIME("Regional::Univ::GenKill");
        for (auto& blkPtr : cfg.blocks) {
            if (!blkPtr->reachable || !blkPtr->irBlock) continue;
            size_t bid = blkPtr->id;
            if (bid >= r.blockRegion.size()) continue;
            size_t rid = r.blockRegion[bid];
            if (rid >= r.numRegions) continue;
            for (VReg v : flat.defsList_[bid]) regionUniverse[rid].push_back(v);          // kill
            for (VReg v : flat.useBeforeDefList_[bid]) regionUniverse[rid].push_back(v);  // gen
        }
    }

    CFG_PASS_TIME("Regional::Univ::Alloc");
    for (size_t rid = 0; rid < r.numRegions; ++rid) {
        RegionalLivenessResult::RegionStorage& rs = r.regions[rid];
        auto& vregs = regionUniverse[rid];
        std::sort(vregs.begin(), vregs.end());
        vregs.erase(std::unique(vregs.begin(), vregs.end()), vregs.end());
        rs.localNumVars  = vregs.size();
        rs.wordsPerRow   = (rs.localNumVars + 63) / 64;
        rs.vregOfLocalId = arena.allocate_n<VReg>(rs.localNumVars);
        for (size_t i = 0; i < rs.localNumVars; ++i) {
            rs.vregOfLocalId[i] = vregs[i];
        }
        // REPRESENTATION CHOICE, per region. A dense row costs wordsPerRow*8
        // bytes; the crossover was set for a sparse row of 4 bytes per LIVE value,
        // where a live set of ~25-30 breaks even around wordsPerRow = 15 (chunks
        // are smaller still). Above that dense is paying for a universe it
        // does not use -- on the 4,310-line single-region function, 402 words per
        // row against ~30 live values, 44 MB of which ~0.1% is set.
        //
        // Below it dense WINS and must be kept: ast's _read_node has ~3,000
        // regions with universes near 100, i.e. 2-word rows at 16 bytes, where a
        // sparse row of 30 ids would be 120. This is why the choice is per region
        // and not a global flag.
        rs.sparse = rs.wordsPerRow > kSparseMinWordsPerRow;
        if (rs.sparse) {
            // The chunks are made by Materialise (rows are produced there).
            rs.liveWords    = nullptr;
            rs.liveWordsLen = 0;
            continue;
        }
        rs.liveWordsLen = regionRows[rid] * rs.wordsPerRow;
        rs.liveWords    = arena.allocate_n<uint64_t>(rs.liveWordsLen);
        // This memset is O(n^2) -- liveWordsLen is (program points) x
        // (localNumVars/64), a 50 MB zero-fill at 20,000 instructions (~121 ms of
        // a ~529 ms compile). Deleting it is safe -- Phase 4 writes every
        // allocated row (setupRegionLayout and Materialise share the block
        // filter, and storeRow covers the liveOut row plus every instruction
        // row) -- but does not move wall clock: the 121 ms is PAGE FAULTS on
        // fresh arena, not zeroing work, and Materialise pays them instead
        // (40 -> 175 ms). Not worth making "every row is written" load-bearing
        // for correctness. The real cost is the O(n^2) per-program-point storage
        // itself: Univ::Alloc is ~96% of DeriveUniverses at 4,000 statements
        // (exponent 1.98), the Scan and GenKill parts the rest.
        std::memset(rs.liveWords, 0, rs.liveWordsLen * sizeof(uint64_t));
        r.totalLiveWordsBytes += rs.liveWordsLen * sizeof(uint64_t);
    }
}

// One buildRegionalLivenessNative: its inputs, the per-block live-out lists the
// propagation produces, and the bit buffer the two probes index.
struct RegionalLivenessBuild {
    const SsaLivenessResult& flat;
    CFG& cfg;
    AnalysisManager& am;
    RegionalLivenessResult& r;
    const size_t numVars;
    size_t nblocks = 0;
    size_t wordsPerRow = 0;
    size_t bufWords = 0;
    // The live-out facts, BLOCK-major: the vregs live out of each block (see propagate).
    std::vector<std::vector<uint32_t>> liveOutOfBlock{};
    uint64_t* liveOutBuf = nullptr;

    void setRow(uint64_t* buf, size_t v, size_t b) const {
        buf[v * wordsPerRow + (b >> 6)] |= (uint64_t(1) << (b & 63));
    }
    bool testRow(const uint64_t* buf, size_t v, size_t b) const {
        return (buf[v * wordsPerRow + (b >> 6)] >> (b & 63)) & 1u;
    }
    bool liveInAt(size_t vi, size_t bid) const {
        const VReg vr = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
        return flat.usesBeforeDefIn(bid, vr) ||
               (testRow(liveOutBuf, vi, bid) && !flat.definesIn(bid, vr));
    }
    void traceRebuild();
    void propagate();
    void fillLiveOutBuf();
    void probePropagation();
    void materialise();
    // A sparse region's chunks and their lists as its blocks make them.
    struct SparseRows {
        std::vector<RegionalLivenessResult::RowChunk> chunks;
        std::vector<RegionalLivenessResult::LiveRows> liveRows;
    };
    void materialiseBlock(CFGBlock* B, std::vector<std::unique_ptr<LiveSet>>& working,
                          std::vector<SparseRows>& sparse);
    void verify();
};

// Public entry point. Returns a fully-populated RegionalLivenessResult, built
// without ever materialising a V*P flat liveness buffer.
RegionalLivenessResult buildRegionalLivenessNative(
    const SsaLivenessResult& flat,
    CFG& cfg, AnalysisManager& am, const RegionMap& rmap)
{
    RegionalLivenessResult r;
    r.fn = cfg.function;
    // 8 KB initial slab, not BumpArena's 64 KB default : this result arena holds
    // only liveOutBuf + per-region liveWords/vregOfLocalId, measured at <=7 KB for
    // every function (median 0.5 KB) -- one fresh 64 KB `::operator new` per
    // function x ~1900 functions x 16 threads would make this the dominant
    // parallel-compile cost (Regional::Prop::ArenaAlloc 80x-inflated). 8 KB fits
    // every function in a single slab; a rare larger function just grows another
    // slab (correct, slightly slower).
    r.arena_ = std::make_shared<BumpArena>(size_t(8192));
    am.getResult<ReachabilityAnalysis>(cfg);

    size_t numVars = computeMaxVReg(cfg);
    if (numVars == 0) return r;

    RegionalLivenessBuild b{flat, cfg, am, r, numVars};
    b.traceRebuild();

    // Set up the per-block region assignment + rowBase. Does NOT populate
    // vregOfLocalId / liveWords -- those need regionVRegs which is derived
    // AFTER propagation (Phase 3 below).
    std::vector<size_t> regionRows;
    {
        CFG_PASS_TIME("Regional::SetupShell");
        setupRegionLayout(r, rmap, cfg, regionRows);
    }
    if (r.numRegions == 0) return r;

    b.nblocks = cfg.numBlocks();
    b.wordsPerRow = (b.nblocks + 63) / 64;
    b.bufWords    = numVars * b.wordsPerRow;
    b.liveOutOfBlock.assign(b.nblocks, {});
    b.propagate();

    static const bool probeProp = kRegionalProbeProp.asBool();
    static const bool regionalVerify = kRegionalVerify.asBool();
    if (probeProp || regionalVerify) b.fillLiveOutBuf();
    b.probePropagation();

    // ------------------------------------------------------------------
    // Phase 3 : Derive regionVRegs from liveOutByVReg + blockRegion.
    //
    //     vreg v belongs to region R iff v's liveOut bitvec intersects
    //     any block in R. Exact for any cfg shape (pre-SSA multi-def,
    //     post-SSA strict-SSA, anything), unlike RegionMap's
    //     NCA-of-defs-and-uses heuristic.
    // ------------------------------------------------------------------
    {
        CFG_PASS_TIME("Regional::DeriveUniverses");
        deriveRegionUniversesAndAllocateStorage(
            r, cfg, flat, b.liveOutOfBlock,
            regionRows, numVars, b.nblocks);
    }
    b.materialise();
    b.verify();

    r.liveOutOfBlock = std::move(b.liveOutOfBlock);
    return r;
}

    // ------------------------------------------------------------------
    // REDUNDANT-REBUILD DIAGNOSTIC.
    //
    // A regional rebuild happens ONLY when a fresh SsaLivenessResult is built
    // (regional_ is cached on it). So every rebuild here whose instruction stream
    // + edges + sizes are identical to the previous build is a REDUNDANT flat-
    // liveness rebuild -- the IR did not change but something invalidated
    // SsaLivenessAnalysis anyway. Whole-result reuse was measured a net loss
    // (signature cost > savings; reuse only fires on trivial functions), so we do
    // NOT reuse. Instead we detect redundant rebuilds and attribute them to the
    // triggering CFG pass (currentScope), to find the over-broad invalidate()
    // site -- fixing there is free at build time. Gated PHORM_LIVENESS_TRACE; the
    // stash lives on the CFG (per-function/per-thread).
    //
    // The stream hash is the EXACT liveness determinant: the (def, uses) sequence
    // per instruction via the canonical classifier (getDef/getUses), so it can
    // never drift from what the build consumes. Aggregate gen/kill is NOT
    // sufficient -- an intra-block instruction change can preserve block-aggregate
    // gen/kill while moving per-PP liveness.
    // REDUNDANT/LOCALITY DIAGNOSTIC (PHORM_LIVENESS_TRACE). `flat.streamSig_`
    // (free from GenKill) is the exact per-block liveness determinant; `predSig`
    // (edges) is CFG-structural. Together with sizes they classify each rebuild as
    // first / redundant (IR unchanged, invalidated anyway) / changed, and count
    // how many blocks changed (redundant rebuilds are trivial functions; genuine
    // rebuilds are local but on single-region hot functions, so region-level
    // reuse doesn't pay).
void RegionalLivenessBuild::traceRebuild() {
    static const bool incrTrace = kLivenessTrace.asBool();
    const size_t nb0 = cfg.numBlocks();
    LivenessChangeStash& st = cfg.livenessStash_;
    if (incrTrace) {
        std::vector<uint64_t> predSig(nb0, 0);
        for (size_t b = 0; b < nb0; ++b) {
            uint64_t h = 1469598103934665603ULL;  // FNV-1a over predecessor ids
            for (const CFGBlock* p : cfg.blocks[b]->predecessors) {
                h ^= static_cast<uint64_t>(p->id) + 1; h *= 1099511628211ULL;
            }
            predSig[b] = h;
        }
        const bool sizeOk = st.valid && st.numVars == numVars && st.nblocks == nb0 &&
                            flat.streamSig_.size() == nb0 && st.streamSig.size() == nb0;
        const bool edgesSame = sizeOk && predSig == st.predSig;
        size_t changedBlocks = 0;
        if (sizeOk)
            for (size_t b = 0; b < nb0; ++b)
                if (flat.streamSig_[b] != st.streamSig[b]) ++changedBlocks;
        const bool redundant = sizeOk && changedBlocks == 0 && edgesSame;
        static int s_first = 0, s_redundant = 0, s_changed = 0;
        static long s_chgBlkSum = 0, s_totBlkSum = 0, s_globalChg = 0;
        if (!sizeOk) ++s_first;
        else if (redundant) ++s_redundant;
        else {
            ++s_changed; s_chgBlkSum += (long)changedBlocks; s_totBlkSum += (long)nb0;
            if (changedBlocks == nb0 || !edgesSame) ++s_globalChg;
        }
        const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
        std::fprintf(stderr,
            "[REDUNDANT] fn=%s scope=%s %s chgBlk=%zu/%zu | totals: first=%d redundant=%d "
            "changed=%d chgBlkFrac=%.0f%% globalChg=%ld\n",
            fn, cfg_pass_timer::currentScope(),
            !sizeOk ? "FIRST" : (redundant ? "REDUNDANT-REBUILD" : "CHANGED"),
            changedBlocks, nb0,
            s_first, s_redundant, s_changed,
            s_totBlkSum ? 100.0 * s_chgBlkSum / s_totBlkSum : 0.0, s_globalChg);
        // Refresh the stash for the NEXT build's diagnostic.
        st.valid = true; st.numVars = numVars; st.nblocks = nb0;
        st.predSig = std::move(predSig); st.streamSig = flat.streamSig_;
    }
}

    // ------------------------------------------------------------------
    // Phase 1 : Gen / kill is computeBlockGenKill's per-block, full-universe
    // output (flat.defsList_ = kill, flat.useBeforeDefList_ = gen, plus the
    // def-blocks inverse), already computed before the gate in
    // SsaLivenessAnalysis::runAnalysis. computeBlockGenKill is the single
    // source of truth shared with the flat propagation, so regional cannot
    // diverge from the flat oracle. (Transposing region-LOCAL, universe-filtered
    // kill sets would be wrong ; these lists are full-universe.)
    //
    // The only per-vreg buffer we still allocate is the propagation OUTPUT
    // (liveOutBuf below), which is genuinely per-vreg and feeds materialisation.
    // liveIn is not stored -- it's derived from liveOut + gen/kill (liveInAt).
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // (2) Per-variable backward propagation (Boissinot).
    //
    //     For each global vreg v alive ANYWHERE in the function, walk the CFG
    //     backward marking blocks where v is live-out. The walk respects
    //     defs : when we reach a block that defines v (stamped from
    //     flat.stampDefBlocks, computeBlockGenKill's kill sets), v is live-out
    //     there but does NOT propagate to predecessors (the def kills upward
    //     flow).
    // ------------------------------------------------------------------
    // liveOutBuf outlives the Propagate scope (DeriveUniverses and Materialise
    // read it below), so it's declared here and the timed propagation is
    // wrapped in an explicit block that closes before DeriveUniverses -- a
    // single, correct Scope destruction. (A manual `_prop.~Scope()` would
    // double-destruct: the explicit call PLUS the automatic end-of-function dtor
    // each accumulate, the second re-counting DeriveUniverses + Materialise into
    // "Regional::Propagate".)
    // Only liveOut is materialised as a flat V*B buffer. liveIn is NOT stored
    // (a second, equal-size buffer would double the ~5.5 MB / func
    // whole-function structure). It is derivable per (vreg, block) from liveOut
    // plus the gen/kill sets we already have :
    //     liveIn(v,B) = useBeforeDef(B,v)  OR  (liveOut(v,B) AND NOT def(B,v))
    // i.e. v enters B live iff it's used-before-def in B, or it's live-out of B
    // and B doesn't (re)define it. useBeforeDef = flat.usesBeforeDefIn (gen),
    // def = flat.definesIn (kill) -- both over computeBlockGenKill's lists. `liveInAt` below is the single source of
    // truth consulted by the verifier probes (DeriveUniverses uses the
    // equivalent set-union form). It reads liveOutBuf by reference, so it's
    // valid once liveOutBuf is assigned inside the propagation block.
    // The live-out facts, BLOCK-major: the vregs live out of each block. Materialise
    // reads exactly this list per block, and DeriveUniverses builds the universes from
    // it. The same facts as a vregs x blocks bit buffer (a visited marker, memset
    // and scanned on every build) would be the largest quadratic term in regional
    // liveness, so that buffer is built from these lists only for the two probes that index it (PHORM_REGIONAL_PROBE_PROPAGATION,
    // PHORM_REGIONAL_VERIFY).
void RegionalLivenessBuild::propagate() {
    {
    cfg_pass_timer::Scope _prop("Regional::Propagate");

    // Seeds, (vreg, block the vreg is live out of), grouped by vreg so each vreg
    // propagates once with its own visited stamp instead of a bit in a shared buffer.
    //   (a) use-before-def: a vreg used before its def in B is live-in at B, so it is
    //       live out of B's predecessors (computeBlockGenKill's gen list).
    //   (b) phi inputs: input v of a phi at S from predecessors[pi] is live out of it.
    //       NO_REG callArg = mem-resident edge: the value is materialised by an
    //       inline RELOAD into the phi RESULT (I.rd) at P's tail, so phiDst -- not a
    //       distinct input vreg -- is live-out of P. Skipping NO_REG would leave phiDst
    //       invisible at P, and the colorer would overlay co-reloaded phis on one
    //       register at the back-edge.
    std::vector<std::pair<uint32_t, uint32_t>> seeds;   // (vreg, block id)
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        CFGBlock* B = blkPtr.get();
        for (VReg v : flat.useBeforeDefList_[B->id]) {
            if (v.num() >= numVars) continue;
            for (CFGBlock* P : B->predecessors)
                if (P->reachable) seeds.push_back({v.num(),static_cast<uint32_t>(P->id)});
        }
        for (const Instruction& I : B->irBlock->instructions) {
            if (I.op != OpRegistry::PHI) break;
            for (size_t pi = 0; pi < I.callArgs.size(); ++pi) {
                if (pi >= B->predecessors.size()) continue;
                CFGBlock* P = B->predecessors[pi];
                if (!P || !P->reachable) continue;
                const VReg liveAtPred = (I.callArgs[pi] == NO_REG) ? I.rd : I.callArgs[pi];
                if (liveAtPred == NO_REG || liveAtPred.num() >= numVars) continue;
                seeds.push_back({liveAtPred.num(),static_cast<uint32_t>(P->id)});
            }
        }
    }
    std::vector<uint32_t> seedStart(numVars + 1, 0);
    for (const auto& s : seeds) ++seedStart[s.first + 1];
    for (size_t vi = 0; vi < numVars; ++vi) seedStart[vi + 1] += seedStart[vi];
    std::vector<uint32_t> seedBlock(seeds.size());
    {
        std::vector<uint32_t> fill(seedStart.begin(), seedStart.end() - 1);
        for (const auto& s : seeds) seedBlock[fill[s.first]++] = s.second;
    }

    // Boissinot per-variable upward propagation: v is live out of every block reached
    // backward from its seeds, and a block that defines v stops the walk upward.
    std::vector<uint32_t> visited(nblocks, 0);
    std::vector<uint32_t> defStamp(nblocks, 0);
    std::vector<CFGBlock*> stack;
    stack.reserve(nblocks);
    uint32_t epoch = 0;
    for (size_t vi = 0; vi < numVars; ++vi) {
        if (seedStart[vi] == seedStart[vi + 1]) continue;
        ++epoch;
        flat.stampDefBlocks(cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)}), defStamp, epoch);
        for (uint32_t k = seedStart[vi]; k < seedStart[vi + 1]; ++k)
            stack.push_back(cfg.blocks[seedBlock[k]].get());
        while (!stack.empty()) {
            CFGBlock* B = stack.back(); stack.pop_back();
            if (visited[B->id] == epoch) continue;
            visited[B->id] = epoch;
            liveOutOfBlock[B->id].push_back(static_cast<uint32_t>(vi));
            if (defStamp[B->id] == epoch) continue;  // def kills upward flow
            for (CFGBlock* P : B->predecessors)
                if (P->reachable && visited[P->id] != epoch) stack.push_back(P);
        }
    }
    }  // end Regional::Propagate scope
}

// The live-out facts as a vregs x blocks bit buffer, for the two probes that index it.
void RegionalLivenessBuild::fillLiveOutBuf() {
        BumpArena& arena = *r.arena_;
        liveOutBuf = arena.allocate_n<uint64_t>(bufWords);
        std::memset(liveOutBuf, 0, bufWords * sizeof(uint64_t));
        for (size_t bid = 0; bid < nblocks; ++bid)
            for (uint32_t vi : liveOutOfBlock[bid]) setRow(liveOutBuf, vi, bid);
}

void RegionalLivenessBuild::probePropagation() {
    {

    // MATERIALISATION PROBE : after the build completes below, compare each
    // block's per-PP regional rows against flat. Catches divergence at
    // cfg states the once-only vreg_audit doesn't cover (e.g. post-
    // PhiDestruct phi.split blocks). Gated on PHORM_REGIONAL_PROBE_MATERIAL=1.
    // Implemented at end of function ; declared as a deferred check on the
    // built `r`.

    // PROPAGATION PROBE (PHORM_REGIONAL_PROBE_PROPAGATION=1) : compare per-vreg
    // liveOutByVReg / liveInByVReg DIRECTLY to a fresh flat liveness
    // build's per-block bits. Isolates whether the propagation itself is
    // correct on pre-SSA multi-def IR (vs the universe filter). Requires PHORM_REGIONAL_VERIFY=1 so flat is built.
    // Outputs to stdout :
    //   [PROP-PROBE] DIVERGE fn=X vreg=Y block=Z direction=in|out
    //                native=A flat=B
    {
        static const bool probe =
            kRegionalProbeProp.asBool();
        if (probe) {
            auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);
            if (liveness && !liveness->liveWordsEmpty()) {
                const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
                size_t outDiv = 0, inDiv = 0;
                for (size_t vi = 0; vi < numVars; ++vi) {
                    const uint32_t v = static_cast<uint32_t>(vi);
                    for (auto& blkPtr : cfg.blocks) {
                        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
                        CFGBlock* B = blkPtr.get();
                        size_t bid = B->id;
                        bool natOut = testRow(liveOutBuf, vi, bid);
                        bool natIn  = liveInAt(vi, bid);
                        bool flatOut = liveness->liveOut(B).test(vi);
                        bool flatIn  = liveness->liveIn(B).test(vi);
                        if (natOut != flatOut && outDiv < 5) {
                            std::printf("[PROP-PROBE] DIVERGE fn=%s vreg=%d "
                                        "block=%s direction=out native=%d flat=%d\n",
                                        fnName, static_cast<int>(v),
                                        blockId(B).c_str(),
                                        natOut, flatOut);
                            ++outDiv;
                        }
                        if (natIn != flatIn && inDiv < 5) {
                            std::printf("[PROP-PROBE] DIVERGE fn=%s vreg=%d "
                                        "block=%s direction=in native=%d flat=%d\n",
                                        fnName, static_cast<int>(v),
                                        blockId(B).c_str(),
                                        natIn, flatIn);
                            ++inDiv;
                        }
                    }
                }
                if (outDiv || inDiv) {
                    std::printf("[PROP-PROBE] fn=%s totals : out-div=%zu in-div=%zu "
                                "(first 5 each shown)\n",
                                fnName, outDiv, inDiv);
                }
            }
        }
    }
    }  // end of the probe block
}

    // ------------------------------------------------------------------
    // Phase 4 : Per-PP materialisation in REGIONAL local bitvecs.
    //
    //     For each block B with region R(B), build liveOut[B] as a local
    //     bitvec of width localNumVars(R(B)) by checking each vreg in
    //     vregOfLocalId against its `liveOutByVReg` bit. Then walk
    //     instructions backward, mutating the local bitvec, storing each PP.
    //
    //     Parallel-copy run handling : a contiguous run of FLAG_PARALLEL_COPY
    //     instructions is atomic (kill all dsts, add all srcs, stamp the
    //     same row at every interior position). Mirrors ssa_liveness.cpp.
    // ------------------------------------------------------------------
void RegionalLivenessBuild::materialise() {
    cfg_pass_timer::Scope _mat("Regional::Materialise");
    std::vector<SparseRows> sparse(r.numRegions);
    r.chunkBaseByBlock.assign(cfg.blocks.size(), SIZE_MAX);
    // One working set per region, reused across its blocks: constructing one per block
    // would allocate and zero a universe-wide bitmap every time (blocks x universe). A
    // sparse set is reset by clearing just the ids it holds; a dense one (a small
    // universe, by the layout's choice) by clearing its few words.
    std::vector<std::unique_ptr<LiveSet>> working(r.numRegions);
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        materialiseBlock(blkPtr.get(), working, sparse);
    }

    // Copy each sparse region's chunks into the arena, which is what the accessors
    // read. Done after the block walk because a region's rows come from several
    // blocks and the total is not known until all of them are materialised.
    auto toArena = [&](const auto& from, auto*& to) {
        using T = std::remove_reference_t<decltype(*to)>;
        to = r.arena_->allocate_n<T>(from.size() ? from.size() : 1);
        std::copy(from.begin(), from.end(), to);
        r.totalLiveWordsBytes += from.size() * sizeof(T);
    };
    for (size_t rid = 0; rid < r.numRegions; ++rid) {
        RegionalLivenessResult::RegionStorage& rs = r.regions[rid];
        if (!rs.sparse) continue;
        toArena(sparse[rid].chunks, rs.chunks);
        toArena(sparse[rid].liveRows, rs.liveRows);
    }
}

// One block's per-PP rows, walked backward from its live-out set.
void RegionalLivenessBuild::materialiseBlock(CFGBlock* B,
                                             std::vector<std::unique_ptr<LiveSet>>& working,
                                             std::vector<SparseRows>& sparse) {
    {
        size_t rid = r.blockRegion[B->id];
        if (rid == SIZE_MAX) return;
        RegionalLivenessResult::RegionStorage& rs = r.regions[rid];
        const VReg*  locId  = rs.vregOfLocalId;
        const size_t locN   = rs.localNumVars;
        size_t localN = rs.localNumVars;
        size_t startRow = r.rowBaseByBlock[B->id];

        // liveOut(B) in the local universe: each vreg live out of B (liveOutOfBlock)
        // that the region's universe holds.
        const auto& instrs = B->irBlock->instructions;
        size_t n = instrs.size();
        std::unique_ptr<LiveSet>& slot = working[rid];
        if (!slot) slot = std::make_unique<LiveSet>(localN, rs.sparse);
        slot->restart(n);
        LiveSet& cur = *slot;
        for (uint32_t vi : liveOutOfBlock[B->id]) {
            if (vi >= numVars) continue;
            const size_t lid = lookupLid(locId, locN, cfg.function->regOf(VRegId{vi}));
            if (lid != SIZE_MAX) cur.set(lid);
        }

        SparseRows& made = sparse[rid];
        const size_t chunkBase = made.chunks.size();
        if (rs.sparse) {
            r.chunkBaseByBlock[B->id] = chunkBase;
            made.chunks.resize(chunkBase + n / RegionalLivenessResult::kChunkRows + 1);
        }
        // ONE storeRow for both representations, so the walk below -- which carries
        // the parallel-copy-run and PHI handling that mirrors flat liveness -- is
        // untouched by the representation change. Every row once, from the last up.
        auto storeRow = [&](size_t pp, LiveSet& ls) {
            if (rs.sparse) {
                ls.storeRow(pp, made.liveRows, made.chunks.data() + chunkBase);
                return;
            }
            std::memcpy(rs.liveWords + (startRow + pp) * rs.wordsPerRow,
                        ls.bits.words(), rs.wordsPerRow * sizeof(uint64_t));
        };

        // The edge rule (ssa_liveness.h edgeSplitTailJmp): what leaving B for `target`
        // needs live, set in `cur` in local ids. Within liveOut(B): S's live-in (read in
        // S before a def, or live out of S and not defined there) plus S's phi inputs
        // from B.
        const size_t tailJmp = edgeSplitTailJmp(instrs);
        auto addEdgeNeeds = [&](const BasicBlock* target) {
            const CFGBlock* S = B->requireSuccessor(cfg, target);
            BitVector outS(numVars);
            for (uint32_t vi : liveOutOfBlock[S->id]) if (vi < numVars) outS.set(vi);
            for (uint32_t vi : liveOutOfBlock[B->id]) {
                if (vi >= numVars) continue;
                const VReg v = cfg.function->regOf(VRegId{vi});
                if (!flat.usesBeforeDefIn(S->id, v) && !(outS.test(vi) && !flat.definesIn(S->id, v)))
                    continue;
                const size_t lid = lookupLid(locId, locN, v);
                if (lid != SIZE_MAX) cur.set(lid);
            }
            forEachPhiInputFrom(S, B, [&](VReg v) {
                if (v.num() >= numVars) return;
                const size_t lid = lookupLid(locId, locN, v);
                if (lid != SIZE_MAX) cur.set(lid);
            });
        };
        // After the trailing jmp, and before it (it reads nothing): its target's needs.
        if (tailJmp != SIZE_MAX) {
            cur.restart(n);
            addEdgeNeeds(instrs[tailJmp].targetBlock);
        }
        storeRow(n, cur);                  // the point after the last instruction

        VRegList uses;
        for (size_t i = n; i-- > 0; ) {
            const Instruction& I = instrs[i];
            if (i == tailJmp) {
                storeRow(i, cur);
                continue;
            }
            if (I.hasFlag(FLAG_PARALLEL_COPY)) {
                // Find the parallel-copy run's beginning. Mirrors flat.
                size_t s = i;
                while (s > 0 && instrs[s - 1].hasFlag(FLAG_PARALLEL_COPY) &&
                       !instrs[s - 1].hasFlag(FLAG_PM_LAST)) {
                    --s;
                }
                for (size_t j = s; j <= i; ++j) {
                    VReg d = InstrAccess::getDef(instrs[j]);
                    if (d != NO_REG && d.num() < numVars) {
                        size_t lid = lookupLid(locId, locN, d);
                        if (lid != SIZE_MAX) cur.clear(lid);
                    }
                }
                for (size_t j = s; j <= i; ++j) {
                    uses.clear();
                    InstrAccess::getUses(instrs[j], uses);
                    for (VReg u : uses) {
                        if (u == NO_REG || u.num() >= numVars) continue;
                        size_t lid = lookupLid(locId, locN, u);
                        if (lid != SIZE_MAX) cur.set(lid);
                    }
                }
                for (size_t j = i + 1; j-- > s;) storeRow(j, cur);
                i = s;
                continue;
            }
            if (I.op == OpRegistry::PHI) {
                VReg def = InstrAccess::getDef(I);
                if (def != NO_REG && def.num() < numVars) {
                    size_t lid = lookupLid(locId, locN, def);
                    if (lid != SIZE_MAX) cur.clear(lid);
                }
                storeRow(i, cur);
                continue;
            }
            VReg def = InstrAccess::getDef(I);
            if (def != NO_REG && def.num() < numVars) {
                size_t lid = lookupLid(locId, locN, def);
                if (lid != SIZE_MAX) cur.clear(lid);
            }
            markGprsLiveLocal(cur, inphorm::implicitDefs(I.core()), locId, locN, false);
            uses.clear();
            InstrAccess::getUses(I, uses);
            for (VReg u : uses) {
                if (u == NO_REG || u.num() >= numVars) continue;
                size_t lid = lookupLid(locId, locN, u);
                if (lid != SIZE_MAX) cur.set(lid);
            }
            markGprsLiveLocal(cur, inphorm::implicitUses(I.core()), locId, locN, true);
            if (tailJmp != SIZE_MAX && isCondJumpOp(I.op)) addEdgeNeeds(I.targetBlock);
            storeRow(i, cur);
        }
    }
}

    // FULL VERIFIER (PHORM_REGIONAL_VERIFY=1) : compare every (block,
    // ppIdx, vreg) cell of the materialised regional storage against
    // flat. Catches divergences the propagation probe + once-only audit
    // miss : Phase 3 universe gaps (vreg in flat's live set but not in
    // any region's universe -> bit silently dropped at materialisation),
    // materialisation bugs at cfg shapes the audit didn't cover (e.g.
    // post-PhiDestruct phi.split blocks), and any future regression.
    // Aborts on first divergence with details.
void RegionalLivenessBuild::verify() {
    {
        static const bool fullVerify =
            kRegionalVerify.asBool();
        if (fullVerify) {
            auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);
            if (liveness && !liveness->liveWordsEmpty()) {
                const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
                bool divergent = false;
                size_t reported = 0;
                for (auto& blkPtr : cfg.blocks) {
                    if (!blkPtr->reachable || !blkPtr->irBlock) continue;
                    CFGBlock* B = blkPtr.get();
                    size_t numPPs = B->irBlock->instructions.size() + 1;
                    for (size_t ppi = 0; ppi < numPPs && reported < 5; ++ppi) {
                        BitVectorView flatRow = liveness->liveBefore(B, ppi);
                        // For each vreg, compare flat bit vs regional bit
                        // (via isVRegLiveAt which combines universe + bit).
                        for (size_t vi = 0; vi < numVars; ++vi) {
                            if (!isRegisterNumber(static_cast<uint32_t>(vi))) continue;
                            VReg vr = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
                            bool flatBit = flatRow.test(vi);
                            bool regBit  = r.isVRegLiveAt(B, ppi, vr);
                            if (flatBit != regBit) {
                                // Diagnostic context : which source(s) of universe
                                // had this vreg ? Did propagation see it ?
                                size_t bid = B->id;
                                bool propLiveOut = testRow(liveOutBuf, vi, bid);
                                bool propLiveIn  = liveInAt(vi, bid);
                                bool inDefs      = flat.definesIn(bid, vr);
                                bool inUses      = false;  // uses-set not materialised
                                size_t rid = (bid < r.blockRegion.size())
                                    ? r.blockRegion[bid] : SIZE_MAX;
                                size_t lid = (rid < r.numRegions)
                                    ? r.regions[rid].lookupLocalId(vr)
                                    : SIZE_MAX;
                                bool inUniverse = lid != SIZE_MAX;
                                std::printf("[REGIONAL-VERIFY] DIVERGE fn=%s "
                                            "block=%s pp=%zu vreg=%d "
                                            "flat=%d reg=%d | propIn=%d propOut=%d "
                                            "defs=%d uses=%d rid=%zd lid=%zd universe=%d\n",
                                            fnName,
                                            blockId(B).c_str(), ppi,
                                            static_cast<int>(vr.num()),
                                            flatBit, regBit,
                                            propLiveIn, propLiveOut,
                                            inDefs, inUses,
                                            (rid == SIZE_MAX ? ptrdiff_t(-1) : ptrdiff_t(rid)),
                                            (lid == SIZE_MAX ? ptrdiff_t(-1) : ptrdiff_t(lid)),
                                            inUniverse);
                                divergent = true;
                                ++reported;
                                if (reported >= 5) break;
                            }
                        }
                    }
                    if (reported >= 5) break;
                }
                if (divergent) {
                    std::printf("[REGIONAL-VERIFY] fn=%s : ABORT on regional "
                                "liveness divergence ; first 5 shown\n",
                                fnName);
                    std::fflush(stdout);
                    std::abort();
                }
            }
        }
    }
}
