#pragma once

// ============================================================================
// RegionalLiveness -- production SESE regional bitvecs
// (default ON via `regional-alloc`).
// ============================================================================
//
// Companion to `SsaLivenessResult`: per-region per-PP bitvectors with
// local-id compression. The bitvec at any program point only needs bits for
// vregs in its region's local universe. For a function like `_read_node`
// with ~7k vregs but per-region universes averaging ~100, this collapses
// per-PP bitvec width by ~70x.
//
// Production path: `SsaLivenessResult::ensureRegional` lazily builds via
// `buildRegionalLivenessNative` (propagation-derived universes; no flat
// materialization required). Consumers (InterferenceQuery, IntegratedSpillColor,
// the dom-walk colorer, ...) read regional when `regional-alloc` is on. Flat
// `SsaLivenessResult` remains for bisection / verify / non-regional mode.
//
// Bisection flags (all default OFF): `regional-no-consumer`,
// `regional-flat-build`, `regional-verify`, `regional-build-only`, …
//
// Storage layout per region:
//   localId : VReg (global) -> size_t (local). Size = global numVars.
//             SIZE_MAX if the vreg isn't in this region's universe.
//   liveWords : per-region flat word buffer. Row = local-id-compressed
//               bitvec for one program point in this region. Width =
//               ceil(localNumVars / 64) words.
//   rowBase : per-block local row start. Block B's rows are at
//             liveWords[rowBase[B.id] .. rowBase[B.id]+instrCount(B)].

#include <transphorm/bump_arena.h>
#include <transphorm/ir_core.h>   // Function::regOf (the row walks below)

#include <transphorm/cfg/analyses/region_map.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#endif


// Rows a block contributes to its region's flat buffer: one per instruction plus
// ONE for liveOut, which is what makes `ppIdx == numInstrs` a legal query.
//
// THE single definition: the layout loops and the staleness check must agree on it.
// A block with no irBlock contributes nothing.
inline size_t rowsForBlock(const CFGBlock* block) {
    return (block && block->irBlock) ? block->irBlock->instructions.size() + 1 : 0;
}

struct RegionalLivenessResult {
    // The function the rows describe: a register number turns back into its register
    // through it (Function::regOf).
    const Function* fn = nullptr;

    // ----------------------------------------------------------------
    // Per-region storage is BUMP-ARENA-BACKED.
    //
    // The big bitvector/index buffers are raw pointers into the arena
    // owned by the surrounding RegionalLivenessResult. Lifetime is tied
    // to the arena's shared_ptr -- when the last RegionalLivenessResult
    // holding the arena is destroyed, every per-region buffer is freed
    // in one bulk reclaim (no per-region malloc/free).
    //
    // Why arena : 3 008 regions on `_read_node` would be 3 008 separate
    // malloc + free pairs per function compile. The arena makes each
    // a single pointer-bump (~5 ns each vs ~50 ns malloc), saves ~80 ms
    // on ast cold compile, and packs the
    // per-region buffers contiguously for better cache locality during
    // dom-walks across regions.
    //
    // VReg -> local-id lookup uses SORTED vregOfLocalId + binary
    // search. Cheaper than std::unordered_map (no hash table to build,
    // no per-region malloc churn for the map's bucket array), and the
    // typical localNumVars (~100) makes 7-comparison binary search
    // basically free. Build-time gain : ~30 ms on ast cold ; lookup-
    // time gain : negligible (both fit in L1).
    // ----------------------------------------------------------------
    // SPARSE ROWS for wide-universe regions (`sparse == true`).
    //
    // Dense storage is rows x ceil(localNumVars/64) words, i.e. (program points) x
    // (region universe) -- and BOTH grow with program length, which makes it
    // O(n^2): a generated 4,310-line single-region function has
    // 13,622 points x a 25,695-wide universe = 402 words per row = 44 MB.
    //
    // But the LIVE SET at a point is bounded by register pressure, which does NOT
    // grow with program length -- ~25-30 on that same function (PHORM_NUD_TRACE).
    // Rows are therefore ~0.1% dense, and storing the live local ids instead of a
    // bitmap is both ~27x smaller and, more importantly, O(n) instead of O(n^2).
    // Same reasoning as the next-use storage (next_use_distance.h).
    //
    // PER REGION, not global, because the trade genuinely inverts: ast's
    // `_read_node` has ~3,000 regions with universes around 100, where a dense row
    // is 2 words (16 bytes) and a sparse row of ~30 ids would be 120 bytes --
    // WORSE. Narrow universes keep dense rows and their O(1) bit test; only regions
    // whose universe is wide enough to lose go sparse.
    //
    // Sparse layout: kChunkRows rows of a block share one CHUNK, a list of the values live
    // at any of them with the rows each is live at, SORTED ASCENDING by local id so a point
    // query binary-searches it. A list per row is the live set times the points, and the
    // live set does grow with the function where one holds a value per row of a table across
    // a call: 230 MB of ids for a 2,000-row table, most of the compile in page faults.
    static constexpr size_t kChunkRows = 32;
    struct LiveRows {
        uint32_t lid;
        uint32_t rows;   // bit r: live at the chunk's row r
    };
    struct RowChunk {
        uint32_t start;   // in liveRows
        uint32_t count;
    };
    struct RegionStorage {
        size_t    localNumVars  = 0;
        size_t    wordsPerRow   = 0;
        uint64_t* liveWords     = nullptr;   // rows * wordsPerRow ; arena-owned
        size_t    liveWordsLen  = 0;
        VReg*     vregOfLocalId = nullptr;   // localNumVars, SORTED ASCENDING

        bool      sparse        = false;
        RowChunk* chunks        = nullptr;   // a block's from chunkBaseByBlock ; arena-owned
        LiveRows* liveRows      = nullptr;   // the chunks' lists ; arena-owned

        // Helper : returns SIZE_MAX if v isn't in this region's universe.
        // Binary search on the sorted vregOfLocalId array.
        size_t lookupLocalId(VReg v) const {
            const VReg* begin = vregOfLocalId;
            const VReg* end   = vregOfLocalId + localNumVars;
            const VReg* it    = std::lower_bound(begin, end, v);
            if (it == end || *it != v) return SIZE_MAX;
            return static_cast<size_t>(it - begin);
        }
    };

    // Arena that backs every per-region buffer in `regions`. shared_ptr
    // gives the arena a stable heap address so moves of the outer
    // RegionalLivenessResult don't invalidate the raw pointers inside
    // RegionStorage. Constructed in buildRegionalLiveness /
    // buildRegionalLivenessNative.
    std::shared_ptr<BumpArena> arena_;

    size_t                       numRegions = 0;
    std::vector<RegionStorage>   regions;
    // Per-block region id (copied from RegionMap for direct lookup).
    std::vector<size_t>          blockRegion;
    // Per-block row start within its REGION'S liveWords. ONE entry per
    // block (each block belongs to exactly one region). A per-region
    // rowBase[nblocks] table would be numRegions x nblocks of mostly-SIZE_MAX
    // padding (3 008 regions x 3 215 blocks = 77 MB on _read_node).
    std::vector<size_t>          rowBaseByBlock;
    // Per block of a sparse region, its first chunk; SIZE_MAX for a block with no rows.
    std::vector<size_t>          chunkBaseByBlock;

    // Rows allocated for each block AT BUILD TIME (see rowsForBlock). Kept so a
    // point query can tell a legitimate `ppIdx == numInstrs` (liveOut, the last
    // row) from a query against a block that has GROWN since the structure was
    // built -- which reads into the next block's rows, or off the arena entirely
    // for the last block in a region.
    std::vector<size_t>          rowCountByBlock;

    // First block whose CURRENT row requirement exceeds what was allocated for
    // it, or nullptr when this structure still describes `cfg`. THE one staleness
    // question, asked by consumers before they trust a query -- so the rule lives
    // here rather than being restated at each call site.
    const CFGBlock* firstStaleBlock(const CFG& cfg) const;

    // Assign every reachable block to its region and lay out its rows, filling
    // blockRegion / rowBaseByBlock / rowCountByBlock. Returns each region's total
    // row count so the caller can size its buffers.
    //
    // ONE layout for BOTH builders (the native one and the flat-derived oracle):
    // with two copies, a field added to one (rowCountByBlock) stays zero in the
    // other build and every staleness check silently passes.
    std::vector<size_t> layoutBlockRows(CFG& cfg, const RegionMap& rmap);

    // Total bytes consumed by `liveWords` across every region. Compared
    // against the flat buffer's byte count to report the compression
    // ratio.
    size_t                       totalLiveWordsBytes = 0;
    size_t                       flatLiveWordsBytes  = 0;

    // The block-level live-out sets by block id, global vreg ids: the union over
    // each block's successors. NOT the row after its last instruction, which the edge
    // rule (ssa_liveness.h, walkBlockLiveBefore) narrows to the trailing jmp's target.
    std::vector<std::vector<uint32_t>> liveOutOfBlock;

    // Validation : returns the number of (block, idx, vreg) cells where
    // regional storage disagrees with `flat`. Zero means the two
    // representations are exactly equivalent.
    size_t countMismatches(const SsaLivenessResult& flat,
                           const CFG&               cfg) const;

    // Legitimate ppIdx values run 0..numInstrs inclusive (numInstrs is liveOut, the
    // extra row the builder allocates), so a query at or past rowCountByBlock means
    // the block has GROWN since this structure was built: the read lands in the next
    // block's rows, or off the arena for the last block in a region (a caller such
    // as computeLiveAcrossCall passes `i + 1` while walking the CURRENT instruction
    // list).
    void requireCurrentRow(const char* who, size_t bid, size_t ppIdx) const {
        if (ppIdx >= rowCountByBlock[bid])
            throwStaleLivenessQuery(who, bid, ppIdx, rowCountByBlock[bid]);
    }

    // --- Consumer API ----------------------------------------------------
    //
    // A consumer that wants to iterate the live set at a program point
    // calls forEachLiveVRegAt(block, ppIdx, f). The callback receives
    // GLOBAL vreg ids (translated from local through vregOfLocalId).
    // Equivalent to flat's `liveBefore(B, idx).forEachSetBit(f)` with f
    // taking VReg instead of size_t. Skips physreg ids (the regional
    // storage tracks virtuals only).
    template <class F>
    void forEachLiveVRegAt(const CFGBlock* block, size_t ppIdx, F&& f) const {
        size_t bid = block->id;
        if (bid >= blockRegion.size()) return;
        size_t rid = blockRegion[bid];
        if (rid >= numRegions) return;
        const RegionStorage& rs = regions[rid];
        size_t startRow = rowBaseByBlock[bid];
        if (startRow == SIZE_MAX) return;
        requireCurrentRow("RegionalLiveness::forEachLiveVRegAt", bid, ppIdx);
        if (rs.sparse) {
            // The chunk is the live set and what starts or ends within it, so this costs
            // the live set rather than the universe (no zero words to step over).
            if (chunkBaseByBlock[bid] == SIZE_MAX) return;
            const RowChunk& c = rs.chunks[chunkBaseByBlock[bid] + ppIdx / kChunkRows];
            const uint32_t row = static_cast<uint32_t>(ppIdx % kChunkRows);
            for (const LiveRows* p = rs.liveRows + c.start; p != rs.liveRows + c.start + c.count; ++p) {
                if (!((p->rows >> row) & 1u)) continue;
                VReg v = rs.vregOfLocalId[p->lid];
                if (v != NO_REG) f(v);
            }
            return;
        }
        const uint64_t* row = rs.liveWords
                            + (startRow + ppIdx) * rs.wordsPerRow;
        for (size_t w = 0; w < rs.wordsPerRow; ++w) {
            uint64_t word = row[w];
            while (word) {
                // Find lowest set bit. Use BitVector's word-scan idiom
                // (lifted from bitvector.h::forEachSetBit) so this
                // template instantiates on MSVC without depending on
                // GCC's __builtin_ctzll.
                unsigned long bit;
#ifdef _MSC_VER
                _BitScanForward64(&bit, word);
#else
                bit = __builtin_ctzll(word);
#endif
                size_t lid = w * 64 + static_cast<size_t>(bit);
                if (lid < rs.localNumVars) {
                    VReg v = rs.vregOfLocalId[lid];
                    if (v != NO_REG) f(v);
                }
                word &= word - 1;
            }
        }
    }

    // The block's live-out registers: what its last row held before the edge rule,
    // physical registers included where liveness tracks them (implicit uses and defs).
    template <class F>
    void forEachLiveOutVReg(const CFGBlock* block, F&& f) const {
        if (block->id >= liveOutOfBlock.size()) return;
        for (uint32_t vi : liveOutOfBlock[block->id]) f(fn->regOf(VRegId{vi}));
    }

    // Point query : is global vreg v live just before (block, ppIdx) ?
    // Returns false if the vreg isn't in this block's region's universe
    // (in which case it can't be alive here -- that's exactly what the
    // RegionMap guarantees).
    bool isVRegLiveAt(const CFGBlock* block, size_t ppIdx, VReg v) const {
        size_t bid = block->id;
        if (bid >= blockRegion.size()) return false;
        size_t rid = blockRegion[bid];
        if (rid >= numRegions) return false;
        const RegionStorage& rs = regions[rid];
        size_t startRow = rowBaseByBlock[bid];
        if (startRow == SIZE_MAX) return false;
        requireCurrentRow("RegionalLiveness::isVRegLiveAt", bid, ppIdx);
        size_t lid = rs.lookupLocalId(v);
        if (lid == SIZE_MAX) return false;
        if (rs.sparse) {
            if (chunkBaseByBlock[bid] == SIZE_MAX) return false;
            const RowChunk& c = rs.chunks[chunkBaseByBlock[bid] + ppIdx / kChunkRows];
            const LiveRows* b = rs.liveRows + c.start;
            const LiveRows* e = b + c.count;
            const LiveRows* it = std::lower_bound(b, e, static_cast<uint32_t>(lid),
                                                  [](const LiveRows& r, uint32_t key) { return r.lid < key; });
            return it != e && it->lid == lid && ((it->rows >> (ppIdx % kChunkRows)) & 1u);
        }
        const uint64_t* row = rs.liveWords
                            + (startRow + ppIdx) * rs.wordsPerRow;
        return (row[lid / 64] >> (lid % 64)) & 1u;
    }

    // Returns a short diagnostic string describing the first mismatch
    // encountered (block label, instruction index, missing vreg). Empty
    // string if no mismatch.
    std::string firstMismatchDescription(const SsaLivenessResult& flat,
                                         const CFG&               cfg,
                                         const class RegionMap*   rmap) const;

    // The two oracles' walk: f(block, regionId, storage, ppIdx, flatRow) at every program
    // point of every reachable block a region covers; false from f stops it.
    template <typename F>
    void forEachRegionalPoint(const SsaLivenessResult& flat, const CFG& cfg, F&& f) const;
    // Why the regional side lacks vreg `gv`, which flat holds live before (block, ppIdx):
    // 0 it does not lack it, 1 the region has no slot for it, 2 its regional bit is clear.
    int flatOnlyKind(const CFGBlock* blk, size_t i, const RegionStorage& rs, VReg gv) const;
};

// The live vregs just before (block, ppIdx), read from whichever representation was
// built: `regional` when regional allocation is on (the flat rows are then empty),
// else `flat`'s rows.
template <class F>
void forEachLiveVReg(const SsaLivenessResult& flat, const RegionalLivenessResult* regional,
                     const CFGBlock* block, size_t ppIdx, F&& f) {
    if (regional) { regional->forEachLiveVRegAt(block, ppIdx, f); return; }
    flat.liveBefore(block, ppIdx).forEachSetBit([&](size_t v) { f(flat.fn->regOf(VRegId{static_cast<uint32_t>(v)})); });
}

// Is `v` live just before (block, ppIdx)? Same choice of representation.
inline bool isLiveVReg(const SsaLivenessResult& flat, const RegionalLivenessResult* regional,
                       const CFGBlock* block, size_t ppIdx, VReg v) {
    if (regional) return regional->isVRegLiveAt(block, ppIdx, v);
    return flat.liveBefore(block, ppIdx).test(v.num());
}

// The vregs live ACROSS the instruction at `idx`: live before it and still live after
// it -- what a call or clobbering instruction must leave intact.
template <class F>
void forEachLiveAcross(const SsaLivenessResult& flat, const RegionalLivenessResult* regional,
                       const CFGBlock* block, size_t idx, F&& f) {
    forEachLiveVReg(flat, regional, block, idx, [&](VReg v) {
        if (isLiveVReg(flat, regional, block, idx + 1, v)) f(v);
    });
}

// The block's live-out vregs from whichever representation was built.
template <class F>
void forEachLiveOutVReg(const SsaLivenessResult& flat, const RegionalLivenessResult* regional,
                        const CFGBlock* block, F&& f) {
    if (regional) { regional->forEachLiveOutVReg(block, f); return; }
    flat.liveOut(block).forEachSetBit([&](size_t v) { f(flat.fn->regOf(VRegId{static_cast<uint32_t>(v)})); });
}

RegionalLivenessResult buildRegionalLiveness(
    const SsaLivenessResult& flat,
    const RegionMap&         rmap,
    CFG&                     cfg);


// Native regional build: from IR + RegionMap without materialising the
// flat V×P buffer. Implemented in regional_liveness_build.cpp.
// Production consumers route through
// `SsaLivenessResult::ensureRegional(cfg, am)` (default ON via
// `regional-alloc`). The flat-derived `buildRegionalLiveness` above
// remains the audit/oracle for `regional-verify` / FLAT_BUILD bisect.
RegionalLivenessResult buildRegionalLivenessNative(
    const SsaLivenessResult& flat,
    CFG& cfg, class AnalysisManager& am, const RegionMap& rmap);
