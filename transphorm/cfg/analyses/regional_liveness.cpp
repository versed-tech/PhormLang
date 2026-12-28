#include <transphorm/cfg/analyses/regional_liveness.h>

#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>


void RegionalLivenessResult::layoutBlockRows(
    CFG& cfg, const RegionMap& rmap)
{
    blockRegion.assign(cfg.blocks.size(), SIZE_MAX);
    blockRows.assign(cfg.blocks.size(), BlockRows{});
    rowCountByBlock.assign(cfg.blocks.size(), 0);
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        size_t rid = rmap.regionOf(blkPtr.get());
        // A reachable block the map has no region for is a block minted after the map
        // was built, by a pass that queried liveness before settling the CFG it was
        // editing. Skipping it would answer "nothing live" there -- not conservative for
        // an allocator deciding interference -- so it is the caller's bug, reported here
        // with the passes on the stack (their names are recorded under
        // PHORM_COMPILE_TIMINGS).
        if (rid >= numRegions) {
            std::string stack;
            for (const char* s : cfg_pass_timer::scopeStack()) { stack += s; stack += " > "; }
            throw std::logic_error(std::string("regional liveness: block ") + blockId(blkPtr.get()) +
                                   " of " + (cfg.function ? cfg.function->name.c_str() : "?") +
                                   " has no region -- the cached RegionMap predates it (under: " +
                                   stack + ")");
        }
        blockRegion[blkPtr->id]     = rid;
        rowCountByBlock[blkPtr->id] = rowsForBlock(blkPtr.get());
    }
}

void RegionalLivenessResult::writeAllRows(const CFG& cfg) const {
    for (auto& blkPtr : cfg.blocks)
        if (blkPtr->id < rowCountByBlock.size() && rowCountByBlock[blkPtr->id] != 0) rowsOf(blkPtr.get());
}

const CFGBlock* RegionalLivenessResult::firstStaleBlock(const CFG& cfg) const {
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        const size_t id = blkPtr->id;
        // A block this structure never laid out is not stale -- it is simply not
        // described here, and every query path already answers conservatively for
        // it (rowCountByBlock == 0). Only a block that WAS laid out and has
        // since grown is a staleness bug.
        if (id >= rowCountByBlock.size() || rowCountByBlock[id] == 0) continue;
        if (rowsForBlock(blkPtr.get()) > rowCountByBlock[id]) return blkPtr.get();
    }
    return nullptr;
}

RegionalLivenessResult buildRegionalLiveness(
    const SsaLivenessResult& flat,
    const RegionMap&         rmap,
    CFG&                     cfg)
{
    RegionalLivenessResult r;
    r.fn = cfg.function;
    // Right-sized initial slab (8 KB), matching buildRegionalLivenessNative: a
    // per-call arena, so the 64 KB default would be a 64 KB malloc/free per call. This
    // is the flat-derived validation oracle (PHORM_REGIONAL_VERIFY / vreg_audit),
    // not the production path, but sized for consistency with the native builder.
    r.arena_ = std::make_shared<BumpArena>(size_t(8192));
    BumpArena& arena = *r.arena_;

    r.numRegions = rmap.numRegions();
    r.regions.resize(r.numRegions);

    // (1) Per-region : sorted vregOfLocalId (arena-allocated).
    //     vregOfLocalId is sorted so binary search resolves
    //     `globalVReg -> localId` in O(log localNumVars).
    for (size_t rid = 0; rid < r.numRegions; ++rid) {
        RegionalLivenessResult::RegionStorage& rs = r.regions[rid];
        const auto& vregs = rmap.regionVRegs(rid);
        rs.localNumVars = vregs.size();
        rs.wordsPerRow  = (rs.localNumVars + 63) / 64;

        // vregOfLocalId : arena-allocated, sorted. The localId of vreg
        // v is the binary-search position of v in this array.
        rs.vregOfLocalId = arena.allocate_n<VReg>(rs.localNumVars);
        for (size_t i = 0; i < rs.localNumVars; ++i) {
            rs.vregOfLocalId[i] = vregs[i];
        }
        std::sort(rs.vregOfLocalId, rs.vregOfLocalId + rs.localNumVars);
    }

    // (2) Assign each block to its region and count its rows
    //     (numInstrs+1 each).
    r.layoutBlockRows(cfg, rmap);
    r.flatLiveWordsBytes = flat.liveWords_.size() * sizeof(uint64_t);

    // (3) Copy the flat bits into the regional buffers.
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        size_t rid = r.blockRegion[blkPtr->id];
        if (rid == SIZE_MAX) continue;
        RegionalLivenessResult::RegionStorage& rs = r.regions[rid];
        size_t numPPs = r.rowCountByBlock[blkPtr->id];
        const size_t numWords = numPPs * rs.wordsPerRow;
        RegionalLivenessResult::BlockRows& rows = r.blockRows[blkPtr->id];
        rows.written = true;
        rows.words = arena.allocate_n<uint64_t>(numWords);
        std::memset(rows.words, 0, numWords * sizeof(uint64_t));
        r.totalLiveWordsBytes += numWords * sizeof(uint64_t);
        for (size_t i = 0; i < numPPs; ++i) {
            BitVectorView flatRow = flat.liveBefore(blkPtr.get(), i);
            uint64_t* dst = rows.words + i * rs.wordsPerRow;
            flatRow.forEachSetBit([&](size_t gvId) {
                const VReg gv = cfg.function->regOf(VRegId{static_cast<uint32_t>(gvId)});
                if (!x64::isVirtualReg(gv)) return;
                size_t lid = rs.lookupLocalId(gv);
                if (lid == SIZE_MAX) return;
                dst[lid / 64] |= (uint64_t(1) << (lid % 64));
            });
        }
    }

    // (4) The block-level live-out sets, as the native builder keeps them.
    r.liveOutOfBlock.build(cfg.blocks.size(), [&](auto&& add) {
        for (auto& blkPtr : cfg.blocks) {
            if (!blkPtr->reachable || !blkPtr->irBlock) continue;
            flat.liveOut(blkPtr.get()).forEachSetBit([&](size_t v) {
                add(blkPtr->id, static_cast<uint32_t>(v));
            });
        }
    });

    return r;
}


template <typename F>
void RegionalLivenessResult::forEachRegionalPoint(const SsaLivenessResult& flat, const CFG& cfg,
                                                  F&& f) const {
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        size_t rid = blockRegion[blkPtr->id];
        if (rid >= numRegions) continue;
        const RegionStorage& rs = regions[rid];
        size_t numPPs = blkPtr->irBlock->instructions.size() + 1;
        for (size_t i = 0; i < numPPs; ++i) {
            if (!f(blkPtr.get(), rid, rs, i, flat.liveBefore(blkPtr.get(), i))) return;
        }
    }
}

int RegionalLivenessResult::flatOnlyKind(const CFGBlock* blk, size_t i, const RegionStorage& rs,
                                         VReg gv) const {
    if (rs.lookupLocalId(gv) == SIZE_MAX) return 1;   // regional has no slot for it
    if (!isVRegLiveAt(blk, i, gv)) return 2;           // its regional bit is clear
    return 0;
}

size_t RegionalLivenessResult::countMismatches(
    const SsaLivenessResult& flat,
    const CFG&               cfg) const
{
    size_t mismatches = 0;
    forEachRegionalPoint(flat, cfg, [&](const CFGBlock* blk, size_t, const RegionStorage& rs,
                                        size_t i, BitVectorView flatRow) {
            // For every bit set in flat, regional must also have it
            // (after global->local translation). For every bit set in
            // regional, the corresponding global bit must be set in
            // flat (after local->global translation).
            //
            // The simpler way : iterate the flat row, check each set
            // global bit has a corresponding regional bit. Then iterate
            // the regional row, check each set local bit has a
            // corresponding flat bit.
            // Skip physreg bits (0..15) -- the regional storage is for
            // virtuals only ; physregs are tracked separately (implicit
            // uses / clobbers / parameter homes).
            // BOTH DIRECTIONS GO THROUGH THE PUBLIC ACCESSORS rather than reading
            // rs.liveWords. This routine is the oracle for the entire
            // representation, so touching the dense bitmap directly would validate
            // only the dense layout -- and would silently pass a SPARSE region by
            // checking storage its accessors no longer consult.
            bool rowOk = true;
            flatRow.forEachSetBit([&](size_t gvId) {
                const VReg gv = cfg.function->regOf(VRegId{static_cast<uint32_t>(gvId)});
                if (!x64::isVirtualReg(gv)) return;
                if (flatOnlyKind(blk, i, rs, gv) != 0) rowOk = false;
            });
            if (!rowOk) ++mismatches;
            // Reverse direction : iterate regional, check flat.
            bool revOk = true;
            forEachLiveVRegAt(blk, i, [&](VReg gv) {
                if (revOk && !flatRow.test(gv.num())) revOk = false;
            });
            if (!revOk) ++mismatches;
            return true;
        });
    return mismatches;
}


std::string RegionalLivenessResult::firstMismatchDescription(
    const SsaLivenessResult& flat,
    const CFG&               cfg,
    const RegionMap*         rmap) const
{
    std::string description;
    forEachRegionalPoint(flat, cfg, [&](const CFGBlock* blk, size_t rid, const RegionStorage& rs,
                                        size_t i, BitVectorView flatRow) {
            VReg missing = NO_REG;
            int   direction = 0;   // 1: flat says alive, regional missing slot; 2: bit not set
            // Through the accessor, for the same reason countMismatches does: this
            // must describe whichever representation the region actually uses.
            flatRow.forEachSetBit([&](size_t gvId) {
                if (missing != NO_REG) return;
                VReg gv = cfg.function->regOf(VRegId{static_cast<uint32_t>(gvId)});
                if (!x64::isVirtualReg(gv)) return;
                if (int kind = flatOnlyKind(blk, i, rs, gv)) {
                    missing = gv;
                    direction = kind;
                }
            });
            if (missing == NO_REG) return true;
            std::ostringstream s;
            s << blockId(blk) << "[" << i << "] vreg "
              << static_cast<int>(missing.num())
              << " : flat=1, regional="
              << (direction == 1 ? "no-slot" : "0")
              << " (region " << rid
              << ", localNumVars=" << rs.localNumVars << ")";
            if (rmap) {
                CFGBlock* nca = rmap->ncaOf(missing);
                if (nca) {
                    size_t ncaRid = rmap->regionOf(nca);
                    s << " ; ncaOf=" << blockId(nca)
                      << " (region " << ncaRid << ")";
                } else {
                    s << " ; ncaOf=<null> (vreg was not seen as def/use by RegionMap's IR walk)";
                }
            }
            description = s.str();
            return false;
        });
    return description;
}


// Lazy build hook (the production consumer entry).
// Returns nullptr if regional-alloc is off or the build failed; cached
// after first call. Thread-safety: not safe; runs in single-thread
// per-function context like the rest of the analysis cache.
const RegionalLivenessResult* SsaLivenessResult::regionalIfEnabled(
    CFG& cfg, AnalysisManager& am) const
{
    return regionalAllocEnabled() ? ensureRegional(cfg, am) : nullptr;
}

void keepRowsForEdit(CFG& cfg, AnalysisManager& am, const CFGBlock* block) {
    if (!am.isCached<SsaLivenessAnalysis>()) return;
    const auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return;
    if (const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am)) regional->rowsOf(block);
}

const RegionalLivenessResult* SsaLivenessResult::ensureRegional(
    CFG& cfg, AnalysisManager& am) const
{
    // PHORM_REGIONAL_NO_CONSUMER=1 : pretend regional doesn't exist for
    // consumers (returns null). The regional storage is NOT built. Used
    // to bisect : does a failure persist when every consumer falls back
    // to flat ? If yes, the bug is somewhere else ; if no, the bug is
    // in the consumers' regional path.
    static const bool suppressConsumer =
        kRegionalNoConsumer.asBool();
    if (suppressConsumer) return nullptr;
    if (regional_) return regional_.get();
    if (!regionalAllocEnabled()) return nullptr;
    // RegionMap is CFG-structural ; fetch the AnalysisManager-cached copy so
    // it is built once per CFG shape, NOT rebuilt on every liveness rebuild
    // (hundreds of RegionMap::builds per function would dominate regional cost).
    std::shared_ptr<RegionMap> rmapPtr = am.getResult<RegionMapAnalysis>(cfg);
    const RegionMap& rmap = *rmapPtr;
    // Use the NATIVE region-aware dataflow that builds regional
    // liveness directly from IR (no flat input). The flat-derived
    // `buildRegionalLiveness(this, ...)` path stays in tree as the
    // cell-by-cell validation oracle used by vreg_audit ; consumers
    // that route through the lazy hook get the native build.
    //
    // PHORM_REGIONAL_FLAT_BUILD=1 routes consumers through the
    // flat-derived build instead. Used to bisect : if a failure stops
    // with FLAT_BUILD=1, the native build is producing wrong data
    // for the cfg state seen by consumers (vs the post-SSA / post-
    // mutation state the audit sees).
    static const bool flatBuild =
        kRegionalFlatBuild.asBool();
    if (flatBuild && liveWords_.size() > 0) {
        // The flat-derived audit/bisection build reads rmap.regionVRegs, which
        // the cached RegionMapAnalysis does not compute (gated off for the
        // production native path). Build a fresh universe-bearing RegionMap
        // just for this rare PHORM_REGIONAL_FLAT_BUILD path.
        RegionMap auditRmap = RegionMap::build(cfg, am, /*computeVRegUniverses=*/true);
        regional_ = std::make_shared<RegionalLivenessResult>(
            buildRegionalLiveness(*this, auditRmap, cfg));
    } else {
        regional_ = std::make_shared<RegionalLivenessResult>(
            buildRegionalLivenessNative(*this, cfg, am, rmap));
    }
    static const bool rlTrace = kMssaTrace.asBool();
    if (rlTrace) {
        fprintf(stderr, "[RLIVE] %-30s numVars=%zu blocks=%zu under=%s\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                numVars, cfg.blocks.size(), cfg_pass_timer::currentScope());
    }
    return regional_.get();
}
