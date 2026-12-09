#pragma once

// ============================================================================
// SSA live-range datastructure.
// ============================================================================
//
// Compresses the per-program-point liveness produced by `SsaLivenessAnalysis`
// into a per-vreg list of `(start, end)` segments. Each segment is a
// maximal contiguous run of program points where the vreg is live; a
// vreg with disjoint live regions (e.g. live in the prologue, dead, then
// live again after a reload) gets multiple segments.
//
// Two layers:
//   - segments built from liveness bits;
//   - implicit use/clobber points layered onto those segments so
//     call/IDIV/shift effects participate in interference correctly.
//
// Program-point IDs are LINEAR across the whole function. Block B
// occupies points [pp0[B], pp0[B] + instrCount(B)] where pp0 is a
// monotonically increasing per-block base. The "+1" extra slot per block
// is the block-exit point (== liveOut[B]). Program-point linearization
// follows reverse-post-order of reachable blocks, which gives
// well-defined start/end ordering for a structured CFG. See `programPoint`
// for the exact mapping.
//
// Storage:
//   - One `LiveRange` struct per VIRTUAL vreg (>= NUM_GPRS=16). Physical
//     registers are tracked in the per-point liveness (for ABI / implicit
//     uses) but NOT given live-range entries here, because the
//     interference graph and the spiller only care about virtuals.
//
// O(1) point query for "is virtual v live at
// program point pp?" via the `liveBefore`-bitvector path; O(segments)
// query via the segment list. Tests cross-check the two views.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <vector>
#include <unordered_map>


// One contiguous live region of a vreg, expressed as a half-open
// interval [start, end) in program-point space. `end` is exclusive
// because that's the natural shape for "live UP TO but not at this
// program point" (the def at end+1 has just killed the prior interval).
struct LiveSegment {
    uint32_t start;
    uint32_t end;

    bool contains(uint32_t pp) const { return pp >= start && pp < end; }
    uint32_t length() const { return end - start; }
};

// All live segments for one vreg.
struct LiveRange {
    VReg vreg;
    std::vector<LiveSegment> segments;

    bool isEmpty() const { return segments.empty(); }
    bool contains(uint32_t pp) const {
        for (const auto& seg : segments) {
            if (seg.contains(pp)) return true;
        }
        return false;
    }
    uint32_t firstStart() const {
        return segments.empty() ? UINT32_MAX : segments.front().start;
    }
    uint32_t lastEnd() const {
        return segments.empty() ? 0 : segments.back().end;
    }
};

class LiveRangesAnalysis : public Analysis<void> {
public:
    const char* name() const override { return "LiveRanges"; }

    // Depends on SsaLivenessAnalysis (which depends on Reachability).
    static std::vector<DependencyRunner> dependencies();

    void run(CFG& cfg, AnalysisManager& am) override;

    // Total number of program points in the function (== sum over reachable
    // blocks of (instrCount + 1)).
    uint32_t totalPoints() const { return totalPoints_; }

    // Linear ID for the program point AT instruction `idx` of `block`.
    // `idx` may be in [0, instrCount]; idx == instrCount yields the
    // block's exit point (whose live-set == liveOut[block]).
    uint32_t programPoint(const CFGBlock* block, size_t idx) const {
        return blockBase_[block->id] + static_cast<uint32_t>(idx);
    }

    // The live-range for a virtual register, or nullptr if v is a physreg
    // / dead / unknown. Physregs are intentionally absent.
    const LiveRange* rangeFor(VReg v) const {
        auto it = ranges_.find(v);
        return it == ranges_.end() ? nullptr : &it->second;
    }

    // All virtual-register live ranges, keyed by vreg.
    const std::unordered_map<VReg, LiveRange>& ranges() const { return ranges_; }

    // O(segments) point query — iterates segments. For O(1) queries,
    // route through `SsaLivenessAnalysis::isLive` instead.
    bool isLive(VReg v, uint32_t pp) const {
        const LiveRange* r = rangeFor(v);
        return r && r->contains(pp);
    }

private:
    uint32_t totalPoints_ = 0;
    // blockBase_[block_id] = first program-point index of that block.
    // Unreachable blocks get UINT32_MAX (to make any access a hard error).
    std::vector<uint32_t> blockBase_;
    std::unordered_map<VReg, LiveRange> ranges_;
};

