#include <transphorm/cfg/analyses/live_ranges.h>

#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>   // Function::regOf

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <cstdint>


std::vector<DependencyRunner> LiveRangesAnalysis::dependencies() {
    return {
        CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
        CFG2_ANALYSIS_DEP(SsaLivenessAnalysis),
    };
}

void LiveRangesAnalysis::run(CFG& cfg, AnalysisManager& am) {
    auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);
    const RegionalLivenessResult* regional =
        liveness ? liveness->regionalIfEnabled(cfg, am) : nullptr;

    const size_t nblocks = cfg.numBlocks();
    blockBase_.assign(nblocks, UINT32_MAX);
    ranges_.clear();

    if (!liveness || liveness->numVars == 0) {
        totalPoints_ = 0;
        return;
    }

    // ====================================================================
    // 1) Linearize program points in REVERSE post-order of reachable
    //    blocks. Each block contributes (instrCount + 1) points: one
    //    point per instruction (= "live BEFORE this instr") plus one
    //    block-exit point (= liveOut). This matches the SsaLiveness
    //    `liveBefore(block, idx)` indexing exactly.
    // ====================================================================
    std::vector<CFGBlock*> rpo = cfg.reversePostOrder();
    uint32_t nextPoint = 0;
    for (CFGBlock* B : rpo) {
        if (!B->reachable) continue;
        blockBase_[B->id] = nextPoint;
        size_t instrCount = B->irBlock->instructions.size();
        nextPoint += static_cast<uint32_t>(instrCount + 1);
    }
    totalPoints_ = nextPoint;

    // ====================================================================
    // 2) For every virtual register, walk linear program points and
    //    coalesce "live" runs into segments.
    //
    //    For each block in linearization order, we iterate its
    //    (instrCount + 1) slots and check `liveBefore(B, idx).test(v)`.
    //    A run of consecutive set bits becomes one segment; gaps split
    //    into multiple segments.
    //
    //    This is O(numVirtuals × totalPoints), which is fine for the
    //    function sizes we deal with. The interference graph
    //    walks the same data with the same shape.
    // ====================================================================

    // Discover the set of live virtuals (across all program points)
    // before building ranges, so we don't waste a per-vreg pass on dead
    // names. A vreg appears in `defsList_`/`useBeforeDefList_` of any block iff
    // it's interesting. Equivalent shortcut: scan the per-point bitvecs
    // once and union into a "ever live" set.
    BitVector everLive(liveness->numVars);
    for (CFGBlock* B : rpo) {
        if (!B->reachable) continue;
        size_t n = B->irBlock->instructions.size();
        for (size_t i = 0; i <= n; ++i)
            forEachLiveVReg(*liveness, regional, B, i,
                            [&](VReg vr) { everLive.set(vr.num()); });
    }
    // Also: any vreg that's only defined (and never live anywhere) needs
    // a SINGLE-POINT range at its def. Otherwise the spiller can't see
    // it and may mis-classify it as never-needing-a-register. Walk
    // instructions for defs and union those in too.
    for (CFGBlock* B : rpo) {
        if (!B->reachable) continue;
        for (const Instruction& instr : B->irBlock->instructions) {
            VReg def = InstrAccess::getDef(instr);
            if (x64::isVirtualReg(def) && def.num() < liveness->numVars) {
                everLive.set(def.num());
            }
        }
    }

    // Build a per-vreg segment list.
    for (size_t v = 0; v < liveness->numVars; ++v) {
        if (!everLive.test(v)) continue;
        VReg vreg = cfg.function->regOf(VRegId{static_cast<uint32_t>(v)});
        if (!x64::isVirtualReg(vreg)) continue;  // skip physregs

        LiveRange& rng = ranges_[vreg];
        rng.vreg = vreg;

        bool inRun = false;
        uint32_t runStart = 0;

        for (CFGBlock* B : rpo) {
            if (!B->reachable) continue;
            size_t n = B->irBlock->instructions.size();
            uint32_t base = blockBase_[B->id];
            for (size_t i = 0; i <= n; ++i) {
                uint32_t pp = base + static_cast<uint32_t>(i);
                bool live = isLiveVReg(*liveness, regional, B, i, vreg);
                if (live && !inRun) {
                    runStart = pp;
                    inRun = true;
                } else if (!live && inRun) {
                    rng.segments.push_back({runStart, pp});
                    inRun = false;
                }
            }
        }
        if (inRun) {
            // Run extends to the end of the linearization. Close it at
            // totalPoints_. (Should be rare on well-formed SSA — values
            // live at the function exit are the return value, kept alive
            // by the X86_RET implicit-use of RAX on the physreg side.)
            rng.segments.push_back({runStart, totalPoints_});
        }

        // Defs that are entirely dead-on-arrival still get a 1-point
        // range at their def site -- the spiller and the
        // interference graph need to "see" the def to decide where to
        // place a slot, and SSA destruction needs to know the def
        // exists. We compute this only if no segments were produced.
        if (rng.segments.empty()) {
            for (CFGBlock* B : rpo) {
                if (!B->reachable) continue;
                uint32_t base = blockBase_[B->id];
                const auto& instrs = B->irBlock->instructions;
                for (size_t i = 0; i < instrs.size(); ++i) {
                    if (InstrAccess::getDef(instrs[i]) == vreg) {
                        uint32_t pp = base + static_cast<uint32_t>(i);
                        rng.segments.push_back({pp, pp + 1});
                        break;  // single def in SSA
                    }
                }
                if (!rng.segments.empty()) break;
            }
        }

        // Keep segments sorted (they already are by construction since we
        // walk RPO, but sort defensively).
        std::sort(rng.segments.begin(), rng.segments.end(),
                  [](const LiveSegment& a, const LiveSegment& b) {
                      return a.start < b.start;
                  });
    }

    if (cfgDebugActive()) {
        for (auto& kv : ranges_) {
            CFG_DEBUG_PRINT("LiveRanges", "v%d:", static_cast<int>(kv.first.num()));
            for (const auto& seg : kv.second.segments) {
                CFG_DEBUG_PRINT("LiveRanges", " [%u,%u)", seg.start, seg.end);
            }
            CFG_DEBUG_PRINT("LiveRanges", "\n");
        }
    }
}

