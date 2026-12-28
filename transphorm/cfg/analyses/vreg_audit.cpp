#include <transphorm/cfg/analyses/vreg_audit.h>

#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/region_map.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg_debug.h>

#include <cstdio>
#include <utility>
#include <vector>


// True if the op produces a compile-time immediate value -- a candidate for
// remat-on-use. The SSE float-zero idiom (XORPS_RR with rd==rs1) is not
// included ; this sticks to obviously-cheap rematerialisations.
bool isConstDefOp(Op op) {
    return op == Op::MOV_RI;
}


// True if the op produces a compile-time address -- the second family that
// remat-on-use targets. Computed addresses (LEA with non-constant
// inputs) are excluded.
bool isAddrDefOp(Op op) {
    if (op == OpRegistry::GLOBAL_ADDR) return true;
    if (op == OpRegistry::RODATA_ADDR) return true;
    if (op == OpRegistry::FUNC_ADDR)   return true;
    return false;
}


// True if the op is a pure register-to-register move -- copy-prop candidate.
// Excludes COPY-with-flags which the regalloc treats as opaque.
bool isCopyOp(Op op) {
    return op == Op::COPY
        || op == Op::MOV_RR
        || op == Op::MOVSD_RR
        || op == Op::MOVAPS_RR;
}


// Definition site : (block, instr index, op). NO_REG -> no def recorded.
struct VRegAuditDefSite {
    CFGBlock* block = nullptr;
    int       idx   = -1;
    Op        op    = Op::NUM_OPS;
};

// Use site : (block, instr index, op). We only need the op to detect the
// "single_use_to_store" category and the block/index for the
// "single_block_short" range check.
struct VRegAuditUseSite {
    CFGBlock* block = nullptr;
    int       idx   = -1;
    Op        op    = Op::NUM_OPS;
};


void VRegAuditAggregate::add(const VRegAuditCounts& c) {
    functions++;
    totals.total               += c.total;
    totals.single_use_to_store += c.single_use_to_store;
    totals.const_def           += c.const_def;
    totals.addr_def            += c.addr_def;
    totals.single_block_short  += c.single_block_short;
    totals.copy_chain          += c.copy_chain;
    totals.other               += c.other;
    totals.total_live_bits             += c.total_live_bits;
    totals.single_use_to_store_bits    += c.single_use_to_store_bits;
    totals.const_def_bits              += c.const_def_bits;
    totals.addr_def_bits               += c.addr_def_bits;
    totals.single_block_short_bits     += c.single_block_short_bits;
    totals.copy_chain_bits             += c.copy_chain_bits;
    totals.other_bits                  += c.other_bits;
    totals.global_bitvec_work          += c.global_bitvec_work;
    totals.regional_bitvec_work        += c.regional_bitvec_work;
}


VRegAuditAggregate& vregAuditAggregate() {
    static VRegAuditAggregate agg;
    return agg;
}


// Per-vreg facts gathered by one walk over the reachable instructions.
struct VRegAuditScan {
    std::vector<VRegAuditDefSite> defSite{};
    std::vector<size_t>    useCount{};
    std::vector<VRegAuditUseSite> firstUse{};
    std::vector<VRegAuditUseSite> lastUse{};
    std::vector<CFGBlock*> regionRoot{};
};


VRegAuditScan scanVRegAudit(CFG& cfg, size_t numVars) {
    std::vector<VRegAuditDefSite> defSite(numVars);
    std::vector<size_t>   useCount(numVars, 0);
    std::vector<VRegAuditUseSite> firstUse(numVars);
    std::vector<VRegAuditUseSite> lastUse(numVars);
    // For the regional-V analysis : per-vreg accumulator of the "nearest
    // common dominator of (defBlock, all useBlocks)". We compute it
    // incrementally as we walk the IR : for each use, NCA against the
    // current accumulator. Initial nullptr means "no def or use seen".
    std::vector<CFGBlock*> regionRoot(numVars, nullptr);

    // Walk every reachable instruction once : record def, count uses,
    // remember first + last use site.
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        CFGBlock* B = blkPtr.get();
        auto& instrs = B->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const Instruction& I = instrs[i];

            // Def : first def wins ; strict SSA gives only one per vreg.
            VReg d = InstrAccess::getDef(I);
            if (x64::isVirtualReg(d) && d.num() < numVars) {
                if (defSite[d.num()].idx < 0) {
                    defSite[d.num()] = VRegAuditDefSite{B, static_cast<int>(i), I.op};
                }
                // Seed the region with the def block. Later NCA passes
                // walk it up toward use blocks.
                if (!regionRoot[d.num()]) regionRoot[d.num()] = B;
            }

            // Uses.
            VRegList uses;
            InstrAccess::getUses(I, uses);
            for (VReg u : uses) {
                if (!x64::isVirtualReg(u)) continue;
                if (u.num() >= numVars) continue;
                if (useCount[u.num()] == 0) {
                    firstUse[u.num()] = VRegAuditUseSite{B, static_cast<int>(i), I.op};
                }
                lastUse[u.num()] = VRegAuditUseSite{B, static_cast<int>(i), I.op};
                ++useCount[u.num()];
                // NCA-update : region grows toward the smallest dom-tree
                // node that dominates both the current accumulator and
                // this use's block. nullptr accumulator means "first
                // touch" so just take the use block.
                CFGBlock* prev = regionRoot[u.num()];
                if (!prev) {
                    regionRoot[u.num()] = B;
                } else if (prev != B) {
                    regionRoot[u.num()] =
                        DominanceAnalysis::nearestCommonDominator(cfg, prev, B);
                }
            }
        }
    }

    return VRegAuditScan{std::move(defSite), std::move(useCount), std::move(firstUse),
                         std::move(lastUse), std::move(regionRoot)};
}


std::vector<size_t> countVRegAuditLiveBits(CFG& cfg, AnalysisManager& am,
                                           SsaLivenessResult* liveness, size_t numVars) {
    // Per-vreg liveness footprint : count of program points where v is in
    // liveBefore. Strict-SSA single def -> one connected interval per vreg.
    // Under PHORM_REGIONAL_ALLOC=1 the flat buffer is dropped, so route
    // through the lazily-built regional storage.
    std::vector<size_t> liveBits(numVars, 0);
    const RegionalLivenessResult* regional =
        liveness ? liveness->regionalIfEnabled(cfg, am) : nullptr;
    if (liveness && liveness->numVars > 0) {
        for (auto& blkPtr : cfg.blocks) {
            if (!blkPtr->reachable || !blkPtr->irBlock) continue;
            CFGBlock* B = blkPtr.get();
            size_t n = B->irBlock->instructions.size();
            for (size_t i = 0; i <= n; ++i) {
                forEachLiveVReg(*liveness, regional, B, i, [&](VReg vr) {
                    const size_t bi = vr.num();
                    if (bi < numVars && x64::isVirtualReg(vr)) ++liveBits[bi];
                });
            }
        }
    }
    return liveBits;
}


VRegAuditCounts classifyVRegAudit(const VRegAuditScan& scan, const std::vector<size_t>& liveBits,
                                  size_t numVars) {
    const std::vector<VRegAuditDefSite>& defSite = scan.defSite;
    const std::vector<size_t>& useCount = scan.useCount;
    const std::vector<VRegAuditUseSite>& firstUse = scan.firstUse;

    auto add = [&](size_t v, size_t& cat_count, size_t& cat_bits) {
        ++cat_count;
        cat_bits += liveBits[v];
    };

    // Classify.
    VRegAuditCounts c;
    for (size_t vi = x64::kFirstVirtualReg; vi < numVars; ++vi) {   // virtual registers only
        const VRegAuditDefSite& d = defSite[vi];
        if (d.idx < 0) continue;   // never defined / pruned away
        ++c.total;
        c.total_live_bits += liveBits[vi];

        // Order matters : the categories are mutually exclusive, first
        // match wins. Mirrors the production-pipeline
        // ordering -- structural elisions take priority over value-
        // analysis ones.
        if (useCount[vi] == 1 && isMemStore(firstUse[vi].op)) {
            add(vi, c.single_use_to_store, c.single_use_to_store_bits);
            continue;
        }
        if (isConstDefOp(d.op)) {
            add(vi, c.const_def, c.const_def_bits); continue;
        }
        if (isAddrDefOp(d.op)) {
            add(vi, c.addr_def, c.addr_def_bits); continue;
        }
        if (useCount[vi] == 1
            && firstUse[vi].block == d.block
            && firstUse[vi].idx - d.idx <= 4
            && firstUse[vi].idx > d.idx) {
            add(vi, c.single_block_short, c.single_block_short_bits);
            continue;
        }
        if (isCopyOp(d.op)) {
            add(vi, c.copy_chain, c.copy_chain_bits); continue;
        }
        add(vi, c.other, c.other_bits);
    }
    return c;
}


// Fills c.global_bitvec_work / c.regional_bitvec_work; returns numPPs.
size_t computeVRegAuditRegionalWork(CFG& cfg, const VRegAuditScan& scan, size_t numVars,
                                    VRegAuditCounts& c) {
    const std::vector<VRegAuditDefSite>& defSite = scan.defSite;
    const std::vector<CFGBlock*>& regionRoot = scan.regionRoot;

    // ----- Regional-V analysis ------------------------------------------
    // global_bitvec_work    = numPPs * total_vregs
    // regional_bitvec_work  = sum over vregs of |dom-subtree(regionRoot)|
    // Per-block PP count = numInstrs + 1 (the +1 covers liveOut).
    // dom_subtree_pp[block] is computed by iterating ALL reachable
    // blocks and summing the PPs of those dominated by `block`. O(B^2)
    // ; fine for a debug probe since CFG_DEBUG gates it.
    size_t numPPs = 0;
    std::vector<size_t> blockPPs(cfg.blocks.size(), 0);
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        size_t bpp = blkPtr->irBlock->instructions.size() + 1;
        blockPPs[blkPtr->id] = bpp;
        numPPs += bpp;
    }
    std::vector<size_t> domSubtreePP(cfg.blocks.size(), 0);
    auto computeSubtreePP = [&](CFGBlock* root) -> size_t {
        if (!root) return 0;
        size_t cached = domSubtreePP[root->id];
        if (cached) return cached;
        size_t sum = 0;
        for (auto& blkPtr : cfg.blocks) {
            if (!blkPtr->reachable) continue;
            if (DominanceAnalysis::dominates(root, blkPtr.get())) {
                sum += blockPPs[blkPtr->id];
            }
        }
        domSubtreePP[root->id] = sum;
        return sum;
    };

    c.global_bitvec_work = numPPs * c.total;
    c.regional_bitvec_work = 0;
    for (size_t vi = 0; vi < numVars; ++vi) {
        if (defSite[vi].idx < 0) continue;
        CFGBlock* root = regionRoot[vi];
        c.regional_bitvec_work += computeSubtreePP(root);
    }
    return numPPs;
}


void printVRegAuditRegional(CFG& cfg, AnalysisManager& am, Function* fn, const VRegAuditCounts& c,
                            size_t numPPs) {
    double headroom = c.global_bitvec_work == 0
                    ? 0.0
                    : 100.0 * (1.0 -
                        static_cast<double>(c.regional_bitvec_work) /
                        static_cast<double>(c.global_bitvec_work));

    // RegionMap validation : build the RegionMap and confirm its
    // SESE-region accounting agrees with the probe's per-vreg
    // NCA accounting. The probe's number is the theoretical optimum ;
    // the RegionMap's number is what the structural-only allocator
    // actually achieves.
    RegionMap rmap = RegionMap::build(cfg, am, /*computeVRegUniverses=*/true);
    size_t rmapWork = rmap.totalRegionalBitvecWork();

    // Build regional liveness via `buildRegionalLivenessNative`,
    // which shares computeBlockGenKill's per-block gen/kill (flat.defsList_ /
    // useBeforeDefList_) as its front-end and propagates per-region. Compare to
    // the flat-derived `buildRegionalLiveness` AND to the flat liveness via
    // cell-by-cell countMismatches. Reports both numbers so we know which
    // path is correct.
    auto livenessPtr = am.getResult<SsaLivenessAnalysis>(cfg);
    // The flat per-PP liveness buffer is only built when regional is OFF (or
    // under PHORM_REGIONAL_VERIFY). On the regional-default path
    // computeBlockGenKill still populates flat.defsList_/useBeforeDefList_ (which the
    // regional builds below consume), but flat.liveWords is empty -- so the
    // cell-by-cell countMismatches / firstMismatchDescription cross-check has
    // nothing to compare against and would over-read an empty buffer. Gate the
    // flat cross-check on flat actually being materialised; the regional
    // structure/headroom/compression numbers below don't need it.
    const bool flatAvail = livenessPtr && !livenessPtr->liveWordsEmpty();
    // The NATIVE regional build consumes only flat.defsList_/useBeforeDefList_ (the
    // gen/kill sets computeBlockGenKill always populates) plus its own
    // propagation, so it is safe whether or not flat liveness was materialised.
    // It is the audit's structure-report source.
    RegionalLivenessResult rliveNative =
        buildRegionalLivenessNative(*livenessPtr, cfg, am, rmap);
    rliveNative.writeAllRows(cfg);   // the report below sizes every row, not the ones queried
    // The flat-DERIVED build AND the cell-by-cell countMismatches both read
    // flat.liveBefore (the per-PP buffer), which is only materialised when flat
    // liveness was actually built (regional OFF, or PHORM_REGIONAL_VERIFY). On
    // the regional-default path that buffer is empty, so calling them over-reads
    // it -> AV. Gate the whole flat-comparison; report structure from the
    // native build, and point the report at the flat-derived `rlive` only when
    // flat exists. The cross-check belongs to PHORM_REGIONAL_VERIFY anyway.
    RegionalLivenessResult rlive;  // flat-derived; only built when flatAvail
    const RegionalLivenessResult* report = &rliveNative;
    size_t mismNativeVsFlat = 0, mism = 0;
    if (flatAvail) {
        mismNativeVsFlat = rliveNative.countMismatches(*livenessPtr, cfg);
        rlive = buildRegionalLiveness(*livenessPtr, rmap, cfg);
        mism = rlive.countMismatches(*livenessPtr, cfg);
        report = &rlive;
        // Surface any divergence between the two regional paths.
        if (mismNativeVsFlat != 0) {
            std::printf("[VRegAudit]   native-vs-flat-mism : %zu (function=%s)\n",
                        mismNativeVsFlat, fn->name.c_str());
            std::string firstNative =
                rliveNative.firstMismatchDescription(*livenessPtr, cfg, &rmap);
            if (!firstNative.empty()) {
                std::printf("[VRegAudit]     native first-mismatch: %s\n",
                            firstNative.c_str());
            }
        }
    }
    double compressionRatio = report->flatLiveWordsBytes == 0
        ? 0.0
        : 100.0 * (1.0 -
            static_cast<double>(report->totalLiveWordsBytes) /
            static_cast<double>(report->flatLiveWordsBytes));

    std::printf("[VRegAudit] %s : total=%zu sus2store=%zu const=%zu addr=%zu "
                "sbshort=%zu copy=%zu other=%zu | "
                "PPs=%zu global_bv=%zu regional_bv=%zu headroom=%.1f%% "
                "rmap_regions=%zu rmap_global_v=%zu rmap_bv=%zu "
                "rmap_headroom=%.1f%% | "
                "flat_bytes=%zu reg_bytes=%zu compression=%.1f%% mism=%zu\n",
                fn->name.c_str(), c.total,
                c.single_use_to_store, c.const_def, c.addr_def,
                c.single_block_short, c.copy_chain, c.other,
                numPPs, c.global_bitvec_work, c.regional_bitvec_work,
                headroom,
                rmap.numRegions(), rmap.numGlobalVRegs(), rmapWork,
                c.global_bitvec_work == 0 ? 0.0 :
                100.0 * (1.0 - static_cast<double>(rmapWork) /
                               static_cast<double>(c.global_bitvec_work)),
                report->flatLiveWordsBytes, report->totalLiveWordsBytes,
                compressionRatio, mism);
    if (!flatAvail) {
        // Make the absence of the cross-check explicit so `mism=0` above isn't
        // misread as "verified clean". The regional-vs-flat comparison lives
        // behind PHORM_REGIONAL_VERIFY (which forces the flat build); plain
        // CFG_DEBUG runs the production regional path and does NOT pay for flat.
        std::printf("[VRegAudit]   (flat cross-check skipped: regional default, "
                    "flat liveness not built; set PHORM_REGIONAL_VERIFY=1)\n");
    } else if (mism > 0) {
        std::string first =
            rlive.firstMismatchDescription(*livenessPtr, cfg, &rmap);
        std::printf("[VRegAudit]   first-mismatch: %s\n", first.c_str());
    }
    std::fflush(stdout);
}


void runVRegAudit(CFG& cfg, AnalysisManager& am) {
    if (!cfgDebugActive()) return;   // zero cost when not auditing
    Function* fn = cfg.function;
    if (!fn) return;

    // Liveness is what V-scaled passes actually pay for. Get it now ; the
    // audit's "live_bits" weighting needs the per-program-point bitvectors.
    am.getResult<ReachabilityAnalysis>(cfg);
    auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);

    // Universe size. fn->frameMaxValueId is the largest vreg id minted by
    // IRGen + SsaConstruct so far. Some defs may not reach this audit (e.g.
    // unreachable blocks), but the iteration order below is reachable-only.
    size_t numVars = fn->vregTableSize();

    VRegAuditScan scan = scanVRegAudit(cfg, numVars);
    std::vector<size_t> liveBits = countVRegAuditLiveBits(cfg, am, liveness.get(), numVars);
    VRegAuditCounts c = classifyVRegAudit(scan, liveBits, numVars);
    size_t numPPs = computeVRegAuditRegionalWork(cfg, scan, numVars, c);
    printVRegAuditRegional(cfg, am, fn, c, numPPs);

    vregAuditAggregate().add(c);
}


void printVRegAuditSummary() {
    // Whole-compile aggregate (not per-function): print only in unfiltered CFG
    // debug mode; a function filter (cfg-debug-fn, cfg-debug-fn-exact) suppresses it to keep the
    // single-function log clean.
    if (!kCfgDebug || cfgDebugFnFiltered()) return;
    auto& agg = vregAuditAggregate();
    if (agg.functions == 0) return;
    const auto& t = agg.totals;
    if (t.total == 0) return;

    auto pct = [&](size_t n) -> double {
        return 100.0 * static_cast<double>(n) / static_cast<double>(t.total);
    };

    std::printf("[VRegAudit] === SUMMARY across %zu functions ===\n",
                agg.functions);
    std::printf("[VRegAudit]   total                 %8zu (100.00%%)\n", t.total);
    std::printf("[VRegAudit]   single_use_to_store   %8zu (%6.2f%%)\n",
                t.single_use_to_store, pct(t.single_use_to_store));
    std::printf("[VRegAudit]   const_def             %8zu (%6.2f%%)\n",
                t.const_def, pct(t.const_def));
    std::printf("[VRegAudit]   addr_def              %8zu (%6.2f%%)\n",
                t.addr_def, pct(t.addr_def));
    std::printf("[VRegAudit]   single_block_short    %8zu (%6.2f%%)\n",
                t.single_block_short, pct(t.single_block_short));
    std::printf("[VRegAudit]   copy_chain            %8zu (%6.2f%%)\n",
                t.copy_chain, pct(t.copy_chain));
    std::printf("[VRegAudit]   other                 %8zu (%6.2f%%)\n",
                t.other, pct(t.other));

    // Live-bits column : what V-scaled passes actually pay for. A vreg
    // that's alive for 1 instruction contributes 1 bit ; a vreg alive
    // for the whole function contributes thousands. The ms-savings
    // estimate below uses THIS weighting, not the raw count -- that
    // dramatically corrects the linear-V model which overstates short-
    // lived categories (single_block_short, single_use_to_store) by 5-25x.
    auto bpct = [&](size_t n) -> double {
        return t.total_live_bits == 0
             ? 0.0
             : 100.0 * static_cast<double>(n)
                     / static_cast<double>(t.total_live_bits);
    };
    std::printf("[VRegAudit] === Live-bits footprint (what V-scaled "
                "passes pay) ===\n");
    std::printf("[VRegAudit]   total                 %10zu (100.00%%)\n",
                t.total_live_bits);
    std::printf("[VRegAudit]   single_use_to_store   %10zu (%6.2f%%)\n",
                t.single_use_to_store_bits, bpct(t.single_use_to_store_bits));
    std::printf("[VRegAudit]   const_def             %10zu (%6.2f%%)\n",
                t.const_def_bits, bpct(t.const_def_bits));
    std::printf("[VRegAudit]   addr_def              %10zu (%6.2f%%)\n",
                t.addr_def_bits, bpct(t.addr_def_bits));
    std::printf("[VRegAudit]   single_block_short    %10zu (%6.2f%%)\n",
                t.single_block_short_bits, bpct(t.single_block_short_bits));
    std::printf("[VRegAudit]   copy_chain            %10zu (%6.2f%%)\n",
                t.copy_chain_bits, bpct(t.copy_chain_bits));
    std::printf("[VRegAudit]   other                 %10zu (%6.2f%%)\n",
                t.other_bits, bpct(t.other_bits));

    // Synthesised "expected CFG-ms saved on ast cold compile" column.
    // Baseline V-scaled cost from a measured breakdown : SpillColor +
    // IFG::queryBuild + Construct + RegRewrite + CssaIsolate + LiveAcrossCall +
    // PhiAlignColor + Color::Sweep ~= 226 ms of the 290 ms CFG total. Weighted-V model : a technique
    // that eliminates a category whose live-bits fraction is X saves
    // approximately X * 226 ms of V-scaled work. Honest because each
    // live-bit IS a unit of work in the bitvector liveness propagation.
    constexpr double kVScaledMsAst = 226.0;
    auto ms = [&](size_t n) -> double {
        return bpct(n) / 100.0 * kVScaledMsAst;
    };
    std::printf("[VRegAudit] === CFG ms a category's removal would save (by live-bits, of "
                "%.0f ms V-scaled work in an ast.phorm cold compile) ===\n", kVScaledMsAst);
    std::printf("[VRegAudit]   single_use_to_store   : %5.1f ms\n",
                ms(t.single_use_to_store_bits));
    std::printf("[VRegAudit]   const_def + addr_def  : %5.1f ms\n",
                ms(t.const_def_bits + t.addr_def_bits));
    std::printf("[VRegAudit]   single_block_short    : %5.1f ms\n",
                ms(t.single_block_short_bits));
    std::printf("[VRegAudit]   copy_chain            : %5.1f ms\n",
                ms(t.copy_chain_bits));

    // Regional-V upper bound : how much of the per-PP bitvec width work
    // an "auto region-based regalloc" enhancement (GCC IRA-style) could
    // save in theory. Compares today's monolithic `numPPs * numVars` cost
    // to the dom-tree-confined `Σ_v |v.region|` cost.
    double agg_headroom = t.global_bitvec_work == 0
                        ? 0.0
                        : 100.0 *
                            (1.0 -
                             static_cast<double>(t.regional_bitvec_work) /
                             static_cast<double>(t.global_bitvec_work));
    std::printf("[VRegAudit] === Regional-V upper bound (auto-region "
                "headroom) ===\n");
    std::printf("[VRegAudit]   global_bitvec_work   %12zu\n",
                t.global_bitvec_work);
    std::printf("[VRegAudit]   regional_bitvec_work %12zu\n",
                t.regional_bitvec_work);
    std::printf("[VRegAudit]   headroom%%            %12.1f%%\n",
                agg_headroom);
    std::printf("[VRegAudit]   estimated ms saved   ~%5.1f ms\n",
                agg_headroom / 100.0 * kVScaledMsAst);
    std::fflush(stdout);
}
