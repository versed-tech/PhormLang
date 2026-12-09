#include <transphorm/cfg/analyses/next_use_distance.h>

#include <inphorm/operand_constraints.h>
#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <queue>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <stdexcept>


std::vector<DependencyRunner> NextUseDistanceAnalysis::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

inline uint32_t saturatingAdd(uint32_t a, uint32_t b) {
    using Self = NextUseDistanceAnalysis;
    if (a >= Self::INF || b >= Self::INF) return Self::INF;
    uint32_t s = a + b;
    return (s < a) ? Self::INF : std::min(s, Self::INF);
}

inline uint32_t minDist(uint32_t a, uint32_t b) {
    return (a < b) ? a : b;
}

// The local id of a USE in block B's region. A physreg is outside every universe by
// design (SIZE_MAX: not tracked). A VIRTUAL use is live at that point, so liveness put it
// in the universe; a miss means the IR changed under the liveness this build reads -- the
// half-rewritten-sweep bug, which dropping the use here hid as "never used again".
size_t useLocalId(const RegionalLivenessResult::RegionStorage& rs, VReg u,
                  const CFG& cfg, const CFGBlock* B, const Instruction& instr) {
    const size_t lid = rs.lookupLocalId(u);
    if (lid == SIZE_MAX && x64::isVirtualReg(u))
        throw std::runtime_error(
            std::string("next-use: v") + std::to_string(static_cast<int>(u.num())) + " used at `" +
            renderInstr(instr) + "` in " + blockId(B) + " of " +
            (cfg.function ? cfg.function->name.c_str() : "?") +
            " is not in its region's universe -- the IR changed after liveness was built");
    return lid;
}

// f(lid) for each use of `instr` in `B` with a column in region storage `rs`. A physreg use
// has none (physregs are outside every region universe and Belady only queries virtuals);
// a virtual one without one is the error useLocalId throws.
template <typename F>
void forEachLocalUse(const RegionalLivenessResult::RegionStorage& rs, const Instruction& instr,
                     const CFG& cfg, const CFGBlock* B, F&& f) {
    VRegList uses;
    InstrAccess::getUses(instr, uses);
    for (VReg u : uses) {
        if (u == NO_REG) continue;
        const size_t lid = useLocalId(rs, u, cfg, B, instr);
        if (lid != SIZE_MAX) f(lid);
    }
}

// PHORM_NUD_STORAGE, parsed once. `Dense` selects the row-array family -- the
// per-region-width build when regional liveness is available, the whole-function
// one otherwise; both store a DENSE row per program point, which is what the name
// names and what the other two modes do differently.
//
// An unrecognized value THROWS rather than falling back to dense: a typo'd mode
// in an A/B silently measures the baseline twice and reports it as the
// experiment's result, which is worse than getting no measurement at all.
enum class NudStorage { Dense, Sparse, Uselist };

NudStorage nudStorage() {
    static const NudStorage mode = [] {
        const std::string& s = kNudStorage.asStr();
        if (s == "dense")   return NudStorage::Dense;
        if (s == "sparse")  return NudStorage::Sparse;
        if (s == "uselist") return NudStorage::Uselist;
        throw std::runtime_error(
            "PHORM_NUD_STORAGE / --flag nud-storage: unknown value '" + s +
            "' (expected dense, sparse or uselist)");
    }();
    return mode;
}

// Look up a local id in a finite-only, lid-ascending boundary vector. Absent
// means INF, and that absence IS the compression -- so the fixpoint, the
// uselist query and the row materializer all read it through here rather than
// each re-deriving the convention.
uint32_t boundaryDist(
        const std::vector<std::pair<uint32_t, uint32_t>>& bv, size_t lid) {
    const uint32_t key = static_cast<uint32_t>(lid);
    auto it = std::lower_bound(bv.begin(), bv.end(), key,
        [](const std::pair<uint32_t, uint32_t>& e, uint32_t k) {
            return e.first < k;
        });
    if (it == bv.end() || it->first != key) return NextUseDistanceAnalysis::INF;
    return it->second;
}

// View into one program-point slice of a block's data.
struct PointView {
    uint32_t* base;
    size_t numVars;

    uint32_t& at(size_t v) { return base[v]; }
    uint32_t  at(size_t v) const { return base[v]; }

    void reset(size_t n) {
        for (size_t v = 0; v < n; ++v) base[v] = NextUseDistanceAnalysis::INF;
    }
    void copyFrom(const PointView& other, size_t n) {
        for (size_t v = 0; v < n; ++v) base[v] = other.at(v);
    }
};

uint32_t NextUseDistanceAnalysis::nextUse(const CFGBlock* block,
                                          size_t idx, VReg vreg) const {
    if (vreg == NO_REG || numVars_ == 0 || !block) return INF;
    const size_t bid = block->id;
    if (bid >= blockWidth_.size()) return INF;
    const size_t w = blockWidth_[bid];
    if (w == 0) return INF;   // unreachable, or a region-unassigned block

    // Column index `lid`: region-local id (regional) or the global vreg (dense).
    size_t lid;
    if (regional_) {
        const size_t rid = regional_->blockRegion[bid];
        if (rid >= regional_->numRegions) return INF;
        lid = regional_->regions[rid].lookupLocalId(vreg);
        if (lid == SIZE_MAX) return INF;   // not in region universe => dead here
    } else {
        lid = vreg.num();
        if (lid >= w) return INF;
    }

    switch (mode_) {
        case Mode::Uselist:
            return nextUseUselist(bid, idx, lid,
                                  block->irBlock->instructions.size());
        case Mode::Sparse:
            return nextUseSparse(bid, idx, lid);
        case Mode::Dense:
        case Mode::Regional:
            break;   // the row-array path, below
    }

    const auto& bv = data_[bid];
    if (bv.empty()) return INF;
    const size_t off = idx * w + lid;
    if (off >= bv.size()) return INF;
    return bv[off];
}

// ------------------------------------------------------------------------
// Uselist query: no per-point storage at all. The first touch of `lid` at or
// after `idx` decides the answer (see BlockTouches); with no touch left in the
// block the distance falls through the exit boundary.
// ------------------------------------------------------------------------
uint32_t NextUseDistanceAnalysis::nextUseUselist(size_t bid, size_t idx,
                                                 size_t lid, size_t n) const {
    if (idx > n) return INF;
    const BlockTouches& t = touches_[bid];
    auto lit = std::lower_bound(t.lids.begin(), t.lids.end(),
                                static_cast<uint32_t>(lid));
    if (lit != t.lids.end() && *lit == static_cast<uint32_t>(lid)) {
        const size_t p = static_cast<size_t>(lit - t.lids.begin());
        const uint32_t lo = t.start[p], hi = t.start[p + 1];
        auto fit = std::lower_bound(t.idx.begin() + lo, t.idx.begin() + hi,
                                    static_cast<uint32_t>(idx));
        if (fit != t.idx.begin() + hi) {
            const size_t k = static_cast<size_t>(fit - t.idx.begin());
            if (t.isDef[k]) return INF;   // not born yet at `idx`
            return *fit - static_cast<uint32_t>(idx);
        }
    }
    return saturatingAdd(boundaryDist(outDist_[bid], lid),
                         static_cast<uint32_t>(n - idx));
}

// ------------------------------------------------------------------------
// Sparse query: the point's row holds only its finite (live) columns, ascending.
// ------------------------------------------------------------------------
uint32_t NextUseDistanceAnalysis::nextUseSparse(size_t bid, size_t idx,
                                                size_t lid) const {
    const auto& rs = spRowStart_[bid];
    if (idx + 1 >= rs.size()) return INF;
    const auto& cols = spCol_[bid];
    const uint32_t lo = rs[idx], hi = rs[idx + 1];
    auto it = std::lower_bound(cols.begin() + lo, cols.begin() + hi,
                               static_cast<uint32_t>(lid));
    if (it == cols.begin() + hi || *it != static_cast<uint32_t>(lid)) return INF;
    return spDist_[bid][static_cast<size_t>(it - cols.begin())];
}

void NextUseDistanceAnalysis::run(CFG& cfg, AnalysisManager& am) {
    numVars_ = computeMaxVReg(cfg);
    const size_t nblocks = cfg.numBlocks();
    data_.assign(nblocks, std::vector<uint32_t>{});
    blockWidth_.assign(nblocks, 0);
    touches_.assign(nblocks, BlockTouches{});
    inDist_.assign(nblocks, BoundaryVec{});
    outDist_.assign(nblocks, BoundaryVec{});
    spRowStart_.assign(nblocks, std::vector<uint32_t>{});
    spCol_.assign(nblocks, std::vector<uint32_t>{});
    spDist_.assign(nblocks, std::vector<uint32_t>{});
    regional_ = nullptr;
    mode_ = Mode::Dense;
    if (numVars_ == 0) return;

    // Regional (production) build: per-region local-id-compressed columns,
    // exactly like RegionalLivenessResult -- collapses the dense O(P*maxVReg)
    // array (918 MB / 369 ms on ast _read_node's 13.5k vregs) to O(P*localVars).
    // Distances are IDENTICAL to the dense build (a vreg absent from a region's
    // universe is dead there == INF); only the storage is compressed. Falls back
    // to the dense whole-function build when regional liveness is unavailable.
    const RegionalLivenessResult* regional = nullptr;
    if (!forceDense && regionalAllocEnabled()) {
        if (auto live = am.getResult<SsaLivenessAnalysis>(cfg))
            regional = live->ensureRegional(cfg, am);
    }

    // The two storage experiments ride the REGIONAL path only. They inherit its
    // virtuals-only column model (physreg implicit-uses are untracked there, and
    // Belady never queries a physreg), which is also what lets them share the
    // regional cross-check verbatim. With no regional liveness the dense build
    // stays the sole path -- it owns the physreg modeling a forceDense test asks
    // for, and it is the oracle the others are checked against.
    if (regional) {
        regional_ = regional;
        switch (nudStorage()) {
            case NudStorage::Uselist:
                mode_ = Mode::Uselist;
                buildTouchCore(cfg, *regional, false);
                break;
            case NudStorage::Sparse:
                mode_ = Mode::Sparse;
                buildTouchCore(cfg, *regional, true);
                break;
            case NudStorage::Dense:
                mode_ = Mode::Regional;
                buildRegional(cfg, *regional);
                break;
        }
    } else {
        buildDense(cfg);
    }

    // DIAG (PHORM_NUD_TRACE): report the ACTUAL region-local storage (sum of
    // per-block rows after the build) against the dense-equivalent P*maxVReg,
    // so the regional collapse is visible directly rather than inferred from
    // the compile-time drop. On ast _read_node: ~6.7 MB vs 918 MB (~137x).
    if (kNudTrace) {
        size_t points = 0, actual = 0;
        for (auto& blkPtr : cfg.blocks)
            if (blkPtr->reachable)
                points += blkPtr->irBlock->instructions.size() + 1;
        // Count every array the chosen mode actually holds, in 4-byte words, so
        // the comparison between modes is of real footprint and not of one mode's
        // headline array against another's.
        for (const auto& bd : data_) actual += bd.size();
        for (size_t b = 0; b < nblocks; ++b) {
            actual += spRowStart_[b].size() + spCol_[b].size() + spDist_[b].size();
            const BlockTouches& t = touches_[b];
            actual += t.lids.size() + t.start.size() + t.idx.size()
                    + (t.isDef.size() + 3) / 4;
            actual += 2 * (inDist_[b].size() + outDist_[b].size());
        }
        const size_t dense = points * numVars_;
        const char* modeName = "dense";
        switch (mode_) {
            case Mode::Dense:    modeName = "dense";    break;
            case Mode::Regional: modeName = "REGIONAL"; break;
            case Mode::Sparse:   modeName = "SPARSE";   break;
            case Mode::Uselist:  modeName = "USELIST";  break;
        }
        static std::unordered_map<std::string, int> s_calls;
        const std::string fn = cfg.function ? cfg.function->name.c_str() : "?";
        const int callN = ++s_calls[fn];
        fprintf(stderr,
            "[NUD] %s call#%d: %s maxVReg=%zu blocks=%zu points=%zu "
            "storage=%zu (%.2f MB) vs dense %zu (%.1f MB) => %.1fx smaller\n",
            fn.c_str(), callN, modeName,
            numVars_, nblocks, points,
            actual, actual * 4.0 / 1e6,
            dense, dense * 4.0 / 1e6,
            actual ? (double)dense / (double)actual : 1.0);
    }
}

void NextUseDistanceAnalysis::buildDense(CFG& cfg) {
    const size_t nblocks = cfg.numBlocks();

    // ====================================================================
    // 1) Allocate per-block data. data_[B] has (instrCount+1) * numVars
    //    slots, all initialized to INF. data_[B][idx*numVars + v] = dist.
    // ====================================================================
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable) continue;
        size_t n = blkPtr->irBlock->instructions.size();
        data_[blkPtr->id].assign((n + 1) * numVars_, INF);
        blockWidth_[blkPtr->id] = numVars_;
    }

    // ====================================================================
    // 2) Helper: compute nextUseOut for block B, given the current
    //    nextUseIn arrays for every successor.
    //
    //    For non-PHI uses in successors:
    //       nextUseOut[B][v] = min over S of (nextUseIn[S][v] + 1)
    //
    //    For PHI inputs from B (each phi p in S has p.input(B) = v_pred):
    //       nextUseOut[B][v_pred] = 0  (the phi-input is "used" at B's exit)
    //
    //    Implementation: build nextUseOut into a scratch buffer at the
    //    last program point of B (offset n * numVars), then run the
    //    backward instr walk to fill the rest.
    // ====================================================================

    // Working out-buffer. We always recompute it from successors' current
    // nextUseIn — no separate persisted nextUseIn[] storage; instead we
    // read from data_[B][0..numVars-1] (= nextUseAt[B][0]).
    auto readNextUseIn = [&](const CFGBlock* S) -> const uint32_t* {
        if (data_[S->id].empty()) return nullptr;
        return data_[S->id].data();  // offset 0 = nextUseAt[S][0]
    };

    auto computeNextUseOut = [&](CFGBlock* B, uint32_t* out) {
        std::fill(out, out + numVars_, INF);
        for (CFGBlock* S : B->successors) {
            if (!S->reachable) continue;
            const uint32_t* sIn = readNextUseIn(S);
            if (sIn) {
                for (size_t v = 0; v < numVars_; ++v) {
                    uint32_t cand = saturatingAdd(sIn[v], 1);
                    out[v] = minDist(out[v], cand);
                }
            }
            // Phi inputs from B: distance 0 (used at B's exit conceptually).
            // Find B's index in S's predecessors.
            size_t predIdx = 0;
            bool found = false;
            for (size_t pi = 0; pi < S->predecessors.size(); ++pi) {
                if (S->predecessors[pi] == B) {
                    predIdx = pi;
                    found = true;
                    break;
                }
            }
            if (found) {
                for (const Instruction& instr : S->irBlock->instructions) {
                    if (instr.op != OpRegistry::PHI) break;  // phis at head only
                    if (predIdx < instr.callArgs.size()) {
                        VReg input = instr.callArgs[predIdx];
                        if (input != NO_REG &&
                            input.num() < numVars_) {
                            out[input.num()] = 0;
                        }
                    }
                }
            }
            // Phi-defs in S: NOT a use, so don't propagate them as 0
            // here. They appear via nextUseIn[S] only at points after the
            // phi within S.
        }
    };

    auto stepBackward = [&](const Instruction& instr,
                            const uint32_t* afterPoint, uint32_t* beforePoint) {
        // beforePoint[v] = afterPoint[v] + 1 by default
        for (size_t v = 0; v < numVars_; ++v) {
            beforePoint[v] = saturatingAdd(afterPoint[v], 1);
        }
        // Then USE-DEF semantics:
        //   - Each use of `v` makes nextUse[before][v] = 0.
        //   - The def of `v` makes nextUse[before][v] = INF (the value
        //     doesn't exist before the def, so any "next use" is moot).
        //   - PHI: only def matters; phi inputs are accounted for via the
        //     predecessor's nextUseOut, not as block-local uses.
        if (instr.op == OpRegistry::PHI) {
            VReg def = InstrAccess::getDef(instr);
            if (def != NO_REG && def.num() < numVars_) {
                beforePoint[def.num()] = INF;
            }
            return;
        }
        // Implicit uses (X86_RET / LEAVE_FRAME read RAX) — those are
        // "uses" for liveness, but for next-use distance they happen
        // at THIS instruction. Reflect them as distance 0.
        inphorm::implicitUses(instr.core()).onlyFile(RegCls::Gpr).forEach([&](VReg r) {
            if (r.num() < numVars_) beforePoint[r.num()] = 0;
        });
        // Implicit clobbers: the value held in the clobbered physreg
        // pre-instruction is gone after, but it's still "used" before.
        // For NEXT-use distance, a clobber doesn't make a value used; it
        // just terminates its live-range. We model it as INF for the
        // beforePoint (the value won't survive forward, so any prior
        // claim of "next use is far" is wrong; really the value is dead
        // here). However for Belady purposes we don't spill physregs, so
        // this branch is mostly cosmetic.
        inphorm::implicitDefs(instr.core()).onlyFile(RegCls::Gpr).forEach([&](VReg r) {
            if (r.num() < numVars_) beforePoint[r.num()] = INF;
        });
        // Explicit uses
        VRegList uses;
        InstrAccess::getUses(instr, uses);
        for (VReg u : uses) {
            if (u != NO_REG && u.num() < numVars_) {
                beforePoint[u.num()] = 0;
            }
        }
        // Explicit def — born here.
        VReg def = InstrAccess::getDef(instr);
        if (def != NO_REG && def.num() < numVars_) {
            beforePoint[def.num()] = INF;
        }
    };

    // ====================================================================
    // 3) Worklist. Reverse-RPO seeding for fast convergence on backward
    //    analyses. For each block: compute nextUseOut from successors,
    //    walk backward to fill data_[B][0..(n+1)*numVars-1]. Track
    //    whether nextUseIn[B] (= data_[B][0..numVars-1]) changed; if so,
    //    add predecessors.
    // ====================================================================
    std::vector<CFGBlock*> rpo = cfg.reversePostOrder();

    std::vector<bool> inWL(nblocks, false);
    std::queue<CFGBlock*> wl;
    for (auto it = rpo.rbegin(); it != rpo.rend(); ++it) {
        if ((*it)->reachable) {
            wl.push(*it);
            inWL[(*it)->id] = true;
        }
    }

    std::vector<uint32_t> outBuf(numVars_, INF);
    std::vector<uint32_t> prevIn(numVars_, INF);

    while (!wl.empty()) {
        CFGBlock* B = wl.front();
        wl.pop();
        inWL[B->id] = false;

        size_t n = B->irBlock->instructions.size();
        std::vector<uint32_t>& blockData = data_[B->id];

        // Snapshot current nextUseIn[B] for change detection.
        for (size_t v = 0; v < numVars_; ++v) {
            prevIn[v] = blockData[v];
        }

        // Compute nextUseOut[B] into outBuf.
        computeNextUseOut(B, outBuf.data());

        // Write outBuf at point [n] (block exit).
        uint32_t* exitPoint = blockData.data() + n * numVars_;
        std::copy(outBuf.begin(), outBuf.end(), exitPoint);

        // Walk instructions backward, filling [n-1], [n-2], ..., [0].
        for (size_t i = n; i-- > 0; ) {
            const Instruction& instr = B->irBlock->instructions[i];
            uint32_t* afterPoint = blockData.data() + (i + 1) * numVars_;
            uint32_t* beforePoint = blockData.data() + i * numVars_;
            stepBackward(instr, afterPoint, beforePoint);
        }

        // Did nextUseIn[B] change? If yes, dirty predecessors.
        bool changed = false;
        for (size_t v = 0; v < numVars_; ++v) {
            if (blockData[v] != prevIn[v]) { changed = true; break; }
        }

        if (changed) {
            for (CFGBlock* P : B->predecessors) {
                if (P->reachable && !inWL[P->id]) {
                    wl.push(P);
                    inWL[P->id] = true;
                }
            }
        }
    }
}

// Backward FIFO worklist, seeded in post-order. `transfer(B)` returns whether
// B's in-fact changed, which requeues its predecessors. A correct backward
// dataflow converges in O(loop-depth * nblocks) visits, so the cap can only be
// hit by a genuine non-convergence bug; it throws naming the function and the
// `phase` rather than hanging silently.
template <typename Transfer>
static void solveBackwardCapped(const CFG& cfg, const char* phase, size_t maxW,
                                Transfer&& transfer) {
    const size_t nblocks = cfg.numBlocks();
    std::vector<CFGBlock*> rpo = cfg.reversePostOrder();
    std::vector<bool> inWL(nblocks, false);
    std::queue<CFGBlock*> wl;
    for (auto it = rpo.rbegin(); it != rpo.rend(); ++it)
        if ((*it)->reachable) { wl.push(*it); inWL[(*it)->id] = true; }
    size_t visits = 0;
    const size_t visitCap = 200 * nblocks + 4000;
    while (!wl.empty()) {
        if (++visits > visitCap)
            throw std::runtime_error(
                std::string("NextUse ") + phase + " non-convergence: " +
                (cfg.function ? cfg.function->name.c_str() : "?") + " (" +
                std::to_string(nblocks) + " blocks, " + std::to_string(visits) +
                " visits, maxW=" + std::to_string(maxW) + ")");
        CFGBlock* B = wl.front(); wl.pop();
        inWL[B->id] = false;
        if (!transfer(B)) continue;
        for (CFGBlock* P : B->predecessors)
            if (P->reachable && !inWL[P->id]) { wl.push(P); inWL[P->id] = true; }
    }
}

// ========================================================================
// Regional build: identical DISTANCES to buildDense, but each block's rows
// are width = its region's local universe (~100) instead of the global
// maxVReg (~13.5k). Columns are region-LOCAL ids; cross-region edges
// translate vreg -> local id via lookupLocalId at the boundary.
// ========================================================================
void NextUseDistanceAnalysis::buildRegional(CFG& cfg,
                                            const RegionalLivenessResult& reg) {
    const size_t nblocks = cfg.numBlocks();

    // Per-block region id; allocate per-block rows at region-local width.
    std::vector<size_t> blockRid(nblocks, SIZE_MAX);
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable) continue;
        const size_t bid = blkPtr->id;
        const size_t rid = (bid < reg.blockRegion.size()) ? reg.blockRegion[bid]
                                                          : SIZE_MAX;
        if (rid >= reg.numRegions) continue;   // unassigned -> stays width 0/INF
        const size_t W = reg.regions[rid].localNumVars;
        blockRid[bid] = rid;
        blockWidth_[bid] = W;
        const size_t n = blkPtr->irBlock->instructions.size();
        data_[bid].assign((n + 1) * W, INF);
    }

    auto lidOf = [&](size_t rid, VReg v) -> size_t {
        return reg.regions[rid].lookupLocalId(v);
    };

    auto computeNextUseOut = [&](CFGBlock* B, size_t rid_B, uint32_t* out,
                                 size_t W_B) {
        std::fill(out, out + W_B, INF);
        for (CFGBlock* S : B->successors) {
            if (!S->reachable) continue;
            const size_t bidS = S->id;
            const size_t rid_S = blockRid[bidS];
            const std::vector<uint32_t>& sData = data_[bidS];
            if (rid_S != SIZE_MAX && !sData.empty()) {
                const size_t W_S = blockWidth_[bidS];
                const uint32_t* sIn = sData.data();        // nextUseIn[S] = row 0
                if (rid_S == rid_B) {
                    for (size_t lid = 0; lid < W_S; ++lid)
                        out[lid] = minDist(out[lid], saturatingAdd(sIn[lid], 1));
                } else {
                    // Cross-region: translate each finite live-in of S to B's id.
                    const VReg* vS = reg.regions[rid_S].vregOfLocalId;
                    for (size_t lidS = 0; lidS < W_S; ++lidS) {
                        if (sIn[lidS] >= INF) continue;
                        const size_t lidB = lidOf(rid_B, vS[lidS]);
                        if (lidB == SIZE_MAX) continue;
                        out[lidB] = minDist(out[lidB], saturatingAdd(sIn[lidS], 1));
                    }
                }
            }
            // Phi inputs from B: distance 0 at B's exit.
            size_t predIdx = 0; bool found = false;
            for (size_t pi = 0; pi < S->predecessors.size(); ++pi)
                if (S->predecessors[pi] == B) { predIdx = pi; found = true; break; }
            if (found) {
                for (const Instruction& instr : S->irBlock->instructions) {
                    if (instr.op != OpRegistry::PHI) break;
                    if (predIdx < instr.callArgs.size()) {
                        VReg input = instr.callArgs[predIdx];
                        if (input != NO_REG) {
                            const size_t lidB =
                                useLocalId(reg.regions[rid_B], input, cfg, B, instr);
                            if (lidB != SIZE_MAX) out[lidB] = 0;
                        }
                    }
                }
            }
        }
    };

    auto stepBackward = [&](const CFGBlock* curBlock, size_t rid_B, const Instruction& instr,
                            const uint32_t* after, uint32_t* before, size_t W_B) {
        for (size_t lid = 0; lid < W_B; ++lid)
            before[lid] = saturatingAdd(after[lid], 1);
        if (instr.op == OpRegistry::PHI) {
            VReg def = InstrAccess::getDef(instr);
            if (def != NO_REG) {
                const size_t lid = lidOf(rid_B, def);
                if (lid != SIZE_MAX) before[lid] = INF;
            }
            return;
        }
        // Physreg implicit uses/clobbers are intentionally NOT tracked: physregs
        // aren't in any region universe (regional storage is virtuals-only) and
        // Belady only queries virtuals. Virtual columns are unaffected.
        forEachLocalUse(reg.regions[rid_B], instr, cfg, curBlock,
                        [&](size_t lid) { before[lid] = 0; });
        VReg def = InstrAccess::getDef(instr);
        if (def != NO_REG) {
            const size_t lid = lidOf(rid_B, def);
            if (lid != SIZE_MAX) before[lid] = INF;
        }
    };

    size_t maxW = 1;
    for (size_t b = 0; b < nblocks; ++b)
        if (blockWidth_[b] > maxW) maxW = blockWidth_[b];
    std::vector<uint32_t> outBuf(maxW, INF), prevIn(maxW, INF);

    solveBackwardCapped(cfg, "regional", maxW, [&](CFGBlock* B) {
        const size_t bid = B->id;
        const size_t rid_B = blockRid[bid];
        if (rid_B == SIZE_MAX || data_[bid].empty()) return false;
        const size_t W_B = blockWidth_[bid];
        const size_t n = B->irBlock->instructions.size();
        std::vector<uint32_t>& bd = data_[bid];

        for (size_t lid = 0; lid < W_B; ++lid) prevIn[lid] = bd[lid];

        computeNextUseOut(B, rid_B, outBuf.data(), W_B);
        std::copy(outBuf.begin(), outBuf.begin() + W_B, bd.data() + n * W_B);

        for (size_t i = n; i-- > 0; )
            stepBackward(B, rid_B, B->irBlock->instructions[i],
                         bd.data() + (i + 1) * W_B, bd.data() + i * W_B, W_B);

        for (size_t lid = 0; lid < W_B; ++lid)
            if (bd[lid] != prevIn[lid]) return true;
        return false;
    });

    crossCheckAgainstDense(cfg, "regional");
}

// ========================================================================
// --flag nud-xcheck: validate that the built distances are IDENTICAL to the dense
// build for EVERY (block, pp, global vreg) -- catches local-id translation
// bugs AND the universe-completeness assumption (a finite dense distance must
// always be reproduced). O(P*maxVReg) in time AND memory, which is why it has its
// own flag: gated on PHORM_CFG_DEBUG it would build a 19 GB array on a 7,700-block
// function.
//
// Shared by every non-dense build because the invariant is the same one for all
// of them: the storage changes and the distances do not. A per-mode copy of this
// is exactly the drift that would let a new representation quietly answer a
// different question than the one Belady was tuned against.
// ========================================================================
void NextUseDistanceAnalysis::crossCheckAgainstDense(CFG& cfg,
                                                     const char* modeName) {
    static const bool crossCheck = kNudCrossCheck.asBool();
    if (!crossCheck) return;
    const size_t nblocks = cfg.numBlocks();
    NextUseDistanceAnalysis dense;
    dense.numVars_ = numVars_;
    dense.data_.assign(nblocks, std::vector<uint32_t>{});
    dense.blockWidth_.assign(nblocks, 0);
    dense.buildDense(cfg);
    const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
    size_t mism = 0;
    for (auto& blkPtr : cfg.blocks) {
        CFGBlock* B = blkPtr.get();
        if (!B->reachable) continue;
        const size_t pts = B->irBlock->instructions.size() + 1;
        for (size_t i = 0; i < pts; ++i)
            for (size_t v = 0; v < numVars_; ++v) {
                // Physregs (0..NUM_GPRS) are intentionally untracked by the
                // region-local builds (Belady queries virtuals only); the dense
                // build's implicit-RAX-use column has no peer there.
                if (v < static_cast<size_t>(x64::kFirstVirtualReg)) continue;
                const VReg vr = cfg.function->vregOf(VRegId{static_cast<uint32_t>(v)});
                const uint32_t r = nextUse(B, i, vr);
                const uint32_t d = dense.nextUse(B, i, vr);
                if (r != d) {
                    // The instruction AT the point: a distance-0 disagreement is a use
                    // one build sees and the other does not, and only the op says which.
                    const auto& bi = B->irBlock->instructions;
                    if (mism < 8)
                        fprintf(stderr,
                            "[NUD-XCHK] %s @%s[%zu] v%zu %s=%u dense=%u  at: %s\n",
                            fn, blockId(B).c_str(), i, v, modeName, r, d,
                            i < bi.size() ? renderInstr(bi[i]).c_str() : "<block end>");
                    ++mism;
                }
            }
    }
    if (mism)
        fprintf(stderr, "[NUD-XCHK] %s: FAIL (%zu mismatches)\n", fn, mism);
    else
        fprintf(stderr, "[NUD-XCHK] %s: OK %s==dense\n", fn, modeName);
}

// ========================================================================
// The touch-list core behind nud-storage=uselist and nud-storage=sparse.
//
// Same dataflow and the same distances as buildRegional; what goes away is the
// width-proportional work. buildRegional's backward step writes every one of the
// block's W columns per instruction to add 1 to it, so its cost tracks the
// REGION UNIVERSE rather than the live set -- fine when a region is small, and
// the reason Ssa::Belady::NextUse costs 315 ms on a function that IS one region
// (W ~13k, live set ~25-30).
//
// Here the per-block boundary sets hold only their finite entries, so the
// fixpoint is proportional to the live set; and the block interior needs no
// array at all, because the first touch of a value at or after a point decides
// that point's distance outright (see BlockTouches).
//
// Uselist stops there. Sparse additionally materializes per-point rows holding
// only the live columns, trading the query's binary search for a direct lookup.
// ========================================================================
void NextUseDistanceAnalysis::buildTouchLists(CFG& cfg,
                                              const RegionalLivenessResult& reg,
                                              std::vector<size_t>& blockRid,
                                              size_t& maxW) {
    // ---- 1) Per-block region, width and touch index ---------------------
    struct Touch { uint32_t lid; uint32_t idx; uint8_t isDef; };
    std::vector<Touch> raw;

    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable) continue;
        const size_t bid = blkPtr->id;
        const size_t rid = (bid < reg.blockRegion.size()) ? reg.blockRegion[bid]
                                                          : SIZE_MAX;
        if (rid >= reg.numRegions) continue;   // unassigned -> width 0, all INF
        const size_t W = reg.regions[rid].localNumVars;
        blockRid[bid] = rid;
        blockWidth_[bid] = W;
        if (W > maxW) maxW = W;

        const auto& instrs = blkPtr->irBlock->instructions;
        raw.clear();
        for (size_t i = 0; i < instrs.size(); ++i) {
            const Instruction& instr = instrs[i];
            // A PHI's def is a touch; its INPUTS are not block-local uses -- they
            // are accounted for at each predecessor's exit, which is exactly why
            // the dense build returns early on PHI after handling the def.
            if (instr.op != OpRegistry::PHI) {
                forEachLocalUse(reg.regions[rid], instr, cfg, blkPtr.get(), [&](size_t lid) {
                    raw.push_back({static_cast<uint32_t>(lid), static_cast<uint32_t>(i), uint8_t(0)});
                });
            }
            // Physreg implicit uses/clobbers are intentionally NOT tracked, as in
            // buildRegional: physregs are outside every region universe and
            // Belady only ever queries virtuals.
            VReg def = InstrAccess::getDef(instr);
            if (def != NO_REG) {
                const size_t lid = reg.regions[rid].lookupLocalId(def);
                if (lid != SIZE_MAX)
                    raw.push_back({static_cast<uint32_t>(lid),
                                   static_cast<uint32_t>(i), uint8_t(1)});
            }
        }
        // isDef DESCENDING so that when one instruction both uses and defines a
        // value the def sorts first and survives the dedupe -- the dense build
        // writes the def's INF after the use's 0, so the def wins there too.
        std::sort(raw.begin(), raw.end(), [](const Touch& a, const Touch& b) {
            if (a.lid != b.lid) return a.lid < b.lid;
            if (a.idx != b.idx) return a.idx < b.idx;
            return a.isDef > b.isDef;
        });
        raw.erase(std::unique(raw.begin(), raw.end(),
                      [](const Touch& a, const Touch& b) {
                          return a.lid == b.lid && a.idx == b.idx;
                      }),
                  raw.end());

        BlockTouches& t = touches_[bid];
        t.idx.reserve(raw.size());
        t.isDef.reserve(raw.size());
        for (size_t k = 0; k < raw.size(); ++k) {
            if (t.lids.empty() || t.lids.back() != raw[k].lid) {
                t.lids.push_back(raw[k].lid);
                t.start.push_back(static_cast<uint32_t>(k));
            }
            t.idx.push_back(raw[k].idx);
            t.isDef.push_back(raw[k].isDef);
        }
        t.start.push_back(static_cast<uint32_t>(raw.size()));
    }
}

void NextUseDistanceAnalysis::solveTouchBoundaries(CFG& cfg,
                                                   const RegionalLivenessResult& reg,
                                                   const std::vector<size_t>& blockRid,
                                                   size_t maxW) {
    // ---- 2) Block transfer: in = f(out, touches) ------------------------
    // A lid WITH a touch in the block takes its in-distance from the first touch
    // alone (use -> that index; def -> INF, so absent) and does not consult out
    // at all. A lid with no touch falls through: out + n. Both inputs are
    // lid-ascending, so this is a merge, not a search.
    auto recomputeIn = [&](size_t bid, size_t n) -> BoundaryVec {
        const BlockTouches& t = touches_[bid];
        const BoundaryVec& out = outDist_[bid];
        BoundaryVec next;
        next.reserve(t.lids.size() + out.size());
        size_t a = 0, b = 0;
        while (a < t.lids.size() || b < out.size()) {
            const uint32_t la = (a < t.lids.size()) ? t.lids[a] : UINT32_MAX;
            const uint32_t lb = (b < out.size())    ? out[b].first : UINT32_MAX;
            if (la <= lb) {
                const uint32_t k = t.start[a];
                if (!t.isDef[k]) next.emplace_back(la, t.idx[k]);
                if (la == lb) ++b;   // the touch shadows this out entry
                ++a;
            } else {
                const uint32_t d = saturatingAdd(out[b].second,
                                                 static_cast<uint32_t>(n));
                if (d < INF) next.emplace_back(lb, d);
                ++b;
            }
        }
        return next;
    };

    // ---- 3) Fixpoint over block boundaries ------------------------------
    // The accumulator is dense but CLEARED THROUGH A TOUCHED-LIST: paying O(W)
    // to zero it per visit would reintroduce the width-proportional cost this
    // build exists to remove.
    std::vector<uint32_t> acc(maxW, INF);
    std::vector<uint32_t> accTouched;

    auto recomputeOut = [&](CFGBlock* B, size_t rid_B) -> BoundaryVec {
        accTouched.clear();
        // Only ever called with a finite `d`, so an accumulator slot still at INF
        // is exactly one that has never been contributed to.
        auto bump = [&](size_t lid, uint32_t d) {
            if (acc[lid] == INF) accTouched.push_back(static_cast<uint32_t>(lid));
            acc[lid] = minDist(acc[lid], d);
        };
        for (CFGBlock* S : B->successors) {
            if (!S->reachable) continue;
            const size_t rid_S = blockRid[S->id];
            if (rid_S != SIZE_MAX) {
                const BoundaryVec& sIn = inDist_[S->id];
                if (rid_S == rid_B) {
                    for (const auto& e : sIn) {
                        const uint32_t d = saturatingAdd(e.second, 1);
                        if (d < INF) bump(e.first, d);
                    }
                } else {
                    // Cross-region: translate S's local id to B's.
                    const VReg* vS = reg.regions[rid_S].vregOfLocalId;
                    for (const auto& e : sIn) {
                        const uint32_t d = saturatingAdd(e.second, 1);
                        if (d >= INF) continue;
                        const size_t lidB =
                            reg.regions[rid_B].lookupLocalId(vS[e.first]);
                        if (lidB == SIZE_MAX) continue;
                        bump(lidB, d);
                    }
                }
            }
            // Phi inputs from B are used at B's exit: distance 0.
            size_t predIdx = 0; bool found = false;
            for (size_t pi = 0; pi < S->predecessors.size(); ++pi)
                if (S->predecessors[pi] == B) { predIdx = pi; found = true; break; }
            if (found) {
                for (const Instruction& instr : S->irBlock->instructions) {
                    if (instr.op != OpRegistry::PHI) break;   // phis at head only
                    if (predIdx < instr.callArgs.size()) {
                        VReg input = instr.callArgs[predIdx];
                        if (input != NO_REG) {
                            const size_t lidB =
                                useLocalId(reg.regions[rid_B], input, cfg, B, instr);
                            if (lidB != SIZE_MAX) bump(lidB, 0);
                        }
                    }
                }
            }
        }
        std::sort(accTouched.begin(), accTouched.end());
        BoundaryVec next;
        next.reserve(accTouched.size());
        for (uint32_t lid : accTouched) {
            next.emplace_back(lid, acc[lid]);
            acc[lid] = INF;      // restore the scratch for the next visit
        }
        return next;
    };

    solveBackwardCapped(cfg, "touch-core", maxW, [&](CFGBlock* B) {
        const size_t bid = B->id;
        const size_t rid_B = blockRid[bid];
        if (rid_B == SIZE_MAX) return false;

        outDist_[bid] = recomputeOut(B, rid_B);
        BoundaryVec newIn = recomputeIn(bid, B->irBlock->instructions.size());
        if (newIn == inDist_[bid]) return false;
        inDist_[bid] = std::move(newIn);
        return true;
    });
}

void NextUseDistanceAnalysis::buildSparseRows(CFG& cfg,
                                              const RegionalLivenessResult& reg,
                                              const std::vector<size_t>& blockRid,
                                              size_t maxW) {
    // ---- 4) Sparse rows: per point, only the FINITE columns --------------
    // Walked backward over ABSOLUTE next-use positions (relative to the block
    // start) instead of distances, which is what removes the per-instruction
    // re-add: a step touches only that instruction's own uses and def, and every
    // other live column's stored position is already correct for the new point.
    // Two passes (sizes, prefix sum, entries) because the walk is deterministic
    // and re-running it is cheaper than one small allocation per program point.
    std::vector<uint64_t> absPos(maxW, 0);
    std::vector<uint32_t> live;      // lids with a finite position, ASCENDING
    std::vector<uint32_t> sizes;

    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable) continue;
        const size_t bid = blkPtr->id;
        const size_t rid_B = blockRid[bid];
        if (rid_B == SIZE_MAX) continue;
        const auto& instrs = blkPtr->irBlock->instructions;
        const size_t n = instrs.size();

        auto seedExit = [&]() {
            live.clear();
            for (const auto& e : outDist_[bid]) {   // already lid-ascending
                absPos[e.first] = static_cast<uint64_t>(n) + e.second;
                live.push_back(e.first);
            }
        };
        // Move the state from point i+1 to point i by applying instruction i.
        // Uses first, then the def's removal, so a value both used and defined
        // here ends up absent (== INF) -- the dense build's write order.
        auto stepTo = [&](size_t i) {
            const Instruction& instr = instrs[i];
            if (instr.op != OpRegistry::PHI) {
                forEachLocalUse(reg.regions[rid_B], instr, cfg, blkPtr.get(), [&](size_t lid) {
                    absPos[lid] = i;
                    const uint32_t key = static_cast<uint32_t>(lid);
                    auto it = std::lower_bound(live.begin(), live.end(), key);
                    if (it == live.end() || *it != key) live.insert(it, key);
                });
            }
            VReg def = InstrAccess::getDef(instr);
            if (def != NO_REG) {
                const size_t lid = reg.regions[rid_B].lookupLocalId(def);
                if (lid != SIZE_MAX) {
                    const uint32_t key = static_cast<uint32_t>(lid);
                    auto it = std::lower_bound(live.begin(), live.end(), key);
                    if (it != live.end() && *it == key) live.erase(it);
                }
            }
        };

        sizes.assign(n + 1, 0);
        seedExit();
        sizes[n] = static_cast<uint32_t>(live.size());
        for (size_t i = n; i-- > 0; ) {
            stepTo(i);
            sizes[i] = static_cast<uint32_t>(live.size());
        }

        std::vector<uint32_t>& rs = spRowStart_[bid];
        rs.assign(n + 2, 0);
        for (size_t p = 0; p <= n; ++p) rs[p + 1] = rs[p] + sizes[p];
        const size_t total = rs[n + 1];
        std::vector<uint32_t>& cols = spCol_[bid];
        std::vector<uint32_t>& dist = spDist_[bid];
        cols.assign(total, 0);
        dist.assign(total, 0);

        auto emit = [&](size_t p) {
            uint32_t o = rs[p];
            for (uint32_t lid : live) {
                cols[o] = lid;
                const uint64_t d = absPos[lid] - static_cast<uint64_t>(p);
                dist[o] = (d >= INF) ? INF : static_cast<uint32_t>(d);
                ++o;
            }
        };
        seedExit();
        emit(n);
        for (size_t i = n; i-- > 0; ) { stepTo(i); emit(i); }
    }
}

void NextUseDistanceAnalysis::buildTouchCore(CFG& cfg,
                                             const RegionalLivenessResult& reg,
                                             bool materializeRows) {
    const size_t nblocks = cfg.numBlocks();
    std::vector<size_t> blockRid(nblocks, SIZE_MAX);
    size_t maxW = 1;

    buildTouchLists(cfg, reg, blockRid, maxW);
    solveTouchBoundaries(cfg, reg, blockRid, maxW);

    if (!materializeRows) {
        crossCheckAgainstDense(cfg, "uselist");
        return;
    }

    buildSparseRows(cfg, reg, blockRid, maxW);

    crossCheckAgainstDense(cfg, "sparse");
}

