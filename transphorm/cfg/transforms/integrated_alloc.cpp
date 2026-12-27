#include <transphorm/cfg/transforms/integrated_alloc.h>

#include <inphorm/color_set.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>  // per-module sub-phase attribution
#include <transphorm/compile_trace.h>  // [verify-ipa] per-value clobber-mask verdicts
#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>  // kSkipBiasRepair + regalloc flags

#include <transphorm/cfg/analyses/block_frequency.h>   // rank copy-bias partners by copy-edge frequency
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/interference_query.h>
#include <transphorm/cfg/analyses/interference_rules.h>
#include <transphorm/cfg/analyses/loops.h>              // loopDepth, for the colour-failure report
#include <transphorm/cfg/analyses/next_use_distance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/register_pressure.h>  // POST-SPILL pressure trace
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/arg_slot_form.h>  // argRematTraceOn
#include <transphorm/cfg/transforms/belady_spill.h>
#include <transphorm/cfg/transforms/cssa_isolate.h>
#include <transphorm/cfg/transforms/forbid_reason.h>  // the failure report names each rule
#include <transphorm/cfg/transforms/fp_const_fold.h>  // foldPoolBroadcasts, after spilling
#include <transphorm/cfg/transforms/live_range_split.h>  // insertOnEdge -- a phi repair that needs its own block
#include <transphorm/cfg/transforms/recon_equiv.h>  // post-coloring reconstruction-equivalence re-check (PHORM_VERIFY)
#include <transphorm/cfg/transforms/remat.h>  // remat-aware victim selection
#include <transphorm/cfg/transforms/spilled_phi_lower.h>
#include <transphorm/cfg/transforms/ssa_pipeline.h>  // computeLiveAcrossCall (re-seed mustBeCalleeSaved post-spill)
#include <transphorm/cfg/verify.h>
#include <transphorm/cfg/verify_dataflow.h>
#include <transphorm/cfg/vreg_minter.h>                 // fresh names for phi-operand repairs

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>


// IntegratedSpillColor is the unconditional colorer inside SsaPipeline;
// this pass owns its MCS/PEO walk infrastructure.

namespace {

// A Flag's value is never read at a use site. These three are consulted from
// several functions in this file, so they get helpers; single-use reads are
// hoisted into a static const in their own function instead.
//
// Function-local statics: a file-scope initializer runs before the command line
// and environment are parsed, so it would latch the default.
inline bool noCoalesceOn() {
    static const bool on = kNoCoalesce.asBool();
    return on;
}
inline bool memPinOnEvictOn() {
    static const bool on = kMemPinOnEvict.asBool();
    return on;
}
inline const std::string& colorTraceName() {
    static const std::string name = kColorTrace.asStr();
    return name;
}

} // anonymous namespace

BiasAdj
IntegratedSpillColor::buildBiasAdjacency(CFG& cfg, AnalysisManager& am) {
    // The weights read CFGBlock::frequency, which only BlockFrequencyAnalysis fills.
    // Requested here: the spill phase's low-pressure fast path returns before it
    // would request it, and with every weight 0 the bias repair breaks copies an
    // informed choice keeps.
    am.getResult<BlockFrequencyAnalysis>(cfg);
    // Copy/phi-related edges feed the biased greedy pick: when picking a color
    // for v, a free color held by a copy-or-phi-related neighbour is preferred
    // so the relating MOV becomes a self-move that the rewrite pass drops.
    //
    // Dense vector indexed by VReg : `biasAdj[v]` is the list of copy/phi-related
    // partners, O(1) lookup ; the vector grows lazily as addEdge sees
    // higher-numbered vregs. Each edge carries its copy's block frequency (see
    // BiasEdge); bias-freq-rank orders partners by it, copy-cost-color sums it.
    std::vector<std::vector<std::pair<uint64_t, VReg>>> weighted;
    uint64_t curFreq = 0;
    auto ensure = [&](VReg v) {
        if (v.num() >= weighted.size()) weighted.resize(v.num() + 1);
    };
    auto addEdge = [&](VReg a, VReg b) {
        if (a == NO_REG || b == NO_REG || a == b) return;
        ensure(a); ensure(b);
        weighted[a.num()].push_back({curFreq, b});
        weighted[b.num()].push_back({curFreq, a});
    };
    // Two-address affinity bias. An SSE binop `rd = rs1 OP rs2` lowers
    // (emit_prepare) to a 2-address `op rd, src` that requires rd to share a
    // source's register; when rd doesn't, a MOV(SD/SS) copy is inserted. A bias
    // edge rd<->src makes the colourer prefer the source's colour when it is
    // free — i.e. exactly when that source DIES at the op (no interference), so
    // rd reuses the dead reg and the copy collapses (commute branch / self-move
    // drop). The pick() `used` mask still excludes interfering colours, so this
    // can only ever steer a legal colour, never force an illegal one. For
    // commutative ops either source may be reused (bias both); for SUB/DIV only
    // rs1 (the lowering reuses rs1). The matmul inner loop's `MOVAPD xmm,a;
    // mulsd xmm,B` becomes `mulsd B,a` once rd coalesces onto the dead B.
    static const bool kArithBias = !kNoArithBias;
    // Affinity for the source the two-address lowering will copy from, so the
    // `mov rd, rs1` becomes a self-move that RegRewrite's sweep deletes.
    //
    // The op list is ifrules::forEachTwoAddrReuseSource, deliberately shared
    // with forEachEarlyClobberSource next to it: that rule forbids rd from
    // sharing a colour with the ADDRESS operands of the same instructions, and
    // this one prefers it share with the accumulator. Two lists would drift.
    // It covers INTEGER two-address arith too: without it an unrolled chain of
    // `add acc, [p + i*4]` puts the loop-carried phi and the chain in different
    // registers and pays a copy in and a copy out per iteration.
    auto addArithBias = [&](const Instruction& in) {
        if (!kArithBias) return;
        ifrules::forEachTwoAddrReuseSource(in, [&](VReg src) {
            addEdge(in.rd, src);
        });
    };
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        curFreq = BlockFrequencyAnalysis::freq(blk.get());
        for (const Instruction& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                // A PHI's copy does NOT run at the join -- it runs on the
                // incoming EDGE, and the arguments are indexed by predecessor
                // order. Charging every argument the join's own frequency makes
                // a once-per-loop preheader copy weigh exactly as much as a
                // per-iteration back-edge copy, and at a loop header that is
                // the only comparison that matters. gcc weights each allocno
                // copy by its own edge (`cp82:a184(r284)<->a186(r121)@111`).
                //
                // Only the weighted consumers see this (copy-cost-color,
                // bias-freq-rank); the default first-free scan ignores weights,
                // so with both off the adjacency is unchanged.
                const uint64_t joinFreq = curFreq;
                for (size_t ai = 0; ai < in.callArgs.size(); ++ai) {
                    curFreq = (ai < blk->predecessors.size() && blk->predecessors[ai])
                                  ? BlockFrequencyAnalysis::freq(blk->predecessors[ai])
                                  : joinFreq;
                    addEdge(in.rd, in.callArgs[ai]);
                }
                curFreq = joinFreq;
                continue;
            }
            switch (in.op) {
                case Op::COPY:
                case Op::MOV_RR:
                case Op::MOVSD_RR:
                case Op::MOVSS_RR:
                    addEdge(in.rd, in.rs1);
                    break;
                default:
                    addArithBias(in);
                    break;
            }
        }
    }
    // Hottest partner first (PHORM_BIAS_FREQ_RANK, default OFF). stable_sort so
    // equal-frequency partners keep discovery order; with the flag off the sort
    // is skipped and the list is in insertion order.
    //
    // Off because it measured a regression: it removes the hot copy it targets,
    // but ranking partners changes colour choices program-wide, and the net is
    // worse (callpress `pin` -10.84% -> -9.84%, no kernel improved).
    BiasAdj adj(weighted.size());
    static const bool rank = kBiasFreqRank.asBool();
    for (size_t v = 0; v < weighted.size(); ++v) {
        auto& w = weighted[v];
        if (rank) {
            std::stable_sort(w.begin(), w.end(),
                             [](const std::pair<uint64_t, VReg>& a,
                                const std::pair<uint64_t, VReg>& b) {
                                 return a.first > b.first;
                             });
        }
        adj[v].reserve(w.size());
        // The frequency is carried on the edge: under `copy-cost-color`
        // pickBiasColor sums it per candidate colour, which ordering the list
        // (kBiasFreqRank) cannot express.
        for (const auto& e : w) adj[v].push_back(BiasEdge{e.first, e.second});
    }
    return adj;
}

// The copy/phi affinity step of pick(), shared by all three colouring sweeps
// (tryColorOnce, tryColorOnceDomWalk, and the dom-walk's inner def loop), so
// the cost policy below is in exactly one place.
//
// What one affinity edge is worth. A zero frequency means BlockFrequencyAnalysis
// had not run; the edge is still a real copy, so it counts once rather than not
// at all.
static uint64_t biasEdgeWeight(const BiasEdge& e) {
    return e.freq ? e.freq : 1u;
}

// Each value the code places in a fixed register with no copy in the IR to say so, and the
// block it happens in: a call's result arrives in the return register and a returned value
// leaves in it. On any other colour the emitter copies it, so these weigh like copies to that
// register, at the block's frequency.
template <class F>
static void forEachReturnRegisterValue(const CFG& cfg, F&& f) {
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (isCallOp(in.op)) { if (x64::isVirtualReg(in.callResult)) f(in.callResult, blk.get()); }
            else if (in.op == OpRegistry::RETURN) { if (x64::isVirtualReg(in.retValue)) f(in.retValue, blk.get()); }
        }
    }
}

// The return register's colour in each class (-1: none returned there).
static int returnColourOf(RegFile file, bool useRsp) {
    switch (file) {
        case RegFile::GPR: return x64::gprPhysToColor(x64::RET_REG, useRsp);
        case RegFile::XMM: return x64::XMM_RET_REG;
        case RegFile::MASK: return -1;   // no mask value is returned in a register
    }
    throw std::logic_error("returnColourOf: unknown register file");
}

void IntegratedSpillColor::brokenCopyWeights(CFG& cfg, AnalysisManager& am,
                                             const VRegToInt& gprA, const VRegToInt& xmmA,
                                             const VRegToInt& gprB, const VRegToInt& xmmB,
                                             uint64_t& weightA, uint64_t& weightB) {
    const BiasAdj adj = buildBiasAdjacency(cfg, am);
    // A value's register, class and colour together (GPR and XMM colours share numbers); -1
    // when the colouring left it uncoloured.
    auto seat = [](const VRegToInt& gpr, const VRegToInt& xmm, size_t vi) -> int {
        if (vi < gpr.size() && gpr[vi] >= 0) return gpr[vi];
        if (vi < xmm.size() && xmm[vi] >= 0) return 1000 + xmm[vi];
        return -1;
    };
    weightA = 0;
    weightB = 0;
    for (size_t vi = 0; vi < adj.size(); ++vi) {
        for (const BiasEdge& e : adj[vi]) {
            const size_t pi = e.partner.num();
            if (pi <= vi) continue;   // each copy once: the builder adds it at both ends
            const int a1 = seat(gprA, xmmA, vi), a2 = seat(gprA, xmmA, pi);
            const int b1 = seat(gprB, xmmB, vi), b2 = seat(gprB, xmmB, pi);
            if (a1 < 0 || a2 < 0 || b1 < 0 || b2 < 0) continue;
            if (a1 != a2) weightA += biasEdgeWeight(e);
            if (b1 != b2) weightB += biasEdgeWeight(e);
            // Each copy the two colourings disagree on, so a choice between them can be traced
            // to the copies that decided it.
            if ((a1 != a2) != (b1 != b2))
                CFG_DEBUG_PRINT("PhiAlignColor", "    v%zu / v%zu weight %llu: %s (first c%d/c%d, recolour c%d/c%d)\n",
                                vi, pi, static_cast<unsigned long long>(biasEdgeWeight(e)),
                                a1 != a2 ? "recolour joins" : "recolour breaks", a1, a2, b1, b2);
        }
    }
    // And each value off the return register its call or return puts it in.
    const bool useRsp = cfg.function->useRspAddressing;
    const int gprRet = returnColourOf(RegFile::GPR, useRsp), xmmRet = 1000 + returnColourOf(RegFile::XMM, useRsp);
    forEachReturnRegisterValue(cfg, [&](VReg v, const CFGBlock* blk) {
        const size_t vi = v.num();
        const int a = seat(gprA, xmmA, vi), b = seat(gprB, xmmB, vi);
        if (a < 0 || b < 0) return;
        const int want = a >= 1000 ? xmmRet : gprRet;
        const uint64_t w = std::max<uint64_t>(BlockFrequencyAnalysis::freq(blk), 1u);
        if (a != want) weightA += w;
        if (b != want) weightB += w;
        if ((a != want) != (b != want))
            CFG_DEBUG_PRINT("PhiAlignColor", "    v%zu return register, weight %llu: %s (first c%d, recolour c%d)\n",
                            vi, static_cast<unsigned long long>(w),
                            a != want ? "recolour seats it" : "recolour moves it off", a, b);
    });
}

// Returns a free colour held by a copy partner, or -1 for "no opinion".
//
// TWO POLICIES:
//
//  * FIRST-FREE (default). Take the first partner, in list order, whose colour
//    is free. Ordering that list by frequency is a separate flag
//    (`bias-freq-rank`) and MEASURED WORSE -- see the note in
//    buildBiasAdjacency.
//
//  * COPY-COST (`copy-cost-color`). SUM each partner's copy frequency onto the
//    colour that partner currently holds, then take the free colour with the
//    largest total. This is gcc's `update_costs_from_copies`: an affinity is a
//    QUANTITY that AGGREGATES rather than a first match, so two cold partners
//    sharing one colour can outweigh a single warm partner on another, and a
//    partner related by two copies counts twice. Neither is expressible by
//    scanning a list however it is sorted.
//
// It still only ever returns a FREE colour, so this cannot cause a spill; it
// changes which of the available colours wins, not how many there are.
// `trace` and `v` exist only for the [BIAS] line, the only place the two
// policies can be compared directly (the emitted asm shows the consequence,
// never the decision): the partner list with each partner's colour AND weight,
// the per-colour totals, what first-free would have taken, and what cost took.
static int pickBiasColor(VReg v,
                         const std::vector<BiasEdge>* partners,
                         const ClassState& cs, uint32_t k, ColorSet used,
                         bool trace)
{
    if (!partners || partners->empty()) return -1;
    static const bool noCoalesce = noCoalesceOn();   // diagnostic toggle
    if (noCoalesce) return -1;

    // First-free is ALWAYS computed, even under the cost policy: it is the
    // tie-break. A cost model must be a strict refinement of what it replaces --
    // it may only change the answer where a real cost difference says so, never
    // where the costs are equal (candidates in one block share one frequency, so
    // ties are common, and an arbitrary tie-break alone moves code).
    static const bool byCost = kCopyCostColor.asBool();
    int firstFree = -1;
    for (const BiasEdge& e : *partners) {
        int c = cs.colorOf(e.partner);
        if (c < 0 || static_cast<uint32_t>(c) >= k) continue;
        if (!used.contains(c)) { firstFree = c; break; }
    }
    if (!byCost && !trace) return firstFree;

    uint64_t score[ColorSet::kCapacity] = {0};
    bool any = false;
    for (const BiasEdge& e : *partners) {
        int c = cs.colorOf(e.partner);
        if (c < 0 || static_cast<uint32_t>(c) >= k) continue;
        if (used.contains(c)) continue;          // not available: no vote
        score[c] += biasEdgeWeight(e);
        any = true;
    }
    int best = -1;
    if (any) {
        for (uint32_t c = 0; c < k; ++c) {
            if (!score[c]) continue;
            // Strictly-greater keeps the LOWEST colour on a tie, so the choice
            // is deterministic and matches first-free's bias toward low
            // registers.
            if (best < 0 || score[c] > score[best]) best = static_cast<int>(c);
        }
        // Tie -> keep first-free's answer (see above). Only a STRICTLY larger
        // accumulated cost may move the decision.
        if (best >= 0 && firstFree >= 0 && score[firstFree] == score[best]) best = firstFree;
    }

    if (trace) {
        std::string ps;
        for (const BiasEdge& e : *partners) {
            const int c = cs.colorOf(e.partner);
            ps += " v" + std::to_string(static_cast<int>(e.partner.num()))
                + "=c" + std::to_string(c)
                + "@" + std::to_string((unsigned long long)e.freq);
            if (c >= 0 && static_cast<uint32_t>(c) < k && used.contains(c)) ps += "(taken)";
        }
        std::string ss;
        for (uint32_t c = 0; c < k; ++c)
            if (score[c]) ss += " c" + std::to_string((int)c) + "="
                             + std::to_string((unsigned long long)score[c]);
        fprintf(stderr,
            "[BIAS] v%d used=0x%04x parts=%zu |%s | totals:%s | firstFree=c%d "
            "cost=c%d %s\n",
            static_cast<int>(v.num()), used.bits, partners->size(), ps.c_str(),
            ss.empty() ? " -" : ss.c_str(), firstFree, best,
            (firstFree == best) ? "AGREE" : "DIVERGE");
    }
    return byCost ? best : firstFree;
}

// A SETcc's result prefers a register its compare does not read. The emit prelude zeroes
// the result's register AHEAD of the compare (`xor r, r ; cmp ; setcc r8`, in place of a
// MOVZX that executes), which it can do only where that register is free from the compare
// down; the operand that dies at the compare leaves exactly the register smallest-free
// hands to the result next. Counted over the bench harness before this: 127 of 237 SETcc
// kept their MOVZX, every one for that reason. A preference: with no other colour free
// the result takes the operand's as before.
Flag kSetccOffCompare{"setcc-off-compare", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "colour a setcc's result off the registers its compare reads, when another is free"};

// prefer-callee-crossers takes a callee-saved seat the function does not save yet only in a
// loop, where the save is paid once and the freed volatile serves every trip; outside one it
// would add a save and a restore per call while a volatile the crossed calls keep is free.
Flag kPreferCalleeFreshInLoops{"prefer-callee-fresh-in-loops", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "a relaxed call-crosser prefers a callee-saved register the function does not save yet only inside a loop"};

// Bias repair may EVICT for a copy (register_preferences.md, the committed "affinity hints with
// eviction"; regalloc_review_2026_11.md Q2): when a value's copy partner holds a colour that one
// interfering value blocks, move that blocker to another free colour and take the partner's,
// if the copy weight saved exceeds what the blocker's own copies lose (LLVM's
// tryHintRecoloring / evict-for-hint, gcc's improve_allocation, with one level of eviction).
Flag kBiasEvict{"bias-evict", FlagTier::Internal, CacheImpact::ModuleOutput, false,
    "bias repair moves the one value blocking a copy partner's colour to another free colour when the copy weight saved exceeds what the move breaks"};

// Bias rotation: after the one-value-at-a-time fixpoint, a broken copy whose wanted colour one
// group of copy-joined values blocks, that group itself wanting the colour the next one holds,
// and so on until the chain closes into a cycle or reaches a colour nothing interfering holds,
// is resolved by moving the whole chain at once. No single re-seat can: erfc_f64's back edge
// recomputes five constants into a 5-cycle of each other's phi colours, five copies every
// iteration, and cos_f32's loop phis sat in three groups on three colours.
Flag kBiasRotate{"bias-rotate", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "bias repair re-seats a chain of copy-joined groups at once when each one's wanted colour is held only by the next, closing in a cycle or a free colour"};

// A value takes the colour a live copy of its own value holds, ahead of every hint: the seat the
// spiller counted the two as sharing (pressure-copy-values). Off, a copy can follow another hint
// into a register the spiller never budgeted; colour_retry_guard_selftest turns it off to make a
// colour failure happen on purpose.
Flag kSameValueColour{"same-value-colour", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "a value takes the colour a live copy of its own value holds, ahead of every hint (=0: the hints choose)"};

// On a 32-register vector file, only a value live beside one held below 16 searches 16..31 first
// (ClassState::lowNeighbour); the rest search from 0.
Flag kLowNeighbourBank{"low-neighbour-bank", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "at v4, only vector values live beside one held below 16 take 16..31 first; the rest take 0..15 first (=0: every value that may use 16..31)"};

// Which rule inside pick() produced a colour. Both colouring paths (the PEO
// sweep in tryColorOnce and the dom-walk sweep) report through this one
// vocabulary; the dom-walk path has no reserve-aware step, so it simply never
// yields ReserveAware. One scale, so the same value never names different
// rules in the two traces.
enum class PickVia { None, Preferred, Bias, ReserveAware, FirstFree, Scarcity, HighBank, LowBank, CalleeSaved, SameValue };

static const char* pickViaName(PickVia v)
{
    switch (v) {
        case PickVia::None:         return "none";
        case PickVia::Preferred:    return "preferred";
        case PickVia::Bias:         return "bias";
        case PickVia::ReserveAware: return "reserve-aware";
        case PickVia::FirstFree:    return "firstFree";
        case PickVia::Scarcity:     return "scarcity";
        case PickVia::HighBank:     return "high-bank";   // a 64-byte value in 16..31 (highBankFirst)
        case PickVia::LowBank:      return "low-bank";    // a value with no held neighbour in 0..15 (lowBankFirst)
        case PickVia::CalleeSaved:  return "callee-saved";   // a value live across a call (needCallee)
        case PickVia::SameValue:    return "same-value";     // the colour a live copy of its value holds
    }
    throw std::runtime_error("pickViaName: unhandled PickVia");
}

// The colours of a k-colour GPR class that map to caller-saved registers.
ColorSet gprVolatileColors(uint32_t k, bool useRsp) {
    return x64::gprCallerSavedColors(useRsp) & ColorSet::below(k);
}

// A value that must sit in a callee-saved register found none and took `picked`
// from the relaxed set: landing on a caller-saved colour means it is spilled and
// reloaded around every call it crosses instead.
void markIfCallerSaved(ClassState& cs, VReg v, int picked, ColorSet callerSaved) {
    if (picked >= 0 && callerSaved.contains(picked)) cs.spillAroundCall.set(v.num());
}

// The values whose colour may not change once given: parameters, the hidden return pointer and
// spilled parameters. cc_lowering homes them by `paramVirtRegs` / `hiddenRetPtrVReg` and (for
// spilled ones) stores the incoming physreg into `spilledParamSlots` at entry, deferred outside
// the IR; re-colouring one breaks that store/reload pairing (verifier: "missing-reload -- spilled
// param ... colour-register never written"). Bias repair and the low-bank exchange both re-seat.
static VRegSet unreseatableValues(const Function* fn) {
    VRegSet out;
    if (!fn) return out;
    for (VReg p : fn->paramVirtRegs) out.insert(p);
    if (fn->hiddenRetPtrVReg != NO_REG) out.insert(fn->hiddenRetPtrVReg);
    for (const auto& kv : fn->spilledParamSlots) out.insert(kv.first);
    return out;
}

// A value live across a call: a callee-saved colour if one is free; else, with `rebuild`
// recomputing `used` without the caller-saved exclusion (false when that overflows the class),
// any free colour, the value then saved around each call it crosses (markIfCallerSaved).
// `picked` is -1 when none is free; false only on the overflow.
template <class Pick, class Rebuild>
bool pickCalleeSavedFirst(ClassState& cs, VReg v, ColorSet& used, ColorSet forbidden,
                          Pick&& pick, Rebuild&& rebuild, int& picked) {
    used |= cs.callerSaved;
    picked = pick(used);
    if (picked >= 0) return true;
    if (!rebuild()) return false;
    used |= forbidden;
    picked = pick(used);
    markIfCallerSaved(cs, v, picked, cs.callerSaved);
    return true;
}

// The colour every sweep picks for `v` given the colours already `used`: the
// preferred colour if free, else the biased choice among its copy partners, else
// the smallest free colour that no unsatisfied phi affiliate has reserved
// (`reserve`), falling back to the smallest free when every free
// colour is reserved -- affinity never forces a spill. -1 when none is free.
// `reserveBy[c]` names the affiliate holding c, for the trace only.
static int pickColor(VReg v, int preferred, const std::vector<BiasEdge>* biasPartners,
                     const ClassState& cs, uint32_t k, ColorSet used,
                     ColorSet reserve, const VReg* reserveBy, bool trace,
                     PickVia& via) {
    if (preferred >= 0 && static_cast<uint32_t>(preferred) < k && !used.contains(preferred)) {
        via = PickVia::Preferred;
        return preferred;
    }
    const int bc = pickBiasColor(v, biasPartners, cs, k, used, trace);
    if (bc >= 0) {
        via = PickVia::Bias;
        return bc;
    }
    int firstFree = -1;
    const uint32_t start = cs.firstColor < k && cs.prefersHighBank(v) ? cs.firstColor : 0u;
    for (uint32_t i = 0; i < k; ++i) {
        const uint32_t c = (start + i) % k;   // from the class's first colour, wrapping
        if (used.contains(static_cast<int>(c))) continue;
        if (firstFree < 0) firstFree = static_cast<int>(c);
        if (reserve.contains(static_cast<int>(c))) continue;
        if (firstFree == static_cast<int>(c)) {
            via = PickVia::FirstFree;
        } else {
            // Reservation diverted `v` off the greedy smallest-free colour to
            // leave it for the affiliate that needs it.
            if (trace)
                fprintf(stderr,
                    "[C3-RESERVE] v%d diverted c%d->c%d (c%d reserved for phi-affiliate v%d)\n",
                    static_cast<int>(v.num()), firstFree, (int)c, firstFree,
                    static_cast<int>(reserveBy[firstFree].num()));
            via = PickVia::ReserveAware;
        }
        return static_cast<int>(c);
    }
    via = PickVia::FirstFree;
    return firstFree;
}

void traceAlignHints(const VRegToInt& alignHints, bool isXmm) {
    std::string dump;
    for (size_t vi = 0; vi < alignHints.size(); ++vi)
        if (alignHints[vi] >= 0)
            dump += " v" + std::to_string(vi) + "=c" + std::to_string(alignHints[vi]);
    fprintf(stderr, "[C3-HINTS %s]%s\n", isXmm ? "xmm" : "gpr",
            dump.empty() ? " (none)" : dump.c_str());
}

// Phi-align decision trace (COLOR_TRACE) for one vreg that carries hint `h`.
void tracePhiAlignDecision(const InterferenceGraph& g, const ClassState& cs, VReg v,
                           uint32_t k, int h, ColorSet used, int picked, bool isXmm) {
    bool blocked = (h < static_cast<int>(k)) && used.contains(h);
    // Who holds the wanted colour? (first interfering neighbour on h)
    VReg hintHolder = NO_REG;
    if (blocked) {
        g.neighbors(v).forEachSetBit([&](size_t b) {
            if (hintHolder != NO_REG) return;
            VReg n = g.nodeReg(b);
            if (cs.colorOf(n) == h) hintHolder = n;
        });
    }
    fprintf(stderr,
        "[PHI-ALIGN %s] v%d hint=c%d chose=c%d %s%s",
        isXmm ? "xmm" : "gpr", static_cast<int>(v.num()), h, picked,
        (picked == h) ? "SATISFIED" : "MISSED",
        (picked != h && blocked) ? " blocked-by=" : "");
    if (picked != h && blocked && hintHolder != NO_REG)
        fprintf(stderr, "v%d", static_cast<int>(hintHolder.num()));
    fprintf(stderr, "\n");
}

// The registers a colour failure's forbid names, comma-separated, for its report: "forbids
// RAX,RCX,RDX" says which rule is biting where a mask says nothing. Named in the value's own
// file: a vector colour is the register's number, a mask colour c is k(c+1).
std::string forbiddenRegNames(ColorSet forbid, uint32_t k, bool useRsp, RegFile file) {
    std::string names;
    (forbid & ColorSet::below(k)).forEach([&](int c) {
        if (!names.empty()) names += ",";
        switch (file) {
            case RegFile::GPR:  names += x64::gprName(x64::gprColorToPhys(c, useRsp)); break;
            case RegFile::XMM:  names += "xmm" + std::to_string(c); break;
            case RegFile::MASK: names += "k" + std::to_string(c + 1); break;
        }
    });
    return names;
}

void IntegratedSpillColor::recordColorFailure(
    const InterferenceGraph& g, ClassState& cs, VReg v, uint32_t k,
    ColorSet forbid, bool isXmm)
{
    // Color failure: capture the failing clique ({v} union its
    // already-coloured neighbours) so the spill-emission loop
    // above can pick victims from it. First failure wins;
    // the diagnostic + clique-check are the same as
    // ChordalColorer's so triaging the post-emit-spill walk
    // looks identical to the legacy path.
    if (failingClique_.empty()) {
        failingCliqueXmm_ = isXmm;
        failingClique_.push_back(v);
        g.neighbors(v).forEachSetBit([&](size_t b) {
            VReg n = g.nodeReg(b);
            if (cs.colorOf(n) >= 0) {
                failingClique_.push_back(n);
            }
        });
    }
    // Same reasoning as the dom-walk path: build the diagnosis on
    // FAILURE, not under a debug flag, so the thrown error explains
    // itself instead of asking for a CFG_DEBUG rebuild.
    if (failureSummary_.empty() || cfgDebugActive()) {
        std::string nbrs;
        VRegList cn;
        g.neighbors(v).forEachSetBit([&](size_t b) {
            VReg n = g.nodeReg(b);
            int cval = cs.colorOf(n);
            if (cval >= 0) {
                nbrs += "v" + std::to_string(static_cast<int>(n.num()))
                      + ":c" + std::to_string(cval) + " ";
                cn.push_back(n);
            }
        });
        size_t nonAdj = 0;
        for (size_t a = 0; a < cn.size(); ++a)
            for (size_t b = a + 1; b < cn.size(); ++b) {
                // interferes() is now O(1) bit-test, no need to iterate.
                if (!g.interferes(cn[a], cn[b])) ++nonAdj;
            }
        const bool fUseRsp = traceCfg_ && traceCfg_->function
                             && traceCfg_->function->useRspAddressing;
        const std::string forbidNames = forbiddenRegNames(forbid, k, fUseRsp, cs.file);
        char buf[640];
        std::snprintf(buf, sizeof(buf),
            "%s value v%d could not be assigned a register. "
            "%u registers exist; %zu interfering value(s) are already coloured; "
            "forbidden for this value: %s. %s",
            cs.file == RegFile::XMM ? "Vector" : cs.file == RegFile::MASK ? "Mask" : "Integer",
            static_cast<int>(v.num()), k, cn.size(),
            forbidNames.empty() ? "none" : forbidNames.c_str(),
            nonAdj == 0
                ? "They form a TRUE CLIQUE, so this is real pressure and "
                  "the spiller should have freed one more here."
                : "They do NOT all interfere, so a colouring order exists "
                  "and this is a colourer/ordering defect.");
        if (failureSummary_.empty()) failureSummary_ = buf;
        CFG_DEBUG_PRINT("IntegratedAlloc",
            "  [color-fail] %s neighbours=[%s] nonadjacent_pairs=%zu\n",
            buf, nbrs.c_str(), nonAdj);
    }
}

// "Volatiles were taken" is only actionable once you know BY WHAT: a short-lived temp
// holding one is a selection-order problem, another long-lived value holding it is genuine
// contention. Prints `tag`'s line naming the holder of each volatile colour v could not take.
void traceVolatileHolders(const char* tag, VReg v, ColorSet vol, ColorSet freeVol,
                          const VReg* holder) {
    if (freeVol == vol) return;
    std::string occ;
    (vol - freeVol).forEach([&](int c) {
        occ += " c" + std::to_string(c) + "=v" + std::to_string(static_cast<int>(holder[c].num()));
    });
    fprintf(stderr, "[%s] v%d volatiles held by:%s\n", tag,
            static_cast<int>(v.num()), occ.empty() ? " (non-neighbour)" : occ.c_str());
}

void IntegratedSpillColor::traceGprColorChoice(
    const ClassState& cs, VReg v, uint32_t k, int picked, ColorSet used,
    ColorSet forbid, ColorSet reserve, int preferred, bool haveMask,
    ColorSet callerSaved, size_t peoPos, size_t peoTotal, const char* viaName,
    const VReg* holder)
{
    // Colour index -> physical register name, so the trace reads
    // "v99 -> RDX" rather than "v99 -> c2". Ordering comes from
    // x64::gprColorToPhys (the ABI tables), which is also what
    // buildGprPhysregMap is built from, so it is correct under
    // frame-pointer omission and on the SysV register file.
    const bool useRsp = traceCfg_ && traceCfg_->function
                        && traceCfg_->function->useRspAddressing;
    const char* rname =
        x64::gprName(x64::gprColorToPhys(picked, useRsp));
    const bool pickedCallerSaved = haveMask && picked >= 0 && callerSaved.contains(picked);
    // Find v's def opcode (RODATA_ADDR is op=18) to identify the value.
    int defOp = -1;
    if (traceCfg_) {
        for (const auto& blk : traceCfg_->blocks) {
            if (!blk->reachable) continue;
            for (const auto& in : blk->irBlock->instructions) {
                if (InstrAccess::getDef(in) == v) { defOp = (int)in.op; break; }
            }
            if (defOp >= 0) break;
        }
    }
    const ColorSet vol = gprVolatileColors(k, useRsp);
    const ColorSet freeVol = vol - used;
    fprintf(stderr,
        "[COLOR-PEO] v%d peo=%zu/%zu defOp=%d -> %s (c%d) via=%s %s | "
        "used=0x%04x freeVol=0x%04x forbid=0x%x reserve=0x%04x pref=%d "
        "mustCallee=%d spillAroundCall=%d\n",
        static_cast<int>(v.num()), peoPos, peoTotal, defOp, rname, picked,
        viaName,
        pickedCallerSaved ? "CALLER-SAVED" : "callee/other",
        used.bits, freeVol.bits, forbid.bits, reserve.bits, preferred,
        cs.mustBeCallee(v) ? 1 : 0,
        cs.spillAroundCall.test(v.num()) ? 1 : 0);
    traceVolatileHolders("COLOR-PEO-OCC", v, vol, freeVol, holder);
}

// The values holding each copy root's value (ifrules::CopyValues), root excluded.
struct ValuePartners {
    VRegMap<std::vector<VReg>> byRoot;
    explicit ValuePartners(const ifrules::CopyValues& values) {
        for (size_t v = 0; v < values.root.size(); ++v) {
            const VReg r = values.root[v];
            if (r == NO_REG) continue;   // its own value's root, or no register
            byRoot[r].push_back(values.fn->vregOf(VRegId{static_cast<uint32_t>(v)}));
        }
    }
};

// Whether `v` takes the colour a live copy of its own value holds, `c`: v is live at a point at
// k (markTightValues, empty when same-value-colour is off), and c is not taken. A value live
// across a call takes a caller-saved c only when no callee-saved colour is free -- the one
// that needs no save around each call is the better seat -- and is then saved around its calls
// as the callee-saved fallback would save it (markIfCallerSaved). Refusing it outright cost a
// register on SysV, where no XMM colour is callee-saved: the fallback put a copy live beside its
// source on a second caller-saved colour, a seat the spiller had counted once (math_selftest's
// main, 2026-12-14).
static bool takeLiveValueColour(ClassState& cs, VReg v, int c, ColorSet used, bool needCallee) {
    if (c < 0 || v.num() >= cs.tightValue.size() || !cs.tightValue[v.num()] || used.contains(c)) return false;
    if (needCallee && cs.callerSaved.contains(c)) {
        if (!(ColorSet::below(cs.k) - cs.callerSaved - used).empty()) return false;
        markIfCallerSaved(cs, v, c, cs.callerSaved);
    }
    return true;
}

// The colours a not-yet-coloured value holding v's value could not share with v: its forbid
// mask, and every caller-saved colour when it must be callee-saved. Value-based interference
// lets such a partner take v's colour, but only when v chose one the partner may hold, and
// v -- coloured first -- chooses for itself alone otherwise. E.g. a value in a caller-saved
// register whose copy lives across a call cannot be joined by it: one value in two
// registers, which can make a clique no spill round relieves (each one rematerializes a
// member whose copy lands back in the clique). A copy is always its source's class, so no
// class test.
static ColorSet valuePartnerForbid(const ifrules::CopyValues& values, const ValuePartners& partners,
                                   const ClassState& cs, uint32_t k, ColorSet callerSaved, VReg v) {
    if (!cs.partnerColor) return ColorSet{};
    const VReg root = values.rootOf(v);
    const auto it = partners.byRoot.find(root);
    if (it == partners.byRoot.end()) return ColorSet{};
    ColorSet forbid{};
    auto add = [&](VReg p) {
        if (p == v || !x64::isVirtualReg(p) || cs.colorOf(p) >= 0) return;
        forbid |= cs.forbidOf(p);
        if (cs.mustBeCallee(p)) forbid |= callerSaved;
    };
    add(root);
    for (VReg p : it->second) add(p);
    return forbid & ColorSet::below(k);
}

bool IntegratedSpillColor::tryColorOnce(
    const InterferenceGraph& g,
    ClassState& cs,
    const BiasAdj& biasAdj,
    const ifrules::CopyValues& values,
    bool isXmm)
{
    // One chordal greedy coloring pass over the current interference
    // graph state. The spill-emission loop calls this repeatedly with
    // renaming in between.
    cs.numColors = 0;
    std::fill(cs.colors.begin(), cs.colors.end(), -1);
    if (g.numNodes() == 0) return true;

    auto peo = maxCardinalityOrder(g);
    const uint32_t k = cs.k;
    const ColorSet palette = ColorSet::below(k);   // throws past 32 colours
    // Empty = no caller-saved info (never populated, or every colour callee-saved -- both
    // degenerate cases that take the same gracefully-no-op code paths).
    const ColorSet callerSaved = cs.callerSaved;
    const bool haveMask = !callerSaved.empty();
    const ValuePartners partners(values);

    // PHORM_PHI_COLOR_RESERVE: phi-align colour reservation. Keyed on the
    // align-ONLY hint map (set by the PhiAlignColor recolour pass), never the
    // merged preferredColors. Empty map => reservation is a no-op (pass 1 and
    // every non-recolour caller are unaffected).
    static const bool kReserve = kPhiColorReserve.asBool();
    const VRegToInt& alignHints = alignReserveFor(cs.file);
    const bool reserveActive = kReserve && !alignHints.empty();
    auto alignHintOf = [&](VReg v) -> int {
        size_t vi = v.num();
        return vi < alignHints.size() ? alignHints[vi] : -1;
    };
    if (colorTrace_ && kReserve) traceAlignHints(alignHints, isXmm);

    // Colour-decision tracing state -- MIRRORED in tryColorOnceDomWalk, which has its
    // own copy of this loop and its own pick(). Both must carry it: which colourer runs
    // depends on configuration, and instrumenting one leaves the other opaque.
    //
    // "A long-lived value did not get a volatile register" has two explanations with
    // opposite fixes: the volatiles were FREE and pick() chose otherwise (selection
    // policy; a hint fixes it), or interfering neighbours held them (occupancy; needs
    // eviction, which neither colourer can do). So the trace carries `used`, which
    // volatile colours were free, which pick() path fired, and WHO holds the volatiles.
    size_t peoIndex = 0;
    const size_t peoTotal = peo.size();

    for (VReg v : peo) {
        const size_t peoPos = peoIndex++;
        VReg holder[ColorSet::kCapacity];     // colour -> interfering neighbour holding it
        if (colorTrace_) for (VReg& h : holder) h = NO_REG;
        PickVia pickVia = PickVia::None;
        // Per-clobber-point forbidden colours, and those of them the class has.
        const ColorSet forbid = cs.forbidOf(v);
        const ColorSet forbidden = forbid & palette;

        // Reservation state for this vreg. `reserve` holding c => a co-live
        // phi affiliate `w` still needs colour c (its align hint), and `v` is
        // not a co-member of that phi class, so `pick` avoids c for `v` when an
        // alternate free colour exists. `alignHintV` is v's own phi-align colour
        // (if any): a neighbour wanting that same colour is a class-mate, not a
        // theft target, so it does not reserve against v. reserveBy[c] records
        // the forcing affiliate for the COLOR_TRACE line only.
        const int alignHintV = reserveActive ? alignHintOf(v) : -1;
        ColorSet reserve;
        VReg reserveBy[ColorSet::kCapacity];
        if (reserveActive) { for (VReg& r : reserveBy) r = NO_REG; }

        ColorSet used;
        bool overflow = false;
        int liveValueColour = -1;   // a coloured neighbour holding v's own value
        g.neighbors(v).forEachSetBit([&](size_t b) {
            if (overflow) return;
            VReg n = g.nodeReg(b);
            if (values.sameValue(n, v)) {   // overlap, one value: may share
                const int c = cs.colorOf(n);
                if (liveValueColour < 0 && c >= 0 && static_cast<uint32_t>(c) < k) liveValueColour = c;
                return;
            }
            int c = cs.colorOf(n);
            // Does interfering neighbour n carry an unsatisfied phi-align
            // need? (Evaluated regardless of whether n is coloured yet: the
            // theft happens precisely when the affiliate is still uncoloured in
            // PEO order.) A neighbour that shares v's own align colour is a
            // class-mate -- skip.
            if (reserveActive) {
                int cw = alignHintOf(n);
                if (cw >= 0 && cw < static_cast<int>(k) && cw != alignHintV
                    && c < 0) {   // n still UNCOLOURED -> it can still take cw. A
                                  // neighbour already coloured != cw has settled;
                                  // reserving cw for it just diverts v for nothing.
                    reserve.add(cw);
                    reserveBy[cw] = n;
                }
            }
            if (c < 0) return;
            if (static_cast<uint32_t>(c) >= k) { overflow = true; return; }
            used.add(c);
            // Remember WHICH neighbour occupies each colour, so the trace can name
            // what is sitting in the volatiles rather than only that they are taken.
            if (colorTrace_ && holder[c] == NO_REG) holder[c] = n;
        });
        if (overflow) return false;
        used |= forbidden;

        const int preferred = cs.preferredColorOf(v);
        const std::vector<BiasEdge>* biasPartners =
            (v.num() < biasAdj.size()) ? &biasAdj[v.num()] : nullptr;
        auto pick = [&](ColorSet taken) {
            return pickColor(v, preferred, biasPartners, cs, k, taken, reserve,
                             reserveBy, colorTrace_, pickVia);
        };

        // Live-across-CALL: prefer callee-saved first; on exhaustion
        // fall back to caller-saved + mark for SPILL/RELOAD around
        // every CALL the vreg crosses.
        const bool needCallee = haveMask && cs.mustBeCallee(v);

        int picked = -1;
        // The colour a coloured neighbour holding v's own value took, when v may hold it: the
        // dom-walk colourer's rule (DomWalkColorRun::chooseColor), the seat the spiller counted.
        if (takeLiveValueColour(cs, v, liveValueColour, used, needCallee)) {
            picked = liveValueColour;
            pickVia = PickVia::SameValue;
        }
        // A colour v's same-value partners can share, ahead of the rules below (a
        // preference: with none free they choose as before). One value in one register is
        // the seat count the spiller planned with.
        if (picked < 0 && !needCallee) {
            const ColorSet share = valuePartnerForbid(values, partners, cs, k, callerSaved, v);
            if (!share.empty()) picked = pick(used | share);
        }
        if (picked < 0 && needCallee) {
            pickCalleeSavedFirst(cs, v, used, forbidden, pick, [&] {
                used = ColorSet{};
                g.neighbors(v).forEachSetBit([&](size_t b) {
                    VReg n = g.nodeReg(b);
                    int c = cs.colorOf(n);
                    if (c < 0 || static_cast<uint32_t>(c) >= k) return;
                    used.add(c);
                });
                return true;
            }, picked);
        } else if (picked < 0) {
            picked = pick(used);
        }

        // Phi-align decision trace (COLOR_TRACE): for a vreg carrying a phi-align
        // hint, show whether it landed on the hinted colour and, if not, the
        // factor -- the hint colour was already in `used` (held by an interfering
        // neighbour), so the phi copy on this edge stays a real MOV instead of
        // coalescing to a self-move. This is the "affinity theft" that leaves
        // phi.split landing pads on the hot path.
        if (colorTrace_) {
            int h = alignHintOf(v);
            if (h >= 0) tracePhiAlignDecision(g, cs, v, k, h, used, picked, isXmm);
        }

        if (picked < 0) {
            recordColorFailure(g, cs, v, k, forbid, isXmm);
            return false;
        }
        if (colorTrace_ && isXmm) {
            fprintf(stderr, "[COLOR-XMM] v%d -> XMM%d preferred=%d forbid=0x%x\n",
                    static_cast<int>(v.num()), picked, preferred, forbid.bits);
        }
        if (colorTrace_ && !isXmm) {
            traceGprColorChoice(cs, v, k, picked, used, forbid, reserve, preferred,
                                haveMask, callerSaved, peoPos, peoTotal, pickViaName(pickVia), holder);
        }
        cs.colors[v.num()] = picked;
        if (static_cast<uint32_t>(picked) + 1 > cs.numColors) {
            cs.numColors = static_cast<uint32_t>(picked) + 1;
        }
    }
    return true;
}

// tryColorOnceDomWalk's walk over one register class: the function-wide inputs, and the
// def being coloured (set per def by colorDef).
struct DomWalkColorRun {
    IntegratedSpillColor& isc;
    CFG& cfg;
    ClassState& cs;
    const BiasAdj& biasAdj;
    const ifrules::CopyValues& values;
    const bool isXmm;
    const SsaLivenessResult& liveness;
    const RegionalLivenessResult* regional;
    AnalysisManager& am;
    Function* fn;
    const uint32_t k;
    const ColorSet callerSaved;
    const bool haveMask;
    const ColorSet palette = ColorSet::below(k);   // throws past 32 colours

    // The value being coloured, and where.
    CFGBlock* blk{};
    size_t i{};
    VReg def{};
    size_t interferePoint{};
    ColorSet used{};
    bool overflow{};
    // The colour of a live value holding the def's own value (a copy and its source), -1 for
    // none: the seat the spiller counted the two as sharing.
    int liveValueColour{-1};
    // holder[c] = the live value occupying colour c at this point. Only
    // maintained under colorTrace_; it is what lets the trace say WHAT is
    // sitting in a volatile register rather than merely that it is taken.
    VReg holder[ColorSet::kCapacity]{};
    ColorSet forbid{};
    ColorSet forbidden{};   // forbid's colours the class has
    int preferred{};
    const std::vector<BiasEdge>* biasPartners{};
    PickVia pickVia{};
    bool needCallee{};
    // Who holds each value (values' copy roots), built on first use.
    std::unique_ptr<ValuePartners> partners{};
    // Interference over whole live ranges, for exchangeForLowBank; built on first use.
    std::unique_ptr<InterferenceQuery> interference{};
    // Every value this walk has coloured: where a colour's holders are found.
    VRegList coloured{};
    int exchangeForLowBank(const Instruction& instr);
    // The most values one exchange's Kempe chain may take in: it runs only where colouring would
    // otherwise fail, and each member scans the holders of two colours.
    static constexpr size_t kKempeChainCap = 256;
    // The free colours outside `nbrForbid` fewest of the constrained neighbours `nbrs` may take.
    ColorSet leastConstrainingColours(const VRegList& nbrs, ColorSet nbrForbid);
    // The colours the def's live neighbours, early-clobber sources and sibling phis hold: `used`
    // before its forbid joins it (addDefConstraints).
    ColorSet usedByLive{};
    int relaxedCrosserFallback();

    ColorSet partnerForbidOf(VReg v) {
        if (!partners) partners = std::make_unique<ValuePartners>(values);
        return valuePartnerForbid(values, *partners, cs, k, callerSaved, v);
    }
    bool inClass(VReg v) const { return vregInFile(v, cs.file, fn); }
    // The values live where this def must not collide, from whichever
    // liveness representation was built.
    template <class F>
    void forEachLiveAfter(F&& f) const {
        forEachLiveVReg(liveness, regional, blk, interferePoint, f);
    }
    // A SETcc def: the colours of the registers read or written from the instruction that
    // sets its flags down to it (kSetccOffCompare); empty for any other def.
    ColorSet flagSources{};
    // Every colour this walk has seen held or has handed out so far. A callee-saved colour
    // outside it would cost the function a push and a pop to take.
    ColorSet takenColors{};

    // Outside a loop, the callee-saved colours nothing has taken yet: one costs the function a
    // save and a restore on every call, paid back only by work that runs once a call. In a loop
    // (the save once, the work every trip) or without clobber masks, none.
    ColorSet freshCalleeSavedOutsideLoop() const {
        return haveMask && !LoopAnalysis::isInLoop(blk) ? palette - callerSaved - takenColors : ColorSet{};
    }

    int pick(ColorSet taken) {
        if (!flagSources.empty()) {
            // Off the compare's registers, and not onto a fresh callee-saved one outside a
            // loop: that trades one MOVZX for a save and a restore on every call.
            const int c = pickColor(def, preferred, biasPartners, cs, k,
                                    taken | flagSources | freshCalleeSavedOutsideLoop(), ColorSet{}, nullptr,
                                    isc.colorTrace_, pickVia);
            if (c >= 0) return c;
        }
        return pickColor(def, preferred, biasPartners, cs, k, taken, ColorSet{}, nullptr,
                         isc.colorTrace_, pickVia);
    }
    ColorSet flagSourceColors(const Instruction& instr) const;
    template <class F>
    bool colorEntryVreg(VReg v, F&& forEachLiveCb);
    bool seedEntryLive();
    bool colorDef(CFGBlock* b, size_t at);
    void buildUsedFromLive(const Instruction& instr);
    void addEarlyClobber(VReg src);
    void addDefConstraints(const Instruction& instr);
    bool chooseColor(const Instruction& instr, int& picked);
    bool highBankFirst() const;   // the def takes 16..31 first (chooseColor)
    bool lowBankFirst() const;    // the def takes 0..15 first (chooseColor)
    void traceColorDecision(const Instruction& instr, int picked);
    void captureFailingClique();
    void noteColorFailure(const Instruction& instr);
    void traceDomPick(int picked);
};

// The dom-walk colors instruction defs in dom-pre-order. Some virtual
// vregs are live-in to the entry block without any def instruction:
// function parameters (fn->paramVirtRegs) and the hidden return-pointer
// (fn->hiddenRetPtrVReg). They dominate every program point in the
// function, so they must be colored first. (InterferenceGraph::build
// discovers them implicitly by scanning liveBefore across every block;
// the dom-walk needs to seed them explicitly.) The preferred-color
// mechanism (set by SsaPipeline from the Win64 ABI param assignment)
// steers each to its expected physreg via the same pick() logic.
template <class F>
bool DomWalkColorRun::colorEntryVreg(VReg v, F&& forEachLiveCb) {
    if (!x64::isVirtualReg(v) || !inClass(v) || (cs.colorOf(v) >= 0)) return true;
    def = v;
    auto buildUsed = [&]() {
        used = ColorSet{};
        overflow = false;
        forEachLiveCb([&](VReg n) {
            if (overflow) return;
            if (n == v) return;
            if (values.sameValue(n, v)) {
                // Traced: an exclusion here is a colour SHARED across a live
                // range, and only the copy roots say why the two count as one
                // value -- the verifier reads the same relation and disagrees
                // exactly when it was built on different IR.
                if (isc.colorTrace_)
                    std::fprintf(stderr, "[COLOR-SAMEVAL] v%d at %s:0 shares with live v%d (c%d): "
                                 "root v%d == root v%d\n", static_cast<int>(v.num()), blockId(cfg.entry).c_str(),
                                 static_cast<int>(n.num()), cs.colorOf(n),
                                 static_cast<int>(values.rootOf(v).num()), static_cast<int>(values.rootOf(n).num()));
                return;
            }
            if (!x64::isVirtualReg(n) || !inClass(n)) return;
            int c = cs.colorOf(n);
            if (c < 0) return;
            if (static_cast<uint32_t>(c) >= k) { overflow = true; return; }
            used.add(c);
        });
    };
    buildUsed();
    if (overflow) return false;
    // Traced: the set `used` was actually built from, which is not necessarily the
    // live set the [ColorTrace] line prints (that one is read separately). A vreg
    // missing here but live there is how two live values come to share a colour.
    if (isc.colorTrace_) {
        std::string seen;
        forEachLiveCb([&](VReg n) {
            if (!x64::isVirtualReg(n) || !inClass(n)) return;
            seen += " v" + std::to_string(static_cast<int>(n.num())) + "(c" + std::to_string(cs.colorOf(n)) + ")";
        });
        std::fprintf(stderr, "[COLOR-USEDSET] v%d at %s:0 used=0x%04x from:%s\n", static_cast<int>(v.num()),
                     blockId(cfg.entry).c_str(), used.bits, seen.c_str());
    }
    forbidden = cs.forbidOf(v) & palette;
    used |= forbidden;
    preferred = cs.preferredColorOf(v);
    biasPartners =
        (v.num() < biasAdj.size()) ? &biasAdj[v.num()] : nullptr;
    pickVia = PickVia::None;
    needCallee =
        haveMask && cs.mustBeCallee(v);
    int picked = -1;
    if (needCallee) {
        if (!pickCalleeSavedFirst(cs, v, used, forbidden, [&](ColorSet t) { return pick(t); },
                                  [&] { buildUsed(); return !overflow; }, picked))
            return false;
    } else {
        // A colour v's same-value partners can share first (chooseColor's rule).
        const ColorSet share = partnerForbidOf(v);
        if (!share.empty()) picked = pick(used | share);
        if (picked < 0) picked = pick(used);
    }
    if (picked < 0) {
        if (isc.failingClique_.empty()) {
            isc.failingCliqueXmm_ = isXmm;
            isc.failingClique_.push_back(v);
            forEachLiveCb([&](VReg n) {
                if (n == v) return;
                if (!x64::isVirtualReg(n) || !inClass(n)) return;
                if (cs.colorOf(n) >= 0) {
                    isc.failingClique_.push_back(n);
                }
            });
        }
        return false;
    }
    // Same per-vreg decision trace tryColorOnce has: when this dom-walk
    // colourer is the path taken, it is the only record of which physregs
    // the allocator picks.
    if (isc.colorTrace_ && !isXmm) {
        const bool useRsp = isc.traceCfg_ && isc.traceCfg_->function
                            && isc.traceCfg_->function->useRspAddressing;
        const char* rname =
            x64::gprName(x64::gprColorToPhys(picked, useRsp));
        fprintf(stderr,
            "[COLOR-DW] v%d -> %s (c%d) | used=0x%x needCallee=%d "
            "mustCallee=%d spillAroundCall=%d\n",
            static_cast<int>(v.num()), rname, picked, used.bits, needCallee ? 1 : 0,
            cs.mustBeCallee(v) ? 1 : 0,
            cs.spillAroundCall.test(v.num()) ? 1 : 0);
    }
    cs.colors[v.num()] = picked;
    coloured.push_back(v);
    if (static_cast<uint32_t>(picked) + 1 > cs.numColors)
        cs.numColors = static_cast<uint32_t>(picked) + 1;
    return true;
}

// Seed entry-live params + hidden-ret-ptr. They're alive at every
// program point dominated by their pseudo-def at entry, so they must be
// colored before the dom-walk visits any instruction that interferes
// with them. The interference set is { other entry-live vregs } --
// exactly what's in liveBefore[entry, 0].
//
// CRITICAL: only seed params whose vreg is ACTUALLY in entry's live-in.
// High-arity functions (e.g. sum16, 16-int) load overflow stack params
// via in-block MOV_RM instructions, so those paramVirtRegs become live
// only at their MOV_RM def -- NOT at entry. Unconditionally seeding all
// 16 would over-constrain (we'd treat 16 vregs as simultaneously alive
// when peak pressure is actually 14 by virtue of the staggered loads).
// The dom-walk's instruction visit later colors them naturally at their
// MOV_RM def. Same gate for hiddenRetPtrVReg.
bool DomWalkColorRun::seedEntryLive() {
    if (!fn || !cfg.entry || !cfg.entry->reachable) return true;
    auto forEachAtEntry = [&](auto&& cb) {
        forEachLiveVReg(liveness, regional, cfg.entry, 0, cb);
    };
    auto liveAtEntry = [&](VReg v) {
        return isLiveVReg(liveness, regional, cfg.entry, 0, v);
    };
    for (VReg p : fn->paramVirtRegs) {
        if (p == NO_REG) continue;
        if (!liveAtEntry(p)) continue;
        if (!colorEntryVreg(p, forEachAtEntry)) return false;
    }
    if (fn->hiddenRetPtrVReg != NO_REG && liveAtEntry(fn->hiddenRetPtrVReg)) {
        if (!colorEntryVreg(fn->hiddenRetPtrVReg, forEachAtEntry)) return false;
    }
    return true;
}

// Colour the def at `b`[`at`]; false on a colour failure (failingClique_ captured).
bool DomWalkColorRun::colorDef(CFGBlock* b, size_t at) {
    blk = b;
    i = at;
    const auto& instrs = blk->irBlock->instructions;
    const Instruction& instr = instrs[i];
    def = InstrAccess::getDef(instr);
    if (!x64::isVirtualReg(def)) return true;
    if (!inClass(def)) return true;
    if ((cs.colorOf(def) >= 0)) return true;  // defensive: skip re-color

    // Interference point: ifrules::defInterferePoint returns the
    // program point at which liveBefore captures every value that
    // interferes with def. For ordinary instructions it's i+1
    // (immediately after the def). For parallel-copy members it's
    // the end of the contiguous PC run -- so the dst sees its
    // siblings (which only become live post-run per SsaLiveness's
    // parallel semantics). Same rule the graph build's all-pairs
    // loop captures via per-pp iteration.
    interferePoint = ifrules::defInterferePoint(instrs, i);

    buildUsedFromLive(instr);
    if (overflow) return false;
    takenColors |= used;
    // Traced: the set `used` was built from (live AFTER the def, at the
    // interference point), which is not the set the [ColorTrace] line prints.
    if (isc.colorTrace_) {
        std::string seen;
        forEachLiveAfter([&](VReg n) {
            if (!x64::isVirtualReg(n) || !inClass(n)) return;
            seen += " v" + std::to_string(static_cast<int>(n.num())) + "(c" + std::to_string(cs.colorOf(n)) + ")";
        });
        std::fprintf(stderr, "[COLOR-USEDSET] v%d at %s:%zu used=0x%04x from:%s\n",
                     static_cast<int>(def.num()), blockId(blk).c_str(), interferePoint, used.bits, seen.c_str());
    }
    addDefConstraints(instr);

    preferred = cs.preferredColorOf(def);
    biasPartners =
        (def.num() < biasAdj.size()) ? &biasAdj[def.num()] : nullptr;
    pickVia = PickVia::None;   // see [COLOR-DOM]

    // Live-across-CALL: prefer callee-saved first; on exhaustion fall
    // back to caller-saved + mark for SPILL/RELOAD around every CALL
    // the vreg crosses. Same shape as tryColorOnce.
    needCallee =
        haveMask && cs.mustBeCallee(def);

    flagSources = flagSourceColors(instr);

    int picked = -1;
    if (!chooseColor(instr, picked)) return false;
    if (picked < 0) {
        picked = exchangeForLowBank(instr);
        // A value live across a call seated by the exchange is saved around each call it crosses
        // when its seat is caller-saved, as pickCalleeSavedFirst's own fallback marks it.
        if (needCallee) {
            markIfCallerSaved(cs, def, picked, cs.callerSaved);
            CFG_DEBUG_PRINT("IntegratedAlloc", "  low-bank exchange seated v%d, live across a call, in c%d: %s\n",
                            static_cast<int>(def.num()), picked,
                            picked >= 0 && cs.callerSaved.contains(picked) ? "caller-saved, saved around each call"
                                                                           : "kept by the callee");
        }
    }
    if (picked < 0) picked = relaxedCrosserFallback();
    traceColorDecision(instr, picked);
    if (!flagSources.empty() && picked >= 0)
        CFG_DEBUG_PRINT("IntegratedAlloc", "  setcc v%d at %s:%zu: its compare's registers hold colours 0x%04x, "
                        "it took c%d (%s)\n", static_cast<int>(def.num()), blockId(blk).c_str(), i,
                        flagSources.bits, picked,
                        flagSources.contains(picked) ? "one of them: no other was free" : "off them");

    if (picked < 0) {
        captureFailingClique();
        // Computed on FAILURE, not under a debug flag. A colour failure
        // aborts the compile, so the one report the user is guaranteed
        // to see is the thrown error -- it has to carry the diagnosis
        // rather than send them back to rebuild with CFG_DEBUG on.
        if (isc.failureSummary_.empty() || cfgDebugActive()) noteColorFailure(instr);
        return false;
    }

    traceDomPick(picked);
    cs.colors[def.num()] = picked;
    coloured.push_back(def);
    takenColors.add(picked);
    if (static_cast<uint32_t>(picked) + 1 > cs.numColors) {
        cs.numColors = static_cast<uint32_t>(picked) + 1;
    }
    return true;
}

// For a GPR SETcc: the colours of every register an instruction reads or writes from the
// one that sets its flags down to it, the walk the emit prelude's A.4 makes over physical
// registers. 0 where the flags come from another block (A.4 keeps the MOVZX there too).
ColorSet DomWalkColorRun::flagSourceColors(const Instruction& instr) const {
    static const bool on = kSetccOffCompare.asBool();
    if (!on || isXmm || jccForSetccOp(instr.op) == OpRegistry::NOP) return ColorSet{};
    const auto& ins = blk->irBlock->instructions;
    ColorSet colors;
    VRegList regs;
    for (size_t j = i; j-- > 0;) {
        const Instruction& w = ins[j];
        regs.clear();
        InstrAccess::getUses(w, regs);
        regs.push_back(InstrAccess::getDef(w));
        for (VReg r : regs) {
            if (r == NO_REG || !x64::isVirtualReg(r) || !inClass(r)) continue;
            const int c = cs.colorOf(r);
            if (c >= 0 && static_cast<uint32_t>(c) < k) colors.add(c);
        }
        if (InstrAccess::flagDefs(w, *fn) != 0) return colors;
    }
    return ColorSet{};
}

// `used` = the colours of the values live after the def, at its interference point.
void DomWalkColorRun::buildUsedFromLive(const Instruction& instr) {
    used = ColorSet{};
    overflow = false;
    liveValueColour = -1;
    if (isc.colorTrace_) for (VReg& h : holder) h = NO_REG;
    forEachLiveAfter([&](VReg n) {
        if (overflow) return;
        if (n == def) return;
        if (values.sameValue(n, def)) {
            const int c = cs.colorOf(n);
            if (liveValueColour < 0 && c >= 0 && static_cast<uint32_t>(c) < k) liveValueColour = c;
            if (isc.colorTrace_) {
                const Function::VRegType td = fn->typeOf(def);
                const Function::VRegType tn = fn->typeOf(n);
                std::fprintf(stderr, "[COLOR-SAMEVAL] v%d at %s:%zu shares with live v%d (c%d): "
                             "root v%d == root v%d; def %s types v%d:%s%u v%d:%s%u\n",
                             static_cast<int>(def.num()), blockId(blk).c_str(), i, static_cast<int>(n.num()), cs.colorOf(n),
                             static_cast<int>(values.rootOf(def).num()), static_cast<int>(values.rootOf(n).num()),
                             renderInstr(instr).c_str(),
                             static_cast<int>(def.num()), td.known ? (td.isSigned ? "i" : "u") : "?",
                             (unsigned)td.bytes,
                             static_cast<int>(n.num()), tn.known ? (tn.isSigned ? "i" : "u") : "?",
                             (unsigned)tn.bytes);
            }
            return;
        }
        if (!x64::isVirtualReg(n) || !inClass(n)) return;
        int c = cs.colorOf(n);
        if (c < 0) return;
        if (static_cast<uint32_t>(c) >= k) { overflow = true; return; }
        used.add(c);
        if (isc.colorTrace_ && holder[c] == NO_REG) holder[c] = n;
    });
}

// ARITH_RM early-clobber via the shared rule. Adds the colors of
// rs2/rs3 to `used` even when they die at this instr (so they
// aren't in liveAfter) -- the 2-addr lowering's `mov rd, rs1`
// would clobber them. Same source list the graph builder uses.
void DomWalkColorRun::addEarlyClobber(VReg src) {
    if (!x64::isVirtualReg(src) || !inClass(src)) return;
    int c = cs.colorOf(src);
    if (c < 0 || static_cast<uint32_t>(c) >= k) return;
    used.add(c);
}

// The colours the def may not take beyond the live set's: early-clobber sources, sibling
// phis, and its per-clobber-point forbid mask.
void DomWalkColorRun::addDefConstraints(const Instruction& instr) {
    ifrules::forEachEarlyClobberSource(instr, [&](VReg src) { addEarlyClobber(src); });

    // Phi-sibling forbidden colours. All PHI results in a block
    // are one block-entry parallel copy: each incoming edge
    // carries one copy per phi into that phi's register. Two
    // phis sharing a register make that copy ill-formed -- both
    // target the same dest, and SSA-destruction keeps a
    // different one per edge, corrupting the live phi with a
    // sibling's value. Live sibling phis are separated by the
    // co-live liveness scan above, but a DEAD sibling phi (no
    // uses) never enters any live set -- the live-set-based
    // `used` can't see it. The graph builder handles this via an
    // explicit dead-def edge set the dom-walk colorer doesn't
    // consult, so forbid earlier-colored sibling phis directly
    // (phis color top-to-bottom; the dead one is colored first
    // and is visible here via colorOf). E.g. a full unroll's dead
    // loop-index merge phi must not alias the live reduction phi.
    if (instr.op == OpRegistry::PHI) {
        for (const Instruction& sib : blk->irBlock->instructions) {
            if (&sib == &instr) continue;
            if (sib.op != OpRegistry::PHI) continue;
            VReg sd = sib.rd;
            if (!x64::isVirtualReg(sd) || !inClass(sd)) continue;
            int c = cs.colorOf(sd);
            if (c < 0 || static_cast<uint32_t>(c) >= k) continue;
            used.add(c);
        }
    }

    // Per-clobber-point forbidden colours -- same as tryColorOnce.
    usedByLive = used;
    forbid = cs.forbidOf(def);
    forbidden = forbid & palette;
    used |= forbidden;
}

// The colour for the def, `picked` (-1: none free); false when a rebuild of the live set
// overflows the class.
bool DomWalkColorRun::chooseColor(const Instruction& instr, int& picked) {
    // Re-apply the ARITH_RM clobber on rebuild too (needCallee path).
    auto reapplyArithRm = [&]() {
        ifrules::forEachEarlyClobberSource(instr, [&](VReg src) { addEarlyClobber(src); });
    };

    // SOFT preference for a value the refinement RELAXED (it crosses a
    // call, so it carries a narrow forbid, but is no longer under the
    // blanket callee-saved rule). Such a value is long-lived by
    // construction -- it spans the call and usually the loop -- and
    // `pick`'s fallback is smallest-free, which has no notion of live
    // range length. So one crosser takes a volatile that a dozen
    // short-lived values would otherwise have recycled through (measured:
    // the volatiles are not full, they are BLOCKED by a few long-lived
    // occupants).
    //
    // The relaxation keeps a volatile LEGAL, which is what makes the masks
    // worth having, while callee-saved becomes PREFERRED: a soft hint over
    // the hard constraint. No spillAroundCall marking here: unlike the hard
    // path, landing on a caller-saved register is legal for this value
    // either way.
    //
    // Keyed on the REASON, not on "has a forbid mask": a value can carry a forbid
    // without crossing any call -- an indirect call's target is barred from R11 and
    // the argument registers by its own operand rule and dies AT the call. Treated as
    // a crosser, such a target can take a callee-saved seat a loop needs while a
    // volatile is free. Relaxed crossers exist only for GPR: the refinement is GPR-only.
    static const bool preferCalleeCrossers = kPreferCalleeCrossers.asBool();
    static const bool preferCalleeByReason = kPreferCalleeByReason.asBool();
    auto isRelaxedCrosser = [&](VReg v) -> bool {
        if (!preferCalleeByReason) return !cs.forbidOf(v).empty();
        if (cs.file != RegFile::GPR) return false;
        if (cs.forbidReason.empty()) {
            // Nothing staged at all (a colourer run on its own): no forbid, so no crosser.
            // A forbid WITH no reason is a staging site that dropped the provenance.
            if (cs.forbidOf(v).empty()) return false;
            throw std::runtime_error(
                "IntegratedSpillColor: GPR forbid provenance unrecorded -- every "
                "staging site passes buildAcrossCallConstraints' reasonGpr");
        }
        return v.num() < cs.forbidReason.size() &&
               (cs.forbidReason[v.num()] & FORBID_ACROSS_CALL) != 0;
    };
    const bool preferCalleeSoft =
        preferCalleeCrossers && !needCallee && isRelaxedCrosser(def);

    // SCARCITY: an unconstrained value should spend the colours its
    // neighbours CANNOT use.
    //
    // A value with no forbid mask may take any of the k registers, so
    // `pick`'s smallest-free fallback happily consumes one out of the
    // pool that constrained neighbours depend on. Once a refinement
    // gives some neighbours a narrow forbid (they cross a call that
    // clobbers only a few registers), the registers inside that forbid
    // are worthless to those neighbours and are exactly what an
    // unconstrained value should take first.
    //
    // Skipping this loses cliques that ARE colourable, which is a hard
    // allocation failure rather than a quality loss: at k=14, ten values
    // allowed 11 registers plus two allowed all 14 is satisfiable only if
    // the two sit on the 3 registers the ten are forbidden. Smallest-free
    // puts them inside the 11 instead, and the tenth constrained value
    // then has nowhere to go.
    //
    // On the forced retry a CONSTRAINED def gets the same redirect. A value that
    // crosses a call somewhere carries a narrow forbid and a soft callee-saved
    // preference, and can take the callee-saved seats that asm-pinned neighbours
    // need while volatiles it could use are free. The failure proved the ordinary
    // order insufficient, so the retry spends what the neighbours cannot use.
    //
    // Within the redirect the def takes the least constraining colour (GCC's assign_hard_reg
    // costs a register by the conflicting allocnos that want it): the one the fewest constrained
    // neighbours still to be coloured may take. A colour only some of them are forbidden may be
    // the one another needs: in sin_fast's lane loop at v4, nine free phis took xmm0..8, forbidden
    // to the values crossing the lane call, and left their sibling, a phi held below 16, no colour
    // while xmm16..31 stood empty.
    ColorSet nbrForbid;
    VRegList counted;
    if (!needCallee && (forbid.empty() || isc.scarcityForce_)) {
        // Also count the constrained neighbours that still NEED a colour.
        // Applied unconditionally the preference costs a coalesce at every
        // def that merely has a constrained neighbour (measured: a 4.16% ->
        // 2.58% loss of a callpress win). It is only worth a coalesce when
        // the shared pool is actually about to starve.
        uint32_t constrainedUncoloured = 0;
        auto scanNbr = [&](VReg n) {
            if (n == def || !x64::isVirtualReg(n) || !inClass(n)) return;
            const ColorSet nf = cs.forbidOf(n);
            if (nf.empty()) return;
            if (std::find(counted.begin(), counted.end(), n) != counted.end()) return;
            counted.push_back(n);
            nbrForbid |= nf;
            if (cs.colorOf(n) < 0) ++constrainedUncoloured;
        };
        forEachLiveAfter(scanNbr);
        // A phi's siblings are its neighbours too: the block's phis take their values at once, so
        // all are live together, but one defined below this one is not yet in the live set. Unseen,
        // regex_native._dfa_run_at's unconstrained phi took the last register two call-crossing
        // siblings below it could use (2026-12-14).
        if (instr.op == OpRegistry::PHI)
            for (const Instruction& sib : blk->irBlock->instructions)
                if (sib.op == OpRegistry::PHI) scanNbr(sib.rd);
        nbrForbid &= palette;

        // Colours the constrained neighbours can still take. Taking one
        // for this def leaves freeInPool - 1 of them, so redirect only
        // when that would not cover the neighbours still to be coloured.
        if (!nbrForbid.empty()) {
            const uint32_t freeInPool = static_cast<uint32_t>((palette - nbrForbid - used).count());
            if (freeInPool > constrainedUncoloured && !isc.scarcityForce_)
                nbrForbid = ColorSet{};
        }
    }

    // A live value already holding the def's value has a colour: take it, ahead of every hint,
    // where the def is live at a point at k (markTightValues). There the spiller counted the two
    // as one seat (pressure-copy-values), so a second colour is a register it never budgeted:
    // banded.dsbmv's copy of a loop phi, drawn to the colour of the phis it feeds while its
    // source stayed live, left a reload with no register (2026-12-14). Elsewhere the hints
    // choose, which saves a loop's back edge its move.
    if (isc.colorTrace_ && liveValueColour >= 0)
        std::fprintf(stderr, "[COLOR-SAMEVAL-RULE] v%d c%d: tight=%d used=%d forbidden=%d needCallee=%d "
                     "calleeFree=0x%x reason=0x%x\n",
                     static_cast<int>(def.num()), liveValueColour,
                     def.num() < cs.tightValue.size() && cs.tightValue[def.num()] ? 1 : 0,
                     used.contains(liveValueColour) ? 1 : 0, forbidden.contains(liveValueColour) ? 1 : 0,
                     needCallee ? 1 : 0, (ColorSet::below(cs.k) - cs.callerSaved - used).bits,
                     def.num() < cs.forbidReason.size() ? cs.forbidReason[def.num()] : 0u);
    if (takeLiveValueColour(cs, def, liveValueColour, used, needCallee)) {
        picked = liveValueColour;
        pickVia = PickVia::SameValue;
        return true;
    }

    // A colour the def's same-value partners can share, ahead of every preference below (a
    // preference: with none free the rules below choose as before). One value in one
    // register is the seat count the spiller planned with.
    if (!needCallee) {
        const ColorSet share = partnerForbidOf(def);
        if (!share.empty()) {
            picked = pick(used | share);
            if (picked >= 0) return true;
        }
    }

    if (needCallee) {
        auto rebuild = [&] {
            buildUsedFromLive(instr);
            if (overflow) return false;
            reapplyArithRm();
            return true;
        };
        if (!pickCalleeSavedFirst(cs, def, used, forbidden, [&](ColorSet t) { return pick(t); },
                                  rebuild, picked))
            return false;
        if (picked >= 0) pickVia = PickVia::CalleeSaved;   // the rule, whichever sub-rule chose inside it
    } else if (!nbrForbid.empty()) {
        // Ahead of the soft callee-saved preference: that one is quality, this
        // one is whether the neighbours can be coloured at all.
        //
        // Restricting only the smallest-free tie-break is not enough: the
        // BIAS rule can spend the scarce pool before the tie-break runs, so
        // coalescing has to yield here.
        //
        // Losing a coalesce costs one move; losing the pool costs a spill
        // or the whole allocation. `pick` still consults the
        // preferred hint first WITHIN the restricted set, and the
        // unrestricted fallback keeps every colour legal, so this narrows
        // preference only, never legality.
        const char* tier = "a least constraining colour";
        picked = pick(used | (palette - leastConstrainingColours(counted, nbrForbid)));
        if (picked < 0) {
            tier = "a colour some constrained neighbour is refused";
            picked = pick(used | (palette - nbrForbid));
        }
        // Report the redirect itself, not the sub-rule that fired inside
        // the restricted set: "this def was moved off the shared pool" is
        // the fact a trace reader needs, and it makes every redirect
        // visible per decision in [COLOR-DOM] instead of only as a total.
        if (picked >= 0) {
            pickVia = PickVia::Scarcity;
        } else {
            tier = "none of the redirect's colours free: any";
            picked = pick(used);
        }
        CFG_DEBUG_PRINT("IntegratedAlloc", "  scarcity v%d took c%d: %s\n", static_cast<int>(def.num()), picked, tier);
    } else if (preferCalleeSoft) {
        // A callee-saved seat leaves the volatiles to short-lived values in a loop
        // (register_preferences.md, findings 13-14). Outside a loop a fresh one only adds a
        // save and a restore per call while volatiles the crossed calls leave alone are free:
        // fwd_n's nine words across det3_n took six fresh ones, 768 -> 915 us.
        static const bool freshOnlyInLoops = kPreferCalleeFreshInLoops.asBool();
        const ColorSet fresh = freshOnlyInLoops ? freshCalleeSavedOutsideLoop() : ColorSet{};
        picked = pick(used | callerSaved | fresh);
        if (picked < 0) {
            if (isc.colorTrace_ && !(palette - callerSaved - used).empty())
                std::fprintf(stderr, "[PREFER-CALLEE] v%d: no callee-saved seat the function already saves, "
                                     "outside a loop: a fresh one skipped (0x%x)\n",
                             static_cast<int>(def.num()), fresh.bits);
            picked = pick(used);   // volatile is still legal
        }
    } else if (highBankFirst()) {
        // 16..31 first, for a value that may hold them (highBankFirst says which and why).
        // Reported as the rule (as Scarcity is) when it seated the value in 16..31; a fallback
        // into 0..15 reports the sub-rule that chose there.
        picked = pick(used | ColorSet::below(x64::NUM_XMM_REGS));
        if (picked >= 0) pickVia = PickVia::HighBank;
        else picked = pick(used);
    } else if (lowBankFirst()) {
        // 0..15 first, its bias included, for a value with no held neighbour (lowBankFirst).
        picked = pick(used | cs.upperBank());
        if (picked >= 0) pickVia = PickVia::LowBank;
        else picked = pick(used);
    } else {
        picked = pick(used);
    }
    return true;
}

// A 64-byte value on a 32-register file takes 16..31 first: its ops are EVEX whatever register it
// holds, so they cost it nothing, and 0..15 are all a value held below 16 (D7: a scalar, an op
// with no EVEX form) may take. Smallest-free spends them first: sin_fast's lane calls at 512
// bits found the loop's zmm values in the low bank and coloured on a retry.
// Not for one with no value held below 16 live beside it (ClassState::lowNeighbour): it takes no
// seat such a value needs, and in 16..31 it would take one from a value that does have one.
bool DomWalkColorRun::highBankFirst() const {
    if (cs.file != RegFile::XMM || k <= x64::NUM_XMM_REGS || !fn) return false;
    if (!cs.prefersHighBank(def)) return false;
    const Function::VRegType t = fn->typeOf(def);
    return t.known && t.bytes == 64;
}

// A value with no value held below 16 live beside it takes 0..15 first, its bias included, in a
// function where some value has one: a colour in 16..31 is worth nothing to it, and a neighbour
// may need that seat. math_array.atan2 at v4/512: two loop phis that died before the lane region
// took c23 / c24 by bias (their preheader partners had overflowed past 15), the twenty neighbour
// phis then found 14 seats in 16..31, and six fell into 0..15, where the region's held values
// then lacked one (2026-12-14). The search start (ClassState::prefersHighBank) alone does not
// reach a bias or preferred colour. A function with no neighbour keeps its coalesces.
bool DomWalkColorRun::lowBankFirst() const {
    return cs.anyLowNeighbour && !cs.prefersHighBank(def);
}

// The free colours a scarcity redirect may give the def: those the fewest of its constrained
// neighbours `nbrs` may take (only colours inside `nbrForbid`, refused to some neighbour, can
// score below all of them). Coloured neighbours count as well as those still to be coloured: a
// low-bank exchange may yet move one, and only into a colour still free. sin_fast's lane loop at
// v4/256: counting only the uncoloured, nine loop phis took c0..8 rather than 16..31, and the
// seven held values in c9..15 then had nowhere to move to seat the held phi below them.
ColorSet DomWalkColorRun::leastConstrainingColours(const VRegList& nbrs, ColorSet nbrForbid) {
    ColorSet best;
    uint32_t bestCount = UINT32_MAX;
    (nbrForbid - used).forEach([&](int c) {
        uint32_t wanting = 0;
        for (VReg n : nbrs)
            if (!cs.forbidOf(n).contains(c)) ++wanting;
        if (wanting < bestCount) {
            bestCount = wanting;
            best = ColorSet{};
        }
        if (wanting == bestCount) best.add(c);
    });
    CFG_DEBUG_PRINT("IntegratedAlloc", "  scarcity v%d: colours 0x%08x are wanted by %u of %zu constrained neighbour(s)\n",
                    static_cast<int>(def.num()), best.bits, bestCount, nbrs.size());
    return best;
}

// A RELAXED CROSSER THAT FOUND NO SEAT: a value the across-call refinement forbade its crossed
// calls' writes (refineAcrossCallConstraints) takes one of them after all, and is saved around
// each call writing it (emitSpillAroundCall brackets from the finished allocation, and the
// verifier accepts a value marked spillAroundCall). That is the fallback the value had before
// the refinement relaxed it: a must-callee value with no callee-saved seat takes a caller-saved
// one (pickCalleeSavedFirst). The spiller budgets the refined seats only at the calls it binds
// (seatsAtSite); one run less often than its loop it brackets, counting on this fallback:
// bm at v3, six values crossing sin_far's lane call (xmm0..10 written) in a cold arm, five
// seats. Colours another rule forbids stay refused. The colour, or -1.
int DomWalkColorRun::relaxedCrosserFallback() {
    const ColorSet relaxed = cs.relaxedLostOf(def) & palette;
    if (relaxed.empty()) return -1;
    const int picked = pick(usedByLive | (forbidden - relaxed));
    CFG_DEBUG_PRINT("IntegratedAlloc", "  relaxed crosser v%d found no seat outside its calls' writes 0x%08x: %s c%d\n",
                    static_cast<int>(def.num()), relaxed.bits,
                    picked >= 0 ? "takes one, saved around the calls writing it," : "none free either,", picked);
    if (picked >= 0) cs.spillAroundCall.set(def.num());
    return picked;
}

// A DEF HELD BELOW 16 THAT FOUND 0..15 FULL, on a 32-register vector file: a live value n in
// 0..15 that may use 16..31 moves to an upper colour u, and the def takes the seat c it leaves.
// u must be free over n's whole live range (colours are a value's for its whole life), or every
// value holding u that n meets must be able to take c over ITS whole range and not be live here
// (they share u, so they never meet one another): then n and they exchange, a two-colour Kempe
// interchange, from which a member barred from the other colour may step out to a third seat
// free over its range. The colour c, or -1 when no exchange exists. Which values reach a region
// needing the low bank is not known where they are coloured: onest at v4 met its loop's held
// def with sixteen loop-invariant broadcasts in 0..15 and xmm18 free -- left by a preheader
// zero that took it first-free (it was live beside fourteen held scalars) and died at the loop
// entry (2026-12-14), a colour retry and a spill; options at v4/256 needed the same with several
// holders of each free upper colour. A copy of n's own value sharing its seat moves with it;
// never a value that must be callee-saved (16..31 are caller-saved in both ABIs) or a parameter,
// never into a colour a forbid refuses.
// When the def also crosses a call that writes part of 0..15, its seats are fewer still, and n
// may move to any colour the def is refused, a low one included (where a held n may go too):
// pow_loop at v4/512, a held extract crossing pow_special (xmm0..9 written) found xmm10..15 held
// by loop phis that had taken them first-free while 0..9 were full, and 0..9 had emptied since.
// The upper bank is tried first.
int DomWalkColorRun::exchangeForLowBank(const Instruction& instr) {
    const ColorSet upper = cs.upperBank();
    if (!isXmm || upper.empty() || !kLowNeighbourBank.asBool() || (forbidden & upper) != upper) return -1;
    if (!interference)
        interference = std::make_unique<InterferenceQuery>(InterferenceQuery::build(cfg, am, cs.file));
    VRegList live;
    forEachLiveAfter([&](VReg n) {
        if (n != def && x64::isVirtualReg(n) && inClass(n)) live.push_back(n);
    });
    // An operand dying here may share the def's register, as a def reuses a dying use's register
    // anywhere, except the sources the instruction's lowering would overwrite before reading
    // (ifrules::forEachEarlyClobberSource): those count as live here. options at v4/256 needed
    // the def's own dying operand moved (Fable, 2026-12-14).
    // So do the def's forced partners (its early-clobber sources and sibling phis, a dead one
    // included, which no live set holds): the def may share a colour with none of them.
    VRegList constrained = live;
    auto addConstrained = [&](VReg s) {
        if (s != def && x64::isVirtualReg(s) && inClass(s) &&
            std::find(constrained.begin(), constrained.end(), s) == constrained.end())
            constrained.push_back(s);
    };
    ifrules::forEachEarlyClobberSource(instr, addConstrained);
    interference->forEachForcedPartner(def, addConstrained);
    auto isConstrained = [&](VReg v) {
        return std::find(constrained.begin(), constrained.end(), v) != constrained.end();
    };
    // The colours n may move to: 16..31, then the low ones the def is refused.
    std::vector<int> targets;
    for (uint32_t u = x64::NUM_XMM_REGS; u < k; ++u) targets.push_back(static_cast<int>(u));
    for (uint32_t u = 0; u < x64::NUM_XMM_REGS; ++u)
        if (forbidden.contains(static_cast<int>(u))) targets.push_back(static_cast<int>(u));
    const VRegSet fixedSeat = unreseatableValues(fn);
    // The coloured values by colour: a chain only ever looks at the holders of its two colours.
    std::vector<VRegList> byColour(k);
    for (VReg w : coloured) {
        const int cw = cs.colorOf(w);
        if (cw >= 0 && static_cast<uint32_t>(cw) < k) byColour[static_cast<size_t>(cw)].push_back(w);
    }
    // Plain interchanges first, over every n and u; step-outs only when none exists. A step-out
    // takes a third seat a later def may need: options at v4/256 (2026-12-20), tried pair by
    // pair, moved two held reloads into c15 for v4879, where a plain interchange further along
    // the list existed, and v4902 then found its only exchange blocked by them in c15.
    for (const bool stepOut : {false, true})
    for (VReg n : live) {
        const int c = cs.colorOf(n);
        if (c < 0 || upper.contains(c) || forbidden.contains(c)) continue;
        if (cs.mustBeCallee(n)) continue;
        for (const int uc : targets) {
            if (cs.forbidOf(n).contains(uc)) continue;
            // The Kempe chain of n in colours c and u: n, every value of the other colour that a
            // member meets (by liveness or a forced edge), and so on. Exchanging c and u across
            // it keeps every pair apart that was apart, so it is a colouring again, provided each
            // member may take its new colour and none but n is live here (one holding u would
            // take c, the def's seat). One level of it (n and the holders of u it meets) was the
            // whole exchange before: sin_fast's lane loop at v4/256 needed a holder of xmm1 moved
            // whose new seat xmm10 another value held further along.
            // A copy of a member's own value sharing its colour where they overlap moves with it:
            // the spiller counted the two as one seat there (takeLiveValueColour), and left
            // behind it would hold a second register.
            // A member barred from the other colour may instead leave the chain for a third seat
            // free over its whole range, with the copies of its value sharing its seat; it then
            // meets no member, so the interchange stays a colouring. onest at v4 (2026-12-20):
            // each broadcast's chain reached a held reload in c0, two instructions long, barred
            // from c17 while most of 0..15 stood empty along it. LLVM's evicted interval likewise
            // takes any free register of its class (RAGreedy tryEvict, tryLastChanceRecoloring).
            VRegList chain{n};
            std::vector<std::pair<VReg, int>> escaped;
            VReg blocker{};
            const char* refused = nullptr;
            auto inChain = [&](VReg w) { return std::find(chain.begin(), chain.end(), w) != chain.end(); };
            auto escapedTo = [&](VReg w) {
                for (const auto& e : escaped)
                    if (e.first == w) return e.second;
                return -1;
            };
            // The seat a and its seat-sharing copies may all take, or -1.
            auto escapeSeat = [&](VReg a, int from, VRegList& group) -> int {
                group = {a};
                for (VReg w : byColour[static_cast<size_t>(from)])
                    if (w != a && values.sameValue(a, w) && interference->interferes(a, w)) {
                        if (inChain(w)) return -1;
                        group.push_back(w);
                    }
                for (VReg g : group)
                    if (cs.mustBeCallee(g) || fixedSeat.count(g)) return -1;
                auto fits = [&](int t) {
                    if (t == c || t == uc || !palette.contains(t)) return false;
                    for (VReg g : group) {
                        if (cs.forbidOf(g).contains(t)) return false;
                        for (VReg w : byColour[static_cast<size_t>(t)])
                            if (!inChain(w) && interference->interferes(g, w)) return false;
                        for (const auto& e : escaped)
                            if (e.second == t && interference->interferes(g, e.first)) return false;
                        bool partnerHolds = false;
                        interference->forEachForcedPartner(g, [&](VReg w) {
                            if (cs.colorOf(w) == t || escapedTo(w) == t) partnerHolds = true;
                        });
                        if (partnerHolds) return false;
                    }
                    return true;
                };
                const int pref = cs.preferredColorOf(a);
                if (pref >= 0 && static_cast<uint32_t>(pref) < k && fits(pref)) return pref;
                for (uint32_t t = 0; t < k; ++t)
                    if (fits(static_cast<int>(t))) return static_cast<int>(t);
                return -1;
            };
            for (size_t q = 0; q < chain.size() && !refused; ++q) {
                const VReg a = chain[q];
                if (escapedTo(a) >= 0) continue;
                const int from = cs.colorOf(a);
                const int to = from == c ? uc : c;
                blocker = a;
                if (isConstrained(a) && from == uc) refused = "a member holding u is live here";
                else if (cs.forbidOf(a).contains(to) && !stepOut) refused = "a chain member may not take the other colour";
                else if (cs.forbidOf(a).contains(to)) {
                    VRegList group;
                    const int t = escapeSeat(a, from, group);
                    if (t < 0) {
                        refused = "a chain member may not take the other colour, nor a seat free over its range";
                        break;
                    }
                    CFG_DEBUG_PRINT("IntegratedAlloc", "  low-bank exchange for v%d: v%d c%d may not take c%d, takes c%d "
                                    "(free over its range, %zu value(s))\n",
                                    static_cast<int>(def.num()), static_cast<int>(a.num()), from, to, t, group.size());
                    for (VReg g : group) {
                        escaped.emplace_back(g, t);
                        if (!inChain(g)) chain.push_back(g);
                    }
                    continue;
                }
                else if (cs.mustBeCallee(a)) refused = "a chain member must be callee-saved";
                else if (fixedSeat.count(a)) refused = "a chain member may not be re-seated (a parameter)";
                if (refused) break;
                auto join = [&](VReg w) {
                    if (w != a && cs.colorOf(w) == to && !inChain(w)) chain.push_back(w);
                };
                for (VReg w : byColour[static_cast<size_t>(to)])
                    if (w != a && !inChain(w) && interference->interferes(a, w)) join(w);
                interference->forEachForcedPartner(a, join);
                for (VReg w : byColour[static_cast<size_t>(from)])
                    if (w != a && !inChain(w) && values.sameValue(a, w) && interference->interferes(a, w))
                        chain.push_back(w);
                if (chain.size() > kKempeChainCap) refused = "the chain is longer than the cap";
            }
            // The def takes c: no value it may not share a colour with may keep c.
            if (!refused)
                for (VReg w : constrained)
                    if (!inChain(w) && cs.colorOf(w) == c) {
                        blocker = w;
                        refused = "a value live here keeps the seat";
                        break;
                    }
            if (refused) {
                CFG_DEBUG_PRINT("IntegratedAlloc", "  low-bank exchange for v%d%s: v%d c%d -> c%d refused: %s (v%d)\n",
                                static_cast<int>(def.num()), stepOut ? " (step-outs)" : "",
                                static_cast<int>(n.num()), c, uc, refused, static_cast<int>(blocker.num()));
                continue;
            }
            CFG_DEBUG_PRINT("IntegratedAlloc", "  low-bank exchange for v%d: v%d c%d -> c%d, a chain of %zu exchanging c%d and c%d\n",
                            static_cast<int>(def.num()), static_cast<int>(n.num()), c, uc, chain.size(), c, uc);
            for (VReg a : chain) {
                const int t = escapedTo(a);
                cs.colors[a.num()] = t >= 0 ? t : cs.colorOf(a) == c ? uc : c;
                if (t >= 0) {
                    takenColors.add(t);
                    if (static_cast<uint32_t>(t) + 1 > cs.numColors) cs.numColors = static_cast<uint32_t>(t) + 1;
                }
            }
            takenColors.add(uc);
            if (static_cast<uint32_t>(uc) + 1 > cs.numColors) cs.numColors = static_cast<uint32_t>(uc) + 1;
            return c;
        }
    }
    return -1;
}

// PHORM_COLOR_TRACE=<fn-substr> : per-def coloring decision with the
// colored live set the decision was made against. The single most
// decisive datum for a same-color miscompile -- shows whether a
// conflicting vreg was absent from liveness (liveness bug) or
// present-but-uncolored (ordering bug) at this def's interfere point.
void DomWalkColorRun::traceColorDecision(const Instruction& instr, int picked) {
    if (colorTraceName().empty() || !fn ||
        std::string(fn->name.c_str()).find(colorTraceName()) == std::string::npos) return;
    std::string liveStr;
    auto dumpLive = [&](VReg n) {
        if (n == def || !x64::isVirtualReg(n) || !inClass(n)) return;
        liveStr += " v" + std::to_string(static_cast<int>(n.num())) +
                   "(c" + std::to_string(cs.colorOf(n)) + ")";
    };
    forEachLiveAfter(dumpLive);
    fprintf(stderr, "[ColorTrace] %s: v%d -> c%d via=%s at %s:%zu (%s); live:%s\n",
            fn->name.c_str(), static_cast<int>(def.num()), picked, pickViaName(pickVia),
            blockId(blk).c_str(), i,
            renderInstr(instr).c_str(), liveStr.c_str());
}

// Capture failing clique = { def } u (liveAfter & colored).
// Semantically identical to tryColorOnce's
// { v } u (g.neighbors(v) & colored): those ARE the
// interfering already-colored values at v's def program point.
// spillRoundLiveVictim consumes failingClique_ by vreg only,
// no graph traversal.
void DomWalkColorRun::captureFailingClique() {
    if (!isc.failingClique_.empty()) return;
    isc.failingCliqueXmm_ = isXmm;
    isc.failingClique_.push_back(def);
    forEachLiveAfter([&](VReg n) {
        if (n == def) return;
        if (!x64::isVirtualReg(n) || !inClass(n)) return;
        if (cs.colorOf(n) >= 0) isc.failingClique_.push_back(n);
    });
}

// The failure report: the first one is kept as failureSummary_, the error the
// compile throws; every one under CFG_DEBUG.
void DomWalkColorRun::noteColorFailure(const Instruction& instr) {
    // SATURATED or not. "k=15 forbid=0x7" alone cannot separate
    // REAL pressure (every colour genuinely occupied, so the answer
    // is to spill) from a colouring/ordering GAP (colours free and
    // pick() refused anyway, so the answer is in the colourer).
    // tryColorOnce's failure carries that verdict via its
    // nonadjacent-pairs count; this is the dom-walk path's.
    ColorSet occupied;
    size_t nLive = 0;
    auto noteLive = [&](VReg n) {
        if (n == def || !x64::isVirtualReg(n) || !inClass(n)) return;
        const int c = cs.colorOf(n);
        if (c < 0 || static_cast<uint32_t>(c) >= k) return;
        occupied.add(c);
        ++nLive;
    };
    forEachLiveAfter(noteLive);
    const unsigned nOcc = static_cast<unsigned>(occupied.count());
    const unsigned nBlocked = static_cast<unsigned>(((occupied | forbid) & palette).count());
    // NAME the forbidden registers (forbiddenRegNames).
    const bool fUseRsp = fn && fn->useRspAddressing;
    const std::string forbidNames = forbiddenRegNames(forbid, k, fUseRsp, cs.file);
    const char* verdict =
        nBlocked >= k
            ? "SATURATED: real pressure, the spiller should have "
              "freed one more here"
            : "GAP: colours were FREE and the colourer still "
              "refused, so this is a colourer/ordering defect";
    // The DEFINING INSTRUCTION, because "v262" alone says
    // nothing about what kind of value is stuck -- a phi, a call
    // result and a reload each point at a different culprit, and
    // that is the first thing anyone reading this asks.
    std::string defText = renderInstr(instr);
    if (defText.size() > 60) defText.resize(60);

    // WHO IS HOLDING THE REGISTERS. A count says the file is
    // full; the occupants say WHY, because "twelve phis" and
    // "twelve reloads" are different bugs. Rendered, capped, and
    // only built on the failure path.
    VRegMap<const Instruction*> defOfLive;
    for (auto& b2 : cfg.blocks) {
        if (!b2->reachable || !b2->irBlock) continue;
        for (const Instruction& in2 : b2->irBlock->instructions) {
            VReg d2 = InstrAccess::getDef(in2);
            if (d2 != NO_REG) defOfLive.emplace(d2, &in2);
        }
    }
    std::string holders;
    size_t shown = 0;
    auto noteHolder = [&](VReg n) {
        if (n == def || !x64::isVirtualReg(n) || !inClass(n)) return;
        const int c = cs.colorOf(n);
        if (c < 0 || static_cast<uint32_t>(c) >= k) return;
        if (shown >= 8) return;
        auto dit = defOfLive.find(n);
        std::string opTxt = "?";
        if (dit != defOfLive.end()) {
            opTxt = renderInstr(*dit->second);
            const size_t sp2 = opTxt.find(' ');
            if (sp2 != std::string::npos) opTxt.resize(sp2);
        }
        if (!holders.empty()) holders += ", ";
        // A vector colour is the register's number (xmm<c>); a GPR colour maps through the
        // allocation order.
        holders += "v" + std::to_string(static_cast<int>(n.num())) + ":" +
                   (cs.file == RegFile::XMM ? "xmm" + std::to_string(c)
                                            : std::string(x64::gprName(x64::gprColorToPhys(c, fn && fn->useRspAddressing)))) +
                   "(" + opTxt + ")";
        ++shown;
    };
    forEachLiveAfter(noteHolder);
    const size_t loopDepth = LoopAnalysis::loopDepth(blk);
    // WHY those registers are out, not just which. Without this
    // the reader gets a register list and no rule to act on.
    const uint32_t why =
        (def.num() < cs.forbidReason.size())
            ? cs.forbidReason[def.num()] : 0u;
    std::string whyText;
    if (why & FORBID_ACROSS_CALL)
        whyText = "it is live across a CALL and barred from the registers "
                  "that callee actually clobbers";
    if (why & FORBID_ACROSS_CLOBBER) {
        if (!whyText.empty()) whyText += " and ";
        whyText += "it is live ACROSS an instruction that writes them "
                   "(a shift's RCX, an asm block's pins, or a call's "
                   "argument/return registers)";
    }
    if (why & FORBID_OPERAND) {
        if (!whyText.empty()) whyText += " and ";
        whyText += "its defining instruction pins or refuses that operand's "
                   "register";
    }
    if (why & FORBID_LOW_BANK) {
        if (!whyText.empty()) whyText += " and ";
        whyText += "it is held below 16 (a scalar, or an op with no EVEX form at its "
                   "width), so 16..31 are not its";
    }
    if (why & FORBID_RETURN_PAIR) {
        if (!whyText.empty()) whyText += " and ";
        whyText += "it is live while a call's pair return waits in XMM0:XMM1";
    }
    if (whyText.empty()) {
        char rb[128];
        std::snprintf(rb, sizeof(rb),
            "the reason table has no entry for it (table size %zu, v%d)",
            cs.forbidReason.size(), static_cast<int>(def.num()));
        whyText = rb;
    }
    char buf[1400];
    std::snprintf(buf, sizeof(buf),
        "%s value v%d (defined by `%s`) could not be assigned a register "
        "at %s:%zu (loop depth %zu). %u registers exist; %zu live value(s) "
        "already occupy %u of them [%s]; a further %u are forbidden for this "
        "value (%s) because %s; %u of %u unavailable. "
        "The spiller trims residency against all %u registers, but this "
        "value can only use %u of them, so a value carrying forbidden "
        "registers needs its own budget. %s",
        cs.file == RegFile::XMM ? "Vector" : cs.file == RegFile::MASK ? "Mask" : "Integer",
        static_cast<int>(def.num()), defText.c_str(),
        blockId(blk).c_str(), i, loopDepth,
        k, nLive, nOcc, holders.empty() ? "-" : holders.c_str(),
        nBlocked - nOcc, forbidNames.empty() ? "none" : forbidNames.c_str(),
        whyText.c_str(),
        nBlocked, k,
        k, k - (nBlocked - nOcc), verdict);
    if (isc.failureSummary_.empty()) isc.failureSummary_ = buf;
    CFG_DEBUG_PRINT("IntegratedAlloc", "  [color-fail] %s\n", buf);
    if (cfgDebugActive()) {
        // Every live value at the point, uncapped, and the block it is
        // in: whether each one is really live THERE is the question.
        // With each one's colour and, on a 32-register vector file, whether it is held below 16
        // (`low`: forbidden 16..31) -- whether the low bank's sixteen seats went to values that
        // needed them.
        std::string all;
        auto noteAll = [&](VReg n) {
            if (n == def || !x64::isVirtualReg(n) || !inClass(n)) return;
            all += " v" + std::to_string(static_cast<int>(n.num())) + "(c" + std::to_string(cs.colorOf(n));
            if (cs.heldBelow16(n)) all += ",low";
            all += ")";
        };
        forEachLiveAfter(noteAll);
        CFG_DEBUG_PRINT("IntegratedAlloc", "  [color-fail] live at %s:%zu:%s\n",
                        blockId(blk).c_str(), i, all.c_str());
        const InstrVec& bi = blk->irBlock->instructions;
        for (size_t j = 0; j < bi.size(); ++j)
            CFG_DEBUG_PRINT("IntegratedAlloc", "  [color-fail]   %s[%zu] %s\n",
                            j == i ? ">" : " ", j, renderInstr(bi[j]).c_str());
    }
}

// The [COLOR-DOM] trace of the colour the def took.
void DomWalkColorRun::traceDomPick(int picked) {
    if (!isc.colorTrace_ || isXmm) return;
    const bool useRsp = isc.traceCfg_ && isc.traceCfg_->function
                        && isc.traceCfg_->function->useRspAddressing;
    // `vol` = the chosen register is caller-saved. Printing it makes "did a
    // call-crossing value actually get a volatile register" a single grep. It
    // cannot be inferred from needCallee: with per-callee clobber masks a
    // call-crossing value is deliberately NOT mustBeCallee, so needCallee=0
    // covers both "never crossed a call" and "crossed one that does not clobber
    // this register". spillAroundCall completes it: a volatile seat that still pays a
    // save/restore around the call is not a win.
    const int8_t pickedPhys = x64::gprColorToPhys(picked, useRsp);
    // Volatile colours, and which of them were still FREE for this vreg.
    // freeVol is the discriminator: a call-crossing value that lands on a
    // callee-saved colour while freeVol is NON-ZERO was a selection choice
    // (hintable); with freeVol == 0 the volatiles were occupied and no
    // hint can help -- that needs eviction, which this colourer lacks.
    const ColorSet vol = gprVolatileColors(k, useRsp);
    const ColorSet freeVol = vol - used;
    fprintf(stderr,
        "[COLOR-DOM] v%d -> %s (c%d) via=%s | k=%u "
        "used=0x%04x freeVol=0x%04x forbid=0x%x pref=%d "
        "needCallee=%d vol=%d spillAroundCall=%d\n",
        static_cast<int>(def.num()), x64::gprName(pickedPhys),
        picked, pickViaName(pickVia), k,
        used.bits, freeVol.bits, forbid.bits, preferred, needCallee ? 1 : 0,
        x64::isCallerSaved(pickedPhys) ? 1 : 0,
        cs.spillAroundCall.test(def.num()) ? 1 : 0);
    traceVolatileHolders("COLOR-DOM-OCC", def, vol, freeVol, holder);
}

// The dom-walk colourer (`domwalk-color`): chordal greedy coloring without an
// explicit V*V interference graph. Strict-SSA IGs are chordal (Hack/Goos IPL
// 2006), so any dom-tree traversal visiting parents before children is a
// valid PEO. We walk blocks in dom-tree pre-order; for each def at instruction
// i, the values it interferes with are exactly { v : v in liveBefore[i+1],
// v in class cls, v already colored } (v live AFTER the def is alive at the
// same program point as the new def; "already colored" follows from the
// dom-pre-order PEO -- all dom-ancestor defs precede this one). Cost:
// O(P * peakPressure) instead of O(P * numVars) + O(L^2) per point.
//
// Same cs / failingClique_ mutation surface as tryColorOnce so the outer
// spill-retry loop and spillRoundLiveVictim are unchanged.
bool IntegratedSpillColor::tryColorOnceDomWalk(
    CFG& cfg, AnalysisManager& am,
    ClassState& cs, const BiasAdj& biasAdj, const ifrules::CopyValues& values, bool isXmm)
{
    cs.numColors = 0;
    std::fill(cs.colors.begin(), cs.colors.end(), -1);

    // Required analyses. SsaLivenessAnalysis stores per-pp bitvectors in a
    // flat contiguous word buffer, so liveBefore is O(1) point query.
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!liveness || liveness->numVars == 0) return true;

    // Resolve the regional liveness once at function entry. Inner-loop calls
    // to ensureRegional() would be cheap (a shared_ptr null-check) but
    // hoisting makes the gate-on hot path branch-predictable and lets the
    // compiler inline forEachLiveVRegAt's dispatch.
    //
    // PHORM_REGIONAL_BUILD_ONLY=1 : builds regional but reads FLAT in the
    // colorer. Diagnostic to isolate build cost from read cost AND to
    // isolate consumer-side bugs : if the suite passes under
    // PHORM_REGIONAL_ALLOC=1 + PHORM_REGIONAL_BUILD_ONLY=1, the bug is in
    // the colorer's regional path. If it hangs under both, the bug is
    // elsewhere.
    const RegionalLivenessResult* regionalRaw = liveness->regionalIfEnabled(cfg, am);
    static const bool buildOnly = kRegionalBuildOnly.asBool();
    const RegionalLivenessResult* regional = buildOnly ? nullptr : regionalRaw;

    // Phi-align colour reservation is deliberately NOT applied on the
    // dom-walk path. The dom-walk only observes values LIVE at a def point, so a
    // phi affiliate defined *after* the thief is invisible here -- reservation
    // needs the explicit-IG's full symmetric edge set. Whenever reservation is
    // active (the recolour pass: skipInternalSpillPhase_ + non-empty align
    // hints) the dispatcher forces useDomWalk=false (reserveWantsExplicitIg), so
    // this path never runs with reservation on.
    DomWalkColorRun w{*this, cfg, cs, biasAdj, values, isXmm, *liveness, regional, am,
                      cfg.function, cs.k, cs.callerSaved, !cs.callerSaved.empty()};
    if (!w.seedEntryLive()) return false;

    // Iterative dom-tree pre-order walk (no recursion). cfg.entry is the
    // root; domChildren[] is materialised on CFGBlock by DominanceAnalysis.
    std::vector<CFGBlock*> domStack;
    if (cfg.entry && cfg.entry->reachable) domStack.push_back(cfg.entry);

    while (!domStack.empty()) {
        CFGBlock* blk = domStack.back();
        domStack.pop_back();
        // Push children in reverse so the leftmost child pops first -- not
        // strictly required (any pre-order is a PEO), but keeps the walk
        // deterministic and aligned with the source's block ordering.
        for (auto it = blk->domChildren.rbegin();
             it != blk->domChildren.rend(); ++it) {
            if ((*it)->reachable) domStack.push_back(*it);
        }
        if (!blk->irBlock) continue;
        const size_t N = blk->irBlock->instructions.size();
        for (size_t i = 0; i < N; ++i)
            if (!w.colorDef(blk, i)) return false;
    }
    return true;
}

// Scan the IR for the highest existing slot ID used by any SPILL or
// RELOAD. spillRoundLiveVictim mints fresh slot IDs starting at +1 so they
// don't collide with whatever BeladySpiller (or earlier integrated
// spill rounds) already allocated. SpillLower allocates concrete
// RBP-relative frame offsets from the actually-used slot set, so
// non-contiguous IDs are fine.
int32_t findMaxExistingSlot(const CFG& cfg) {
    int32_t maxSlot = -1;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& instr : blk->irBlock->instructions) {
            int32_t s;
            if (InstrAccess::slotReferenced(instr, s) && s > maxSlot) maxSlot = s;
        }
    }
    return maxSlot;
}

// A value read as PHI input `argIdx` of the phi at `phiInstrIdx` in `phiBlock`.
struct VictimPhiArgUse {
    CFGBlock* phiBlock;
    size_t phiInstrIdx;
    size_t argIdx;
};

// One spillRoundLiveVictim round: the census of defs and uses, the victim it picks, and
// the reloads / recomputes it emits.
struct LiveVictimRound {
    IntegratedSpillColor& isc;
    CFG& cfg;
    ClassState& cs;
    VRegMap<std::pair<CFGBlock*, size_t>> defSite{};
    VRegMap<std::vector<std::pair<CFGBlock*, size_t>>> regularUses{};
    VRegMap<std::vector<VictimPhiArgUse>> phiUses{};
    VRegSet alreadySpilled{};
    // The "failing point": block + idx of failingClique_[0]'s def.
    CFGBlock* failBlk{};
    size_t failIdx{};
    NextUseDistanceAnalysis* nud{};
    VRegMap<InstrVec> rematChainOf{};
    VReg victim = NO_REG;
    uint32_t bestDistance{};
    int bestUseCountFallback = -1;
    bool victimIsRemat{};
    bool victimRematFree{};   // its recompute reads no memory (a constant chain)
    int32_t slot{};
    InstrVec rematChain{};
    size_t numRegReloads{}, numRegRemats{}, numPhiReloads{}, numPhiRemats{};

    void takeCensus();
    void traceFailingClique();
    void locateFailingPoint();
    void cacheRematChains();
    bool forceStrandedVictim();
    void pickBeladyVictim();
    void emitRegularUses(VRegMinter& minter);
    void emitPhiUses(VRegMinter& minter);
    void emitSpill();
    void traceRound();
};

// Per-vreg def site and the two flavors of use sites we need to
// distinguish: regular uses (rs1/rs2/rs3/callArg-of-CALL/
// retValue/rd-of-isRdUse-op) get RELOAD before the use itself;
// PHI-arg uses get RELOAD at the predecessor's tail. A vreg can
// have both flavors simultaneously.
//
// We *exclude* SPILL itself from the regular-use scan: an existing
// SPILL with rs1=victim means the vreg is *already* memory-resident
// (BeladySpill upstream spilled it). Picking it as our victim gives
// no register-pressure relief (its register footprint is just
// def -> already-existing-SPILL) and is unsound: we'd emit a SECOND
// SPILL and rewrite the phi-arg to a fresh name, but phi_destruct's
// mem-resident handoff is wired to BeladySpill's slot/edge entries,
// not ours, so the destruct emits a register MOV of a fresh name the
// parallel-move resolver knows no slot for, and the value is lost
// (test_simd_regalloc.cpp, pressure N=16). Tracking the
// pre-existing-SPILL set inline lets the picker skip these.
void LiveVictimRound::takeCensus() {
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        CFGBlock* b = blk.get();
        auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const Instruction& I = ins[i];
            VReg d = InstrAccess::getDef(I);
            if (d != NO_REG) defSite[d] = {b, i};
            if (I.op == OpRegistry::SPILL) {
                if (I.rs1 != NO_REG) alreadySpilled.insert(I.rs1);
                continue;  // don't count as a regular use either
            }
            if (I.op == OpRegistry::PHI) {
                // PHI's `callArgs` are its phi inputs; the i-th input
                // corresponds to the i-th predecessor of this block.
                for (size_t a = 0; a < I.callArgs.size(); ++a) {
                    VReg ar = I.callArgs[a];
                    if (ar != NO_REG) {
                        phiUses[ar].push_back({b, i, a});
                    }
                }
            } else {
                VRegList uses;
                InstrAccess::getUses(I, uses);
                for (VReg u : uses) {
                    if (u != NO_REG) regularUses[u].emplace_back(b, i);
                }
            }
        }
    }
}

// DIAG: classify the failing clique each round -- PHI-def vs regular-def (phi
// input) vs already-spilled.
// Membership alone cannot tell the two failure modes apart. A member may only
// take a colour outside its own forbid mask, so a clique is colourable exactly
// when every member can be matched to a distinct allowed colour. Reporting each
// mask plus that matching separates an INFEASIBLE clique (too many constrained
// values left resident, so no colouring order could have worked -- the spiller
// owns it) from a FEASIBLE one the greedy order painted into a corner (the
// colourer owns it).
void LiveVictimRound::traceFailingClique() {
    const uint32_t kDiag = cs.k;
    const ColorSet allDiag = ColorSet::below(kDiag);
    std::vector<ColorSet> allowedOf;
    size_t physMembers = 0;
    // Each member's copy root, as value-based interference names it: two members with one
    // root hold one value and may share a register, so the clique asks for fewer colours
    // than it has members -- the count the spiller's seats use.
    const ifrules::CopyValues values = ifrules::buildCopyValues(cfg);
    VRegSet roots;
    for (VReg cv : isc.failingClique_) {
        const VReg root = values.rootOf(cv);
        roots.insert(root);
        if (root != cv)
            CFG_DEBUG_PRINT("IntegratedAlloc", "  [clique] v%d holds v%d's value\n",
                            static_cast<int>(cv.num()), static_cast<int>(root.num()));
    }
    CFG_DEBUG_PRINT("IntegratedAlloc", "  [clique] distinct values=%zu of %zu members\n",
                    roots.size(), isc.failingClique_.size());
    for (VReg cv : isc.failingClique_) {
        const char* kind = "regular-def";
        if (x64::isPhysicalIndex(cv)) kind = "param";
        else if (alreadySpilled.count(cv)) kind = "already-spilled";
        else {
            auto dIt = defSite.find(cv);
            if (dIt == defSite.end()) kind = "no-def";
            else if (dIt->second.first->irBlock->instructions[dIt->second.second].op
                     == OpRegistry::PHI)
                kind = "PHI-def";
        }
        if (x64::isPhysicalIndex(cv)) {
            ++physMembers;
            CFG_DEBUG_PRINT("IntegratedAlloc", "  [clique] v%d : %s\n",
                            static_cast<int>(hwIndex(cv)), kind);
            continue;
        }
        const ColorSet forbid = cs.forbidOf(cv) & allDiag;
        const ColorSet allowed = allDiag - forbid;
        allowedOf.push_back(allowed);
        const unsigned nAllowed = static_cast<unsigned>(allowed.count());
        const bool mustCallee = cs.mustBeCallee(cv);
        CFG_DEBUG_PRINT("IntegratedAlloc",
                        "  [clique] v%d : %s forbid=0x%x allowed=%u%s\n",
                        static_cast<int>(cv.num()), kind, forbid.bits, nAllowed,
                        mustCallee ? " must-callee" : "");
    }
    // Hall's condition must hold for EVERY subset, and a whole-set union test
    // only checks one: six members allowed the same five colours plus two
    // allowed all fifteen pass it, and the line said FEASIBLE for a clique no
    // order could colour -- sending the reader to the colourer when the
    // spiller had left one value too many resident. The exact answer is a
    // maximum matching of members to their allowed colours.
    const size_t seated = maxColourMatching(allowedOf, kDiag);
    CFG_DEBUG_PRINT("IntegratedAlloc",
                    "  [clique] size=%zu (virtual=%zu param=%zu) k=%u "
                    "seatable=%zu -> %s\n",
                    isc.failingClique_.size(), allowedOf.size(), physMembers, kDiag,
                    seated,
                    seated < allowedOf.size()
                        ? "INFEASIBLE (no colouring seats them all; the spiller "
                          "left too many resident)"
                        : "FEASIBLE (colouring order failed on a colourable clique)");
}

// Locate the "failing point" — block + idx of failingClique_[0]'s
// def. The colorer recorded that vreg first when capturing the
// failing clique, so it's the over-pressure source.
void LiveVictimRound::locateFailingPoint() {
    if (isc.failingClique_.empty()) return;
    auto fIt = defSite.find(isc.failingClique_[0]);
    if (fIt != defSite.end()) {
        failBlk = fIt->second.first;
        failIdx = fIt->second.second;
    }
}

// Build defOf for remat detection.
// Cheap -- we already have defSite; this is just a re-key into the
// shape `isRematerializable` / `collectRematChain` expect.
// Cache remat chains for failing-clique members so the picker can
// prefer them and the emission section can reuse the chain without
// recomputing.
void LiveVictimRound::cacheRematChains() {
    VRegMap<const Instruction*> defOf;
    defOf.reserve(defSite.size());
    for (auto& [v, bidx] : defSite) {
        defOf[v] = &bidx.first->irBlock->instructions[bidx.second];
    }
    for (VReg v : isc.failingClique_) {
        if (x64::isPhysicalIndex(v)) continue;
        if (alreadySpilled.count(v)) continue;
        InstrVec chain;
        if (collectRematChain(v, defLookupOf(defOf), isc.argSlots_, chain) && !chain.empty()) {
            rematChainOf[v] = std::move(chain);
        }
    }
}

// A STRANDED value -- one whose forbid mask covers every register -- cannot
// be coloured under ANY assignment, so evicting its neighbours can never
// help and Belady has no choice to make. It is the victim.
//
// This needs its own path because the Belady loop below cannot reach it.
// The failing point IS the stranded value's def, and next-use distance at a
// def is INF by construction (the value does not exist before the
// instruction that makes it). The INF guard, which skips values not live
// THROUGH the failing point, would therefore reject the one value that has
// to be spilled.
//
// The case is reachable from ordinary source: a value live across an `#asm`
// block that writes all 15 GPRs. A block is ONE instruction, so the value
// is "live across an instruction that writes them" for every register at
// once. Spilling fixes it because each use gets a RELOAD placed AFTER the
// block, and that fresh name is not live across it -- so it colours.
//
// Not remat: a stranded value must reach memory. Recomputing it would put
// it back in a register at a point where it may have no register to use.
bool LiveVictimRound::forceStrandedVictim() {
    const ColorSet allSel = ColorSet::below(cs.k);
    for (VReg v : isc.failingClique_) {
        if (x64::isPhysicalIndex(v)) continue;
        if (alreadySpilled.count(v)) continue;
        if ((cs.forbidOf(v) & allSel) != allSel) continue;
        auto dIt = defSite.find(v);
        if (dIt == defSite.end()) continue;
        const Instruction& sd =
            dIt->second.first->irBlock->instructions[dIt->second.second];
        if (sd.op == OpRegistry::PHI || sd.op == OpRegistry::RELOAD ||
            sd.op == OpRegistry::SPILL) continue;
        size_t nUses = 0;
        auto rIt = regularUses.find(v);
        if (rIt != regularUses.end()) nUses += rIt->second.size();
        auto pIt = phiUses.find(v);
        if (pIt != phiUses.end()) nUses += pIt->second.size();
        if (nUses == 0) continue;
        victim = v;
        CFG_DEBUG_PRINT("IntegratedAlloc",
                        "  [victim] v%d FORCED: allowed 0 of %u registers, "
                        "so no colouring exists and it must be spilled\n",
                        static_cast<int>(v.num()), cs.k);
        return true;
    }
    return false;
}

void LiveVictimRound::pickBeladyVictim() {
    // Why each clique member was passed over. `victim == NO_REG` returns 0 and
    // ends the whole allocation with the colourer's message, so this records
    // WHICH of the six filters rejected each candidate.
    auto rejectDiag = [&](VReg v, const char* why) {
        CFG_DEBUG_PRINT("IntegratedAlloc", "  [victim] v%d REJECTED: %s\n",
                        static_cast<int>(v.num()), why);
    };
    for (VReg v : isc.failingClique_) {
        if (x64::isPhysicalIndex(v)) { rejectDiag(v, "physreg param"); continue; }
        if (alreadySpilled.count(v)) { rejectDiag(v, "already spilled"); continue; }
        auto dIt = defSite.find(v);
        if (dIt == defSite.end()) { rejectDiag(v, "no def site"); continue; }
        const Instruction& def = dIt->second.first->irBlock->instructions[dIt->second.second];
        // A RELOAD-defined value is passed over too, though it could be relieved without a
        // store (re-reload from the slot that already holds it). Measured 2026-12-01 across the
        // jit-o2 conphorm suite, the -O2 module self-tests and cacotopos' dev_throughput, a
        // live-through reload was never the farthest-next-use candidate, nor the only one left,
        // so the case was not worth the code. Revisit if a round reports no victim while one
        // is in the clique.
        if (def.op == OpRegistry::PHI ||
            def.op == OpRegistry::RELOAD ||
            def.op == OpRegistry::SPILL) {
            rejectDiag(v, "def is PHI/RELOAD/SPILL");
            continue;
        }
        int regUses = 0, pUses = 0;
        auto rIt = regularUses.find(v);
        if (rIt != regularUses.end()) regUses = (int)rIt->second.size();
        auto pIt = phiUses.find(v);
        if (pIt != phiUses.end()) pUses = (int)pIt->second.size();
        int totalUses = regUses + pUses;
        if (totalUses == 0) { rejectDiag(v, "no uses (dead)"); continue; }

        // Only rematerialise victims with NO phi uses. Rematerialising a value
        // used by a phi recomputes it just before the phi's predecessor edge,
        // minting a FRESH value that still feeds the phi -> zero clique relief,
        // and the fresh def re-enters the next round's failing clique -> a non-
        // converging remat cascade. Phi-use victims must slot-spill via the
        // phi-arg path (reload at the predecessor tail) instead, which genuinely
        // removes the value from registers across the failing point.
        const bool vIsRemat = rematChainOf.count(v) > 0 && pUses == 0;
        // A recompute that reads memory (an invariant parameter load) costs a load at
        // every use: no store, but no free constant either.
        const bool vRematFree = vIsRemat && !rematChainLoads(rematChainOf.at(v));

        // Remat-aware victim selection.
        // Prefer remat candidates strongly -- emitting recomputes at
        // each use avoids the SPILL/RELOAD memory traffic entirely.
        // Tie-break logic within each class (remat vs non-remat)
        // stays Belady farthest-next-use + use-count tiebreak.
        //
        // Crossover rule: a remat candidate always beats a non-remat
        // candidate. Within remat candidates, Belady wins. Within
        // non-remat candidates, Belady wins. This makes "is there a
        // remat candidate in the failing clique?" the top-level
        // question, with Belady as the inner refinement.
        //
        // The crossover is for a FREE recompute only. A load-rooted one ranks with the
        // spills by Belady distance: at a hot use it is a reload, and the rule would
        // otherwise evict a value read every iteration ahead of one read once after
        // the loop.
        if (victimRematFree && !vRematFree) {
            continue;  // current best is remat; non-remat can't beat it
        }
        const bool classUpgrade = vRematFree && !victimRematFree;

        if (nud) {
            // Belady: pick the vreg whose next use after the failing
            // point is farthest. Ties broken by use-count (more uses =
            // more reload payoff if we'd otherwise pick at random).
            uint32_t dist = nud->nextUse(failBlk, failIdx, v);
            // A value not live ACROSS the failing point (no use after it) frees
            // no register THERE -- evicting it gives zero pressure relief, yet
            // INF reads as "farthest next use" so Belady would rank it best.
            // Worse, rematerialising such a phi-input mints a fresh value that
            // re-enters the next round's clique -> a non-converging remat
            // cascade. Only spill values genuinely live-through the
            // failing point so each round provably drops its pressure by one.
            if (dist == NextUseDistanceAnalysis::INF) {
                rejectDiag(v, "next-use distance is INF (not live through the "
                              "failing point)");
                continue;
            }
            if (classUpgrade ||
                dist > bestDistance ||
                (dist == bestDistance && totalUses > bestUseCountFallback)) {
                bestDistance = dist;
                bestUseCountFallback = totalUses;
                victim = v;
                victimIsRemat = vIsRemat;
                victimRematFree = vRematFree;
            }
        } else {
            // Fallback path: static use-count proxy.
            if (classUpgrade || totalUses > bestUseCountFallback) {
                bestUseCountFallback = totalUses;
                victim = v;
                victimIsRemat = vIsRemat;
                victimRematFree = vRematFree;
            }
        }
    }
}

// Process REGULAR uses first, in reverse program order so earlier
// inserts in the same block don't shift later indices out from
// under us. Each regular use gets its own RELOAD-with-fresh-name
// inserted just before it. The SPILL itself is emitted later, on
// the original IR — see emitSpill.
void LiveVictimRound::emitRegularUses(VRegMinter& minter) {
    std::vector<std::pair<CFGBlock*, size_t>> uses;
    {
        auto it = regularUses.find(victim);
        if (it != regularUses.end()) uses = it->second;
    }
    std::sort(uses.begin(), uses.end(),
        [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first->id > b.first->id;
            return a.second > b.second;
        });

    for (auto& [blk, idx] : uses) {
        VReg fresh = minter.mintLike(victim);
        Instruction& I = blk->irBlock->instructions[idx];

        // Rewrite every operand slot in this instruction that reads
        // victim. Shared one RELOAD per instruction even if multiple
        // operand slots read victim (e.g. `add rd, victim, victim`).
        if (I.rs1 == victim) I.rs1 = fresh;
        if (I.rs2 == victim) I.rs2 = fresh;
        if (I.rs3 == victim) I.rs3 = fresh;
        if (I.mask == victim) I.mask = fresh;
        for (auto& a : I.callArgs) if (a == victim) a = fresh;
        if (I.op == OpRegistry::RETURN && I.retValue == victim) I.retValue = fresh;
        // rd is a use for stores / DROP — see InstrAccess::isRdUse.
        if (InstrAccess::isRdUse(I.op) && I.rd == victim) I.rd = fresh;

        if (victimIsRemat) {
            // Remat path. Recompute
            // victim's value (under the fresh name) just before the
            // use. emitRematCloneInto writes the chain into a local
            // vector with the FINAL def writing to `fresh`; we then
            // splice it into the block's instructions at idx.
            InstrVec recompute;
            // Record the clone provenance so the post-color reconstruction-
            // equivalence verifier resolves each remat clone (e.g. a
            // rematerialised RODATA_ADDR) to the original it recomputes. Without
            // it the verifier sees an unmapped fresh def and false-positives
            // "reconstruct-wrong-reaching" (the spiller's remats record this too).
            emitRematCloneInto(rematChain, fresh, minter, recompute,
                               isc.reconVerify_ ? &isc.reconFreshToOrig_ : nullptr);
            auto& ins = blk->irBlock->instructions;
            ins.insert(ins.begin() + idx,
                       std::make_move_iterator(recompute.begin()),
                       std::make_move_iterator(recompute.end()));
            ++numRegRemats;
        } else {
            // Existing SPILL/RELOAD path.
            blk->irBlock->instructions.insert(
                blk->irBlock->instructions.begin() + idx,
                Instr::reload(fresh, slot));
            ++numRegReloads;
        }
    }
}

// Process PHI-arg uses. The "use" of victim as
// I.callArgs[a] of a PHI in block phiBlock semantically happens
// at phiBlock->predecessors[a]'s exit -- that's where the phi
// destruction's parallel-move will emit the input materialisation.
// We emit a RELOAD with a fresh name at that predecessor's tail
// (before its terminator) and rewrite the PHI's callArgs[a] to
// the fresh name. The fresh name has exactly one consumer (the
// PHI), so its live range is the tiny pred-tail -> phi-merge
// segment -- non-interfering with anything material.
//
// Multiple PHIs in the same block can take victim from the same
// predecessor; each gets its own RELOAD with its own fresh name.
// Sharing one RELOAD per (pred, victim) pair would need careful
// liveness reasoning post-color; the unshared version is correct
// and simpler.
//
// Group phi-uses by predecessor so we can sort emissions
// sensibly. Within a predecessor block, all RELOADs go to the
// tail (same position); insertion order doesn't matter because
// they're all independent fresh names.
void LiveVictimRound::emitPhiUses(VRegMinter& minter) {
    auto phiIt = phiUses.find(victim);
    if (phiIt == phiUses.end()) return;
    for (const VictimPhiArgUse& u : phiIt->second) {
        // Determine the predecessor that this phi-arg position
        // corresponds to. PHI's encoding convention (see
        // ir_ops.h's PHI doc): I.callArgs[i] flows from
        // phiBlock->predecessors[i].
        if (u.argIdx >= u.phiBlock->predecessors.size()) continue;
        CFGBlock* pred = u.phiBlock->predecessors[u.argIdx];
        if (!pred || !pred->reachable || !pred->irBlock) continue;

        VReg fresh = minter.mintLike(victim);
        // Tail insertion position in a block -- before its terminator GROUP, the
        // same shared call belady_spill.cpp uses. Walking back over only the
        // trailing RUN would stop at a non-terminator between terminators (drop
        // elaboration puts a drop exactly there to target one edge), returning a
        // position after the Jcc, so a reload would land on the fall-through edge
        // alone.
        size_t at = InstrAccess::firstTerminatorPos(pred->irBlock->instructions);
        if (victimIsRemat) {
            // Remat path. Recompute
            // at pred tail instead of RELOAD.
            InstrVec recompute;
            emitRematCloneInto(rematChain, fresh, minter,
                               recompute,
                               isc.reconVerify_ ? &isc.reconFreshToOrig_ : nullptr);
            auto& pIns = pred->irBlock->instructions;
            pIns.insert(pIns.begin() + at,
                        std::make_move_iterator(recompute.begin()),
                        std::make_move_iterator(recompute.end()));
            ++numPhiRemats;
        } else {
            // Insert RELOAD at pred's tail (before its terminator).
            pred->irBlock->instructions.insert(
                pred->irBlock->instructions.begin() + at,
                Instr::reload(fresh, slot));
            ++numPhiReloads;
        }

        // Rewrite the PHI's argument slot. Note u.phiInstrIdx is
        // stable in phiBlock because we only inserted at pred's
        // tail; phiBlock != pred for a non-self-loop edge. (For
        // a self-loop edge phiBlock == pred and tail insertion
        // is still safe because phi instructions sit at the
        // block's *head*, not its tail.)
        Instruction& phi = u.phiBlock->irBlock->instructions[u.phiInstrIdx];
        phi.callArgs[u.argIdx] = fresh;
    }
}

// SPILL emission: only needed when victim was actually spilled to
// a slot. For the remat path, no slot was used — recomputes happen
// at each use, so no STORE-after-def is needed.
void LiveVictimRound::emitSpill() {
    if (victimIsRemat) return;
    // Now emit the SPILL right after the victim's def. defIdx hasn't
    // moved by any of the inserts above:
    //   - Regular-use RELOAD inserts went into other blocks OR into
    //     the def-block at idx > defIdx (uses dominate-after the def
    //     by SSA), so defIdx itself is untouched.
    //   - PHI-arg RELOAD inserts went into predecessor blocks. If a
    //     predecessor happens to be the def-block itself (a vreg
    //     defined and consumed in the same loop), the RELOAD goes
    //     at the def-block's tail — which is still after defIdx, so
    //     defIdx is preserved.
    // The SPILL must be emitted *last* so it doesn't itself get
    // enumerated as a use of victim and rewritten (SPILL's rs1 reads
    // victim; rewritten, it would make a circular slot dependency).
    auto [defBlk, defIdx] = defSite[victim];
    auto& defIns = defBlk->irBlock->instructions;
    defIns.insert(defIns.begin() + defIdx + 1,
                  Instr::spill(victim, slot));
}

void LiveVictimRound::traceRound() {
    if (victimIsRemat) {
        CFG_DEBUG_PRINT("IntegratedAlloc",
            "  spillRoundLiveVictim: remat'd v%d (uses=%d total: %zu reg recompute "
            "+ %zu phi recompute; next-use-dist-from-fail=%u)\n",
            static_cast<int>(victim.num()), bestUseCountFallback,
            numRegRemats, numPhiRemats,
            nud ? bestDistance : 0u);
    } else {
        CFG_DEBUG_PRINT("IntegratedAlloc",
            "  spillRoundLiveVictim: spilled v%d (uses=%d total: %zu reg RELOAD "
            "+ %zu phi RELOAD; next-use-dist-from-fail=%u) to slot %d\n",
            static_cast<int>(victim.num()), bestUseCountFallback,
            numRegReloads, numPhiReloads,
            nud ? bestDistance : 0u, slot);
    }
}

size_t IntegratedSpillColor::spillRoundLiveVictim(
    CFG& cfg, AnalysisManager& am, ClassState& cs)
{
    // Pick a live victim from the failing clique and emit per-use
    // SPILL/RELOAD for it. Regular uses get a RELOAD just before the
    // consuming instruction. PHI-arg uses get a RELOAD at the
    // corresponding predecessor's tail (before terminator) and the
    // PHI's callArgs entry is rewritten to the fresh name. The
    // pred-tail placement mirrors what BeladySpill's connect phase
    // does for phi operands, just failure-driven and scoped to a
    // single victim rather than global, which avoids broad pressure
    // spikes.
    //
    // Scope limits:
    //   - Victim def must be a regular non-PHI/RELOAD/SPILL instr.
    //     A PHI-def victim would need the parallel-move resolver to
    //     materialise its slot at every consumer (see the disabled
    //     block below). Only PHI-USE victims are handled.
    //   - Victim must not be a parameter physreg vreg (vreg id <
    //     x64::NUM_GPRS). Those are pinned to ABI arrival regs.
    if (failingClique_.empty()) return 0;

    LiveVictimRound r{*this, cfg, cs};
    r.takeCensus();

    // Pick the best-payoff victim -- Belady's farthest-next-use heuristic.
    // The "failing point" is the def site of failingClique_[0]: that's the
    // program point where the colourer ran out of colours, so the value the
    // future references *latest* from there is the right thing to evict.
    // NextUseDistanceAnalysis produces per-(block, idx) distances cheaply; we
    // re-run per spill round because each round mutates the IR
    // (am.invalidate() between rounds gives us a fresh result).
    //
    // Fallback: if failingClique_[0]'s def site is unavailable (e.g.,
    // it's a parameter physreg vreg) or the analysis isn't available,
    // fall back to a use-count proxy -- total uses is roughly correlated
    // with longevity, so it picks a sensible victim even without the
    // exact distance.
    if (cfgDebugActive()) r.traceFailingClique();
    r.locateFailingPoint();

    // NextUseDistanceAnalysis is a `Analysis<void>` whose result lives on
    // the instance itself (no shared result map), so we instantiate
    // locally and call run() instead of going through am.getResult.
    // Same usage pattern as belady_spill.cpp:180-181.
    NextUseDistanceAnalysis nudLocal;
    if (r.failBlk) {
        nudLocal.run(cfg, am);
        r.nud = &nudLocal;
    }
    r.cacheRematChains();
    if (!r.forceStrandedVictim()) r.pickBeladyVictim();
    if (r.victim == NO_REG) return 0;

    // -------------------------------------------------------------------------
    // PHI-def victim spilling (disabled). For a loop-carried-reduction header
    // whose N phi results form an N-clique with N>k and NO spillable regular-def
    // member, it picks a phi victim (Belady farthest-next-use), emits the
    // store-after-def `SPILL victim,S` marker, and re-runs SpilledPhiLower, which
    // converts the phi to per-edge stores + per-use reloads -- shrinking the
    // header clique by one per failure round.
    //
    // Off because it has no tested trigger: a failing clique that reaches here
    // has a spillable regular-def member, and BeladySpill's proactive phi
    // spilling + SpilledPhiLower handle the genuinely-all-phi reductions. An
    // all-PHI clique produced upstream (a callee-saved sub-budget wrongly zeroed)
    // did not converge under it: each round lowered one phi while the clique
    // kept its size. Enable only with a forcing test.
#if 0
    {
        Function* fn = cfg.function;
        VReg phiVictim = NO_REG;
        uint32_t bestPhiDist = 0;
        int bestPhiUses = -1;
        for (VReg v : failingClique_) {
            if (x64::isPhysicalIndex(v)) continue;    // parameter physreg vreg
            if (r.alreadySpilled.count(v)) continue;  // already memory-resident
            auto dIt = r.defSite.find(v);
            if (dIt == r.defSite.end()) continue;
            const Instruction& def =
                dIt->second.first->irBlock->instructions[dIt->second.second];
            if (def.op != OpRegistry::PHI || def.rd == NO_REG) continue;
            int totalUses = 0;
            auto rIt = r.regularUses.find(v);
            if (rIt != r.regularUses.end()) totalUses += (int)rIt->second.size();
            auto pIt = r.phiUses.find(v);
            if (pIt != r.phiUses.end()) totalUses += (int)pIt->second.size();
            if (r.nud && r.failBlk) {
                uint32_t dist = r.nud->nextUse(r.failBlk, r.failIdx, v);
                if (dist > bestPhiDist ||
                    (dist == bestPhiDist && totalUses > bestPhiUses)) {
                    bestPhiDist = dist; bestPhiUses = totalUses; phiVictim = v;
                }
            } else if (totalUses > bestPhiUses) {
                bestPhiUses = totalUses; phiVictim = v;
            }
        }
        if (phiVictim == NO_REG) return 0;

        const int32_t phiSlot = findMaxExistingSlot(cfg) + 1;
        const bool phiXmm = InstrAccess::isXmmVirtual(phiVictim, fn);
        auto [pdBlk, pdIdx] = r.defSite[phiVictim];
        auto& pdIns = pdBlk->irBlock->instructions;
        // Store-after-def marker (phis sit at the block head; store goes
        // immediately after). SpilledPhiLower does the rest of the lowering.
        pdIns.insert(pdIns.begin() + pdIdx + 1,
                     Instr::spill(phiVictim, phiSlot));

        SpilledPhiLower spl;
        spl.run(cfg, am);
        CFG_DEBUG_PRINT("IntegratedAlloc",
            "  spillRoundLiveVictim: C-β routed PHI v%d -> slot %d via "
            "SpilledPhiLower (next-use-dist-from-fail=%u)\n",
            static_cast<int>(phiVictim), phiSlot, r.nud ? bestPhiDist : 0u);
        return 1;
    }
#endif

    // Mint a fresh slot ID above all existing slots.
    r.slot = findMaxExistingSlot(cfg) + 1;

    // Minter for the per-use RELOAD names, seeded once. It owns the clamp to
    // `kFirstVirtualReg` (by colouring time the function certainly has virtuals,
    // but one seed everywhere is what makes the invariant checkable) and the
    // high-water publish.
    VRegMinter minter(cfg);

    // Every fresh name here reconstructs the VICTIM's value (a reload or a copy
    // around its spill), so it takes the victim's WHOLE class, and `mintLike` is
    // exactly that: register file plus width.
    //
    // Both halves are load-bearing. Without the width the reload reads 8 bytes from
    // a slot the spill wrote narrow, and SpillLower has to widen the whole slot back
    // to a qword. Without the file the fresh RELOAD destinations look GPR to
    // phi_destruct's parallel-move-resolver and to ChordalColor's class split, which
    // trips phi_destruct's deferred-phi-reload path (test_simd_regalloc.cpp, pressure
    // N=16) and miscolors when a fresh GPR-classified vreg ends up sharing an XMM
    // physreg index colour with a real XMM vreg.

    // Cache the remat chain for the
    // chosen victim so the emission loops below can use it without
    // re-collecting per use.
    if (r.victimIsRemat) {
        auto rcIt = r.rematChainOf.find(r.victim);
        if (rcIt != r.rematChainOf.end()) {
            r.rematChain = rcIt->second;
        } else {
            // Should never happen — we only set victimIsRemat when
            // rematChainOf has the key. Defensive fallback to the
            // SPILL/RELOAD path.
            r.victimIsRemat = false;
        }
    }
    if (r.victimIsRemat && rematChainLoads(r.rematChain) && argRematTraceOn())
        std::fprintf(stderr, "[ArgRemat] %s: picker: victim v%u recomputes from %s (distance %u)\n",
                     cfg.function ? cfg.function->name.c_str() : "?", r.victim.num(),
                     renderInstr(r.rematChain.front()).c_str(), r.bestDistance);

    r.emitRegularUses(minter);
    r.emitPhiUses(minter);
    r.emitSpill();
    r.traceRound();

    return 1;
}

size_t IntegratedSpillColor::spillRoundDeadReloads(CFG& cfg) {
    // Scoped dead-RELOAD removal.
    //
    // Build the function-wide vreg-use set, then walk the failing
    // clique and remove any RELOAD-defined member with no consumer.
    // Scoping to the clique is critical: run unconditionally, the
    // removal changes coloring decisions at program points unrelated
    // to any failure and regresses code. Here the mutation only runs
    // *because* coloring failed, and only touches vregs in the
    // specific clique the colorer flagged, so other functions (and
    // other clique-free program points within the same function) keep
    // their original IR.
    //
    // Safety: a RELOAD's only effect is `rd = mem[slot]`. The slot
    // was written by a dominating SPILL (verified at the tail of
    // BeladySpill::run). With no consumer the load is observably
    // equivalent to NOP and can be deleted.
    if (failingClique_.empty()) return 0;

    VRegSet cliqueSet(failingClique_.begin(),
                                       failingClique_.end());
    return removeDeadReloads(cfg, &cliqueSet);
}

// A phi ARGUMENT is a read: getUses does not report phi operands, and a reload that
// feeds only a phi is live.
size_t removeDeadReloads(CFG& cfg, const VRegSet* scope) {
    VRegSet used;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& instr : blk->irBlock->instructions) {
            VRegList uses;
            InstrAccess::getUses(instr, uses);
            for (VReg u : uses) if (u != NO_REG) used.insert(u);
            if (instr.op == OpRegistry::PHI)
                for (VReg a : instr.callArgs) if (a != NO_REG) used.insert(a);
        }
    }

    size_t removed = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& ins = blk->irBlock->instructions;
        auto before = ins.size();
        ins.erase(std::remove_if(ins.begin(), ins.end(),
            [&](const Instruction& I) {
                if (I.op != OpRegistry::RELOAD) return false;
                if (I.rd == NO_REG) return false;
                if (scope && !scope->count(I.rd)) return false;
                return used.count(I.rd) == 0;
            }), ins.end());
        removed += before - ins.size();
    }
    return removed;
}

// Per-colour occupancy over PROGRAM POINTS -- the structure that answers "can v
// take colour c" without scanning that colour's holders.
//
// This is LLVM's LiveRegMatrix in the shape this allocator can use. There, each
// physreg owns a LiveIntervalUnion of the ranges assigned to it and `assign` /
// `unassign` maintain it, so availability is an interval-overlap query rather than
// a pairwise test against every other value in that register. Here the equivalent
// is a per-colour count indexed by program point: colour c is unavailable to v iff
// some point where v is live already holds a value coloured c.
//
// The holder scan asks the dual question -- for every vreg currently holding c,
// does it interfere with v -- which is O(holders) interference queries per answer
// (measured on a 4,310-line function, one colour pass: 9,369 answers cost 5.0M
// interference queries). The occupancy answer costs one pass over v's own live
// points.
//
// WHAT IT CANNOT SEE, and this is the soundness catch: an overlap test models
// liveness only, while this allocator's interference also carries FORCED edges --
// ARITH_RM early clobber, and phi siblings whose dead member is live nowhere.
// Those pairs do not overlap by construction, which is exactly why they had to be
// forced, so the occupancy test returns "free" for precisely the aliases they
// exist to forbid. `InterferenceQuery::forEachForcedPartner` is therefore consulted
// alongside it, and a value's DEF POINT is included in its point set even when the
// value is dead -- a dead def is live nowhere, and dropping its def point would let
// it share a colour with a value live across it, whose register its write would
// then clobber. Boissinot's test catches that case via `afterIdx`, so this one must
// too.
struct ColourOccupancy {
    bool     usable = false;
    uint32_t numPoints = 0;
    uint32_t k = 0;
    std::vector<uint32_t> pointBase;   // block id -> that block's first point id
    std::vector<uint32_t> vregOffset;  // CSR: vreg -> range in `points`
    std::vector<uint32_t> points;      // point ids, grouped by vreg
    std::vector<uint16_t> occ;         // k * numPoints live-value counts
    // Per cell, the XOR of (vreg id + 1) over the values counted there: where the count is 1 it
    // names the one holder, so a value's blockers on a colour are read off its own points
    // instead of tested against every holder of the colour.
    std::vector<uint32_t> idXor;       // k * numPoints
    // The vreg ids at each cell counted more than once: merged copies, whose ranges overlap
    // without interfering. Few cells (1,160 of 19,554 in math.powf_rare).
    FlatMap<uint32_t, std::vector<uint32_t>> shared;

    void place(size_t cell, uint32_t vi) {
        if (occ[cell] == 1u) shared[static_cast<uint32_t>(cell)] = { idXor[cell] - 1u, vi };
        else if (occ[cell] > 1u) shared.at(static_cast<uint32_t>(cell)).push_back(vi);
        if (occ[cell] != UINT16_MAX) ++occ[cell];
        idXor[cell] ^= vi + 1u;
    }
    void remove(size_t cell, uint32_t vi) {
        if (occ[cell] == 0u) return;
        if (occ[cell] > 1u) {
            std::vector<uint32_t>& ids = shared.at(static_cast<uint32_t>(cell));
            ids.erase(std::find(ids.begin(), ids.end(), vi));
            if (ids.size() == 1) shared.erase(static_cast<uint32_t>(cell));
        }
        --occ[cell];
        idXor[cell] ^= vi + 1u;
    }

    // A value's points, as a half-open CSR range.
    uint32_t begin(size_t vi) const { return vregOffset[vi]; }
    uint32_t end(size_t vi)   const { return vregOffset[vi + 1]; }

    bool inRange(size_t vi) const { return vi + 1 < vregOffset.size(); }

    // Is colour c already held at any point where v is live (or defined)?
    bool taken(VReg v, int c) const {
        const size_t vi = v.num();
        if (!usable || c < 0 || static_cast<uint32_t>(c) >= k || !inRange(vi)) return true;
        const uint16_t* row = occ.data() + static_cast<size_t>(c) * numPoints;
        for (uint32_t i = begin(vi), e = end(vi); i < e; ++i)
            if (row[points[i]] != 0u) return true;
        return false;
    }

    // Calls f(vreg id) for each value holding c at a point where v is live or defined (an id
    // can repeat). False when the map does not cover v or c.
    template <class F> bool forEachHolderAt(VReg v, int c, F&& f) const {
        const size_t vi = v.num();
        if (!usable || c < 0 || static_cast<uint32_t>(c) >= k || !inRange(vi)) return false;
        const size_t row = static_cast<size_t>(c) * numPoints;
        for (uint32_t i = begin(vi), e = end(vi); i < e; ++i) {
            const size_t cell = row + points[i];
            if (occ[cell] == 0u) continue;
            if (occ[cell] == 1u) f(idXor[cell] - 1u);
            else for (uint32_t id : shared.at(static_cast<uint32_t>(cell))) f(id);
        }
        return true;
    }

    // Maintain the map across a re-seat. Every colour change in the pass must come
    // through here, or the map and the colouring drift apart -- the failure mode
    // being a "free" answer for a colour that is not, which is a miscompile rather
    // than a missed optimisation.
    void moved(VReg v, int oldC, int newC) {
        const size_t vi = v.num();
        if (!usable || !inRange(vi)) return;
        for (uint32_t i = begin(vi), e = end(vi); i < e; ++i) {
            const uint32_t p = points[i];
            if (oldC >= 0 && static_cast<uint32_t>(oldC) < k)
                remove(static_cast<size_t>(oldC) * numPoints + p, static_cast<uint32_t>(vi));
            if (newC >= 0 && static_cast<uint32_t>(newC) < k)
                place(static_cast<size_t>(newC) * numPoints + p, static_cast<uint32_t>(vi));
        }
    }
};

// Build the occupancy for ONE register class. Returns false, leaving the map
// unusable, when the transpose would cost more memory than the holder scan is
// worth -- the caller then keeps the holder scan, which is slower but bounded. A
// size bail is not a correctness question: both paths answer the same thing.
static bool buildColourOccupancy(ColourOccupancy& o, const CFG& cfg,
                                 const Function* fn, const ClassState& cs,
                                 uint32_t k,
                                 SsaLivenessResult* live,
                                 const RegionalLivenessResult* regional) {
    o.usable = false;
    if (!live || k == 0) return false;
    const size_t numVars = cs.colors.size();
    if (numVars == 0) return false;
    const size_t nb = cfg.numBlocks();

    auto inClass = [&](VReg v) { return x64::isVirtualReg(v) && vregInFile(v, cs.file, fn); };

    // Point numbering: every block contributes instrs.size() + 1 points, matching
    // the [0, n] index range liveBefore accepts, so point `base + i` is the state
    // BEFORE instruction i and `base + i + 1` the state after it. That +1 is what
    // lets a def point be named (`afterIdx` in InterferenceQuery's terms).
    o.pointBase.assign(nb + 1, 0u);
    uint64_t running = 0;
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr || blkPtr->id >= nb) continue;
        o.pointBase[blkPtr->id] = static_cast<uint32_t>(running);
        if (blkPtr->reachable && blkPtr->irBlock)
            running += blkPtr->irBlock->instructions.size() + 1;
    }
    if (running == 0 || running > UINT32_MAX) return false;
    o.numPoints = static_cast<uint32_t>(running);
    o.k = k;

    // occ is k rows of numPoints counts. Bail rather than reserve something absurd.
    const uint64_t occCells = static_cast<uint64_t>(k) * o.numPoints;
    if (occCells > (32u << 20)) return false;          // 192MB of counts and id XORs

    // Each value's points, each once: a live def is both live after its instruction and
    // defined there, and counted twice that point would hide its id in the cell's XOR. Points
    // are visited in increasing order within a block, so a repeat is the value's last point.
    std::vector<uint32_t> lastPoint(numVars, UINT32_MAX);
    auto forEachPoint = [&](auto&& visit) {
        std::fill(lastPoint.begin(), lastPoint.end(), UINT32_MAX);
        for (auto& blkPtr : cfg.blocks) {
            if (!blkPtr || !blkPtr->reachable || !blkPtr->irBlock || blkPtr->id >= nb) continue;
            CFGBlock* B = blkPtr.get();
            const size_t n = B->irBlock->instructions.size();
            const uint32_t base = o.pointBase[B->id];
            auto at = [&](VReg v, uint32_t p) {
                if (!inClass(v) || lastPoint[v.num()] == p) return;
                lastPoint[v.num()] = p;
                visit(v, p);
            };
            for (size_t i = 0; i <= n; ++i) {
                const uint32_t p = base + static_cast<uint32_t>(i);
                forEachLiveVReg(*live, regional, B, i, [&](VReg v) { at(v, p); });
                // Def points, so a DEAD def still occupies its own birth point (see the
                // struct comment: omitting it permits a dead def to alias a value live
                // across it, and the write then clobbers that value).
                if (i < n) at(InstrAccess::getDef(B->irBlock->instructions[i]), p + 1u);
            }
        }
    };

    std::vector<uint32_t> cnt(numVars + 1, 0u);
    uint64_t total = 0;
    forEachPoint([&](VReg v, uint32_t) { ++cnt[v.num()]; });
    for (size_t vi = 0; vi < numVars; ++vi) total += cnt[vi];
    if (total > (12u << 20)) return false;             // 48MB of point ids

    o.vregOffset.assign(numVars + 1, 0u);
    for (size_t vi = 0; vi < numVars; ++vi)
        o.vregOffset[vi + 1] = o.vregOffset[vi] + cnt[vi];
    o.points.assign(static_cast<size_t>(total), 0u);

    std::vector<uint32_t> fill(o.vregOffset.begin(), o.vregOffset.end() - 1);
    forEachPoint([&](VReg v, uint32_t p) { o.points[fill[v.num()]++] = p; });

    o.occ.assign(static_cast<size_t>(occCells), 0u);
    o.idXor.assign(static_cast<size_t>(occCells), 0u);
    for (size_t vi = 0; vi < numVars; ++vi) {
        const int c = static_cast<int>(cs.colors[vi]);
        if (c < 0 || static_cast<uint32_t>(c) >= k) continue;
        if (!inClass(cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)}))) continue;
        const size_t row = static_cast<size_t>(c) * o.numPoints;
        for (uint32_t i = o.vregOffset[vi], e = o.vregOffset[vi + 1]; i < e; ++i)
            o.place(row + o.points[i], static_cast<uint32_t>(vi));
    }
    CFG_DEBUG_PRINT("BiasOccupancy", "  %s: points=%u colours=%u valuePoints=%zu sharedCells=%zu\n",
                    cfg.function->name.c_str(), o.numPoints, k, o.points.size(), o.shared.size());
    o.usable = true;
    return true;
}

// The pass's own cost shape, printed under PHORM_CFG_DEBUG. This pass is
// superlinear in FUNCTION SIZE (one 4,308-line function measured 95s of a 105s
// compile), and the three candidate causes -- the round count, the per-edge
// visit count, and the per-query scan width -- need different fixes; these
// numbers separate them.
struct BiasRepairStats {
    size_t rounds = 0;        // fixpoint iterations actually run (cap 8)
    size_t vregVisits = 0;    // (round x vreg-with-bias-partners)
    size_t edgeVisits = 0;    // bias edges examined past the cheap filters
    size_t colorQueries = 0;  // anyNeighbourHasColor calls (the O(numVars) one)
    size_t scanSteps = 0;     // vregs stepped over INSIDE those queries
    size_t interferesCalls = 0;
    size_t repaired = 0;
    // Repairs attributed PER ROUND. The fixpoint is capped at 8, and the cap is
    // only harmless if the work tails off: a round that still re-seats as much as
    // the first means the colouring is oscillating (v takes n's colour, then n
    // takes v's back) and the result depends on where the cap happens to fall,
    // which is a different problem from a slow query.
    size_t repairedInRound[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    // Of those repairs, how many moved a value that this pass had ALREADY moved.
    // A high ratio means the rounds are not making progress, they are flip-flopping
    // the same values between two colours, and the cap decides which side ships.
    size_t reRepairs = 0;
    size_t distinctMoved = 0;
    size_t evicted = 0;       // repairs that moved a blocker first (bias-evict)
    size_t rotations = 0;     // chains re-seated at once (bias-rotate)
    // The rotation's work: sets started, groups admitted to them, possible blockers tested and
    // interference queries asked, which is where its cost grows with the function.
    size_t rotSets = 0;
    size_t rotGroups = 0;
    size_t rotHolderSteps = 0;
    size_t rotQueries = 0;
    size_t rotOccQueries = 0; // neighbour queries standing in for a holder scan
    size_t rotSkipped = 0;    // starts not retried: nothing they consulted had changed
    size_t rotFreeSteps = 0;  // the same, finding a free colour a set member holds
    size_t rotScans = 0;      // blocker scans over a wanted colour
    size_t rotUnnamed = 0;    // blocker lookups that could name none: every holder is tested
};

// A set of values emptied in O(1): a value is in it while its stamp is the current epoch. For
// the rotation, which needs thousands of small sets one after another.
struct ValueStamps {
    std::vector<uint32_t> at;
    uint32_t epoch = 0;
    explicit ValueStamps(size_t numValues) : at(numValues, 0u) {}
    void clear() {
        if (++epoch != 0u) return;
        std::fill(at.begin(), at.end(), 0u);
        epoch = 1u;
    }
    bool has(VReg v) const { return v.num() < at.size() && at[v.num()] == epoch; }
    // True when v was not in the set; false too for a value past the colouring's.
    bool add(VReg v) {
        if (v.num() >= at.size() || at[v.num()] == epoch) return false;
        at[v.num()] = epoch;
        return true;
    }
};

// Shared body for both biasRepairColors entry points.
// `interferesQ(u, v)` and `anyNeighbourHasColorQ(v, c)` are the only
// two graph queries that differ between the IG and IQ paths -- the
// rest (canTake's policy checks, sameTier, the fixpoint loop) is
// representation-agnostic.
// `blockersQ(v, c, f)` calls f(w) for each value w holding c that may interfere with v (a
// superset is allowed, repeats too) and returns false when it cannot name them; the rotation
// then tests every holder of c.
template<class InterferesQ, class NeighbourColorQ, class BlockersQ>
static size_t biasRepairColorsCore(
    const CFG& cfg,
    ClassState& cs,
    const BiasAdj& biasAdj,
    InterferesQ interferesQ,
    NeighbourColorQ anyNeighbourHasColorQ,
    BlockersQ blockersQ,
    ColourOccupancy* occ,
    BiasRepairStats& st)
{
    const uint32_t k = cs.k;
    if (k == 0) return 0;
    const ColorSet callerSaved = cs.callerSaved;
    const bool haveMask = !callerSaved.empty();

    // Protect both endpoints of any move touching a value not re-seatable (unreseatableValues).
    const VRegSet protectedV = unreseatableValues(cfg.function);

    auto colorOf = [&](VReg v) -> int { return cs.colorOf(v); };

    // Per-colour inverted index: which values currently hold each colour. It
    // serves the IQ path's neighbour query, which has no adjacency list and so
    // asks the dual question "does any value holding c interfere with v"; without
    // the index that is a scan of the WHOLE vreg universe (measured 137.8M scan
    // steps per colour pass on one large function). With it, only c's holders.
    //
    // LAZY DELETION, the convention bucket-MCS above already uses: a re-seat
    // APPENDS to the new colour's bucket and leaves the stale entry in the old
    // one, and readers re-check `colorOf(w) == c`. Eager removal would cost a
    // bucket scan per re-seat, and the check readers need anyway makes it
    // redundant. Every mutation of `cs.colors` in this pass must go through
    // `recolour` so the index cannot drift out of step with the colouring.
    //
    // The one cost of appending blind: a value re-seated BACK to a colour it held
    // earlier gets a second live entry in that bucket, so its interference is
    // tested twice. Measured at +1.9% interference queries against a 10x cut in
    // scan steps, which is why there is no dedupe here.
    std::vector<std::vector<VReg>> holdersOf(k);
    // Where each value first appears in its colour's list: the order the rotation takes
    // blockers in.
    std::vector<uint32_t> holderPos(cs.colors.size(), 0u);
    for (size_t wi = 0; wi < cs.colors.size(); ++wi) {
        int c0 = static_cast<int>(cs.colors[wi]);
        if (c0 < 0 || static_cast<uint32_t>(c0) >= k) continue;
        std::vector<VReg>& holders = holdersOf[static_cast<size_t>(c0)];
        holderPos[wi] = static_cast<uint32_t>(holders.size());
        holders.push_back(cfg.function->regOf(VRegId{static_cast<uint32_t>(wi)}));
    }
    std::vector<uint8_t> everMoved(cs.colors.size(), 0u);
    // Each colour's last change, counted in re-seats: a value entering or leaving it. The
    // rotation retries a failed start only once a colour it consulted has changed.
    uint64_t epoch = 0;
    std::vector<uint64_t> colourEpoch(k, 0u);
    auto recolour = [&](VReg w, int c) {
        const int old = static_cast<int>(cs.colors[w.num()]);
        ++epoch;
        if (old >= 0 && static_cast<uint32_t>(old) < k) colourEpoch[static_cast<size_t>(old)] = epoch;
        if (c >= 0 && static_cast<uint32_t>(c) < k) colourEpoch[static_cast<size_t>(c)] = epoch;
        // The occupancy map is maintained HERE, in the one place a colour changes,
        // which is the only way it stays in step with the colouring.
        if (occ) occ->moved(w, old, c);
        cs.colors[w.num()] = c;
        const size_t wi = w.num();
        if (c >= 0 && static_cast<uint32_t>(c) < k) {
            std::vector<VReg>& holders = holdersOf[static_cast<size_t>(c)];
            holders.push_back(w);
            // A value that moved before may have an older entry here.
            const auto first = everMoved[wi] ? std::find(holders.begin(), holders.end(), w) : holders.end() - 1;
            holderPos[wi] = static_cast<uint32_t>(first - holders.begin());
        }
        if (wi < everMoved.size()) {
            if (everMoved[wi]) ++st.reRepairs;
            else { everMoved[wi] = 1u; ++st.distinctMoved; }
        }
    };
    auto forbidden = [&](VReg v, int c) -> bool { return cs.forbidOf(v).contains(c); };
    // Can `v` legally hold color `c` with the rest of the coloring held fixed?
    // Conservative: never move a pinned physreg/param vreg or an ABI-hinted one,
    // honour per-point forbidden colours + the live-across-call tier, and require
    // `c` free among v's interference neighbours.
    // The policy half of canTake: everything but the neighbour test.
    auto policyAllows = [&](VReg v, int c) -> bool {
        if (c < 0 || static_cast<uint32_t>(c) >= k) return false;
        if (x64::isPhysicalIndex(v)) return false;         // parameter / physreg vreg
        // A hinted value stays where it is, unless the move takes it onto its hint: the
        // colourer's greedy pass can miss a hint (erfc_f64's back-edge recomputes, each hinted
        // to its phi's colour, all landed elsewhere), and refusing that move keeps the miss.
        if (const int pc = cs.preferredColorOf(v); pc >= 0 && pc != c) return false;
        if (forbidden(v, c)) return false;
        if (haveMask && cs.mustBeCallee(v) && callerSaved.contains(c)) {
            return false;                               // must stay callee-saved
        }
        return true;
    };
    auto canTake = [&](VReg v, int c) -> bool {
        if (!policyAllows(v, c)) return false;
        ++st.colorQueries;
        // Hand the query c's holder list; the IG path ignores it (its own
        // adjacency walk is already O(degree)).
        if (anyNeighbourHasColorQ(v, c, holdersOf[static_cast<size_t>(c)]))
            return false;                              // interference conflict
        return true;
    };

    // Whether v interferes with the partner of `e`, one of its own bias edges. Interference does
    // not depend on the colours, so it is fixed for the whole repair, while the fixpoint and the
    // rotation ask it of the same copies round after round: asked once per edge and kept.
    std::vector<uint32_t> edgeBase(biasAdj.size() + 1, 0u);
    for (size_t i = 0; i < biasAdj.size(); ++i)
        edgeBase[i + 1] = edgeBase[i] + static_cast<uint32_t>(biasAdj[i].size());
    enum class Meets : uint8_t { Unasked, No, Yes };
    std::vector<Meets> edgeMeets(edgeBase.back(), Meets::Unasked);
    auto copyInterferes = [&](VReg v, const BiasEdge& e) -> bool {
        const size_t vi = v.num();
        Meets& kept = edgeMeets[edgeBase[vi] + static_cast<size_t>(&e - biasAdj[vi].data())];
        if (kept == Meets::Unasked) {
            ++st.interferesCalls;
            kept = interferesQ(v, e.partner) ? Meets::Yes : Meets::No;
        }
        return kept == Meets::Yes;
    };

    // A re-seat is priced against EVERY copy partner of the moved value, not only
    // the one it is being matched to: LLVM's tryHintRecoloring (getBrokenHintFreq
    // at the old and new register) and gcc's improve_allocation
    // (allocno_copy_cost_saving) both do. Matching one partner at a time can move
    // an accumulator update onto its two-address operand's colour, breaking its
    // copies to the rest of the web, and later rounds carry the exit phi along,
    // leaving a copy on the loop's back edge. Ties move, as LLVM's do: an
    // equal-cost move can expose a chained one.
    static const bool netGain = kBiasRepairNetGain.asBool();
    // Fixed registers (forEachReturnRegisterValue): the IR has no copy into or out of the return
    // register, so no bias edge carries one, and a re-seat off it looked free: tre_fp's rotation
    // moved a call result off xmm0 and put a movapd after the call. Each such value wants the
    // return register's colour, weighted by its block's frequency, priced with its copies below.
    const int retColour = returnColourOf(cs.file, cfg.function->useRspAddressing);
    struct FixedWant { size_t blockId; uint64_t w; };
    std::vector<std::vector<FixedWant>> fixedWant(cs.colors.size());
    if (retColour >= 0 && static_cast<uint32_t>(retColour) < k)
        forEachReturnRegisterValue(cfg, [&](VReg v, const CFGBlock* blk) {
            if (v.num() >= cs.colors.size() || colorOf(v) < 0) return;   // the other class's
            fixedWant[v.num()].push_back({ blk->id, std::max<uint64_t>(BlockFrequencyAnalysis::freq(blk), 1u) });
        });
    auto brokenWeight = [&](VReg x, int c) -> uint64_t {
        const size_t xi = x.num();
        uint64_t w = 0;
        if (xi < fixedWant.size() && c != retColour)
            for (const FixedWant& f : fixedWant[xi]) w += f.w;
        if (xi >= biasAdj.size()) return w;
        for (const BiasEdge& e : biasAdj[xi])
            if (colorOf(e.partner) != c) w += biasEdgeWeight(e);
        return w;
    };
    auto profitable = [&](VReg x, int from, int to) -> bool {
        if (!netGain) return true;
        const uint64_t before = brokenWeight(x, from), after = brokenWeight(x, to);
        if (after <= before) return true;
        CFG_DEBUG_PRINT("IntegratedAlloc",
            "  bias-repair: keep v%d on c%d, not c%d (broken copy weight %llu -> %llu)\n",
            static_cast<int>(x.num()), from, to,
            static_cast<unsigned long long>(before), static_cast<unsigned long long>(after));
        return false;
    };

    // Two colors are same-tier iff both caller-saved or both callee-saved. A
    // cross-tier copy does REAL work -- moving a value into a callee-saved home so
    // it survives a CALL -- and must NOT be coalesced away, or the call clobbers
    // the value (test_parallel_races). This is
    // the George-test concern: tier compatibility, not just non-interference.
    auto sameTier = [&](int a, int b) -> bool {
        if (!haveMask) return true;
        if (a < 0 || b < 0) return false;
        return callerSaved.contains(a) == callerSaved.contains(b);
    };

    // Eviction for a copy (bias-evict): `x` wants colour `to` (its partner's), which exactly one
    // interfering value holds. Move that blocker to another colour it can take, of the same tier,
    // and give x `to`, when the copy weight x saves exceeds what the blocker's copies lose. One
    // level only, and the blocker must not have moved before (each value moves at most once, as
    // below).
    static const bool evict = kBiasEvict.asBool();
    auto tryEvictInto = [&](VReg x, int from, int to) -> bool {
        if (!policyAllows(x, to)) return false;
        VReg blocker = NO_REG;
        for (VReg w : holdersOf[static_cast<size_t>(to)]) {
            if (w == x || w == blocker || colorOf(w) != to) continue;
            if (!interferesQ(x, w)) continue;
            if (blocker != NO_REG) return false;         // two blockers: no single eviction
            blocker = w;
        }
        if (blocker == NO_REG || protectedV.count(blocker)) return false;
        const size_t bi = blocker.num();
        if (bi < everMoved.size() && everMoved[bi]) return false;
        const int64_t gain = static_cast<int64_t>(brokenWeight(x, from)) -
                             static_cast<int64_t>(brokenWeight(x, to));
        if (gain <= 0) return false;
        for (int c2 = 0; c2 < static_cast<int>(k); ++c2) {
            if (c2 == to || c2 == from || !sameTier(to, c2)) continue;
            if (!canTake(blocker, c2)) continue;
            const int64_t loss = static_cast<int64_t>(brokenWeight(blocker, c2)) -
                                 static_cast<int64_t>(brokenWeight(blocker, to));
            if (gain - loss <= 0) continue;
            CFG_DEBUG_PRINT("IntegratedAlloc",
                "  bias-repair: evict v%d c%d -> c%d so v%d takes c%d (gain %lld, loss %lld)\n",
                static_cast<int>(blocker.num()), to, c2, static_cast<int>(x.num()), to,
                static_cast<long long>(gain), static_cast<long long>(loss));
            recolour(blocker, c2);
            recolour(x, to);
            ++st.evicted;
            return true;
        }
        return false;
    };

    size_t repaired = 0;
    // Fixpoint: re-seating one endpoint can satisfy a chained move next round. Run again after
    // each rotation pass below, which can vacate a colour a value was waiting for.
    auto fixpoint = [&]() {
        bool changed = true;
        int guard = 0;
        while (changed && guard++ < 8) {
            changed = false;
            ++st.rounds;
            for (size_t vi = 0; vi < biasAdj.size(); ++vi) {
                const std::vector<BiasEdge>& partners = biasAdj[vi];
                if (partners.empty()) continue;
                VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
                int cv = colorOf(v);
                if (cv < 0) continue;
                if (protectedV.count(v)) continue;          // param/hidden-ret/spilled-param
                ++st.vregVisits;
                for (const BiasEdge& e : partners) {
                    VReg n = e.partner;
                    int cn = colorOf(n);
                    if (cn < 0 || cn == cv) continue;       // unset, or already shared
                    if (protectedV.count(n)) continue;      // don't share a protected color
                    if (copyInterferes(v, e)) continue;     // real move: cannot share
                    if (!sameTier(cv, cn)) continue;        // cross-tier = real call-survival copy
                    ++st.edgeVisits;
                    const size_t roundSlot = (st.rounds >= 1 && st.rounds <= 8)
                                           ? st.rounds - 1 : 7;
                    // EACH VALUE IS RE-SEATED AT MOST ONCE per pass, which is what makes
                    // this a fixpoint rather than an oscillator.
                    //
                    // A value with two bias partners on different colours cannot satisfy
                    // both: it moves to the first partner's colour, which breaks the
                    // second, so the next round moves it to the second's, breaking the
                    // first, forever. Ungated, only `guard < 8` stops it, and the
                    // colouring becomes a function of where the cap falls.
                    //
                    // With the gate, the first beneficial move for a value wins (partner
                    // order is the bias order, so the preferred copy is tried first),
                    // total moves are bounded by the value count, and the later rounds
                    // still do real work: a value that could not move earlier may become
                    // free once a NEIGHBOUR vacates a colour. The cap stays as a belt.
                    const size_t vIdx = v.num();
                    const size_t nIdx = n.num();
                    const bool vFree = vIdx >= everMoved.size() || !everMoved[vIdx];
                    const bool nFree = nIdx >= everMoved.size() || !everMoved[nIdx];
                    // Which value moved, onto which colour, for which partner -- and every
                    // current holder of that colour with the interference answer the move
                    // relied on. A re-seat that overlays two live values is only visible
                    // later, as a post-colouring VERIFY finding naming neither the move nor
                    // the query that allowed it.
                    auto traceReseat = [&](VReg moved, int toColour, VReg partner) {
                        if (!cfgDebugActive()) return;
                        std::string hs;
                        for (VReg w : holdersOf[static_cast<size_t>(toColour)]) {
                            if (w == moved || cs.colorOf(w) != toColour) continue;
                            hs += " v" + std::to_string(static_cast<int>(w.num())) + "=" +
                                  (interferesQ(moved, w) ? "I" : "-");
                        }
                        CFG_DEBUG_PRINT("IntegratedAlloc",
                            "  bias-repair: re-seat v%d -> c%d (partner v%d); holders:%s\n",
                            static_cast<int>(moved.num()), toColour, static_cast<int>(partner.num()), hs.c_str());
                    };
                    if (vFree && profitable(v, cv, cn) && canTake(v, cn)) {
                        traceReseat(v, cn, n);
                        recolour(v, cn); ++repaired; ++st.repairedInRound[roundSlot];
                        changed = true; cv = cn; break;
                    }
                    if (nFree && profitable(n, cn, cv) && canTake(n, cv)) {
                        traceReseat(n, cv, v);
                        recolour(n, cv); ++repaired; ++st.repairedInRound[roundSlot];
                        changed = true;
                    } else if (evict) {
                        // Neither end could take the other's colour as it stands: try making room.
                        if (vFree && tryEvictInto(v, cv, cn)) {
                            ++repaired; ++st.repairedInRound[roundSlot];
                            changed = true; cv = cn; break;
                        }
                        if (nFree && tryEvictInto(n, cn, cv)) {
                            ++repaired; ++st.repairedInRound[roundSlot];
                            changed = true;
                        }
                    }
                }
            }
        }
    };
    fixpoint();
    // Rotation (bias-rotate). The fixpoint moves one value at a time, so a broken copy whose
    // wanted colour is held by a value that itself wants the colour the next one holds stays
    // broken: no single re-seat frees anything, and eviction needs a colour the blocker can go
    // to. And a value is rarely alone on its colour: the copies it already shares a colour with
    // (a loop's header phi, the phi joining the paths through its body, the values feeding them)
    // hold that colour as one, and moving one of them breaks the rest.
    //
    // So the rotation moves GROUPS: a value's group is everything reachable from it over copies
    // that holds the same colour. Follow a chain of groups, each one's broken copies (summed by
    // the colour at their far end) naming the colour it wants and the values holding that colour
    // that interfere with any member, all of them in one group, naming the next, until it closes
    // on its start (a cycle: the groups trade colours) or reaches a colour no interfering value
    // holds (the last group takes it, the first one's colour goes free). Each group then holds a
    // colour only the group it replaced held among its neighbours, so the result is a colouring;
    // it is kept when the broken copy weight over the members' copies falls. cos_f32's vector
    // loop: the header phi, the arm-join phi and the lane path's values were three groups on
    // three colours, a 3-cycle of moves on the hot path every iteration.
    // Where each copy runs, for the traces below (debug only): the blocks holding a move between
    // two values or a phi edge joining them, by the pair. A weight says how often; this says
    // which copy, so a move in the listing can be traced to the decision that left it.
    std::map<std::pair<uint32_t, uint32_t>, std::string> copyAt;
    auto pairOf = [](VReg a, VReg b) {
        const uint32_t x = static_cast<uint32_t>(a.num()), y = static_cast<uint32_t>(b.num());
        return x < y ? std::make_pair(x, y) : std::make_pair(y, x);
    };
    if (cfgDebugActive()) {
        auto note = [&](VReg a, VReg b, const std::string& at) {
            std::string& s = copyAt[pairOf(a, b)];
            if (s.find(at) == std::string::npos) s += (s.empty() ? "" : ",") + at;
        };
        for (const auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            const std::string name = std::string(blk->irBlock->label.c_str()) + "#" + std::to_string(blk->id);
            // The three sources the bias edges come from (the builder above): a phi's edge, named
            // by its predecessor since a preheader's copy and a back edge's differ in rate; a move;
            // and a two-address operation's tie to the source it reuses.
            for (const Instruction& in : blk->irBlock->instructions) {
                if (in.op == OpRegistry::PHI) {
                    for (size_t ai = 0; ai < in.callArgs.size(); ++ai) {
                        if (in.callArgs[ai] == NO_REG) continue;
                        const CFGBlock* p = ai < blk->predecessors.size() ? blk->predecessors[ai] : nullptr;
                        const std::string from = p && p->irBlock
                            ? std::string(p->irBlock->label.c_str()) + "#" + std::to_string(p->id) : "?";
                        note(in.rd, in.callArgs[ai], "phi@" + name + "<-" + from);
                    }
                    continue;
                }
                const VReg s = InstrAccess::moveSource(in);
                if (s != NO_REG && in.rd != NO_REG) { note(in.rd, s, name); continue; }
                ifrules::forEachTwoAddrReuseSource(in, [&](VReg src) { note(in.rd, src, "tie@" + name); });
            }
        }
    }
    auto copyWhere = [&](VReg a, VReg b) -> std::string {
        auto it = copyAt.find(pairOf(a, b));
        return it == copyAt.end() ? std::string("?") : it->second;
    };
    static const bool rotate = kBiasRotate.asBool();
    if (rotate) {
        constexpr size_t kMaxGroup = 32;
        // A pow loop's constants, phi'd through its arms by the spiller, each one colour over
        // from its header phi, close only as one chain of about 30 groups; 16 stopped it short
        // and left 14 moves on the back edge.
        constexpr size_t kMaxChain = 64;
        auto movable = [&](VReg x) {
            return !protectedV.count(x) && !x64::isPhysicalIndex(x) && colorOf(x) >= 0;
        };
        // The rotation's interference queries, counted (BiasRotateCost).
        auto rq = [&](VReg a, VReg b) { ++st.rotQueries; return interferesQ(a, b); };
        // The values one step below has met. Each user clears it first and none calls another
        // while reading it.
        ValueStamps met(cs.colors.size());
        // x's group into `g`, or nothing when it is larger than kMaxGroup (left to the fixpoint).
        auto groupInto = [&](VReg x, std::vector<VReg>& g) {
            const int c = colorOf(x);
            g.assign(1, x);
            met.clear();
            met.add(x);
            for (size_t at = 0; at < g.size(); ++at) {
                const size_t gi = g[at].num();
                if (gi >= biasAdj.size()) continue;
                for (const BiasEdge& e : biasAdj[gi]) {
                    const VReg p = e.partner;
                    if (colorOf(p) != c || !movable(p) || !met.add(p)) continue;
                    g.push_back(p);
                    if (g.size() > kMaxGroup) { g.clear(); return; }
                }
            }
        };
        auto contains = [](const std::vector<VReg>& g, VReg v) {
            return std::find(g.begin(), g.end(), v) != g.end();
        };
        // The colour the group's broken copies want, by summed weight; -1 if none. Under debug,
        // `table` gets every candidate colour and its weight.
        auto wantedOf = [&](const std::vector<VReg>& g, std::string* table) -> int {
            const int cg = colorOf(g.front());
            ColorSet wanted;
            std::array<uint64_t, ColorSet::kCapacity> byColour{};
            auto want = [&](int c, uint64_t w) { wanted.add(c); byColour[static_cast<size_t>(c)] += w; };
            for (VReg m : g) {
                const size_t mi = m.num();
                if (mi >= biasAdj.size()) continue;
                for (const BiasEdge& e : biasAdj[mi]) {
                    const int cp = colorOf(e.partner);
                    if (cp < 0 || cp == cg || protectedV.count(e.partner) || contains(g, e.partner)) continue;
                    if (!sameTier(cg, cp) || copyInterferes(m, e)) continue;
                    want(cp, biasEdgeWeight(e));
                }
            }
            // A call result or returned value off the return register wants it back.
            if (cg != retColour && retColour >= 0 && sameTier(cg, retColour))
                for (VReg m : g)
                    if (m.num() < fixedWant.size())
                        for (const FixedWant& f : fixedWant[m.num()]) want(retColour, f.w);
            int best = -1;
            uint64_t bestW = 0;
            wanted.forEach([&](int c) {
                const uint64_t w = byColour[static_cast<size_t>(c)];
                if (best < 0 || w > bestW) { best = c; bestW = w; }
                if (table) *table += " c" + std::to_string(c) + "=" + std::to_string(w);
            });
            return best;
        };
        auto groupText = [&](const std::vector<VReg>& g) {
            std::string s = "{";
            for (VReg m : g) s += " v" + std::to_string(static_cast<int>(m.num()));
            return s + " }";
        };
        // Which group of the set under construction holds each value (-1: none), reset per start.
        std::vector<int> inSet(cs.colors.size(), -1);
        // How many members of that set hold each colour now. Where none does, "a holder outside
        // the set interferes with m" is the neighbour query, answered from m's own live points
        // instead of a scan of the colour's holders, which was most of the rotation's cost.
        std::vector<uint32_t> setHolds(k, 0u);
        // The colours the set under construction has read: its members', their copy partners',
        // and every colour whose holders it asked about. A failed set reads nothing else that
        // can change (policy and interference are fixed through the repair), so it would fail
        // again until one of these colours changes. `consultedAll` is false once a set has read
        // something not recorded here (a group past its cap, never admitted).
        ColorSet consulted;
        bool consultedAll = true;
        auto consult = [&](int c) { if (c >= 0 && static_cast<uint32_t>(c) < k) consulted.add(c); };
        auto outsideHolderMeets = [&](VReg m, int c) {
            ++st.rotOccQueries;
            return anyNeighbourHasColorQ(m, c, holdersOf[static_cast<size_t>(c)]);
        };
        // The holders of c that may meet a member of g, each once, in holdersOf order, which
        // decides the order blockers join a set in. Every holder of c when they cannot be named.
        // Naming them matters: harness_main's scans had met about 2300 holders each, testing each
        // against the group. Valid until the next call.
        std::vector<VReg> candidates;
        auto blockerCandidates = [&](const std::vector<VReg>& g, int c) -> const std::vector<VReg>& {
            candidates.clear();
            met.clear();
            auto add = [&](VReg w) { if (met.add(w)) candidates.push_back(w); };
            bool named = true;
            for (VReg m : g) named = named && blockersQ(m, c, add);
            if (!named) {
                ++st.rotUnnamed;
                for (VReg w : holdersOf[static_cast<size_t>(c)])
                    if (colorOf(w) == c) add(w);
            }
            std::sort(candidates.begin(), candidates.end(),
                      [&](VReg a, VReg b) { return holderPos[a.num()] < holderPos[b.num()]; });
            return candidates;
        };
        // The set's unit: a value's whole group, or the value alone. Groups first: they keep the
        // copies a group already shares. Values second: moving one member out of its group breaks
        // a cheaper copy to reach a hotter one (pow_f64's arm-join phi v2273 joins its header phi
        // only without v2253, whose own neighbour holds the colour). The weight check decides.
        auto unitInto = [&](VReg x, bool wholeGroups, std::vector<VReg>& g) {
            if (wholeGroups) groupInto(x, g);
            else g.assign(1, x);
        };
        // What seating a value on `c` adds to the function beyond its copies: a callee-saved
        // colour no value holds yet costs a save in the prologue and a restore in the epilogue,
        // priced at the entry's frequency. exp_f32's rotation sent a blocker to rbp, free and
        // first of its tier, to join two copies, and put a push and a pop in every call.
        const uint64_t saveRestore = cfg.entry ? 2 * std::max<uint64_t>(BlockFrequencyAnalysis::freq(cfg.entry), 1u) : 2u;
        auto heldByAny = [&](int c) {
            for (VReg w : holdersOf[static_cast<size_t>(c)])
                if (colorOf(w) == c) return true;
            return false;
        };
        auto openingCost = [&](int c) -> uint64_t {
            return haveMask && !callerSaved.contains(c) && !heldByAny(c) ? saveRestore : 0u;
        };
        // A colour `g` can take with nothing in its way: no value holding it outside the set
        // interferes with a member, and policy lets every member take it. The cheapest by the
        // members' broken copies and its opening cost; -1 when there is none. For a blocker with
        // no copy to follow, which only has to make room.
        auto freeColourOf = [&](const std::vector<VReg>& g) -> int {
            const int cg = colorOf(g.front());
            int best = -1;
            uint64_t bestW = 0;
            for (int c = 0; c < static_cast<int>(k); ++c) {
                if (c == cg || !sameTier(cg, c)) continue;
                consult(c);
                bool ok = true;
                for (VReg m : g) ok = ok && policyAllows(m, c);
                if (ok && setHolds[static_cast<size_t>(c)] == 0u) {
                    for (VReg m : g)
                        if (outsideHolderMeets(m, c)) { ok = false; break; }
                } else if (ok) {
                    for (VReg w : blockerCandidates(g, c)) {
                        if (!ok) break;
                        ++st.rotFreeSteps;
                        if (inSet[w.num()] >= 0) continue;
                        for (VReg m : g)
                            if (rq(m, w)) { ok = false; break; }
                    }
                }
                if (!ok) continue;
                uint64_t w = openingCost(c);
                for (VReg m : g) w += brokenWeight(m, c);
                if (best < 0 || w < bestW) { best = c; bestW = w; }
            }
            return best;
        };
        // The set under construction: its groups are chain[0 .. groups), each going from `from`
        // to `to`. Kept across sets for their storage, one group past the cap, for the group
        // the cap turns away.
        std::vector<std::vector<VReg>> chain(kMaxChain + 1);
        size_t groups = 0;
        std::vector<int> from, to;
        // One set from `x0`, whose unit the caller has put in chain[0]; true when it was applied.
        auto trySet = [&](VReg x0, bool wholeGroups) -> bool {
            // The set: the start's unit, then every unit holding a colour a member wants and
            // interfering with that member, each wanting a colour of its own, or, wanting none,
            // a colour free for it. It closes when every blocker is already in it; then all of it
            // moves at once. A chain is the case where each member has one blocking unit, a cycle
            // the case where the last one's is the start's; cos_f32's arm-join phi is blocked by
            // two, both leaving.
            groups = 0;
            to.clear();
            bool closes = true;
            const char* stop = "";
            // The set's record, printed with its outcome: each group, why it joined (the start, or
            // the member it blocks on which colour), and the colours its broken copies want.
            const bool dbg = cfgDebugActive();
            std::vector<std::string> why;
            std::vector<std::string> wants;
            // Takes the group waiting in chain[groups]. `because` is read under debug only.
            auto admit = [&](std::string because) -> bool {
                const std::vector<VReg>& g = chain[groups];
                if (g.empty()) { stop = "group cap"; consultedAll = false; return false; }
                if (groups >= kMaxChain) { stop = "set cap"; consultedAll = false; return false; }
                ++st.rotGroups;
                for (VReg m : g) {
                    inSet[m.num()] = static_cast<int>(groups);
                    ++setHolds[static_cast<size_t>(colorOf(m))];
                    consult(colorOf(m));
                    if (m.num() < biasAdj.size())
                        for (const BiasEdge& e : biasAdj[m.num()]) consult(colorOf(e.partner));
                }
                ++groups;
                to.push_back(-1);
                if (dbg) {
                    why.push_back(std::move(because));
                    wants.emplace_back();
                }
                return true;
            };
            ++st.rotSets;
            closes = admit("start");
            for (size_t i = 0; closes && i < groups; ++i) {
                int c = wantedOf(chain[i], dbg ? &wants[i] : nullptr);
                bool allowed = c >= 0;
                for (VReg m : chain[i]) allowed = allowed && policyAllows(m, c);
                if (!allowed) {
                    // The start must follow a copy; a blocker need only leave.
                    if (i == 0) { stop = c < 0 ? "no broken copy" : "policy"; closes = false; break; }
                    c = freeColourOf(chain[i]);
                    if (c < 0) { stop = "blocker with no free colour"; closes = false; break; }
                    if (dbg) wants[i] += " (free c" + std::to_string(c) + ")";
                }
                to[i] = c;
                consult(c);
                // A free colour has no holder outside the set in the way, by its choice; a wanted
                // one has none either when no holder at all meets a member.
                if (!allowed) continue;
                bool blocked = false;
                for (VReg m : chain[i])
                    if (outsideHolderMeets(m, c)) { blocked = true; break; }
                if (!blocked) continue;
                ++st.rotScans;
                for (VReg w : blockerCandidates(chain[i], c)) {
                    ++st.rotHolderSteps;
                    if (inSet[w.num()] >= 0) continue;
                    VReg hit = NO_REG;
                    for (VReg m : chain[i])
                        if (rq(m, w)) { hit = m; break; }
                    if (hit == NO_REG) continue;
                    std::string because;
                    if (dbg)
                        because = "blocks group " + std::to_string(i) + " on c" + std::to_string(c) + " (v" +
                                  std::to_string(static_cast<int>(w.num())) + " meets v" +
                                  std::to_string(static_cast<int>(hit.num())) + ")";
                    if (!movable(w)) { stop = "fixed blocker"; closes = false; break; }
                    unitInto(w, wholeGroups, chain[groups]);
                    if (!admit(std::move(because))) { closes = false; break; }
                }
            }
            for (size_t i = 0; i < groups; ++i)
                for (VReg m : chain[i]) {
                    inSet[m.num()] = -1;
                    --setHolds[static_cast<size_t>(colorOf(m))];
                }
            auto printSet = [&](const char* outcome) {
                if (!dbg) return;
                CFG_DEBUG_PRINT("IntegratedAlloc", "  bias-rotate set from v%d (%s): %s\n",
                                static_cast<int>(x0.num()), wholeGroups ? "groups" : "values", outcome);
                for (size_t i = 0; i < groups; ++i)
                    CFG_DEBUG_PRINT("IntegratedAlloc", "    group %zu %s c%d -> c%d, %s; wants%s\n", i,
                                    groupText(chain[i]).c_str(), colorOf(chain[i].front()), to[i],
                                    why[i].c_str(), wants[i].empty() ? " nothing" : wants[i].c_str());
            };
            if (!closes) {
                if (dbg && groups > 1) printSet((std::string("stops: ") + stop).c_str());
                CFG_DEBUG_PRINT("BiasRotateStop", "  v%d %s: %s after %zu groups\n", static_cast<int>(x0.num()),
                                wholeGroups ? "groups" : "values", stop, groups);
                return false;
            }
            // A single value alone is the fixpoint's; a single group moving onto a free colour
            // is not, and is kept here.
            if (groups == 0 || (groups == 1 && chain[0].size() == 1)) return false;
            // Two groups that do not interfere may share a colour, and so be sent to one: then
            // they must not interfere with each other either.
            bool clash = false;
            std::string clashText;
            for (size_t a = 0; a < groups && !clash; ++a)
                for (size_t b = a + 1; b < groups && !clash; ++b) {
                    if (to[a] != to[b]) continue;
                    for (VReg x : chain[a])
                        for (VReg y : chain[b])
                            if (!clash && rq(x, y)) {
                                clash = true;
                                if (dbg)
                                    clashText = "rejected: groups " + std::to_string(a) + " and " +
                                                std::to_string(b) + " both go to c" + std::to_string(to[a]) +
                                                " and v" + std::to_string(static_cast<int>(x.num())) +
                                                " meets v" + std::to_string(static_cast<int>(y.num()));
                            }
                }
            if (clash) { printSet(clashText.c_str()); return false; }
            from.assign(groups, -1);
            uint64_t before = 0, after = 0;
            // Each copy of a member whose state the move changes, once per pair.
            struct EdgeState { VReg a, b; uint64_t w; bool brokenBefore; };
            std::vector<EdgeState> edges;
            std::set<std::pair<uint32_t, uint32_t>> seenEdge;
            for (size_t i = 0; i < groups; ++i) {
                from[i] = colorOf(chain[i].front());
                for (VReg m : chain[i]) {
                    before += brokenWeight(m, from[i]);
                    if (!dbg || m.num() >= biasAdj.size()) continue;
                    for (const BiasEdge& e : biasAdj[m.num()])
                        if (seenEdge.insert(pairOf(m, e.partner)).second)
                            edges.push_back({ m, e.partner, biasEdgeWeight(e), colorOf(e.partner) != from[i] });
                }
            }
            // The callee-saved colours the function saves before the move and after it, each a
            // save and a restore: a colour the set leaves can close one, a colour it takes can
            // open one, unless a value outside the set holds it either way.
            met.clear();
            ColorSet left, taken;
            for (size_t i = 0; i < groups; ++i) {
                for (VReg m : chain[i]) met.add(m);
                left.add(from[i]);
                taken.add(to[i]);
            }
            uint64_t savesBefore = 0, savesAfter = 0;
            if (haveMask)
                ((left | taken) - callerSaved).forEach([&](int c) {
                    bool outside = false;
                    for (VReg w : holdersOf[static_cast<size_t>(c)])
                        if (colorOf(w) == c && !met.has(w)) { outside = true; break; }
                    if (outside || left.contains(c)) savesBefore += saveRestore;
                    if (outside || taken.contains(c)) savesAfter += saveRestore;
                });
            before += savesBefore;
            after += savesAfter;
            for (size_t i = 0; i < groups; ++i)
                for (VReg m : chain[i]) cs.colors[m.num()] = to[i];
            for (size_t i = 0; i < groups; ++i)
                for (VReg m : chain[i]) after += brokenWeight(m, to[i]);
            std::vector<std::string> changes;
            for (const EdgeState& es : edges) {
                const bool brokenAfter = colorOf(es.a) != colorOf(es.b);
                if (brokenAfter == es.brokenBefore) continue;
                changes.push_back("v" + std::to_string(static_cast<int>(es.a.num())) + " / v" +
                                  std::to_string(static_cast<int>(es.b.num())) + " weight " + std::to_string(es.w) +
                                  " at " + copyWhere(es.a, es.b) +
                                  (brokenAfter ? ": joined -> broken" : ": broken -> joined"));
            }
            for (size_t i = 0; i < groups; ++i)
                for (VReg m : chain[i]) cs.colors[m.num()] = from[i];
            if (dbg) {
                std::string outcome = std::string(after < before ? "applied" : "rejected") + ", weight " +
                                      std::to_string(before) + " -> " + std::to_string(after);
                if (savesBefore != savesAfter)
                    outcome += " (callee saves " + std::to_string(savesBefore) + " -> " + std::to_string(savesAfter) + ")";
                printSet(outcome.c_str());
                for (const std::string& ch : changes)
                    CFG_DEBUG_PRINT("IntegratedAlloc", "      %s\n", ch.c_str());
            }
            if (after >= before) return false;
            for (size_t i = 0; i < groups; ++i) {
                for (VReg m : chain[i]) recolour(m, to[i]);
                repaired += chain[i].size();
            }
            ++st.rotations;
            return true;
        };
        // Each value starts at most one set per pass; a group's start spends the group. A set
        // can vacate a colour that an earlier start, or a single value, was blocked on (pow_f64's
        // back-edge constant v2312 waited on c11, which another set moved v2283 off after v2312's
        // own set had hit the cap), so the passes and the fixpoint alternate until a round applies
        // no set. Every applied set lowers the broken weight, so the rounds end; the cap is a belt.
        constexpr int kMaxRotateRounds = 4;
        // Per pass kind, each start's last failure: the epoch after it (0: none) and the colours
        // it consulted. Most starts fail the same way every round (harness_main: 1317 of 1818
        // starts that reached a scan were tried in all four rounds), and a round runs again when
        // any set applied, however far away.
        struct Failure { uint64_t at = 0; ColorSet consulted; };
        std::vector<Failure> failed[2] = { std::vector<Failure>(biasAdj.size()), std::vector<Failure>(biasAdj.size()) };
        auto unchangedSince = [&](const Failure& f) {
            if (f.at == 0) return false;
            bool same = true;
            f.consulted.forEach([&](int c) { same = same && colourEpoch[static_cast<size_t>(c)] < f.at; });
            return same;
        };
        for (int round = 0; round < kMaxRotateRounds; ++round) {
            const size_t appliedBefore = st.rotations;
            for (const bool wholeGroups : { true, false }) {
                std::vector<uint8_t> tried(cs.colors.size(), 0u);
                std::vector<Failure>& failedHere = failed[wholeGroups ? 0 : 1];
                for (size_t vi = 0; vi < biasAdj.size(); ++vi) {
                    if (biasAdj[vi].empty() || (vi < tried.size() && tried[vi])) continue;
                    const VReg x0 = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
                    if (!movable(x0)) continue;
                    unitInto(x0, wholeGroups, chain[0]);
                    for (VReg m : chain[0])
                        if (m.num() < tried.size()) tried[m.num()] = 1u;
                    if (unchangedSince(failedHere[vi])) { ++st.rotSkipped; continue; }
                    consulted = ColorSet();
                    consultedAll = true;
                    if (trySet(x0, wholeGroups)) failedHere[vi] = Failure();
                    else failedHere[vi] = consultedAll ? Failure{ epoch + 1, consulted } : Failure();
                }
            }
            if (st.rotations == appliedBefore) break;
            fixpoint();
        }
    }
    // Every copy the fixpoint leaves broken, once per pair, and what kept each end off the
    // other's colour: a real interference, a tier, or per direction a value already moved, a
    // policy refusal (pinned, hinted, forbidden, callee-only), a net loss over the value's
    // other copies, or the holders of the colour it would need that interfere with it. A copy
    // left on a loop's back edge is otherwise visible only in the listing.
    if (cfgDebugActive()) {
        auto whyNot = [&](VReg x, int to) -> std::string {
            const size_t xi = x.num();
            if (protectedV.count(x)) return "protected";
            if (xi < everMoved.size() && everMoved[xi]) return "moved-already";
            if (!policyAllows(x, to)) {
                if (const int pc = cs.preferredColorOf(x); pc >= 0 && pc != to) return "hinted c" + std::to_string(pc);
                if (forbidden(x, to)) return "forbidden";
                return "policy";
            }
            std::string hs;
            for (VReg w : holdersOf[static_cast<size_t>(to)])
                if (w != x && colorOf(w) == to && interferesQ(x, w))
                    hs += " v" + std::to_string(static_cast<int>(w.num()));
            if (!hs.empty()) return "held-by" + hs;
            const uint64_t here = brokenWeight(x, colorOf(x)), there = brokenWeight(x, to);
            if (there > here) return "net-loss";
            // Nothing in the way: the fixpoint would have taken it, unless no pass ran after it
            // became free.
            return "free (" + std::to_string(here) + " -> " + std::to_string(there) + ")";
        };
        for (size_t vi = 0; vi < biasAdj.size(); ++vi) {
            if (biasAdj[vi].empty()) continue;   // as the fixpoint: only ids with copies name a register
            const VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
            const int cv = colorOf(v);
            if (cv < 0) continue;
            for (const BiasEdge& e : biasAdj[vi]) {
                const VReg n = e.partner;
                const int cn = colorOf(n);
                if (cn < 0 || cn == cv || n.num() < vi) continue;
                if (protectedV.count(v) || protectedV.count(n)) continue;   // as the fixpoint
                if (x64::isPhysicalIndex(v) || x64::isPhysicalIndex(n)) continue;
                std::string why;
                if (interferesQ(v, n)) why = "interfere";
                else if (!sameTier(cv, cn)) why = "tier";
                else why = "v" + std::to_string(static_cast<int>(v.num())) + "->c" + std::to_string(cn) + ": " +
                           whyNot(v, cn) + "; v" + std::to_string(static_cast<int>(n.num())) + "->c" +
                           std::to_string(cv) + ": " + whyNot(n, cv);
                CFG_DEBUG_PRINT("IntegratedAlloc", "  bias-broken v%d c%d / v%d c%d weight %llu at %s: %s\n",
                                static_cast<int>(v.num()), cv, static_cast<int>(n.num()), cn,
                                static_cast<unsigned long long>(biasEdgeWeight(e)),
                                copyWhere(v, n).c_str(), why.c_str());
            }
        }
        // Every call result or returned value left off the return register: a copy at its call
        // or return.
        for (size_t vi = 0; vi < fixedWant.size(); ++vi) {
            if (fixedWant[vi].empty()) continue;
            const VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
            const int cv = colorOf(v);
            if (cv < 0 || cv == retColour) continue;
            for (const FixedWant& f : fixedWant[vi])
                CFG_DEBUG_PRINT("IntegratedAlloc", "  fixed-broken v%d c%d, return register c%d, weight %llu at #%zu: %s\n",
                                static_cast<int>(vi), cv, retColour, static_cast<unsigned long long>(f.w), f.blockId,
                                whyNot(v, retColour).c_str());
        }
    }
    st.repaired = repaired;
    return repaired;
}

// One line per (function, class) naming which term dominates. `scanSteps` is the
// one that can make this pass most of a compile: without the holder index it is
// `colorQueries x numVars` on the IQ path, which has no neighbour list.
static void reportBiasRepairStats(const CFG& cfg, const char* path,
                                  const BiasRepairStats& st) {
    if (!cfgDebugActive()) return;
    CFG_DEBUG_PRINT("IntegratedAlloc",
        "  bias-repair[%s] %s: rounds=%zu vregVisits=%zu edgeVisits=%zu "
        "colorQueries=%zu scanSteps=%zu interferes=%zu repaired=%zu"
        " perRound=%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",
        path, cfg.function ? cfg.function->name.c_str() : "?",
        st.rounds, st.vregVisits, st.edgeVisits,
        st.colorQueries, st.scanSteps, st.interferesCalls, st.repaired,
        st.repairedInRound[0], st.repairedInRound[1], st.repairedInRound[2],
        st.repairedInRound[3], st.repairedInRound[4], st.repairedInRound[5],
        st.repairedInRound[6], st.repairedInRound[7]);
    CFG_DEBUG_PRINT("IntegratedAlloc",
        "  bias-repair[%s] %s: distinctMoved=%zu reRepairs=%zu evicted=%zu rotations=%zu\n",
        path, cfg.function ? cfg.function->name.c_str() : "?",
        st.distinctMoved, st.reRepairs, st.evicted, st.rotations);
    CFG_DEBUG_PRINT("BiasRotateCost",
        "  %s: sets=%zu skipped=%zu groups=%zu scans=%zu holderSteps=%zu freeSteps=%zu queries=%zu "
        "neighbourQueries=%zu unnamed=%zu applied=%zu\n",
        cfg.function ? cfg.function->name.c_str() : "?",
        st.rotSets, st.rotSkipped, st.rotGroups, st.rotScans, st.rotHolderSteps, st.rotFreeSteps,
        st.rotQueries, st.rotOccQueries, st.rotUnnamed, st.rotations);
}


size_t IntegratedSpillColor::biasRepairColors(
    const CFG& cfg,
    const InterferenceGraph& g,
    ClassState& cs,
    const BiasAdj& biasAdj)
{
    BiasRepairStats st;
    auto interferesQ = [&](VReg u, VReg v) { return g.interferes(u, v); };
    // `holders` unused here: walking v's own adjacency is already O(degree), so
    // the inverted index buys this path nothing.
    auto anyNeighbourHasColorQ = [&](VReg v, int c,
                                     const std::vector<VReg>&) {
        bool found = false;
        g.neighbors(v).forEachSetBit([&](size_t b) {
            if (found) return;
            ++st.scanSteps;
            if (cs.colorOf(g.nodeReg(b)) == c) found = true;
        });
        return found;
    };
    auto blockersQ = [&](VReg v, int c, auto&& f) {
        g.neighbors(v).forEachSetBit([&](size_t b) {
            const VReg w = g.nodeReg(b);
            if (cs.colorOf(w) == c) f(w);
        });
        return true;
    };
    size_t rep = biasRepairColorsCore(cfg, cs, biasAdj,
                                      interferesQ, anyNeighbourHasColorQ, blockersQ,
                                      /*occ=*/nullptr, st);
    reportBiasRepairStats(cfg, "ig", st);
    return rep;
}


size_t IntegratedSpillColor::biasRepairColors(
    const CFG& cfg,
    const InterferenceQuery& q,
    ClassState& cs,
    const BiasAdj& biasAdj,
    ColourOccupancy* occ)
{
    BiasRepairStats st;
    auto interferesQ = [&](VReg u, VReg v) { return q.interferes(u, v); };
    // Without an enumerated neighbour list, ask the dual question : for every
    // vreg `w` that currently HOLDS color c, does it interfere with v ?
    //
    // `holders` is the caller's per-colour inverted index, so this walks c's
    // holders -- O(holders(c)) -- instead of the whole dense `cs.colors`.
    // Entries can be STALE (the index appends on re-seat rather than
    // removing), hence the colour re-check.
    auto holderScan = [&](VReg v, int c, const std::vector<VReg>& holders) {
        st.scanSteps += holders.size();
        for (VReg w : holders) {
            if (w == v) continue;
            if (cs.colorOf(w) != c) continue;          // stale index entry
            ++st.interferesCalls;
            if (q.interferes(v, w)) return true;
        }
        return false;
    };
    // The occupancy answer: one pass over v's OWN live points, plus the forced
    // edges an overlap test cannot see (see ColourOccupancy's comment -- those
    // pairs do not overlap by construction, which is why they were forced).
    auto occupancyQuery = [&](VReg v, int c) {
        bool forced = false;
        q.forEachForcedPartner(v, [&](VReg w) {
            if (!forced && cs.colorOf(w) == c) forced = true;
        });
        if (forced) return true;
        return occ->taken(v, c);
    };
    static const bool verify = kBiasOccupancyVerify.asBool();
    auto anyNeighbourHasColorQ = [&](VReg v, int c,
                                     const std::vector<VReg>& holders) {
        const bool useOcc = (occ != nullptr) && occ->usable;
        if (useOcc && !verify) return occupancyQuery(v, c);
        if (!useOcc) return holderScan(v, c, holders);
        // Equivalence harness (PHORM_BIAS_OCCUPANCY_VERIFY): both answers, and a
        // report on any disagreement. The scan is the reference -- it is the one
        // built from `interferes()` itself -- so it also decides the outcome here,
        // which keeps a verify run's codegen identical to a scan run's.
        const bool viaOcc  = occupancyQuery(v, c);
        const bool viaScan = holderScan(v, c, holders);
        if (viaOcc != viaScan) {
            std::fprintf(stderr,
                "[bias-occupancy] MISMATCH %s v%d colour %d : occupancy=%d scan=%d\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                static_cast<int>(v.num()), c, (int)viaOcc, (int)viaScan);
        }
        return viaScan;
    };
    // The occupancy names the one holder at each of v's points; the forced partners it cannot
    // see are added. Under the verify harness the scan stays the reference.
    auto blockersQ = [&](VReg v, int c, auto&& f) {
        if (occ == nullptr || !occ->usable || verify) return false;
        q.forEachForcedPartner(v, [&](VReg w) { if (cs.colorOf(w) == c) f(w); });
        return occ->forEachHolderAt(v, c, [&](uint32_t id) { f(cfg.function->regOf(VRegId{ id })); });
    };
    size_t rep = biasRepairColorsCore(cfg, cs, biasAdj,
                                      interferesQ, anyNeighbourHasColorQ, blockersQ, occ, st);
    reportBiasRepairStats(cfg, "iq", st);
    return rep;
}

// Everything one colorClassIntegrated call shares between its phases: the call's
// arguments, the colouring-round state, and the owning allocator.
struct ClassColorRun {
    IntegratedSpillColor& o;
    CFG& cfg;
    AnalysisManager& am;
    ClassState& cs;
    bool isXmm;
    size_t entryNumVars = 0;
    int roundBudget = 0;
    bool domWalkWanted = false;
    bool useDomWalk = false;
    std::shared_ptr<InterferenceGraph> gPtr{};
    BiasAdj biasAdj{};
    int finalRound = -1;
    bool succeeded = false;

    bool execute();
    void begin();
    std::shared_ptr<InterferenceGraph> getGraph();
    void reseedAcrossCallConstraints();
    void auditExit();
    void markTightValues();
    void markLowNeighbours();
    template <class F>
    void markLiveAt(std::vector<bool>& out, F&& qualifies);
    bool sweep();
    void repairBias();
    bool retryWithScarcityForced();
    bool relieveFailingClique(int round);
    void resetAfterSpillRound();
    void resetColours();
    void requireGprsColoured(int round) const;
};

// Expand the staged (pending*) sparse setter inputs into the dense
// per-class storage. numVars comes from SsaLivenessAnalysis -- the
// first analysis we'll need below anyway -- so building the dense
// forms here costs one bitvector / vector resize per coloring pass
// and pays back at every cs.colors[v] / cs.forbiddenColors[v] /
// cs.mustBeCalleeSaved.test(v) lookup in the hot loop.
void expandPendingToDense(CFG& cfg, AnalysisManager& am, ClassState& cs)
{
    // colorClassIntegrated sub-phase breakdown (with IFGBuild/Sweep/
    // BiasRepair below): decomposes the Ssa::SpillColor scope so the
    // per-module CFG timing shows coloring bookkeeping vs the spill +
    // re-analysis cost that actually dominates large functions.
    CFG_PASS_TIME("Ssa::Color::DenseSetup");
    auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);
    const size_t nv = liveness ? liveness->numVars : 0;
    cs.numVars = nv;
    cs.colors.assign(nv, -1);
    cs.mustBeCalleeSaved = BitVector(nv);
    for (VReg v : cs.pendingMustBeCalleeSaved) {
        if (v.num() < nv) cs.mustBeCalleeSaved.set(v.num());
    }
    cs.pendingMustBeCalleeSaved.clear();
    cs.setSavedAroundCalls(cs.pendingSavedAroundCalls);
    cs.pendingSavedAroundCalls.clear();
    // VRegToColors / VRegToU32 / VRegToInt are dense vectors indexed by VReg ; the
    // pending* form is the same shape produced by the compute helpers.
    // Truncate/pad to nv (the BeladySpiller may mint fresh vregs above
    // the producer's high-water mark ; those default to empty / 0u / -1).
    cs.forbiddenColors = std::move(cs.pendingForbiddenColors);
    cs.forbiddenColors.resize(nv);
    cs.pendingForbiddenColors.clear();
    cs.forbidReason = std::move(cs.pendingForbidReason);
    if (!cs.forbidReason.empty()) cs.forbidReason.resize(nv, 0u);
    cs.pendingForbidReason.clear();
    cs.relaxedLost = std::move(cs.pendingRelaxedLost);
    cs.relaxedLost.resize(nv);
    cs.pendingRelaxedLost.clear();
    cs.preferredColors = std::move(cs.pendingPreferredColors);
    cs.preferredColors.resize(nv, -1);
    cs.pendingPreferredColors.clear();
    cs.resetSpillAroundCall();
}

bool IntegratedSpillColor::colorClassIntegrated(
    CFG& cfg, AnalysisManager& am,
    ClassState& cs)
{
    expandPendingToDense(cfg, am, cs);
    ClassColorRun run{*this, cfg, am, cs, cs.file == RegFile::XMM};
    return run.execute();
}

// The colouring-round loop: colour, and on failure relieve the failing clique and retry.
bool ClassColorRun::execute()
{
    begin();

    // Integrated spill-emission loop. On color failure, first try the
    // surgical round -- remove dead RELOADs whose defs are in the failing
    // clique (spillRoundDeadReloads); if there are none, pick a live
    // victim by farthest-next-use and emit per-use SPILL/RELOAD
    // (spillRoundLiveVictim); then retry. Functions that color first-try
    // (the vast majority) never enter a spill round.
    bool spillRoundRun = false;
    for (int round = 0; round < roundBudget; ++round) {
        finalRound = round;
        if (sweep()) {
            // Post-color bias repair: re-seat surviving non-interfering move /
            // two-address pairs onto a shared colour (order-independent -- the
            // biased greedy `pick()` only coalesces when the partner was already
            // coloured along the PEO). The two-address affinity bias feeds it the
            // high-value result<->dead-operand pairs. `SKIP_BIAS_REPAIR` is the
            // off-switch.
            if (!kSkipBiasRepair) {
                repairBias();
            }
            if (round > 0) {
                CFG_DEBUG_PRINT("IntegratedAlloc",
                    "  spill round %d: succeeded\n", round);
            }
            if (cs.file != RegFile::GPR && round > 0) requireGprsColoured(round);
            succeeded = true;
            auditExit();
            return true;
        }

        if (cfg.function) ++cfg.function->colourRetries;
        // A first failure on a 32-register vector file can be a colour CHOICE: a value free to use
        // any register took one of the sixteen low ones a value forbidden xmm16..31 then needs
        // (math_array.expm1 at v4/256: 15 low-only values and one free value held all sixteen,
        // two upper registers stood empty). Recolouring with the scarcity preference forced
        // seats it without touching the IR.
        if (retryWithScarcityForced()) continue;

        // The spiller budgets every point to k, so a failure the recolouring cannot fix is a
        // stage after it adding pressure it never counted. None does today (2026-12-14: no colour
        // retry across 3,046 functions at -O2): a finding, once per function and file, before
        // its first spill round, so one appearing fails the gate instead of being rescued
        // silently. The remedy is in findings_queue ("the allocator's stages each re-derive
        // register occupancy", Closed).
        if (!spillRoundRun && phorm_verify::enabled())
            phorm_verify::record("ssa-colour", cfg.function ? cfg.function->name.c_str() : "?",
                                 regFileName(cs.file), "colour-retry",
                                 "colouring failed after spilling: a stage after the spiller added "
                                 "register pressure it did not budget");
        spillRoundRun = true;

        if (!relieveFailingClique(round)) return false;

        resetAfterSpillRound();
    }
    // Budget exhausted. roundBudget is >= ~2*numVars (provably >= the natural
    // convergence point), so reaching here means a round kept reporting progress
    // without converging -- a non-termination bug, NOT infeasible IR (genuine
    // infeasibility exits via the no-progress `return false` inside the loop and
    // is handled by the outer in-place net + the downstream hard-error report).
    // Surface it loudly rather than silently mis-coloring or capping.
    auditExit();
    throw std::runtime_error(
        std::string("IntegratedSpillColor: recovery spill did not converge in ")
        + std::to_string(roundBudget) + " rounds for "
        + (cfg.function ? cfg.function->name.c_str() : "?")
        + " (class=" + (cs.file == RegFile::XMM ? "XMM" : cs.file == RegFile::MASK ? "MASK" : "GPR")
        + ", numVars=" + std::to_string(entryNumVars)
        + "); the progress-guaranteed loop should bail far below this scaled budget.");
}

// After an XMM class needed spill rounds: every GPR-class virtual register in the IR has a GPR
// colour. The GPR class is coloured first, and an XMM round that rematerializes a GPR-rooted
// chain (`mov_ri; vmovd; vpbroadcast`, remat.cpp) mints GPR names after it, which would otherwise
// reach RegRewrite uncoloured and fail there without naming the cause. Only on that path, so it
// costs nothing otherwise.
void ClassColorRun::requireGprsColoured(int round) const
{
    // The class comes from the function's own vreg types (isGprVirtual), not from which operand
    // list names the register: a SPILL / RELOAD's class is per instruction, and getXmmUses reads
    // the opcode table, so an XMM spill's source would look like a GPR.
    const ClassState& gpr = o.gpr();
    VRegList all;
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        for (const Instruction& in : block->irBlock->instructions) {
            all.clear();
            InstrAccess::getAllUses(in, all);
            all.push_back(InstrAccess::getDef(in));
            for (VReg v : all) {
                if (!InstrAccess::isGprVirtual(v, cfg.function)) continue;
                const size_t i = v.num();
                if (i < gpr.colors.size() && gpr.colors[i] >= 0) continue;
                throw std::runtime_error(
                    std::string("IntegratedSpillColor: XMM spill round ") + std::to_string(round) +
                    " left GPR v" + std::to_string(static_cast<int>(v.num())) + " uncoloured in `" + renderInstr(in) +
                    "` (function " + (cfg.function ? cfg.function->name.c_str() : "?") +
                    "): the round minted it after the GPR class was coloured, as a GPR-rooted"
                    " rematerialization does");
            }
        }
    }
}

// Size the round budget, choose the colourer, and build the per-class state the rounds read.
void ClassColorRun::begin()
{
    // Each round makes monotone progress -- it either removes >=1 dead RELOAD
    // (finite: bounded by the reloads BeladySpill emitted) or spills >=1 live
    // victim (strictly lowering real pressure). The loop terminates on SUCCESS
    // or on a no-progress bail (a round that removes no dead RELOAD and spills
    // no live victim -> handed to the outer in-place net). The budget is a
    // SANITY backstop, NOT the termination condition: each productive round
    // spills a DISTINCT value (spillRoundLiveVictim skips `alreadySpilled`),
    // and a spilled value leaves the register file at EVERY point it was live,
    // so <= numVars spills suffice to drive max-pressure <= k; interleaved
    // dead-RELOAD clears add ~numVars more. So the loop provably converges
    // within ~2*numVars rounds. The budget must be generous and scale with the
    // function: dead-RELOAD removal is gated AHEAD of live-victim spilling and
    // yields one reload per round on the rotating per-phi cliques of a
    // loop-reduction header, so the live-victim path doesn't engage until those
    // spurious reloads exhaust. This loop only runs on a coloring failure, so
    // the bound costs nothing on the common path. REACHING it means a round kept
    // reporting progress without converging -- a non-termination bug, surfaced
    // as a throw.
    entryNumVars = cs.numVars;
    roundBudget = 4 * static_cast<int>(entryNumVars) + 256;


    // `domwalk-color` gate: the inner sweep routes through tryColorOnceDomWalk
    // (chordal dom-tree walk, no explicit IG). Default ON. Its speed depends
    // on building no V*V graph at all: the dom-walk doesn't consult one in the
    // round loop, and biasRepairColors routes through InterferenceQuery (an IG
    // rebuilt per round and for bias repair costs more than the walk saves).
    // PHORM_DOMWALK_COLOR=0 is the off-switch for bisection / fallback.
    static const bool domWalkFlag = kDomWalkColor.asBool();   // default ON (=0 disables)
    domWalkWanted = domWalkFlag;

    // PHORM_PHI_COLOR_RESERVE. The phi-align colour
    // reservation must see a loop-carried phi's *future* affiliate (defined
    // later in program order) as an interfering neighbour of the thief. The
    // dom-walk colourer only sees already-coloured earlier-in-PEO values at a
    // def point, so the affiliate is invisible there; the explicit-IG colourer
    // carries the full (symmetric) edge set and can. Route the recolour pass
    // (skipInternalSpillPhase_ -- a pure, bounded quality pass) through the
    // explicit IG when reservation is active. Inert otherwise: flag off, or no
    // align hints supplied (main colour pass), keeps the dom-walk fast path.
    static const bool kReserveFlag = kPhiColorReserve.asBool();
    const bool reserveWantsExplicitIg =
        kReserveFlag && o.skipInternalSpillPhase_ &&
        !o.alignReserveFor(cs.file).empty();
    useDomWalk = domWalkWanted && !reserveWantsExplicitIg;

    // The dom-walk colorer doesn't read the graph -- defer the build until
    // biasRepairColors actually needs it on the success path. tryColorOnce
    // consumes it on every round, so build eagerly for it.
    gPtr = useDomWalk ? nullptr : getGraph();
    biasAdj = [&]{ CFG_PASS_TIME("Ssa::Color::BiasAdj");
                   return IntegratedSpillColor::buildBiasAdjacency(cfg, am); }();

    { CFG_PASS_TIME("Ssa::Color::ReseedCallee");
      reseedAcrossCallConstraints(); }
    // The reseed above also rebuilds the forbid half, and must run here, before
    // round 0: the forbid staged by applyColorConstraints was computed on the
    // PRE-spill-phase IR, and the internal BeladySpill / SpilledPhiLower /
    // CssaIsolate then mutate liveness, so a value can become NEWLY live across
    // an `#asm` clobber carrying an EMPTY staged forbid -- the colourer would
    // seat it on the clobbered register (checkForbiddenColors catches it under
    // PHORM_VERIFY, silent otherwise). The post-spill-round reseed only fires
    // when a round FAILS.

    o.scarcityForce_ = false;
}

// The per-class interference graph is cached in the AnalysisManager and
// reused across colour passes that run on the same IR (the GPR/XMM passes
// and the phi-alignment recolour). A spill round below invalidates the
// cache (am.invalidate), so getGraph() rebuilds against the mutated IR.
std::shared_ptr<InterferenceGraph> ClassColorRun::getGraph()
{
    CFG_PASS_TIME("Ssa::Color::IFGBuild");
    switch (cs.file) {
        case RegFile::XMM:  return am.getResult<XmmInterferenceAnalysis>(cfg);
        case RegFile::MASK: return am.getResult<MaskInterferenceAnalysis>(cfg);
        case RegFile::GPR:  return am.getResult<GprInterferenceAnalysis>(cfg);
    }
    throw std::logic_error("ClassColorRun::getGraph: a register file out of range");
}

// Re-seed the live-across-call constraint from the CURRENT IR. The seed
// the caller passed (setMustBeCalleeSaved*) was computed on the pre-spill
// names. The internal BeladySpill in run() and this loop's live-victim
// spills (spillRoundLiveVictim) rename and rematerialize values, and a
// renamed/rematerialized piece that newly crosses a call must inherit the
// callee-saved-or-spill-around-call constraint -- otherwise the colorer is
// free to place it in a caller-saved register with no spill, and the call
// clobbers it (e.g. a RODATA_ADDR loop-invariant split under pressure and
// colored RDX). Recompute at every (re)build of the interference graph --
// same liveness the graph was just built from, so it's cheap (cached).
// BOTH halves of the across-call constraint come from the pipeline's single
// builder: rebuilt independently, one half can miss the per-callee refinement
// the other applies, and the pair is inconsistent (see setConstraintRecompute).
void ClassColorRun::reseedAcrossCallConstraints()
{
    if (!o.constraintRecompute_) return;   // unset in unit tests: keep staged state
    AcrossCallConstraints rc = o.constraintRecompute_(cfg, am, cs.file);
    // What the reseed CONCLUDED, per value: in the must-be-callee-saved set,
    // and what colours it is barred from. The post-colouring verifier
    // recomputes the same thing and can disagree; without both numbers side
    // by side, "the constraint is stale" and "the two masks differ" are
    // indistinguishable, and they need opposite fixes.
    if (o.colorTrace_) {
        const char* file = cs.file == RegFile::GPR ? "gpr" : cs.file == RegFile::XMM ? "xmm" : "mask";
        for (VReg tv : rc.mustCalleeSaved)
            fprintf(stderr, "[RESEED] %s %s v%d mustCallee=1 forbid=0x%x\n",
                    cfg.function ? cfg.function->name.c_str() : "?", file, static_cast<int>(tv.num()),
                    colorsOf(rc.forbid, tv).bits);
        for (size_t tv = 0; tv < rc.forbid.size(); ++tv)
            if (!rc.forbid[tv].empty() && !rc.mustCalleeSaved.count(cfg.function->regOf(VRegId{static_cast<uint32_t>(tv)})))
                fprintf(stderr, "[RESEED] %s %s v%d mustCallee=0 forbid=0x%x (%s)\n",
                        cfg.function ? cfg.function->name.c_str() : "?", file, (int)tv,
                        rc.forbid[tv].bits,
                        tv < rc.forbidReason.size() && (rc.forbidReason[tv] & FORBID_ACROSS_CALL)
                            ? "relaxed across a call" : "forbidden, not across a call");
    }
    cs.mustBeCalleeSaved = BitVector(cs.numVars);
    for (VReg v : rc.mustCalleeSaved) {
        if (v.num() < cs.numVars) cs.mustBeCalleeSaved.set(v.num());
    }
    cs.forbiddenColors = std::move(rc.forbid);
    if (cs.forbiddenColors.size() < cs.numVars)
        cs.forbiddenColors.resize(cs.numVars);
    cs.forbidReason = std::move(rc.forbidReason);   // may be empty: unrecorded
    if (!cs.forbidReason.empty() && cs.forbidReason.size() < cs.numVars)
        cs.forbidReason.resize(cs.numVars, 0u);
    cs.relaxedLost = std::move(rc.relaxedLost);
    if (cs.relaxedLost.size() < cs.numVars) cs.relaxedLost.resize(cs.numVars);
    cs.setSavedAroundCalls(rc.savedAroundCalls);
    // Both callers reseed between colouring attempts, colours already reset: in a class with no
    // callee-saved colour the crossers are the values saved around calls, so mark the set just
    // rebuilt. Marked from the old set, a value crossing a call only after a spill round's renames
    // sat on a caller-saved colour unsaved (PHORM_VERIFY callsaved-across-call, SysV, 2026-12-14).
    cs.resetSpillAroundCall();
}

// CFG_DEBUG=1 per-function allocator audit. Reports spill-round count
// + IFG size + vreg universe at exit, so we can see whether a function
// actually exercises the spill loop or colors first-try.
void ClassColorRun::auditExit()
{
    if (!cfgDebugActive()) return;
    const Function* fn = cfg.function;
    const char* fname = fn ? fn->name.c_str() : "?";
    size_t igNodes = gPtr ? gPtr->numNodes() : 0;
    size_t igEdges = gPtr ? gPtr->numEdges() : 0;
    std::printf("[AllocAudit] %s class=%s ok=%d rounds=%d vregs=%zu "
                "ig_nodes=%zu ig_edges=%zu\n",
                fname, isXmm ? "XMM" : "GPR", succeeded ? 1 : 0,
                finalRound + 1, cs.numVars, igNodes, igEdges);
    std::fflush(stdout);
}

// One colouring attempt on the current IR.
bool ClassColorRun::sweep()
{
    CFG_PASS_TIME("Ssa::Color::Sweep");
    // Rebuilt per round: a spill round renames and reloads.
    static const bool valueInterference = kValueInterference.asBool();
    const ifrules::CopyValues values = valueInterference
        ? ifrules::buildCopyValues(cfg) : ifrules::CopyValues{};
    static const bool partnerColor = kValuePartnerColor.asBool();
    static const std::string partnerColorFn = kValuePartnerColorFn.asStr();
    cs.partnerColor = partnerColor &&
        (partnerColorFn.empty() ||
         (cfg.function && std::string(cfg.function->name.c_str()).find(partnerColorFn) != std::string::npos));
    markTightValues();
    markLowNeighbours();
    return useDomWalk
        ? o.tryColorOnceDomWalk(cfg, am, cs, biasAdj, values, isXmm)
        : o.tryColorOnce(*gPtr, cs, biasAdj, values, isXmm);
}

// The values live at a point where the class's pressure, counted as the colourer's cliques,
// reaches k: there the spiller seated a copy and its source as one register, and only there is a
// second colour a register it never had. Elsewhere a copy follows its hints (a loop phi's colour
// saves the back edge a move: GCD's remainder rotation). Rebuilt per attempt: a spill round
// renames and reloads. The mask class is not counted (no copies of masks reach here).
void ClassColorRun::markTightValues() {
    static const bool sameValueColour = kSameValueColour.asBool();
    cs.tightValue.clear();
    if (!sameValueColour || cs.file == RegFile::MASK) return;
    CFG_PASS_TIME("Ssa::Color::TightValues");
    markLiveAt(cs.tightValue, [&](const PressurePoint& pt, const std::vector<VReg>&) {
        return (isXmm ? pt.xmm : pt.gpr) >= cs.k;
    });
}

// out[v] for every value of this class live at a point `qualifies(point, its live values)`
// accepts, the points counted as the colourer's cliques. Sized to the class's values.
template <class F>
void ClassColorRun::markLiveAt(std::vector<bool>& out, F&& qualifies) {
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return;
    out.assign(cs.colors.size(), false);
    PressurePolicy pol{};
    pol.colourerClique = true;
    pol.onPoint = [&](const PressurePoint& pt) {
        const std::vector<VReg>& here = isXmm ? pt.xmmLive : pt.gprLive;
        if (!qualifies(pt, here)) return;
        for (VReg v : here)
            if (v.num() < out.size()) out[v.num()] = true;
    };
    computePressure(cfg, cfg.function, live.get(), live->regionalIfEnabled(cfg, am), PressureBudget{}, pol);
}

// The vector values live beside one held below 16 (ClassState::lowNeighbour), on a 32-register
// vector file. With every value that may use 16..31 searching there first (firstColor), a loop
// header's sixteen 512-bit phis filled 16..31, and the fourteen narrower phis live through the
// inner loop took 0..13, where the loop's extracts feeding vextractf128 (no EVEX form) then
// found one seat for three; four of the 512-bit phis had died before the inner loop
// (rng.fill_normal at v4/512, a colour retry and a spill, 2026-12-14). The spiller's budget
// counts only the held values (3 of 16 there), so the seats are the colourer's to leave.
// Rebuilt per attempt: a spill round renames and reloads.
void ClassColorRun::markLowNeighbours() {
    static const bool lowNeighbourBank = kLowNeighbourBank.asBool();
    cs.lowNeighbour.clear();
    cs.anyLowNeighbour = false;
    if (!lowNeighbourBank || cs.upperBank().empty()) return;
    CFG_PASS_TIME("Ssa::Color::LowNeighbours");
    // Only where 0..15 cannot hold every value live: more than sixteen of them, one held below 16
    // among them. Elsewhere the low bank seats them all, held or not.
    markLiveAt(cs.lowNeighbour, [&](const PressurePoint&, const std::vector<VReg>& here) {
        if (here.size() <= x64::NUM_XMM_REGS) return false;
        for (VReg v : here)
            if (cs.heldBelow16(v)) return true;
        return false;
    });
    cs.anyLowNeighbour = std::find(cs.lowNeighbour.begin(), cs.lowNeighbour.end(), true) != cs.lowNeighbour.end();
}

// Re-seat surviving move-related pairs onto a shared colour after a successful colouring.
void ClassColorRun::repairBias()
{
    CFG_PASS_TIME("Ssa::Color::BiasRepair");
    // PHORM_SPARSE_IFG=1
    // routes through the Boissinot point-query adapter
    // instead of building the V*V graph. Same return semantics.
    size_t rep = 0;
    std::optional<cfg_pass_timer::Scope> phase;
    if (sparseIfgEnabled()) {
        phase.emplace("BiasRepair::BuildQuery");
        InterferenceQuery q = InterferenceQuery::build(cfg, am, cs.file);
        phase.emplace("BiasRepair::Occupancy");
        // The per-colour occupancy map, built HERE because this is where
        // the liveness it transposes is available. Built per colour pass
        // rather than cached: the pass mutates colours, and a stale map
        // answers "free" for a colour that is not.
        static const bool occOn = kBiasOccupancy.asBool();
        ColourOccupancy occ;
        if (occOn) {
            auto live = am.getResult<SsaLivenessAnalysis>(cfg);
            const RegionalLivenessResult* reg = live->regionalIfEnabled(cfg, am);
            buildColourOccupancy(occ, cfg, cfg.function, cs, cs.k, live.get(), reg);
        }
        phase.emplace("BiasRepair::Reseat");
        rep = o.biasRepairColors(cfg, q, cs, biasAdj,
                                 occ.usable ? &occ : nullptr);
    } else {
        // Lazy-build the graph for the dom-walk colorer, which
        // didn't need it but biasRepairColors does. For
        // tryColorOnce gPtr was built at function entry, so
        // this is a no-op.
        if (!gPtr) gPtr = getGraph();
        rep = o.biasRepairColors(cfg, *gPtr, cs, biasAdj);
    }
    if (rep) {
        CFG_DEBUG_PRINT("IntegratedAlloc",
            "  bias-repair: re-seated %zu move pair(s)\n", rep);
    }
}

// The three lines that clear a colouring attempt's per-value results.
void ClassColorRun::resetColours()
{
    cs.colors.assign(cs.numVars, -1);
    cs.numColors = 0;
    cs.resetSpillAroundCall();
}

// COLOUR-ONLY retry, before any IR mutation. A clique can be perfectly
// colourable and still defeat the greedy order, when unconstrained values
// spend the shared pool that the constrained ones depend on (e.g. at k=14,
// ten values allowed 11 registers and two allowed all 14: satisfiable, but
// not in smallest-free order). The scarcity preference in
// tryColorOnceDomWalk fixes exactly that, but it
// costs a coalesce, and its local pressure test cannot see a clique that
// forms further down the function -- so pay it only once a failure has
// proved the ordinary order was not enough, rather than on every def.
//
// This mutates NO IR, so it is safe ahead of the skipInternalSpillPhase_
// bail below (that path's hazard is orphaned spill instructions) and it
// costs nothing on functions that colour first try.
// Returns true when it armed the retry (the caller re-colours), false when already armed.
bool ClassColorRun::retryWithScarcityForced()
{
    if (o.scarcityForce_) return false;
    o.scarcityForce_ = true;
    CFG_DEBUG_PRINT("IntegratedAlloc",
        "  colour failed; retrying with the scarcity preference forced\n");
    o.failingClique_.clear();
    o.failingCliqueXmm_ = false;
    resetColours();
    return true;
}

// tryColorOnce captured failingClique_; try to relieve it.
// Two relief mechanisms, tried in order: dead-RELOAD removal
// (cheap, only mutates dead instructions) and live-victim spill
// (emits real SPILL + per-use RELOADs). If neither makes
// progress, bail to upstream recovery.
//
// PHORM_INTEGRATED_SKIP_DEADRELOAD=1 forces the live-victim
// round to run instead of dead-RELOAD removal even when there
// are dead RELOADs in the clique. Used for testing the
// live-victim path on functions dead-RELOAD removal handles
// trivially -- not a production knob.
// A recolour (skipInternalSpillPhase_) is a PURE colourer -- the phi-align
// and in-place-spill recolour sites hand it already-processed, k-feasible CSSA
// IR. Spill-round recovery on that path is a footgun: it mutates the IR (SPILL/
// RELOAD + fresh vregs) and the caller then DISCARDS the colour map on failure,
// leaving orphan spill instructions. Fail cleanly instead; the caller keeps the
// successful main colouring's colours + IR (adopt-on-success, `if (!ca.failed())`).
// Returns false (after the audit line) when no relief is possible; the caller then fails.
bool ClassColorRun::relieveFailingClique(int round)
{
    if (o.skipInternalSpillPhase_) {
        auditExit();
        return false;
    }
    static const bool skipDeadReload =
        kIntegratedSkipDeadReload.asBool();
    size_t removed = 0;
    size_t spilled = 0;
    if (!skipDeadReload) {
        removed = o.spillRoundDeadReloads(cfg);
    }
    if (removed == 0) {
        spilled = o.spillRoundLiveVictim(cfg, am, cs);
    }
    if (removed == 0 && spilled == 0) {
        auditExit();
        return false;
    }
    CFG_DEBUG_PRINT("IntegratedAlloc",
        "  spill round %d: removed=%zu dead, spilled=%zu live; retrying\n",
        round, removed, spilled);
    return true;
}

// Reset retry state after a relieved clique.
void ClassColorRun::resetAfterSpillRound()
{
    // Liveness/dominance/etc. are stale after
    // the IR edits; force the analysis manager to recompute on
    // the next access by invalidating, then rebuild the per-class
    // interference graph and the copy/phi bias adjacency from
    // the new IR. Spill rounds insert SPILL/RELOAD + mint vregs but add
    // no blocks/edges -> Instrs-only (dominance / RegionMap survive).
    am.invalidate(ChangeKind::Instrs);
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    o.failingClique_.clear();
    o.failingCliqueXmm_ = false;
    // The live-victim spill round mints fresh vregs (per-use RELOAD
    // names and remat clones) above the previous high-water mark, so
    // the recomputed liveness reports a LARGER numVars. The dense
    // per-class storage was sized at colorClassIntegrated entry to the
    // ORIGINAL numVars; if we don't grow it the next dom-walk writes
    // cs.colors[def] out of bounds for a freshly minted def. Re-expand
    // to the new numVars BEFORE reseedAcrossCallConstraints (which sizes
    // mustBeCalleeSaved from cs.numVars). Per-point forbidden/preferred
    // constraints for pre-existing vregs are preserved; fresh names pad
    // to their defaults (0u / -1).
    {
        auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);
        const size_t newNv = liveness ? liveness->numVars : cs.numVars;
        if (newNv > cs.numVars) {
            cs.numVars = newNv;
            cs.forbiddenColors.resize(newNv);
            cs.preferredColors.resize(newNv, -1);
        }
    }
    resetColours();  // reset + grow to new numVars
    // The dom-walk doesn't consult the graph on the next round, so we
    // skip the rebuild there -- biasRepairColors at success time will
    // lazy-build against the final post-spill IR if needed. tryColorOnce
    // needs a fresh graph next round.
    if (domWalkWanted) {
        gPtr.reset();  // discard the stale cache (am.invalidate dropped
                       // its analysis result; this drops our handle too).
    } else {
        gPtr = getGraph();  // rebuilds against the mutated IR.
    }
    biasAdj = IntegratedSpillColor::buildBiasAdjacency(cfg, am);
    // The live-victim spill above rematerialized/renamed values; refresh
    // the call-crossing constraint so any new piece crossing a call is
    // pinned before the next color attempt (see note at the first build).
    // Rebuilds the forbid half too: the spill round
    // minted fresh RELOAD/remat vregs whose forbidden-colour entries defaulted to 0 in
    // the grow above, so a fresh value live across an `#asm` clobber (or a shift /
    // CALL_INDIRECT constraint site) would carry NO per-clobber-point forbid and could
    // be seated on the clobbered register. Pre-existing vregs get identical
    // constraints; fresh names get theirs.
    reseedAcrossCallConstraints();
}

// ============================================================================
// Allocation decision log (PHORM_ALLOC_DECISIONS) -- what each pass decided
// ============================================================================
//
// ipa-clobber and mem-pin-vars both relieve register pressure, by different
// routes, and they INTERFERE: together they are worse than either alone wherever
// both act. No other trace shows the interference, so this log records the JOIN
// of what each decided rather than totals.
//
// Measured with it: a FEW LONG-LIVED values -- call-crossers, which the
// refinement admits and which by construction span the call and usually the
// loop -- park in the volatiles and block them, where pinning alone has many
// short-lived values recycling through. A PREFERENCE problem, not a capacity
// one: smallest-free has no notion of live-range length.
//
// Per value, one line each:
//
//   relaxed  the blanket callee-saved rule was lifted (forbid carries the
//            per-callee mask instead) -- the refinement acted on this value
//   spilled  it is named by a SPILL in the final IR -- the spiller acted anyway
//   vol      its assigned colour is caller-saved -- it actually got a volatile
//
// `relaxed+WASTED` (relaxed, not spilled, and still not in a volatile) is the
// count that moves with the interference; `relaxed+spilled` is zero in every
// configuration measured, so it is no residual a pin policy can target.
void IntegratedSpillColor::logAllocDecisions(CFG& cfg) {
    static const std::string tgt = kAllocDecisions.asStr();
    if (tgt.empty() || !cfg.function) return;
    if (std::string(cfg.function->name.c_str()).find(tgt) == std::string::npos) return;
    Function* fn = cfg.function;

    // Spilled = named by a SPILL in the final IR. Read from the IR rather than
    // from the spiller, which exposes only a count.
    VRegSet spilled;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& I : blk->irBlock->instructions) {
            int32_t s; VReg v;
            if (InstrAccess::slotStored(I, s, v) && x64::isVirtualReg(v)) spilled.insert(v);
        }
    }

    const bool useRsp = fn->useRspAddressing;
    size_t nRelaxed = 0, nRelaxedSpilled = 0, nRelaxedVol = 0, nMustCallee = 0;
    size_t nRelaxedWasted = 0;
    for (size_t vi = x64::kFirstVirtualReg; vi < gpr_.colors.size(); ++vi) {   // only virtuals are coloured or spilled
        const VReg v = fn->vregOf(VRegId{static_cast<uint32_t>(vi)});
        const int c = gpr_.colorOf(v);
        const bool isSpilled = spilled.count(v) > 0;
        if (c < 0 && !isSpilled) continue;              // never considered
        const ColorSet forbid = gpr_.forbidOf(v);
        const bool mustCallee = gpr_.mustBeCallee(v);
        // Relaxed = the value crosses a call (so it carries a forbid) yet is NOT
        // under the blanket rule: precisely what the refinement does.
        const bool relaxed = !forbid.empty() && !mustCallee;
        const bool vol = c >= 0 &&
                         x64::isCallerSaved(x64::gprColorToPhys(c, useRsp));
        if (mustCallee) ++nMustCallee;
        if (relaxed) {
            ++nRelaxed;
            if (isSpilled) ++nRelaxedSpilled;
            if (vol) ++nRelaxedVol;
            // Relaxed, not spilled, and STILL not in a volatile: the refinement
            // legalised a volatile for this value and it did not get one.
            if (!vol && !isSpilled) ++nRelaxedWasted;
        }
        std::fprintf(stderr,
            "[ALLOC-DECISION] %s: v%d colour=%d %s forbid=0x%x%s%s%s\n",
            fn->name.c_str(), static_cast<int>(v.num()), c,
            c >= 0 ? x64::gprName(x64::gprColorToPhys(c, useRsp)) : "(none)",
            forbid.bits, mustCallee ? " mustCallee" : "", relaxed ? " relaxed" : "",
            isSpilled ? " spilled" : "");
    }
    std::fprintf(stderr,
        "[ALLOC-DECISION] %s: SUMMARY mustCallee=%zu relaxed=%zu "
        "relaxed+volatile=%zu (refinement paid off) "
        "relaxed+spilled=%zu "
        "relaxed+WASTED=%zu (legalised a volatile and did not get one -- this is "
        "the count that moves with the interference)\n",
        fn->name.c_str(), nMustCallee, nRelaxed, nRelaxedVol, nRelaxedSpilled,
        nRelaxedWasted);
}

void dumpAllocatorInput(const CFG& cfg) {
    // Surgical, env-gated diagnostic: dump the ALLOCATOR INPUT (post-drop-elab
    // SSA vreg IR, pre-coloring) for a target function so a clean-vs-poisoned
    // diff can decide whether codegen divergence is upstream (different input
    // IR) or allocator-internal (identical input, different coloring).
    static const std::string dumpAllocIn = kDumpAllocIn.asStr();
    dumpRawIrIfNamed(cfg, "ALLOC_IN", dumpAllocIn);
}

void IntegratedSpillColor::setInvariantArgSlots(const InvariantArgSlots* s) {
    argSlots_ = s;
}

void IntegratedSpillColor::runBeladySpillStep(CFG& cfg, AnalysisManager& am) {
    // PHORM_VERIFY: snapshot the strict-SSA IR BEFORE the internal
    // BeladySpiller mutates it -- the SAME pre-spill ground truth
    // BeladySpiller::run snapshots at its own entry (we call it at the
    // snapshot point, so the two are identical). Reused below to re-run
    // the reconstruction-equivalence check POST-coloring, bisecting any
    // downstream miscompile (if the post-recon check passes and the
    // post-color check fires, the bug is in a stage between them).
    if (reconVerify_) reconPreSpillIr_ = snapshotPreSpill(cfg);
    BeladySpiller spill(gpr_.k, xmm_.k, mask_.k);
    spill.setInvariantArgSlots(argSlots_);
    // Memory-pinned accumulating variables (PHORM_MEM_PIN_VARS, OFF).
    // setForcedSpill's contract is already exactly memory-only residency
    // -- "never kept resident in W (reload-at-use, dead right after the
    // use), STORE-after-def emitted" -- so the whole transform is a
    // candidate set. Must outlive spill.run().
    VRegSet memPinned;
    MemPinCandidates memPinClasses;
    // Class membership is only needed by the on-evict policy; ask for it
    // only there.
    { CFG_PASS_TIME("Ssa::Spill::MemPinCandidates");
      computeMemPinCandidates(cfg, memPinned,
                              memPinOnEvictOn() ? &memPinClasses : nullptr); }
    // Two policies over the same structural candidates. PROMOTE-ON-EVICT
    // hands them in as candidates and lets the spiller pin a class only
    // when it actually evicts a member, so a value the allocator would
    // have kept in a register is never forced to memory; see
    // setMemPinCandidates. Otherwise every candidate is pinned up front.
    if (memPinOnEvictOn()) {
        spill.setMemPinCandidates(memPinClasses.members.empty()
                                      ? nullptr : &memPinClasses);
    } else {
        spill.setForcedSpill(memPinned.empty() ? nullptr : &memPinned);
    }
    { CFG_PASS_TIME("Ssa::Spill::Belady");
      spill.run(cfg, am); }
    proactiveNumSpills_ = spill.numSpills();
    proactiveNumReloads_ = spill.numReloads();
    proactiveMaxPressureGpr_ = spill.maxPressureGpr();
    proactiveMaxPressureXmm_ = spill.maxPressureXmm();
    // Allocator-quality stats.
    const int32_t maxSlot = spill.maxSlotUsed();
    proactiveSlotsUsed_ = (maxSlot < 0) ? 0u : static_cast<uint32_t>(maxSlot + 1);
    proactiveNumRemats_ = spill.numRemats();
    // Copy out the spill+reconstruction provenance (the spiller is a
    // scoped local). origOf chases it transitively; downstream-minted
    // RELOAD/copy/phi names are followed structurally by `expand`, not
    // via this map.
    if (reconVerify_) reconFreshToOrig_ = spill.freshToOrig();
    if (reconVerify_) reconEntrySlots_ = spill.entryLiveInSpillSlots();

    // Connect reloads a TRANSIT value at a latch because the header's entry set
    // holds it, and when nothing in the loop reads it the reload is dead -- but it
    // still runs every iteration and takes a register there.
    static const bool deadReloadElim = kDeadReloadElim.asBool();
    if (deadReloadElim && proactiveNumReloads_) {
        CFG_PASS_TIME("Ssa::Spill::DeadReloads");
        const size_t n = removeDeadReloads(cfg, nullptr);
        if (n) CFG_DEBUG_PRINT("IntegratedAlloc", "  removed %zu dead reload(s) after spilling\n", n);
    }
    // A vector constant the spiller rebuilt for one use: that use's pool operand, before the
    // colourer gives the broadcast a register.
    { CFG_PASS_TIME("Ssa::Spill::PoolOperands");
      if (foldPoolBroadcasts(cfg)) am.invalidate(ChangeKind::Instrs); }
}

// The colourer needs no more colours than the most values live at one point, so a point over
// k after a stage is a register range that stage holds which Belady did not budget. The audit
// line per (function, stage) is what a suite run counts to find the stage that adds them.
void IntegratedSpillColor::reportStagePressure(CFG& cfg, AnalysisManager& am, const char* stage) {
    static const bool audit = kAllocPressureAudit.asBool();
    const bool listPoints = cfgDebugActive();
    if (!audit && !listPoints) return;
    auto liveNow = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!liveNow) return;
    const RegionalLivenessResult* reg = liveNow->regionalIfEnabled(cfg, am);
    PressureBudget bud{gpr_.k, xmm_.k, kNoPressureBudget};
    PressurePolicy pol{};
    pol.colourerClique = true;
    size_t overGpr = 0, overXmm = 0;
    std::string first;
    // A point over k is where the colourer will fail; name it and what is live there, or the
    // count only says that it happened.
    pol.onPoint = [&](const PressurePoint& pt) {
        const bool g = pt.gpr > gpr_.k, x = pt.xmm > xmm_.k;
        if (!g && !x) return;
        overGpr += g ? 1 : 0;
        overXmm += x ? 1 : 0;
        std::string vs;
        for (VReg v : g ? pt.gprLive : pt.xmmLive) vs += " v" + std::to_string(static_cast<int>(v.num()));
        std::string at = blockId(pt.block) + "[" + std::to_string(pt.idx) + "]: " +
                         (g ? "gpr=" + std::to_string(pt.gpr) : "xmm=" + std::to_string(pt.xmm)) +
                         " live:" + vs;
        if (first.empty()) first = at;
        if (listPoints) CFG_DEBUG_PRINT("IntegratedAlloc", "  %s over k at %s\n", stage, at.c_str());
    };
    PressureResult post = computePressure(cfg, cfg.function, liveNow.get(), reg, bud, pol);
    CFG_DEBUG_PRINT("IntegratedAlloc",
        "  %s pressure: peakGpr=%u peakXmm=%u k_gpr=%u k_xmm=%u\n",
        stage, post.peakGpr, post.peakXmm, gpr_.k, xmm_.k);
    if (audit && (overGpr || overXmm))
        fprintf(stderr, "[PRESSURE-AUDIT] %s %s: %zu gpr and %zu xmm point(s) over k, first at %s\n",
                cfg.function ? cfg.function->name.c_str() : "?", stage, overGpr, overXmm,
                first.c_str());
}

void IntegratedSpillColor::runPhiLowerAndCssa(CFG& cfg, AnalysisManager& am) {
    bool splowMod = false, cssaMod = false;
    {
        // The phis SpilledPhiLower is about to lower, kept so the slot check below
        // can still follow a value across the edges they joined.
        PhiSnapshot prePhiLower;
        if (reconVerify_) prePhiLower = snapshotPhis(cfg);
        SpilledPhiLower splow;
        CFG_PASS_TIME("Ssa::Spill::PhiLower");
        splowMod = splow.run(cfg, am);
        // Its copies/stores land in existing blocks (Instrs-only). Invalidated HERE,
        // not after CssaIsolate: CssaIsolate reads liveness, and anything that built it
        // since the post-spill invalidate (reportStagePressure's) would otherwise hand it rows
        // for blocks this just grew.
        if (splowMod) am.invalidate(ChangeKind::Instrs);
        reportStagePressure(cfg, am, "POST-PHILOWER");
        // SpilledPhiLower STORES into the spiller's slots (a spilled phi's incoming
        // values), so a slot can be overwritten here that was sound after spilling.
        if (reconVerify_) {
            for (const auto& [fresh, of] : splow.freshToOrig()) reconFreshToOrig_[fresh] = of;
            verifySpillSlotValues(cfg, prePhiLower, reconFreshToOrig_, reconEntrySlots_,
                                  "post-splow");
        }
    }
    // Optional finer-grained bisection checkpoints (PHORM_RECON_STAGES).
    // post-color (below) is the sound downstream checkpoint under plain
    // PHORM_VERIFY; these intermediate ones triple the verifier cost, so
    // they only run when explicitly bisecting which stage breaks value flow.
    if (reconStages_ && !reconPreSpillIr_.empty())
        verifyReconstructionEquivalence(cfg, reconPreSpillIr_, reconFreshToOrig_,
                                        "post-splow");
    static const bool cssaIsolate = kCssaIsolate.asBool();
    if (cssaIsolate) {
        CFG_PASS_TIME("Ssa::Spill::CssaIsolate");
        CssaIsolate cssa;
        cssaMod = cssa.run(cfg, am);
        // A copy on a split edge minted a block: the CFG analyses go too.
        if (cssaMod) am.invalidate(cssa.splitEdges() ? ChangeKind::Cfg : ChangeKind::Instrs);
        reportStagePressure(cfg, am, "POST-CSSA");
    }
    if (reconStages_ && !reconPreSpillIr_.empty())
        verifyReconstructionEquivalence(cfg, reconPreSpillIr_, reconFreshToOrig_,
                                        "post-cssa");
}

void IntegratedSpillColor::runProactiveSpillPhase(CFG& cfg, AnalysisManager& am) {
    runBeladySpillStep(cfg, am);
    // Downstream needs fresh liveness on the post-rename IR. (BeladySpiller::run
    // does its OWN pre-rename invalidate inside ssaReconstruct, but that one is
    // pre-mutation; this is post-mutation.)
    // BeladySpiller inserts SPILL/RELOAD + phis + renames (instructions
    // only, no block/edge change) -> Instrs-only. GUARD: when the function is
    // k-feasible the spiller emits nothing (numSpills/Reloads/Remats all 0; the
    // spilled subset is then empty, so ssaReconstruct's rename is a no-op too),
    // and a blind invalidate forces every downstream consumer (LiveAcrossCall /
    // IFG::queryBuild / ReseedCallee) to rebuild regional liveness over an
    // UNCHANGED universe. Only invalidate when the spiller actually mutated.
    if (proactiveNumSpills_ || proactiveNumReloads_ || proactiveNumRemats_)
        am.invalidate(ChangeKind::Instrs);

    // POST-SPILL pressure: what the COLOURER actually faces, as opposed to the
    // pre-spill numbers. Against the spiller's own per-point resident set
    // (PHORM_PRESSURE_TRACE) it sizes how much of what the spiller believed it
    // was holding its reload-at-use materialisation chops.
    //
    // Runs AFTER the invalidate above (fresh liveness on the post-rename
    // IR) and MUST pass `regional` -- see computePressure's contract.
    reportStagePressure(cfg, am, "POST-SPILL");
    CFG_DEBUG_PRINT("IntegratedAlloc",
        "  POST-SPILL spiller: maxW_gpr=%u maxW_xmm=%u spills=%u reloads=%u remats=%u\n",
        proactiveMaxPressureGpr_, proactiveMaxPressureXmm_,
        proactiveNumSpills_, proactiveNumReloads_,
        proactiveNumRemats_);

    runPhiLowerAndCssa(cfg, am);
    // The pre-color invalidate is done per step above, each guarded on that step
    // having mutated, so the colorer below sees fresh liveness and an unchanged
    // function keeps its cache.
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
}

bool IntegratedSpillColor::run(CFG& cfg, AnalysisManager& am) {
    CFG_DEBUG_PRINT("IntegratedAlloc", "%s: starting\n",
        cfg.function ? cfg.function->name.c_str() : "?");

    dumpAllocatorInput(cfg);

    colorTrace_ = false;
    traceCfg_ = nullptr;
    if (const std::string& tgt = colorTraceName(); !tgt.empty()) {
        colorTrace_ = cfg.function && cfg.function->name.c_str() &&
            std::string(cfg.function->name.c_str()).find(tgt) != std::string::npos;
        if (colorTrace_) traceCfg_ = &cfg;
    }

    failed_ = false;
    failingClique_.clear();
    failingCliqueXmm_ = false;
    gpr_.colors.clear();
    xmm_.colors.clear();
    mask_.colors.clear();
    gpr_.spillAroundCall = BitVector{};
    xmm_.spillAroundCall = BitVector{};
    mask_.spillAroundCall = BitVector{};
    gpr_.numColors = 0;
    xmm_.numColors = 0;
    mask_.numColors = 0;

    // PHORM_VERIFY: post-coloring reconstruction-equivalence re-check state.
    reconVerify_ = phorm_verify::enabled();
    reconStages_ = reconVerify_ && kReconStages;
    reconPreSpillIr_.clear();
    reconFreshToOrig_.clear();

    // ------------------------------------------------------------------
    // The internal spill phase: BeladySpiller -> SpilledPhiLower ->
    // CssaIsolate -> (color below). Skipped for a pure recolour
    // (skipInternalSpillPhase_), leaving the stats zero.
    //
    // Stats are captured into proactive*_ members so ssa_pipeline.cpp
    // can route them through its wiring (numSpills_, numReloads_,
    // maxPressureGpr_/Xmm_).
    proactiveNumSpills_ = 0;
    proactiveNumReloads_ = 0;
    proactiveMaxPressureGpr_ = 0;
    proactiveMaxPressureXmm_ = 0;
    proactiveSlotsUsed_ = 0;
    proactiveNumRemats_ = 0;
    if (!skipInternalSpillPhase_) runProactiveSpillPhase(cfg, am);

    // Chordality check (CFG_DEBUG only). Built per-class for the
    // first-pass graph. The spill loop in colorClassIntegrated may
    // mutate the IR and rebuild the graph internally; we don't
    // re-check chordality across the inner-loop rebuilds because the
    // SSA-shape invariants the mutation preserves (RELOAD-only edits,
    // no def removal except for dead-RELOAD elimination) keep
    // chordality by construction.
    if (cfgDebugActive()) {
        auto gprGraph = InterferenceGraph::build(cfg, am, RegFile::GPR);
        auto xmmGraph = InterferenceGraph::build(cfg, am, RegFile::XMM);
        std::string err = verifyChordality(gprGraph);
        if (!err.empty()) {
            CFG_DEBUG_PRINT("IntegratedAlloc",
                "%s gpr graph NOT chordal: %s\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                err.c_str());
        }
        err = verifyChordality(xmmGraph);
        if (!err.empty()) {
            CFG_DEBUG_PRINT("IntegratedAlloc",
                "%s xmm graph NOT chordal: %s\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                err.c_str());
        }
    }

    bool gprOk = [&]{ CFG_PASS_TIME("Ssa::Color::Gpr");
                      return colorClassIntegrated(cfg, am, gpr_); }();
    bool xmmOk = [&]{ CFG_PASS_TIME("Ssa::Color::Xmm");
                      return colorClassIntegrated(cfg, am, xmm_); }();
    // The mask class only where a mask exists: its graph costs a liveness walk.
    bool maskOk = !cfg.function || !cfg.function->holdsMasks ||
                  [&]{ CFG_PASS_TIME("Ssa::Color::Mask");
                       return colorClassIntegrated(cfg, am, mask_); }();

    failed_ = !gprOk || !xmmOk || !maskOk;

    CFG_DEBUG_PRINT("IntegratedAlloc",
        "%s: gpr_colors=%u/%u xmm_colors=%u/%u failed=%d\n",
        cfg.function ? cfg.function->name.c_str() : "?",
        gpr_.numColors, gpr_.k, xmm_.numColors, xmm_.k,
        failed_ ? 1 : 0);

    { CFG_PASS_TIME("Ssa::Color::LogDecisions");
      logAllocDecisions(cfg); }

    // Repair any spilled-phi input homed (by SpilledPhiLower / BeladySpiller) at
    // a slot that does not hold its value on the edge (only knowable now that the
    // value's copy/reload web has formed). Runs on the colored IR before the gated
    // verify, so verify confirms the repair.
    // fixPhiReloadSlots is part of the internal spill-materialization repair; a
    // recolour (skipInternalSpillPhase_) must not reshuffle phi reload slots mid-run.
    // When a recolour is adopted, the pipeline runs it once more on the adopted
    // colours (SsaPipeline::finishColoring).
    // RECONSTRUCTION EQUIVALENCE RUNS HERE -- BEFORE fixPhiReloadSlots, and it
    // has to. That repair is PHYSREG-level: it reasons in colours, and its COPY
    // arm reads `rep`, any vreg of the operand's value class that carries the
    // register already holding the value -- a different NAME from the operand.
    // The IR stays strict SSA (each repair defines a fresh name that becomes the
    // edge's phi operand), but this check reasons about vreg-NAME flow, so after
    // the repair it would report wrong-reaching values that are correct in
    // registers. The repair's own correctness is what the colour-level checks in
    // verifyAllocation (verify() / RegisterValueFlow) are for.
    if (reconVerify_ && !failed_ && !reconPreSpillIr_.empty())
        verifyReconstructionEquivalence(cfg, reconPreSpillIr_, reconFreshToOrig_,
                                        "post-color");

    if (!failed_ && !skipInternalSpillPhase_) {
        CFG_PASS_TIME("Ssa::Color::FixPhiReloadSlots");
        fixPhiReloadSlots(cfg, am);
    }

    if (!deferVerify_) verifyAllocation(cfg, am);
    // run() computes a colour map but does not mutate the IR (SsaPipeline's
    // rewrite pass applies it), so "changed" is always false.
    return false;
}

// The post-colouring checks, as ONE unit that can be run at the right MOMENT.
//
// The pipeline runs up to three colourer instances (the main one, the
// phi-alignment recolour, the in-place-spill recolour), each copying its own
// colours over the pipeline's. Checked at the end of each run(), an earlier
// instance's verdict is about an allocation a later instance replaces, and it
// reports miscompiles in code that is never emitted.
//
// So the pipeline sets `setDeferVerify(true)` and calls this once, on whichever
// instance last wrote the colours: judge the FINISHED code (as gcc's
// `caller-save.cc` does), never a snapshot a later pass can invalidate.
void IntegratedSpillColor::verifyAllocation(CFG& cfg, AnalysisManager& am) {
    // (The reconstruction-equivalence check is NOT here: it is vreg-SSA-level
    // and runs in run() before fixPhiReloadSlots breaks that property. See the
    // note at that call. What follows are the ALLOCATION-level checks, which
    // need the final colours and nothing else.)
    if (cfgDebugActive() || phorm_verify::enabled()) {
        CFG_PASS_TIME("Verify::ColorVerify");
        bool ok = verify(cfg, am);
        if (!ok) {
            CFG_DEBUG_PRINT("IntegratedAlloc",
                "%s: VERIFIER FAILED\n",
                cfg.function ? cfg.function->name.c_str() : "?");
        }
        // Forbid-vs-colour compliance. verify()'s caller-saved-across-call check
        // (below) only covers CALL clobbers; this covers ASM_BLOCK clobbers (and shift/
        // CALL_INDIRECT) -- the sole mechanism for those is the forbid map, so recompute
        // it from the final IR and assert no colour landed on a forbidden register.
        if (!failed_) checkForbiddenColors(cfg, am);
    }

    // Call-crossing invariant (the colorer-level analogue of AvailableExprs'
    // self-check): on the final colored IR, every value live ACROSS a
    // clobbering call must be either callee-saved or in spillAroundCall
    // (spilled/reloaded around the call). A caller-saved colour that is NOT in
    // spillAroundCall is a clobber-without-restore -- e.g. a renamed/
    // rematerialized call-crossing range that escaped a stale
    // mustBeCalleeSaved. This recomputes live-across-call on the
    // post-coloring IR (rematerialized values are no longer live across the
    // call, so they're correctly absent) and catches the bug AT the colorer,
    // upstream of verifyNoClobberedUse's cc-lowering-level symptom report. Only
    // meaningful on a successful coloring (a failed one has partial colours).
    if ((cfgDebugActive() || phorm_verify::enabled()) && !failed_) {
        CFG_PASS_TIME("Verify::ColorCallCrossing");
        VRegSet lacG, lacX, lacK;
        computeLiveAcrossCall(cfg, am, lacG, lacX, lacK);
        const std::string fname =
            cfg.function ? std::string(cfg.function->name.c_str()) : std::string("?");
        // Under PHORM_IPA_CLOBBER a call-live value may LEGITIMATELY sit in a caller-saved
        // register: the refinement's whole point is that a callee clobbering strictly less
        // than the ABI set leaves the rest intact. Verifying against the blanket rule
        // would report every relaxed value as a miscompile, burying the real one. So
        // check against the SAME per-value mask
        // the colourer was given -- the union of the clobber masks of the calls the value
        // is live across. A value flagged here has its colour IN that union: a clobber the
        // refinement itself admits, with no restore.
        //
        // This makes the verifier agree with the refinement BY CONSTRUCTION, so a clean
        // report does NOT prove the code correct -- only that the colourer obeyed the mask.
        // If a program still miscompiles with zero hits here, the lie is in the mask (a
        // callee clobbering more than it published), and the next place to look is the
        // callee's published mask against its own final allocation.
        // The mask file is never refined (siteClobbers), so its values take the blanket rule.
        VRegMap<PhysRegSet> ipaClobberGpr, ipaClobberVec;
        if (kIpaClobber) {
            computeAcrossCallClobberMasks(cfg, am, RegCls::Gpr, ipaClobberGpr, false, nullptr);
            computeAcrossCallClobberMasks(cfg, am, RegCls::Vec, ipaClobberVec, false, nullptr);
        }
        auto check = [&](const VRegSet& lac, const ClassState& cs,
                         const char* clsName) {
            const bool isGpr = (&cs == &gpr_);
            const bool isVec = (&cs == &xmm_);
            for (VReg v : lac) {
                int c = cs.colorOf(v);
                if (c < 0) continue;                              // spilled / uncoloured
                if (!cs.callerSaved.contains(c)) continue;        // callee-saved: safe
                if (cs.spillAroundCall.test(v.num())) continue;        // spilled around call: safe
                if (kIpaClobber && (isGpr || isVec)) {
                    const auto& ipaClobber = isGpr ? ipaClobberGpr : ipaClobberVec;
                    auto it = ipaClobber.find(v);
                    // Absent = crosses no refinable site; fall through to the blanket rule
                    // rather than silently treating the value as unconstrained.
                    if (it != ipaClobber.end()) {
                        // computeAcrossCallClobberMasks yields PHYSICAL registers, and `c` is a
                        // COLOUR: convert, exactly as refineAcrossCallConstraints does when it
                        // builds the forbid from the same source.
                        const bool useRsp = cfg.function && cfg.function->useRspAddressing;
                        const ColorSet clobColors = isGpr ? x64::gprColorsOf(it->second, useRsp)
                                                          : x64::vecColorsOf(it->second);
                        compileTrace("[verify-ipa] '%s' %s v%d colour=%d physmask=0x%08x "
                                     "colormask=0x%08x %s",
                                     fname.c_str(), clsName, static_cast<int>(v.num()), c,
                                     it->second.fileMask(isGpr ? RegCls::Gpr : RegCls::Vec), clobColors.bits,
                                     clobColors.contains(c) ? "VIOLATION" : "relaxed-ok");
                        if (!clobColors.contains(c)) continue;
                    }
                }
                std::ostringstream det;
                det << "v" << static_cast<int>(v.num()) << " is live across a call but coloured "
                       "to a CALLER-SAVED register (" << clsName << " colour " << c
                    << ") and is NOT in spillAroundCall -- the call clobbers it with no "
                       "restore (caller-saved-across-call miscompile)";
                phorm_verify::record("post-coloring", fname, "live-across-call",
                                     "callsaved-across-call", det.str());
            }
        };
        check(lacG, gpr_, "gpr");
        check(lacX, xmm_, "xmm");
        check(lacK, mask_, "mask");
    }
}

int IntegratedSpillColor::colorOf(VReg v) const {
    size_t vi = v.num();
    if (vi < gpr_.colors.size() && gpr_.colors[vi] >= 0) return gpr_.colors[vi];
    if (vi < xmm_.colors.size() && xmm_.colors[vi] >= 0) return xmm_.colors[vi];
    if (vi < mask_.colors.size() && mask_.colors[vi] >= 0) return mask_.colors[vi];
    return -1;
}

// Sound cross-block register value-identity verifier.
//
// IntegratedSpillColor::verify's §3 per-block "WRONG-VALUE" sim is CFG_DEBUG-
// only because it naively seeds each block's live-ins as register-resident and
// so false-positives across edges. This is its SOUND replacement: a forward
// MUST greatest-fixpoint (phorm_verify::forwardMust) tracking WHICH value-class
// occupies each colour register, seeded only at function entry, met over preds
// (agree-or-drop). A use of u whose colour register provably holds a DIFFERENT
// known value is a real clobber -- two simultaneously-live values overlaid on
// one register (a missing interference edge). The register-VALIDITY check
// (verifyNoClobberedUse) cannot see this because the register IS defined, just
// with the wrong value. Reloads erase their dest (memory-sourced
// value left UNKNOWN -- the slot-soundness checks cover that path) and CALLs
// mark clobbered the caller-saved colours no value live across them holds
// (the validity check owns those), so this
// reports ONLY the cross-value overlay class, with no overlap and no FPs.
// Shared post-coloring value-flow, used by ALL THREE post-coloring slot-
// reaching consumers -- the PHORM_VERIFY register-identity check (report(),
// below), verify()'s section 5 phi-input-materialization check, and the phi-edge
// materialization repair (fixPhiReloadSlots). ONE analysis, no duplication:
//
//   * Value-classes: COPY/MOV_RR coalescing + REACHING-reload unioning. A
//     reload `rd <- [S]` carries the value REACHING slot S at that point (a
//     forward MUST slot-reaching dataflow, SLOT_TOP on a merge conflict); when
//     that reaching value is a single known vreg we unite rd with it. This is
//     sound under spill-slot REUSE: a slot written by class A here and class B
//     elsewhere reaches each reload with whichever value actually arrives, so a
//     reload from a slot that does NOT hold rd's intended value is NOT united
//     into rd's class (a pure-slot approximation would, hiding a stale-slot
//     bug). Same identity verify()'s section 5 phi-materialization check
//     uses.
//   * Forward-MUST register out-state per block: which value-class occupies each
//     colour register (`reg`: colourKey -> classId | CLOB) at the block's exit.
//     Seeded at entry from params/hidden-ret; met over preds (agree-or-drop); a
//     reload restores its dest's class only when the reaching value was definite
//     (else the colour becomes UNKNOWN); a CALL clobbers the caller-saved colours
//     that no value live across it holds (emitSpillAroundCall brackets those).
//   * Slot out-state per block (`slotReachOut`): slot -> reaching vreg, so the
//     phi-edge repair can ask "which slot holds value-class C at pred P's exit."
//
// The use-overlay reporting lives in transfer(report=true) so `forwardMust`
// (verifier) reports while `solve` (fix) just keeps the states. Everything a block
// hands a successor goes through the edge rule (handOff, slotOnEdge): under it control
// leaves for a conditional jump's target AT that jump, before the code after it runs.
//
// A colour KEY names a colour in any file: colour * 3 plus the file's ordinal (GPR 0, XMM 1,
// MASK 2; RegisterValueFlow::colourKey).
int colourKeyOf(int colour, RegFile file) { return colour * 3 + static_cast<int>(file); }
RegFile colourKeyFile(int key) { return static_cast<RegFile>(key % 3); }
int colourKeyColour(int key) { return key / 3; }
const char* colourKeyFileName(int key) {
    switch (colourKeyFile(key)) {
        case RegFile::GPR:  return "gpr";
        case RegFile::XMM:  return "xmm";
        case RegFile::MASK: return "mask";
    }
    throw std::logic_error("colourKeyFileName: a register file out of range");
}
// Whether key `key` is a caller-saved colour.
bool colourKeyCallerSaved(int key, ColorSet gprCallerSaved, ColorSet xmmCallerSaved,
                          ColorSet maskCallerSaved) {
    if (key < 0) return false;
    const RegFile f = colourKeyFile(key);
    const ColorSet cs = f == RegFile::XMM ? xmmCallerSaved : f == RegFile::MASK ? maskCallerSaved
                                                                               : gprCallerSaved;
    return cs.contains(colourKeyColour(key));
}

struct RegisterValueFlow {
    static constexpr int CLOB = -2;                          // colour clobbered by a CALL
    // conflicting slot reaching value: a sentinel number no register has
    static constexpr VReg SLOT_TOP = VReg::sentinel(-3);

    // colourKey -> classId | CLOB, over every key a colour can have (ColorSet::kCapacity per
    // register file): a fixed array, since a state is copied on every transfer and meet.
    struct ColourMap {
        static constexpr int kKeys = 3 * ColorSet::kCapacity;
        static constexpr int kAbsent = INT_MIN;
        std::array<int, kKeys> vals;
        ColourMap() { vals.fill(kAbsent); }
        static size_t at(int k) {
            if (k < 0 || k >= kKeys)
                throw std::logic_error("RegisterValueFlow: colour key " + std::to_string(k) +
                                       " is outside the register files");
            return static_cast<size_t>(k);
        }
        const int* get(int k) const { const int& v = vals[at(k)]; return v == kAbsent ? nullptr : &v; }
        void set(int k, int v) { vals[at(k)] = v; }
        void erase(int k) { vals[at(k)] = kAbsent; }
        bool operator==(const ColourMap& o) const { return vals == o.vals; }
        // Keeps only the entries `o` holds with the same value.
        void intersect(const ColourMap& o) {
            for (int i = 0; i < kKeys; ++i) if (vals[i] != o.vals[i]) vals[i] = kAbsent;
        }
        template <typename F> void forEach(F&& f) {
            for (int i = 0; i < kKeys; ++i) if (vals[i] != kAbsent) f(i, vals[i]);
        }
        template <typename F> void forEach(F&& f) const {
            for (int i = 0; i < kKeys; ++i) if (vals[i] != kAbsent) f(i, vals[i]);
        }
    };

    struct State {
        bool top = true;
        ColourMap reg;
        bool operator==(const State& o) const { return top == o.top && reg == o.reg; }
    };

    const CFG& cfg;
    const Function* fn;
    const VRegToInt& gprColors;
    const VRegToInt& xmmColors;
    const VRegToInt& maskColors;
    ColorSet gprCallerSaved{};
    ColorSet xmmCallerSaved{};
    ColorSet maskCallerSaved{};
    const std::string fname;
    // Liveness, for what a call leaves intact: a value live ACROSS a call keeps its colour,
    // because emitSpillAroundCall brackets every clobberer such a value crosses (or the
    // callee does not write that register). Without it a value in a caller-saved colour
    // across a call read as clobbered, and a phi operand that is register-resident after
    // the call was reported unmaterializable unless its slot happened to be current.
    const SsaLivenessResult& live;
    const RegionalLivenessResult* regional;
    FlatMap<const Instruction*, std::vector<int>> keptAcrossCall_;   // colour keys, per call

    CopyClasses classes;     // copies, then the reloads united with their reaching value
    VRegSet definiteReload;  // reload dests united with a definite reaching value
    // Per block: slot -> reaching vreg. SHARED and immutable: a block that touches no
    // slot passes its in-map through, so the maps are copied only where they change
    // (see buildValueClasses). Null means "no slot reaches".
    using SlotMap = FlatMap<int32_t, VReg>;
    using SlotMapRef = std::shared_ptr<const SlotMap>;
    std::vector<SlotMapRef> slotReachOut;
    std::vector<SlotMapRef> slotReachIn;
    const SlotMap& slotOut(size_t id) const {
        static const SlotMap empty;
        return (id < slotReachOut.size() && slotReachOut[id]) ? *slotReachOut[id] : empty;
    }

    // What one instruction makes a slot hold: a store, and a RELOAD too (after `RELOAD
    // rd <- S`, rd and S hold the same bits by construction; see buildValueClasses).
    static bool slotEffect(const Instruction& in, int32_t& s, VReg& v) {
        if (InstrAccess::slotStored(in, s, v) && x64::isVirtualReg(v)) return true;
        if (in.op == OpRegistry::RELOAD && x64::isVirtualReg(in.rd)) {
            s = in.spillSlot();
            v = in.rd;
            return true;
        }
        return false;
    }

    // The slots P hands S: its out-map, or -- where control leaves P for S at a
    // conditional jump (edgeLeaveIndex) -- its in-map run up to that jump.
    static SlotMapRef slotMapOnEdge(const CFGBlock* P, const CFGBlock* S,
                                    const SlotMapRef& inP, const SlotMapRef& outP) {
        const InstrVec& ins = P->irBlock->instructions;
        const size_t end = edgeLeaveIndex(ins, S->irBlock);
        if (end == ins.size()) return outP;
        std::shared_ptr<SlotMap> m;
        for (size_t i = 0; i < end; ++i) {
            int32_t s; VReg v;
            if (!slotEffect(ins[i], s, v)) continue;
            if (!m) m = inP ? std::make_shared<SlotMap>(*inP) : std::make_shared<SlotMap>();
            (*m)[s] = v;
        }
        return m ? SlotMapRef(m) : inP;
    }
    SlotMapRef slotOnEdge(const CFGBlock* P, const CFGBlock* S) const {
        const SlotMapRef in = P->id < slotReachIn.size() ? slotReachIn[P->id] : nullptr;
        const SlotMapRef out = P->id < slotReachOut.size() ? slotReachOut[P->id] : nullptr;
        return slotMapOnEdge(P, S, in, out);
    }

    // Does P define `v` before control leaves it for S?
    static bool definesOnEdge(const CFGBlock* P, const CFGBlock* S, VReg v) {
        const InstrVec& ins = P->irBlock->instructions;
        const size_t end = edgeLeaveIndex(ins, S->irBlock);
        for (size_t i = 0; i < end; ++i)
            if (InstrAccess::getDef(ins[i]) == v) return true;
        return false;
    }
    // When true, a RELOAD updates its colour's SSA-NAME (colour k holds rd afterwards)
    // regardless of source-slot certainty -- for phi-materialization feasibility (§5),
    // which asks only "can colour(rd) carry rd onto this edge", not "is rd's value right".
    // Default false = value-mode (erase on a non-definite reload) for the wrong-value-use
    // report, which must not claim a value it can't prove.
    bool reloadNameMode_ = false;

    RegisterValueFlow(const CFG& c, const Function* f,
                      const ClassState& gpr,
                      const ClassState& xmm,
                      const ClassState& mask,
                      const SsaLivenessResult& lv,
                      const RegionalLivenessResult* rg)
        : cfg(c), fn(f), gprColors(gpr.colors), xmmColors(xmm.colors), maskColors(mask.colors),
          gprCallerSaved(gpr.callerSaved), xmmCallerSaved(xmm.callerSaved),
          maskCallerSaved(mask.callerSaved),
          fname(f ? std::string(f->name.c_str()) : std::string()),
          live(lv), regional(rg) {
        buildValueClasses();
    }

    RegFile fileOf(VReg v) const {
        return InstrAccess::isXmmVirtual(v, fn) ? RegFile::XMM
             : InstrAccess::isMaskVirtual(v, fn) ? RegFile::MASK : RegFile::GPR;
    }
    VRegToInt& colorsOf(RegFile f, VRegToInt& gpr, VRegToInt& xmm, VRegToInt& mask) const {
        return f == RegFile::XMM ? xmm : f == RegFile::MASK ? mask : gpr;
    }
    int colourKey(VReg v) const {   // -1 if uncoloured
        const RegFile f = fileOf(v);
        const int c = vrInt::get(f == RegFile::XMM ? xmmColors : f == RegFile::MASK ? maskColors : gprColors, v);
        return c < 0 ? -1 : colourKeyOf(c, f);
    }
    bool callerSavedKey(int key) const {
        return colourKeyCallerSaved(key, gprCallerSaved, xmmCallerSaved, maskCallerSaved);
    }
    int classOf(VReg v) { return static_cast<int>(classes.find(v).num()); }

    void buildValueClasses() {
        const size_t nb = cfg.numBlocks();
        // 1. COPY/MOV_RR unions.
        classes = copyClassesOf(cfg);
        // 2. Slot-reaching dataflow (slot -> reaching vreg, SLOT_TOP on conflict).
        //    Seed deferred-spill param slots at entry (cc_lowering homes them).
        FlatMap<int32_t, VReg> entrySeed;
        if (fn) {
            for (const auto& kv : fn->spilledParamSlots)
                if (frameSlotKind(kv.second) == FrameSlotKind::Spill)
                    entrySeed[static_cast<int32_t>(frameSlotIndex(kv.second))] = kv.first;
        }
        std::vector<SlotMapRef> rIn(nb);
        slotReachOut.assign(nb, nullptr);
        const SlotMapRef entrySeedRef = std::make_shared<const SlotMap>(std::move(entrySeed));
        // Forward MUST (intersection) slot-reaching analysis: a slot holds value
        // V at a point only if V reaches it on EVERY path. Two changes make it
        // sound across loops; both are needed.
        //
        // (1) Optimistic (TOP) init for the back-edge. Meeting against a not-yet-
        //     computed predecessor (a loop back-edge on the first visit of its
        //     header) must treat that pred as TOP (the universal set), NOT the
        //     empty map — else the header's slot-set is intersected down to ∅ and
        //     the wrong fixpoint (every loop-carried slot lost) is stable.
        //     Skipping uncomputed preds realizes TOP without materializing it.
        // (2) Reverse-post-order visitation. The intersection meet can only SHRINK
        //     a slot set, so a slot dropped early can never be regained. RPO
        //     guarantees a block's forward preds are computed before it on every
        //     pass (its back-edge preds skipped via (1)), so a dominating, never-
        //     reused slot value propagates into the loop on pass 1 and is never
        //     spuriously dropped. Plain cfg.blocks order processes some body
        //     blocks before their forward pred, dropping the slot and sticking.
        //
        // Without this the analysis under-reports loop-carried slots: a value
        // spilled ONCE at a dominating point is seen as absent inside the loop,
        // so the `phi-input-unmaterialized` verifier false-positives and
        // fixPhiReloadSlots' slot oracle (slotClassAt / slotHolding) can't see
        // the true slot contents.
        //
        // STORAGE: the maps are shared and immutable, and copied only where they change.
        // A block that stores or reloads no slot passes its in-map through as its out-map;
        // a block whose computed preds all hold the SAME map takes it without intersecting.
        // Copying every block's map on every sweep costs blocks x live slots (1.78M entries
        // for a 1,751-block function carrying ~1,000 slots, where only 255 blocks touch a
        // slot at all).
        std::vector<char> computed(nb, 0);
        std::vector<CFGBlock*> rpo = cfg.reversePostOrder();
        bool changed = true;
        size_t sweeps = 0, entriesCopied = 0;
        for (int guard = 0; changed && guard < 100000; ++guard) {
            changed = false;
            ++sweeps;
            for (CFGBlock* blk : rpo) {
                if (!blk->reachable || blk->id >= nb) continue;
                const size_t id = blk->id;
                SlotMapRef ni; bool first = true;
                for (CFGBlock* p : blk->predecessors) {
                    if (!p || !p->reachable || p->id >= nb) continue;
                    if (!computed[p->id]) continue;  // TOP: not yet computed
                    const SlotMapRef po = slotMapOnEdge(p, blk, rIn[p->id], slotReachOut[p->id]);
                    if (first) { ni = po; first = false; continue; }
                    if (po == ni) continue;          // the same map: intersection is itself
                    auto m = std::make_shared<SlotMap>();
                    for (auto& kv : *ni) {
                        auto it = po->find(kv.first);
                        if (it == po->end()) continue;
                        (*m)[kv.first] = (it->second == kv.second) ? kv.second : SLOT_TOP;
                    }
                    entriesCopied += m->size();
                    ni = std::move(m);
                }
                if (first) ni = entrySeedRef;
                SlotMapRef no = ni;
                std::shared_ptr<SlotMap> own;        // this block's own copy, made on first change
                auto set = [&](int32_t s, VReg v) {
                    if (!own) {
                        own = std::make_shared<SlotMap>(*ni);
                        entriesCopied += own->size();
                    }
                    (*own)[s] = v;
                };
                for (const Instruction& in : blk->irBlock->instructions) {
                    int32_t s; VReg v;
                    if (slotEffect(in, s, v)) set(s, v);
                    // A RELOAD also fixes what the slot holds FROM HERE ON. It does not
                    // STORE (hence the separate predicate above) -- but after
                    // `RELOAD rd <- S`, rd and S hold the same bits BY CONSTRUCTION, so
                    // recording `S -> rd` asserts nothing about memory that is not already
                    // true.
                    //
                    // Why it matters: a loop-carried slot is written under a DIFFERENT SSA
                    // name each iteration, so the header's name-identity meet goes TOP and
                    // never recovers -- and every phi whose input was reloaded from that slot
                    // would then read as unmaterializable, though both inputs are reloads
                    // from the slot and the result spills back to it.
                    //
                    // This settles MATERIALIZABILITY only, which is the question this lattice
                    // is asked. Whether the reload read the RIGHT slot is a separate concern
                    // owned by the reload / slot-definite checks -- step 3 below still refuses
                    // to union a reload's dest through a TOP slot, so a bogus reload cannot
                    // launder itself into a value class.
                }
                if (own) no = std::move(own);
                auto same = [](const SlotMapRef& a, const SlotMapRef& b) {
                    return a == b || (a && b && *a == *b);
                };
                if (!computed[id] || !same(ni, rIn[id]) || !same(no, slotReachOut[id])) {
                    rIn[id] = std::move(ni); slotReachOut[id] = std::move(no);
                    computed[id] = 1; changed = true;
                }
            }
        }
        // 2b. TRACE the fixpoint per block, under `color-trace`. The slot state is what
        //     decides every phi-input-unmaterialized report, and a report names only the
        //     ONE slot it tripped on -- so when the verdict is contested there is no way to
        //     tell "slot really conflicts here" from "slot went TOP somewhere upstream and
        //     never recovered" without seeing the lattice per block.
        if (!colorTraceName().empty() && cfg.function &&
            std::string(cfg.function->name.c_str()).find(colorTraceName()) !=
                std::string::npos) {
            size_t maxOut = 0;
            for (size_t i = 0; i < slotReachOut.size(); ++i) maxOut = std::max(maxOut, slotOut(i).size());
            size_t modBlocks = 0, joinBlocks = 0, slotOps = 0;
            for (CFGBlock* blk : rpo) {
                if (!blk->reachable || blk->id >= nb) continue;
                if (blk->predecessors.size() > 1) ++joinBlocks;
                size_t ops = 0;
                for (const Instruction& in : blk->irBlock->instructions) {
                    int32_t s; VReg v;
                    if ((InstrAccess::slotStored(in, s, v) && x64::isVirtualReg(v)) ||
                        (in.op == OpRegistry::RELOAD && x64::isVirtualReg(in.rd))) ++ops;
                }
                if (ops) ++modBlocks;
                slotOps += ops;
            }
            std::fprintf(stderr, "[SLOTREACH] %s blocks=%zu sweeps=%zu entriesCopied=%zu maxOut=%zu "
                         "modBlocks=%zu joinBlocks=%zu slotOps=%zu\n",
                         cfg.function->name.c_str(), nb, sweeps, entriesCopied, maxOut,
                         modBlocks, joinBlocks, slotOps);
            for (CFGBlock* blk : rpo) {
                if (!blk->reachable || blk->id >= nb) continue;
                std::string s;
                for (auto& kv : slotOut(blk->id)) {
                    if (!s.empty()) s += " ";
                    s += "s" + std::to_string(kv.first) + "=" +
                         (kv.second == SLOT_TOP ? std::string("TOP")
                                                : "v" + std::to_string(static_cast<int>(kv.second.num())));
                }
                CFG_DEBUG_PRINT("SlotReach", "%s %s: out{%s}\n",
                                cfg.function->name.c_str(), blockId(blk).c_str(),
                                s.empty() ? "" : s.c_str());
            }
        }
        // 3. Reaching-reload unions (a reload's dest IS the value reaching its
        //    slot; SLOT_TOP/absent ⇒ unknown ⇒ no union, so a reload from a slot
        //    that does not hold rd's intended value stays out of rd's class).
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || blk->id >= nb) continue;
            // This block's own stores over the shared in-map, rather than a copy of it.
            static const SlotMap noSlots;
            const SlotMap& in0 = rIn[blk->id] ? *rIn[blk->id] : noSlots;
            SlotMap stored;
            for (const Instruction& in : blk->irBlock->instructions) {
                if (in.op == OpRegistry::RELOAD && x64::isVirtualReg(in.rd)) {
                    const int32_t slot = in.spillSlot();
                    const VReg* reach = nullptr;
                    if (auto it = stored.find(slot); it != stored.end()) reach = &it->second;
                    else if (auto jt = in0.find(slot); jt != in0.end()) reach = &jt->second;
                    if (reach && *reach != SLOT_TOP && x64::isVirtualReg(*reach)) {
                        classes.unite(in.rd, *reach);
                        definiteReload.insert(in.rd);
                    }
                }
                int32_t s; VReg v;
                if (InstrAccess::slotStored(in, s, v) && x64::isVirtualReg(v)) stored[s] = v;
            }
        }
        slotReachIn = std::move(rIn);   // for the edge hand-off (slotOnEdge)
    }

    State entryState() {
        State s; s.top = false;
        auto seed = [&](VReg p) {
            if (!x64::isVirtualReg(p)) return;
            int k = colourKey(p);
            if (k >= 0) s.reg.set(k, classOf(p));
        };
        for (VReg p : fn->paramVirtRegs) seed(p);
        seed(fn->hiddenRetPtrVReg);
        return s;
    }
    static State top() { return State{}; }
    static void meet(State& acc, const State& p) {
        // A `top` predecessor is the universal set (every colour MUST-holds its
        // value), NOT the empty set. It appears as an uncomputed back-edge pred on
        // the first fixpoint visit of a loop header; meeting against it is identity
        // (universe intersect acc = acc). Treating its empty `reg` map as "holds
        // nothing" would intersect acc down to the empty set and stick at the wrong
        // fixpoint -- every loop-carried register value spuriously dropped. Mirrors
        // the slot analysis, which skips uncomputed preds for the same reason.
        if (p.top) return;
        if (acc.top) { acc = p; acc.top = false; return; }
        acc.reg.intersect(p.reg);
    }
    State transfer(CFGBlock* blk, State st, bool report) {
        return transferRange(blk, std::move(st), blk->irBlock->instructions.size(), report);
    }

    // What P hands S (verify_dataflow.h's edgeFn): its out-state, or the state at the
    // conditional jump where control leaves P for S (edgeLeaveIndex).
    State handOff(CFGBlock* P, const State& inP, const State& outP, const CFGBlock* S) {
        const size_t end = edgeLeaveIndex(P->irBlock->instructions, S->irBlock);
        if (end == P->irBlock->instructions.size() || inP.top) return outP;
        return transferRange(P, inP, end, false);
    }

    // The block's first `end` instructions.
    State transferRange(CFGBlock* blk, State st, size_t end, bool report) {
        auto& ins = blk->irBlock->instructions;
        // A FLAG_PARALLEL_COPY run (CssaIsolate's block-end isolation copies, which
        // exist at colour time) is ONE parallel copy: every source is read before any
        // destination is written. That is the semantics liveness and the interference
        // graph give it (ifrules::defInterferePoint), so a destination and a LATER
        // member's source legitimately share a colour, which a member-by-member check
        // would report as an overlay.
        for (size_t idx = 0; idx < end; ) {
            const size_t runEnd = std::min(ifrules::defInterferePoint(ins, idx), end);
            for (size_t j = idx; j < runEnd; ++j) checkUses(blk, ins[j], j, st, report);
            for (size_t j = idx; j < runEnd; ++j) applyEffects(blk, j, ins[j], st);
            idx = runEnd;
        }
        return st;
    }

    void checkUses(CFGBlock* blk, const Instruction& in, size_t idx, const State& st, bool report) {
            // Use-overlay check (PHIs handled by verify()'s phi-materialization §5).
            if (in.op != OpRegistry::PHI) {
                VRegList us;
                InstrAccess::getUses(in, us);
                for (VReg u : us) {
                    if (!x64::isVirtualReg(u)) continue;
                    int k = colourKey(u);
                    if (k < 0) continue;
                    const int* held = st.reg.get(k);
                    if (!held || *held == CLOB) continue;
                    if (report && *held != classOf(u)) {
                        std::ostringstream loc;
                        loc << blockId(blk) << "[" << idx << "]";
                        std::ostringstream det;
                        det << colourKeyFileName(k) << " colour " << colourKeyColour(k)
                            << " holds value v" << *held
                            << " but this reads v" << static_cast<int>(u.num())
                            << " -- two simultaneously-live values overlaid on one"
                               " register (missing interference edge -> wrong value)";
                        phorm_verify::record("post-coloring", fname, loc.str(),
                                             "wrong-value-use", det.str());
                    }
                }
            }
    }

    // The colour keys of the values live across the call at `idx` in `blk`.
    const std::vector<int>& keptAcrossCall(const CFGBlock* blk, size_t idx, const Instruction& in) {
        auto it = keptAcrossCall_.find(&in);
        if (it != keptAcrossCall_.end()) return it->second;
        std::vector<int> keys;
        forEachLiveAcross(live, regional, blk, idx, [&](VReg v) {
            const int k = colourKey(v);
            if (k >= 0) keys.push_back(k);
        });
        return keptAcrossCall_.emplace(&in, std::move(keys)).first->second;
    }

    void applyEffects(const CFGBlock* blk, size_t idx, const Instruction& in, State& st) {
            if (in.op == OpRegistry::RELOAD) {
                if (x64::isVirtualReg(in.rd)) {
                    int k = colourKey(in.rd);
                    if (k >= 0) {
                        // Name-mode: colour k now holds SSA value rd (the reload named it),
                        // regardless of source-slot certainty -- what phi-materialization
                        // feasibility needs. Value-mode: only a DEFINITE reload lets us
                        // claim a known value; else erase (don't over-claim for the
                        // wrong-value-use report).
                        if (reloadNameMode_ || definiteReload.count(in.rd)) st.reg.set(k, classOf(in.rd));
                        else st.reg.erase(k);
                    }
                }
            } else if (isCallOp(in.op)) {
                const std::vector<int>& kept = keptAcrossCall(blk, idx, in);
                st.reg.forEach([&](int key, int& val) {
                    if (!callerSavedKey(key)) return;
                    if (std::find(kept.begin(), kept.end(), key) == kept.end()) val = CLOB;
                });
                if (x64::isVirtualReg(in.callResult)) { int k = colourKey(in.callResult); if (k >= 0) st.reg.set(k, classOf(in.callResult)); }
            } else if (in.op != OpRegistry::SPILL) {
                VReg d = InstrAccess::getDef(in);
                if (x64::isVirtualReg(d)) { int k = colourKey(d); if (k >= 0) st.reg.set(k, classOf(d)); }
            }
    }

    // The converged register states, kept by solve() for edgeState, and the reload mode
    // they were solved in: edgeState re-runs part of a block, which must read reloads
    // the same way.
    std::vector<State> regIn_, regOut_;
    bool solvedNameMode_ = false;

    // Run the fixpoint and keep the converged per-block register states.
    void solve() {
        auto states = phorm_verify::forwardMustStates<State>(
            cfg,
            [&] { return entryState(); }, &RegisterValueFlow::top,
            &RegisterValueFlow::meet,
            [&](CFGBlock* b, State s, bool r) { return transfer(b, std::move(s), r); },
            [&](CFGBlock* p, const State& in, const State& out, const CFGBlock* s) {
                return handOff(p, in, out, s); });
        regIn_ = std::move(states.first);
        regOut_ = std::move(states.second);
        solvedNameMode_ = reloadNameMode_;
    }
    // The register state P hands S, after solve().
    State edgeState(CFGBlock* P, const CFGBlock* S) {
        if (P->id >= regOut_.size()) return top();
        const bool mode = reloadNameMode_;
        reloadNameMode_ = solvedNameMode_;
        State s = handOff(P, regIn_[P->id], regOut_[P->id], S);
        reloadNameMode_ = mode;
        return s;
    }
    // Run the fixpoint + reporting pass (emits PHORM_VERIFY wrong-value-use).
    void report() {
        phorm_verify::forwardMust<State>(
            cfg,
            [&] { return entryState(); }, &RegisterValueFlow::top,
            &RegisterValueFlow::meet,
            [&](CFGBlock* b, State s, bool r) { return transfer(b, std::move(s), r); },
            [&](CFGBlock* p, const State& in, const State& out, const CFGBlock* s) {
                return handOff(p, in, out, s); });
    }

    // Phi-edge repair queries, per edge P -> S: which reaching slot holds value-class `cls`
    // (or -1), and which value-class a given slot holds (or -1).
    int32_t slotHolding(const CFGBlock* P, const CFGBlock* S, int cls) {
        const SlotMapRef m = slotOnEdge(P, S);
        if (!m) return -1;
        for (auto& kv : *m)
            if (kv.second != SLOT_TOP && x64::isVirtualReg(kv.second) && classOf(kv.second) == cls)
                return kv.first;
        return -1;
    }
    int slotClassAt(const CFGBlock* P, const CFGBlock* E, int32_t S) {
        const SlotMapRef mp = slotOnEdge(P, E);
        static const SlotMap empty;
        const SlotMap& m = mp ? *mp : empty;
        auto it = m.find(S);
        if (it == m.end() || it->second == SLOT_TOP || !x64::isVirtualReg(it->second))
            return -1;
        return classOf(it->second);
    }
};


// Assert no colour landed on a forbidden register. Recomputes the "true" per-class
// forbid from the FINAL coloured IR (via the pipeline-supplied constraintRecompute_) rather
// than reading the staged ClassState mask: a bug that DROPS a forbid (a recolour that never
// set it, or a spill round that never reseeded it) stages an EMPTY mask, so checking the
// staged mask cannot catch it, whereas recomputing from the IR can.
// For every coloured vreg, its colour must not be in its recomputed forbid mask; a
// violation means the value sits on a register a clobber/constraint site destroys -> a
// miscompile. Throws loudly. No-op when constraintRecompute_ is unset. A value saved around
// its calls (spillAroundCall) may sit on the colours only the across-call refinement forbids
// it (relaxedCrosserFallback): the save keeps it, as for a must-callee value in a volatile.
void IntegratedSpillColor::checkForbiddenColors(CFG& cfg, AnalysisManager& am) const {
    if (!constraintRecompute_) return;
    auto check = [&](const ClassState& cs, const char* clsName) {
        const AcrossCallConstraints rc = constraintRecompute_(cfg, am, cs.file);
        const VRegToColors& forbid = rc.forbid;
        for (size_t v = 0; v < cs.colors.size(); ++v) {
            int c = cs.colors[v];
            if (c < 0) continue;
            ColorSet f = v < forbid.size() ? forbid[v] : ColorSet{};
            if (v < cs.spillAroundCall.size() && cs.spillAroundCall.test(v) && v < rc.relaxedLost.size()) {
                if (f.contains(c) && rc.relaxedLost[v].contains(c))
                    CFG_DEBUG_PRINT("IntegratedAlloc", "%s: forbid check: %s v%zu in c%d, forbidden by the "
                                    "across-call refinement alone, saved around its calls: accepted\n",
                                    cfg.function ? cfg.function->name.c_str() : "?", clsName, v, c);
                f -= rc.relaxedLost[v];
            }
            if (f.contains(c)) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "0x%x", f.bits);
                throw std::runtime_error(
                    std::string("IntegratedSpillColor: ") + clsName + " vreg v" +
                    std::to_string(v) + " coloured to FORBIDDEN colour c" +
                    std::to_string(c) + " (forbid mask " + buf + ") -- a clobber/"
                    "constraint site destroys it (forbid-vs-colour violation)");
            }
        }
    };
    check(gpr_, "GPR");
    check(xmm_, "XMM");
    check(mask_, "MASK");
}

void IntegratedSpillColor::debugValueSim(CFG& cfg) const {
    // Recompute vreg liveness STRAIGHT FROM THE IR -- deliberately NOT via
    // SsaLivenessAnalysis -- then walk each block tracking which value each
    // colour-register holds. If the interference graph (built from SsaLiveness)
    // under-approximated a co-live pair, the colourer would have overlaid both on
    // one physreg; this prints the (function, block, instr, vregs, colour) tuple.
    Function* fn = cfg.function;
    const VReg kClobber = VReg::sentinel(-2);  // a CALL overwrote this colour
    const std::string fname = fn ? std::string(fn->name.c_str()) : std::string("?");
    auto colourOf = [&](VReg v, int& out) -> bool {
        const ClassState& cs = vregInFile(v, RegFile::XMM, fn) ? xmm_
                             : vregInFile(v, RegFile::MASK, fn) ? mask_ : gpr_;
        int c = vrInt::get(cs.colors, v);
        if (c < 0) return false;
        out = c;
        return true;
    };

    // 0. Union-find over COPY/MOV_RR edges. Move-related vregs the
    //    coalescer merged legitimately share a colour (they carry the
    //    same value), so a same-colour co-live pair drawn from one
    //    copy component is NOT a clobber -- only cross-component pairs are.
    CopyClasses copies = copyClassesOf(cfg);

    // 1. Per-block upward-exposed uses / defs (virtual vregs only).
    const size_t nb = cfg.numBlocks();
    std::vector<VRegSet> useB(nb), defB(nb), liveIn(nb), liveOut(nb);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        const size_t id = blk->id;
        VRegSet localDef;
        for (const Instruction& in : blk->irBlock->instructions) {
            VRegList us;
            InstrAccess::getUses(in, us);
            for (VReg u : us)
                if (x64::isVirtualReg(u) && !localDef.count(u)) useB[id].insert(u);
            VReg d = InstrAccess::getDef(in);
            if (x64::isVirtualReg(d)) { localDef.insert(d); defB[id].insert(d); }
        }
    }

    // 2. Backward dataflow to fixpoint.
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            const size_t id = blk->id;
            VRegSet out;
            for (CFGBlock* s : blk->successors)
                if (s && s->reachable)
                    out.insert(liveIn[s->id].begin(), liveIn[s->id].end());
            VRegSet in = useB[id];
            for (VReg v : out)
                if (!defB[id].count(v)) in.insert(v);
            if (in != liveIn[id] || out != liveOut[id]) {
                liveIn[id] = std::move(in);
                liveOut[id] = std::move(out);
                changed = true;
            }
        }
    }

    // 3. Forward value-identity simulation per block. `phys[colourKey]` =
    //    the vreg whose value currently occupies that colour-register;
    //    `slotVal[slot]` = the vreg value last spilled there. A RELOAD's
    //    result is value-equivalent to the spilled vreg (union them). A use
    //    whose colour-register holds a value-DIFFERENT vreg is reported.
    auto keyOf = [&](VReg v) -> int {
        int c;
        if (!colourOf(v, c)) return -1;
        return colourKeyOf(c, vregInFile(v, RegFile::XMM, fn) ? RegFile::XMM
                            : vregInFile(v, RegFile::MASK, fn) ? RegFile::MASK : RegFile::GPR);
    };
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        FlatMap<int, VReg> phys;        // colourKey -> occupying vreg
        FlatMap<int32_t, VReg> slotVal; // slot id  -> spilled vreg
        // Seed: each live-in vreg is assumed resident in its colour register.
        for (VReg v : liveIn[blk->id]) {
            int k = keyOf(v);
            if (k >= 0) phys[k] = v;
        }
        auto& ins = blk->irBlock->instructions;
        for (size_t idx = 0; idx < ins.size(); ++idx) {
            const Instruction& in = ins[idx];
            // RELOAD result carries the value last spilled to its slot.
            if (in.op == OpRegistry::RELOAD) {
                auto sit = slotVal.find(in.spillSlot());
                if (sit != slotVal.end() && x64::isVirtualReg(in.rd)) copies.unite(in.rd, sit->second);
            }
            // Check every use against the value its colour-register holds.
            VRegList us;
            InstrAccess::getUses(in, us);
            for (VReg u : us) {
                if (!x64::isVirtualReg(u)) continue;
                int k = keyOf(u);
                if (k < 0) continue;
                auto pit = phys.find(k);
                if (pit != phys.end() && copies.find(pit->second) != copies.find(u)) {
                    // This per-block sim seeds each block's live-ins as resident, so
                    // it FALSE-POSITIVES across block boundaries (pre-spillAroundCall
                    // call-crossings, phi edges). The SOUND replacements are the
                    // cross-block invalid-reg-use check (pipeline.cpp) and verify()'s
                    // phi-input-unmaterialized check -- so this is a debug aid, NOT a
                    // PHORM_VERIFY violation.
                    CFG_DEBUG_PRINT("AllocVerify",
                        "%s: maybe-stale-reg [DEBUG AID, not an error -- this "
                        "per-block sim false-positives across phi/call edges; "
                        "PHORM_VERIFY is the sound check] %s[%zu]: use v%d "
                        "(colour %d %s) but that colour last held v%d\n",
                        fname.c_str(),
                        blockId(blk.get()).c_str(), idx,
                        static_cast<int>(u.num()), colourKeyColour(k), colourKeyFileName(k),
                        static_cast<int>(pit->second.num()));
                }
            }
            // A CALL runs the callee in the shared CPUState, overwriting
            // every caller-saved physreg. A value left resident in one
            // (i.e. NOT spilled across the call) is destroyed -- mark those
            // colour-registers clobbered so a later use still expecting the
            // value is flagged.
            if (isCallOp(in.op)) {
                for (auto& pe : phys)
                    if (colourKeyCallerSaved(pe.first, gpr_.callerSaved, xmm_.callerSaved,
                                             mask_.callerSaved))
                        pe.second = kClobber;
            }
            // SPILL records the slot's value (after its own use is checked).
            {
                int32_t s; VReg v;
                if (InstrAccess::slotStored(in, s, v) && x64::isVirtualReg(v)) slotVal[s] = v;
            }
            // A def takes ownership of its colour-register.
            VReg d = InstrAccess::getDef(in);
            if (x64::isVirtualReg(d)) {
                int k = keyOf(d);
                if (k >= 0) phys[k] = d;
            }
        }
    }
}

// The vregs cc_lowering homes at entry: the current params and the hidden-ret pointer. A
// spilledParamSlots key outside this set is a stale name, a store nobody will emit.
VRegSet currentParamVRegs(const Function& fn) {
    VRegSet out(fn.paramVirtRegs.begin(), fn.paramVirtRegs.end());
    if (fn.hiddenRetPtrVReg != NO_REG) out.insert(fn.hiddenRetPtrVReg);
    return out;
}

// The allocator's slot/param view, so a verifier finding can be read against the actual
// spill/param maps (CFG_DEBUG only).
void debugPrintAllocSlotView(CFG& cfg, const Function& fn, const std::string& fname) {
    std::string pv;
    for (size_t i = 0; i < fn.paramVirtRegs.size(); ++i)
        pv += " [" + std::to_string(i) + "]=v" + std::to_string(static_cast<int>(fn.paramVirtRegs[i].num()));
    CFG_DEBUG_PRINT("AllocVerify", "%s: paramVirtRegs%s hiddenRet=v%d\n",
        fname.c_str(), pv.c_str(), static_cast<int>(fn.hiddenRetPtrVReg.num()));
    for (const auto& kv : fn.spilledParamSlots)
        CFG_DEBUG_PRINT("AllocVerify", "  spilledParamSlot: v%d -> slot(kind=%s,idx=%u)\n",
            static_cast<int>(kv.first.num()), frameSlotKindName(frameSlotKind(kv.second)),
            frameSlotIndex(kv.second));
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (ins[i].op == OpRegistry::SPILL)
                CFG_DEBUG_PRINT("AllocVerify", "  SPILL  v%d -> slot %d  (%s[%zu])\n",
                    static_cast<int>(ins[i].rs1.num()), ins[i].spillSlot(), blockId(blk.get()).c_str(), i);
            else if (ins[i].op == OpRegistry::RELOAD)
                CFG_DEBUG_PRINT("AllocVerify", "  RELOAD v%d <- slot %d  (%s[%zu])\n",
                    static_cast<int>(ins[i].rd.num()), ins[i].spillSlot(), blockId(blk.get()).c_str(), i);
            else if (ins[i].op == OpRegistry::PHI) {
                std::string args;
                for (VReg a : ins[i].callArgs) args += " v" + std::to_string(static_cast<int>(a.num()));
                CFG_DEBUG_PRINT("AllocVerify", "  PHI    v%d <-{%s }  (%s[%zu])\n",
                    static_cast<int>(ins[i].rd.num()), args.c_str(), blockId(blk.get()).c_str(), i);
            }
        }
    }
}

// SSA definedness / dominance soundness check.
//
// A use whose vreg IS defined somewhere but is NOT defined on EVERY path to
// the use reads from a def that does not dominate it -- a missing
// reconstruction phi / non-dominating def. That is the structural signature
// of a wrong-epoch loop-carried spill (the spilled value's reconstruction
// failed to place a header phi, so the use reads a def that only reaches on
// some paths). It is the one SSA property the other post-coloring checks do
// NOT verify: undef-phi-operand catches "no def ANYWHERE"; co-live catches
// two values overlaid on one register; this catches "def exists but doesn't
// reach on all paths."
//
// SOUND under reload-reuse: the analysis is a forward MUST (intersection)
// "defined on every path" dataflow, so MULTIPLE defs of one name (a value
// restored by a RELOAD on each path) all contribute -- legitimate reload-
// redef IR where every path has a def does NOT false-positive (unlike a
// strict single-def validateSsa). Optimistic-TOP back-edge + RPO, same as the
// slot-reaching analysis. Phi operands are checked per-edge against the
// predecessor's defined-out (a phi operand is a use on its pred edge).
int verifyDefsDominateUses(CFG& cfg, const Function& fn, const std::string& fname) {
    int violations = 0;
    const size_t nbD = cfg.numBlocks();
    // Defs that exist anywhere (so we report only non-dominating defs, NOT the
    // no-def-anywhere class which undef-phi-operand already owns).
    const VRegSet definedAnywhere = definedVRegs(cfg);
    const VRegSet entryDef = entryDefinedVRegs(fn);
    // Forward MUST defined-out per block (intersection over computed preds;
    // uncomputed back-edge pred = TOP, realized by skipping).
    std::vector<VRegSet> defOut(nbD);
    std::vector<char> comp(nbD, 0);
    std::vector<CFGBlock*> rpoD = cfg.reversePostOrder();
    auto meetIn = [&](CFGBlock* blk) {
        VRegSet in; bool first = true;
        for (CFGBlock* p : blk->predecessors) {
            if (!p || !p->reachable || p->id >= nbD || !comp[p->id]) continue;
            if (first) { in = defOut[p->id]; first = false; }
            else {
                for (auto it = in.begin(); it != in.end(); ) {
                    if (defOut[p->id].count(*it)) ++it; else it = in.erase(it);
                }
            }
        }
        if (first) in = entryDef;
        return in;
    };
    bool chg = true;
    for (int g = 0; chg && g < 100000; ++g) {
        chg = false;
        for (CFGBlock* blk : rpoD) {
            if (!blk->reachable || blk->id >= nbD) continue;
            VRegSet out = meetIn(blk);
            for (const Instruction& I : blk->irBlock->instructions) {
                VReg d = InstrAccess::getDef(I);
                if (x64::isVirtualReg(d)) out.insert(d);
            }
            if (!comp[blk->id] || out != defOut[blk->id]) {
                defOut[blk->id] = std::move(out); comp[blk->id] = 1; chg = true;
            }
        }
    }
    // Check pass.
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || blk->id >= nbD) continue;
        VRegSet cur = meetIn(blk.get());
        for (size_t idx = 0; idx < blk->irBlock->instructions.size(); ++idx) {
            const Instruction& I = blk->irBlock->instructions[idx];
            if (I.op == OpRegistry::PHI) {
                for (size_t pi = 0; pi < I.callArgs.size() &&
                                    pi < blk->predecessors.size(); ++pi) {
                    VReg op = I.callArgs[pi];
                    if (!x64::isVirtualReg(op) || !definedAnywhere.count(op)) continue;
                    CFGBlock* pr = blk->predecessors[pi];
                    if (!pr || pr->id >= nbD || !comp[pr->id]) continue;
                    if (defOut[pr->id].count(op)) continue;  // defined on that edge: fine
                    ++violations;
                    std::ostringstream det;
                    det << "phi v" << static_cast<int>(I.rd.num()) << " operand v"
                        << static_cast<int>(op.num()) << " is defined elsewhere but NOT on the"
                           " edge from '" << blockId(pr)
                        << "' -- its def does not dominate this edge (missing"
                           " reconstruction phi / non-dominating def)";
                    phorm_verify::record("post-coloring", fname,
                                         blockId(blk.get()).c_str(),
                                         "ssa-def-not-dominating", det.str());
                }
            } else {
                VRegList us;
                InstrAccess::getUses(I, us);
                for (VReg u : us) {
                    if (!x64::isVirtualReg(u) || !definedAnywhere.count(u)) continue;
                    if (cur.count(u)) continue;  // defined on every path: fine
                    ++violations;
                    std::ostringstream loc;
                    loc << blockId(blk.get()) << "[" << idx << "]";
                    std::ostringstream det;
                    det << "use of v" << static_cast<int>(u.num()) << " which is defined"
                           " elsewhere but NOT on every path to this use -- non-"
                           "dominating def / missing reconstruction phi";
                    // Where IS u defined, and does any block carry a phi for u?
                    // Distinguishes "merge phi entirely missing" from "phi
                    // misplaced / def in a non-dominating block".
                    {
                        std::ostringstream ds, ps;
                        for (auto& b2 : cfg.blocks) {
                            if (!b2->reachable) continue;
                            const auto& i2s = b2->irBlock->instructions;
                            for (size_t j2 = 0; j2 < i2s.size(); ++j2) {
                                const Instruction& i2 = i2s[j2];
                                // The INDEX, not just the block: when the def
                                // block IS the use's own block, the def index
                                // against the use index is the only thing that
                                // separates a genuine use-before-def from a
                                // dataflow artifact.
                                if (InstrAccess::getDef(i2) == u)
                                    ds << " " << blockId(b2.get()) << "[" << j2 << "]"
                                       << (i2.op == OpRegistry::PHI ? "(phi)" : "");
                                if (i2.op == OpRegistry::PHI && i2.rd == u)
                                    ps << " " << blockId(b2.get());
                            }
                        }
                        det << " | def-sites{" << ds.str() << " } phi-blocks{"
                            << ps.str() << " }";
                        det << " | instr: " << renderInstr(I);
                    }
                    phorm_verify::record("post-coloring", fname, loc.str(),
                                         "ssa-def-not-dominating", det.str());
                }
            }
            VReg d = InstrAccess::getDef(I);
            if (x64::isVirtualReg(d)) cur.insert(d);
        }
    }
    return violations;
}

// ---- 4. Slot-soundness: every RELOAD reads a slot some SPILL writes ----
// belady_spill.h step 3 invariant: each spilled value gets ONE store
// right after its (dominating) def, so the slot is always defined before
// any reload. A RELOAD from a slot that NO spill writes -- and that is not
// a spilled-PARAM slot cc_lowering will store at entry (fn->
// spilledParamSlots) -- reads an uninitialized frame slot. That is exactly
// the missing store-after-def a spilled param hits: its def is the
// implicit ABI arrival (no IR instruction to store after), so without the
// spilled-param store path the back-edge reload reads garbage. Sound at this point:
// belady's SPILL/RELOAD already exist; cc_lowering's param store is
// represented by fn->spilledParamSlots even though the IR store comes
// later.
int verifyNoOrphanReloads(CFG& cfg, const Function* fn, const std::string& fname) {
    int violations = 0;
    FlatSet<int32_t> storedSlots;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            // slotStored, NOT slotReferenced: this set is "slots something actually
            // writes", and a RELOAD only reads one. Including it would promise a store
            // that never happens, which is the dead-promise trap described below.
            int32_t s; VReg v;
            if (InstrAccess::slotStored(in, s, v)) storedSlots.insert(s);
        }
    }
    FlatSet<int32_t> paramSlots;
    if (fn) {
        // A deferred spilled-param store is emitted by cc_lowering, which
        // homes params by `paramVirtRegs` (and `hiddenRetPtrVReg`). So a
        // spilledParamSlots entry is only a REAL store promise if its vreg
        // is still a current param/hidden-ret-ptr. A stale key -- left over
        // when a later rename reset paramVirtRegs but the slot map kept the
        // old fresh name -- is a dead promise: cc_lowering never finds it,
        // so the slot is never stored and any reload from it reads the
        // zero-init value.
        const VRegSet liveParams = currentParamVRegs(*fn);
        for (const auto& kv : fn->spilledParamSlots) {
            if (frameSlotKind(kv.second) != FrameSlotKind::Spill) continue;
            if (!liveParams.count(kv.first)) continue;   // dead promise
            paramSlots.insert(static_cast<int32_t>(frameSlotIndex(kv.second)));
        }
    }
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t idx = 0; idx < ins.size(); ++idx) {
            if (ins[idx].op != OpRegistry::RELOAD) continue;
            const int32_t s = ins[idx].spillSlot();
            if (storedSlots.count(s) || paramSlots.count(s)) continue;
            ++violations;
            std::ostringstream loc;
            loc << blockId(blk.get()) << "[" << idx << "]";
            std::ostringstream det;
            det << "RELOAD of v" << static_cast<int>(ins[idx].rd.num()) << " from slot " << s
                << " that no SPILL writes and no spilled-param store covers"
                << " -- missing store-after-def (reads an uninitialized frame slot)";
            phorm_verify::record("post-coloring", fname, loc.str(),
                                 "orphan-reload", det.str());
            CFG_DEBUG_PRINT("AllocVerify", "%s: ORPHAN-RELOAD %s slot=%d\n",
                fname.c_str(), loc.str().c_str(), s);
        }
    }
    return violations;
}

// ---- 4b. Spilled-param direct-use soundness -------------------------
// A spilled register/hidden-ret parameter is slot-resident: cc_lowering
// stores the incoming physreg straight into the param's Spill slot
// and emits NO register COPY, so the param's colour-register is never
// written at entry. Every use must therefore go through a RELOAD (which
// produces a fresh vreg reading the slot). A *direct* use of the original
// spilled-param vreg means belady's spill-reconstruction rename failed to
// rewrite that use to a reload -- the colour-register holds whatever stale
// value last occupied it, so the use reads garbage (e.g. a spilled NRVO
// return pointer whose entry-block use is left register-resident, so the
// result is constructed at a wild address). The value-identity sim (step 3) sees the WRONG-VALUE but is
// debug-only (it false-positives across block boundaries); this check is
// sound because it keys on the spilled-PARAM set, which is slot-resident
// by construction -- a direct use is unconditionally a missing reload.
int verifySpilledParamsReloaded(CFG& cfg, const Function& fn, const std::string& fname) {
    int violations = 0;
    const VRegSet liveParams = currentParamVRegs(fn);
    VRegSet spilledParamVregs;
    for (const auto& kv : fn.spilledParamSlots) {
        if (frameSlotKind(kv.second) != FrameSlotKind::Spill) continue;
        if (liveParams.count(kv.first)) spilledParamVregs.insert(kv.first);
    }
    if (spilledParamVregs.empty()) return 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t idx = 0; idx < ins.size(); ++idx) {
            VRegList us;
            InstrAccess::getUses(ins[idx], us);
            for (VReg u : us) {
                if (!spilledParamVregs.count(u)) continue;
                ++violations;
                std::ostringstream loc;
                loc << blockId(blk.get()) << "[" << idx << "]";
                std::ostringstream det;
                det << "spilled param/hidden-ret v" << static_cast<int>(u.num())
                    << " used directly (no RELOAD) -- its colour-register is"
                    << " never written (cc_lowering stores the incoming"
                    << " physreg to the Spill slot), so the use reads a"
                    << " stale register: belady's rename left the use"
                    << " un-reloaded. offending instr " << opToString(ins[idx].op)
                    << " (rd=v" << static_cast<int>(ins[idx].rd.num())
                    << " rs1=v" << static_cast<int>(ins[idx].rs1.num())
                    << " rs2=v" << static_cast<int>(ins[idx].rs2.num()) << ")";
                phorm_verify::record("post-coloring", fname, loc.str(),
                                     "missing-reload", det.str());
                CFG_DEBUG_PRINT("AllocVerify",
                    "%s: MISSING-RELOAD %s spilled-param v%d used direct\n",
                    fname.c_str(), loc.str().c_str(), static_cast<int>(u.num()));
            }
        }
    }
    return violations;
}

bool IntegratedSpillColor::verify(CFG& cfg, AnalysisManager& am) const {
    // Independent post-coloring soundness check.
    Function* fn = cfg.function;
    const std::string fname = fn ? std::string(fn->name.c_str()) : std::string("?");

    if (fn) checkUndefPhiOperands(cfg, fname);
    if (cfgDebugActive() && fn) debugPrintAllocSlotView(cfg, *fn, fname);
    int violations = 0;
    if (fn) violations += verifyDefsDominateUses(cfg, *fn, fname);

    // The per-block value simulation reports only to CFG_DEBUG, so a PHORM_VERIFY run
    // skips it and the whole-function liveness it seeds from.
    if (cfgDebugActive()) debugValueSim(cfg);

    violations += verifyNoOrphanReloads(cfg, fn, fname);
    if (fn) {
        violations += verifySpilledParamsReloaded(cfg, *fn, fname);
        violations += checkPhiInputMaterialization(cfg, am, fname);
    }

    if (violations) {
        CFG_DEBUG_PRINT("AllocVerify",
            "%s: %d maybe-stale-reg use(s) [debug aid, NOT errors -- expected at "
            "phi/call edges; PHORM_VERIFY is the sound check]\n",
            fn ? fn->name.c_str() : "?", violations);
    }

    return violations == 0;
}

void IntegratedSpillColor::checkUndefPhiOperands(CFG& cfg, const std::string& fname) const {
    Function* fn = cfg.function;
    // Soundness: a phi operand that is COLOURED (so it will be materialized) but
    // has NO def anywhere in the reachable IR is a dangling/undefined SSA
    // reference -- phi destruction copies it from garbage. validateSsa
    // deliberately TOLERATES undef phi inputs as Cytron dead-path artifacts;
    // that is only sound if such inputs are pruned before coloring. A coloured
    // undef operand surviving to here is a loop phi's entry operand left
    // undefined on a LIVE edge (its register is read invalid on the loop's entry
    // in-edge).
    if (fn) {
        // Implicit defs the IR has no instruction for (params, the hidden-ret ptr, a
        // deferred-spill param) are seeded so they aren't false-flagged.
        const VRegSet defined = definedVRegs(cfg);
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (auto& in : blk->irBlock->instructions) {
                if (in.op != OpRegistry::PHI) break;
                for (size_t pi = 0; pi < in.callArgs.size() &&
                                    pi < blk->predecessors.size(); ++pi) {
                    VReg op = in.callArgs[pi];
                    if (!x64::isVirtualReg(op)) continue;
                    if (defined.count(op) ||
                        (!vrInt::isSet(gpr_.colors, op) &&
                         !vrInt::isSet(xmm_.colors, op)))
                        continue;
                    CFGBlock* pr = blk->predecessors[pi];
                    std::ostringstream det;
                    det << "phi v" << static_cast<int>(in.rd.num()) << " operand v"
                        << static_cast<int>(op.num()) << " (coloured) has NO def anywhere"
                           " -- a dangling/undefined SSA reference materialized from"
                           " garbage on the edge from '"
                        << blockId(pr) << "'";
                    phorm_verify::record("post-coloring", fname,
                                         blockId(blk.get()).c_str(),
                                         "undef-phi-operand", det.str());
                }
            }
        }
    }

}

// ---- 5. Phi-input materialization soundness (cross-block reaching-value)
// The single oracle for phi-edge materialization: a slot-homed phi input is
// correct on its edge iff the pred register-defines it OR its slot holds its
// value there (so phi destruction can reload it). It covers the two faces
// of the same invariant -- a deferred PARAM with no emitted reload and a
// value reloaded from a slot holding the WRONG value.
//
// Slot-reaching value-flow is supplied by the SHARED RegisterValueFlow (the
// same instance that drives the wrong-value-use report below, and the same
// analysis fixPhiReloadSlots uses) -- NOT a private copy. flow.slotClassAt /
// slotHolding / classOf answer "which value-class does slot S hold at pred
// P's exit" with the optimistic-TOP + RPO meet (a pessimistic meet
// under-reports loop-carried slots and false-positives).
int IntegratedSpillColor::checkPhiInputMaterialization(CFG& cfg, AnalysisManager& am,
                                                       const std::string& fname) const {
    Function* fn = cfg.function;
    int violations = 0;
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    RegisterValueFlow flow(cfg, fn, gpr_, xmm_, mask_, *live, live->regionalIfEnabled(cfg, am));
    // Register OUT-states in SSA-NAME mode for the phi-materialization register-
    // residence credit (4) below. Toggle name-mode ONLY around this computation:
    // the same `flow` instance drives the value-mode wrong-value-use report further
    // down, which must see the default (value-correctness) reload semantics.
    flow.reloadNameMode_ = true;
    flow.solve();
    flow.reloadNameMode_ = false;

    // slot-homed vreg -> its slot (SPILL/RELOAD-named + deferred params).
    VRegMap<int32_t> slotMap;
    VRegSet deferredParam;
    for (const auto& kv : fn->spilledParamSlots)
        if (frameSlotKind(kv.second) == FrameSlotKind::Spill) {
            slotMap.emplace(kv.first, static_cast<int32_t>(frameSlotIndex(kv.second)));
            deferredParam.insert(kv.first);
        }
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            // Both directions: a SPILL homes rs1 in the slot, a RELOAD says rd's home
            // IS that slot. This map is "where does this value live", so unlike the
            // stored-slots set it wants both -- hence the two predicates side by side.
            int32_t s; VReg v;
            if (InstrAccess::slotStored(in, s, v) && x64::isVirtualReg(v)) slotMap.emplace(v, s);
            else if (in.op == OpRegistry::RELOAD && x64::isVirtualReg(in.rd)) slotMap.emplace(in.rd, in.spillSlot());
        }
    }

    // Single materialization-soundness check over every slot-homed phi
    // input v_i from pred P. Phi destruction copies callArgs[pi] into the
    // phi result on P's edge; the proactive path NULLs an input's callArg
    // when it emits the pred-tail RELOAD-into-phi-result for it, so a still-
    // present slot-homed input here was NOT given that reload. v_i is
    // correct on its edge iff (1) the pred register-DEFINES it (the copy
    // reads the register), or (2) its slot holds find(v_i) at the pred exit
    // (phi destruction can reload it correctly). Otherwise it's garbage:
    //   - a deferred PARAM is slot-only, so absence of (1)/(2)-emission is
    //     definitive -- a missing reload;
    //   - a non-param whose slot holds the WRONG value can't be reloaded
    //     from it.
    // Residual gap (not observed): a non-param register-resident via flow-
    // through whose slot was clobbered would over-report; closing it needs
    // full register value-flow.
    const size_t nb = cfg.numBlocks();
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || blk->id >= nb) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) continue;
            for (size_t pi = 0; pi < in.callArgs.size() &&
                                pi < blk->predecessors.size(); ++pi) {
                const VReg vi = in.callArgs[pi];
                auto sm = slotMap.find(vi);
                if (sm == slotMap.end()) continue;          // not slot-homed
                CFGBlock* pred = blk->predecessors[pi];
                if (!pred || !pred->reachable || pred->id >= nb) continue;
                if (RegisterValueFlow::definesOnEdge(pred, blk.get(), vi)) continue;   // (1)
                const int32_t S = sm->second;
                const int viClass = flow.classOf(vi);
                // (2) does slot S hold v_i's value-class on the edge from pred P?
                const bool slotOK = (flow.slotClassAt(pred, blk.get(), S) == viClass);
                const bool isParam = deferredParam.count(vi) > 0;
                if (!isParam && slotOK) continue;           // materializable from slot
                // (3) Coalesced phi: the input shares the phi result's colour,
                // so phi destruction emits no slot reload -- the value reaches
                // the phi through the shared register (kept live by the
                // allocator's own spill/reload web, which this slot-reaching
                // union-find doesn't model). The slot-materialization check is
                // inapplicable here; the shared register's value correctness is
                // covered by the co-live interference check and
                // verifyNoClobberedUse.
                if (!isParam) {
                    int rc = colorOf(in.rd), vc = colorOf(vi);
                    if (rc >= 0 && rc == vc) continue;
                    // (4) Register-residence: v_i's OWN colour holds SSA value v_i at
                    // the pred's exit (SSA-name reaching), so phi destruction's default
                    // colour(v_i) -> colour(phi) reg-copy materializes it -- no slot
                    // reload, so a TOP/absent home slot is irrelevant. The register
                    // analogue of (2): a slot-homed value whose live piece on THIS edge
                    // is its register, common for a loop-carried input that flows through
                    // the pred in its colour.
                    // Sound: value correctness is a separate concern (reload/slot-definite
                    // checks); a value NOT in its colour here (colour reused) is not
                    // MUST-held, so a stale slot still fires.
                    int k = flow.colourKey(vi);
                    if (k >= 0) {
                        const RegisterValueFlow::State po = flow.edgeState(pred, blk.get());
                        const int* held = po.reg.get(k);
                        if (!po.top && held && *held != RegisterValueFlow::CLOB &&
                            *held == viClass)
                            continue;
                    }
                }
                ++violations;
                // What the slot actually holds at the pred exit (for the
                // message) and the slot that DOES carry v_i (if any).
                VReg reach = NO_REG;
                if (const auto m = flow.slotOnEdge(pred, blk.get())) {
                    auto it = m->find(S);
                    if (it != m->end()) reach = it->second;
                }
                const int32_t correctSlot = flow.slotHolding(pred, blk.get(), viClass);
                std::ostringstream det;
                if (isParam)
                    det << "phi v" << static_cast<int>(in.rd.num()) << " input v" << static_cast<int>(vi.num())
                        << " is a slot-homed param (slot " << S << ") but pred '"
                        << blockId(pred) << "' neither defines it nor"
                           " reloads it into the phi result -- garbage on that edge"
                           " (missing pred-edge materialization)";
                else {
                    det << "phi v" << static_cast<int>(in.rd.num()) << " input v" << static_cast<int>(vi.num())
                        << " can't materialize from slot " << S << " on edge from '"
                        << blockId(pred) << "': that slot holds "
                        << (reach == RegisterValueFlow::SLOT_TOP
                                ? std::string("a conflicting value")
                            : reach == NO_REG ? std::string("no value")
                            : ("v" + std::to_string(static_cast<int>(reach.num()))))
                        << " and the pred doesn't define it";
                    if (correctSlot >= 0)
                        det << " (its value is in slot " << correctSlot << ")";
                }
                phorm_verify::record("post-coloring", fname,
                                     blockId(blk.get()).c_str(),
                                     "phi-input-unmaterialized", det.str());
            }
        }
    }

    // Sound cross-block value-identity check (records PHORM_VERIFY wrong-
    // value-use). Reuses the SAME flow -- one slot-reaching analysis, both
    // consumers. (The per-block sim, debugValueSim, is the CFG_DEBUG-only
    // predecessor of this.)
    if (phorm_verify::enabled()) flow.report();
    return violations;
}

// One phi operand to materialise on one edge: RELOAD from srcSlot when >= 0, else
// COPY from rep. Keyed by EDGE (pred, succ).
struct PhiRepair {
    size_t phiIdx;
    size_t pi;
    VReg vi;
    int cls;
    int32_t srcSlot;
    VReg rep;
};
using PhiRepairMap = std::map<std::pair<size_t, size_t>, std::vector<PhiRepair>>;

// fixPhiReloadSlots' scan: every phi operand still materialised from a slot that does not
// hold its value on the edge, recorded into `fixes`. Returns how many were recorded.
int collectPhiRepairs(
    CFG& cfg, Function* fn, RegisterValueFlow& flow, size_t nb,
    const VRegMap<int32_t>& slotOf,
    const std::map<std::pair<int, int>, VReg>& repOfColourClass,
    PhiRepairMap& fixes)
{
    int fixed = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || blk->id >= nb) continue;
        size_t phiIdx = 0;
        for (auto& phi : blk->irBlock->instructions) {
            if (phi.op != OpRegistry::PHI) break;
            const size_t thisPhi = phiIdx++;
            for (size_t pi = 0; pi < blk->predecessors.size() &&
                                pi < phi.callArgs.size(); ++pi) {
                VReg vi = phi.callArgs[pi];
                auto sit = slotOf.find(vi);
                if (!x64::isVirtualReg(vi) || sit == slotOf.end()) continue;
                CFGBlock* pred = blk->predecessors[pi];
                if (!pred || !pred->reachable || pred->id >= nb) continue;
                const int32_t S = sit->second;
                const int cls = flow.classOf(vi);
                // Mirror verify()'s section 5 phi-materialization condition: vi is fine on
                // this edge iff the pred register-DEFINES it, or its homed slot S
                // holds find(vi) at the pred's exit (phi destruction reloads it
                // correctly from S). Otherwise the reload from S reads the wrong
                // value (a stale back-edge slot). (The register-based
                // generalization over-fires: regOut MUST-drops flow-through values
                // at meets, so it false-positives on correctly-materialized operands
                // -- keep the precise slot oracle here; an entry-edge unmaterialized
                // operand is an UPSTREAM gap, not a post-coloring relocation.)
                if (RegisterValueFlow::definesOnEdge(pred, blk.get(), vi)) continue;
                if (flow.slotClassAt(pred, blk.get(), S) == cls) continue;  // S holds it: fine
                // vi's OWN register still holds it at the pred's exit: a spilled value that
                // stayed resident and flows through, so there is nothing to materialise.
                // Sound where the note above is not: regOut is a MUST state, so an entry
                // that is present holds on every path.
                const RegisterValueFlow::State ost = flow.edgeState(pred, blk.get());
                {
                    const RegisterValueFlow::State& po = ost;
                    const int viKey = flow.colourKey(vi);
                    const int* own = viKey >= 0 ? po.reg.get(viKey) : nullptr;
                    if (!po.top && own && *own == cls) continue;
                }

                // Broken: materialize find(vi) into vi's colour at the pred tail from
                // where it ACTUALLY is. Prefer a slot reaching the pred exit holding
                // cls (RELOAD), else a register holding it (COPY). DEFINITE only.
                int32_t srcSlot = flow.slotHolding(pred, blk.get(), cls);
                if (srcSlot >= 0) {
                    CFG_DEBUG_PRINT("IntegratedAlloc",
                        "  fixPhiReloadSlots: phi v%d in %s, edge from %s: v%d homed in slot %d "
                        "does not hold it there -> RELOAD it <- slot %d on the edge\n",
                        static_cast<int>(phi.rd.num()), blockId(blk.get()).c_str(), blockId(pred).c_str(),
                        static_cast<int>(vi.num()), (int)S, (int)srcSlot);
                    fixes[{pred->id, blk->id}].push_back({thisPhi, pi, vi, cls, srcSlot, NO_REG});
                    ++fixed;
                    continue;
                }
                const int viKey = flow.colourKey(vi);
                int srcKey = -1;
                ost.reg.forEach([&](int key, int val) {
                    if (srcKey < 0 && val == cls && key != viKey) srcKey = key;
                });
                if (srcKey < 0) continue;
                auto rep = repOfColourClass.find({srcKey, cls});
                if (rep == repOfColourClass.end()) {
                    // Unreachable by construction: srcKey got into ost.reg from the
                    // DEF of a vreg whose class is cls (or an entry param seed), and
                    // every such vreg is coloured, so the pair was added above. If it
                    // ever fires the two sides have drifted -- say a State entry minted
                    // from something that is not a coloured vreg -- and a colour-only
                    // fallback would paper over it with a proxy copy whose value is
                    // nobody's.
                    throw std::runtime_error(
                        "fixPhiReloadSlots: no vreg of value class " +
                        std::to_string(cls) + " carries colour key " +
                        std::to_string(srcKey) + " in " + std::string(fn->name.c_str()));
                }
                CFG_DEBUG_PRINT("IntegratedAlloc",
                    "  fixPhiReloadSlots: phi v%d in %s, edge from %s: v%d homed in slot %d "
                    "does not hold it there -> COPY it <- v%d on the edge\n",
                    static_cast<int>(phi.rd.num()), blockId(blk.get()).c_str(), blockId(pred).c_str(),
                    static_cast<int>(vi.num()), (int)S, static_cast<int>(rep->second.num()));
                fixes[{pred->id, blk->id}].push_back({thisPhi, pi, vi, cls, -1, rep->second});
                ++fixed;
                continue;
            }
        }
    }
    return fixed;
}

// fixPhiReloadSlots' rewrite: places each recorded repair at its predecessor's tail, or
// in a block of its own on the edge when that tail would clobber another out-edge.
// Returns whether any edge was split.
bool applyPhiRepairs(
    CFG& cfg, AnalysisManager& am, Function* fn, RegisterValueFlow& flow,
    const PhiRepairMap& fixes, VRegToInt& gprColors, VRegToInt& xmmColors, VRegToInt& maskColors)
{
    bool splitAny = false;
    // The second copy of belady_spill's tailInsertPos, and it stayed behind the
    // same fix as the one above -- see that comment for why a backward run-scan
    // is wrong on an interleaved tail.
    auto tailInsertPos = [](BasicBlock* bb) -> size_t {
        return InstrAccess::firstTerminatorPos(bb->instructions);
    };
    // Each repair defines a FRESH name, takes vi's colour, and becomes the edge's phi
    // operand, so the IR stays strict SSA. Re-defining vi instead would break the
    // phi-alignment recolour: its dominator-walk colourer picks a colour at a vreg's FIRST
    // def and skips later ones, so a value live across the repair would never see it.
    //
    // The pred's tail is shared by ALL its out-edges, so a repair placed there runs on
    // the others too. That is harmless only while nothing leaving by another edge (live
    // into that successor, or its phi operand from pred) or read by the branch sits on
    // the colour the repair writes; otherwise the repair gets its own block on the
    // (critical) edge. Every placement is decided on the unedited IR.
    auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);
    const RegionalLivenessResult* regional = liveness->regionalIfEnabled(cfg, am);
    auto tailClobbers = [&](CFGBlock* pred, CFGBlock* succ,
                            const std::vector<PhiRepair>& reps) {
        if (pred->successors.size() < 2) return false;
        auto overwrites = [&](VReg w) {
            if (!x64::isVirtualReg(w)) return false;
            const int k = flow.colourKey(w);
            if (k < 0) return false;
            for (const PhiRepair& r : reps)
                if (flow.colourKey(r.vi) == k && r.cls != flow.classOf(w)) return true;
            return false;
        };
        const InstrVec& ins = pred->irBlock->instructions;
        VRegList us;
        for (size_t i = InstrAccess::firstTerminatorPos(ins); i < ins.size(); ++i) {
            us.clear();
            InstrAccess::getUses(ins[i], us);
            for (VReg u : us)
                if (overwrites(u)) return true;
        }
        for (CFGBlock* s : pred->successors) {
            if (s == succ || !s->reachable) continue;
            bool hit = false;
            forEachLiveVReg(*liveness, regional, s, 0,
                            [&](VReg w) { hit = hit || overwrites(w); });
            if (hit) return true;
            for (size_t pi = 0; pi < s->predecessors.size(); ++pi) {
                if (s->predecessors[pi] != pred) continue;
                for (const Instruction& phi : s->irBlock->instructions) {
                    if (phi.op != OpRegistry::PHI) break;
                    if (pi < phi.callArgs.size() && overwrites(phi.callArgs[pi])) return true;
                }
            }
        }
        return false;
    };

    std::vector<std::pair<size_t, size_t>> ownBlock;
    for (auto& [edge, reps] : fixes) {
        CFGBlock* pred = cfg.blocks[edge.first].get();
        CFGBlock* succ = cfg.blocks[edge.second].get();
        if (!tailClobbers(pred, succ, reps)) continue;
        if (succ->predecessors.size() < 2)
            throw std::runtime_error(
                "fixPhiReloadSlots: the repair for edge " + blockId(pred) + " -> " +
                blockId(succ) + " in " + std::string(fn->name.c_str()) +
                " would overwrite a value leaving its branching predecessor by "
                "another edge, and the edge is not critical, so no block of its own "
                "can hold it ahead of phi destruction's copy");
        ownBlock.push_back(edge);
    }

    // Mint, rename the phi operands, and colour the fresh names -- all before any
    // block grows, while each phi is still where it was recorded.
    VRegMinter minter(cfg);
    std::map<std::pair<size_t, size_t>, InstrVec> repairIns;
    for (auto& [edge, reps] : fixes) {
        InstrVec& out = repairIns[edge];
        for (const PhiRepair& r : reps) {
            const VReg fresh = minter.mintLike(r.vi);
            cfg.blocks[edge.second]->irBlock->instructions[r.phiIdx].callArgs[r.pi] = fresh;
            out.push_back(r.srcSlot >= 0 ? Instr::reload(fresh, r.srcSlot)
                                         : Instr::copy(fresh, r.rep));
            VRegToInt& colors = flow.colorsOf(flow.fileOf(r.vi), gprColors, xmmColors, maskColors);
            vrInt::setGrowing(colors, fresh, vrInt::get(colors, r.vi));
        }
    }
    for (auto& [edge, ins] : repairIns) {
        if (std::find(ownBlock.begin(), ownBlock.end(), edge) != ownBlock.end()) continue;
        BasicBlock* pb = cfg.blocks[edge.first]->irBlock;
        auto& dst = pb->instructions;
        size_t at = tailInsertPos(pb);
        for (auto& r : ins) { dst.insert(dst.begin() + at, std::move(r)); ++at; }
    }
    for (const auto& edge : ownBlock) {
        CFGBlock* pred = cfg.blocks[edge.first].get();
        CFGBlock* succ = cfg.blocks[edge.second].get();
        bool didSplit = false;
        insertOnEdge(cfg, pred, succ, repairIns[edge], "phifix.split", &didSplit,
                     /*deferRebuild=*/false);
        if (!didSplit)
            throw std::runtime_error("fixPhiReloadSlots: critical edge " + blockId(pred) +
                                     " -> " + blockId(succ) + " was not split");
        splitAny = true;
        CFG_DEBUG_PRINT("IntegratedAlloc",
            "  fixPhiReloadSlots: %s -> %s repair would clobber another out-edge's "
            "register -> own block\n", blockId(pred).c_str(), blockId(succ).c_str());
    }
    return splitAny;
}

// Post-coloring phi-edge repair (as libFirm's `bessadestr`, which reloads spilled phi
// args at phi-destruct, POST-coloring). A spilled-phi edge reload placed PRE-coloring
// can only use the operand's NOMINAL slot -- but the copy/reload web that proves where
// a value actually lives only forms during coloring. So a mem-resident phi input can be
// homed at a slot nothing ever writes (e.g. after a rotated-loop split), and its reload
// reads garbage -> the loop-carried value never updates. Running POST-coloring, where
// the reaching-value dataflow + value
// union-find see the full web (the exact oracle verify() uses), for every phi
// input still materialised from a slot that does NOT hold its value on the edge,
// reload it from the slot that DOES, on that edge.
bool IntegratedSpillColor::fixPhiReloadSlots(CFG& cfg, AnalysisManager& am) {
    Function* fn = cfg.function;
    if (!fn) return false;
    const size_t nb = cfg.numBlocks();

    // Slot-homed phi operands (a vreg named by a SPILL/RELOAD) are the
    // candidates: their value lives in memory at the predecessor's exit, so phi
    // destruction's reg->reg copy `phiResult <- operand` reads a register that
    // does NOT hold the operand's value unless it is first materialized into the
    // operand's register on the edge. Done PRE-coloring, it would use a nominal
    // slot the colorer can make stale; this pass does it POST-coloring from the
    // operand's ACTUAL final location, computed
    // soundly by the shared RegisterValueFlow (which slot/register holds the
    // operand's value-class at the pred's exit).
    VRegMap<int32_t> slotOf;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::SPILL && x64::isVirtualReg(in.rs1)) slotOf.emplace(in.rs1, in.spillSlot());
            else if (in.op == OpRegistry::RELOAD && x64::isVirtualReg(in.rd)) slotOf.emplace(in.rd, in.spillSlot());
        }
    }
    if (slotOf.empty()) return false;

    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    RegisterValueFlow flow = [&]{ CFG_PASS_TIME("Ssa::PhiFix::ValueClasses");
        return RegisterValueFlow(cfg, fn, gpr_, xmm_, mask_,
                                 *live, live->regionalIfEnabled(cfg, am)); }();
    { CFG_PASS_TIME("Ssa::PhiFix::OutStates"); flow.solve(); }
    if (!colorTraceName().empty() &&
        std::string(fn->name.c_str()).find(colorTraceName()) != std::string::npos)
        std::fprintf(stderr, "[REGFLOW] %s blocks=%zu outStates sweeps=%zu\n",
                     fn->name.c_str(), nb, phorm_verify::g_lastForwardMustSweeps);

    // (colourKey, valueClass) -> a vreg OF THAT VALUE CLASS carrying that colour.
    // The COPY below names this vreg as its source: the name must identify the
    // VALUE, not merely the seat.
    //
    // Keying on the colour alone (any vreg of the right colour, as a proxy for the
    // physical register) is unsound, because the colouring this repair reads is NOT
    // final -- the pipeline's phi-alignment pass RE-COLOURS afterwards. A proxy
    // whose value class differs from the source's then moves to a different
    // register and silently takes the copy's meaning with it (e.g. a parameter
    // sharing a colour with the value's real holder, so the recolour re-seeds a
    // loop's pointer from the original argument). Naming a
    // member of the value class makes the copy recolour-STABLE -- a recolour moves
    // value and name together, which is what a value name is for. The RELOAD arm
    // needs no equivalent: a slot index is not a colour.
    std::map<std::pair<int, int>, VReg> repOfColourClass;
    auto addRep = [&](size_t vi, int c, RegFile file) {
        if (c < 0) return;
        const VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
        repOfColourClass.emplace(
            std::pair<int, int>{colourKeyOf(c, file), flow.classOf(v)}, v);
    };
    for (size_t vi = 0; vi < gpr_.colors.size(); ++vi) addRep(vi, gpr_.colors[vi], RegFile::GPR);
    for (size_t vi = 0; vi < xmm_.colors.size(); ++vi) addRep(vi, xmm_.colors[vi], RegFile::XMM);
    for (size_t vi = 0; vi < mask_.colors.size(); ++vi) addRep(vi, mask_.colors[vi], RegFile::MASK);

    PhiRepairMap fixes;
    const int fixed = collectPhiRepairs(cfg, fn, flow, nb, slotOf, repOfColourClass, fixes);
    bool splitAny = false;
    if (!kNoPhifix && !fixes.empty())
        splitAny = applyPhiRepairs(cfg, am, fn, flow, fixes, gpr_.colors, xmm_.colors, mask_.colors);
    if (fixed && cfgDebugActive())
        CFG_DEBUG_PRINT("IntegratedAlloc",
            "%s: fixPhiReloadSlots repaired %d phi reload(s)\n",
            fn->name.c_str(), fixed);
    // These inserts change the IR the pre-coloring liveness/dominance/reachability
    // were built against. Invalidate so any later consumer (this run's verify, and the
    // pipeline's phi-alignment recolor, which shares this AnalysisManager) rebuilds
    // against the mutated IR instead of trusting stale rows. A repair given its own
    // block changed the edges as well.
    bool mutated = !kNoPhifix && fixed > 0;
    if (mutated) am.invalidate(splitAny ? ChangeKind::Cfg : ChangeKind::Instrs);
    return mutated;
}

