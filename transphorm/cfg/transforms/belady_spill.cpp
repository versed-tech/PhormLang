#include <transphorm/cfg/transforms/belady_spill.h>

#include <inphorm/color_set.h>
#include <inphorm/instr_table.h>   // rflag
#include <inphorm/operand_constraints.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>   // containsAnyListed: spill-policy-fns; Flag

#include <transphorm/cfg_pass_timer.h>  // sub-phase attribution
#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>  // kSkipSinkTransit

#include <transphorm/cfg/analyses/block_frequency.h>   // real BFI for refWeight (kBfiLoopScale)
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/interference_query.h>   // phi-congruence slot classes
#include <transphorm/cfg/analyses/interference_rules.h>   // ifrules::CopyValues (seats, callee demand)
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/next_use_distance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/register_pressure.h>   // computePressure (shared pressure model)
#include <transphorm/cfg/analyses/scev.h>              // proven trip counts (step 3.7 displacement)
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/pipeline.h>    // memDestAluFor: the folder's own table, not a copy
#include <transphorm/cfg/transforms/arg_slot_form.h>   // argRematTraceOn
#include <transphorm/cfg/transforms/cfg_edit.h>   // cfgAfterPhis
#include <transphorm/cfg/transforms/forbid_reason.h>   // FORBID_LOW_BANK: which values are held below 16
#include <transphorm/cfg/transforms/live_range_split.h>  // insertOnEdge (critical-edge coupling code)
#include <transphorm/cfg/transforms/loop_invariance.h>   // loopEntryPred (step 3.7)
#include <transphorm/cfg/transforms/recon_equiv.h>
#include <transphorm/cfg/transforms/remat.h>
#include <transphorm/cfg/transforms/ssa_pipeline.h>   // computeAcrossCallClobberMasks (per-callee clobber refinement)
#include <transphorm/cfg/transforms/ssa_rename.h>
#include <transphorm/cfg/verify.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// mem-cost-model's per-region half, the loop-header drops (costRegionDrops), apart from its
// whole-function half: the regression measured with the model (matmul_tiled_unroll4 +18.6%) is
// the per-region half's, so it stays off while the whole-function half is on.
Flag kMemCostRegionDrops{"mem-cost-region-drops", FlagTier::Internal, CacheImpact::ModuleOutput, false,
    "with mem-cost-model, also drop values at loop headers by the per-region costs"};

namespace {

// A Flag's value is never read at a use site. This caches the one flag this
// file consults from SEVERAL functions; single-use reads are hoisted into a
// static const at the top of their own function instead.
//
// Function-local static, not file-scope: a file-scope initializer runs before
// the command line and environment are parsed, so it would latch the default
// and the flag could never be turned on.
const std::string& spillTraceName() {
    static const std::string name = kSpillTrace.asStr();
    return name;
}



// Mem-resident phi operands are handled by the pre-step-3 pass below (spill
// the phi result to slot-resident, materialise at-use via SpilledPhiLower).


// The spiller's register classes. MASK (the AVX-512 opmasks, k1..k7) is budgeted by the sweep
// like the others; the loop-residency and transit heuristics are GPR / XMM tuning and leave a
// mask to the sweep's farthest-next-use eviction.
enum class RegClass : uint8_t { GPR, XMM, MASK };

inline RegClass classifyVreg(VReg v, const Function* fn) {
    if (InstrAccess::isXmmVirtual(v, fn)) return RegClass::XMM;
    if (InstrAccess::isMaskVirtual(v, fn)) return RegClass::MASK;
    return RegClass::GPR;
}

inline const char* regClassName(RegClass c) {
    switch (c) {
        case RegClass::GPR:  return "gpr";
        case RegClass::XMM:  return "xmm";
        case RegClass::MASK: return "mask";
    }
    throw std::logic_error("regClassName: a register class out of range");
}

// The register file a class's values live in.
inline RegCls fileOf(RegClass c) {
    switch (c) {
        case RegClass::GPR:  return RegCls::Gpr;
        case RegClass::XMM:  return RegCls::Vec;
        case RegClass::MASK: return RegCls::Mask;
    }
    throw std::logic_error("fileOf: a register class out of range");
}

constexpr size_t kNumSpillClasses = 3;
inline size_t classIndex(RegClass c) { return static_cast<size_t>(c); }

// Phi/COPY congruence classes: one accumulating variable is one class however
// many SSA names it wears. `repOf` maps every member to its class
// representative; values in no class are simply absent.
//
// Shared by the two passes that make a WHOLE-LIVE-RANGE memory-residency
// decision (computeMemPinCandidates and the cost model in run()), because for
// both of them the class is the unit whether they ask for it or not: the phi
// congruence slot classes below propagate residency across a web, so parking
// one member parks all of them (pricing one member's references in a cold
// block would then pay the whole web's references in the hot loop).
//
// `joinCopies` is where the two callers legitimately differ, and it is not a
// preference. computeMemPinCandidates needs COPY in the web: this runs AFTER
// CssaIsolate, which makes the phi web conventional by inserting exactly those
// copies (`upd = ADD phi, x` then `cp = COPY upd`, with `cp` as the phi input),
// so uniting only phi operands leaves the ADD's def outside the class and every
// class reads as "def is not a self-update". The COST MODEL must NOT: it treats
// a reference inside a class as free, and that is only true where the two ends
// share a SLOT -- which the phi slot classes below arrange for a phi and its
// sources, and for nothing else. Charging a COPY as free and then paying it
// turns it into a slot-to-slot round trip.
void buildCongruenceClasses(CFG& cfg, bool joinCopies,
                            std::unordered_map<VReg, VReg>& repOf) {
    repOf.clear();
    std::unordered_map<VReg, VReg> parent;
    std::function<VReg(VReg)> find = [&](VReg v) -> VReg {
        auto it = parent.find(v);
        if (it == parent.end()) return v;
        VReg r = find(it->second);
        it->second = r;
        return r;
    };
    auto unite = [&](VReg a, VReg b) {
        VReg ra = find(a), rb = find(b);
        if (ra != rb) parent[rb] = ra;
    };
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& I : blk->irBlock->instructions) {
            if (I.op == OpRegistry::PHI) {
                VReg d = InstrAccess::getDef(I);
                if (!x64::isVirtualReg(d)) continue;
                for (VReg a : I.callArgs)
                    if (x64::isVirtualReg(a)) unite(d, a);
                continue;
            }
            if (VReg s = joinCopies ? InstrAccess::copySource(I) : NO_REG; s != NO_REG) {
                VReg d = InstrAccess::getDef(I);
                if (x64::isVirtualReg(d) && x64::isVirtualReg(s)) unite(d, s);
            }
        }
    }
    for (auto& [v, _] : parent) { (void)_; repOf[v] = find(v); }
}

// Which congruence classes a loop READ-MODIFY-WRITES, and in which loops.
//
// One function because two decisions need exactly this quantity and must not
// drift: the mem-pin candidate test (a value is pinnable to memory only if it
// is updated in place inside a loop) and the across-call victim rank (a value
// the loop only READS is cheap to leave in memory; one it updates is not).
//
// `classOut` is the joinCopies congruence map, handed back because both callers
// also need it for their own class lookups and rebuilding it would be a second
// walk of the function.
//
// The IR is TWO-ADDRESS: `ADD_RR rd, rs1` means `rd = rd + rs1`, so an
// accumulator's read IS its rd and there is no same-class USE to look for.
// `isReadModifyWrite` is the authority on that shape -- searching the use list
// instead matches nothing.
static void computeInLoopUpdateClasses(
        CFG& cfg,
        std::unordered_map<VReg, VReg>& classOut,
        std::unordered_map<VReg, std::unordered_set<const LoopInfo*>>& updateLoopsOut) {
    buildCongruenceClasses(cfg, /*joinCopies=*/true, classOut);
    // A vreg with no congruence entry is NOT treated as its own class: both
    // callers read "absent from the map" as "not a tracked variable" and skip.
    auto classOf = [&](VReg v) -> VReg {
        if (!x64::isVirtualReg(v)) return NO_REG;
        auto it = classOut.find(v);
        return it == classOut.end() ? NO_REG : it->second;
    };
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& I : blk->irBlock->instructions) {
            if (I.op == OpRegistry::PHI) continue;
            if (!isReadModifyWrite(I.op)) continue;
            const VReg dClass = classOf(InstrAccess::getDef(I));
            if (dClass == NO_REG) continue;
            updateLoopsOut[dClass].insert(blk->loop);
        }
    }
}

// First index in the FUNCTION ENTRY block past the prologue prefix
// (PUSH RBP / SUB RSP / LEA RBP / ALLOC_LOCALS / SCOPE_BEGIN). A store
// to [RBP-offset] must not precede the LEA that establishes RBP, so the
// store-after-def for a parameter (which has no IR def) goes here, not
// at index 0. CC-lowering later inserts the `MOV paramVreg, paramReg`
// loads ahead of any non-prologue instruction, so the parameter vreg is
// materialized before this store reads it.
// The registers of `file` an `#asm` block takes from the values live across it: its pins and
// clobbers (a gemm kernel clobbers all sixteen XMMs).
static uint32_t asmReserved(const AsmBlockPayload& pl, RegCls file) {
    return static_cast<uint32_t>(pl.pinned().onlyFile(file).count());
}

size_t afterEntryPrologue(BasicBlock* bb) {
    size_t p = 0;
    for (; p < bb->instructions.size(); ++p) {
        const Instruction& I = bb->instructions[p];
        if (I.op == Op::PUSH_R) continue;
        if (I.op == Op::SUB_RI && I.rd == physGpr(x64::RSP)) continue;
        if (I.op == Op::LEA_R && I.rd == physGpr(x64::RBP)) continue;
        if (I.op == OpRegistry::ALLOC_LOCALS) continue;
        if (I.op == OpRegistry::SCOPE_BEGIN) continue;
        break;
    }
    return p;
}

// Insertion point at a block's tail, before its EARLIEST terminator.
//
// Not "before the trailing run of terminators". A connect reload serves an
// out-edge, so it has to be in effect on every edge that leaves the block, and
// anything placed at or after the FIRST branch is skipped when that branch is
// taken. Landing on one edge only is invisible in the common case, because the
// terminators really are contiguous at the end and the two definitions agree.
//
// They stop agreeing as soon as another pass inserts into the tail. Drop
// elaboration deliberately places a region-exit drop AFTER a preceding Jcc, to
// target the fall-through edge alone, which leaves `Jcc ; <drop> ; jmp`. A
// backward run-scan stops at the drop and returns a position after the Jcc, so
// every reload for this block would go onto the fall-through edge only (e.g. a
// loop-carried value reloaded only on the loop-exit edge, garbage on the next
// iteration).
//
// Scanning for the earliest terminator is identical on well-formed tails and
// correct on interleaved ones. A reload that ends up on an edge that did not need
// it is a dead load into an unused vreg, which is the trade this pass already
// accepts for unsplit critical edges.
size_t tailInsertPos(BasicBlock* bb) {
    return InstrAccess::firstTerminatorPos(bb->instructions);
}

} // anonymous namespace

// ============================================================================
// Belady-MIN spilling on SSA — implementation.
//
// Structure (Braun & Hack, CC 2009 §4; Hack thesis ch.4):
//
//  1. Loop pre-scan: for every loop L, usedInLoop(L) = the values read by
//     some instruction in L, plus the phi results at L's header (the
//     loop-iteration values). This drives the *conservative* entry set
//     for a loop header — see step 2.
//
//  2. Forward RPO sweep, per block B:
//       - Wentry(B):
//           · entry block        → live-in (params / captures), trimmed to k.
//           · loop header        → CONSERVATIVE: usedInLoop ∩ liveIn(B),
//             trimmed to k. Every other live-in value (the "transit-through"
//             values + the overflow) is marked spilled — it stays in memory
//             throughout the loop and is reloaded only where it's actually
//             used. Phi inputs at the header are handled per-edge by `connect`
//             and are neither kept nor marked here. Because Wentry(header) is
//             decided conservatively, the back-edge never needs to "put back"
//             a value the body evicted — there is nothing to reconcile.
//           · ordinary join      → intersection of (visited) predecessors'
//             Wexit, trimmed to k.
//         A value removed by the trim, or excluded from a header's Wentry,
//         is recorded in `spilled` (it now lives in memory; a store is
//         emitted in step 3).
//       - MIN sweep over the instructions: a use whose value isn't in W
//         gets a RELOAD (and the value is recorded `spilled`); a def, or a
//         reload, that overflows k evicts the value with the farthest next
//         use (recorded `spilled`, removed from W — *no store emitted here*,
//         see step 3). Phis just add their result to W.
//       - Wexit(B) := W.
//
//  3. STORE-after-def: every value in `spilled` gets exactly ONE store,
//     placed immediately after its (single, SSA) definition — for a
//     parameter / hidden-return-ptr with no IR def, at the top of the
//     entry block. The def dominates every use, hence every reload, so
//     the slot is always defined when read. (This is the "spill-everywhere
//     store side" — vanilla MIN puts the store at the eviction point, but
//     that extends the value's register-live-range by one instruction and
//     breaks the chordal-coloring `clique = peak-pressure` invariant. After
//     the post-spill SSA reconstruction (step 5) this placement is
//     equivalent for the colorer and never an issue for branchy CFGs.)
//
//  4. `connect`: for every CFG edge p→s, every value the *successor* expects
//     resident on that edge — Wentry(s) (minus s's phi results) plus the
//     phi inputs flowing in from p — that p did *not* leave resident
//     (∉ Wexit(p)) gets a RELOAD on the edge (at p's tail). This is the one
//     uniform reconciliation step; it subsumes the loop back-edge case, the
//     phi-input case, and the ordinary merge case. (Critical edges aren't
//     split here yet — the reload then executes on p's other out-edge too,
//     where it's a dead load into an unused vreg; harmless.)
//
//  Post-spill IR is NOT yet strict SSA (a value can have one IR def + N
//  reloads). Step 5 then reconstructs SSA over the
//  `spilled` set so the interference graph the chordal colorer sees has
//  `max clique = peak register pressure`.
// ============================================================================

// ONE fputs per line. Per-function CFG work runs on the compile pool, so a
// line printed piecewise (header, one fprintf per live vreg, newline) can
// interleave with another function's INSIDE the line, and each fragment looks
// well-formed. Same fix as CFG::print and cfg_debug_print_bitvec: build the
// line, emit it once.
//
// `calleeLive < 0` omits that field, which is the only thing the two
// PHORM_PRESSURE_TRACE call sites disagree about; templated on the container
// because one holds a vector and the other a VRegSet.
template <typename LiveSet>
static void tracePressurePoint(const Function* fn, CFGBlock* B,
                               const std::string& at, size_t gprLive,
                               int calleeLive, const LiveSet& live) {
    std::string s = "[PRESSURE] ";
    s += fn ? fn->name.c_str() : "?";
    s += " @ ";
    s += blockId(B);
    s += "[" + at + "] gpr_live=" + std::to_string(gprLive);
    if (calleeLive >= 0) s += " callee_live=" + std::to_string(calleeLive);
    s += " : ";
    // Each live value by WHAT it is, not just its number: a peak is only
    // actionable once its members can be told apart (an IV, a hoisted base, a
    // value merely passing through). Trace-only, so the def scan's cost is moot.
    // Per value: its def, where that def is, and whether this loop reads it -- a
    // value defined outside and never read inside is TRANSIT, which the spiller
    // keeps out of the loop's registers (the shared model's transit discount).
    const LoopInfo* L = B ? B->loop : nullptr;
    for (VReg v : live) {
        s += "v"; s += std::to_string(static_cast<int>(v.num()));
        const Instruction* def = nullptr;
        const BasicBlock* defBlk = nullptr;
        if (fn)
            for (const auto& bb : fn->blocks)
                if (bb)
                    for (const Instruction& in : bb->instructions)
                        if (InstrAccess::getDef(in) == v) { def = &in; defBlk = bb.get(); }
        std::string d = def ? renderInstr(*def) : std::string("param/entry");
        const size_t cut = d.find("  ;");
        if (cut != std::string::npos) d.resize(cut);
        bool defInLoop = false;
        const Instruction* firstUse = nullptr;
        const CFGBlock* firstUseBlk = nullptr;
        if (L)
            for (CFGBlock* lb : L->blocks) {
                if (!lb || !lb->irBlock) continue;
                if (lb->irBlock == defBlk) defInLoop = true;
                for (const Instruction& in : lb->irBlock->instructions) {
                    if (firstUse) break;
                    VRegList u;
                    InstrAccess::getAllUses(in, u);
                    for (VReg x : u)
                        if (x == v) { firstUse = &in; firstUseBlk = lb; }
                }
            }
        s += "=<" + d + ">";
        s += defInLoop ? "{local" : (defBlk ? "{inv" : "{param");
        if (!firstUse) {
            s += ",TRANSIT} | ";
        } else {
            // The READER, so a value that should have died shows what keeps it.
            std::string u = renderInstr(*firstUse);
            const size_t ucut = u.find("  ;");
            if (ucut != std::string::npos) u.resize(ucut);
            s += ",used by <" + u + "> in " + blockId(firstUseBlk) + "} | ";
        }
    }
    s += "\n";
    std::fputs(s.c_str(), stderr);
}

// ---- BeladySpiller::run's setup: what it reads off the function before the sweep ----

// Critical edges reaching the spiller (trace only). connect places an edge's coupling code at
// the predecessor's tail, so on a critical edge it runs on EVERY out-edge of the predecessor --
// on a loop latch, every iteration. Counted here, and each loop-EXIT one named, because that
// is where a value kept out of a loop is restored.
static void traceCriticalEdges(const CFG& cfg) {
    size_t critical = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || blk->successors.size() < 2) continue;
        for (CFGBlock* S : blk->successors) {
            if (!S || S->predecessors.size() < 2) continue;
            ++critical;
            const bool exits = blk->loop && !blk->loop->contains(S);
            if (exits)
                CFG_DEBUG_PRINT("BeladySpill", "  critical loop-exit edge %s->%s (loop %s)\n",
                                blockId(blk.get()).c_str(), blockId(S).c_str(),
                                blockId(blk->loop->header).c_str());
        }
    }
    CFG_DEBUG_PRINT("BeladySpill", "%s: %zu critical edge(s) on entry\n",
                    cfg.function ? cfg.function->name.c_str() : "?", critical);
}

// PROVEN trip counts, taken while the IR is still strict SSA (the sweep rewrites it). Step
// 3.7 displaces a transit value only for a loop whose count it can prove: a static frequency
// estimate rated strfind's needle loop at 8 iterations per entry, where a mismatch really
// leaves after ~1, and a displacement priced on it cost 14%.
static std::unordered_map<const LoopInfo*, int64_t> provenLoopTrips(CFG& cfg, AnalysisManager& am) {
    std::unordered_map<const LoopInfo*, int64_t> provenTrips;
    if (!kSpillHoistFreeConstants.asBool() || !kScev.asBool()) return provenTrips;
    auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);
    if (!sev) return provenTrips;
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L || !L->header) continue;
        const Scev* btc = sev->getBackedgeTakenCount(L);
        if (ScalarEvolution::isConstant(btc) && btc->constVal >= 0)
            provenTrips[L] = btc->constVal + 1;
    }
    return provenTrips;
}

// The seats a class keeps for its values confined to callee-saved registers: what sizes its
// callee-saved sub-budget. k less every register a site that leaves the class a seat takes.
//
// A site leaving NO seat (a SysV call for the vector values, which has no callee-saved XMM;
// any call for the opmasks; an `#asm` block reserving every allocatable register) confines
// nothing: the sweep sends everything crossing it to memory there (sweepInstr's per-site
// rule), so it takes no seat from the values held across the others. Counted, it would zero the
// budget and send every value crossing any site to memory for its whole range.
//
// Per-callee clobber masks (PHORM_IPA_CLOBBER), GPRs only. These change the SIZE of the
// callee-saved sub-budget, NOT membership of acrossCallGpr.
//
// The distinction is load-bearing and getting it wrong is a pressure REGRESSION.
// acrossCallGpr does double duty: it is the set of values confined to callee-saved
// seats, AND the candidate set the cold/transit machinery is allowed to consider
// (cold-use-drop, cold-victim and spare-encl-hot-transit are all gated on membership).
// Dropping refined values from it to relax the seat constraint silently disables the
// second job: values read only inside a rarely-taken guard stay register-resident
// across the whole hot loop, ADDING pressure where it is already highest.
//
// So keep every across-call value in the set, and widen the budget instead: seats lost
// to a call are the registers it actually clobbers, not the whole ABI volatile set. The
// UNION over the crossed calls is the sound scalar here -- it is the worst case for any
// single value being counted, which is what a shared budget has to model.
//
// An `#asm` pin takes a seat away from the SAME values this sub-budget is for: a value
// live across the block cannot use a register the block pins or clobbers. Budgeting
// against the larger number leaves one value too many resident, and the colourer then
// reports "15 of 15 unavailable" with a saturated file.
//
// The seats lost are the UNION of what the crossed calls clobber and what the asm blocks
// pin, not a sum with the caller-saved pins skipped. Skipping them assumes the calls have
// already taken every volatile register, which per-callee masks undo: a loop calling a
// small leaf loses only three volatiles to it, so an asm block's volatile pins must be
// counted too.
//
// Counted over the whole function, because a pin is occupied from its marshal to its
// block and this budget is a whole-function scalar. The same adjustment the
// loop-rotation gate makes for the same reason (irgen_stmts.cpp asmPinPressure).
// The frame registers, never allocatable here.
constexpr PhysRegSet kFrameGprs{physGpr(x64::RBP), physGpr(x64::RSP)};

// How many of class `c`'s k allocatable registers `regs` holds: the GPRs less the frame
// registers, the vector registers below k, the opmasks k1..k7 (colour n is k(n+1)).
static uint32_t allocatableIn(const PhysRegSet& regs, RegClass c, uint32_t k) {
    switch (c) {
        case RegClass::GPR:
            return static_cast<uint32_t>((regs.onlyFile(RegCls::Gpr) - kFrameGprs).count());
        case RegClass::XMM:
            return static_cast<uint32_t>((x64::vecColorsOf(regs) & ColorSet::below(k)).count());
        case RegClass::MASK: {
            uint32_t n = 0;
            for (uint32_t col = 0; col < k; ++col)
                if (regs.contains(physMask(static_cast<int>(col + 1)))) ++n;
            return n;
        }
    }
    throw std::logic_error("allocatableIn: a register class out of range");
}

// The registers of class `c` a value crossing a site that takes `lost` may still hold: k less
// those of them it loses.
static uint32_t crossingSeats(PhysRegSet lost, RegClass c, uint32_t k) {
    const uint32_t n = allocatableIn(lost, c, k);
    return k > n ? k - n : 0u;
}

// The registers of class `c` a value live across `I` may still hold: k less those `I` takes
// from it. An `#asm` block takes its pins and clobbers of the file; a confining site
// (isCalleeConfiningSite) the registers of the file it destroys, at a call those its callee
// really writes (siteClobbers, the colourer's own answer); any other instruction none here.
static uint32_t siteSeats(const Function* fn, const Instruction& I, RegClass c, uint32_t k,
                          AnalysisManager& am) {
    if (const AsmBlockPayload* pl = fn ? fn->asmPayloadOf(I) : nullptr) {
        const uint32_t reserved = asmReserved(*pl, fileOf(c));
        return k > reserved ? k - reserved : 0u;
    }
    if (!isCalleeConfiningSite(fn, I, fileOf(c), k)) return k;
    const PhysRegSet lost = siteClobbers(fn, I, am, fileOf(c));
    const uint32_t seats = crossingSeats(lost, c, k);
    CFG_DEBUG_PRINT("SiteSeats", "  %s: %s `%s` leaves %u of %u seats\n", fn ? fn->name.c_str() : "?",
                    c == RegClass::GPR ? "gpr" : c == RegClass::XMM ? "vec" : "mask",
                    renderInstr(I).c_str(), seats, k);
    return seats;
}

// The seats of class `c` the function's calls leave its confined values: k less every register
// some site's crossers lose (computeAcrossCallClobberMasks, per value), or the whole
// caller-saved set when no value crosses a site the masks can name.
static uint32_t calleeSeatsOf(CFG& cfg, AnalysisManager& am, const Function* fn, RegClass c, uint32_t k) {
    PhysRegSet calls;
    std::unordered_map<VReg, PhysRegSet> ipaClobber;
    computeAcrossCallClobberMasks(cfg, am, fileOf(c), ipaClobber, false, nullptr);
    if (ipaClobber.empty()) {
        calls = x64::kCallerSavedRegs.onlyFile(fileOf(c));
    } else {
        for (const auto& [vr, m] : ipaClobber) { (void)vr; calls |= m; }
    }
    PhysRegSet lost;
    if (allocatableIn(calls, c, k) < k) lost |= calls;
    if (fn)
        for (const auto& pl : fn->asmBlockPayloads)
            if (asmReserved(pl, fileOf(c)) < k) lost |= pl.pinned().onlyFile(fileOf(c));
    const uint32_t seats = crossingSeats(lost, c, k);
    CFG_DEBUG_PRINT("SiteSeats", "%s: %s callee seats %u of %u (%s; %zu crossing value(s))\n",
                    fn ? fn->name.c_str() : "?", c == RegClass::GPR ? "gpr" : c == RegClass::XMM ? "vec" : "mask",
                    seats, k, ipaClobber.empty() ? "no value crosses a refinable site: the ABI set"
                                                 : "the union of the crossed sites' clobbers",
                    ipaClobber.size());
    return seats;
}

// The hard forbids of the values of `file` live across sites whose clobbers are narrower than
// the caller-saved set (computeAcrossCallClobberMasks with hardSitesOnly), as colours within
// `all`, added to `crossLost`. A value crossing a whole-set site is only steered to
// callee-saved (the colourer may still seat it in a volatile and spill around the call), so it
// takes nothing here; one crossing only narrower sites is FORBIDDEN their registers. Unless,
// with the colours `crossLost` already holds for it, they leave it none: the colourer keeps
// such a value must-callee as under the ABI set (refinementLeavesSeat), and so does this.
static void addCrossingClobberColours(CFG& cfg, AnalysisManager& am, const Function* fn, RegCls file,
                                      ColorSet all, std::unordered_map<VReg, ColorSet>& crossLost) {
    std::unordered_map<VReg, PhysRegSet> hardClobber;
    computeAcrossCallClobberMasks(cfg, am, file, hardClobber, true, nullptr);
    const bool useRspColours = fn && fn->useRspAddressing;
    for (const auto& [vr, m] : hardClobber) {
        const ColorSet lost = (file == RegCls::Gpr ? x64::gprColorsOf(m, useRspColours) : x64::vecColorsOf(m)) & all;
        const auto prior = crossLost.find(vr);
        if (!refinementLeavesSeat(lost, prior == crossLost.end() ? ColorSet{} : prior->second, all)) {
            CFG_DEBUG_PRINT("BeladySpill", "%s: crossing-fit %s v%u kept must-callee: phys=0x%08x leaves no colour\n",
                            fn ? fn->name.c_str() : "?", file == RegCls::Gpr ? "gpr" : "vec", vr.num(),
                            m.fileMask(file));
            continue;
        }
        if (!lost.empty()) crossLost[vr] |= lost;
        CFG_DEBUG_PRINT("BeladySpill", "%s: crossing-fit %s v%u loses phys=0x%08x colours=0x%08x\n",
                        fn ? fn->name.c_str() : "?", file == RegCls::Gpr ? "gpr" : "vec", vr.num(),
                        m.fileMask(file), lost.bits);
    }
}

// The colours each GPR value may NOT hold (nonzero entries only): what every site it crosses
// clobbers, the union the colourer forbids it. One register serves a value's whole range, so
// a value crossing a call somewhere loses that call's registers at every point it is live,
// and the sub-budget does not model that. Measured at -O0: an inner loop with a `%` holds
// thirteen values barred from RAX / RDX (the idiv), seven of them also from R8-R10 / RCX (a
// call after the loop); no site sees more than its budget, yet the thirteen have twelve
// registers between them.
//
// Only HARD forbids count (hardSitesOnly): a value crossing a full-clobber call is merely
// steered to callee-saved, and the colourer may still seat it in a volatile and spill around
// the call (markIfCallerSaved). Counting those evicts values the colourer could seat;
// taking the WHOLE union and dropping a full one would lose the hard forbid of a reloaded
// piece that crosses only the refined sites.
static std::unordered_map<VReg, ColorSet> crossingLostColours(CFG& cfg, AnalysisManager& am,
                                                              const Function* fn,
                                                              ColorSet allGprColours,
                                                              const SsaLivenessResult& live,
                                                              const RegionalLivenessResult* regional,
                                                              uint32_t kGpr) {
    static const bool crossingFit = kSpillCrossingFit.asBool();
    std::unordered_map<VReg, ColorSet> crossLost;
    if (!crossingFit) return crossLost;
    addCrossingClobberColours(cfg, am, fn, RegCls::Gpr, allGprColours, crossLost);
    const bool useRspColours = fn && fn->useRspAddressing;
    // An #asm block's pins: the colourer forbids them to every value crossing the block
    // (computeForbiddenGprColors), and implicitDefs cannot see a payload, so without this the
    // fit would leave one value more resident than the registers its crossers may use ("15 of
    // 15 unavailable"). Not a block reserving every allocatable register: the per-site rule
    // already sends its crossers to memory there (calleeSeatsOf's rule).
    forEachAsmBlock(cfg, [&](CFGBlock& blk, size_t i, const AsmBlockPayload& pl) {
        if (asmReserved(pl, RegCls::Gpr) >= kGpr) return;
        const ColorSet pins = x64::gprColorsOf(pl.pinned(), useRspColours) & allGprColours;
        if (pins.empty()) return;
        forEachLiveAcross(live, regional, &blk, i, [&](VReg v) {
            if (!x64::isVirtualReg(v) || classifyVreg(v, fn) != RegClass::GPR) return;
            crossLost[v] |= pins;
            CFG_DEBUG_PRINT("BeladySpill", "%s: crossing-fit v%u loses asm pins colours=0x%04x at %s[%zu]\n",
                            fn ? fn->name.c_str() : "?", v.num(), pins.bits, blockId(&blk).c_str(), i);
        });
    });
    // And each pin's own window, from its marshal to the block and from the block to its
    // read-out: the colourer forbids a pin's register to every value alive there, not only to
    // those live across the block. Without it a value alive between the marshals took a seat
    // the colourer then refused it (blas_kernels.sup_rv_*, seven pins at k=14: "14 of 14
    // unavailable", 2026-12-14).
    forEachAsmPinWindowValue(cfg, live, regional, useRspColours, [&](VReg v, ColorSet pins) {
        if (!x64::isVirtualReg(v) || classifyVreg(v, fn) != RegClass::GPR) return;
        const ColorSet lost = pins & allGprColours;
        if (lost.empty()) return;
        crossLost[v] |= lost;
        CFG_DEBUG_PRINT("BeladySpill", "%s: crossing-fit v%u loses an asm pin's window colours=0x%04x\n",
                        fn ? fn->name.c_str() : "?", v.num(), lost.bits);
    });
    CFG_DEBUG_PRINT("BeladySpill", "%s: crossing-fit %zu value(s) with lost colours\n",
                    fn ? fn->name.c_str() : "?", crossLost.size());
    return crossLost;
}

// Seats a value's own operands bar it from: an IDIV divisor cannot be RAX or RDX, a
// CALL_INDIRECT target cannot be a parameter register. The colourer seats a value at
// its def (or reload) around the values already resident, so with |W| == k-1 the one
// seat left may be exactly the barred one. Measured on SysV's 14 GPRs: a `% 23` divisor
// defined beside 13 resident values found RDX free and RAX/RDX forbidden. Read from
// inphorm::operandConstraints, the table the colourer's FORBID_OPERAND mask comes from.
static std::unordered_map<VReg, uint32_t> operandForbidSeatsOf(const CFG& cfg, const Function* fn, uint32_t kXmm) {
    std::unordered_map<VReg, uint32_t> operandForbidSeats;
    std::unordered_map<VReg, PhysRegSet> physForbid;
    // The vector registers counted here: 0..15. D7's 16..31 (a value held below 16) are the
    // set-fit's (setFits over crossLost), which knows the other residents may take them; as a
    // seat count against k they would evict whenever sixteen values are resident.
    PhysRegSet vecSeats;
    for (uint32_t hw = 0; hw < kXmm && hw < x64::NUM_XMM_REGS; ++hw) vecSeats.add(physVec(static_cast<int>(hw)));
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& I : blk->irBlock->instructions) {
            const inphorm::OperandConstraints C = inphorm::operandConstraints(I.core());
            auto note = [&](VReg v, const inphorm::OperandConstraint& oc) {
                if (!x64::isVirtualReg(v)) return;
                const RegClass c = classifyVreg(v, fn);
                if (c == RegClass::MASK) return;   // no operand rule bars a mask register
                const PhysRegSet m = c == RegClass::XMM ? oc.forbidden.onlyFile(RegCls::Vec) & vecSeats
                                                        : oc.forbidden.onlyFile(RegCls::Gpr);
                if (!m.empty()) physForbid[v] |= m;
            };
            note(I.rd, C.rd); note(I.rs1, C.rs1); note(I.rs2, C.rs2);
        }
    }
    for (const auto& [v, m] : physForbid) {
        // The frame registers are never allocatable here (as allocatableIn).
        const uint32_t n = static_cast<uint32_t>((m - kFrameGprs).count());
        if (n) operandForbidSeats[v] = n;
    }
    return operandForbidSeats;
}

// A register class's callee-saved constraint: the values confined to callee-saved registers
// (collectCalleeConfined), and how many such registers the class has for them (calleeSeatsOf).
// `bound` is what the seats are counted against: the confined values that cross a call that
// binds them. One crossing cold calls alone is saved around those (emitSpillAroundCall) and may
// sit in any register. `confined`, all of them, is the candidate set of the cold/transit rules.
// No bound value: nothing to enforce. With some, zero seats is a real budget.
struct CalleeSeats { VRegSet confined; VRegSet bound; uint32_t seats = 0; };

// The budget the pressure model checks a class's bound values against.
static uint32_t pressureBudgetOf(const CalleeSeats& cs) {
    return cs.bound.empty() ? kNoPressureBudget : cs.seats;
}

// What a site leaves the values crossing it in registers: per class its seats (siteSeats), and
// whether a vector wider than an xmm keeps none -- no register keeps an upper half across an ABI
// call (Win64 saves only xmm6-15's low 128 bits), nor across a VZEROUPPER. `binds`: it leaves
// some class fewer than its k, or a wide value nothing.
struct SiteSeats {
    std::array<uint32_t, kNumSpillClasses> seats{};
    bool wideKeepsNone = false;
    bool binds = false;
};

// A call that runs less often than its innermost loop iterates (a rarely taken arm, such as a
// vector loop's far-argument lane call) binds nothing: the fallback brackets whatever crosses it,
// a save and a restore on that arm alone (emitSpillAroundCall), and neither an eviction there nor
// a drop at the loop's header beats that. Evicted, a value would come back on the hot path: a
// reload there, or a constant recomputed in a new name that the join reconciles on the hot edge
// (sin_f64: sixteen broadcast constants in all 32 zmm permuted every iteration). An #asm block
// has no bracket, so it binds wherever it runs. The iterations are loopIterations, not the
// header's frequency: at -O0 a header comparison bracketed a call made on every iteration and
// saved and restored each invariant around it. Whether the call also holds its crossers to
// callee-saved registers elsewhere is bindsItsCrossers' question, with a colder threshold.
// Reads BlockFrequencyAnalysis, run by the caller.
static bool bracketedColdCall(const Function* fn, const CFGBlock* B, const Instruction& I) {
    if (fn && fn->asmPayloadOf(I)) return false;
    const LoopInfo* L = B ? B->loop : nullptr;
    if (!L || !L->header) return false;
    const uint64_t iterations = loopIterations(L);
    const bool cold = BlockFrequencyAnalysis::runsMoreOften(iterations, L->backEdgeSources.size(),
                                                            BlockFrequencyAnalysis::freq(B), 1);
    CFG_DEBUG_PRINT("SiteSeats", "  %s: call in #%zu at %llu, loop #%zu iterates %llu: %s\n",
                    fn ? fn->name.c_str() : "?", B->id,
                    static_cast<unsigned long long>(BlockFrequencyAnalysis::freq(B)), L->header->id,
                    static_cast<unsigned long long>(iterations), cold ? "bracketed" : "binds");
    return cold;
}

static SiteSeats seatsAtSite(const Function* fn, const CFGBlock* B, const Instruction& I,
                             const std::array<uint32_t, kNumSpillClasses>& k, AnalysisManager& am) {
    SiteSeats s;
    for (size_t c = 0; c < kNumSpillClasses; ++c) s.seats[c] = k[c];
    if (bracketedColdCall(fn, B, I)) return s;
    for (RegClass c : {RegClass::GPR, RegClass::XMM, RegClass::MASK}) {
        const size_t ci = classIndex(c);
        s.seats[ci] = siteSeats(fn, I, c, k[ci], am);
        if (s.seats[ci] < k[ci]) s.binds = true;
    }
    s.wideKeepsNone = fn && fn->holdsWideVectors() &&
                      (InstrAccess::clobbersCallerSavedVectors(I) || InstrAccess::clobbersYmmUpperHalves(fn, I));
    if (s.wideKeepsNone) s.binds = true;
    return s;
}

// Per loop: per class, whether a site inside leaves the class no seat, and whether one leaves a
// vector wider than an xmm none (seatsAtSite). A value held through such a loop keeps no register
// across it: the sweep's per-site rule sends it to memory there.
struct LoopSeatless {
    std::array<bool, kNumSpillClasses> cls{};
    bool wide = false;
};
using LoopSeatlessMap = std::unordered_map<const LoopInfo*, LoopSeatless>;

static LoopSeatlessMap seatlessLoops(CFG& cfg, const Function* fn,
                                     const std::array<uint32_t, kNumSpillClasses>& k, AnalysisManager& am) {
    LoopSeatlessMap m;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->loop) continue;
        for (const Instruction& I : blk->irBlock->instructions) {
            const SiteSeats ss = seatsAtSite(fn, blk.get(), I, k, am);
            if (!ss.binds) continue;
            for (const LoopInfo* L = blk->loop; L; L = L->parent) {
                LoopSeatless& ls = m[L];
                for (size_t c = 0; c < kNumSpillClasses; ++c)
                    if (ss.seats[c] == 0) ls.cls[c] = true;
                if (ss.wideKeepsNone) ls.wide = true;
            }
        }
    }
    return m;
}

// Whether loop `L` holds a site leaving class `c` no seat.
static bool seatlessIn(const LoopSeatlessMap& m, const LoopInfo* L, RegClass c) {
    const auto it = L ? m.find(L) : m.end();
    return it != m.end() && it->second.cls[classIndex(c)];
}

// Would the sweep's per-site rule evict anything? A site leaving a class s seats holds at most s
// of the values crossing it in registers, whatever the total pressure, so the fast path's
// "nothing exceeds k, so nothing is evicted" holds only where every site's crossers fit:
// otherwise a double crossing a SysV call, or a parameter crossing a block that reserves every
// GPR, reaches the colourer with no register to keep it.
static bool siteCrossersOverBudget(CFG& cfg, const Function* fn, AnalysisManager& am,
                                   const SsaLivenessResult& live, const RegionalLivenessResult* regional,
                                   const std::array<uint32_t, kNumSpillClasses>& k) {
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        const auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const SiteSeats ss = seatsAtSite(fn, blk.get(), ins[i], k, am);
            if (!ss.binds) continue;
            std::array<uint32_t, kNumSpillClasses> cross{};
            bool wide = false;
            forEachLiveAcross(live, regional, blk.get(), i, [&](VReg v) {
                if (!x64::isVirtualReg(v)) return;
                const RegClass c = classifyVreg(v, fn);
                if (c == RegClass::XMM && ss.wideKeepsNone && widerThanXmm(fn->typeOf(v).bytes)) {
                    wide = true;
                    return;
                }
                ++cross[classIndex(c)];
            });
            if (wide) return true;
            for (size_t c = 0; c < kNumSpillClasses; ++c)
                if (cross[c] > ss.seats[c]) return true;
        }
    }
    return false;
}

// The low-pressure fast path's scan: peak register demand per class, and whether it can
// exceed a budget anywhere: k, a class's callee-saved sub-budget, or a site's seats. `k` is
// each class's register count; the vector demand is judged against `kScanXmm`.
struct LowPressureScan { bool low; uint32_t peakGpr, peakXmm; };
static LowPressureScan scanLowPressure(CFG& cfg, const Function* fn, AnalysisManager& am,
                                       const SsaLivenessResult* liveness,
                                       const RegionalLivenessResult* regional,
                                       const std::array<uint32_t, kNumSpillClasses>& k, uint32_t kScanXmm,
                                       const std::array<CalleeSeats, kNumSpillClasses>& callee) {
    static const bool ptrace = kPressureTrace.asBool();
    // The per-point peak-pressure walk is the shared model
    // (analyses/register_pressure.h) -- belady is its authoritative client.
    // Policy = whole function, each class's callee-saved sub-budget over its bound values,
    // def-at-point on, early-exit on the provably-no-spill fast path.
    const CalleeSeats& cg = callee[classIndex(RegClass::GPR)];
    const CalleeSeats& cx = callee[classIndex(RegClass::XMM)];
    const CalleeSeats& cm = callee[classIndex(RegClass::MASK)];
    PressureBudget bud{ k[classIndex(RegClass::GPR)], kScanXmm, pressureBudgetOf(cg),
                        k[classIndex(RegClass::MASK)], pressureBudgetOf(cx), pressureBudgetOf(cm) };
    PressurePolicy pol;
    pol.calleeGpr = &cg.bound;
    pol.calleeXmm = &cx.bound;
    pol.calleeMask = &cm.bound;
    pol.addDefAtPoint = true;
    // Early exit is a SPEED optimization for the "is this function provably spill-free"
    // question: the walk stops the instant either class exceeds k, because the answer is
    // already no. Under pressure-trace that is the wrong trade -- the walk would stop at
    // the FIRST over-budget point (typically in `entry`) and never reach the loop body the
    // trace is for, so tracing pays for the full walk.
    pol.earlyExitOverBudget = !ptrace;
    if (ptrace) {
        pol.onPoint = [&](const PressurePoint& pt) {
            // Every point over the Win64 caller-saved budget (7) forces a
            // callee-saved color; dump the live GPR set pushing the peak.
            if (pt.gpr <= 7) return;
            tracePressurePoint(fn, pt.block, std::to_string(pt.idx), pt.gpr,
                               static_cast<int>(pt.gprCallee), pt.gprLive);
        };
    }
    PressureResult pr = computePressure(cfg, fn, liveness, regional, bud, pol);
    // --flag belady-full-sweep: the fast path's claim, that the sweep would change
    // nothing here, made testable by running the sweep anyway.
    static const bool fullSweep = kBeladyFullSweep.asBool();
    const bool low = !pr.overBudget && !fullSweep &&
                     !siteCrossersOverBudget(cfg, fn, am, *liveness, regional, k);
    return LowPressureScan{ low, pr.peakGpr, pr.peakXmm };
}

// What the spiller knows about each value's def, taken before anything is rewritten.
struct SpillDefs {
    std::unordered_map<VReg, std::string> render;           // trace: each def rendered
    std::unordered_map<VReg, size_t> useCount;              // trace: reads of each value
    std::unordered_map<VReg, const Instruction*> defOf;     // non-phi defs (remat roots)
    std::unordered_map<VReg, const CFGBlock*> defSite;      // where each value is defined
    std::unordered_map<VReg, InstrVec> rematChains;         // constant-rooted recomputes
    std::unordered_map<VReg, std::vector<RematFromLive>> liveRemat;   // recomputes from live inputs
};

// Rematerialization (LLVM InlineSpiller / Briggs PLDI'92): a value whose
// def is a constant-rooted chain is RECOMPUTED at each use instead of
// spilled to a slot and reloaded. Build the chain for every such value
// up front (copies, so the pointers below going stale after block
// rebuild is harmless -- we only use `defOf` here). An eviction of a
// rematerializable value emits NO store (markSpilled skips it, so it
// never enters `spilled`/`slotOf`), and each of its use sites gets a
// fresh-vreg recompute in the main loop.
//
// `render` is the debug-only companion to defOf: those pointers go STALE once a block
// is rebuilt, and defOf is used HERE and nowhere later, so the eviction dump
// (`cand v%d: ... def={%s}`), which runs after the rebuild, must not dereference them.
// Render each def NOW, while the pointers are still good, and let the dump read
// strings. This is the def as it stood BEFORE spilling, which is what "what defines
// this value" wants anyway.
//
// `useCount`, for the same dump, is counted in this one walk: the sweep writes its rewrites
// back only after it ends, so the IR it reads is this one. Counted per eviction candidate
// instead, it would be a whole-function scan per candidate per eviction.
//
// `defSite`: a spilled value's store runs there (step 3), so a drop's cost includes that
// block's frequency. A parameter has no entry.
//
// `liveRemat`: values recomputable FROM LIVE INPUTS at a reload point (GCC lra-remat): their
// def is one cheap register-only op. Copies, for the same staleness reason as above.
//
// `argSlots`: with it, a load of an invariant parameter byte roots a chain too; its
// recompute is that load, a reload with no store.
static void collectSpillDefs(const CFG& cfg, const Function* fn, bool rematFromLive,
                             const InvariantArgSlots* argSlots, SpillDefs& d) {
    const bool renderDefs = cfgDebugActive();
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (renderDefs) {
                VRegList uu;
                InstrAccess::getUses(in, uu);
                for (VReg q : uu) ++d.useCount[q];
            }
            if (in.op != OpRegistry::RELOAD && x64::isVirtualReg(InstrAccess::getDef(in)))
                d.defSite.emplace(InstrAccess::getDef(in), blk.get());
            if (in.op == OpRegistry::PHI) continue;       // phi defs aren't remat roots
            VReg v = InstrAccess::getDef(in);
            if (x64::isVirtualReg(v)) {
                d.defOf.emplace(v, &in);
                if (renderDefs) d.render.emplace(v, renderInstr(in));
            }
        }
    }
    const DefLookup defLookup = defLookupOf(d.defOf);
    const bool argTrace = argSlots && argRematTraceOn();
    for (auto& [v, in] : d.defOf) {
        (void)in;
        InstrVec chain;
        if (collectRematChain(v, defLookup, argSlots, chain)) {
            if (argTrace && rematChainLoads(chain))
                std::fprintf(stderr, "[ArgRemat] %s: belady: v%u recomputes from %s\n",
                             fn ? fn->name.c_str() : "?", v.num(), renderInstr(chain.front()).c_str());
            d.rematChains.emplace(v, std::move(chain));
        }
    }
    if (rematFromLive)
        for (auto& [v, in] : d.defOf) {
            std::vector<RematFromLive> forms;
            const bool chained = d.rematChains.count(v) > 0;
            const bool formed = !chained && rematFromLiveForm(v, d.defOf, fn, forms);
            CFG_DEBUG_PRINT("BeladySpill", "  live-remat v%d: %s (%s)\n", static_cast<int>(v.num()),
                            chained ? "constant chain" : formed ? "forms" : "none", renderInstr(*in).c_str());
            if (formed) d.liveRemat.emplace(v, std::move(forms));
        }
}

// CALLEE-SAVED DEMAND: how many callee-saved registers a class's confined values need is the
// most of them live at any ONE point -- every point, not just the calls, since a value held
// across a call needs its register over its whole range and SSA interference is chordal. So
// taking values out of registers saves a register's save and restore only if that lowers the
// peak: only if they are live at every point where the demand peaks (GCC's
// `calculate_saved_nregs` and LLVM's "first time" question, approximated before colouring).
// A register holds a VALUE, so copies of one value live together count once
// (pressure-copy-values; `values` is the spiller's seatValues, identity when not built):
// sending a copy to memory while its source keeps the register saves nothing.
// The points are numbered through the function, a block's one more than its instructions. Each
// confined value keeps the ranges of points it is live over, and a tree keeps the seats taken
// at every point, so a question costs its values' ranges and not every live value at every
// point: a table's constructor holds a value per row across its allocation.
using PointRange = std::pair<size_t, size_t>;   // [first, second)

// The union of `rs`, ascending, touching ranges joined.
static std::vector<PointRange> joinedRanges(std::vector<PointRange> rs) {
    std::sort(rs.begin(), rs.end());
    std::vector<PointRange> out;
    for (const PointRange& r : rs) {
        if (!out.empty() && r.first <= out.back().second) out.back().second = std::max(out.back().second, r.second);
        else out.push_back(r);
    }
    return out;
}

// A count per point: add over a range, read the largest (a segment tree, each node's `add_`
// held for the whole of its range).
class PointCounts {
public:
    explicit PointCounts(size_t points) {
        while (n_ < points) n_ *= 2;
        max_.assign(2 * n_, 0);
        add_.assign(2 * n_, 0);
    }
    void add(PointRange r, int d) { addAt(1, 0, n_, r, d); }
    int largest() const { return max_[1]; }

private:
    void addAt(size_t node, size_t lo, size_t hi, PointRange r, int d) {
        if (r.first >= hi || r.second <= lo) return;
        if (r.first <= lo && hi <= r.second) {
            max_[node] += d;
            add_[node] += d;
            return;
        }
        const size_t mid = (lo + hi) / 2;
        addAt(2 * node, lo, mid, r, d);
        addAt(2 * node + 1, mid, hi, r, d);
        max_[node] = std::max(max_[2 * node], max_[2 * node + 1]) + add_[node];
    }
    size_t n_ = 1;
    std::vector<int> max_, add_;
};

class CalleeDemand {
public:
    // `isLiveAt(B, pp, v)` is the spiller's liveness.
    template <class LiveAt>
    CalleeDemand(const CFG& cfg, const VRegSet& confined, const ifrules::CopyValues& values, LiveAt isLiveAt)
        : values_(&values), seats_(confined.empty() ? 0 : pointsOf(cfg)) {
        if (confined.empty()) return;
        size_t base = 0;
        for (const auto& b : cfg.blocks) {
            if (!b->reachable || !b->irBlock) continue;
            const InstrVec& ins = b->irBlock->instructions;
            std::unordered_map<VReg, size_t> since;   // a live value -> the point it became live at
            auto look = [&](VReg v, size_t pp) {
                const auto it = since.find(v);
                const bool live = isLiveAt(b.get(), pp, v);
                if (live && it == since.end()) since.emplace(v, base + pp);
                if (!live && it != since.end()) {
                    live_[v].push_back({it->second, base + pp});
                    since.erase(it);
                }
            };
            for (VReg v : confined) look(v, 0);
            // Only an instruction's own registers change liveness over it, but for the values the
            // edge rule holds live past a block's first terminator.
            const size_t edgeFrom =
                edgeSplitTailJmp(ins) == SIZE_MAX ? SIZE_MAX : InstrAccess::firstTerminatorPos(ins);
            for (size_t pp = 1; pp <= ins.size(); ++pp) {
                if (edgeFrom != SIZE_MAX && pp > edgeFrom) {
                    for (VReg v : confined) look(v, pp);
                    continue;
                }
                VRegList touched;
                InstrAccess::getUses(ins[pp - 1], touched);
                const VReg def = InstrAccess::getDef(ins[pp - 1]);
                if (def != NO_REG) touched.push_back(def);
                for (VReg v : touched)
                    if (confined.count(v)) look(v, pp);
            }
            for (const auto& [v, from] : since) live_[v].push_back({from, base + ins.size() + 1});
            if (phorm_verify::enabled()) checkBlock(*b, base, confined, isLiveAt);
            base += ins.size() + 1;
        }
        for (const auto& [v, ranges] : live_) held_[values.rootOf(v)].push_back(v);
        for (const auto& [root, copies] : held_)
            for (const PointRange& r : rangesOf(copies, {})) seats_.add(r, 1);
    }

    VReg rootOf(VReg v) const { return values_->rootOf(v); }

    // Takes `members` (a value, or a class that goes to memory as a unit) out of registers if
    // that lowers the demand: the peak is positive and every point at the peak holds one of
    // them. Else they stay, and it answers false. `peak` gets the peak before.
    bool takeOut(const std::vector<VReg>& members, size_t& peak) {
        peak = static_cast<size_t>(seats_.largest());
        if (peak == 0) return false;
        const std::unordered_set<VReg> out(members.begin(), members.end());
        std::unordered_set<VReg> roots;
        for (VReg m : members)
            if (live_.count(m)) roots.insert(rootOf(m));
        // A seat is freed where none of the value's other copies is live. Their ranges lie
        // inside the value's.
        std::vector<PointRange> freed;
        for (VReg root : roots) {
            const std::vector<PointRange> stay = rangesOf(held_.at(root), out);
            size_t s = 0;
            for (PointRange r : rangesOf(held_.at(root), {})) {
                for (; s < stay.size() && stay[s].second <= r.second; ++s) {
                    if (r.first < stay[s].first) freed.push_back({r.first, stay[s].first});
                    r.first = stay[s].second;
                }
                if (r.first < r.second) freed.push_back(r);
            }
        }
        for (const PointRange& r : freed) seats_.add(r, -1);
        if (static_cast<size_t>(seats_.largest()) == peak) {
            for (const PointRange& r : freed) seats_.add(r, 1);
            return false;
        }
        for (VReg root : roots) std::erase_if(held_.at(root), [&](VReg v) { return out.count(v) > 0; });
        return true;
    }

private:
    static size_t pointsOf(const CFG& cfg) {
        size_t n = 0;
        for (const auto& b : cfg.blocks)
            if (b->reachable && b->irBlock) n += b->irBlock->instructions.size() + 1;
        return n;
    }

    // Where a copy in `copies` and not in `without` is live.
    std::vector<PointRange> rangesOf(const std::vector<VReg>& copies, const std::unordered_set<VReg>& without) const {
        std::vector<PointRange> rs;
        for (VReg v : copies)
            if (!without.count(v)) rs.insert(rs.end(), live_.at(v).begin(), live_.at(v).end());
        return joinedRanges(std::move(rs));
    }

    // The block's ranges against its liveness asked at every point.
    template <class LiveAt>
    void checkBlock(const CFGBlock& b, size_t base, const VRegSet& confined, LiveAt isLiveAt) const {
        for (VReg v : confined) {
            const auto it = live_.find(v);
            for (size_t pp = 0; pp <= b.irBlock->instructions.size(); ++pp) {
                bool in = false;
                if (it != live_.end())
                    for (const PointRange& r : it->second) in = in || (r.first <= base + pp && base + pp < r.second);
                if (in != isLiveAt(&b, pp, v))
                    throw std::logic_error("CalleeDemand: v" + std::to_string(v.num()) + " is " +
                                           (in ? "in" : "not in") + " its ranges at " + blockId(&b) + " point " +
                                           std::to_string(pp) + ", which liveness denies");
            }
        }
    }

    const ifrules::CopyValues* values_;
    std::unordered_map<VReg, std::vector<PointRange>> live_;   // each confined value's points
    std::unordered_map<VReg, std::vector<VReg>> held_;         // a value -> its copies in registers
    PointCounts seats_;
};

// CALL-SPLIT APPROVAL -- GCC IRA's caller- vs callee-saved trade, by frequency. Holding a
// value in a callee-saved register costs a save + restore per function ENTRY; splitting
// it costs a recompute at every call it crosses, weighted by that call's block frequency.
// And holding it only costs anything if it is the MARGINAL callee-saved value: the
// callee-saved demand is the most across-call values live at any ONE point -- every point,
// not just the calls, since an unsplit value needs its register over its whole range and
// SSA interference is chordal -- and only a value live at every peak point lowers it
// (GCC's and LLVM's "first time" question, approximated before coloring).
// A value is approved only if every crossing can take the recompute -- one crossing left
// unsplit keeps the register and pays the recomputes for nothing. x86 LLVM never splits
// for this at all (CSRCost 0); GCC does, which is the reference here.
// One register class at a time: `confined` is its values confined to callee-saved seats
// (CalleeSeats::confined), and a callee-saved vector register on Win64 costs its save and
// restore at entry as a GPR does. SysV's vector values confine nothing (no callee-saved XMM).
// `isLiveAt(B, pp, v)` is the spiller's liveness, `splittableAt(B, i, v)` whether v can be
// recomputed right after the call at (B, i).
template <class LiveAt, class Splittable>
static std::unordered_set<VReg> approveCallSplits(CFG& cfg, AnalysisManager& am,
                                                  const VRegSet& confined, const ifrules::CopyValues& values,
                                                  const std::unordered_map<VReg, std::vector<RematFromLive>>& liveRemat,
                                                  LiveAt isLiveAt, Splittable splittableAt) {
    std::unordered_set<VReg> splitApproved;
    struct CallSite { CFGBlock* B; size_t i; double freq; std::vector<VReg> across; };
    std::vector<CallSite> callSites;
    am.getResult<BlockFrequencyAnalysis>(cfg);
    double entryFreq = 1.0;
    for (auto& b : cfg.blocks)
        if (b->reachable && b->predecessors.empty()) {
            entryFreq = static_cast<double>(BlockFrequencyAnalysis::freq(b.get()));
            break;
        }
    CalleeDemand demand(cfg, confined, values, isLiveAt);
    for (auto& b : cfg.blocks) {
        if (!b->reachable || !b->irBlock) continue;
        const auto& ins = b->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (!InstrAccess::isFullClobberCall(ins[i].op)) continue;
            CallSite cs{b.get(), i, static_cast<double>(BlockFrequencyAnalysis::freq(b.get())), {}};
            const VReg callDef = InstrAccess::getDef(ins[i]);
            for (VReg v : confined)
                if (v != callDef && isLiveAt(b.get(), i + 1, v)) cs.across.push_back(v);
            if (cfgDebugActive()) {
                std::string s;
                for (VReg v : cs.across) s += " v" + std::to_string(v.num());
                CFG_DEBUG_PRINT("BeladySpill", "  call-site %s pp=%zu freq=%.0f across=[%s ]\n",
                                blockId(b.get()).c_str(), i, cs.freq, s.c_str());
            }
            callSites.push_back(std::move(cs));
        }
    }
    // Candidates are VALUES: a register is freed only when every copy of the value held across
    // the calls leaves it (an -O0 copy `movsd x139, x138` crosses beside its source), so the
    // copies are split together or not at all, at the sum of their recomputes.
    struct ValueCand { double cost = 0.0; bool ok = true; std::vector<VReg> members; };
    std::unordered_map<VReg, ValueCand> byValue;
    struct Crossing { double cost = 0.0; bool ok = true; };
    std::unordered_map<VReg, Crossing> crossings;
    for (const CallSite& cs : callSites)
        for (VReg v : cs.across) {
            Crossing& c = crossings.try_emplace(v, Crossing{0.0, liveRemat.count(v) > 0}).first->second;
            if (c.ok && !splittableAt(cs.B, cs.i, v)) c.ok = false;
            c.cost += cs.freq;
        }
    for (VReg v : confined) {
        const auto crossing = crossings.find(v);
        if (crossing == crossings.end()) continue;
        const auto [cost, ok] = crossing->second;
        CFG_DEBUG_PRINT("BeladySpill", "  split-candidate v%d: splittable=%d cost %.0f vs 2x entry %.0f\n",
                        static_cast<int>(v.num()), ok ? 1 : 0, cost, 2.0 * entryFreq);
        ValueCand& vc = byValue[values.rootOf(v)];
        vc.cost += cost;
        vc.ok = vc.ok && ok;
        vc.members.push_back(v);
    }
    std::vector<std::pair<double, VReg>> cands;   // (cost, value root)
    for (auto& [root, vc] : byValue)
        if (vc.ok && vc.cost < 2.0 * entryFreq) {
            std::sort(vc.members.begin(), vc.members.end());
            cands.push_back({vc.cost, root});
        }
    std::sort(cands.begin(), cands.end());
    // Greedy, cheapest first: a value is approved while it is still marginal, i.e. live
    // at every point of the CURRENT peak once the already-approved values are gone.
    for (auto& [cost, root] : cands) {
        const std::vector<VReg>& members = byValue.at(root).members;
        size_t peak = 0;
        const bool marginal = demand.takeOut(members, peak);
        CFG_DEBUG_PRINT("BeladySpill", "  split-approve value v%d (%zu copies): cost %.0f vs 2x entry %.0f,"
                        " marginal=%d (peak %zu)\n", static_cast<int>(root.num()), members.size(), cost,
                        2.0 * entryFreq, marginal ? 1 : 0, peak);
        if (marginal) splitApproved.insert(members.begin(), members.end());
    }
    return splitApproved;
}

// A 32-byte BROADCAST OF A GPR (`vmovd x, g ; vpbroadcastb v, x`, the mask-build
// idiom's runtime byte), recomputable from `g` where g is still resident --
// remat from a live input, as liveRemat is for GPRs, so it lengthens no live
// range. Copies: defOf's pointers go stale in the sweep.
static std::unordered_map<VReg, InstrVec> ymmBroadcastsOfGpr(const Function* fn, const SpillDefs& d) {
    std::unordered_map<VReg, InstrVec> ymmFromGpr;
    for (auto& [v, in] : d.defOf) {
        if ((in->op != Op::VPBROADCASTB_RR && in->op != Op::VPBROADCASTW_RR) || !widerThanXmm(fn->typeOf(v).bytes) || d.rematChains.count(v))
            continue;
        auto lift = d.defOf.find(in->rs1);
        if (lift == d.defOf.end()) continue;
        const Instruction& mv = *lift->second;
        if ((mv.op != Op::VMOVD_XR && mv.op != Op::MOVD_XR) || !x64::isVirtualReg(mv.rs1) ||
            InstrAccess::isXmmVirtual(mv.rs1, fn))
            continue;
        ymmFromGpr.emplace(v, InstrVec{mv, *in});
    }
    return ymmFromGpr;
}

// PHI-CONGRUENCE SLOT CLASSES (libFirm: one spill slot per congruence class, not per vreg): a
// union-find over values, with each class's members carried explicitly. Union-find alone
// answers "same class?"; the compatibility check needs to ENUMERATE a class, so the
// membership is carried rather than recovered by scanning every vreg for each query.
struct PhiSlotClasses {
    std::unordered_map<VReg, VReg> parent;
    std::unordered_map<VReg, std::vector<VReg>> members;   // keyed by representative

    VReg find(VReg v) {
        auto it = parent.find(v);
        if (it == parent.end()) return v;
        if (it->second == v) return v;
        VReg r = find(it->second);
        it->second = r;                       // path compression
        return r;
    }
    // A value not yet unioned with anything is a class of one, materialised on
    // demand so the common case costs no map entry.
    std::vector<VReg>& membersOf(VReg rep) {
        auto it = members.find(rep);
        if (it != members.end()) return it->second;
        return members.emplace(rep, std::vector<VReg>{rep}).first->second;
    }
    // No member of a's class may interfere with any member of b's, since the
    // union is about to give every one of them the same slot.
    bool compatible(const InterferenceQuery& q, VReg a, VReg b) {
        const VReg ra = find(a), rb = find(b);
        if (ra == rb) return true;
        // By value: the second lookup can rehash and invalidate a reference
        // handed out by the first.
        const std::vector<VReg> ma = membersOf(ra);
        const std::vector<VReg>& mb = membersOf(rb);
        for (VReg x : ma)
            for (VReg y : mb)
                if (q.interferes(x, y)) return false;
        return true;
    }
    void unite(VReg a, VReg b) {
        VReg ra = find(a), rb = find(b);
        if (ra == rb) return;
        const std::vector<VReg> ma = membersOf(ra);   // see compatible
        std::vector<VReg>& mb = membersOf(rb);
        mb.insert(mb.end(), ma.begin(), ma.end());
        members.erase(ra);
        parent[ra] = rb;
        parent[rb] = rb;
    }
};

// Unions each phi with every source that may share its slot.
//
// Without this, a spilled phi and each of its spilled sources get their
// OWN fresh slot. SpilledPhiLower then has to materialise the phi's value
// in the phi's slot on every incoming edge, so it emits a slot-to-slot
// copy (`reload srcSlot ; spill phiSlot`) per edge. colorSpillSlots later
// proves those two slots never interfere -- of course it does, a phi and
// its source are adjacent by construction -- and overlays them onto one
// slot, at which point every one of those copies has become a SELF-copy
// that nothing removes (measured: 96 wasted instructions in one hot loop).
//
// gcc avoids this because it destroys SSA at `expand` into pseudo-to-pseudo
// copies and only materialises stack operands at `reload`. We keep SSA
// through colouring (Hack/libFirm), so the equivalent has to be explicit:
// give the whole congruence class ONE slot up front and the copy is never
// emitted.
//
// SOUNDNESS. A source may share the phi's slot only under the SAME
// condition CssaIsolate uses to let a source share the phi's REGISTER:
// it must not interfere with the phi result, nor with any sibling source.
// Both are the classic lost-copy / swap hazards -- if a source is still
// live where another source writes the shared slot, that store destroys a
// value someone still reads. Interference is queried on the pre-spill
// strict-SSA IR (the precondition InterferenceQuery documents, and which
// the spiller's pre-spill verify has just checked), before the pass mutates
// anything. PHORM_SKIP_PHI_SLOT_CLASS disables it for bisection.
//
// The test is CLASS against CLASS, not value against value: this is a
// union-find, so admitting a source merges two entire classes, while a
// pairwise `interferes(s, a)` plus a sibling scan only ever compares the
// two values NAMED at that union. Everything else already in either class
// rides along unexamined, and sharing is not transitive -- a not
// interfering with s says nothing about whether a's existing classmate
// interferes with s's. (Two independent induction variables in one loop
// could reach one class that way and be advanced by both strides in a
// single slot.) Comparing the classes subsumes the sibling
// scan and is strictly more precise than it, since it blocks against the
// siblings actually SHARING the slot rather than against every sibling.
static void buildPhiSlotClasses(CFG& cfg, AnalysisManager& am, PhiSlotClasses& sc) {
    if (kSkipPhiSlotClass) return;
    bool anyPhi = false;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) { anyPhi = true; break; }
            if (!isBlockTerminator(in.op) && in.op != OpRegistry::PHI) break;
        }
        if (anyPhi) break;
    }
    if (!anyPhi) return;
    CFG_PASS_TIME("Ssa::Spill::PhiSlotClass");
    InterferenceQuery gprIQ = InterferenceQuery::build(cfg, am, RegFile::GPR);
    InterferenceQuery xmmIQ = InterferenceQuery::build(cfg, am, RegFile::XMM);
    // The mask file's only where a mask exists.
    std::optional<InterferenceQuery> maskIQ;
    if (cfg.function && cfg.function->holdsMasks)
        maskIQ.emplace(InterferenceQuery::build(cfg, am, RegFile::MASK));
    uint32_t unioned = 0, blocked = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& phi : blk->irBlock->instructions) {
            if (phi.op != OpRegistry::PHI) break;   // phis lead the block
            const VReg a = phi.rd;
            if (a == NO_REG) continue;
            const RegClass aCls = classifyVreg(a, cfg.function);
            const InterferenceQuery& q = aCls == RegClass::XMM ? xmmIQ
                                       : aCls == RegClass::MASK ? *maskIQ : gprIQ;
            for (size_t i = 0; i < phi.callArgs.size(); ++i) {
                const VReg s = phi.callArgs[i];
                if (s == NO_REG || s == a) continue;
                if (!x64::isVirtualReg(s)) continue;
                // A source of another register class can never share
                // the slot -- the store/load widths and the SPILL's
                // class differ.
                if (classifyVreg(s, cfg.function) != aCls) continue;
                if (!sc.compatible(q, a, s)) {
                    CFG_DEBUG_PRINT("PhiSlotClass", "  block phi v%d <- v%d (classes interfere)\n",
                                    static_cast<int>(a.num()), static_cast<int>(s.num()));
                    ++blocked;
                    continue;
                }
                CFG_DEBUG_PRINT("PhiSlotClass", "  union phi v%d <- v%d (class v%d, %zu + %zu)\n",
                                static_cast<int>(a.num()), static_cast<int>(s.num()),
                                static_cast<int>(sc.find(a).num()),
                                sc.membersOf(sc.find(a)).size(),
                                sc.membersOf(sc.find(s)).size());
                sc.unite(a, s);
                ++unioned;
            }
        }
    }
    CFG_DEBUG_PRINT("PhiSlotClass", "%s: unioned=%u blocked=%u\n",
                    cfg.function->name.c_str(), unioned, blocked);
}

// Is the phi operand at `pi` of `S` its loop's back edge?
static bool isBackEdgeOperand(const CFGBlock* S, size_t pi) {
    if (!S || !S->loop || S->loop->header != S || pi >= S->predecessors.size())
        return false;
    return S->loop->contains(S->predecessors[pi]);
}

// Each BACK-EDGE phi input -> the phi it feeds. Braun-Hack phi-congruence: a spilled phi is
// slot-resident -- the phi AND its operands share one slot and reload AT-USE (no register
// materialisation at the predecessor). So if a carried phi's back-edge value (a phi input)
// is out of a register at the latch, the phi RESULT must go slot-resident too; reloading the
// inputs into registers at the latch pred batches the whole back-edge set into an N-wide
// over-k clique that can't colour. The pass
// before step 3 decides that per edge; this map lets markSpilled propagate result <- input
// on ANY spill of the input instead, under kPhiSpillEagerInput.
//
// BACK-EDGE inputs only, as that rationale says: the clique forms at the latch. An
// ENTRY-edge input arrives once per loop entry and `connect` reloads it on that edge.
// Propagating from it would put a loop's IV in memory because its START was spilled,
// reloaded every iteration.
static std::unordered_map<VReg, VReg> backEdgePhiInputs(const CFG& cfg) {
    std::unordered_map<VReg, VReg> phiInputToResult;
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        for (const Instruction& I : blkPtr->irBlock->instructions) {
            if (I.op != OpRegistry::PHI) break;  // phis sit at block head
            if (I.rd == NO_REG) continue;
            for (size_t pi = 0; pi < I.callArgs.size(); ++pi)
                if (I.callArgs[pi] != NO_REG && isBackEdgeOperand(blkPtr.get(), pi))
                    phiInputToResult.emplace(I.callArgs[pi], I.rd);
        }
    }
    return phiInputToResult;
}

// Bisection: the memory-residency cost model only in functions whose name contains one of a
// comma list (empty = every function), as spill-policy-fns is for the spill policies.
Flag kMemCostModelFns{"mem-cost-model-fns", FlagTier::Debug, CacheImpact::ModuleOutput, "",
    "bisection: apply mem-cost-model only in functions whose name contains one of these comma-separated strings"};

static bool memCostModelApplies(const Function* fn) {
    static const std::string fns = kMemCostModelFns.asStr();
    if (fns.empty()) return true;
    return containsAnyListed(fns, fn ? fn->name.c_str() : "");
}

// kSpillPolicyFns (bisection) confines the gated spill policies to the listed functions: does
// it admit `fn`? Empty = every function.
static bool spillPolicyApplies(const Function* fn) {
    static const std::string fns = kSpillPolicyFns.asStr();
    if (fns.empty()) return true;
    return containsAnyListed(fns, fn ? fn->name.c_str() : "");
}

// "How hot is this block", for both cost consumers -- refWeight's victim ranking and the
// memory-residency cost model -- computed once, so a cost comparison always compares like
// with like. BFI when `useBfi`,
// else 10^loop-depth.
static std::unordered_map<const CFGBlock*, double> spillBlockFrequencies(const CFG& cfg, bool useBfi) {
    std::unordered_map<const CFGBlock*, double> blockFreq;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        double f;
        if (useBfi) {
            // freq() is fixed-point (uint64, kEntryFreq units); refWeight
            // accumulates in double. The cast is explicit because the
            // conversion is intended and exact here -- the largest frequency
            // in the build is ~5.6e11, well inside double's 2^53 integer
            // range -- rather than an accidental narrowing.
            f = static_cast<double>(BlockFrequencyAnalysis::freq(blk.get()));
            if (!(f > 0.0)) f = 1.0;   // unreachable/unmodelled: neutral
        } else {
            size_t d = LoopAnalysis::loopDepth(blk.get());
            f = 1.0;
            for (size_t i = 0; i < d && f < 1e12; ++i) f *= 10.0;
        }
        blockFreq[blk.get()] = f;
    }
    return blockFreq;
}

// Frequency-weighted reference count per vreg -- the spill weight both production allocators
// rank victims by (see the step-1 comment in run). `freqOf(block)` is the spiller's block
// frequency.
//
// refWeight counts every reference alike. That is ONE-SIDED, and
// deliberately so: discounting a foldable use here measures INERT,
// because this weight's only consumers are the transit-drop ranking
// (which drops every candidate it has, so the order decides nothing)
// and the default-OFF `freq-victim`.
//
// The other quantity is NOT a better weight. gcc accumulates TWO
// costs per value -- register and MEMORY, the latter reduced per
// operand when the insn alternative accepts `m` -- and decides with
// `if (min_full_cost > mem_cost)`. Frequency appears on both sides
// and cancels; the asymmetry is what decides. That second cost is
// computed in the memory-residency cost model, NOT here --
// this weight stays one-sided because its consumers are rankings.
template <class FreqOf>
static std::unordered_map<VReg, double> spillRefWeights(const CFG& cfg, FreqOf freqOf) {
    std::unordered_map<VReg, double> refWeight;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        const double f = freqOf(blk.get());
        for (const Instruction& I : blk->irBlock->instructions) {
            VRegList uses;
            InstrAccess::getUses(I, uses);
            for (VReg u : uses) if (u != NO_REG) refWeight[u] += f;
            VReg dv = InstrAccess::getDef(I);
            if (dv != NO_REG) refWeight[dv] += f;
        }
    }
    return refWeight;
}

// A block's register-resident set, per class: the sweep's W.
struct BeladyWSet {
    VRegSet gpr, xmm, mask;
    VRegSet& of(RegClass c) { return c == RegClass::XMM ? xmm : c == RegClass::MASK ? mask : gpr; }
    const VRegSet& of(RegClass c) const {
        return c == RegClass::XMM ? xmm : c == RegClass::MASK ? mask : gpr;
    }
    bool has(RegClass c, VReg v) const { return of(c).count(v) > 0; }
};

// A loop header's phis: their results, their inputs, and `pure` -- the inputs
// purePhiOperandsOf accepts, less the header's own results.
struct BeladyHeaderPhis { VRegSet results, inputs, pure; };

// Per loop (by header block id): the values read inside it plus its header's phi results,
// the values DEFINED anywhere in it (phi results included), and its header's phis.
// `purePhiOperandsOf(header)` is the spiller's pure-phi-operand test.
template <class PurePhiOperandsOf>
static void scanSpillLoops(CFG& cfg, PurePhiOperandsOf purePhiOperandsOf,
                           std::unordered_map<size_t, VRegSet>& usedInLoopByHeader,
                           std::unordered_map<size_t, VRegSet>& definedInLoopByHeader,
                           std::unordered_map<size_t, BeladyHeaderPhis>& headerPhiInfo) {
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L->header || !L->header->reachable) continue;
        auto& used = usedInLoopByHeader[L->header->id];
        auto& defined = definedInLoopByHeader[L->header->id];
        for (CFGBlock* blk : L->blocks) {
            if (!blk || !blk->reachable) continue;
            for (const Instruction& I : blk->irBlock->instructions) {
                VReg d = InstrAccess::getDef(I);
                if (x64::isVirtualReg(d)) defined.insert(d);
                if (I.op == OpRegistry::PHI) continue;  // phi inputs handled per-edge
                VRegList us;
                InstrAccess::getUses(I, us);
                for (VReg u : us) if (x64::isVirtualReg(u)) used.insert(u);
            }
        }
        auto& hpi = headerPhiInfo[L->header->id];
        for (const Instruction& I : L->header->irBlock->instructions) {
            if (I.op != OpRegistry::PHI) break;
            VReg r = InstrAccess::getDef(I);
            if (x64::isVirtualReg(r)) { hpi.results.insert(r); used.insert(r); }
            for (VReg in : I.callArgs) if (x64::isVirtualReg(in)) hpi.inputs.insert(in);
        }
        for (VReg in : purePhiOperandsOf(L->header))
            if (!hpi.results.count(in)) hpi.pure.insert(in);
    }
}

// Is the spiller tracing `fn` (PHORM_SPILL_TRACE names it)?
static bool spillTracing(const Function* fn) {
    return !spillTraceName().empty() && fn &&
           std::string(fn->name.c_str()).find(spillTraceName()) != std::string::npos;
}

// One loop region's border costs (gcc's ira_loop_border_costs) and the memory-load unit
// they and the read weights are scaled by.
struct LoopRegionCosts { double spillInside, spillOutside, moveBetween, memLoad; };

// The REGION-SCOPED residency choice for one loop and register class: which of the carried
// candidates `cand` are kept resident for the whole loop, as WHOLE phi-congruence classes,
// recording each kept class rep in loopPinnedClass[L]. `demand` is the loop's peak live
// non-candidate count, `k` the class budget.
static VRegSet chooseLoopResident(const LoopInfo* L, RegClass c, uint32_t demand, uint32_t k,
                                  const Function* fn, PhiSlotClasses& phiSlots, const VRegSet& cand,
                                  const std::unordered_map<VReg, double>& readWeight,
                                  const LoopRegionCosts& border, const CalleeSeats& callee,
                                  bool seatless, const SsaLivenessResult& liveness,
                                  const RegionalLivenessResult* regional,
                                  std::unordered_map<const LoopInfo*, std::unordered_set<VReg>>& loopPinnedClass) {
    // Grouped by phi CONGRUENCE CLASS, not by SSA name.
    //
    // A loop-carried variable is a WEB of names (the phi result plus
    // its inputs) that occupies ONE register. Ranking the names
    // separately splits the variable's cost across them so no single
    // name reaches the budget, and keeping only part of a web still
    // forces a store/reload where a kept name meets an unkept one
    // (a store at the latch and a reload in the body, every iteration).
    // gcc's allocno is keyed by PSEUDO, so its cost aggregates every
    // reference to the variable.
    //
    // The slot class is the right key and is already the one the
    // spill SLOT uses: same slot means same class.
    std::unordered_map<VReg, VRegList> byClass;
    for (VReg v : cand)
        if (classifyVreg(v, fn) == c) byClass[phiSlots.find(v)].push_back(v);
    VRegList by;
    for (auto& kv : byClass) by.push_back(kv.first);
    // gcc's calculate_allocno_spill_cost, adapted. The value of
    // keeping v in a register here is its frequency-weighted memory
    // traffic, ADJUSTED by what the enclosing region decided:
    //   parent keeps it in memory   -> spilling here is cheaper by
    //                                  spill_outside (no border move)
    //   parent keeps it in a reg    -> spilling here costs the border
    //                                  moves, less the reg-reg move it
    //                                  would have taken anyway
    // This coupling is why gcc's innermost regions converge on the
    // SAME spill set instead of each re-deciding independently.
    // Cost of a CLASS = the variable's whole traffic, summed over its
    // names -- the aggregation that makes it comparable to gcc's
    // per-pseudo ALLOCNO_UPDATED_MEMORY_COST.
    auto spillCost = [&](VReg rep) -> double {
        double cost = 0.0;
        auto mit = byClass.find(rep);
        if (mit != byClass.end())
            for (VReg m : mit->second) {
                // readWeight, not refWeight: what a register SAVES is
                // the loads, and a self-update folds into the slot.
                auto w = readWeight.find(m);
                // SAME UNITS as the border costs, or the subtraction
                // below swamps it and nothing is ever kept: gcc's
                // memory cost is accesses x frequency x
                // memory_move_cost, refWeight only the first two.
                if (w != readWeight.end()) cost += w->second * border.memLoad;
            }
        const LoopInfo* parent = L->parent;
        if (!parent) return cost;
        auto pit = loopPinnedClass.find(parent);
        const bool parentKeeps =
            pit != loopPinnedClass.end() && pit->second.count(rep) > 0;
        if (!parentKeeps) cost -= border.spillOutside;
        else              cost += border.spillInside - border.moveBetween;
        return cost;
    };
    std::sort(by.begin(), by.end(), [&](VReg a, VReg b) {
        return spillCost(a) > spillCost(b);   // costliest in memory first
    });
    // gcc needs no count budget: its conflict graph enforces k. Phorm
    // has no per-region colouring, so the region's own demand plays
    // that role -- keeping more than `k - demand` here simply moves
    // the spills onto the body's temporaries.
    // TWO bounds, both concrete; the budget is the smaller.
    //
    // (a) total pressure: k - demand.
    //
    // (b) the CALLEE-SAVED sub-budget, which is the binding one in a
    // loop containing a call and is why `k - demand` alone
    // over-commits. A value kept resident for the whole region is by
    // construction live ACROSS every call in that region, so it needs
    // a callee-saved seat -- exactly the constraint the class's seats
    // (CalleeSeats) already express, and which the
    // colourer will enforce whatever this decision says: exceed it
    // and colouring fails outright. So the number keepable is
    // the seats less the confined values the body itself needs.
    // (Measured: it keeps the same classes gcc keeps for callpress's loop,
    // with no per-kernel slack constant.) A loop holding a site that leaves
    // the class no seat (`seatless`: a SysV call for the vector values) keeps
    // none: the sweep's per-site rule sends whatever crosses it to memory.
    //
    // gcc needs no such term because its temporaries are allocnos too
    // -- they conflict with the carried values in the interference
    // graph, so the colouring reserves the room. Phorm decides
    // residency before colouring, so the bound must be stated.
    uint32_t budget = demand >= k ? 0 : (k - demand);
    if (seatless) {
        budget = 0;
    } else if (!callee.bound.empty()) {
        uint32_t acrossDemand = 0;
        for (CFGBlock* LB : L->blocks) {
            if (!LB || !LB->reachable || !LB->irBlock) continue;
            const size_t nIns = LB->irBlock->instructions.size();
            for (size_t i = 0; i <= nIns; ++i) {
                uint32_t n = 0;
                auto cnt = [&](VReg vv) {
                    if (!x64::isVirtualReg(vv) || cand.count(vv)) return;
                    if (callee.bound.count(vv)) ++n;
                };
                forEachLiveVReg(liveness, regional, LB, i, cnt);
                acrossDemand = std::max(acrossDemand, n);
            }
        }
        const uint32_t seats =
            acrossDemand >= callee.seats ? 0u : (callee.seats - acrossDemand);
        budget = std::min(budget, seats);
    }
    // The RANKING itself: when kept counts and pin-violation signals are
    // clean but the wrong values still reload, only the costs and class
    // sizes say what is out-ranking them.
    if (c == RegClass::GPR && spillTracing(fn)) {
        std::fprintf(stderr,
            "[SPILL-RANK] %s: hdr=%s cands=%zu classes=%zu budget=%u\n",
            fn->name.c_str(), blockId(L->header).c_str(), cand.size(),
            byClass.size(), budget);
        for (size_t i = 0; i < by.size() && i < 16; ++i)
            std::fprintf(stderr, "[SPILL-RANK]   #%2zu v%-4d cost=%.3g members=%zu\n",
                         i, static_cast<int>(by[i].num()), spillCost(by[i]), byClass[by[i]].size());
    }
    VRegSet keep;
    uint32_t kept = 0;
    for (VReg rep : by) {
        if (kept >= budget) break;
        if (spillCost(rep) <= 0.0) break;   // memory cheaper: spill it
        // A class costs ONE register and is kept WHOLE -- keeping a
        // subset of a web reintroduces the very store/reload this is
        // meant to remove, at the boundary between kept and unkept
        // names.
        for (VReg m : byClass[rep]) keep.insert(m);
        loopPinnedClass[L].insert(rep);
        ++kept;
    }
    return keep;
}

// ---- REGION-SCOPED residency decision (kLoopStableResidency) ------------
//
// The decision Belady structurally cannot make. Its keep/evict choice is
// taken AT A PROGRAM POINT, and at a loop header the body's own temporaries
// are not live, so they cannot compete for registers there. Widening the
// header's candidate set without them measures WORSE however it is ranked:
// the loop-carried values take nearly the whole file and the body then
// spills its temporaries instead. Ranking picks WHICH; only demand picks
// HOW MANY.
//
// gcc's IRA decides over a REGION of the loop tree instead: allocnos are
// (pseudo, region) pairs carrying a frequency-weighted MEM: cost, the
// coloring weighs them against everything else live in that region, and the
// count falls out.
//
// This is that decision, per loop:
//   candidates = the loop-carried values (header phi results)
//   demand     = peak count of live NON-candidates anywhere in the loop,
//                i.e. what the body needs for itself
//   budget     = k - demand
//   keep       = the `budget` highest-cost candidates by refWeight
// `keep` is then made resident at the header and held for the whole loop.
// `loopPinnedClass` holds the class REPRESENTATIVES kept per region, so a child can ask "did
// my parent keep this variable" by class rather than by one of its names (which is the
// question gcc asks as `ALLOCNO_HARD_REGNO (parent_allocno)`).
static void decideLoopStableResidency(
        CFG& cfg, const Function* fn, const SsaLivenessResult& liveness,
        const RegionalLivenessResult* regional, bool useBfi, PhiSlotClasses& phiSlots,
        const std::unordered_map<size_t, BeladyHeaderPhis>& headerPhiInfo, uint32_t kGpr,
        uint32_t kXmm, const std::array<CalleeSeats, kNumSpillClasses>& callee,
        const LoopSeatlessMap& loopSeatless, const VRegSet& xmmBelow16,
        std::unordered_map<const LoopInfo*, BeladyWSet>& loopPinned,
        std::unordered_map<const LoopInfo*, std::unordered_set<VReg>>& loopPinnedClass) {
    // Per-class READ weight: the references that would cost an actual LOAD
    // if the value lived in memory, as opposed to self-updates that fold.
    // Computed only under the gate -- it walks every instruction of the
    // function to build a map no other caller reads, so computing it on the
    // default path would be a compile-time cost for a disabled feature.
    //
    // refWeight counts every reference alike, which is the wrong quantity
    // for a residency decision: a carried value whose only in-loop
    // references are its own read-modify-write costs nothing to leave in
    // memory (it becomes one `add [slot], reg`), while a value READ by some
    // other computation costs a load every time. In SSA the test is exact
    // rather than heuristic -- a use whose DEFINING instruction is in the
    // same phi congruence class is that value's own update.
    //
    // Measured, it is not an improvement over refWeight (84 against 82
    // instructions, equal stack refs on callpress's inner loop): the lever is
    // not which candidates are chosen.
    std::unordered_map<VReg, double> readWeight;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        double f = useBfi
            ? static_cast<double>(BlockFrequencyAnalysis::freq(blk.get()))
            : 1.0;
        if (!(f > 0.0)) f = 1.0;
        for (const Instruction& I : blk->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(I);
            const VReg dClass = (d != NO_REG && x64::isVirtualReg(d))
                                    ? phiSlots.find(d) : NO_REG;
            VRegList uses;
            InstrAccess::getUses(I, uses);
            for (VReg u : uses) {
                if (u == NO_REG || !x64::isVirtualReg(u)) continue;
                if (dClass != NO_REG && phiSlots.find(u) == dClass) continue;
                readWeight[u] += f;
            }
        }
    }

    // OUTERMOST-FIRST. The child's spill cost reads the parent's decision
    // (gcc: `ALLOCNO_HARD_REGNO (parent_allocno)`), so the parent must be
    // settled before the child is considered. Iterating cfg.loops in its
    // natural order would read an unset parent and silently take the
    // "parent keeps it in memory" branch for every region.
    std::vector<const LoopInfo*> byDepth;
    for (auto& Lp : cfg.loops) byDepth.push_back(Lp.get());
    std::sort(byDepth.begin(), byDepth.end(),
              [](const LoopInfo* a, const LoopInfo* b) { return a->depth() < b->depth(); });
    for (const LoopInfo* L : byDepth) {
        if (!L->header || !L->header->reachable) continue;
        auto hpiIt = headerPhiInfo.find(L->header->id);
        if (hpiIt == headerPhiInfo.end()) continue;
        // A carried value is a phi CONGRUENCE CLASS, not a single vreg: the
        // result names it at the header, the inputs name it through the body
        // and at the latch. Counting results alone would make every
        // body-resident input look like a NON-candidate, so demand would
        // exceed k and the budget would always be 0.
        VRegSet cand = hpiIt->second.results;
        for (VReg in : hpiIt->second.inputs) cand.insert(in);
        // ...AND the values live INTO the header. BH-4.2.2 is
        // `alive = block.phis + block.liveIn`, and the liveIn half is not
        // optional: a value live around the back edge need not be phi-carried
        // at all (a loop-invariant base, or anything defined before the loop
        // and read inside). Omitted, they count as body DEMAND, which both
        // inflates demand and denies them the residency decision, so they
        // are reloaded on the back edge every iteration.
        // ...restricted to values live AROUND THE BACK EDGE, which is what
        // "loop-carried" means. Taking all of liveIn(header) is too broad:
        // it swallows values that merely enter the loop and die early, and
        // since `demand` counts only NON-candidates that deflates demand,
        // over-committing the budget to values that are not carried at all.
        {
            std::unordered_set<const CFGBlock*> inLoop(L->blocks.begin(), L->blocks.end());
            VRegSet headerLive, latchLive;
            auto add = [](VRegSet& s) {
                return [&s](VReg vv) { if (x64::isVirtualReg(vv)) s.insert(vv); };
            };
            forEachLiveVReg(liveness, regional, L->header, 0, add(headerLive));
            for (CFGBlock* P : L->header->predecessors) {
                if (!P || !P->reachable || !P->irBlock || !inLoop.count(P)) continue;
                forEachLiveOutVReg(liveness, regional, P, add(latchLive));
            }
            for (VReg v : headerLive) if (latchLive.count(v)) cand.insert(v);
        }
        if (cand.empty()) continue;

        // Peak simultaneous NON-candidate live values across the region.
        uint32_t demandG = 0, demandX = 0;
        // A vector value held below 16 (D7) among the loop's: the XMM residency is budgeted
        // against the 16 such values share, as below v4. An all-packed loop keeps the whole file.
        bool loopBelow16 = false;
        for (VReg v : cand) if (xmmBelow16.count(v)) { loopBelow16 = true; break; }
        VRegList peakSet; const CFGBlock* peakBlk = nullptr; size_t peakPP = 0;
        for (CFGBlock* LB : L->blocks) {
            if (!LB || !LB->reachable || !LB->irBlock) continue;
            const size_t nIns = LB->irBlock->instructions.size();
            for (size_t i = 0; i <= nIns; ++i) {
                uint32_t g = 0, x = 0;
                VRegList here;
                auto count = [&](VReg vv) {
                    if (!x64::isVirtualReg(vv) || cand.count(vv)) return;
                    switch (classifyVreg(vv, fn)) {
                        case RegClass::XMM:
                            ++x;
                            if (xmmBelow16.count(vv)) loopBelow16 = true;
                            break;
                        case RegClass::GPR: ++g; here.push_back(vv); break;
                        case RegClass::MASK: break;   // no loop residency for a mask
                    }
                };
                forEachLiveVReg(liveness, regional, LB, i, count);
                // Keep the set at the PEAK point. `demand` is the number that
                // decides the budget, so when it turns out to be the binding
                // constraint the next question is always "which values are
                // these", and a bare count cannot answer it.
                if (g > demandG) { demandG = g; peakSet = here; peakBlk = LB; peakPP = i; }
                demandX = std::max(demandX, x);
            }
        }

        // Loop-border frequencies: gcc's ira_loop_border_costs sums the
        // frequencies of the region's ENTRY edges and EXIT edges, and the
        // three costs are built from those (ira-int.h):
        //   spill_inside  = entry*memLoad  + exit*memStore
        //   spill_outside = entry*memStore + exit*memLoad
        //   move_between  = regMove * (entry + exit)
        double entryFreq = 0.0, exitFreq = 0.0;
        {
            std::unordered_set<const CFGBlock*> inLoop(L->blocks.begin(), L->blocks.end());
            for (CFGBlock* LB : L->blocks) {
                if (!LB || !LB->reachable) continue;
                for (CFGBlock* P : LB->predecessors)
                    if (P && P->reachable && !inLoop.count(P))
                        entryFreq += static_cast<double>(BlockFrequencyAnalysis::freq(P));
                for (CFGBlock* S : LB->successors)
                    if (S && S->reachable && !inLoop.count(S))
                        exitFreq += static_cast<double>(BlockFrequencyAnalysis::freq(LB));
            }
        }
        // Relative move costs. gcc reads target tables
        // (ira_memory_move_cost / ira_register_move_cost); the only property
        // that matters here is that a memory access costs several times a
        // register move.
        const double kMemLoad = 4.0, kMemStore = 4.0, kRegMove = 1.0;
        const LoopRegionCosts border{ entryFreq * kMemLoad  + exitFreq * kMemStore,
                                      entryFreq * kMemStore + exitFreq * kMemLoad,
                                      kRegMove * (entryFreq + exitFreq), kMemLoad };
        BeladyWSet w;
        w.gpr = chooseLoopResident(L, RegClass::GPR, demandG, kGpr, fn, phiSlots, cand, readWeight,
                                   border, callee[classIndex(RegClass::GPR)],
                                   seatlessIn(loopSeatless, L, RegClass::GPR), liveness, regional,
                                   loopPinnedClass);
        const uint32_t kXmmLoop = loopBelow16 ? std::min<uint32_t>(kXmm, x64::NUM_XMM_REGS) : kXmm;
        w.xmm = chooseLoopResident(L, RegClass::XMM, demandX, kXmmLoop, fn, phiSlots, cand, readWeight,
                                   border, callee[classIndex(RegClass::XMM)],
                                   seatlessIn(loopSeatless, L, RegClass::XMM), liveness, regional,
                                   loopPinnedClass);
        loopPinned[L] = std::move(w);

        if (spillTracing(fn)) {
            std::fprintf(stderr,
                "[SPILL-REGION] %s: loop hdr=%s depth=%zu carried=%zu "
                "demandG=%u budgetG=%u keptG=%zu\n",
                fn->name.c_str(), blockId(L->header).c_str(), L->depth(), cand.size(),
                demandG, demandG >= kGpr ? 0u : kGpr - demandG,
                loopPinned[L].gpr.size());
            // Class reps only. Do NOT call slotForVreg here: it ALLOCATES a
            // slot id on first use, so printing slots from a diagnostic
            // assigns them itself and renumbers the very thing being
            // observed (and slot ids are not frame offsets either).
            std::fprintf(stderr, "[SPILL-REGION]   kept reps:");
            {
                auto kit = loopPinnedClass.find(L);
                if (kit != loopPinnedClass.end())
                    for (VReg rep : kit->second) std::fprintf(stderr, " v%d", static_cast<int>(rep.num()));
            }
            std::fprintf(stderr, "\n");
            std::fprintf(stderr, "[SPILL-REGION]   peak non-carried @ %s[%zu]:",
                         blockId(peakBlk).c_str(), peakPP);
            for (VReg v : peakSet) std::fprintf(stderr, " v%d", static_cast<int>(v.num()));
            std::fprintf(stderr, "\n");
        }
    }
}

// The memory-residency cost model's decisions (PHORM_MEM_COST_MODEL; see the model's comment
// at runMemResidencyCostModel): the values sent to memory for their whole range, and the per-region half --
// each loop's memory cost per class, and what a register inside the loop costs at its border.
struct MemResidencyCosts {
    VRegSet costResident;
    std::unordered_map<size_t, std::unordered_map<VReg, double>> memCostInLoop;   // by header id
    std::unordered_map<size_t, double> loopBorderCost;                             // by header id
    std::unordered_map<VReg, VReg> costClassOf;                                    // member -> rep
};

// The scale is gcc's, and the two constants are not free parameters.
// `ira_memory_move_cost[mode][class][0]` (store) and `[1]` (load) are
// what a memory access costs against a register operand; for x86
// integer registers the i386 back end reports about 4. `allows_mem`
// then subtracts exactly ONE from that (ira-costs.cc:729-739): an
// operand the instruction can take from memory still costs more than a
// register operand, it just no longer needs a separate load
// instruction. Reading that discount as "a folding use is FREE" would
// flatter memory by a factor of four.
static constexpr double kMemMoveCost = 4.0;
static constexpr double kAllowsMemDiscount = 1.0;

// Each value's width, for the fold test. A reload only folds at its consumer's width, so the
// model must apply the same test the fold does or memCost claims savings that the emitted
// code will not have.
//
// Its own size map rather than `defOf`, which deliberately skips phis
// (it exists to find remat roots). A loop-carried value IS phi-defined,
// so reading widths from defOf would report "unknown" for exactly the
// population this model is about, and every one of their uses would
// price as a real load whatever the opcode allows.
static std::unordered_map<VReg, uint8_t> vregWidths(CFG& cfg) {
    std::unordered_map<VReg, uint8_t> vregSize;
    std::vector<const Instruction*> phiDefs;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& I : blk->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(I);
            if (!x64::isVirtualReg(d)) continue;
            if (I.size) vregSize[d] = I.size;
            else if (I.op == OpRegistry::PHI) phiDefs.push_back(&I);
        }
    }
    // A phi carrying no width of its own takes the widest of its inputs.
    // Iterated because a phi's input can itself be a phi (a nested loop's
    // carried value); bounded by the chain length, which is small.
    for (size_t pass = 0; pass < phiDefs.size() + 1; ++pass) {
        bool changed = false;
        for (const Instruction* P : phiDefs) {
            uint8_t w = 0;
            for (VReg a : P->callArgs) {
                auto it = vregSize.find(a);
                if (it != vregSize.end() && it->second > w) w = it->second;
            }
            if (w && vregSize[P->rd] != w) { vregSize[P->rd] = w; changed = true; }
        }
        if (!changed) break;
    }
    return vregSize;
}

static uint8_t widthOf(const std::unordered_map<VReg, uint8_t>& vregSize, VReg v) {
    auto it = vregSize.find(v);
    return it == vregSize.end() ? 0 : it->second;
}

// What sending each congruence class to memory costs, by class rep, with its uses split by
// whether they fold. The non-folding uses are split by REASON too: "folded=0" alone cannot
// separate "the opcode does not take a memory operand" from "it would, but the widths
// disagree" -- and those need opposite fixes.
struct MemCostTally {
    std::unordered_map<VReg, double> memCost;
    std::unordered_map<VReg, uint32_t> foldedUses, loadedUses;
    std::unordered_map<VReg, uint32_t> widthBlocked;
};

// Accumulated onto the class rep, so a web pays for every reference any
// of its members makes. A COPY strictly INSIDE one class is web plumbing
// that disappears when the web goes to memory (both ends are the same
// slot), so it is charged nothing.
template <class FreqOf>
static void tallyMemCosts(CFG& cfg, FreqOf freqOf, const std::unordered_map<VReg, VReg>& congruence,
                          const std::unordered_map<VReg, uint8_t>& vregSize,
                          std::unordered_map<size_t, std::unordered_map<VReg, double>>& memCostInLoop,
                          MemCostTally& t) {
    auto& [memCost, foldedUses, loadedUses, widthBlocked] = t;
    // A value in no phi/COPY web is its own class of one.
    auto classOf = [&](VReg v) -> VReg {
        auto it = congruence.find(v);
        return it == congruence.end() ? v : it->second;
    };
    auto foldableUse = [&](const Instruction& I, VReg v) -> bool {
        if (I.op == OpRegistry::PHI) return false;   // a phi input is a copy
        if (!InstrAccess::useCanBeMemoryOperand(I, v)) return false;
        const uint8_t ds = widthOf(vregSize, v);
        return ds != 0 && ds == (I.size ? I.size : uint8_t(8));
    };
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        const double f = freqOf(blk.get());
        // Every loop containing this block, so a reference is charged to the
        // region it is in AND to every enclosing one -- gcc's allocno costs
        // are per region with the subloop totals propagated up
        // (`propagate_allocno_info`), which is what the second number in the
        // dump's `MEM:132,7252` is.
        std::vector<size_t> enclosing;
        for (const LoopInfo* L = blk->loop; L; L = L->parent)
            if (L->header) enclosing.push_back(L->header->id);
        auto chargeRegions = [&](VReg rep, double c) {
            for (size_t h : enclosing) memCostInLoop[h][rep] += c;
        };
        for (const Instruction& I : blk->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(I);
            const VReg dc = x64::isVirtualReg(d) ? classOf(d) : NO_REG;
            const bool intraClassCopy =
                (I.op == OpRegistry::PHI ||
                 (InstrAccess::virtualCopySource(I) != NO_REG && dc != NO_REG &&
                  classOf(I.rs1) == dc));
            if (intraClassCopy) continue;
            VRegList uses;
            InstrAccess::getUses(I, uses);
            for (VReg u : uses) {
                if (!x64::isVirtualReg(u)) continue;
                const VReg uc = classOf(u);
                // in_p: one load, discounted by one when the instruction
                // can take this operand from memory.
                if (foldableUse(I, u)) {
                    const double c = (kMemMoveCost - kAllowsMemDiscount) * f;
                    memCost[uc] += c;
                    chargeRegions(uc, c);
                    ++foldedUses[uc];
                } else {
                    memCost[uc] += kMemMoveCost * f;
                    chargeRegions(uc, kMemMoveCost * f);
                    ++loadedUses[uc];
                    if (InstrAccess::useCanBeMemoryOperand(I, u))
                        ++widthBlocked[uc];
                }
            }
            // out_p: one store per def.
            if (dc != NO_REG) {
                memCost[dc] += kMemMoveCost * f;
                chargeRegions(dc, kMemMoveCost * f);
            }
        }
    }
}

// ------------------------------------------------------------------
// MEMORY-RESIDENCY COST MODEL (PHORM_MEM_COST_MODEL, default on; its per-region half,
// PHORM_MEM_COST_REGION_DROPS, default off)
// ------------------------------------------------------------------
// gcc accumulates TWO costs per value --
// register (`ALLOCNO_HARD_REG_COSTS`) and MEMORY (`ALLOCNO_MEMORY_COST`,
// reduced per operand by `allows_mem`) -- and decides with ONE comparison,
// `if (min_full_cost > mem_cost) best_hard_regno = -1` (ira-color.cc:2308).
// Frequency appears on BOTH sides and cancels, so what decides is the
// ASYMMETRY -- does this reference need a real load -- and a one-sided weight
// cannot express that however it is scaled, tiered or re-ranked.
//
//   memCost(v)  what parking it costs, `ALLOCNO_MEMORY_COST`: per reference
//               and frequency-weighted, a def costs one store and a use one
//               load, each DISCOUNTED BY ONE when the instruction can take
//               that operand from memory (ira-costs.cc:729-739).
//               `useCanBeMemoryOperand` is gcc's `allows_mem`, applied at
//               the width the reload would carry -- pipeline.cpp's
//               foldSlotLoadIntoAlu rejects a width mismatch, so ignoring
//               width would price a fold that never happens.
//
//   regCost(v)  what a REGISTER charges this value. Read from
//               `assign_hard_reg` (ira-color.cc:2240-2295), where
//               `full_cost` for a candidate hard register is the value's
//               own per-reference class cost plus, when that register is
//               callee-saved and not already in use, `add_cost` -- the
//               save and the restore, at ENTRY and EXIT frequency
//               respectively (`targetm.callee_save_cost` over
//               `ira_memory_move_cost[mode][rclass][0]` / `[1]`). A value
//               live across a call is confined to a callee-saved seat here
//               exactly as it is there, and our own
//               emitCalleeSavedSaveRestore pays that same prologue store
//               and epilogue load. A value not live across a call is
//               charged nothing, because a volatile register costs nothing
//               to use.
//
// WHERE CONTENTION ENTERS: NOT as a cost. gcc EXCLUDES the registers taken by
// conflicting allocnos (`check_hard_reg_p` against `conflicting_regs`) and
// minimises over what is left; if nothing is left it fails to memory. There
// is no frequency-weighted "how contested is this block" term anywhere in
// the comparison. Belady's overflow handling already IS that exclusion, so
// the model must not re-price it. A "relief" term (the frequency of the
// contested blocks a value is live in) measures badly: it credits the value
// with the whole of what a contested block costs, while the actual
// alternative is Belady spilling somebody else over just the stretch that
// overflows -- strictly cheaper than any whole-range memCost, and not
// priceable here without running Belady.
//
// WHAT THIS ACTUALLY DECIDES, then: a value live across a call whose
// references are cheap in memory loses its callee-saved seat, because the
// seat costs a push and a pop that memory does not (e.g. loop control whose
// only use folds into a `cmp`, as opposed to an accumulator).
//
// The decision is taken ONCE, here, for the whole live range -- `isForced`
// consults it, giving reload-at-use with a store after the def -- rather
// than being re-decided at each overflow point the way Belady's distance
// ordering is.
//
// THE UNIT IS THE CONGRUENCE CLASS, not the value, because that is what
// residency propagates over whether the model says so or not: the phi
// congruence slot classes take a spilled phi input's whole web to
// memory with it. Costing one member alone would read an accumulator's
// INITIALISER as two cheap references and park it, then pay the whole
// web's per-iteration references in the inner loop. (`costResident`.)
// PER-REGION half of the model, consumed at the loop headers. gcc
// decides residency once per (pseudo, REGION), not once per pseudo, and
// often gives one pseudo DIFFERENT answers in different regions (a
// register at function level, memory inside its loops). A whole-function
// decision cannot express that in either direction.
//
// Our analogue of a region decision is the loop-header drop: a value not
// kept in W at a header is memory-resident for that loop and reloads at its
// real use. That machinery already exists with two BOOLEAN candidate tests
// (`!usedHere` -- no references in the loop at all; `usedOnlyInColdBlocks`).
// These maps generalise both into the cost comparison they approximate.
template <class FreqOf, class LoopEntryFreq>
static void runMemResidencyCostModel(CFG& cfg, const Function* fn, FreqOf freqOf,
                                     LoopEntryFreq loopEntryFreq, const VRegSet& acrossCallGpr,
                                     const VRegSet& acrossCallXmm, CalleeDemand gprDemand,
                                     CalleeDemand xmmDemand, const VRegSet& unspillable,
                                     const std::unordered_map<VReg, InstrVec>& rematChains,
                                     const VRegSet* forcedSpill,
                                     const std::unordered_map<VReg, std::string>& defRender,
                                     MemResidencyCosts& out) {
    VRegSet& costResident = out.costResident;
    auto& memCostInLoop = out.memCostInLoop;
    auto& loopBorderCost = out.loopBorderCost;
    auto& costClassOf = out.costClassOf;
        std::unordered_map<VReg, VReg> congruence;    // member -> class rep
        // Phis only: those are the values the slot classes below actually give
        // one slot, and so the only ones an in-class reference costs nothing.
        buildCongruenceClasses(cfg, /*joinCopies=*/false, congruence);
        std::unordered_map<VReg, std::vector<VReg>> classMembers;
        for (const auto& [v, rep] : congruence) classMembers[rep].push_back(v);
        const std::unordered_map<VReg, uint8_t> vregSize = vregWidths(cfg);
        auto sizeOf = [&](VReg v) -> uint8_t { return widthOf(vregSize, v); };
        costClassOf = congruence;
        MemCostTally tally;
        tallyMemCosts(cfg, freqOf, congruence, vregSize, memCostInLoop, tally);
        auto& [memCost, foldedUses, loadedUses, widthBlocked] = tally;

        // What a register costs INSIDE one loop, when the value is in memory
        // outside it: `ira_loop_border_costs::spill_inside_loop_cost` -- a load
        // on entry and a store on exit, paid once per ENTRY to the loop, not
        // once per iteration. So the frequency is the loop's entry edge, which
        // is the header's frequency divided by its trip count -- available
        // directly as the non-back-edge predecessor's frequency.
        for (auto& Lp : cfg.loops) {
            const LoopInfo* L = Lp.get();
            if (!L || !L->header) continue;
            // One load in, one store out.
            loopBorderCost[L->header->id] = 2.0 * kMemMoveCost * loopEntryFreq(L);
        }

        // The register side. `add_cost` in assign_hard_reg: a callee-saved
        // register has to be saved in the prologue and restored in the
        // epilogue, charged at ENTRY and EXIT frequency respectively -- and
        // that is the only charge a plain GPR carries there, since a volatile
        // costs nothing to use. Our emitCalleeSavedSaveRestore emits exactly
        // that store and that load.
        //
        // Charged to every across-call class rather than only to one that needs
        // a NEW callee-saved register, which is what gcc's
        // `calculate_saved_nregs` tests. We cannot know that before colouring;
        // the approximation errs towards charging, and the callee-saved
        // sub-budget model says a marginal across-call value does generally
        // cost another seat.
        // Exit blocks by SHAPE (no successors) rather than by looking for a
        // return opcode: this pass runs before cc_lowering, which is what turns
        // RETURN into X86_RET, so an opcode test here would silently depend on
        // pipeline position.
        double entryFreq = 1.0, exitFreq = 0.0;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            if (blk.get() == cfg.entry) entryFreq = freqOf(blk.get());
            if (blk->successors.empty()) exitFreq += freqOf(blk.get());
        }
        // gcc: entry_cost from `ira_memory_move_cost[mode][rclass][0]` at entry
        // frequency, exit_cost from `[1]` at exit frequency.
        const double calleeSaveCost =
            kMemMoveCost * entryFreq + kMemMoveCost * exitFreq;
        // Either file: a Win64 vector value across a call is confined to xmm6-15, whose save
        // and restore cost what a GPR's do. SysV's confine nothing (no callee-saved XMM), so
        // there a vector value is charged nothing and never goes to memory here. The files'
        // values never share a number, so a class is in at most one of the two sets.
        auto acrossCall = [&](VReg v) { return acrossCallGpr.count(v) > 0 || acrossCallXmm.count(v) > 0; };
        auto regCostOf = [&](VReg rep) -> double {
            auto it = classMembers.find(rep);
            if (it == classMembers.end())
                return acrossCall(rep) ? calleeSaveCost : 0.0;
            for (VReg m : it->second)
                if (acrossCall(m)) return calleeSaveCost;
            return 0.0;
        };

        auto eligibleValue = [&](VReg v) -> bool {
            if (!x64::isVirtualReg(v)) return false;
            if (unspillable.count(v)) return false;
            // A vector value wider than an xmm keeps no callee-saved register across a call
            // (Win64 saves only the low 128 bits), so no seat is at stake for it.
            const RegClass c = classifyVreg(v, fn);
            if (c == RegClass::MASK) return false;
            if (c == RegClass::XMM && widerThanXmm(fn->typeOf(v).bytes)) return false;
            // A rematerializable value is recomputed, never stored: memory
            // residency is strictly worse for it, whatever the costs say.
            if (rematChains.count(v)) return false;
            // Already memory-only via the accumulator transform (mem-pin-vars).
            if (forcedSpill && forcedSpill->count(v) > 0) return false;
            return true;
        };
        // A class goes to memory as a UNIT or not at all, so one ineligible
        // member disqualifies all of them -- designating the rest would leave
        // the web split between a register and a slot, which is the split the
        // congruence machinery exists to prevent.
        auto eligible = [&](VReg rep) -> bool {
            if (!eligibleValue(rep)) return false;
            auto it = classMembers.find(rep);
            if (it == classMembers.end()) return true;      // class of one
            for (VReg m : it->second)
                if (!eligibleValue(m)) return false;
            return true;
        };
        // ONE comparison per class, gcc's: `if (min_full_cost > mem_cost)`. The
        // register side's charge is real only for a class whose leaving frees a
        // callee-saved register (lowersCalleeDemand): one held across the calls
        // beside another that keeps the register would pay its loads and save
        // nothing (tre_fp's `n` on SysV, measured +3.7%). gcc asks the same
        // (`calculate_saved_nregs`). So the decisions couple through the demand:
        // cheapest memory cost first, each value taken while it still lowers it.
        size_t candidates = 0;
        std::vector<VReg> reps;
        for (const auto& [rep, ms] : classMembers) { (void)ms; reps.push_back(rep); }
        for (const auto& [v, c] : memCost)
            if (!classMembers.count(v)) { (void)c; reps.push_back(v); }
        // Deterministic order: the TRACE and the tie-break must not depend on
        // hash iteration order.
        std::sort(reps.begin(), reps.end());
        auto memCostOf = [&](VReg rep) {
            auto mc = memCost.find(rep);
            return mc == memCost.end() ? 0.0 : mc->second;
        };
        auto membersOf = [&](VReg rep) {
            std::vector<VReg> ms{rep};
            auto it = classMembers.find(rep);
            if (it != classMembers.end())
                for (VReg m : it->second) if (m != rep) ms.push_back(m);
            return ms;
        };
        // The unit is the VALUE a register holds: classes whose across-call members are copies
        // of one value (an -O0 `movsd x139, x138` beside its source) free a register only
        // together, so they go to memory together, at the sum of their memory costs, or not
        // at all -- and not at all if one of them is ineligible.
        struct ValueGroup { double mem = 0.0; bool ok = true; std::vector<VReg> reps; };
        std::unordered_map<VReg, size_t> groupOfRoot;
        std::vector<ValueGroup> groups;
        for (VReg rep : reps) {
            if (!(regCostOf(rep) > 0.0)) continue;   // not across a call: no register to free
            const bool ok = eligible(rep);
            if (ok) ++candidates;
            size_t g = groups.size();
            for (VReg m : membersOf(rep)) {
                if (!acrossCall(m)) continue;
                auto it = groupOfRoot.find(gprDemand.rootOf(m));
                if (it != groupOfRoot.end()) { g = it->second; break; }
            }
            if (g == groups.size()) groups.push_back(ValueGroup{});
            for (VReg m : membersOf(rep))
                if (acrossCall(m)) groupOfRoot.emplace(gprDemand.rootOf(m), g);
            groups[g].mem += memCostOf(rep);
            groups[g].ok = groups[g].ok && ok;
            groups[g].reps.push_back(rep);
        }
        std::vector<size_t> cheaper;   // groups whose memory beats the register's charge
        for (size_t g = 0; g < groups.size(); ++g)
            if (groups[g].ok && calleeSaveCost > groups[g].mem) cheaper.push_back(g);
        std::stable_sort(cheaper.begin(), cheaper.end(),
                         [&](size_t a, size_t b) { return groups[a].mem < groups[b].mem; });
        for (size_t g : cheaper) {
            std::vector<VReg> members;
            for (VReg rep : groups[g].reps)
                for (VReg m : membersOf(rep)) members.push_back(m);
            const VReg lead = groups[g].reps.front();
            CalleeDemand& demand = classifyVreg(lead, fn) == RegClass::XMM ? xmmDemand : gprDemand;
            size_t peak = 0;
            if (!demand.takeOut(members, peak)) {
                CFG_DEBUG_PRINT("BeladySpill", "  cost-model value v%d (%zu classes) declined: memCost=%.3g < regCost=%.3g,"
                                " but its register stays taken (callee-saved peak %zu)\n",
                                static_cast<int>(lead.num()), groups[g].reps.size(), groups[g].mem,
                                calleeSaveCost, peak);
                continue;
            }
            for (VReg m : members) costResident.insert(m);
            CFG_DEBUG_PRINT("BeladySpill", "  cost-model value v%d (%zu classes) -> MEMORY: memCost=%.3g < regCost=%.3g\n",
                            static_cast<int>(lead.num()), groups[g].reps.size(), groups[g].mem, calleeSaveCost);
            if (!cfgDebugActive()) continue;
            for (VReg rep : groups[g].reps) {
                auto memIt = classMembers.find(rep);
                auto dr = defRender.find(rep);
                CFG_DEBUG_PRINT("BeladySpill",
                    "  cost-model class v%d (%zu values) -> MEMORY "
                    "(regCost=%.3g memCost=%.3g size=%u folded=%u loaded=%u "
                    "width-blocked=%u across-call=1) rep def: %s\n",
                    static_cast<int>(rep.num()),
                    memIt == classMembers.end() ? size_t(1) : memIt->second.size(),
                    regCostOf(rep), memCostOf(rep), (unsigned)sizeOf(rep),
                    foldedUses.count(rep) ? foldedUses[rep] : 0u,
                    loadedUses.count(rep) ? loadedUses[rep] : 0u,
                    widthBlocked.count(rep) ? widthBlocked[rep] : 0u,
                    dr == defRender.end() ? "?(phi)" : dr->second.c_str());
            }
        }

        if (cfgDebugActive()) {
            CFG_DEBUG_PRINT("BeladySpill",
                "%s: cost-model %zu candidate classes, %zu values "
                "memory-resident (calleeSaveCost=%.3g entryFreq=%.3g "
                "exitFreq=%.3g)\n",
                fn ? fn->name.c_str() : "?", candidates, costResident.size(),
                calleeSaveCost, entryFreq, exitFreq);
            // WHY IT DECLINED, for the across-call classes -- the only ones the
            // comparison can ever send to memory. A bare "0 designated" cannot
            // be told apart from "no value is live across a call here", and
            // those need opposite fixes. `width-blocked` separates the third
            // case: the use WOULD take a memory operand, the widths disagree.
            std::vector<std::pair<VReg, double>> rest;
            for (VReg rep : reps) {
                if (!eligible(rep) || costResident.count(rep)) continue;
                if (!(regCostOf(rep) > 0.0)) continue;      // not across a call
                auto mc = memCost.find(rep);
                rest.emplace_back(rep, mc == memCost.end() ? 0.0 : mc->second);
            }
            std::sort(rest.begin(), rest.end(),
                      [](const auto& a, const auto& b) { return a.second < b.second; });
            for (size_t i = 0; i < rest.size() && i < 5; ++i) {
                const VReg v = rest[i].first;
                CFG_DEBUG_PRINT("BeladySpill",
                    "  cost-model declined class v%d memCost=%.3g vs "
                    "regCost=%.3g (size=%u folded=%u loaded=%u "
                    "width-blocked=%u)\n",
                    static_cast<int>(v.num()), rest[i].second, regCostOf(v), (unsigned)sizeOf(v),
                    foldedUses.count(v) ? foldedUses[v] : 0u,
                    loadedUses.count(v) ? loadedUses[v] : 0u,
                    widthBlocked.count(v) ? widthBlocked[v] : 0u);
            }
        }
}

// One run of the spiller: its working state and the phases that share it. The spiller's
// own fields are reference members under the names the phases use.
struct BeladyRun {
    BeladySpiller& spiller;
    CFG& cfg;
    AnalysisManager& am;
    const uint32_t& k_gpr_;
    const uint32_t& k_xmm_;
    const uint32_t& k_mask_;
    uint32_t& numSpillsGpr_;
    uint32_t& numReloadsGpr_;
    uint32_t& numSpillsXmm_;
    uint32_t& numReloadsXmm_;
    uint32_t& numSpillsMask_;
    uint32_t& numReloadsMask_;
    int32_t& maxSlot_;
    uint32_t& maxPressureGpr_;
    uint32_t& maxPressureXmm_;
    uint32_t& numRemats_;
    const VRegSet*& forcedSpill_;
    const InvariantArgSlots*& argSlots_;
    const MemPinCandidates*& memPinCandidates_;
    VRegSet& dynamicPinned_;
    VRegToVReg& freshToOrig_;
    std::unordered_map<VReg, int32_t>& entryLiveInSpillSlots_;

    BeladyRun(BeladySpiller& s, CFG& c, AnalysisManager& a)
        : spiller(s), cfg(c), am(a), k_gpr_(s.k_gpr_), k_xmm_(s.k_xmm_), k_mask_(s.k_mask_),
          numSpillsGpr_(s.numSpillsGpr_), numReloadsGpr_(s.numReloadsGpr_),
          numSpillsXmm_(s.numSpillsXmm_), numReloadsXmm_(s.numReloadsXmm_),
          numSpillsMask_(s.numSpillsMask_), numReloadsMask_(s.numReloadsMask_),
          maxSlot_(s.maxSlot_), maxPressureGpr_(s.maxPressureGpr_),
          maxPressureXmm_(s.maxPressureXmm_), numRemats_(s.numRemats_),
          forcedSpill_(s.forcedSpill_), argSlots_(s.argSlots_), memPinCandidates_(s.memPinCandidates_),
          dynamicPinned_(s.dynamicPinned_), freshToOrig_(s.freshToOrig_),
          entryLiveInSpillSlots_(s.entryLiveInSpillSlots_) {}

    bool run();

    // ---- what the setup reads off the function (see run for each) ----
    std::optional<cfg_pass_timer::Scope> tempPhase;   // TEMP-BELADY-PHASES
    Function* fn = cfg.function;
    std::unordered_map<const LoopInfo*, int64_t> provenTrips;
    std::shared_ptr<SsaLivenessResult> liveness;
    const RegionalLivenessResult* regional = nullptr;
    NextUseDistanceAnalysis nud;        // built lazily, by ensureNud
    bool nudBuilt = false;
    // Each class's callee-saved constraint, indexed by classIndex (CalleeSeats).
    std::array<CalleeSeats, kNumSpillClasses> callee{};
    // The GPR class's confined values, which its cold/transit rules also take as their candidates.
    VRegSet& acrossCallGpr = callee[classIndex(RegClass::GPR)].confined;
    const CalleeSeats& calleeOf(RegClass c) const { return callee[classIndex(c)]; }
    LoopSeatlessMap loopSeatless;
    // GCC lra-remat's recompute-from-live-inputs, and the split around a call built on it.
    const bool rematFromLive = kSpillRematFromLive.asBool();
    ColorSet allGprColours{};
    ColorSet allXmmColours{};
    // The colours each constrained value may not hold: a GPR's crossing clobbers
    // (crossingLostColours), a vector value's 16..31 at a 32-register target when it must
    // stay below 16 (InstrAccess::vecOperandBelow16). One map: the two files' values never
    // share a number.
    std::unordered_map<VReg, ColorSet> crossLost;
    bool xmmBelow16 = false;            // some vector value is held below 16 on a 32-register file
    VRegSet xmmBelow16Values;           // which ones (InstrAccess::vecValuesBelow16)
    std::vector<ColorSet> hallAllowed;  // setFits' scratch
    std::unordered_map<VReg, uint32_t> operandForbidSeats;
    uint32_t lowPeakGpr = 0, lowPeakXmm = 0;
    // The low-pressure scan's verdict, for the fast path `run` takes once the cost model
    // (in prescanLoops) has had its say.
    bool lowPressureRun = false;
    bool ymmFn = false;
    SpillDefs spillDefs;
    const std::unordered_map<VReg, std::string>& defRender = spillDefs.render;
    const std::unordered_map<VReg, size_t>& debugUseCount = spillDefs.useCount;
    const std::unordered_map<VReg, const CFGBlock*>& defSiteBlock = spillDefs.defSite;
    std::unordered_map<VReg, InstrVec>& rematChains = spillDefs.rematChains;
    const std::unordered_map<VReg, std::vector<RematFromLive>>& liveRematDef = spillDefs.liveRemat;
    size_t numLiveRemats = 0;
    size_t numCallSplits = 0;
    std::unordered_map<size_t, std::unordered_set<VReg>> liveOutOf;   // inLiveOut's cache
    std::unordered_set<VReg> splitApproved;
    std::unordered_map<VReg, InstrVec> ymmFromGpr;
    PreSpillSnapshot preSpillIr;
    bool verifyRecon = false;
    VRegToVReg& freshToOrig = freshToOrig_;
    VRegSet unspillable;
    PhiSlotClasses phiSlots;
    std::unordered_map<VReg, int32_t> slotOf;
    int32_t nextSlot = 0;
    std::optional<VRegMinter> rematMinter;
    // The set of vregs that live in memory at some point (see run).
    VRegSet spilled;
    std::unordered_map<VReg, VReg> phiInputToResult;
    std::unordered_map<VReg, std::string> spillWhy;
    std::unordered_map<VReg, const CFGBlock*> droppedAt;
    bool newPolicyHere = false;
    bool eagerPhiSpill = false;
    bool storeAtDrop = false;
    std::unordered_map<VReg, std::unordered_set<size_t>> droppedPlacingPhis;
    using WSet = BeladyWSet;
    std::vector<WSet> Wentry, Wexit;
    std::unordered_map<size_t, VRegSet> regionDropped;
    std::unordered_map<size_t, std::vector<LoopInfo*>> exitOfLoops;
    std::vector<bool> visited;
    std::vector<InstrVec> sweptIr;      // each block's rewrite, applied after the sweep
    bool useBfi = false;
    std::unordered_map<const CFGBlock*, double> blockFreq;
    std::unordered_map<VReg, double> refWeight;
    MemResidencyCosts memCosts;
    VRegSet& costResident = memCosts.costResident;
    std::unordered_map<size_t, std::unordered_map<VReg, double>>& memCostInLoop = memCosts.memCostInLoop;
    std::unordered_map<size_t, double>& loopBorderCost = memCosts.loopBorderCost;   // by header id
    std::unordered_map<VReg, VReg>& costClassOf = memCosts.costClassOf;            // member -> rep
    const bool costModelOn = kMemCostModel.asBool() && memCostModelApplies(fn);
    const bool costRegionDropsOn = costModelOn && kMemCostRegionDrops.asBool();
    std::unordered_map<size_t, VRegSet> usedInLoopByHeader;
    std::unordered_map<size_t, VRegSet> definedInLoopByHeader;
    std::unordered_map<size_t, BeladyHeaderPhis> headerPhiInfo;
    std::unordered_map<const LoopInfo*, WSet> loopPinned;
    std::unordered_map<const LoopInfo*, std::unordered_set<VReg>> loopPinnedClass;
    std::unordered_map<uint64_t, bool> coldMemo;   // usedOnlyInColdBlocks' memo
    const bool preferReadonlyVictim = kSpillPreferReadonly.asBool();
    std::unordered_map<VReg, VReg> rmwClassOf;
    std::unordered_map<VReg, std::unordered_set<const LoopInfo*>> rmwUpdateLoops;
    const bool coldTrace = kColdFreqTrace.asBool();
    std::optional<LoopHotness> hotness;
    bool ymmSplittable = false;
    // Per-block peak of GPR seats in use, POST-SPILL (see run).
    std::vector<uint32_t> blockMaxWg;

    // ---- after the sweep (see each step) ----
    std::unordered_map<VReg, CFGBlock*> defBlockOf;     // each spilled value's def block
    VRegSet phiResultVregs;
    std::set<std::pair<const CFGBlock*, VReg>> entryEdgeReloads;   // (pred, operand)
    VRegList deferredStores;
    VRegSet deferredSet;   // the same values, for lookup
    struct DropEdge { CFGBlock* P; CFGBlock* S; };
    std::unordered_map<VReg, std::vector<DropEdge>> dropEdgesOf;
    std::map<std::pair<size_t, size_t>, double> origEdgeCost;   // (pred id, succ id)
    std::unordered_map<CFGBlock*, InstrVec> edgeReloads;
    std::unordered_set<uint64_t> edgeReloadDone;  // (p->id << 32) | v
    const bool splitCriticalReloads = kSpillReloadsOnEdge.asBool();
    struct EdgeCode { CFGBlock* pred = nullptr; CFGBlock* succ = nullptr; InstrVec code; };
    std::map<std::pair<size_t, size_t>, EdgeCode> criticalEdgeCode;
    std::set<std::tuple<size_t, size_t, VReg>> criticalEdgeDone;
    std::unordered_map<VReg, std::vector<CFGBlock*>> connectReloadedAt;
    std::unordered_map<const LoopInfo*, uint32_t> loopPeakG, loopPeakX, loopHeldG, loopHeldX;
    bool reloadAvailableAt(CFGBlock* p, VReg v);
    bool heldAtEntry(const CFGBlock* B, VReg v);
    bool wexitHas(CFGBlock* P, RegClass c, VReg v) { return Wexit[P->id].has(c, v); }
    bool residencyHoldFits(CFGBlock* p, RegClass c);
    void needReloadOnEdge(CFGBlock* p, VReg v, CFGBlock* succ, bool force);

    using DefSites = std::unordered_map<VReg, std::pair<CFGBlock*, size_t>>;

    // ---- step 4b, store at drop (see storeAtDrops) ----
    size_t nOrig = 0;   // the blocks before connect minted any
    struct Site { CFGBlock* B; size_t idx; };
    std::unordered_map<VReg, std::vector<Site>> dropStores;
    // The must-analysis for one value: the stores it places on current edges (Q, S), the
    // drop stores it finds never needed, and what the plan costs.
    struct Plan {
        std::vector<std::pair<CFGBlock*, CFGBlock*>> edges;   // stores to place
        std::vector<Site> redundant;                          // drop stores never needed
        double cost = 0.0;
    };
    // What one instruction does to "the slot holds v": a store of v makes it current;
    // another store into the slot, or a new value of v (a def, a phi), makes it stale.
    enum class SlotEv { Read, Store, Stale };
    struct SlotEvent { size_t idx; SlotEv ev; };
    using SlotEvents = std::unordered_map<size_t, std::vector<SlotEvent>>;   // per block id
    // Every instruction that can be a slot event of a deferred value, indexed once: the
    // analysis reads these lists instead of every instruction. Nothing between the index
    // and the commit changes the IR, so the index stays exact.
    struct PhiUse { CFGBlock* B; size_t j; };
    struct SpillAt { Site at; VReg value; };
    std::unordered_map<VReg, std::vector<Site>> readsOf, storesOf, defsOf;
    std::unordered_map<VReg, std::vector<PhiUse>> phiUsesOf;
    std::unordered_map<int32_t, std::vector<SpillAt>> spillsBySlot;
    // A plan variant whose stores inside `roots` move onto those loops' entry edges: the
    // drop stores (`absent`, left out of the events) and drop edges inside them go.
    struct ForeignHoist {
        std::vector<const LoopInfo*> roots;
        std::vector<Site> absent;
        std::vector<std::pair<CFGBlock*, CFGBlock*>> entryEdges;
    };
    std::vector<CFGBlock*> allBlocks;
    size_t oracleChecks = 0;
    CFGBlock* origOf(CFGBlock* Q);
    bool heldAtExit(CFGBlock* Q, VReg v);
    double edgeCostOf(CFGBlock* Q, CFGBlock* S);
    CFGBlock* currentEdge(CFGBlock* P, CFGBlock* S);
    VRegSet memoryPhisAtDef();
    static void eraseAll(std::vector<Site>& sites);
    // The constants the const hoist moved to a preheader's tail.
    VRegSet hoistedConstants;
    size_t dropStorePos(CFGBlock* P, VReg v);
    void collectDropStores();
    void dropUnheldStores();
    void indexSlotEvents();
    static std::set<std::pair<size_t, size_t>> siteSet(const std::vector<Site>& sites);
    bool inLoopOrOnItsEdge(const LoopInfo* L, CFGBlock* B);
    bool edgeInRoots(const ForeignHoist& h, CFGBlock* Q, CFGBlock* S);
    bool analyzeOver(VReg v, const std::vector<CFGBlock*>& blocks, const CFGBlock* source,
                     const SlotEvents& evs, Plan& plan, std::string& why, const ForeignHoist* hoist);
    SlotEvents eventsFor(VReg v);
    bool analyzeWhole(VReg v, Plan& plan, std::string& why);
    std::vector<CFGBlock*> narrowBlocks(VReg v, const SlotEvents& evs, CFGBlock*& D);
    bool analyze(VReg v, Plan& plan, std::string& why);
    double defCostOf(VReg v, const DefSites& defs);
    static bool enclosesOrIs(const LoopInfo* outer, const LoopInfo* inner);
    const LoopInfo* edgeLoop(CFGBlock* Q, CFGBlock* S);
    std::vector<const LoopInfo*> foreignLoops(VReg v, const Plan& plan, const LoopInfo* ld);
    bool hoistOutOfForeignLoops(VReg v, const std::vector<const LoopInfo*>& roots,
                                const LoopInfo* ld, Plan& out, std::string& why);
    std::unordered_map<VReg, Plan> planDropStores(VRegSet& atDef, const DefSites& defsNow);
    void commitDropStores(const std::unordered_map<VReg, Plan>& plans, const DefSites& defsNow);

    // ---- one block of the sweep (sweepBlock) ----
    // The block's working sets, its rewrite, the live values the current eviction took out
    // of a set (stored by the caller where the value leaves its register, kSpillStoreAtDrop),
    // and the border restores it emits after its phis. A piece of the sweep opens with a
    // structured binding of the fields it reads.
    struct BlockSweep {
        CFGBlock* B;
        VRegSet Wg, Wx, Wm;
        InstrVec out;
        VRegList evictedLive;
        InstrVec regionRestoreInstrs;
        size_t regionRestoreAt = 0;
        VRegSet& pickWref(RegClass c) { return c == RegClass::XMM ? Wx : c == RegClass::MASK ? Wm : Wg; }
    };
    // A loop header's entry decision (headerEntrySet): what its loop reads, defines and
    // merges, and the loop's pre-trim pressure with the drops it opens.
    struct HeaderEntry {
        const VRegSet& usedHere;
        const VRegSet& definedHere;
        const BeladyHeaderPhis& hpi;
        std::unordered_map<VReg, bool> notHeldMemo;
        bool transitDropOK = false;
        int peakG = 0, peakGCallee = 0, peakX = 0;
        bool xmmTransitDropOK = false;
        int regionExcess = 0;
        std::unordered_set<VReg> quantizedTransitDrop, costRegionDrop;
    };
    const bool keepInvariantTransit = kKeepInvariantTransit.asBool();
    void noteMaxG(CFGBlock* B, size_t n);
    void addLiveInByClass(BlockSweep& s);
    void entrySet(BlockSweep& s);
    void headerEntrySet(BlockSweep& s);
    bool notHeldOnEntry(HeaderEntry& h, CFGBlock* B, VReg vr);
    bool notResidentHere(HeaderEntry& h, CFGBlock* B, VReg vr);
    void headerTransitPressure(HeaderEntry& h, CFGBlock* B);
    void costRegionDrops(HeaderEntry& h, CFGBlock* B);
    void quantizedTransitDrops(HeaderEntry& h, CFGBlock* B);
    void headerHandle(BlockSweep& s, HeaderEntry& h, VReg vr);
    void joinEntrySet(BlockSweep& s);
    void settleEntrySet(BlockSweep& s);
    void dropDead(BlockSweep& s, size_t pp);
    void ensureSpace(BlockSweep& s, RegClass cls, size_t pp, const VRegSet& excluded, VReg incoming);
    void traceEvictScan(CFGBlock* B, const VRegSet& W, size_t pp, uint32_t k, const char* driverName,
                        const VRegSet& excluded, const VRegSet& confined, bool subBudgetDriving,
                        bool crossDriving, VReg victim);
    void storeEvicted(BlockSweep& s, size_t at, size_t pp);
    void recordPressure(BlockSweep& s, size_t pp);
    void sweepInstr(BlockSweep& s, size_t i);
    void seatUses(BlockSweep& s, size_t i);
    void splitAroundCall(BlockSweep& s, size_t i);
    const InstrVec* ymmRecomputeAfter(const BlockSweep& s, size_t i, VReg v);
    // Whether a value of v's class and width held through loop L meets a site there that
    // leaves it no register (loopSeatless).
    bool seatlessThrough(const LoopInfo* L, VReg v) const {
        const RegClass c = classifyVreg(v, fn);
        if (seatlessIn(loopSeatless, L, c)) return true;
        if (c != RegClass::XMM || !L) return false;
        const auto it = loopSeatless.find(L);
        return it != loopSeatless.end() && it->second.wide && widerThanXmm(fn->typeOf(v).bytes);
    }
    void enforceSiteSeats(BlockSweep& s, size_t i);
    void seatDef(BlockSweep& s, size_t i, size_t instrAt);
    void finishBlock(BlockSweep& s);

    // ---- the phases ----
    std::optional<bool> setUp();
    void prescanLoops();
    void sweepBlock(CFGBlock* blk);
    void writeBackAndSpillPhis();
    void restoreRegionBorders();
    void hoistFreeConstants();
    void storeAfterDefs();
    void connectEdges();
    void connectInto(CFGBlock* s);
    void placeEdgeCode();
    void storeAtDrops();
    void reconstructAndCheck();
    void dropDeadSplitOriginals();

    // ---- the run-wide helpers (see each definition) ----
    void ensureNud();
    ColorSet lostOf(VReg v);
    bool setFits(RegClass c, const VRegSet& S, VReg extra);
    bool lowPressureNoOp();
    bool inLiveOut(const CFGBlock* blk, VReg v);
    bool isLiveAt(const CFGBlock* blk, size_t pp, VReg v);
    // isLiveAt's per-block facts, which a scan of the block decides: the edge rule's tail jump
    // (edgeSplitTailJmp) and the first terminator. Kept per block id and recomputed when the
    // block's instruction vector is replaced or resized.
    struct BlockShape {
        const Instruction* data = nullptr;
        size_t n = SIZE_MAX;
        size_t tailJmp = SIZE_MAX;
        size_t firstTerm = 0;
    };
    std::vector<BlockShape> blockShape;
    const BlockShape& shapeOf(const CFGBlock* blk);
    bool writesAllFlags(const Instruction& in);
    // What splittableAt's last call is followed by, kept for the next value asked about there.
    // Recomputed, as BlockShape is, when the block's instruction vector is replaced or resized.
    struct AfterCall {
        const Instruction* data = nullptr;
        size_t n = 0;
        size_t call = 0;
        bool callFollows = false;   // another call follows in the block
        VRegSet reads;              // read up to it, its own operands included, or to the block's end
    };
    AfterCall afterCall;
    bool splittableAt(CFGBlock* B, size_t i, VReg v);
    VReg slotClassFind(VReg v) { return phiSlots.find(v); }
    int32_t slotForVreg(VReg v0);
    void recordSpill(RegClass c);
    void recordReload(RegClass c);
    uint32_t pickK(RegClass c);
    void markSpilledWhy(VReg v, const char* why, VReg via);
    void markSpilled(VReg v, const char* why) { markSpilledWhy(v, why, NO_REG); }
    Instruction slotStoreOf(VReg v);
    Instruction defStoreOf(VReg v);
    DefSites firstDefSites();
    static size_t storeAfterDefAt(const CFGBlock* b, size_t defIdx);
    struct PendingStore { size_t pos; Instruction instr; };
    using PendingStores = std::unordered_map<CFGBlock*, std::vector<PendingStore>>;
    static void insertPending(PendingStores& pending);
    std::string defText(VReg v);
    double freqOf(const CFGBlock* b);
    double loopEntryFreq(const LoopInfo* L);
    double costMemInLoop(VReg v, size_t headerId);
    VRegSet purePhiOperandsOf(CFGBlock* B);
    bool loopHeaderedBy(CFGBlock* B);
    const char* forcedWhy(VReg v);
    bool isForced(VReg v) { return forcedWhy(v) != nullptr; }
    void promoteOnEvict(VReg victim);
    bool writtenInLoop(VReg v, const LoopInfo* L);
    const std::unordered_set<size_t>& hotBlocksOf(LoopInfo* L) { return hotness->hotBlocksOf(L); }
    bool usedOnlyInColdBlocks(VReg v, LoopInfo* L0);
    bool hotInEnclosingLoop(VReg v, LoopInfo* L) { return hotness->hotInEnclosingLoop(v, L); }
    bool rematCheap(VReg v) const;
    bool loopPinnedHas(CFGBlock* B, RegClass c, VReg x);
    void trimToK(RegClass c, VRegSet& W, CFGBlock* B);
    // SEATS, not vregs: copies of one value live together hold one register, as value-based
    // interference lets the colourer seat them (ifrules::CopyValues, belady-seats). Counting each
    // vreg would evict values for registers the colourer never needs.
    //
    // Credited only to a copy DEFINED IN THE BLOCK asking, with nothing on its chain reinstanced
    // (spilled, dropped or evicted): a copy made here reads its source's instance here, whatever
    // that becomes, so the two stay one value. A copy from another block does not: a spill of
    // either splits them -- a reload, or a join's merge of one, is a new value the colourer seats
    // apart -- and the split can come after the block counted them (one seat counted for a
    // copy pair whose guard edge reloads the copy: one value too many for the file).
    struct CopyOf { VReg src; const CFGBlock* block; };
    ifrules::CopyValues seatValues;
    std::unordered_map<VReg, CopyOf> copyParent;
    // By block id: whether copyParent records a copy made in that block. Built with it and never
    // changed, since the sweep only grows `reinstanced`, which can cut a chain but not make one:
    // in a block without copies every value is its own seat (seatKey(v, B) == v).
    std::vector<bool> blockHasCopy;
    bool copiesIn(const CFGBlock* B) const { return B->id < blockHasCopy.size() && blockHasCopy[B->id]; }
    // seatsOf's distinct keys, reused across calls so counting them allocates nothing.
    mutable VRegList seatScratch;
    std::unordered_set<VReg> reinstanced;
    bool seatsByValue = false;
    VReg seatKey(VReg v, const CFGBlock* B) const;
    uint32_t seatsOf(const VRegSet& W, const CFGBlock* B) const;
    uint32_t seatsWith(const VRegSet& W, VReg incoming, const CFGBlock* B) const;
    bool sharesSeat(const VRegSet& W, VReg v, const CFGBlock* B) const;
};

void BeladySpiller::setInvariantArgSlots(const InvariantArgSlots* s) {
    argSlots_ = s;
}

bool BeladySpiller::run(CFG& cfg, AnalysisManager& am) {
    BeladyRun r(*this, cfg, am);
    return r.run();
}

// On-demand: next-use distances feed ONLY the eviction path (trimToK /
// ensureSpace, both gated by W.size() > k). A function whose register
// pressure never reaches k never evicts -> never queries nud, so building
// the dense O(PxnumVars) distance array eagerly is pure waste -- ~0.4s on
// ast.phorm's large low-pressure functions. Build lazily at the first
// query; for never-spilling functions it never builds. Correctness-neutral:
// same distances, same eviction decisions, only deferred.
void BeladyRun::ensureNud() {
    if (nudBuilt) return;
    CFG_PASS_TIME("Ssa::Belady::NextUse");
    nud.run(cfg, am);
    nudBuilt = true;
}

ColorSet BeladyRun::lostOf(VReg v) {
    auto it = crossLost.find(v);
    return it == crossLost.end() ? ColorSet{} : it->second;
}

// Can the values of `S` (all of class `c`), plus `extra` when it is a value, hold distinct
// registers? Free when the constrained ones all fit the colours they share; else a matching.
bool BeladyRun::setFits(RegClass c, const VRegSet& S, VReg extra) {
    // No mask value loses a colour: every k register is caller-saved and no operand bars one.
    if (crossLost.empty() || c == RegClass::MASK) return true;
    const ColorSet all = c == RegClass::GPR ? allGprColours : allXmmColours;
    const uint32_t k = c == RegClass::GPR ? k_gpr_ : k_xmm_;
    ColorSet common = all;
    size_t constrained = 0, total = 0;
    auto count = [&](VReg v) {
        ++total;
        const ColorSet l = lostOf(v);
        if (l.empty()) return;
        ++constrained;
        common -= l;
    };
    for (VReg v : S) count(v);
    if (extra != NO_REG && !S.count(extra)) count(extra);
    if (constrained == 0 || constrained <= static_cast<size_t>(common.count()))
        return true;   // seat the constrained in `common`, the rest anywhere (|S| <= k)
    hallAllowed.clear();
    for (VReg v : S) hallAllowed.push_back(all - lostOf(v));
    if (extra != NO_REG && !S.count(extra)) hallAllowed.push_back(all - lostOf(extra));
    return maxColourMatching(hallAllowed, k) == total;
}

// The pass's answer for a function proved never to spill.
bool BeladyRun::lowPressureNoOp() {
    maxPressureGpr_ = lowPeakGpr;
    maxPressureXmm_ = lowPeakXmm;
    return false;   // provably no spill -- pass is a no-op
}

// Live at (blk, pp) as THIS spiller must see it. W is reconciled once per block, at its
// exit (Wexit, the joins, connect), for every out-edge at once, so a value any out-edge
// needs stays resident until the block ends. Liveness's edge rule ends it at the
// conditional jump whose target alone needs it; dropping it from W there leaves Wexit
// without it and connect then reloads, on that jump's edge, a value it never stored.
// So past the first conditional jump, a live-out value not defined from `pp` on is live.
bool BeladyRun::inLiveOut(const CFGBlock* blk, VReg v) {
    auto it = liveOutOf.find(blk->id);
    if (it == liveOutOf.end()) {
        std::unordered_set<VReg> s;
        forEachLiveOutVReg(*liveness, regional, blk, [&](VReg x) { s.insert(x); });
        it = liveOutOf.emplace(blk->id, std::move(s)).first;
    }
    return it->second.count(v) != 0;
}

const BeladyRun::BlockShape& BeladyRun::shapeOf(const CFGBlock* blk) {
    const InstrVec& ins = blk->irBlock->instructions;
    if (blk->id >= blockShape.size()) blockShape.resize(blk->id + 1);
    BlockShape& sh = blockShape[blk->id];
    if (sh.data != ins.data() || sh.n != ins.size()) {
        sh.data = ins.data();
        sh.n = ins.size();
        sh.tailJmp = edgeSplitTailJmp(ins);
        sh.firstTerm = InstrAccess::firstTerminatorPos(ins);
    }
    return sh;
}

bool BeladyRun::isLiveAt(const CFGBlock* blk, size_t pp, VReg v) {
    if (isLiveVReg(*liveness, regional, blk, pp, v)) return true;
    const InstrVec& ins = blk->irBlock->instructions;
    const BlockShape& sh = shapeOf(blk);
    if (sh.tailJmp == SIZE_MAX) return false;
    // Under the edge rule the block's first terminator is its first conditional jump.
    if (pp <= sh.firstTerm || !inLiveOut(blk, v)) return false;
    for (size_t i = pp; i < ins.size(); ++i)
        if (InstrAccess::getDef(ins[i]) == v) return false;
    return true;
}

// Writes EVERY flag (writesFlag(mask) means ANY flag in mask). inc/dec keep CF, so a
// scan for "flags dead" must not stop at them, and after a call the flags are garbage
// only if the call clobbers them all.
bool BeladyRun::writesAllFlags(const Instruction& in) {
    return (InstrAccess::flagDefs(in, *fn) & rflag::ALL) == rflag::ALL;
}

// Can v be recomputed right after the call at (B, i): inputs live after it, flags safe,
// and v read before the next call (or the block ends), else the recompute is dead.
bool BeladyRun::splittableAt(CFGBlock* B, size_t i, VReg v) {
    auto lr = liveRematDef.find(v);
    if (lr == liveRematDef.end()) return false;
    const auto& ins = B->irBlock->instructions;
    Instruction bound;
    if (!bindRematInputs(lr->second, [&](VReg x) { return isLiveAt(B, i + 1, x); }, bound))
        return false;
    if (InstrAccess::writesFlag(bound, *fn, rflag::ALL) && !writesAllFlags(ins[i]) &&
        !rematAsFlagFreeLea(bound))
        return false;
    if (afterCall.data != ins.data() || afterCall.n != ins.size() || afterCall.call != i) {
        afterCall = {ins.data(), ins.size(), i, false, {}};
        for (size_t j = i + 1; j < ins.size() && !afterCall.callFollows; ++j) {
            VRegList us;
            InstrAccess::getUses(ins[j], us);
            afterCall.reads.insert(us.begin(), us.end());
            afterCall.callFollows = InstrAccess::isFullClobberCall(ins[j].op);
        }
    }
    // Without a next call the recompute lasts to the block's end: live out, read on some later path.
    return afterCall.reads.count(v) > 0 || !afterCall.callFollows;
}

// One abstract spill slot per CONGRUENCE CLASS (SpillLower sizes them). Keyed on the class
// representative, so a phi and the sources that may legally share its location land in
// the same slot and SpilledPhiLower has nothing to copy.
int32_t BeladyRun::slotForVreg(VReg v0) {
    const VReg v = slotClassFind(v0);
    auto it = slotOf.find(v);
    if (it != slotOf.end()) return it->second;
    int32_t s = nextSlot++;
    slotOf[v] = s;
    if (s > maxSlot_) maxSlot_ = s;
    return s;
}

void BeladyRun::recordSpill(RegClass c) {
    switch (c) {
        case RegClass::GPR:  ++numSpillsGpr_; return;
        case RegClass::XMM:  ++numSpillsXmm_; return;
        case RegClass::MASK: ++numSpillsMask_; return;
    }
    throw std::logic_error("recordSpill: a register class out of range");
}

void BeladyRun::recordReload(RegClass c) {
    switch (c) {
        case RegClass::GPR:  ++numReloadsGpr_; return;
        case RegClass::XMM:  ++numReloadsXmm_; return;
        case RegClass::MASK: ++numReloadsMask_; return;
    }
    throw std::logic_error("recordReload: a register class out of range");
}

uint32_t BeladyRun::pickK(RegClass c) {
    return c == RegClass::XMM ? k_xmm_ : c == RegClass::MASK ? k_mask_ : k_gpr_;
}

// Every spill decision passes through here, so this is where WHY is recorded:
// `why` names the decision, and a phi result spilled because its input was
// carries that input -- a chain that otherwise shows only as a store at the
// end, with nothing tying it to the decision that started it.
void BeladyRun::markSpilledWhy(VReg v, const char* why, VReg via) {
    if (unspillable.count(v)) return;
    reinstanced.insert(v);   // a remat value too: its uses read a new instance
    if (rematChains.count(v)) return;
    if (!spilled.insert(v).second) return;  // dedup -> recursion terminates
    if (cfgDebugActive()) spillWhy[v] = why;
    if (via != NO_REG)
        CFG_DEBUG_PRINT("BeladySpill", "  spill v%d: %s v%d\n", static_cast<int>(v.num()), why, static_cast<int>(via.num()));
    else
        CFG_DEBUG_PRINT("BeladySpill", "  spill v%d: %s\n", static_cast<int>(v.num()), why);
    if (!eagerPhiSpill) return;
    auto it = phiInputToResult.find(v);
    if (it != phiInputToResult.end())
        markSpilledWhy(it->second, "result of a phi whose input is spilled:", v);
}

// The store of `v` into its slot, wherever it is placed.
Instruction BeladyRun::slotStoreOf(VReg v) {
    return Instr::spill(v, slotForVreg(v));
}

// ...and the store right after its def, marked so SpilledPhiLower can tell a memory phi.
Instruction BeladyRun::defStoreOf(VReg v) {
    Instruction st = slotStoreOf(v);
    st.flags |= FLAG_STORE_AFTER_DEF;
    return st;
}

// Each value's first non-RELOAD def in block order, as (block, index) -- the def a
// store after the def follows.
BeladyRun::DefSites BeladyRun::firstDefSites() {
    DefSites sites;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (ins[i].op == OpRegistry::RELOAD) continue;
            VReg d = InstrAccess::getDef(ins[i]);
            if (x64::isVirtualReg(d) && !sites.count(d)) sites[d] = {blk.get(), i};
        }
    }
    return sites;
}

// The index the store after the def at `defIdx` goes at: after every phi for a phi,
// else right after the def.
size_t BeladyRun::storeAfterDefAt(const CFGBlock* b, size_t defIdx) {
    return b->irBlock->instructions[defIdx].op == OpRegistry::PHI ? cfgAfterPhis(*b->irBlock)
                                                                  : defIdx + 1;
}

// Stores after their defs, applied together: highest position first per block, so no
// insertion moves a position still to come. One merge per block. The order is the one
// inserting each store highest position first left: the same sort, reversed, so stores
// sharing a position keep it.
void BeladyRun::insertPending(PendingStores& pending) {
    for (auto& [blk, items] : pending) {
        std::sort(items.begin(), items.end(),
                  [](const PendingStore& a, const PendingStore& b) { return a.pos > b.pos; });
        std::vector<std::pair<size_t, Instruction>> at;
        at.reserve(items.size());
        for (auto it = items.rbegin(); it != items.rend(); ++it)
            at.emplace_back(it->pos, std::move(it->instr));
        insertAtPositions(blk->irBlock->instructions, at);
    }
}

// Trace only: `v`'s defining instruction, its block, and that block's frequency.
std::string BeladyRun::defText(VReg v) {
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& I : blk->irBlock->instructions) {
            if (I.op == OpRegistry::RELOAD || InstrAccess::getDef(I) != v) continue;
            char f[48];
            snprintf(f, sizeof(f), " (f=%.4g)", static_cast<double>(BlockFrequencyAnalysis::freq(blk.get())));
            return "{" + renderInstr(I) + "} in " + blockId(blk.get()) + f;
        }
    }
    return "{<param or none>}";
}

double BeladyRun::freqOf(const CFGBlock* b) {
    auto it = blockFreq.find(b);
    return it == blockFreq.end() ? 1.0 : it->second;   // unmodelled: neutral
}

// How often a loop is ENTERED: the header's frequency over its non-back-edge
// predecessors. A loop never exits more often than it is entered, so this
// bounds anything paid once per entry or once per exit.
double BeladyRun::loopEntryFreq(const LoopInfo* L) {
    double f = 0.0;
    for (CFGBlock* P : L->header->predecessors) {
        if (!P || !P->reachable) continue;
        if (DominanceAnalysis::dominates(L->header, P)) continue;   // back edge
        f += freqOf(P);
    }
    return f > 0.0 ? f : 1.0;
}

double BeladyRun::costMemInLoop(VReg v, size_t headerId) {
    auto lit = memCostInLoop.find(headerId);
    if (lit == memCostInLoop.end()) return 0.0;
    auto cit = costClassOf.find(v);
    const VReg rep = (cit == costClassOf.end()) ? v : cit->second;
    auto it = lit->second.find(rep);
    return it == lit->second.end() ? 0.0 : it->second;
}

// A PURE PHI OPERAND of B is live out of its own predecessor, not into B:
// liveBefore(B, 0) reports it because the phi at index 0 reads it, but past the
// phis nothing does. Its residency is connect's, per edge (path 2 there). A phi
// operand that IS live past the phis -- read in a loop B heads, or after it -- is
// an ordinary live-in: let go there with no store, every later reload reads a
// slot nothing wrote (e.g. a loop header phi's operand also used after the
// loop, or a join's initUsual adopting one predecessor's operand and
// reloading it on every other edge).
VRegSet BeladyRun::purePhiOperandsOf(CFGBlock* B) {
    VRegSet pure;
    const auto& bins = B->irBlock->instructions;
    size_t firstReal = 0;
    while (firstReal < bins.size() && bins[firstReal].op == OpRegistry::PHI) ++firstReal;
    for (size_t k = 0; k < firstReal; ++k)
        for (VReg a : bins[k].callArgs)
            if (x64::isVirtualReg(a) && !isLiveVReg(*liveness, regional, B, firstReal, a))
                pure.insert(a);
    return pure;
}

bool BeladyRun::loopHeaderedBy(CFGBlock* B) {
    for (auto& Lp : cfg.loops) if (Lp->header == B) return true;
    return false;
}

// Forced-spill membership test. A vreg is forced iff it's
// in the SsaPipeline-supplied set AND not unspillable (params always
// win). Forced vregs are never kept resident in W.
// Which source forces `v` to memory, or nullptr: the trace names it, since a
// forced value is spilled before any pressure decision is made.
const char* BeladyRun::forcedWhy(VReg v) {
    if (unspillable.count(v)) return nullptr;
    if (forcedSpill_ && forcedSpill_->count(v) > 0) return "mem-pin (integrated alloc)";
    // Decided once, before the sweep, by the memory-residency cost model.
    // Empty unless PHORM_MEM_COST_MODEL is on.
    if (costResident.count(v) > 0) return "memory-residency cost model";
    // Promoted mid-walk because this class was actually evicted. Gated on
    // the candidate set being present at all, so that with
    // PHORM_MEM_PIN_ON_EVICT off the flag is inert in the predicate too,
    // not merely in the code that populates it.
    if (!memPinCandidates_) return nullptr;
    return dynamicPinned_.count(v) > 0 ? "pinned on eviction" : nullptr;
}

// Promote a candidate class to memory-only, as a UNIT, the first time the
// spiller evicts one of its members. See setMemPinCandidates for why the
// trigger is eviction rather than structure alone.
void BeladyRun::promoteOnEvict(VReg victim) {
    if (!memPinCandidates_) return;
    auto it = memPinCandidates_->repOf.find(victim);
    if (it == memPinCandidates_->repOf.end()) return;
    auto mit = memPinCandidates_->byRep.find(it->second);
    if (mit == memPinCandidates_->byRep.end()) return;
    if (dynamicPinned_.count(victim)) return;          // already promoted
    for (VReg m : mit->second)
        if (!unspillable.count(m)) dynamicPinned_.insert(m);
    CFG_DEBUG_PRINT("BeladySpill",
        "  mem-pin promote class v%d (%zu values) on eviction of v%d\n",
        static_cast<int>(it->second.num()), mit->second.size(), static_cast<int>(victim.num()));
}

// Is `v` read-modify-written inside `L` (or any loop, when L is null)?
bool BeladyRun::writtenInLoop(VReg v, const LoopInfo* L) {
    if (!preferReadonlyVictim) return false;
    auto cit = rmwClassOf.find(v);
    if (cit == rmwClassOf.end()) return false;
    auto uit = rmwUpdateLoops.find(cit->second);
    if (uit == rmwUpdateLoops.end()) return false;
    return L ? uit->second.count(L) > 0 : !uit->second.empty();
}

// Pure predicate (no flag gate -- callers gate): true if `v`'s only uses within
// L0 (or an enclosing loop it's used in) are in blocks that DON'T dominate that
// loop's back-edge -- i.e. conditionally-executed / cold. Used by the cold-victim
// sub-budget metric (kColdVictim) AND the cold-use header drop (kColdUseDrop).
bool BeladyRun::usedOnlyInColdBlocks(VReg v, LoopInfo* L0) {
    if (!L0) return false;
    uint64_t key =
        (static_cast<uint64_t>(L0->header ? L0->header->id : 0u) << 32) |
        v.num();
    auto mit = coldMemo.find(key);
    if (mit != coldMemo.end()) return mit->second;
    bool result = true;   // outermost transit (no use anywhere) => cold-OK
    VRegList uses;
    for (LoopInfo* L = L0; L; L = L->parent) {
        if (L->backEdgeSources.empty()) continue;
        const std::unordered_set<size_t>& hot = hotBlocksOf(L);
        bool anyUse = false, anyHot = false;
        for (CFGBlock* LB : L->blocks) {
            bool isHot = hot.count(LB->id) != 0;
            for (const Instruction& ins : LB->irBlock->instructions) {
                uses.clear();
                InstrAccess::getUses(ins, uses);
                for (VReg u : uses) if (u == v) {
                    anyUse = true;
                    if (isHot) { anyHot = true; break; }
                }
                if (anyHot) break;
            }
            if (anyHot) break;
        }
        if (anyHot) { result = false; break; }  // hot at this level => keep
        if (anyUse) { result = true; break; }    // cold-only in L => cold victim
        // no use in L => transit w.r.t. L; classify at the enclosing loop
    }
    coldMemo.emplace(key, result);
    return result;
}

// Honoured across the region's blocks: a nest keeps one set per level and an
// inner block respects every enclosing level's pins.
bool BeladyRun::loopPinnedHas(CFGBlock* B, RegClass c, VReg x) {
    if (!kLoopStableResidency) return false;
    for (const LoopInfo* L = B ? B->loop : nullptr; L; L = L->parent) {
        auto it = loopPinned.find(L);
        if (it == loopPinned.end()) continue;
        if (it->second.of(c).count(x)) return true;
    }
    return false;
}

// Is a reload of `v` at `p`'s tail AVAILABLE -- its slot current there? A
// store-after-def slot is current only where its def dominates; a remat value
// has no slot and is recomputed; an entry param has no def block and is
// spilled at entry. The guard connect applies, and the condition the phi pass
// must check BEFORE relying on a connect reload: a skipped reload under a
// register-resident phi would leave its operand undefined.
bool BeladyRun::reloadAvailableAt(CFGBlock* p, VReg v) {
    if (rematChains.count(v)) return true;
    auto dbIt = defBlockOf.find(v);
    return dbIt == defBlockOf.end() || DominanceAnalysis::dominates(dbIt->second, p);
}

// Whether `v` is in a register on entry to `B`: in B's entry set and not given up by
// placing B's phis. A block connect mints has no entry set.
bool BeladyRun::heldAtEntry(const CFGBlock* B, VReg v) {
    if (B->id >= Wentry.size() || !Wentry[B->id].has(classifyVreg(v, fn), v)) return false;
    auto it = droppedPlacingPhis.find(v);
    return it == droppedPlacingPhis.end() || !it->second.count(B->id);
}

// May `v` be held resident across p's innermost loop without pushing that
// loop past k? Charges the hold on success so a run of skips cannot each
// individually "fit" while together overflowing.
bool BeladyRun::residencyHoldFits(CFGBlock* p, RegClass c) {
    const LoopInfo* L = p ? p->loop : nullptr;
    if (!L) return true;      // outside any loop: no per-iteration cost to bound
    // The loop peaks are measured for GPR and XMM only: a mask keeps its reload.
    if (c == RegClass::MASK) return false;
    const bool xmm = (c == RegClass::XMM);
    auto& peak = xmm ? loopPeakX : loopPeakG;
    auto& held = xmm ? loopHeldX : loopHeldG;
    const uint32_t k = pickK(c);
    const uint32_t pk = peak.count(L) ? peak[L] : 0;
    if (pk + held[L] + 1 > k) return false;
    ++held[L];
    return true;
}

// The reload (or remat) that brings `v` into a register on the edge p -> succ, unless it is
// already resident there or not available. `force` overrides the Wexit-residency skip --
// set by the per-successor join-consistency pass for a spilled value reloaded on SOME
// in-edges of `succ` but Wexit-resident on OTHERS (a mixed register/slot merge: a
// single-def loop-invariant value supplied to one join from a register on the resident
// edge and a slot reload on the back-edge, which the downstream lowering would
// mis-wire). Forcing the reload on the resident edge too gives the merge one consistent
// slot source. The pass only sets `force` for values that are safe to collapse this way --
// see the computeForce guards: spilled, strict-dom of the def over `succ` (slot current on
// every in-edge), not a remat (no slot), and NOT loop-carried (phi results carry genuinely
// different per-edge values -- collapsing them would destroy the loop carry).
void BeladyRun::needReloadOnEdge(CFGBlock* p, VReg v, CFGBlock* succ, bool force) {
    if (!x64::isVirtualReg(v)) return;
    // Availability guard: a store-after-def spilled value's slot is only
    // current at pred `p` when its def-block DOMINATES p. When it does not
    // -- a loop-carried value whose loop-body def does not dominate an
    // entry-edge predecessor of the loop header, a CFG shape SCEV loop
    // restructuring introduces -- reloading it at p's tail reads a slot no
    // SPILL dominates. ssaReconstruct then leaves that name undefined and
    // the SPILL-INCONSISTENT verifier trips (chordal coloring diverges /
    // hangs). It is NOT enough to test live-in at succ: Wentry over-
    // approximates live-in for a loop-carried value via the back-edge, so
    // the value reads as live-in at the header yet is unavailable on the
    // entry edge -- the precise, verifier-matching invariant is dominance.
    // Remat values carry no slot (recomputed at the tail below, always
    // available) and entry-live-in params have no defBlockOf entry (spilled
    // at entry, dominate everywhere) -- neither is gated here. `force`
    // values are admitted by computeForce only when the def strictly
    // dominates the join, hence dominates every pred, so they would pass
    // this guard anyway; leave the deliberate force override untouched.
    if (!force && !reloadAvailableAt(p, v)) {
        CFG_DEBUG_PRINT("BeladySpill",
            "  connect: SKIP reload v%d on %s->%s -- def %s does "
            "not dominate pred (slot not current; reload would be undominated)\n",
            static_cast<int>(v.num()), blockId(p).c_str(), blockId(succ).c_str(),
            blockId(defBlockOf.at(v)).c_str());
        return;
    }
    RegClass c = classifyVreg(v, fn);
    if (wexitHas(p, c, v) && !force) {
        CFG_DEBUG_PRINT("BeladySpill",
            "  connect: SKIP reload v%d on %s->%s -- Wexit[pred] has it (resident)\n",
            static_cast<int>(v.num()), blockId(p).c_str(), blockId(succ).c_str());
        return;
    }
    if (force && wexitHas(p, c, v))
        CFG_DEBUG_PRINT("BeladySpill",
            "  connect: FORCE reload v%d on %s->%s -- join-consistency "
            "(reloaded on a sibling edge; def strictly dominates join)\n",
            static_cast<int>(v.num()), blockId(p).c_str(), blockId(succ).c_str());
    // When p has more than one successor, coupling code at p's tail runs on EVERY out-edge
    // of p -- on a loop latch, every iteration, for a value only the exit needs. Such code
    // goes ON the edge (insertOnEdge): at succ's head when succ has only this
    // predecessor, in a split block when the edge is critical. Its dedup is per edge.
    const bool critEdge = splitCriticalReloads && succ && p->successors.size() > 1;
    if (critEdge) {
        if (!criticalEdgeDone.insert({p->id, succ->id, v}).second) return;
    } else {
        uint64_t key = (static_cast<uint64_t>(p->id) << 32) | v.num();
        if (!edgeReloadDone.insert(key).second) return;
    }
    InstrVec& edgeCode = critEdge ? criticalEdgeCode[{p->id, succ->id}].code : edgeReloads[p];
    if (critEdge) {
        criticalEdgeCode[{p->id, succ->id}].pred = p;
        criticalEdgeCode[{p->id, succ->id}].succ = succ;
    }
    // Residency across nest levels (kSpillResidency). If v was already
    // reloaded into a block that DOMINATES p, that reload runs on every
    // path reaching p, so v is still in a register here and this reload is
    // redundant. Skipping it does not change what is available -- it only
    // EXTENDS v's live range from the dominating reload to this use, which
    // is precisely the residency clang buys by holding values across the
    // nest instead of re-reading the slot at each boundary.
    //
    // Dominance is the whole soundness argument: without it a path could
    // reach p without having executed the earlier reload, and skipping
    // would read a register that was never loaded. `force` (join-consistency)
    // must still win -- it exists to give a merge ONE slot source, so
    // never suppress a forced reload.
    //
    // Extending a live range can raise pressure; the hold is bounded by
    // residencyHoldFits below.
    if (kSpillResidency && !force) {
        auto crIt = connectReloadedAt.find(v);
        if (crIt != connectReloadedAt.end()) {
            for (CFGBlock* r : crIt->second) {
                if (r != p && DominanceAnalysis::dominates(r, p)) {
                    // Only skip if the resulting hold FITS (see the budget
                    // in connectEdges). Without this the skip is unbounded and the
                    // extended ranges wedge the colourer.
                    if (!residencyHoldFits(p, c)) {
                        CFG_DEBUG_PRINT("BeladySpill",
                            "  connect: KEEP reload v%d at tail of %s -- "
                            "residency hold would exceed k in its loop\n",
                            static_cast<int>(v.num()), blockId(p).c_str());
                        break;
                    }
                    CFG_DEBUG_PRINT("BeladySpill",
                        "  connect: SKIP reload v%d at tail of %s -- "
                        "dominating reload already in %s (residency)\n",
                        static_cast<int>(v.num()), blockId(p).c_str(), blockId(r).c_str());
                    return;
                }
            }
        }
    }
    auto rcIt = rematChains.find(v);
    if (rcIt != rematChains.end()) {
        // Remat value: no slot to reload from -- recompute v (into its
        // own name) at pred's tail instead. Name-reuse, like the reload
        // it replaces; step 5's reconstruction treats it as a def-site of v.
        emitRematCloneInto(rcIt->second, v, *rematMinter, edgeCode,
                           verifyRecon ? &freshToOrig : nullptr);
        ++numRemats_;
        CFG_DEBUG_PRINT("BeladySpill", "  connect: remat v%d at tail of %s (edge to %s; pred succs=%zu, succ preds=%zu)\n",
            static_cast<int>(v.num()), blockId(p).c_str(), succ ? blockId(succ).c_str() : "?",
            p->successors.size(), succ ? succ->predecessors.size() : (size_t)0);
        return;
    }
    // The reload it actually appends, traced like the SKIP and remat paths, so
    // a back-edge tail reconciling N values per iteration shows up.
    // Named-function filter, independent of CFG_DEBUG (that firehose spans
    // every pass and buries a per-edge question).
    if (spillTracing(fn)) {
        // The edge's SHAPE decides what this reload costs: it lands at p's tail, so with
        // more than one successor it runs on every out-edge of p, not just this one.
        std::fprintf(stderr,
            "[SPILL-EDGE] %s: RELOAD v%d slot=%d %s on %s->%s (pred succs=%zu, succ preds=%zu)\n",
            fn->name.c_str(), static_cast<int>(v.num()), (int)slotForVreg(v),
            regClassName(c),
            blockId(p).c_str(), blockId(succ).c_str(),
            p->successors.size(), succ ? succ->predecessors.size() : (size_t)0);
    }
    edgeCode.push_back(Instr::reload(v, slotForVreg(v)));
    // Dominating-reload source for the skip above -- only a reload in p itself, which
    // runs on every path through p; one placed on a split edge does not.
    if (!critEdge) connectReloadedAt[v].push_back(p);
    recordReload(c);
    // Cross-check: is `v` reloaded into a loop that never READS it (a
    // live-through TRANSIT value the header's else-branch kept resident ->
    // trimToK evicted -> reloaded here per back-edge)? If so the residency
    // tweak would drop it from Wentry and reload only at its deeper use.
    auto ulIt = succ ? usedInLoopByHeader.find(succ->id) : usedInLoopByHeader.end();
    const char* transitTag = "";
    if (ulIt != usedInLoopByHeader.end())
        transitTag = (ulIt->second.count(v) == 0) ? "  [TRANSIT: unused in loop]"
                                                  : "  [used in loop]";
    // A connect reload's COST is the frequency of the edge it sits on, and
    // whether it is avoidable depends on where the value is actually read.
    // Report both here, to answer "would reload-at-use help?":
    //
    //   d=N        loop depth of the emitting (predecessor) block. The edge
    //              executes on the order of trip^N, so d is the frequency
    //              weight the placement decision is missing -- a reload at
    //              d=5 costs ~trip times one at d=4.
    //   use=LBL(bID,d=N)  the first block downstream of succ that READS the
    //              value. If that block is DEEPER or equally deep, the value
    //              is needed immediately and reload-at-use buys nothing. If
    //              it is SHALLOWER or guarded, the reload belongs there
    //              instead of on this edge.
    size_t predDepth = LoopAnalysis::loopDepth(p);
    const CFGBlock* useBlk = nullptr;
    if (succ) {
        // First reader at or below succ, breadth-first so the nearest one wins.
        std::vector<const CFGBlock*> work{succ};
        std::unordered_set<size_t> seen{succ->id};
        for (size_t qi = 0; qi < work.size() && !useBlk; ++qi) {
            const CFGBlock* b = work[qi];
            if (b->irBlock) {
                for (const auto& I : b->irBlock->instructions) {
                    VRegList uses;
                    InstrAccess::getUses(I, uses);
                    bool hit = false;
                    for (VReg u : uses) if (u == v) { hit = true; break; }
                    if (hit) { useBlk = b; break; }
                }
            }
            if (useBlk) break;
            for (const CFGBlock* s : b->successors)
                if (s && seen.insert(s->id).second) work.push_back(s);
        }
    }
    char useDesc[128];
    if (useBlk && useBlk->irBlock) {
        snprintf(useDesc, sizeof(useDesc), " use=%s(d=%zu)",
                 blockId(useBlk).c_str(), LoopAnalysis::loopDepth(useBlk));
    } else {
        snprintf(useDesc, sizeof(useDesc), " use=<none-found>");
    }
    CFG_DEBUG_PRINT("BeladySpill",
        "  connect: reload v%d (slot=%d) at tail of %s(d=%zu, f=%.4g) -> %s%s%s\n",
        static_cast<int>(v.num()), (int)slotForVreg(v),
        blockId(p).c_str(), predDepth,
        static_cast<double>(BlockFrequencyAnalysis::freq(p)),
        blockId(succ).c_str(), useDesc, transitTag);
}

// Trim a per-class working set to k by next-use-from-B; values dropped
// by the trim that are live-in to B are recorded spilled. Parameters
// are never trimmed (they can't be spilled -- see note in run).
// Whether v recomputes in one instruction (its chain's copies are free), no dearer than a reload.
bool BeladyRun::rematCheap(VReg v) const {
    auto it = rematChains.find(v);
    if (it == rematChains.end()) return false;
    int ops = 0;
    for (const Instruction& in : it->second)
        if (InstrAccess::moveSource(in) == NO_REG) ++ops;
    return ops <= 1;
}

// The vreg naming v's seat in B: up its copies made in B, while none is reinstanced.
VReg BeladyRun::seatKey(VReg v, const CFGBlock* B) const {
    while (!reinstanced.count(v)) {
        auto it = copyParent.find(v);
        if (it == copyParent.end() || it->second.block != B || reinstanced.count(it->second.src)) break;
        v = it->second.src;
    }
    return v;
}
uint32_t BeladyRun::seatsOf(const VRegSet& W, const CFGBlock* B) const {
    if (!seatsByValue || !copiesIn(B)) return static_cast<uint32_t>(W.size());
    seatScratch.clear();
    for (VReg v : W) seatScratch.push_back(seatKey(v, B));
    std::sort(seatScratch.begin(), seatScratch.end());
    return static_cast<uint32_t>(std::unique(seatScratch.begin(), seatScratch.end()) - seatScratch.begin());
}
// The seats W takes with `incoming` added: one more unless it is a copy of a resident value.
uint32_t BeladyRun::seatsWith(const VRegSet& W, VReg incoming, const CFGBlock* B) const {
    const uint32_t n = seatsOf(W, B);
    if (incoming == NO_REG || W.count(incoming)) return n;
    return sharesSeat(W, incoming, B) ? n : n + 1;
}
// Whether another member of W holds v's value (so v alone leaving frees no seat).
bool BeladyRun::sharesSeat(const VRegSet& W, VReg v, const CFGBlock* B) const {
    if (!seatsByValue || !copiesIn(B)) return false;
    const VReg r = seatKey(v, B);
    for (VReg x : W)
        if (x != v && seatKey(x, B) == r) return true;
    return false;
}

void BeladyRun::trimToK(RegClass c, VRegSet& W, CFGBlock* B) {
    uint32_t k = pickK(c);
    // Callee-saved sub-budget: the resident values the class confines to callee-saved
    // registers (CalleeSeats). If more of them than its seats are live together, colouring
    // fails (see the comment at the setup's collection).
    const CalleeSeats& cs = calleeOf(c);
    uint32_t gCallee = 0;
    for (VReg x : W) if (cs.bound.count(x)) ++gCallee;
    const bool overCallee = gCallee > cs.seats;
    if (seatsOf(W, B) <= k && !overCallee && setFits(c, W, NO_REG)) return;
    ensureNud();  // about to sort spill candidates by next-use distance
    VRegList v;
    VRegSet keep;
    // Forced vregs are excluded from `keep` and from the spillable
    // sort list `v`: they stay in W only until the live-in markSpilled
    // sweep below drops them.
    VRegList pinnedHere;
    for (VReg x : W) {
        if (unspillable.count(x)) keep.insert(x);
        else if (isForced(x)) { /* never keep: spilled below */ }
        else if (loopPinnedHas(B, c, x)) pinnedHere.push_back(x);
        else v.push_back(x);
    }
    // Pins are held ahead of ordinary candidates but are still BOUNDED by k:
    // one that will not fit degrades to an ordinary spill candidate rather
    // than overflowing `keep`. Nearest-next-use first, so if the budget runs
    // out it is the farthest pin that gives way -- Belady's rule preserved
    // within the pinned set.
    if (!pinnedHere.empty()) {
        std::sort(pinnedHere.begin(), pinnedHere.end(), [&](VReg a, VReg b) {
            return nud.nextUseIn(B, a) < nud.nextUseIn(B, b);
        });
        for (VReg x : pinnedHere) {
            if (seatsWith(keep, x, B) <= k) keep.insert(x);
            else v.push_back(x);
        }
    }
    std::sort(v.begin(), v.end(), [&](VReg a, VReg b) {
        // Write-awareness (`spill-prefer-readonly`) ahead of Belady. NOTE
        // THE DIRECTION: `keep` takes from the FRONT here, so a value the
        // loop UPDATES sorts first to be kept -- the opposite ordering from
        // the sub-budget victim list below, which is consumed as evictions.
        //
        // Belady-MIN minimises the NUMBER of reloads, which is the right
        // objective only if every spilled reference costs the same. Measured
        // on callpress they do not: a
        // spilled read costs ~nothing, a spilled write ~0.8 points and a
        // read-modify-write ~2. So the value to evict is the one the loop
        // only READS, even though its next use is nearer -- and nearness is
        // exactly why vanilla MIN keeps it and spills the accumulator.
        const bool wa = writtenInLoop(a, B->loop);
        const bool wb = writtenInLoop(b, B->loop);
        if (wa != wb) return wa;
        return nud.nextUseIn(B, a) < nud.nextUseIn(B, b);
    });
    // First pass : keep up to k spillable values (Belady-MIN vanilla).
    // Second pass : if the callee-saved sub-budget is exceeded, evict
    // the FARTHEST-use members of `keep n confined` until we're
    // under it. Farthest-use eviction is Belady-MIN preserved for the
    // sub-budget too.
    // A value whose copy is already kept takes no seat: the loop runs on past a full set for those.
    for (size_t j = 0; j < v.size(); ++j)
        if (seatsWith(keep, v[j], B) <= k) keep.insert(v[j]);
    {
        uint32_t keepCallee = 0;
        for (VReg x : keep) if (cs.bound.count(x)) ++keepCallee;
        if (keepCallee > cs.seats) {
            VRegList calleeInKeep;
            for (VReg x : keep) if (cs.bound.count(x)) calleeInKeep.push_back(x);
            // Cold-block-only victims first (kColdVictim), then Belady-MIN
            // farthest-next-use within each coldness tier.
            std::sort(calleeInKeep.begin(), calleeInKeep.end(),
                      [&](VReg a, VReg b) {
                          // Write-awareness OUTRANKS both tiers below: a
                          // value this loop only READS costs reloads, which
                          // measured free, while one it updates costs a
                          // store plus the forward on its own recurrence.
                          // Evict read-only first even though its next use
                          // is nearer -- that nearness is exactly what made
                          // Belady keep the wrong value.
                          const bool wa = writtenInLoop(a, B->loop);
                          const bool wb = writtenInLoop(b, B->loop);
                          if (wa != wb) return !wa;
                          bool ca = kColdVictim && usedOnlyInColdBlocks(a, B->loop);
                          bool cb = kColdVictim && usedOnlyInColdBlocks(b, B->loop);
                          if (ca != cb) return ca;
                          return nud.nextUseIn(B, a) > nud.nextUseIn(B, b);
                      });
            for (size_t j = 0; j < calleeInKeep.size() && keepCallee > cs.seats; ++j) {
                keep.erase(calleeInKeep[j]);
                --keepCallee;
            }
        }
    }
    // The kept set must also fit the colours its members may hold (setFits);
    // farthest next use among the constrained goes first, as above.
    {
        while (!setFits(c, keep, NO_REG)) {
            VReg victim = NO_REG;
            uint32_t far = 0;
            for (VReg x : keep) {
                if (unspillable.count(x) || lostOf(x).empty()) continue;
                const uint32_t d = nud.nextUseIn(B, x);
                if (victim == NO_REG || d > far) { victim = x; far = d; }
            }
            if (victim == NO_REG) break;
            CFG_DEBUG_PRINT("BeladySpill", "  trim v%d at %s: the kept set does not fit "
                            "its crossing clobbers\n", static_cast<int>(victim.num()), blockId(B).c_str());
            keep.erase(victim);
        }
    }
    for (VReg x : W)
        if (!keep.count(x) && isLiveVReg(*liveness, regional, B, 0, x)) {
            CFG_DEBUG_PRINT("BeladySpill", "  trim-spill v%d in %s Wsz=%zu k=%u gCallee=%u\n",
                static_cast<int>(x.num()), blockId(B).c_str(), W.size(), k, gCallee);
            markSpilled(x, "trimmed from an entry set over k");
        }
    W = std::move(keep);
}

bool BeladyRun::run() {
    if (const std::optional<bool> early = setUp()) return *early;
    prescanLoops();
    // The low-pressure fast path setUp deferred for the cost model: nothing chose memory.
    if (lowPressureRun && splitApproved.empty() && !ymmSplittable && costResident.empty())
        return lowPressureNoOp();

    tempPhase.reset(); tempPhase.emplace("Belady::D.walk");   // TEMP-BELADY-PHASES
    std::vector<CFGBlock*> rpo = cfg.reversePostOrder();

    // Per-block peak of GPR seats in use, POST-SPILL (what this sweep actually keeps resident;
    // at an `#asm` point, its transit values plus its pins). Step 3.7 reads a loop's free seats
    // off it -- the pressure number no pre-regalloc gate can know.
    blockMaxWg.assign(cfg.numBlocks(), 0);

    // ---- step 2: forward RPO sweep ------------------------------------
    for (CFGBlock* B : rpo) sweepBlock(B);
    writeBackAndSpillPhis();
    restoreRegionBorders();
    hoistFreeConstants();
    storeAfterDefs();
    connectEdges();
    storeAtDrops();
    reconstructAndCheck();
    return spiller.numSpills() + spiller.numReloads() > 0;
}

// The analyses, budgets and run-wide state the sweep reads. A value is the run's result when
// it ends here: nothing to spill, or the low-pressure fast path.
std::optional<bool> BeladyRun::setUp() {
    tempPhase.emplace("Belady::A.setup");
    if (cfgDebugActive()) traceCriticalEdges(cfg);
    numSpillsGpr_ = 0;
    numReloadsGpr_ = 0;
    numSpillsXmm_ = 0;
    numReloadsXmm_ = 0;
    numSpillsMask_ = 0;
    numReloadsMask_ = 0;
    maxSlot_ = -1;
    maxPressureGpr_ = 0;
    maxPressureXmm_ = 0;

    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    am.getResult<LoopAnalysis>(cfg);
    { CFG_PASS_TIME("Belady::A1.provenTrips"); provenTrips = provenLoopTrips(cfg, am); }
    static const bool seatsOn = kBeladySeats.asBool() && pressureSeatsCopyValues();
    if (seatsOn) {
        CFG_PASS_TIME("Belady::A2.copyValues");
        seatValues = ifrules::buildCopyValues(cfg);
        seatsByValue = true;
        copyParent.clear();
        reinstanced.clear();
        blockHasCopy.assign(cfg.numBlocks(), false);
        for (auto& bp : cfg.blocks) {
            if (!bp->reachable || !bp->irBlock) continue;
            for (const Instruction& in : bp->irBlock->instructions)
                if (isRegToRegMove(in.op) && x64::isVirtualReg(in.rd) && x64::isVirtualReg(in.rs1) &&
                    in.rd != in.rs1 && seatValues.sameValue(in.rd, in.rs1)) {
                    copyParent[in.rd] = CopyOf{in.rs1, bp.get()};
                    if (bp->id >= blockHasCopy.size()) blockHasCopy.resize(bp->id + 1, false);
                    blockHasCopy[bp->id] = true;
                }
        }
    }
    {
        CFG_PASS_TIME("Belady::A3.liveness");
        liveness = am.getResult<SsaLivenessAnalysis>(cfg);
        regional = liveness ? liveness->regionalIfEnabled(cfg, am) : nullptr;
    }

    // PHORM_VERIFY: the spiller's INPUT must be valid strict SSA (BH-4.4 assumes
    // it). The verifier's own check, run HERE on the pre-spill IR -- splits "the
    // allocator introduced the non-strict use" (clean here, fires post-recon =>
    // fix in this pass's reconstruction) from "the input was already malformed"
    // (fires here => upstream SCEV/phi-placement bug).
    phorm_verify::checkStrictSsa(cfg, am, "Belady pre-spill");

    if (!liveness || liveness->numVars == 0) return false;

    // ---- low-pressure fast path --------------------------------------
    // Peak register DEMAND per class = max over program points of
    // |liveBefore(i) u def(i)| restricted to virtuals of that class. This is
    // an exact upper bound on the sweep's working-set W at every point (W is a
    // subset of the live values resident there, plus the value just defined).
    // Eviction only ever fires when W must EXCEED k -- ensureSpace evicts on
    // `W.size() >= k` while adding, trimToK on `W.size() > k`. So if peak
    // demand <= k for BOTH classes, W never reaches the add-when-full point,
    // nothing is evicted, nothing is spilled or rematerialized, and the
    // join-`markSpilled` can't fire either (with no block ever trimmed, every
    // predecessor's Wexit equals its live-out set, so the intersection keeps
    // all strict-SSA live-ins). The pass then spills nothing -- skip the
    // defOf/rematChains build, the W-set dataflow, the MIN sweep and
    // ssaReconstruct. NOT a guaranteed no-op, and `--flag belady-full-sweep`
    // measures what it gives up: step 3.7 may still hoist a constant out of a
    // loop at exactly k, displacing a transit value. Skipped on purpose: the
    // full sweep costs ~3.5-4% cold compile, against execution within noise.
    // The scan aborts early the moment either class exceeds k (high-pressure
    // functions pay only the prefix). Correctness-neutral: identical spill set
    // (empty).
    // The demand counts SEATS (pressure-copy-values): copies of one value live together
    // hold one register, as the colourer seats them, where W counts each vreg. So a
    // function over k only through such copies skips a sweep that would have evicted one;
    // the colourer shares the register, and a copy it cannot seat with its source (a
    // forbidden colour) still reaches spillRoundLiveVictim.
    // Each class's callee-saved constraint (CalleeSeats), before the fast-path scan so the
    // scan, the MIN sweep's trimToK and ensureSpace all read it.
    //
    // WHY: the total-pressure-vs-k check misses it. Win64's GPR k is 14 and its callee-saved
    // seats 7; eight confined values live together look fine to the total check, but the
    // colourer cannot seat eight values in seven registers. So the sweep keeps at most a
    // class's seats of its confined values resident and sends the rest to memory. Collected
    // in register_pressure.h so a pre-regalloc gate can ask which transit values this pass
    // keeps resident.
    {
        CFG_PASS_TIME("Belady::A4.calleeSeats");
        am.getResult<BlockFrequencyAnalysis>(cfg);   // seatsAtSite's cold-call test reads freq()
        for (RegClass c : {RegClass::GPR, RegClass::XMM, RegClass::MASK}) {
            CalleeSeats& cs = callee[classIndex(c)];
            const uint32_t k = pickK(c);
            cs.seats = calleeSeatsOf(cfg, am, fn, c, k);
            collectCalleeConfined(cfg, fn, liveness.get(), regional, fileOf(c), k,
                                  [&](const Instruction& I) { return siteSeats(fn, I, c, k, am); },
                                  cs.confined, cs.bound);
            CFG_DEBUG_PRINT("CalleeConfined", "%s: class %zu: %zu confined value(s), %zu bound, %u seats of %u\n",
                            fn ? fn->name.c_str() : "?", classIndex(c), cs.confined.size(), cs.bound.size(),
                            cs.seats, k);
        }
        loopSeatless = seatlessLoops(cfg, fn, {k_gpr_, k_xmm_, k_mask_}, am);
    }
    allGprColours = ColorSet::below(k_gpr_);
    {
        CFG_PASS_TIME("Belady::A5.crossLost");
        crossLost = crossingLostColours(cfg, am, fn, allGprColours, *liveness, regional, k_gpr_);
    }
    // The vector colours each value loses are the ones the colourer forbids it, taken from the
    // builder the colourer is staged from: D7's 16..31 for a value held below 16, an #asm
    // block's pins, and XMM0:XMM1 while a call's pair return waits there. A copy of some of
    // those rules here once left out the pair return, and the set-fit seated fifteen scalars
    // on sixteen registers the colourer gave fourteen. Always, unlike the crossing clobbers'
    // kill switch: a value that does not fit is one the colourer cannot seat.
    allXmmColours = ColorSet::below(k_xmm_);
    uint32_t xmmMinSeats = k_xmm_;   // the fewest colours any vector value may take
    if (fn) {
        CFG_PASS_TIME("Belady::A5.xmmLost");
        VRegToU32 why;
        const VRegToColors xmmForbid = computeForbiddenXmmColors(cfg, am, why);
        for (size_t n = 0; n < xmmForbid.size(); ++n) {
            const ColorSet lost = xmmForbid[n] & allXmmColours;
            if (lost.empty()) continue;
            const VReg v = fn->regOf(VRegId{static_cast<uint32_t>(n)});
            crossLost[v] |= lost;
            if (n < why.size() && (why[n] & FORBID_LOW_BANK)) {
                xmmBelow16 = true;
                xmmBelow16Values.insert(v);
            }
        }
        // And the registers a narrower call takes from a vector value crossing it, which the
        // colourer forbids it once the callee's mask relaxes it (refineAcrossCallConstraints):
        // the GPR crossing-fit rule for the vector file, under the same switch.
        // Into crossLost itself, which holds each value's forbids above: they decide whether the
        // crossed sites leave it a colour at all.
        if (kSpillCrossingFit.asBool())
            addCrossingClobberColours(cfg, am, fn, RegCls::Vec, allXmmColours, crossLost);
        for (const auto& [v, lost] : crossLost)
            if (InstrAccess::isXmmVirtual(v, fn))
                xmmMinSeats = std::min(xmmMinSeats, static_cast<uint32_t>((allXmmColours - lost).count()));
    }
    { CFG_PASS_TIME("Belady::A6.operandForbid"); operandForbidSeats = operandForbidSeatsOf(cfg, fn, k_xmm_); }

    const LowPressureScan lowScan = [&] {
        CFG_PASS_TIME("Belady::A7.lowScan");
        // With vector values that lose colours, "low" is judged against the fewest any of them
        // may take: the scan has no per-value budget, and when the peak is at most every value's
        // own count, any set of residents has a colouring (each may take at least that many).
        // Values held below 16 alone make it the 16 they share.
        const uint32_t kScanXmm = xmmMinSeats;
        return scanLowPressure(cfg, fn, am, liveness.get(), regional, {k_gpr_, k_xmm_, k_mask_}, kScanXmm,
                               callee);
    }();
    const bool lowPressure = lowScan.low;
    lowPressureRun = lowPressure;
    lowPeakGpr = lowScan.peakGpr;
    lowPeakXmm = lowScan.peakXmm;
    // A split around a call is a CHOICE, not a forced spill, so it is the one reason to
    // sweep a low-pressure function -- and only once the approval below has made it.
    // So is a 32-byte value across an ABI call (the constant-broadcast split in the
    // sweep): whatever the pressure, emitSpillAroundCall would bracket it. Decided
    // precisely below, once the remat chains are known. And so is the memory-residency cost
    // model's: a call-crossing value it sends to memory gives up a callee-saved seat however
    // low the pressure. It runs in prescanLoops, on the block frequencies, so a function it
    // may act on goes on to there, and `run` takes the fast path once it has declined.
    ymmFn = fn && fn->holdsWideVectors();
    const VRegSet& acrossCallXmm = calleeOf(RegClass::XMM).confined;
    const bool anyConfined = !acrossCallGpr.empty() || !acrossCallXmm.empty();
    const bool costModelMayChoose = costModelOn && anyConfined;
    CFG_DEBUG_PRINT("BeladySpill", "  call-split gate: low=%d remat-from-live=%d cost-model=%d confined gpr=%zu xmm=%zu\n",
                    lowPressure ? 1 : 0, rematFromLive ? 1 : 0, costModelOn ? 1 : 0,
                    acrossCallGpr.size(), acrossCallXmm.size());
    if (lowPressure && !(rematFromLive && anyConfined) && !costModelMayChoose && !ymmFn)
        return lowPressureNoOp();

    { CFG_PASS_TIME("Belady::A8.spillDefs"); collectSpillDefs(cfg, fn, rematFromLive, argSlots_, spillDefs); }
    CFG_PASS_TIME("Belady::A9.callSplitsAndAfter");
    // Each class's callee-saved demand is its own, so each is approved on its own; the two
    // files' values never share a number, so one set holds both.
    if (rematFromLive && !liveRematDef.empty())
        for (const VRegSet* confined : std::array<const VRegSet*, 2>{&acrossCallGpr, &acrossCallXmm}) {
            if (confined->empty()) continue;
            const std::unordered_set<VReg> approved = approveCallSplits(
                cfg, am, *confined, seatValues, liveRematDef,
                [this](const CFGBlock* b, size_t pp, VReg v) { return isLiveAt(b, pp, v); },
                [this](CFGBlock* b, size_t i, VReg v) { return splittableAt(b, i, v); });
            splitApproved.insert(approved.begin(), approved.end());
        }
    if (ymmFn) ymmFromGpr = ymmBroadcastsOfGpr(fn, spillDefs);
    // The other choice worth sweeping a low-pressure function for: a 32-byte value
    // the sweep can recompute after each ABI call it would cross (a constant, or a
    // broadcast of a resident GPR) instead of letting emitSpillAroundCall bracket it.
    ymmSplittable = !ymmFromGpr.empty();
    if (ymmFn && !ymmSplittable)
        for (const auto& [v, chain] : rematChains)
            if (widerThanXmm(fn->typeOf(v).bytes)) { ymmSplittable = true; break; }
    if (lowPressure && splitApproved.empty() && !ymmSplittable && !costModelMayChoose)
        return lowPressureNoOp();

    // PHORM_VERIFY: snapshot the PRE-SPILL strict-SSA IR (before any SPILL/RELOAD
    // is placed) as the ground truth for the reconstruction-equivalence check.
    // This is the true semantics; comparing against it catches BOTH a wrong Belady
    // spill/reload PLACEMENT and a wrong rename wiring (a post-spill snapshot
    // could only catch the latter).
    verifyRecon = phorm_verify::enabled();
    // fresh-name -> origin provenance for the reconstruction-equivalence verifier.
    // Populated by BOTH the connect-phase remat (emitRematCloneInto) and the
    // rename (ssaReconstruct's inheritClass); `origOf` chases it transitively.
    // Member (not local) so IntegratedSpillColor can re-run the check post-
    // coloring against the same provenance. Cleared each run.
    freshToOrig_.clear();
    if (verifyRecon) preSpillIr = snapshotPreSpill(cfg);

    // Parameters / hidden-ret-ptr / closure-env are spillable. A SPILL of a
    // param vreg, inserted at `afterEntryPrologue(entry)`, would land in front
    // of the COPY that cc_lowering emits later for that param -- storing an
    // undefined fresh vreg into the slot -- but for two reasons it does not:
    //
    //   1. emitCalleeSavedSaveRestore tags its callee-save MOVs with
    //      FLAG_PROLOGUE_SAVE, and cc_lowering's "skip past prologue saves"
    //      loop tests that flag (not "rs1 is a callee-saved physreg", which
    //      would also match a SPILL whose color is RBX/RSI/R12+/XMM6+).
    //      cc_lowering stops at the lowered SPILL and inserts its COPY
    //      directly *before* the store -- so the order is ALLOC_LOCALS ->
    //      flagged saves -> COPY paramVreg,paramReg -> SPILL slot,paramVreg.
    //
    //   2. ssaReconstruct's implicit-def seed: when a spilled vreg is live-in
    //      to entry, it seeds a Cytron def at entry, Cytron-renames the
    //      param's vreg to a fresh name, and updates `fn->paramVirtRegs[i]` /
    //      `fn->hiddenRetPtrVReg` so cc_lowering's COPY writes into the
    //      same fresh name the SPILL stores.
    //
    // So `unspillable` is empty; the live-in trim and MIN sweep treat params
    // no differently from any other vreg. A spilled param with a resident use
    // (e.g. the NRVO hidden return pointer, used very early in entry) takes
    // the post-rename copy-then-spill path in ssaReconstruct: the COPY plus an
    // explicit entry SPILL.

    // One spill slot per phi-congruence class, not per vreg (buildPhiSlotClasses).
    { CFG_PASS_TIME("Belady::A10.phiSlots"); buildPhiSlotClasses(cfg, am, phiSlots); }

    // ONE minter for this whole run, shared with every `emitRematCloneInto` call
    // below. It owns the clamp to `kFirstVirtualReg` -- a mint below the boundary
    // silently becomes a machine register -- the
    // high-water publish, and the class carry (vreg_minter.h).
    rematMinter.emplace(cfg);
    numRemats_ = 0;

    // `spilled`: the vregs that live in memory at some point -- each gets a slot,
    // written after its def (step 3) or where it leaves its register (step 4b).
    // Rematerializable values are excluded -- they are recomputed, never stored.
    // Parameters are ordinary members of this set when the live-in trim or MIN
    // sweep evicts them.
    { CFG_PASS_TIME("Belady::A11.backEdgePhis"); phiInputToResult = backEdgePhiInputs(cfg); }
    // `spillWhy` / `droppedAt`, for the trace: why each value was spilled, and for a transit
    // drop the loop header that dropped it -- printed again where its store and reloads
    // land, so a drop and what it costs read as one record (the store runs at its DEF's
    // frequency, which is not the dropping loop's).
    // Off by default: the pass before step 3 already puts a phi in memory exactly when one
    // of its inputs is out of a register at that predecessor's exit, which is the clique
    // above. Propagating on ANY spill of the input also catches inputs spilled only on a
    // cold path and resident at the latch, storing and reloading the phi every iteration
    // for a value spilled only around a cold call.
    // kSpillPolicyFns (bisection) confines both policies to the listed functions.
    newPolicyHere = spillPolicyApplies(fn);
    static const bool eagerPhiSpillFlag = kPhiSpillEagerInput.asBool();
    eagerPhiSpill = eagerPhiSpillFlag || !newPolicyHere;
    // kSpillStoreAtDrop (step 4b): a spilled value's store goes where it leaves its register.
    // `droppedPlacingPhis` holds, per value, the blocks whose phis evicted it: there the
    // register is given up on the incoming edges rather than at a point in the block.
    static const bool storeAtDropFlag = kSpillStoreAtDrop.asBool();
    storeAtDrop = storeAtDropFlag && newPolicyHere;

    // Per-block W sets.
    Wentry.assign(cfg.numBlocks(), WSet{});
    Wexit.assign(cfg.numBlocks(), WSet{});
    // Region-scoped residency (kRegionRestore): `regionDropped` holds the values
    // transit-dropped at a loop header, keyed by that header's block id. Otherwise a drop
    // makes the value spilled for the REST OF THE FUNCTION -- one identity -- so every
    // ENCLOSING loop's back edge has to restore it (the same slot
    // reloaded once per nest level). IRA's model instead
    // gives a value a separate allocno PER REGION and reconciles at the border.
    // `exitOfLoops`: blockId -> the loops this block is an EXIT of, so the walk can
    // re-admit that loop's drops at the exit's Wentry. Built read-only up front.
    if (kRegionRestore) {
        for (auto& Lp : cfg.loops) {
            LoopInfo* L = Lp.get();
            if (!L || !L->header) continue;
            for (CFGBlock* E : L->exitBlocks)
                if (E && E->irBlock && E->reachable) exitOfLoops[E->id].push_back(L);
        }
    }
    visited.assign(cfg.numBlocks(), false);
    sweptIr.assign(cfg.numBlocks(), InstrVec{});
    return std::nullopt;
}

// Step 1: the reference weights, the memory-residency cost model, the loop scans and the
// region-scoped residency decision.
void BeladyRun::prescanLoops() {
    // ---- step 1: loop pre-scan ----------------------------------------
    // Frequency-weighted reference count per vreg -- the spill weight both
    // production allocators rank victims by, and the term our next-use distance
    // lacks entirely.
    //
    //   LLVM  (LiveIntervals::getSpillWeight): (isDef + isUse) *
    //         MBFI->getBlockFreqRelativeToEntryBlock(MBB), summed over refs,
    //         then normalized by live-range size; spill the LOWEST.
    //   GCC   (allocno_spill_priority): a frequency-weighted memory-vs-register
    //         cost differential over pressure contribution; lowest spills first.
    //
    // Frequency is the real BFI under kBfiLoopScale, else approximated as
    // 10^depth -- the order-of-magnitude-per-level model classic allocators
    // used before profile data, saturated because a 6-deep nest overflows fast
    // and only the RANKING matters. BFI is strictly better here: same loop
    // amplification, but it also separates blocks WITHIN a level, so a guarded
    // cold tail inside a hot loop is not scored as hot as the loop body.
    //
    // A continuous weight, because a boolean ([in-loop], [carried]) tags EVERY
    // candidate at the eviction that matters. A value with 2 refs at depth 6
    // outranks one with 1 ref at depth 5 by ~16x even where raw next-use
    // distance ranks it the BETTER victim.
    //
    // Request BFI ONLY when something here actually consumes refWeight.
    // Forcing it unconditionally is not free: it runs BranchProbability +
    // BlockFrequency at SPILL time, before regalloc creates its phi-split and
    // spill blocks, and block_layout later reads that cached result -- so the
    // blocks that did not yet exist carry default edge probabilities and the
    // layout changes for reasons that have nothing to do with frequency.
    static const bool useBfiFlag = kBfiLoopScale.asBool() &&
                                   (kFreqVictim.asBool() || kTransitDropFreq.asBool());
    useBfi = useBfiFlag;
    if (useBfi) am.getResult<BlockFrequencyAnalysis>(cfg);
    blockFreq = spillBlockFrequencies(cfg, useBfi);
    tempPhase.reset(); tempPhase.emplace("Belady::B.refWeight");   // TEMP-BELADY-PHASES
    refWeight = spillRefWeights(cfg, [this](const CFGBlock* b) { return freqOf(b); });

    // Foldability (`InstrAccess::useCanBeMemoryOperand`) is NOT a victim
    // preference tier: many values have every use foldable, far too broad to
    // sit above Belady's distance ordering, which it would override wholesale
    // (measured badly). gcc treats foldability as a COST (`assign_hard_reg`
    // charges and compares against `mem_cost`), never as an ordering tier --
    // the memory-residency cost model below.

    // The memory-residency cost model: see runMemResidencyCostModel.
    if (costModelOn) {
        const VRegSet& acrossCallXmm = calleeOf(RegClass::XMM).confined;
        auto liveAt = [this](const CFGBlock* b, size_t pp, VReg v) { return isLiveAt(b, pp, v); };
        runMemResidencyCostModel(cfg, fn, [this](const CFGBlock* b) { return freqOf(b); },
                                 [this](const LoopInfo* L) { return loopEntryFreq(L); },
                                 acrossCallGpr, acrossCallXmm,
                                 CalleeDemand(cfg, acrossCallGpr, seatValues, liveAt),
                                 CalleeDemand(cfg, acrossCallXmm, seatValues, liveAt), unspillable,
                                 rematChains, forcedSpill_, defRender, memCosts);
    }

    // usedInLoopByHeader[headerId] = values read inside the loop ∪ phi
    // results at the header.
    // definedInLoopByHeader[headerId] = values DEFINED anywhere in the loop
    // (incl. phi results). A value live-INTO the header but NOT in this set is
    // loop-INVARIANT w.r.t. the loop: the loop neither writes it (not here) nor,
    // for a transit value, reads it (!usedHere) — so keeping it resident across
    // the loop costs ZERO back-edge maintenance. This is the carried-vs-invariant
    // discriminator the transit-drop heuristic needs.
    // headerPhiInfo[headerId] = the phis at that header -- used to keep
    // `connect`/`Wentry` decisions phi-aware.
    tempPhase.reset(); tempPhase.emplace("Belady::C.loops");   // TEMP-BELADY-PHASES
    scanSpillLoops(cfg, [this](CFGBlock* B) { return purePhiOperandsOf(B); }, usedInLoopByHeader,
                   definedInLoopByHeader, headerPhiInfo);

    // ---- REGION-SCOPED residency decision (kLoopStableResidency) ------------
    // decideLoopStableResidency: the values each loop keeps resident for its whole body.
    if (kLoopStableResidency)
        decideLoopStableResidency(cfg, fn, *liveness, regional, useBfi, phiSlots, headerPhiInfo,
                                  k_gpr_, k_xmm_, callee, loopSeatless, xmmBelow16Values,
                                  loopPinned, loopPinnedClass);

    // Callee-saved sub-budget victim coldness. When the sub-budget forces evicting an across-call GPR, raw
    // farthest-NEXT-USE is frequency-blind: a HOT invariant read every iteration
    // (e.g. a loop-header `CMP row, start_row`) has a large instruction-distance
    // next use, so it looks like the best victim — yet spilling it puts a reload
    // on the hot back-edge while a callee-saved seat may sit idle. A value used
    // ONLY in blocks that DON'T dominate the loop's back-edge is conditionally-
    // executed (cold): spilling it costs a reload only on the rarely-taken arm.
    // clang likewise spills the cold one and keeps the hot invariant in a
    // callee-saved register the whole loop.
    // Dominance-of-the-latch is the coldness proxy here.
    // Only consulted for acrossCallGpr members under the sub-budget path; the
    // total-k Belady-MIN is untouched.
    //
    // OPEN: BFI is strictly finer than this predicate: dominance-of-the-back-edge
    // is BINARY (a block either always executes per trip or does not), while BFI
    // separates blocks WITHIN a nesting level. A frequency-ratio formulation is
    // unmeasured against this one. Note kColdUseDrop (the header drop of a value
    // used only in cold blocks) is default ON, so this predicate is a shipping
    // decision, not just the default-OFF kColdVictim path.
    //
    // CRITICAL: "no use in L" is NOT cold — an OUTER-loop invariant (start_row)
    // has zero uses in an INNER nested loop, so classifying !anyUse as cold would
    // preferentially spill the hot outer invariant when eviction happens at the
    // inner nest (the exact nested-cold-loop trigger). Instead recurse to
    // L->parent: a value transit w.r.t. L is classified at the enclosing loop
    // where it is actually used. Truly outermost-transit (no use anywhere) ⇒ cold.
    // Per-loop hot-block set (dominates every back-edge source) memoized once
    // (usedOnlyInColdBlocks, coldMemo).

    // WRITE-AWARENESS for the sub-budget victim rank (`spill-prefer-readonly`).
    //
    // A spilled value's cost is decided by whether the loop WRITES it, not by
    // how often it is READ. Measured: extra loads per iteration cost nothing,
    // a pure store ~0.8 points, a read-modify-write ~2 points (store throughput
    // plus the store-to-load forward on the accumulator's own cross-iteration
    // recurrence).
    //
    // That inverts what farthest-next-use picks. A hot invariant read every
    // iteration has a NEAR next use, so Belady refuses to evict it, and the
    // coldness tier above reinforces that. But that reload is free and the
    // accumulator it displaces is not: gcc parks the loop control in memory
    // and keeps the accumulators in registers.
    //
    // Classes, not names: an accumulator wears several SSA names across a loop.
    // Built from the SAME helper the mem-pin candidate test uses, so the two
    // cannot disagree about what "updated in place in a loop" means. Gated so
    // the default path does not pay the extra walk of the function (writtenInLoop).
    if (preferReadonlyVictim)
        computeInLoopUpdateClasses(cfg, rmwClassOf, rmwUpdateLoops);
    //
    // "Hot" (cold-by-freq: a block-frequency ratio against the loop header, else
    // dominance of every back-edge source) is defined ONCE, in LoopHotness
    // (register_pressure.h), shared with the pre-regalloc gates that must predict
    // which transit values this pass keeps resident.
    hotness.emplace(cfg, am);

    // Transit-drop guard (hotInEnclosingLoop). `vr` is about to be transit-dropped at loop
    // L's header (it is live-through-but-!usedHere for L). Return true if `vr` is
    // hot-used in an ENCLOSING loop of L — read in a block that dominates that outer
    // loop's back-edge, i.e. every outer iteration. Then dropping it here and
    // reloading at its outer use lands the reload on the OUTER hot path. A transit
    // base used DEEPER (inner nest), not in an enclosing loop, is NOT spared and keeps
    // dropping. Memoized per (L-header, vreg), in LoopHotness (shared with the
    // pre-regalloc gates; see there for why the test is not frequency-gated).
}

// One block of the forward RPO sweep (step 2): its entry set, then the MIN sweep over its
// instructions, leaving its rewrite in sweptIr and its exit set in Wexit.
void BeladyRun::sweepBlock(CFGBlock* blk) {
    if (!blk->reachable) return;
    BlockSweep s{blk, {}, {}, {}, {}, {}, {}, 0};
    entrySet(s);
    settleEntrySet(s);
    recordPressure(s, SIZE_MAX);
    for (size_t i = 0; i < blk->irBlock->instructions.size(); ++i) sweepInstr(s, i);
    finishBlock(s);
}

void BeladyRun::noteMaxG(CFGBlock* B, size_t n) {
            if (n > blockMaxWg[B->id]) blockMaxWg[B->id] = static_cast<uint32_t>(n);
}

void BeladyRun::addLiveInByClass(BlockSweep& s) {
            auto pushVReg = [&](VReg vr) {
                if (!x64::isVirtualReg(vr)) return;
                s.pickWref(classifyVreg(vr, fn)).insert(vr);
            };
            forEachLiveVReg(*liveness, regional, s.B, 0, pushVReg);
}

// The block's entry set, before trimming: the entry's live-ins, a loop header's
// conservative set, or a join's intersection of its predecessors' exit sets.
void BeladyRun::entrySet(BlockSweep& s) {
        auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
        if (B->predecessors.empty()) {
            // Entry: parameters / captures arrive in registers.
            addLiveInByClass(s);
        } else if (loopHeaderedBy(B)) {
            headerEntrySet(s);
        } else {
            joinEntrySet(s);
        }
}

// Conservative loop-header entry set.
void BeladyRun::headerEntrySet(BlockSweep& s) {
    CFGBlock* B = s.B;
    HeaderEntry h{usedInLoopByHeader[B->id], definedInLoopByHeader[B->id], headerPhiInfo[B->id],
                  {}, false, 0, 0, 0, false, 0, {}, {}};
    headerTransitPressure(h, B);
    costRegionDrops(h, B);
    quantizedTransitDrops(h, B);
    forEachLiveVReg(*liveness, regional, B, 0, [&](VReg vr) { headerHandle(s, h, vr); });
    // [BH-4.2.2] `alive = block.phis + block.liveIn`, the other half.
    //
    // The walks above draw candidates from LIVE-IN only. A loop-carried
    // value is a PHI RESULT at the header -- defined there, therefore not
    // live-in -- so without this it is never a candidate for the header's
    // resident set, and residency for exactly the values the loop carries
    // is left entirely to `connect`'s per-edge reconciliation (accumulators
    // churning through memory with registers idle at the header).
    //
    // Phi results run through the same `headerHandle` as live-ins so the
    // cold-use-drop and transit rules apply identically, and trimToK still
    // bounds the result by k -- this widens the CANDIDATE set, it does not
    // force residency. Only the values the REGION decision selected, not
    // every phi result: feeding all of them starves the body (see
    // decideLoopStableResidency).
    if (kLoopStableResidency && B->loop && loopPinned.count(B->loop)) {
        const WSet& sel = loopPinned[B->loop];
        for (VReg pr : sel.gpr) headerHandle(s, h, pr);
        for (VReg pr : sel.xmm) headerHandle(s, h, pr);
        for (VReg pr : sel.mask) headerHandle(s, h, pr);
    }
}

// A transit value that no entering edge holds is already in memory and
// stays there through this loop (`transit-not-readmitted` below). It
// occupies no register here, so it is neither part of this loop's
// pressure nor a drop candidate: counting it would make a loop nested in
// the one that dropped it look one seat short and drop a second, real value.
bool BeladyRun::notHeldOnEntry(HeaderEntry& h, CFGBlock* B, VReg vr) {
                auto& [usedHere, definedHere, hpi, notHeldMemo, transitDropOK, peakG, peakGCallee,
                       peakX, xmmTransitDropOK, regionExcess, quantizedTransitDrop, costRegionDrop] = h;
                if (usedHere.count(vr) || hpi.results.count(vr)) return false;
                auto it = notHeldMemo.find(vr);
                if (it != notHeldMemo.end()) return it->second;
                bool sawEntry = false, heldOnEntry = false;
                const RegClass cls = classifyVreg(vr, fn);
                for (CFGBlock* P : B->predecessors) {
                    if (!P || !P->reachable || !visited[P->id]) continue;
                    if (B->loop && B->loop->contains(P)) continue;   // back edge
                    sawEntry = true;
                    if (Wexit[P->id].has(cls, vr)) heldOnEntry = true;
                }
                const bool r = sawEntry && !heldOnEntry;
                notHeldMemo.emplace(vr, r);
                return r;
}

bool BeladyRun::notResidentHere(HeaderEntry& h, CFGBlock* B, VReg vr) {
                static const bool pressureResident = kTransitPressureResident.asBool();
                return pressureResident && notHeldOnEntry(h, B, vr);
}

// The loop's pre-trim pressure, and the drops it opens.
//
            // PHORM_KEEP_INVARIANT_TRANSIT (default OFF, measured a REGRESSION):
            // keep loop-INVARIANT transit resident instead of dropping it, to park
            // it in an idle callee-saved reg at zero back-edge cost. It reaches
            // msvc's register shape on a tiled matmul but runs ~15% SLOWER: msvc's
            // win is inner-loop strength reduction (pointer-increment addressing +
            // unroll) that shrinks the working set so bases fit WITHOUT evicting
            // hot values; an index-recomputing inner loop can't, so parking bases
            // there forces a hot-value spill. (keepInvariantTransit is the run's.)
            // The transit-drop (below) only pays off when this loop is
            // genuinely OVER the GPR budget -- there the register freed by not
            // pinning a transit value relieves real spilling. On a loop that
            // fits, dropping a transit value merely relocates its reload to a
            // (possibly hotter) deeper use.
            // So gate the drop on the loop's pre-trim GPR peak over its blocks.
            // The XMM peak, for the XMM half of the same question: gated on GPR
            // pressure, an XMM transit value would drop whenever the GPR gate
            // opened -- freeing an XMM register a GPR-pressured loop has no use
            // for, and paying the restore on every back edge of the enclosing
            // loop. An XMM value drops only when XMM is over k.
void BeladyRun::headerTransitPressure(HeaderEntry& h, CFGBlock* B) {
            auto& [usedHere, definedHere, hpi, notHeldMemo, transitDropOK, peakG, peakGCallee,
                   peakX, xmmTransitDropOK, regionExcess, quantizedTransitDrop, costRegionDrop] = h;
            if (!kSkipSinkTransit && B->loop) {
                // Also track the peak count of across-call GPRs
                // (each needs a callee-saved seat). A loop that fits k_gpr_ total
                // but oversubscribes the callee-saved sub-budget still spills and
                // (via connect) emits a dead back-edge reload for a
                // live-through-but-unused invariant. Opening transit-drop here
                // lets that invariant leave Wentry[header].
                for (CFGBlock* LB : B->loop->blocks) {
                    // Skip unreachable blocks: their per-point liveness was
                    // never computed, so liveBefore() returns an inconsistent
                    // view (numBits > backing buffer) and a test()/size() scan
                    // over-reads. Mirror the interference-graph builder exactly
                    // — reachability guard + forEachSetBit (which only visits
                    // set bits within the view's own word count).
                    if (!LB->reachable || !LB->irBlock) continue;
                    const size_t nIns = LB->irBlock->instructions.size();
                    for (size_t i = 0; i <= nIns; ++i) {
                        int g = 0, gCallee = 0, x = 0;
                        auto countLive = [&](VReg vv) {
                            if (!x64::isVirtualReg(vv) || notResidentHere(h, B, vv)) return;
                            const RegClass vc = classifyVreg(vv, fn);
                            if (vc == RegClass::XMM) { ++x; return; }
                            if (vc == RegClass::MASK) return;   // no transit drop for a mask
                            ++g;
                            if (calleeOf(RegClass::GPR).bound.count(vv)) ++gCallee;
                        };
                        forEachLiveVReg(*liveness, regional, LB, i, countLive);
                        if (g > peakG) peakG = g;
                        if (gCallee > peakGCallee) peakGCallee = gCallee;
                        if (x > peakX) peakX = x;
                    }
                }
                // Region-border feasibility:
                // an IRA-style border move must land at the loop EXIT, not on the
                // enclosing back edges. It can be placed WITHOUT splitting only
                // when the exit block has a single predecessor -- then its head IS
                // the edge. With several predecessors the reload would have to sit
                // at the exiting block's tail, which runs every iteration: the
                // same defect inverted. Report the shape.
                if (cfgDebugActive() && B->loop) {
                    for (CFGBlock* E : B->loop->exitBlocks) {
                        if (!E || !E->irBlock) continue;
                        // LLVM LoopSimplify's DEDICATED EXIT test: are ALL of
                        // E's predecessors inside the loop? If so E is reachable
                        // only from the loop, so its HEAD is the border -- code
                        // there runs once per exit, no split needed. (Not
                        // preds==1, which is strictly stronger: two preds both
                        // INSIDE the loop is already dedicated.)
                        size_t outside = 0;
                        for (CFGBlock* P : E->predecessors)
                            if (P && !B->loop->contains(P)) ++outside;
                        CFG_DEBUG_PRINT("BeladySpill",
                            "  region-exit %s(d=%zu) -> exit %s preds=%zu "
                            "outside=%zu %s\n",
                            blockId(B).c_str(),
                            LoopAnalysis::loopDepth(B),
                            blockId(E).c_str(),
                            E->predecessors.size(), outside,
                            outside == 0 ? "DEDICATED (border = exit head)"
                                         : "not-dedicated (needs exit-block insertion)");
                    }
                }
                const int gSeats = static_cast<int>(calleeOf(RegClass::GPR).seats);
                transitDropOK = (peakG > static_cast<int>(k_gpr_))
                             || (kWidenTransitCallee && peakGCallee > gSeats);
                CFG_DEBUG_PRINT("BeladySpill",
                    "  transit-pressure %s: peakG=%d peakGCallee=%d k_gpr=%u calleeSeats=%d "
                    "peakX=%d k_xmm=%u transitDropOK=%d\n",
                    blockId(B).c_str(), peakG, peakGCallee,
                    k_gpr_, gSeats, peakX, k_xmm_, transitDropOK ? 1 : 0);
            }
            static const bool xmmByXmm = kXmmTransitByXmmPressure.asBool();
            xmmTransitDropOK = xmmByXmm ? peakX > static_cast<int>(k_xmm_)
                                        : transitDropOK;
            // How many seats this region is actually short of. Every drop past
            // that is a value put in memory that a register was available for,
            // which is the failure mode the quantization below prevents. The
            // cost-region drop is bounded by the same number, and gcc's equivalent bound is
            // that it only reaches memory when no register was left.
            if (peakG > static_cast<int>(k_gpr_))
                regionExcess = peakG - static_cast<int>(k_gpr_);
            else if (peakGCallee > static_cast<int>(calleeOf(RegClass::GPR).seats))
                regionExcess = peakGCallee - static_cast<int>(calleeOf(RegClass::GPR).seats);
}

            // COST-RANKED REGION VICTIMS.
            //
            // What dropping a value for the duration of this loop actually costs
            // is its references INSIDE the loop plus the border moves, and the
            // border belongs on THIS side of the comparison. gcc says so
            // explicitly in move_spill_restore: the sign of
            // `spill_inside_loop_cost` depends on whether the PARENT allocno got
            // a register --
            //
            //     if (ALLOCNO_HARD_REGNO (parent_allocno) < 0)
            //       cost -= border_costs.spill_outside_loop_cost ();
            //     else
            //       cost += border_costs.spill_inside_loop_cost ();
            //
            // -- and in our allocator the value IS register-resident outside the
            // loop, so the second arm is always the one that applies: dropping
            // creates a save on entry and a restore on exit. (Treating the
            // border as the price of KEEPING the register is the opposite sign:
            // traffic leaves the innermost bodies and reappears multiplied in
            // every enclosing loop, paid once per entry at every nest level.)
            //
            // With the sign right there is no absolute threshold left to test:
            // every candidate costs something, one of them has to go, and the
            // question is only WHICH and HOW MANY. Cheapest first, bounded by
            // the seats the region is actually short -- which is what gcc does
            // by construction, since it only reaches memory when no register
            // remained.
            //
            // ============================================================
            // READ THIS BEFORE ENABLING THE FLAG. Default OFF, and MEASURED
            // as a regression (a tiled matmul +18.6%, other kernels noise).
            // Kept because the per-region cost accounting is reusable, NOT
            // because the policy works.
            //
            // WHY it regresses: this selection produces the SAME candidate
            // set as the quantized-transit-drop below. Since it sits AFTER
            // that branch in the else-if chain, the only values it ever acts
            // on are the ones the earlier branch DECLINED, and what declines
            // them is `kSpareEnclHotTransit`. So its entire distinct effect is
            // to override that guard. Making the cost model DERIVE the guard
            // (charging the enclosing loop's references below) does not work
            // either: the term computes 0 for exactly the values the guard
            // protects. The guards are where the measured knowledge lives.
            // ============================================================
void BeladyRun::costRegionDrops(HeaderEntry& h, CFGBlock* B) {
            auto& [usedHere, definedHere, hpi, notHeldMemo, transitDropOK, peakG, peakGCallee,
                   peakX, xmmTransitDropOK, regionExcess, quantizedTransitDrop, costRegionDrop] = h;
            if (costRegionDropsOn && transitDropOK && regionExcess > 0) {
                const double border = loopBorderCost.count(B->id)
                    ? loopBorderCost[B->id] : 0.0;
                std::vector<std::pair<double, VReg>> cands;
                size_t rejCarried = 0;
                auto consider = [&](VReg vr) {
                    if (!x64::isVirtualReg(vr)) return;
                    if (unspillable.count(vr)) return;
                    if (rematChains.count(vr)) return;
                    if (classifyVreg(vr, fn) != RegClass::GPR) return;
                    // A pure phi input is materialised per-edge by `connect`; it
                    // is not resident here to give up.
                    if (hpi.pure.count(vr)) return;
                    // LOOP-CARRIED VALUES ARE NOT CANDIDATES. A phi result at
                    // THIS header is a recurrence: parking it puts a store and a
                    // reload inside the dependence cycle, so every iteration
                    // waits on a store-to-load forward instead of a register.
                    // That lengthens the critical path without changing the
                    // instruction count, which is precisely the cost this
                    // model -- a count of memory OPERATIONS -- cannot see.
                    // `mem-pin-vars` encodes the same constraint from the other
                    // side, by refusing a class read in a loop unless the loop
                    // has a call to hide the round trip. (Measured: a 14% loss
                    // with the static counts barely moving.)
                    if (hpi.results.count(vr)) { ++rejCarried; return; }
                    if (notResidentHere(h, B, vr)) return;
                    // WHAT THE DROP COSTS, all of it. Three terms:
                    //
                    //   inLoop    the references inside L, now in memory
                    //   border    the save on entry and restore on exit
                    //   enclosing the references in the ENCLOSING loop. A value
                    //             not read in L can still be read by L's parent,
                    //             and then dropping it here forces a restore on
                    //             every one of the parent's back edges. The cost
                    //             of the decision lands OUTSIDE the region the
                    //             decision is about, so a per-region cost that
                    //             only looks inside its own region cannot see
                    //             it.
                    //
                    // The enclosing figure is that loop's accumulated cost minus
                    // this one's, i.e. the references the parent makes OUTSIDE
                    // L -- the per-region totals already propagate subtree costs
                    // upward, so the subtraction is what isolates the parent's
                    // own traffic.
                    //
                    // It does NOT stand in for `kSpareEnclHotTransit`: measured,
                    // this term is 0 for exactly the values that guard protects.
                    // The guard walks EVERY enclosing loop and tests hot blocks;
                    // this measures only the immediate parent's references
                    // outside L, a different quantity. Correct for what it
                    // computes, but not a cover for the enclosing-use hazard.
                    const double inLoop = costMemInLoop(vr, B->id);
                    double enclosing = 0.0;
                    if (B->loop && B->loop->parent && B->loop->parent->header) {
                        const double parentCost =
                            costMemInLoop(vr, B->loop->parent->header->id);
                        if (parentCost > inLoop) enclosing = parentCost - inLoop;
                    }
                    cands.emplace_back(inLoop + border + enclosing, vr);
                };
                forEachLiveVReg(*liveness, regional, B, 0, consider);
                std::sort(cands.begin(), cands.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first < b.first;
                              return a.second < b.second;      // stable, order-free
                          });
                const size_t nDrop =
                    std::min(cands.size(), static_cast<size_t>(regionExcess));
                for (size_t i = 0; i < nDrop; ++i) costRegionDrop.insert(cands[i].second);
                CFG_DEBUG_PRINT("BeladySpill",
                    "  cost-region-reject %s: loop-carried=%zu\n",
                    blockId(B).c_str(), rejCarried);
                // The three cost terms for each candidate IN RANK ORDER, to
                // answer "why was this one chosen over that one".
                for (size_t i = 0; i < cands.size() && i < 8; ++i) {
                    const VReg cv = cands[i].second;
                    double encl = 0.0;
                    if (B->loop && B->loop->parent && B->loop->parent->header) {
                        const double pc = costMemInLoop(cv, B->loop->parent->header->id);
                        const double ic = costMemInLoop(cv, B->id);
                        if (pc > ic) encl = pc - ic;
                    }
                    CFG_DEBUG_PRINT("BeladySpill",
                        "    cand v%d total=%.3g (inLoop=%.3g border=%.3g "
                        "enclosing=%.3g)%s\n",
                        static_cast<int>(cv.num()), cands[i].first, costMemInLoop(cv, B->id), border,
                        encl, i < static_cast<size_t>(regionExcess) ? " DROP" : "");
                }
                CFG_DEBUG_PRINT("BeladySpill",
                    "  cost-region %s: cands=%zu excess=%d drop=%zu "
                    "border=%.3g cheapest=%.3g\n",
                    blockId(B).c_str(), cands.size(), regionExcess,
                    nDrop, border, cands.empty() ? 0.0 : cands[0].first);
            }
}

// Quantized transit-drop (kQuantizedTransitDrop): when over budget,
// drop only excess = peakG - k_gpr_ (else callee excess if that opened
// the gate), farthest next-use first -- not every transit. Dropping all
// overshoots (e.g. needs to shed ~9, sheds ~15, lands 6 under).
// XMM transit stays all-or-nothing (peakG is GPR-only).
void BeladyRun::quantizedTransitDrops(HeaderEntry& h, CFGBlock* B) {
            auto& [usedHere, definedHere, hpi, notHeldMemo, transitDropOK, peakG, peakGCallee,
                   peakX, xmmTransitDropOK, regionExcess, quantizedTransitDrop, costRegionDrop] = h;
            if (kQuantizedTransitDrop && transitDropOK) {
                auto isQuantizedGprCand = [&](VReg vr) -> bool {
                    if (!x64::isVirtualReg(vr)) return false;
                    if (unspillable.count(vr)) return false;
                    if (hpi.pure.count(vr)) return false;
                    if (rematChains.count(vr)) return false;
                    if (usedHere.count(vr)) return false;
                    if (notResidentHere(h, B, vr)) return false;
                    if (keepInvariantTransit && !definedHere.count(vr)) return false;
                    if (beladySparesTransit(vr, B->loop, acrossCallGpr, *hotness)) return false;
                    if (classifyVreg(vr, fn) != RegClass::GPR) return false;
                    return true;
                };
                std::vector<VReg> cands;
                auto collect = [&](VReg vr) {
                    if (isQuantizedGprCand(vr)) cands.push_back(vr);
                };
                forEachLiveVReg(*liveness, regional, B, 0, collect);
                // Victim ORDER. Pure farthest-next-use answers "which value is
                // needed last", which is Belady-optimal for a uniform-cost
                // machine -- but a reload's cost is NOT uniform, it is the
                // frequency of the block that reloads. A transit value used
                // once in a cold tail is cheap to drop however soon that use
                // is; one used on a hot ENCLOSING back edge is expensive
                // however far away it is, paying a restore per enclosing back
                // edge.
                //
                // kTransitDropFreq layers `refWeight` (frequency-weighted
                // reference count, the same lowest-first rule the main
                // eviction's kFreqVictim uses) over the ordering, with distance
                // breaking exact ties so Belady-MIN still separates equally-hot
                // values. refWeight uses the real BlockFrequencyAnalysis by
                // default (`useBfi` is kBfiLoopScale && (kFreqVictim ||
                // kTransitDropFreq), and the latter two are the shipping
                // defaults), falling back to the 10^depth proxy only with the
                // closed form off.
                auto transitWeight = [&](VReg v) -> double {
                    // refWeight counts references over the whole FUNCTION, but
                    // this is a decision at a program point: a value with no
                    // next use is dead from here and is the free victim, yet
                    // its historical refs still score high. Zero it, exactly as
                    // the main eviction scan does.
                    if (nud.nextUseIn(B, v) >= NextUseDistanceAnalysis::INF)
                        return 0.0;
                    auto it = refWeight.find(v);
                    return it == refWeight.end() ? 0.0 : it->second;
                };
                // WHAT THE DROP COSTS, directly. A dropped transit value comes back
                // once per iteration of the innermost ENCLOSING loop that reads it
                // (that loop's header readmits it, so its back edge reloads), and
                // never more often than this loop is entered. (`refWeight` alone can
                // rank coldest a value whose drop reloads it on the enclosing back
                // edge every iteration, over one read two levels out that would come
                // back far less often.)
                static const bool restoreRank = kTransitDropRestoreCost.asBool();
                static const bool storeRank = kTransitDropStoreCost.asBool();
                // The next-use distances are built lazily, at the first eviction.
                // Without this a header reached before any block evicted would read
                // INF for every candidate, so the weight and the distance tie-break
                // would both tie and the order would be whatever `std::sort` left.
                if (!cands.empty()) ensureNud();
                const double entryF = loopEntryFreq(B->loop);
                std::unordered_map<VReg, double> restoreFreq;
                for (VReg v : cands) {
                    const LoopInfo* outer = B->loop;
                    double f = -1.0;
                    for (const LoopInfo* P = B->loop->parent; P; P = P->parent) {
                        if (!P->header) continue;
                        outer = P;
                        if (usedInLoopByHeader[P->header->id].count(v)) {
                            f = freqOf(P->header);
                            break;
                        }
                    }
                    // Read by no enclosing loop: it comes back past the outermost.
                    if (f < 0.0) f = loopEntryFreq(outer);
                    restoreFreq[v] = std::min(f, entryF);
                    // ...plus the store the drop adds: step 3 writes the slot after the
                    // def, so it runs as often as the def's block -- the candidate block of
                    // a scan, while the loop that dropped it may never be entered. Nothing
                    // new for a value already spilled or recomputed rather than stored.
                    if (storeRank && !spilled.count(v) && !rematChains.count(v)) {
                        auto db = defSiteBlock.find(v);
                        restoreFreq[v] += freqOf(db != defSiteBlock.end() ? db->second : cfg.entry);
                    }
                }
                std::sort(cands.begin(), cands.end(), [&](VReg a, VReg b) {
                    if (restoreRank) {
                        const double ra = restoreFreq[a], rb = restoreFreq[b];
                        if (ra != rb) return ra < rb;
                    }
                    if (kTransitDropFreq) {
                        double wa = transitWeight(a), wb = transitWeight(b);
                        if (wa != wb) return wa < wb;   // coldest = cheapest first
                    }
                    return nud.nextUseIn(B, a) > nud.nextUseIn(B, b);
                });
                if (cfgDebugActive()) {
                    for (size_t i = 0; i < cands.size(); ++i)
                        CFG_DEBUG_PRINT("BeladySpill",
                            "    transit-cand v%d restoreFreq=%.4g refWeight=%.4g "
                            "entryFreq=%.4g def=%s\n",
                            static_cast<int>(cands[i].num()), restoreFreq[cands[i]],
                            transitWeight(cands[i]), entryF, defText(cands[i]).c_str());
                }
                int excess = 0;
                if (peakG > static_cast<int>(k_gpr_))
                    excess = peakG - static_cast<int>(k_gpr_);
                else if (kWidenTransitCallee &&
                         peakGCallee > static_cast<int>(calleeOf(RegClass::GPR).seats))
                    excess = peakGCallee - static_cast<int>(calleeOf(RegClass::GPR).seats);
                const size_t nDrop = std::min(cands.size(),
                    static_cast<size_t>(excess > 0 ? excess : 0));
                for (size_t i = 0; i < nDrop; ++i)
                    quantizedTransitDrop.insert(cands[i]);
                CFG_DEBUG_PRINT("BeladySpill",
                    "  quantized-transit-drop %s: cands=%zu excess=%d drop=%zu "
                    "peakG=%d k=%u\n",
                    blockId(B).c_str(), cands.size(), excess, nDrop,
                    peakG, k_gpr_);
            }
}

// One live-in (or region-selected phi result) of a loop header: kept as a candidate for
// the entry set, or dropped from it under one of the drop rules.
void BeladyRun::headerHandle(BlockSweep& s, HeaderEntry& h, VReg vr) {
                auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
                auto& [usedHere, definedHere, hpi, notHeldMemo, transitDropOK, peakG, peakGCallee,
                       peakX, xmmTransitDropOK, regionExcess, quantizedTransitDrop, costRegionDrop] = h;
                if (!x64::isVirtualReg(vr)) return;
                if (unspillable.count(vr)) {
                    // Parameters are never spilled — keep resident.
                    s.pickWref(classifyVreg(vr, fn)).insert(vr);
                } else if (hpi.pure.count(vr)) {
                    // Pure phi input: `connect` reloads it per-edge as
                    // needed; don't keep it resident, don't mark it spilled.
                    // PURE only if nothing past the phis reads it: a value that
                    // starts a loop's IV AND is read inside it (an inner IV's
                    // start) must not be taken as pure.
                    CFG_DEBUG_PRINT("BeladySpill",
                        "  header %s: v%d not resident -- a pure phi input here\n",
                        blockId(B).c_str(), static_cast<int>(vr.num()));
                    return;
                } else if (!usedHere.count(vr) && seatlessThrough(B->loop, vr)) {
                    // Live THROUGH a loop that never reads it, across a site in it that leaves
                    // it no register (a SysV call for a double, any ABI call for a vector wider
                    // than an xmm, any call for a mask): no register keeps it here whatever the
                    // pressure. Held into the loop, it would be evicted at the site and reloaded
                    // on every back edge, a store and a load per iteration; dropped here, it is
                    // stored once after its def and reloaded at its use past the loop -- what
                    // gcc does for convexGjk's invariants. A constant is not held, as below.
                    CFG_DEBUG_PRINT("BeladySpill",
                        "  header %s: v%d not resident -- through a loop with a site that leaves it "
                        "no register\n", blockId(B).c_str(), static_cast<int>(vr.num()));
                    if (rematChains.count(vr)) return;
                    markSpilled(vr, "live through a loop with a site that leaves it no register");
                    if (cfgDebugActive()) droppedAt[vr] = B;
                    regionDropped[B->id].insert(vr);
                    return;
                } else if (!usedHere.count(vr) && rematChains.count(vr) &&
                           // A constant is dropped here only under its file's pressure,
                           // as a transit value is (transitDropOK / xmmTransitDropOK):
                           // with the file nearly empty the drop buys nothing, and its
                           // rebuild lands on the ENCLOSING loop's back edge (e.g. a
                           // broadcast rebuilt every iteration of an outer scan because
                           // a cold inner loop never reads it). Ungated, a low-pressure
                           // function would still rematerialize after every loop, and
                           // the fast path's "the sweep would change nothing" would be
                           // false.
                           // A mask has no file pressure measured here: never dropped.
                           (classifyVreg(vr, fn) == RegClass::XMM    ? xmmTransitDropOK
                            : classifyVreg(vr, fn) == RegClass::MASK ? false
                                                                     : transitDropOK)) {
                    CFG_DEBUG_PRINT("BeladySpill",
                        "  header %s: v%d not resident -- remat, unused in the loop\n",
                        blockId(B).c_str(), static_cast<int>(vr.num()));
                    // Rematerializable value live THROUGH the loop but unused
                    // in it: it is free to recompute after the loop, so do
                    // NOT occupy a register across a loop that never reads it.
                    // Keeping it resident is exactly the wasted cross-loop
                    // residency that forms the colouring clique remat exists
                    // to dissolve (k transit constants pinned through the
                    // body). Drop it here; its post-loop use recomputes it.
                    // No markSpilled — remat values get no slot/store.
                    return;
                } else if (!usedHere.count(vr) &&
                           !(keepInvariantTransit && !definedHere.count(vr)) &&
                           // spare-encl-hot-transit: only spare an ACROSS-CALL
                           // invariant -- the point is "keep the across-call value in
                           // an idle callee-saved seat instead of spilling it".
                           // Sparing a NON-across-call value in a total-k
                           // over-pressure loop (no in-loop calls, peakGCallee=0)
                           // over-subscribes the register file and the connect/phi
                           // materialization mis-merges. acrossCallGpr ties the spare
                           // to the mechanism and excludes that class;
                           // kSpareEnclHotAny drops the acrossCall requirement.
                           // OPEN: in a calls-free function the AND is empty, so a
                           // transit value used in an ENCLOSING loop still drops and
                           // forces a restore on each enclosing back edge (the
                           // RATIONALE INVERTED trace below); whether the
                           // over-subscription premise holds there is unmeasured.
                           // Narrower than KEEP_INVARIANT_TRANSIT, which spares ALL
                           // invariants including those with no enclosing use.
                           !beladySparesTransit(vr, B->loop, acrossCallGpr, *hotness) &&
                           // Each class by its own pressure: XMM by xmmTransitDropOK alone
                           // (once also behind the GPR gate, so a loop over its vector budget
                           // with few GPRs live dropped nothing); GPR transit only if selected
                           // above.
                           (classifyVreg(vr, fn) == RegClass::XMM
                                ? xmmTransitDropOK
                                : classifyVreg(vr, fn) == RegClass::MASK
                                ? false
                                : transitDropOK &&
                                  (!kQuantizedTransitDrop || quantizedTransitDrop.count(vr)))) {
                    // A NON-remat value live THROUGH this loop but never
                    // READ in it (a TRANSIT value, e.g. a loop-invariant param
                    // used only at a deeper level). Drop from W + markSpilled so
                    // it reloads at its actual (deeper) use instead of occupying
                    // a register across -- and reloading on every back-edge of --
                    // a loop that never reads it. `SKIP_SINK_TRANSIT` offs all
                    // transit-drop; `KEEP_INVARIANT_TRANSIT` (default OFF)
                    // spares ALL invariants; `SPARE_ENCL_HOT_TRANSIT` (default
                    // ON) spares only invariants hot in an *enclosing* loop and
                    // still drops deeper-only bases.
                    // This assumes the value's real use is DEEPER than this
                    // loop. When the use is SHALLOWER the trade inverts:
                    // dropping here frees a register in this loop but forces a
                    // restore on the back edge of every ENCLOSING loop on the way
                    // back out (the same slot reloaded once per nest level).
                    // Report the depths so the assumption is checkable.
                    if (cfgDebugActive()) {
                        const bool enclHot = hotInEnclosingLoop(vr, B->loop);
                        const bool acrossCall = acrossCallGpr.count(vr) > 0;
                        CFG_DEBUG_PRINT("BeladySpill",
                            "  transit-drop v%d at %s(d=%zu) enclHot=%d "
                            "acrossCall=%d %s\n",
                            static_cast<int>(vr.num()), blockId(B).c_str(),
                            LoopAnalysis::loopDepth(B), enclHot ? 1 : 0,
                            acrossCall ? 1 : 0,
                            (enclHot && !acrossCall)
                                ? "RATIONALE INVERTED: used in an ENCLOSING loop, so the "
                                  "drop forces a restore on each enclosing back edge; the "
                                  "kSpareEnclHotTransit spare misses it because that is "
                                  "ANDed with acrossCall, which is empty in a calls-free fn"
                                : "");
                    }
                    markSpilled(vr, "transit dropped at a loop header");
                    if (cfgDebugActive()) droppedAt[vr] = B;
                    // Record WHICH region dropped it, so the border restore
                    // below can give it back a register on the way out.
                    regionDropped[B->id].insert(vr);
                    return;
                } else if (kColdUseDrop && transitDropOK && usedHere.count(vr) &&
                           acrossCallGpr.count(vr) &&
                           usedOnlyInColdBlocks(vr, B->loop) &&
                           !hotInEnclosingLoop(vr, B->loop) &&
                           (!coldTrace ||
                            (fprintf(stderr, "[COLD-FREQ] %s: subclass-C drop v%u "
                                             "at block %s\n",
                                     cfg.function ? cfg.function->name.c_str() : "?",
                                     vr.num(),
                                     blockId(B).c_str()),
                             true))) {
                    // Cold use in the loop: `vr` IS used in this loop but
                    // ONLY in cold (non-latch-dominating) in-body blocks. Keeping it
                    // resident forces connect to reload it at the back-edge --
                    // dead, because the cold consumer reloads it fresh. Drop it ->
                    // reload-at-(cold-)use, killing the dead latch reload. Same safe
                    // (pressure-relieving) direction as transit-drop above, relaxing
                    // its `!usedHere` guard to "used only cold".
                    //
                    // Gated on acrossCallGpr(vr) for the SAME reason the
                    // spare-encl-hot guard is: the drop perturbs the connect/phi
                    // materialization, and on a calls-free total-k over-pressure
                    // loop (peakGCallee=0) that mis-merges a phi (PHORM_VERIFY). The
                    // case this exists for is an across-call value (an accumulator
                    // read only on a cold path); gating to acrossCallGpr fires there.
                    // hotInEnclosingLoop excluded: the spare-encl-hot guard keeps those
                    // resident.
                    CFG_DEBUG_PRINT("BeladySpill",
                        "  cold-use-drop v%d at %s (used only on cold in-body blocks)\n",
                        static_cast<int>(vr.num()), blockId(B).c_str());
                    markSpilled(vr, "cold-use drop at a loop header");
                    return;
                } else if (costRegionDrop.count(vr)) {
                    // THE REGION DECISION.
                    // The two branches above are boolean approximations of one
                    // comparison -- "no references in this loop" and "references
                    // only in cold blocks" are both just ways of saying the
                    // value's memory cost INSIDE this region is small. gcc makes
                    // the comparison itself, once per (value, region), so one
                    // pseudo can be a register in one region and memory in the
                    // regions nested in it.
                    //
                    // Holding the register across this loop costs the border
                    // moves (a load in, a store out, once per ENTRY);
                    // memory-residency inside it costs the region's references,
                    // net of the ones that fold into a memory operand. Cheaper
                    // in memory -> give the seat up for the duration of the
                    // loop, exactly as the transit-drop does.
                    CFG_DEBUG_PRINT("BeladySpill",
                        "  cost-region-drop v%d at %s "
                        "(memInLoop=%.3g + border=%.3g, cheapest %d short)\n",
                        static_cast<int>(vr.num()), blockId(B).c_str(),
                        costMemInLoop(vr, B->id), loopBorderCost.count(B->id)
                            ? loopBorderCost[B->id] : 0.0, regionExcess);
                    markSpilled(vr, "cost-model region drop");
                    // NOT notified to mem-pin's promote-on-evict: the values
                    // dropped here are transit values, not members of an
                    // accumulator class, so the notification would find nothing
                    // to promote. The interference with mem-pin-vars is real
                    // but indirect -- relieving pressure here means the MAIN
                    // eviction path fires less, so it promotes fewer accumulator
                    // classes, and their in-place memory-destination updates
                    // revert to register residency plus copies around the
                    // loop-carried phi. That cannot be fixed from this site.
                    regionDropped[B->id].insert(vr);
                    return;
                } else {
                    // [BH-4.2.2] OPEN GAP: Braun-Hack
                    // draws loop-header keep-resident candidates from `liveIn` (def
                    // dominates the loop). `hotInEnclosingLoop` tests only the
                    // "used in an enclosing loop" half and omits the live-in/def-
                    // dominance requirement -> a miscompile. Fix
                    // = guard on def-dominates-loop-header + BH-R11 loop-entry
                    // materialize.
                    // A transit value that NO entering edge holds would be READMITTED
                    // here: connect reloads it on every entry (BH-4.3.1) for a loop
                    // that never reads it. Its next use lies past the loop, reached at
                    // most once per exit, and a loop never exits more often than it is
                    // entered -- so the reload belongs at that use (readmitted, an
                    // inner loop's entry reload can run thousands of times per use).
                    // Only an already memory-resident value can meet
                    // this, so nothing new is routed through memory; a header phi
                    // result is defined here and never in a predecessor, so it is not.
                    if (notHeldOnEntry(h, B, vr)) {
                        CFG_DEBUG_PRINT("BeladySpill",
                            "  transit-not-readmitted v%d at %s (no entering edge holds it)\n",
                            static_cast<int>(vr.num()), blockId(B).c_str());
                        markSpilled(vr, "transit not readmitted at a loop header");
                        return;
                    }
                    if (kSpareEnclHotTransit && !usedHere.count(vr) &&
                        transitDropOK && hotInEnclosingLoop(vr, B->loop)) {
                        CFG_DEBUG_PRINT("BeladySpill",
                            "  spare-encl-hot v%d at %s (hot in enclosing loop)\n",
                            static_cast<int>(vr.num()), blockId(B).c_str());
                    }
                    // Live across the loop (USED in it, spare-encl-hot transit,
                    // keep-invariant-transit, or transitDropOK false). Keep
                    // resident at the header; trimToK evicts by farthest-next-use
                    // ONLY if loop-body pressure exceeds k -- pure Belady. Spilling
                    // a value merely live-through (not used in) the loop
                    // unconditionally, even at zero pressure, would needlessly
                    // route a loop-carried value through memory and drag it into
                    // the spilled-phi lowering / parallel-branch W reconciliation
                    // path, where a no-op diamond edge in a sibling branch can
                    // read a stale colour. For a NON-remat transit value the
                    // register candidate is the right call; trimToK decides
                    // residency under real pressure.
                    s.pickWref(classifyVreg(vr, fn)).insert(vr);
                }
}

// A join's entry set: what every visited predecessor holds, then (initUsual) what some do.
void BeladyRun::joinEntrySet(BlockSweep& s) {
            auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
            // A pure phi operand is connect's per edge, as at a header (purePhiOperandsOf):
            // not adopted into the join's resident set, not marked spilled here.
            const VRegSet purePhiOperands = purePhiOperandsOf(B);
            // Ordinary join: intersection of visited predecessors' Wexit.
            bool first = true;
            for (CFGBlock* P : B->predecessors) {
                if (!P || !P->reachable || !visited[P->id]) continue;
                if (first) {
                    Wg = Wexit[P->id].gpr; Wx = Wexit[P->id].xmm; Wm = Wexit[P->id].mask;
                    first = false;
                } else {
                    VRegSet ig, ix, im;
                    for (VReg v : Wg) if (Wexit[P->id].gpr.count(v)) ig.insert(v);
                    for (VReg v : Wx) if (Wexit[P->id].xmm.count(v)) ix.insert(v);
                    for (VReg v : Wm) if (Wexit[P->id].mask.count(v)) im.insert(v);
                    Wg = std::move(ig); Wx = std::move(ix); Wm = std::move(im);
                }
            }
            if (first) addLiveInByClass(s);  // all preds unvisited (irreducible)
            // [BH-4.2.1] initUsual's second half: after the values every predecessor
            // holds, the ones only SOME hold, nearest next use first, up to k; connect
            // reloads them on the edges that dropped them. With the intersection alone
            // a join adopts any one predecessor's drop, so the reload lands on the join
            // and runs on the paths that still held the value (e.g. a rarely-taken path's
            // drop paid on every iteration of the common one). Restoring on the dropping
            // edge never costs
            // more: an edge runs at most as often as the block it enters.
            static const bool initUsual = kJoinInitUsual.asBool();
            if (initUsual && !first) {
                ensureNud();
                VRegList someG, someX, someM;
                auto collectSome = [&](VReg vr) {
                    if (!x64::isVirtualReg(vr) || Wg.count(vr) || Wx.count(vr) || Wm.count(vr)) return;
                    if (purePhiOperands.count(vr)) return;
                    for (CFGBlock* P : B->predecessors) {
                        if (!P || !P->reachable || !visited[P->id]) continue;
                        if (Wexit[P->id].gpr.count(vr)) { someG.push_back(vr); return; }
                        if (Wexit[P->id].xmm.count(vr)) { someX.push_back(vr); return; }
                        if (Wexit[P->id].mask.count(vr)) { someM.push_back(vr); return; }
                    }
                };
                forEachLiveVReg(*liveness, regional, B, 0, collectSome);
                // The other choice is a reload at the next USE, not at the join, so a value is
                // kept only where the edges holding it run MORE often than the edges dropping it,
                // which then pay the reload (join-usual-held-by-hot); at a tie the drops cost what
                // that reload would, and the kept value holds a register for nothing (e.g. a
                // constant recomputed on a loop's main edge every iteration because a cold arm
                // beside it, its one reader, held it).
                static const bool heldByHot = kJoinUsualHeldByHot.asBool();
                auto heldMostly = [&](VReg v, RegClass c) {
                    if (!heldByHot) return true;
                    uint64_t held = 0, dropped = 0;
                    size_t heldEdges = 0, droppedEdges = 0;
                    for (CFGBlock* P : B->predecessors) {
                        if (!P || !P->reachable || !visited[P->id]) continue;
                        const bool holds = Wexit[P->id].has(c, v);
                        (holds ? held : dropped) += BlockFrequencyAnalysis::edgeFreq(P, B);
                        ++(holds ? heldEdges : droppedEdges);
                    }
                    CFG_DEBUG_PRINT("BeladySpill", "  join %s v%d: holders run %llu, droppers %llu\n",
                                    blockId(B).c_str(), static_cast<int>(v.num()), (unsigned long long)held,
                                    (unsigned long long)dropped);
                    return BlockFrequencyAnalysis::runsMoreOften(held, heldEdges, dropped, droppedEdges);
                };
                // B's own phis take seats at its head: a value kept here beyond what is left
                // would be evicted at once to seat them, after connect had already restored
                // it on every edge that dropped it -- beside the phi's input there, one more
                // than the registers.
                auto phiSeats = [&](RegClass c) {
                    uint32_t n = 0;
                    for (const Instruction& in : B->irBlock->instructions) {
                        if (in.op != OpRegistry::PHI) break;
                        if (x64::isVirtualReg(in.rd) && classifyVreg(in.rd, fn) == c) ++n;
                    }
                    return n;
                };
                auto fill = [&](VRegList& cand, VRegSet& W, RegClass c) {
                    std::sort(cand.begin(), cand.end(), [&](VReg a, VReg b) {
                        return nud.nextUseIn(B, a) < nud.nextUseIn(B, b);
                    });
                    const uint32_t phis = phiSeats(c);
                    const uint32_t k = pickK(c) > phis ? pickK(c) - phis : 0;
                    for (VReg v : cand) {
                        if (seatsWith(W, v, B) > k) continue;   // full, unless it copies a kept value
                        if (nud.nextUseIn(B, v) >= NextUseDistanceAnalysis::INF) continue;
                        if (!heldMostly(v, c)) {
                            CFG_DEBUG_PRINT("BeladySpill", "  join %s leaves v%d (its holders run less than its droppers)\n",
                                            blockId(B).c_str(), static_cast<int>(v.num()));
                            continue;
                        }
                        W.insert(v);
                        CFG_DEBUG_PRINT("BeladySpill", "  join %s keeps v%d (held by some preds)\n",
                                        blockId(B).c_str(), static_cast<int>(v.num()));
                    }
                };
                fill(someG, Wg, RegClass::GPR);
                fill(someX, Wx, RegClass::XMM);
                fill(someM, Wm, RegClass::MASK);
            }
            if (cfgDebugActive()) {
                auto list = [](const VRegSet& w) {
                    std::vector<VReg> v(w.begin(), w.end());
                    std::sort(v.begin(), v.end());
                    std::string s;
                    for (VReg r : v) s += " v" + std::to_string(r.num());
                    return s;
                };
                CFG_DEBUG_PRINT("BeladySpill", "  join %s gpr set (%u seats):%s\n", blockId(B).c_str(),
                                seatsOf(Wg, B), list(Wg).c_str());
                for (CFGBlock* P : B->predecessors)
                    if (P && P->reachable && visited[P->id])
                        CFG_DEBUG_PRINT("BeladySpill", "    exit of %s (%u seats):%s\n", blockId(P).c_str(),
                                        seatsOf(Wexit[P->id].gpr, P), list(Wexit[P->id].gpr).c_str());
            }
            // Live-in values that no surviving-intersection kept resident
            // need a store (some pred had them, some didn't, or none did).
            auto joinHandle = [&](VReg vr) {
                if (!x64::isVirtualReg(vr) || purePhiOperands.count(vr)) return;
                if (!Wg.count(vr) && !Wx.count(vr) && !Wm.count(vr)) {
                    if (cfgDebugActive()) {
                        std::string preds;
                        for (CFGBlock* P : B->predecessors) {
                            if (!P || !P->reachable) continue;
                            preds += " " + blockId(P) + (!visited[P->id] ? "=unvisited"
                                     : Wexit[P->id].has(classifyVreg(vr, fn), vr)
                                         ? "=held" : "=dropped");
                        }
                        CFG_DEBUG_PRINT("BeladySpill", "  join %s drops v%d; preds:%s\n",
                                        blockId(B).c_str(), static_cast<int>(vr.num()), preds.c_str());
                    }
                    markSpilled(vr, "live into a join that no predecessor's exit set kept");
                }
            };
            forEachLiveVReg(*liveness, regional, B, 0, joinHandle);
}

// The entry set settled: the region border restores re-admitted, trimmed to k, published as
// Wentry (and, at a header, as the loop's pinned set), and the restores built.
void BeladyRun::settleEntrySet(BlockSweep& s) {
        auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
        const bool isHeader = loopHeaderedBy(B);
        // ---- REGION BORDER RESTORE (kRegionRestore) -----------------------
        //
        // The symmetric partner of the loop-header transit-drop above, in the
        // SAME walk: a header entry MAY DROP a transit value from W; a loop-exit
        // entry RE-ADMITS exactly what that loop dropped. Then every successor
        // sees a Wexit the walk produced, rather than a retrofit (doing this as
        // a post-pass measures WORSE).
        //
        // Without it a drop leaks past its region: the value stays spilled for
        // the rest of the function, so every ENCLOSING loop's back edge fetches
        // it again -- the same slot reloaded once per nest level.
        //
        // Only this loop's OWN drops are re-admitted, not everything spilled:
        // re-admitting more would fight the pressure that caused the drop and
        // recreate the keep-invariant-transit win/loss split. Remat values are
        // excluded for free -- they never enter `regionDropped` because the
        // remat branch returns before markSpilled, and they have no slot to
        // reload from.
        //
        // Added BEFORE trimToK on purpose: a restored value competes for a
        // register like any other, and if this exit block is genuinely over
        // budget trimToK evicts it again and no reload is emitted.
        // (isLiveAt is defined at function scope, before the call-split approval.)

        VRegList regionRestored;
        if (kRegionRestore) {
            auto eit = exitOfLoops.find(B->id);
            if (eit != exitOfLoops.end()) {
                for (LoopInfo* L : eit->second) {
                    auto dropIt = regionDropped.find(L->header->id);
                    if (dropIt == regionDropped.end()) continue;
                    for (VReg v : dropIt->second) {
                        if (!isLiveAt(B, 0, v)) continue;      // dead here: nothing to restore
                        VRegSet& w = s.pickWref(classifyVreg(v, fn));
                        if (w.count(v)) continue;              // already resident
                        w.insert(v);
                        regionRestored.push_back(v);
                    }
                }
            }
        }

        trimToK(RegClass::GPR, Wg, B);
        trimToK(RegClass::XMM, Wx, B);
        trimToK(RegClass::MASK, Wm, B);
        Wentry[B->id] = {Wg, Wx, Wm};

        // Loop-stable residency (kLoopStableResidency): publish the set this
        // header chose, so the body cannot evict it out from under the latch.
        //
        // Without this the header's decision is advisory: the in-body MIN sweep
        // re-decides at every overflow, the latch's Wexit drifts away from
        // Wentry(header), and `connect` reconciles the difference on the BACK
        // EDGE -- i.e. every iteration. (The step-2 overview's "there is nothing
        // to reconcile" holds only with this: measured, a small Wentry(header)
        // against a busy body pays back-edge reloads.)
        // Conservatism alone does not make the two sets agree, because Wentry is
        // chosen (usedInLoop n liveIn, trimmed to k) INDEPENDENTLY of what the
        // latch can deliver. Holding the set is what makes them agree.
        if (kLoopStableResidency && isHeader && B->loop) {
            loopPinned[B->loop] = {Wg, Wx, Wm};
        }

        // The CALLEE-SAVED SUB-BUDGET, not just the total. Total-vs-k is the
        // budget that rarely binds; the sub-budget is the one that decides
        // colourability for across-call values, and a block can sit comfortably
        // under k while being over it -- which is exactly how a colour failure
        // arrives with W looking healthy. Reporting only the total hides that.
        uint32_t wgCallee = 0, wxCallee = 0;
        for (VReg v : Wg) if (calleeOf(RegClass::GPR).bound.count(v)) ++wgCallee;
        for (VReg v : Wx) if (calleeOf(RegClass::XMM).bound.count(v)) ++wxCallee;
        const uint32_t gSeats = calleeOf(RegClass::GPR).seats, xSeats = calleeOf(RegClass::XMM).seats;
        CFG_DEBUG_PRINT("BeladySpill",
            "Block %s%s: Wentry gpr=%zu/k=%u (acrossCall %u/budget %u)%s xmm=%zu/k=%u "
            "(acrossCall %u/budget %u)%s\n",
            blockId(B).c_str(), isHeader ? " [loop-header]" : "",
            Wg.size(), k_gpr_, wgCallee, gSeats, wgCallee > gSeats ? "  OVER SUB-BUDGET" : "",
            Wx.size(), k_xmm_, wxCallee, xSeats, wxCallee > xSeats ? "  OVER SUB-BUDGET" : "");

        // ---- MIN sweep over the block's instructions ----
        out.reserve(B->irBlock->instructions.size() + 8);

        // Materialise the border restores decided above, for the values that
        // SURVIVED trimToK -- one reload on entry to the exit block, which is
        // where the enclosing region needs the value back in a register. Sound
        // without dedicated exits as long as the slot is current on BOTH paths
        // into this block: a store after the def is, since the def dominates the
        // loop and its guard; a store where the value is dropped needs the guard
        // edge stored too, which step 4b does or falls back to the def. The guard
        // path pays one redundant reload at the ENCLOSING frequency -- the trade
        // being bought is one restore per loop exit instead of one per enclosing
        // back edge per iteration.
        // AFTER THE LEADING PHIS, not at index 0. A loop-exit block merges the
        // loop edge with the guard's not-taken path, so it is exactly the shape
        // that HAS phis -- and a phi means "the value arriving on the incoming
        // edge", so anything executed ahead of it has already changed the
        // register state the phi is defined against; restores emitted at the
        // block head would run before the PHI and miscompute. Step 3's
        // store-after-def clears phis the same way. Built here, where trimToK has
        // just decided residency, and emitted by the sweep below at the post-phi
        // boundary.
        regionRestoreAt = cfgAfterPhis(*B->irBlock);
        for (VReg v : regionRestored) {
            RegClass c = classifyVreg(v, fn);
            if (!s.pickWref(c).count(v)) continue;  // trimmed away
            regionRestoreInstrs.push_back(Instr::reload(v, slotForVreg(v)));
            recordReload(c);
            markSpilled(v, "region-restored at a loop exit");   // a reload requires the store
            // The INSERTION INDEX and the phi count, not just "at head", so the
            // trace shows where the restore actually lands.
            CFG_DEBUG_PRINT("BeladySpill",
                "  region-restore v%d (cls=%s) into %s at idx %zu (past %zu leading phi(s))\n",
                static_cast<int>(v.num()), regClassName(c),
                blockId(B).c_str(), regionRestoreAt, regionRestoreAt);
        }
}

void BeladyRun::dropDead(BlockSweep& s, size_t pp) {
            auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
            VRegList rm;
            for (VReg v : Wg) if (!isLiveAt(B, pp, v)) rm.push_back(v);
            for (VReg v : rm) Wg.erase(v);
            rm.clear();
            for (VReg v : Wx) if (!isLiveAt(B, pp, v)) rm.push_back(v);
            for (VReg v : rm) Wx.erase(v);
            rm.clear();
            for (VReg v : Wm) if (!isLiveAt(B, pp, v)) rm.push_back(v);
            for (VReg v : rm) Wm.erase(v);
}

// Evict down to room for one more value of class `cls`. Eviction
// records `spilled` and drops from W; a victim still live is also
// listed in `evictedLive`, and the CALLER places its store, since only
// the caller knows where the register is given up. A victim that is
// dead after `pp` is simply dropped.
// `incoming` is the value about to be inserted, and it is what makes this
// "make room for ONE MORE" rather than "trim what is here". Every caller
// inserts immediately after.
void BeladyRun::ensureSpace(BlockSweep& s, RegClass cls, size_t pp, const VRegSet& excluded,
                            VReg incoming) {
            auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
            auto& W = s.pickWref(cls);
            uint32_t k = pickK(cls);
            // Also enforce the class's callee-saved sub-budget. See trimToK
            // for full rationale ; without this the total-k invariant lets
            // W settle with 8+ confined GPRs and the colourer aborts.
            const CalleeSeats& cs = calleeOf(cls);
            auto calleeInW = [&]() -> uint32_t {
                uint32_t n = 0;
                for (VReg v : W) if (cs.bound.count(v)) ++n;
                return n;
            };
            // `incoming` is seated among the k - f registers its operands allow, so
            // that many, not k, bound what may be resident beside it.
            auto forbidOver = [&]() -> bool {
                if (incoming == NO_REG) return false;
                auto it = operandForbidSeats.find(incoming);
                return it != operandForbidSeats.end() && seatsOf(W, B) + it->second >= k;
            };
            auto crossOver = [&]() -> bool {
                return incoming != NO_REG && !setFits(cls, W, incoming);
            };
            // Room for one more seat: `incoming`'s, none when it copies a resident value; with
            // no incoming value, one seat (the vreg count's `>= k`).
            auto totalOver = [&]() -> bool {
                if (!seatsByValue) return W.size() >= k;
                return incoming == NO_REG ? seatsOf(W, B) >= k : seatsWith(W, incoming, B) > k;
            };
            auto need = [&]() -> bool {
                if (totalOver()) return true;
                if (forbidOver()) return true;
                if (crossOver()) return true;
                // Sub-budget: keep at most the class's seats of its confined values
                // resident, each needing a callee-saved seat.
                //
                // RESERVE THE SEAT FOR `incoming`, as the total-k test above does
                // ("make room for one more", `>=`). Asking only whether the CURRENT
                // set is over would, with the budget exactly full, evict nothing and
                // let the insert that follows take the set to budget+1. The colourer
                // then cannot colour it: an across-call value is barred from the
                // callee's clobbers, so it has only (k - clobbers) == cs.seats
                // colours available, and a (seats+1)-clique has no assignment.
                //
                // trimToK uses `>`, and keeps it: that
                // one trims a set with no pending insert, where evicting at
                // count == budget would idle a callee-saved seat (the idle-CS
                // anomaly). The two tests differ because the questions differ.
                const uint32_t incomingSeat =
                    (incoming != NO_REG && cs.bound.count(incoming)) ? 1u : 0u;
                return calleeInW() + incomingSeat > cs.seats;
            };
            // Near the low bank's limit (D7: a value held below 16 has sixteen seats on a
            // 32-register file): what the set-fit saw, where a colour failure there is read.
            if (cls == RegClass::XMM && xmmBelow16 && incoming != NO_REG && !lostOf(incoming).empty() &&
                cfgDebugActive()) {
                size_t low = 0;
                std::string held;   // which: a colour failure's live list names its own
                for (VReg v : W) {
                    if (lostOf(v).empty()) continue;
                    ++low;
                    held += " v" + std::to_string(v.num());
                }
                if (low >= 14)
                    CFG_DEBUG_PRINT("BeladySpill", "  low bank at %s[%zu]: v%u in, %zu of %zu resident held below 16, "
                                    "seats %u, set fits %d:%s\n",
                                    blockId(B).c_str(), pp, static_cast<unsigned>(incoming.num()), low, W.size(),
                                    seatsOf(W, B), setFits(cls, W, incoming) ? 1 : 0, held.c_str());
            }
            while (need()) {
                ensureNud();  // about to consult next-use distances
                // Belady: evict the resident value with the farthest next
                // use, skipping the current instruction's operands and any
                // unspillable (parameter-like) value. When the driver is
                // the sub-budget constraint (not total k), evict the
                // farthest-use member of W ∩ acrossCallGpr specifically —
                // freeing a non-callee slot doesn't help the sub-budget.
                // The operand-forbid budget is met by evicting ANY resident value.
                // A set that does not fit the colours its members may hold is fixed only
                // by evicting a constrained member: with |W| < k, every subset short of
                // colours consists of constrained values alone.
                const bool totalDriving = totalOver();
                const bool forbidDriving = !totalDriving && forbidOver();
                const bool crossDriving = !totalDriving && !forbidDriving && crossOver();
                const bool subBudgetDriving = !totalDriving && !forbidDriving && !crossDriving;
                const char* driverName = forbidDriving    ? "operand-forbid"
                                       : crossDriving     ? "crossing-clobbers"
                                       : subBudgetDriving ? "callee-sub-budget" : "total-k";
                // Under the sub-budget path, prefer a cold-block-only victim
                // (kColdVictim) over raw farthest-next-use; tie-break by distance.
                // No "prefer a victim the loop never reads" tie-break: W holds
                // what Belady chose to keep resident, and it keeps values
                // precisely because the loop needs them, so a not-used-in-loop
                // candidate has usually been dropped long before an eviction
                // fires (measured: every resident candidate is [in-loop]). The
                // frequency problem (raw next-use distance carries no
                // execution-count term) needs a different lever.
                VReg victim = NO_REG; uint32_t bestDist = 0; bool bestCold = false;
                double bestWeight = 0.0; bool bestPinned = true; bool bestRemat = false;
                // A REMATERIALIZABLE value is the cheaper victim (belady-remat-victim): its uses
                // recompute it -- a constant's a pool load, often folded into the use as a memory
                // operand -- with no store, where a computed value costs a store and a reload per
                // use. LLVM weights rematerializable intervals down for the same reason.
                static const bool rematVictim = kBeladyRematVictim.asBool();
                // A copy whose value another member holds frees no seat leaving alone: under the
                // seat count, passed over while any member that frees one is a candidate.
                bool seatFreeing = false;
                if (totalDriving && seatsByValue)
                    for (VReg v : W)
                        if (!excluded.count(v) && !unspillable.count(v) && !sharesSeat(W, v, B)) { seatFreeing = true; break; }
                for (VReg v : W) {
                    if (excluded.count(v) || unspillable.count(v)) continue;
                    if (seatFreeing && sharesSeat(W, v, B)) {
                        if (cfgDebugActive())
                            CFG_DEBUG_PRINT("BeladySpill", "    seat: v%d shares its value's seat -- not a victim\n", static_cast<int>(v.num()));
                        continue;
                    }
                    // Loop-stable residency: a value the enclosing loop's header
                    // chose to keep is a LAST-RESORT victim, not an excluded one.
                    // Excluding it outright could leave the scan with no victim
                    // at all (every resident value pinned) and `while (need())`
                    // would not terminate, so this is a preference tier above
                    // coldness rather than a filter.
                    const bool pinned = loopPinnedHas(B, cls, v);
                    if (subBudgetDriving && !cs.bound.count(v)) continue;
                    if (crossDriving && lostOf(v).empty()) continue;
                    uint32_t d = nud.nextUse(B, pp, v);
                    bool cold = subBudgetDriving && kColdVictim &&
                                usedOnlyInColdBlocks(v, B->loop);
                    auto rwIt = refWeight.find(v);
                    double w = rwIt == refWeight.end() ? 0.0 : rwIt->second;
                    // refWeight counts every reference in the FUNCTION, but this
                    // is a LOCAL sweep: a value with no next use is dead from
                    // here and is the free victim, yet its historical refs still
                    // score high. LLVM never meets this because it ranks whole
                    // live INTERVALS for spilling; ranking at a program point
                    // needs REMAINING refs. Zero the weight when the value is
                    // dead so it stays the first choice.
                    if (d >= NextUseDistanceAnalysis::INF) w = 0.0;
                    // A dead value costs less still (it is dropped), so it ranks with these and its
                    // zero weight puts it first among them (ranked below, a live pool constant would
                    // be evicted in place of a dead value). Only a ONE-instruction recompute is
                    // cheaper: a longer chain (e.g. a `mov ; vmovq ; vbroadcastss` splat) costs more
                    // per use than the reload.
                    // So for a vector set that does not fit its values held below 16 (D7): sixteen
                    // pool constants resident beside one computed value must lose a constant.
                    const bool rematDriving = totalDriving || (crossDriving && cls == RegClass::XMM);
                    const bool remat = rematVictim && rematDriving &&
                                       (rematCheap(v) || d >= NextUseDistanceAnalysis::INF);
                    // The recompute is a DISCOUNT on the eviction's cost, not a tier above
                    // distance: one instruction at the use against a store and a reload, so a
                    // remat value's distance counts double (its weight half, as LLVM halves a
                    // rematerializable interval's). Ranked first outright, a constant needed a few
                    // instructions on would be evicted, and the register its recompute takes there
                    // can cost a reload on a hot address chain.
                    auto effDist = [](uint32_t dist, bool rm) { return uint64_t(dist) * (rm ? 2u : 1u); };
                    const double effW = remat ? w * 0.5 : w;
                    const double bestEffW = bestRemat ? bestWeight * 0.5 : bestWeight;
                    bool better;
                    if (pinned != bestPinned) {
                        better = !pinned;          // evict the unpinned one first
                    } else if (cold != bestCold) {
                        better = cold;
                    } else if (kFreqVictim) {
                        // Spill the LOWEST frequency-weighted reference count,
                        // as LLVM and GCC rank spill victims. Distance breaks exact
                        // ties, so Belady-MIN still separates equally-hot values.
                        better = (effW < bestEffW) || (effW == bestEffW && d > bestDist);
                    } else {
                        better = effDist(d, remat) > effDist(bestDist, bestRemat);
                    }
                    if (victim == NO_REG || better) {
                        bestDist = d; victim = v; bestCold = cold; bestWeight = w;
                        bestPinned = pinned; bestRemat = remat;
                    }
                }
                // Did the region decision get OVERRIDDEN? A pinned value is a
                // last-resort victim, so evicting one means pressure exceeded
                // what the region budget assumed. This is the signal that
                // separates "the cost ranking chose the wrong values" from "the
                // right values were chosen and the sweep spilled them anyway" --
                // the kept COUNT cannot tell those apart, and they need opposite
                // fixes.
                if (victim != NO_REG && bestPinned &&
                    !spillTraceName().empty() && fn &&
                    std::string(fn->name.c_str()).find(spillTraceName()) != std::string::npos) {
                    std::fprintf(stderr,
                        "[SPILL-EVICT-PINNED] %s: v%d evicted in %s at pp=%zu "
                        "(|W|=%zu k=%u driver=%s)\n",
                        fn->name.c_str(), static_cast<int>(victim.num()), blockId(B).c_str(),
                        pp, W.size(), k, driverName);
                }
                if (cfgDebugActive())
                    traceEvictScan(B, W, pp, k, driverName, excluded, cs.bound, subBudgetDriving,
                                   crossDriving, victim);
                if (victim == NO_REG) break;
                size_t bn = B->irBlock->instructions.size();
                bool stillLive = isLiveAt(B, pp < bn ? pp : bn, victim);
                if (stillLive) {
                    CFG_DEBUG_PRINT("BeladySpill", "  evict v%d at %s[%zu] next use %u\n",
                                    static_cast<int>(victim.num()), blockId(B).c_str(), pp,
                                    nud.nextUse(B, pp, victim));
                    markSpilled(victim, "evicted (farthest next use) while still live");
                    promoteOnEvict(victim);
                    if (storeAtDrop && spilled.count(victim)) evictedLive.push_back(victim);
                }
                W.erase(victim);
                // THE VICTIM'S NEXT-USE DISTANCE, which is the quantity the default rule
                // actually ranks by: it says WHY the value beat the alternatives, not only
                // WHICH was evicted. `|W|`/`k` come along because an eviction only means
                // something against the pressure that forced it.
                CFG_DEBUG_PRINT("BeladySpill",
                    "  evict v%d (cls=%s) in %s at pp=%zu dist=%u |W|=%zu k=%u%s%s\n",
                    static_cast<int>(victim.num()), regClassName(cls),
                    blockId(B).c_str(), pp, bestDist, W.size(), k,
                    stillLive ? " -> spilled" : " (dead, dropped)",
                    (subBudgetDriving && bestCold) ? " [cold-victim]" : "");
            }
}

// The scan in ensureSpace keeps only the winner, so an `evict vN` line on
// its own says WHERE a value was spilled but never WHY: a
// parameter that lost to a short-lived temp and a parameter that
// genuinely had the farthest next use produce identical output.
// Dump the candidate set with its distances, the skip reason for
// each non-candidate, and which of the two constraints was
// driving. PHORM_NUD_TRACE does NOT cover this -- it reports the
// next-use STORAGE representation, not the per-decision values.
// [in-loop] / [out-of-loop] reads the uses of B's loop (see the note above the scan).
void BeladyRun::traceEvictScan(CFGBlock* B, const VRegSet& W, size_t pp, uint32_t k,
                               const char* driverName, const VRegSet& excluded,
                               const VRegSet& confined, bool subBudgetDriving, bool crossDriving,
                               VReg victim) {
    const VRegSet* loopUses = nullptr;
    if (B->loop && B->loop->header) {
        auto luIt = usedInLoopByHeader.find(B->loop->header->id);
        if (luIt != usedInLoopByHeader.end()) loopUses = &luIt->second;
    }
    CFG_DEBUG_PRINT("BeladySpill",
        "  evict-scan in %s(d=%zu) at pp=%zu: |W|=%zu seats=%u k=%u driver=%s\n",
        blockId(B).c_str(),
        LoopAnalysis::loopDepth(B), pp, W.size(), seatsOf(W, B), k,
        driverName);
    for (VReg v : W) {
        const char* skip = nullptr;
        if (excluded.count(v))         skip = "operand-of-this-instr";
        else if (unspillable.count(v)) skip = "unspillable";
        else if (subBudgetDriving && !confined.count(v))
                                       skip = "not-across-call";
        else if (crossDriving && lostOf(v).empty())
                                       skip = "unconstrained";
        if (skip) {
            CFG_DEBUG_PRINT("BeladySpill",
                "    cand v%d: SKIP (%s)\n", static_cast<int>(v.num()), skip);
            continue;
        }
        // [carried] = live at the loop header, i.e. the value
        // survives the back edge and is wanted again on the
        // NEXT iteration. This is the distinction raw
        // next-use distance destroys: measured from late in
        // the body, a carried value's next use WRAPS the back
        // edge and reads as maximal, so MIN evicts exactly the
        // value the next iteration needs first. Strictly
        // narrower than [in-loop], which tags every candidate
        // and cannot discriminate.
        bool carried = B->loop && B->loop->header &&
                       isLiveAt(B->loop->header, 0, v);
        auto rwT = refWeight.find(v);
        // A one-line profile of every resident at the eviction:
        // what DEFINES it, how many times it is read, and
        // whether it could be recomputed instead of spilled --
        // e.g. an address value materialized by a LEA that
        // feeds only memory operands is a shape to fold away,
        // and a rematerializable value one to recompute rather
        // than keep resident at all.
        // defRender, NOT defOf: defOf's pointers go stale when the
        // sweep's rewrites are written back. See the note at
        // defRender's construction.
        auto dIt = defRender.find(v);
        std::string defStr = dIt == defRender.end()
                           ? std::string("param/phi")
                           : dIt->second;
        auto ucIt = debugUseCount.find(v);
        const size_t nUses = ucIt == debugUseCount.end() ? 0 : ucIt->second;
        CFG_DEBUG_PRINT("BeladySpill",
            "    cand v%d: nextUse=%u w=%.3g uses=%zu def={%s}%s%s%s%s%s\n",
            static_cast<int>(v.num()), nud.nextUse(B, pp, v),
            rwT == refWeight.end() ? 0.0 : rwT->second,
            nUses, defStr.c_str(),
            rematChains.count(v) ? " [remat]" : "",
            (subBudgetDriving && kColdVictim &&
             usedOnlyInColdBlocks(v, B->loop)) ? " [cold]" : "",
            loopUses ? (loopUses->count(v) ? " [in-loop]"
                                           : " [out-of-loop]") : "",
            carried ? " [carried]" : " [not-carried]",
            v == victim ? "   <-- VICTIM" : "");
    }
}

// The stores for `evictedLive`, at `at` in `out`: in front of whatever needed the
// seat, where each victim still holds its register. Step 4b keeps them or moves
// the value's store back to its def.
void BeladyRun::storeEvicted(BlockSweep& s, size_t at, size_t pp) {
            auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
            for (VReg v : evictedLive) {
                out.insert(out.begin() + static_cast<ptrdiff_t>(at++), slotStoreOf(v));
                CFG_DEBUG_PRINT("BeladySpill", "  store-at-drop v%d in %s at pp=%zu\n",
                                static_cast<int>(v.num()), blockId(B).c_str(), pp);
            }
            evictedLive.clear();
}

// `pp` is SIZE_MAX at the block's entry and exit.
void BeladyRun::recordPressure(BlockSweep& s, size_t pp) {
            auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
            noteMaxG(B, Wg.size());
            // The colourer's demand is the SEATS (belady-seats: copies of one value share one).
            const uint32_t seatsG = seatsOf(Wg, B), seatsX = seatsOf(Wx, B);
            if (seatsG > maxPressureGpr_) maxPressureGpr_ = seatsG;
            if (seatsX > maxPressureXmm_) maxPressureXmm_ = seatsX;
            // Held against seats: far apart, the sweep carries many copies of few values.
            CFG_PASS_COUNT("Belady::SweepHeld(1ms=1)", Wg.size() + Wx.size() + Wm.size());
            CFG_PASS_COUNT("Belady::SweepSeats(1ms=1)", seatsG + seatsX + Wm.size());
            // PHORM_PRESSURE_TRACE : print the live-set whenever GPR pressure
            // crosses 7 (Win64 caller-saved budget) -- every such point forces
            // a callee-saved color allocation, which costs one push/pop pair.
            // Localizes WHERE peak pressure spikes happen, for tuning.
            static const bool trace = kPressureTrace.asBool();
            if (trace && Wg.size() > 7) {
                tracePressurePoint(fn, B,
                                   pp == SIZE_MAX ? std::string("entry")
                                                  : std::to_string(pp),
                                   Wg.size(), -1, Wg);
                // The seats the sweep charges, when fewer than the values: each value counted
                // in another's seat (a copy of it, belady-seats). The colourer and the
                // post-spill pressure count values, so a fold the colourer cannot honour is
                // where the two disagree.
                if (seatsG != Wg.size()) {
                    std::string sh = "[PRESSURE]   seats=" + std::to_string(seatsG) + " shared:";
                    for (VReg v : Wg) {
                        const VReg key = seatKey(v, B);
                        if (key != v) sh += " v" + std::to_string(static_cast<int>(v.num())) + "~v" +
                                            std::to_string(static_cast<int>(key.num()));
                    }
                    sh += "\n";
                    std::fputs(sh.c_str(), stderr);
                }
            }
}

// One instruction of the MIN sweep: the operands it reads seated, then its result.
void BeladyRun::sweepInstr(BlockSweep& s, size_t i) {
            auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
            const Instruction& instr = B->irBlock->instructions[i];
            // Region-restore reloads land HERE -- past the leading phis and
            // before the first real instruction -- rather than at index 0.
            if (i == regionRestoreAt && !regionRestoreInstrs.empty()) {
                for (Instruction& r : regionRestoreInstrs) out.push_back(std::move(r));
                regionRestoreInstrs.clear();
            }
            dropDead(s, i);
            recordPressure(s, i);

            if (instr.op == OpRegistry::PHI) {
                VReg def = InstrAccess::getDef(instr);
                if (x64::isVirtualReg(def)) {
                    RegClass c = classifyVreg(def, fn);
                    if (const char* why = forcedWhy(def)) {
                        CFG_DEBUG_PRINT("BeladySpill", "  phi v%d at %s forced to memory: %s\n",
                                        static_cast<int>(def.num()), blockId(B).c_str(), why);
                        markSpilled(def, why);  // STORE-after-phi,
                                           // never made resident
                    } else {
                        // Unconditional ensureSpace : it internally checks
                        // both total-k and callee-saved sub-budget and
                        // returns immediately if neither is over. Dropping
                        // the pre-check saves a mispredicted branch on the
                        // common no-op path AND ensures the sub-budget
                        // triggers even when W is under k total.
                        ensureSpace(s, c, i, /*excluded=*/{}, /*incoming=*/def);
                        // Placing a phi gives the register up on the incoming edges,
                        // not at a point in this block: step 3b stores on those edges.
                        for (VReg v : evictedLive) droppedPlacingPhis[v].insert(B->id);
                        evictedLive.clear();
                        s.pickWref(c).insert(def);
                        noteMaxG(B, Wg.size());
                    }
                }
                out.push_back(instr);
                return;
            }

            seatUses(s, i);
            enforceSiteSeats(s, i);
            // Where the instruction lands: a value evicted to seat its RESULT is stored in
            // front of it, since storing after would hold it across the def at k+1.
            const size_t instrAt = out.size();
            out.push_back(instr);
            // The result first: a value evicted to seat it has left W, so the recomputes
            // after a call skip it. Recomputed first, it could be evicted after its
            // recompute had seated it again, a register W no longer counts.
            splitAroundCall(s, i);
            seatDef(s, i, instrAt);
}

// The values `instrs[i]` reads, each brought into a register: already resident, recomputed
// (from live inputs, or from its constant chain), or reloaded.
void BeladyRun::seatUses(BlockSweep& s, size_t i) {
            auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
            const auto& instrs = B->irBlock->instructions;
            const Instruction& instr = instrs[i];
            VRegList uses;
            InstrAccess::getUses(instr, uses);
            VRegSet usedThisInstr;
            VRegList forcedHere;   // reloaded for this instruction alone (below)
            for (VReg u : uses) {
                if (!x64::isVirtualReg(u)) continue;
                usedThisInstr.insert(u);
                RegClass c = classifyVreg(u, fn);
                if (s.pickWref(c).count(u)) continue;
                ensureSpace(s, c, i, usedThisInstr, /*incoming=*/u);
                storeEvicted(s, out.size(), i);
                auto rcIt = rematChains.find(u);
                // GCC lra-remat: recompute from inputs still RESIDENT here (checked
                // after ensureSpace, which may just have evicted one), so no live
                // range grows; a flag-writing op only where EFLAGS are dead before i.
                bool liveRemat = false;
                Instruction liveRematInstr;
                if (rcIt == rematChains.end() && c == RegClass::GPR) {
                    auto lr = liveRematDef.find(u);
                    if (lr != liveRematDef.end()) {
                        // Each input bound to a name of it resident here.
                        const bool resident = bindRematInputs(
                            lr->second, [&](VReg x) { return Wg.count(x) > 0; }, liveRematInstr);
                        // EFLAGS dead before i: a reader-free scan must reach an op that
                        // writes EVERY flag. A partial writer (inc/dec keep CF) does not
                        // end the scan -- `cmp; inc; jb` still reads the cmp's CF.
                        auto flagsDeadBefore = [&](size_t at) {
                            for (size_t j = at; j < instrs.size(); ++j) {
                                if (InstrAccess::readsFlag(instrs[j], *fn, rflag::ALL)) return false;
                                if (writesAllFlags(instrs[j])) return true;
                            }
                            return false;   // block end: may be live across the edge
                        };
                        // Flags live: an add/sub-immediate or inc/dec still recomputes, as a lea.
                        const bool flagsOk =
                            !InstrAccess::writesFlag(liveRematInstr, *fn, rflag::ALL) ||
                            flagsDeadBefore(i) || (resident && rematAsFlagFreeLea(liveRematInstr));
                        liveRemat = resident && flagsOk;
                    }
                }
                if (liveRemat) {
                    out.push_back(liveRematInstr);   // the def, rebound: it still writes u
                    ++numLiveRemats;
                    ++numRemats_;   // a remat: the allocator re-derives liveness only if one ran
                    CFG_DEBUG_PRINT("BeladySpill", "  remat-from-live v%d at pp=%zu: %s\n",
                                    static_cast<int>(u.num()), i, renderInstr(liveRematInstr).c_str());
                } else if (rcIt != rematChains.end()) {
                    // Rematerializable + evicted: RECOMPUTE u here (into u's
                    // own name) instead of reloading -- no slot, no store.
                    // Name-reuse mirrors RELOAD, so step 5's reconstruction splits
                    // the range at this recompute exactly as at a reload, and
                    // the instr's reads of u need no rewrite. markSpilled is
                    // a no-op for u (excluded), so step 3 emits no store.
                    emitRematCloneInto(rcIt->second, u, *rematMinter, out,
                                       verifyRecon ? &freshToOrig : nullptr);
                    ++numRemats_;
                    CFG_DEBUG_PRINT("BeladySpill", "  remat v%d (cls=%s) at pp=%zu\n",
                        static_cast<int>(u.num()), regClassName(c), i);
                } else {
                    // [BH-2.2] reload-at-use: a used
                    // value not in W is reloaded in front of the instruction.
                    out.push_back(Instr::reload(u, slotForVreg(u)));
                    recordReload(c);
                    // These are the in-body reloads that pair with a latch store
                    // to make the per-iteration round trip. Reporting whether the
                    // value was kept by the region decision distinguishes "the
                    // ranking chose wrong" from "it was never a candidate".
                    if (!spillTraceName().empty() && fn &&
                        std::string(fn->name.c_str()).find(spillTraceName()) != std::string::npos) {
                        const bool pinnedHere = loopPinnedHas(B, c, u);
                        std::fprintf(stderr,
                            "[SPILL-USE-RELOAD] %s: v%d in %s pp=%zu depth=%zu pinned=%d\n",
                            fn->name.c_str(), static_cast<int>(u.num()), blockId(B).c_str(),
                            i, LoopAnalysis::loopDepth(B), pinnedHere ? 1 : 0);
                    }
                }
                s.pickWref(c).insert(u);
                // reload: store must exist. remat: no-op. remat-from-live: this use
                // needs no slot (an eviction or edge reload elsewhere still marks it).
                if (!liveRemat) markSpilled(u, "reloaded at a use");
                if (isForced(u)) forcedHere.push_back(u);
                CFG_DEBUG_PRINT("BeladySpill", "  reload v%d (cls=%s) at pp=%zu\n",
                    static_cast<int>(u.num()), regClassName(c), i);
            }
            // A forced vreg is reloaded at this use and is dead immediately after -- never
            // carried in W, so every use re-reloads and it occupies a register only at its own
            // use points (minimal footprint; out of the clique). Out of W only once the
            // instruction's every use is seated: each holds its register AT the instruction, so
            // dropped at its own reload it went uncounted while the next use made room, and an
            // instruction reading two forced values went one over k (blas.sgemv framed: `add`
            // of two cost-model reloads, 15 GPRs live of 14).
            for (VReg u : forcedHere) s.pickWref(classifyVreg(u, fn)).erase(u);
}

// A site's seats, enforced at its program point (W here IS the register-resident set): of the
// values resident across it, at most its seats per class stay (seatsAtSite); the farthest-next-use
// rest are spilled here and reloaded at their next use after (Belady-MIN, as ensureSpace), so
// survivors and pins fit. A vector wider than an xmm keeps no register across an ABI call or a
// VZEROUPPER, unless it is recomputed right after (ymmRecomputeAfter). Run with the site's
// operands seated: a value it reads keeps its register for the read, and is ranked by its next
// use after the site.
//
// An `#asm` block pinning `reserved` registers of a file leaves k - reserved to what crosses
// it: a block pinning 7 GPRs leaves 7 of 14, and with more than 7 values crossing the colourer
// is infeasible though total pressure stays under 14. Marshal SOURCES die at their
// `COPY pin, src` (not live at i+1) and are excluded. A block reserving EVERY allocatable
// register leaves zero, and everything live across it is spilled (a parameter included, which
// has no def to spill after). A SysV call leaves the vector values none: without this rule each
// double held across one was saved before and restored after it by emitSpillAroundCall, at
// every call, where one store and a reload at its next use do. Exact, not block-granular:
// frameless -O2 (k=15, an asm budget of 8) almost always fits already and evicts nothing. GPRs
// at a call rarely: the whole-range sub-budget already keeps the class's crossers within the
// seats every call leaves.
void BeladyRun::enforceSiteSeats(BlockSweep& s, size_t i) {
            auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
            const Instruction& instr = B->irBlock->instructions[i];
            const SiteSeats ss = seatsAtSite(fn, B, instr, {k_gpr_, k_xmm_, k_mask_}, am);
            if (!ss.binds) return;
            const AsmBlockPayload* plp = fn ? fn->asmPayloadOf(instr) : nullptr;
            const char* why = plp ? "evicted for an #asm block's register budget"
                                  : "evicted at a call that leaves it no register";
            auto enforce = [&](VRegSet& W, uint32_t budget, const std::function<bool(VReg)>& held,
                               const char* file) -> uint32_t {
                auto crossing = [&](VReg v) { return held(v) && isLiveAt(B, i + 1, v); };
                auto count = [&]() -> uint32_t {
                    uint32_t n = 0;
                    for (VReg v : W) if (crossing(v)) ++n;
                    return n;
                };
                while (count() > budget) {
                    ensureNud();
                    VReg victim = NO_REG; uint32_t bestDist = 0;
                    for (VReg v : W) {
                        if (!crossing(v) || unspillable.count(v)) continue;
                        const uint32_t d = nud.nextUse(B, i + 1, v);
                        if (victim == NO_REG || d > bestDist) { bestDist = d; victim = v; }
                    }
                    if (victim == NO_REG) break;
                    markSpilled(victim, why);
                    if (storeAtDrop && spilled.count(victim)) {
                        evictedLive.push_back(victim);
                        storeEvicted(s, out.size(), i);
                    }
                    W.erase(victim);
                    CFG_DEBUG_PRINT("BeladySpill", "  site-evict %s v%d in %s pp=%zu next use %u (seats=%u) %s\n",
                                    file, static_cast<int>(victim.num()), blockId(B).c_str(), i, bestDist,
                                    budget, renderInstr(instr).c_str());
                }
                return count();
            };
            auto wide = [&](VReg v) { return ss.wideKeepsNone && widerThanXmm(fn->typeOf(v).bytes); };
            if (ss.wideKeepsNone)
                enforce(Wx, 0, [&](VReg v) { return wide(v) && !ymmRecomputeAfter(s, i, v); }, "wide");
            for (RegClass c : {RegClass::GPR, RegClass::XMM, RegClass::MASK}) {
                const uint32_t seats = ss.seats[classIndex(c)];
                if (seats >= pickK(c)) continue;
                const uint32_t kept = enforce(s.pickWref(c), seats, [&](VReg v) { return !wide(v); },
                                              regClassName(c));
                if (c == RegClass::GPR && plp) noteMaxG(B, kept + asmReserved(*plp, RegCls::Gpr));
            }
}

// The chain the sweep recomputes the 32-byte value `v` with right after the call at `i`, in
// place of holding it across: its constant chain, or a broadcast of a GPR still resident after
// the call. Null when it is held.
const InstrVec* BeladyRun::ymmRecomputeAfter(const BlockSweep& s, size_t i, VReg v) {
            const CFGBlock* B = s.B;
            const Instruction& instr = B->irBlock->instructions[i];
            if (!ymmSplittable || !InstrAccess::clobbersYmmUpperHalves(fn, instr)) return nullptr;
            if (!widerThanXmm(fn->typeOf(v).bytes) || !isLiveAt(B, i + 1, v)) return nullptr;
            if (auto c = rematChains.find(v); c != rematChains.end()) return &c->second;
            if (auto g = ymmFromGpr.find(v); g != ymmFromGpr.end()) {
                const VReg src = g->second.front().rs1;
                if (s.Wg.count(src) && isLiveAt(B, i + 1, src)) return &g->second;
            }
            return nullptr;
}

// The recomputes after a call, for values that would otherwise be held across it.
void BeladyRun::splitAroundCall(BlockSweep& s, size_t i) {
            auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
            const Instruction& instr = B->irBlock->instructions[i];
            // SPLIT AROUND A CALL, for values the approval above priced in: recompute v RIGHT
            // AFTER the call, so its own live range ends at the call and it needs no
            // callee-saved seat. Here, not at the next use: by then the input may be dead
            // (push's `len` dies at the element store, before `len + 1`'s last use). The
            // recompute is a second def of v, which SSA reconstruction renames like a remat.
            if (!splitApproved.empty() && InstrAccess::isFullClobberCall(instr.op)) {
                std::vector<Instruction> recompute;
                // Either file's values; a vector value's inputs may be GPRs (a conversion).
                for (const VRegSet* held : std::array<const VRegSet*, 2>{&Wg, &Wx})
                for (VReg v : *held) {
                    // A value the call itself reads (push's `len + 1` is _grow's argument)
                    // qualifies too: it is needed in a register AT the call, not after it.
                    if (!splitApproved.count(v) || !isLiveAt(B, i + 1, v) ||
                        !splittableAt(B, i, v))
                        continue;
                    // Bound to RESIDENT names, which can differ from the live names the
                    // approval bound -- so the flag-free rewrite is checked again here.
                    Instruction bound;
                    const bool resident = bindRematInputs(liveRematDef.at(v), [&](VReg x) {
                        return (Wg.count(x) > 0 || Wx.count(x) > 0) && isLiveAt(B, i + 1, x);
                    }, bound);
                    const bool flagsOk = !InstrAccess::writesFlag(bound, *fn, rflag::ALL) ||
                                         writesAllFlags(instr) || rematAsFlagFreeLea(bound);
                    CFG_DEBUG_PRINT("BeladySpill", "  split-check v%d at pp=%zu: resident=%d flags-ok=%d\n",
                                    static_cast<int>(v.num()), i, resident ? 1 : 0, flagsOk ? 1 : 0);
                    if (resident && flagsOk) recompute.push_back(bound);
                }
                for (const Instruction& r : recompute) {
                    out.push_back(r);   // writes v again: v stays resident, but not ACROSS the call
                    ++numCallSplits;
                    ++numRemats_;   // a remat: the allocator re-derives liveness only if one ran
                    CFG_DEBUG_PRINT("BeladySpill", "  remat-split %s after %s at pp=%zu\n",
                                    renderInstr(r).c_str(), renderInstr(instr).c_str(), i);
                }
            }
            // AND A RECOMPUTABLE 32-BYTE VALUE, whatever the pressure. No register keeps
            // a ymm upper half across an ABI call, so emitSpillAroundCall would bracket
            // it with a 32-byte store and reload. A constant-rooted one (`mov_ri ; vmovd ;
            // vpbroadcastb`), or a broadcast of a GPR still resident after the call
            // (`vmovd ; vpbroadcastb` from it), is recomputed after the call instead --
            // two or three register ops for a store and a load (a loop whose broadcast is
            // hoisted above a per-iteration call would otherwise pay the store every
            // iteration). Into v's own name, as the remat at a use does.
            if (ymmSplittable && InstrAccess::clobbersYmmUpperHalves(fn, instr)) {
                std::vector<const InstrVec*> again;
                VRegList targets;
                for (VReg v : Wx) {
                    if (const InstrVec* chain = ymmRecomputeAfter(s, i, v)) {
                        again.push_back(chain);
                        targets.push_back(v);
                    }
                }
                for (size_t t = 0; t < targets.size(); ++t) {
                    const VReg v = targets[t];
                    emitRematCloneInto(*again[t], v, *rematMinter, out,
                                       verifyRecon ? &freshToOrig : nullptr);
                    ++numCallSplits;
                    ++numRemats_;
                    CFG_DEBUG_PRINT("BeladySpill", "  remat-split ymm v%d after %s at pp=%zu\n",
                                    static_cast<int>(v.num()), renderInstr(instr).c_str(), i);
                }
            }
}

// The value `instrs[i]` defines, seated (a value evicted for it is stored at `instrAt`, in
// front of the instruction), or sent to memory when it is forced there.
void BeladyRun::seatDef(BlockSweep& s, size_t i, size_t instrAt) {
            auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
            const Instruction& instr = B->irBlock->instructions[i];
            VReg def = InstrAccess::getDef(instr);
            if (x64::isVirtualReg(def)) {
                RegClass c = classifyVreg(def, fn);
                if (const char* why = forcedWhy(def)) {
                    markSpilled(def, why);  // STORE-after-def, never
                                       // made resident
                } else {
                    // See PHI-def site in sweepInstr for why pre-check is dropped. A source
                    // the result may not share a register with (a gather's mask and index,
                    // an indexed ALU op's address) keeps its seat through the instruction even
                    // when it dies there, so it is no room for the result: the colourer
                    // forces it to interfere (forEachEarlyClobberSource).
                    VRegSet clobberedSources;
                    ifrules::forEachEarlyClobberSource(instr, [&](VReg src) {
                        if (x64::isVirtualReg(src)) clobberedSources.insert(src);
                    });
                    ensureSpace(s, c, i + 1, clobberedSources, /*incoming=*/def);
                    storeEvicted(s, instrAt, i);
                    s.pickWref(c).insert(def);
                    noteMaxG(B, Wg.size());
                }
            }
}

// The block's end: the restores of an all-phi block, the exit set, and the traces.
void BeladyRun::finishBlock(BlockSweep& s) {
        auto& [B, Wg, Wx, Wm, out, evictedLive, regionRestoreInstrs, regionRestoreAt] = s;
        // A block that is ENTIRELY phis never reaches `i == regionRestoreAt` in
        // the sweep, so the restores would be silently dropped. Emit them at the
        // tail, which for such a block is still past every phi.
        for (Instruction& r : regionRestoreInstrs) out.push_back(std::move(r));
        regionRestoreInstrs.clear();

        dropDead(s, B->irBlock->instructions.size());
        recordPressure(s, SIZE_MAX);
        Wexit[B->id] = {Wg, Wx, Wm};
        // DISCREPANCY DEMO: per-block W-membership of a target vreg
        // (PHORM_WTRACE=<vreg>) — shows where the W-set claims it resident
        // (Wentry/Wexit) vs where it was actually evicted/spilled.
        // Whole-block residency record. WTRACE below follows ONE vreg, which you
        // can only pick if you already suspect it; this prints the SETS, so
        // "which values is this block choosing to keep, and how many" is
        // answerable without guessing a vreg first. Pair it with [SPILL-EDGE] to
        // attribute a reload to either the Wentry decision or connect's per-edge
        // reconciliation -- the two candidate sources of a per-iteration reload.
        if (const std::string& st = spillTraceName(); !st.empty() && fn &&
            std::string(fn->name.c_str()).find(st) != std::string::npos) {
            auto emit = [](const char* tag, const VRegSet& s) {
                std::fprintf(stderr, " %s=[", tag);
                bool first = true;
                for (VReg x : s) { std::fprintf(stderr, "%sv%d", first ? "" : " ", static_cast<int>(x.num())); first = false; }
                std::fprintf(stderr, "]");
            };
            std::fprintf(stderr, "[SPILL-W] %s: %s", fn->name.c_str(),
                         blockId(B).c_str());
            emit("WentryG", Wentry[B->id].gpr);
            emit("WexitG", Wg);
            emit("WentryX", Wentry[B->id].xmm);
            emit("WexitX", Wx);
            if (fn->holdsMasks) {
                emit("WentryK", Wentry[B->id].mask);
                emit("WexitK", Wm);
            }
            std::fprintf(stderr, "\n");
        }
        static const std::string wtrace = kWtrace.asStr();
        if (!wtrace.empty()) {
            VReg tv = cfg.function->regOf(VRegId{static_cast<uint32_t>(atoi(wtrace.c_str()))});
            const bool inEntry = Wentry[B->id].has(classifyVreg(tv, fn), tv);
            const bool inExit  = s.pickWref(classifyVreg(tv, fn)).count(tv) != 0;
            const bool isSpilled = spilled.count(tv) > 0;
            CFG_DEBUG_PRINT("BeladySpill",
                "  [WTRACE v%d] %s: Wentry=%s Wexit=%s spilled=%d\n",
                static_cast<int>(tv.num()), blockId(B).c_str(),
                inEntry ? "RESIDENT" : "no", inExit ? "RESIDENT" : "no", isSpilled ? 1 : 0);
        }
        visited[B->id] = true;
        sweptIr[B->id] = std::move(out);
}

// After the sweep: its IR written back, and the phi results with memory-resident inputs
// spilled.
void BeladyRun::writeBackAndSpillPhis() {
    // Written back only now: everything the sweep reads mid-way -- the lazily built
    // next-use distances, the transit-pressure and region scans over loop blocks -- must
    // see the IR the sweep started from. Writing each block back as it finishes would build
    // the first next-use query over a half-rewritten function: inserted reloads shift the
    // distances of every block swept so far, and a minted remat value falls outside the
    // regional universe, its use silently dropped.
    for (auto& blkPtr : cfg.blocks)
        if (visited[blkPtr->id]) blkPtr->irBlock->instructions = std::move(sweptIr[blkPtr->id]);
    if (numLiveRemats || numCallSplits)
        CFG_DEBUG_PRINT("BeladySpill", "%s: %zu reload(s) replaced by remat-from-live, "
                        "%zu value(s) split around a call\n",
                        fn ? fn->name.c_str() : "?", numLiveRemats, numCallSplits);

    // Def-block of each spilled value (its single non-RELOAD/SPILL IR def) and
    // the set of all phi-result vregs. Built before the phi-result pass below and
    // the connect lambda, so the per-edge availability guard (reloadAvailableAt,
    // used by both) and the join-consistency force pass (further below) share one
    // map. Only spilled NON-phi defs enter it, and the pass below only adds phi
    // results to `spilled`, so building it here is the same map as after. A phi
    // result is loop-carried: its value on the join's entry edge and back-edge are
    // GENUINELY different (that is what the phi merges), so forcing both edges to
    // reload from one slot would collapse them and destroy the loop carry -- only
    // loop-INVARIANT values (entry and back-edge carry the same value, e.g. an
    // unroll trip count) are safe to force.
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& I : blk->irBlock->instructions) {
            if (I.op == OpRegistry::PHI) {
                VReg d = InstrAccess::getDef(I);
                if (x64::isVirtualReg(d)) phiResultVregs.insert(d);
                continue;
            }
            if (I.op == OpRegistry::RELOAD || I.op == OpRegistry::SPILL) continue;
            VReg d = InstrAccess::getDef(I);
            if (x64::isVirtualReg(d) && spilled.count(d) && !defBlockOf.count(d))
                defBlockOf[d] = blk.get();
        }
    }
    // (reloadAvailableAt: is a reload of a value at a predecessor's tail available.)

    // ---- spill phi RESULTS with mem-resident inputs ----
    // Braun-Hack: a spilled phi is slot-resident -- the phi and its operands
    // share one slot and reload AT-USE; production SSA spillers never reload a
    // spilled phi into a register at the predecessor. Reloading a memory-resident
    // input (not in Wexit[pred]) into the register of a register-resident phi
    // RESULT at the pred (the latch) would, with many carried phis, make them all
    // live at the latch at once -> an N-wide over-k clique that can't colour.
    // Spill the RESULT instead, here, BEFORE step 3 emits stores: the phi goes
    // slot-resident (store-after-def + SpilledPhiLower reload-at-use). This is
    // the only phi-spill mechanism, so this pass always runs.
    //
    // EXCEPT on a LOOP-ENTRY edge. The clique above is the LATCH's: every carried
    // phi's back-edge value reloaded at once. An entry operand arrives once per
    // loop entry, and spilling the phi for it would put a loop's IV in memory
    // because its START was spilled around an earlier loop. There the operand is
    // reloaded on the edge by `connect` instead, and the phi stays resident --
    // when the reload is AVAILABLE (reloadAvailableAt; connect would otherwise
    // skip it and leave the phi reading nothing) and the predecessor's exit set
    // plus its pending entry reloads still fits k (the bound that keeps this from
    // rebuilding the latch clique at the preheader).
    static const bool entryEdgeReload = kBeladyEntryEdgeReload.asBool();
    tempPhase.reset(); tempPhase.emplace("Belady::F.phiSpill");   // TEMP-BELADY-PHASES
    std::vector<std::pair<VReg, VReg>> toSpill;   // (phi result, the input not resident)
    std::unordered_map<size_t, uint32_t> pendingGpr, pendingXmm, pendingMask;   // per pred id
    auto pendingOf = [&](RegClass c) -> std::unordered_map<size_t, uint32_t>& {
        return c == RegClass::XMM ? pendingXmm : c == RegClass::MASK ? pendingMask : pendingGpr;
    };
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        CFGBlock* S = blkPtr.get();
        const size_t nPred = S->predecessors.size();
        const bool isHeader = S->loop && S->loop->header == S;
        for (const Instruction& I : S->irBlock->instructions) {
            if (I.op != OpRegistry::PHI) break;  // phis sit at block head
            if (!x64::isVirtualReg(I.rd)) continue;
            // This phi's accepted entry reloads, committed only if it stays resident:
            // a later back-edge operand can still put it in memory, and then the
            // reloads would load for nothing while holding the predecessor's budget.
            std::vector<std::tuple<const CFGBlock*, VReg, RegClass>> mine;
            bool phiSpilled = false;
            for (size_t pi = 0; pi < I.callArgs.size() && pi < nPred; ++pi) {
                VReg v = I.callArgs[pi];
                if (!x64::isVirtualReg(v) || rematChains.count(v)) continue;
                CFGBlock* P = S->predecessors[pi];
                if (!P || !P->reachable) continue;
                const RegClass vc = classifyVreg(v, fn);
                const VRegSet& wex = Wexit[P->id].of(vc);
                if (wex.count(v)) continue;
                const bool backEdge = isBackEdgeOperand(S, pi);
                CFG_DEBUG_PRINT("BeladySpill",
                    "  phi v%d at %s: input v%d not resident at %s (%s edge)\n",
                    static_cast<int>(I.rd.num()), blockId(S).c_str(), static_cast<int>(v.num()), blockId(P).c_str(),
                    backEdge ? "BACK" : isHeader ? "LOOP-ENTRY" : "MERGE");
                if (entryEdgeReload && isHeader && !backEdge) {
                    uint32_t& pend = pendingOf(vc)[P->id];
                    // A slot SHARED with a phi web holds whichever member was
                    // stored last; the classes were sized for reloads of that web,
                    // not for reading `v` back at an arbitrary later point. Only a
                    // slot of its own is current wherever the def dominates.
                    auto mit = phiSlots.members.find(slotClassFind(v));
                    const bool ownSlot = mit == phiSlots.members.end() || mit->second.size() <= 1;
                    const char* refuse =
                        !spilled.count(v)            ? "the operand has no slot"
                      : !ownSlot                     ? "its slot is shared with a phi web"
                      : !reloadAvailableAt(P, v)     ? "its def does not dominate the predecessor"
                      : wex.size() + pend + 1 > pickK(vc) ? "the predecessor's exit set is full"
                      :                                nullptr;
                    if (!refuse) {
                        ++pend;
                        mine.emplace_back(P, v, vc);
                        continue;
                    }
                    CFG_DEBUG_PRINT("BeladySpill", "    -> entry reload refused: %s\n", refuse);
                }
                toSpill.push_back({ I.rd, v });
                phiSpilled = true;
                break;
            }
            for (const auto& [P, v, vc] : mine) {
                if (phiSpilled) {
                    --pendingOf(vc)[P->id];
                    continue;
                }
                entryEdgeReloads.insert({ P, v });
                CFG_DEBUG_PRINT("BeladySpill",
                    "    -> reload v%d at %s's tail; phi v%d stays resident\n",
                    static_cast<int>(v.num()), blockId(P).c_str(), static_cast<int>(I.rd.num()));
            }
        }
    }
    for (const auto& rs : toSpill)
        markSpilledWhy(rs.first, "phi whose input is not resident at its predecessor's exit:",
                       rs.second);

}

// Steps 3.5 and 3.6: the region border restores, and the dead header residency.
void BeladyRun::restoreRegionBorders() {
    // ---- step 3.5: REGION BORDER RESTORE (kRegionRestore) -------------
    //
    // The (value, region) identity IRA has. A transit drop makes the value
    // memory-resident INSIDE the loop -- the right call, the loop never reads
    // it -- but without a border restore that identity leaks: the value stays
    // spilled for the rest of the function, so every ENCLOSING loop's back edge
    // has to fetch it again (the same slot reloaded once per nest level).
    //
    // IRA's answer is a border move: different allocno inside vs outside the
    // region, reconciled on the region's edges (`ira-emit.cc`). This is that,
    // minimally: restore the value to a register when leaving the loop, so the
    // enclosing region sees it resident and `connect` emits nothing.
    //
    // NO CFG SURGERY IS NEEDED. The exit blocks are not dedicated -- each has
    // the loop guard's not-taken path merging in -- but step 3 above emits a
    // STORE-after-def for every spilled value at its single IR def (and
    // cc_lowering writes the slot directly for param-like values with no IR
    // def). The def dominates both the loop and the guard, so the slot is
    // current on BOTH incoming paths and a reload at the exit block's HEAD is
    // correct on both. The guard path pays one redundant reload, at the
    // ENCLOSING loop's frequency -- which is the trade being bought: one restore
    // per loop exit instead of one per enclosing back edge per iteration.
    // Done INSIDE THE WALK -- see the `regionRestored` block at the loop-exit
    // Wentry computation. As a POST-PASS it measures much WORSE: patching Wexit
    // after the walk desynchronises the join, because a successor's entry set
    // is the INTERSECTION over its predecessors' Wexit -- residency claimed on
    // one path while siblings lack it is dropped by the join, and `connect`
    // reconciles with reloads on every sibling edge. Residency must be
    // produced BY the dataflow, not retrofitted into it.

    // ---- step 3.6: DEAD HEADER RESIDENCY ------------------------------
    //
    // `initLoopHeader` (BH-4.2.2) keeps every in-loop candidate that fits in k, and the
    // body's min-algorithm then evicts as it must -- so a value can be resident at the
    // header and evicted on EVERY path before its first use in the loop. Its header
    // residency is then pure cost: connect restores it on every edge into the header
    // (a reload, or a remat chain rebuilt on every back edge into a register the next
    // remat overwrites), and it holds a register until the eviction for nothing.
    //
    // Dropping it is safe because only RESIDENCY that nothing reads is removed: every
    // block the walk visits has `v` resident on entry and reaches neither a read of it
    // nor a loop exit with it resident. A successor that also had `v` resident is in the
    // same walk; any other join simply loses a value no one there reads. (The warning in
    // 3.5 is about ADDING residency after the walk; this only takes away unread residency.)
    tempPhase.reset(); tempPhase.emplace("Belady::F2.deadHeaderRes");   // TEMP-BELADY-PHASES
    static const bool dropDeadHeaderRes = kSpillDropDeadHeaderResidency.asBool();
    static const bool remattedAtExit = kDeadHeaderResidencyRematExit.asBool();
    if (dropDeadHeaderRes) {
        const bool trace = !spillTraceName().empty() && fn &&
            std::string(fn->name.c_str()).find(spillTraceName()) != std::string::npos;
        for (auto& Lp : cfg.loops) {
            LoopInfo* L = Lp.get();
            if (!L || !L->header || !L->header->reachable || !L->header->irBlock) continue;
            CFGBlock* H = L->header;
            VRegSet headerPhis;
            for (const Instruction& I : H->irBlock->instructions)
                if (I.op == OpRegistry::PHI) headerPhis.insert(InstrAccess::getDef(I));
            for (RegClass rc : {RegClass::GPR, RegClass::XMM, RegClass::MASK}) {
                const VRegList cands(Wentry[H->id].of(rc).begin(), Wentry[H->id].of(rc).end());
                for (VReg v : cands) {
                    if (headerPhis.count(v) || unspillable.count(v)) continue;
                    auto inEntry = [&](CFGBlock* B) -> bool { return Wentry[B->id].has(rc, v); };
                    auto inExit = [&](CFGBlock* B) -> bool { return Wexit[B->id].has(rc, v); };
                    // A latch that does not hold `v` makes connect rebuild it on that back
                    // edge, every iteration -- the cost the exit rule below may trade away.
                    bool latchRebuilds = false;
                    for (CFGBlock* Lt : L->backEdgeSources)
                        if (Lt && Lt->reachable && !inExit(Lt)) latchRebuilds = true;
                    // Walk the blocks where `v` is resident on entry, from H, inside L.
                    bool useful = false;
                    std::vector<CFGBlock*> work{H};
                    std::vector<CFGBlock*> entryOnly, entryAndExit;   // what to drop
                    std::unordered_set<size_t> seen{H->id};
                    for (size_t wi = 0; wi < work.size() && !useful; ++wi) {
                        CFGBlock* B = work[wi];
                        // First event on `v` in B: a READ (residency used) or a
                        // redefinition (reload / remat into v's own name: evicted first).
                        int ev = 0;   // 0 none, 1 read, 2 redefined
                        for (const Instruction& I : B->irBlock->instructions) {
                            if (I.op == OpRegistry::PHI && B == H) continue;   // H's own merge
                            // A store where v left its register is the eviction, not a
                            // read; step 4b drops it once the residency it ends is gone.
                            if (I.op == OpRegistry::SPILL) continue;
                            VRegList us;
                            InstrAccess::getUses(I, us);
                            if (I.op == OpRegistry::PHI)
                                for (VReg a : I.callArgs) us.push_back(a);
                            if (std::find(us.begin(), us.end(), v) != us.end()) { ev = 1; break; }
                            if (InstrAccess::getDef(I) == v) { ev = 2; break; }
                        }
                        if (ev == 1) { useful = true; break; }
                        if (ev == 2 || !inExit(B)) { entryOnly.push_back(B); continue; }
                        entryAndExit.push_back(B);
                        for (CFGBlock* S : B->successors) {
                            if (!S || !S->reachable || !S->irBlock) continue;
                            // A successor phi reading v on this edge is a read -- asked
                            // BEFORE S's own residency, since a phi operand is read on
                            // the edge whether or not v stays resident in S. Behind the
                            // `inEntry(S)` skip, an inner loop header that holds v only
                            // as a phi input (the start of an IV) would never be
                            // examined, v would be released from its preheader's exit,
                            // and the IV's entry operand left undefined.
                            if (S != H) {
                                for (const Instruction& I : S->irBlock->instructions) {
                                    if (I.op != OpRegistry::PHI) break;
                                    for (VReg a : I.callArgs) if (a == v) useful = true;
                                }
                                if (useful) break;
                            }
                            if (!inEntry(S)) continue;
                            if (S == H) continue;                    // back edge: path ends
                            // Leaving the loop resident is a use -- except for a value
                            // connect recomputes whose residency already costs a rebuild on
                            // a back edge: it rebuilds it on the exit edge instead, once per
                            // exit. A value every latch holds costs nothing per iteration,
                            // so it stays a use (otherwise it would be rebuilt every outer
                            // iteration).
                            if (!L->contains(S)) {
                                if (remattedAtExit && latchRebuilds && rematChains.count(v)) continue;
                                useful = true;
                                break;
                            }
                            if (seen.insert(S->id).second) work.push_back(S);
                        }
                    }
                    if (useful) continue;
                    for (CFGBlock* B : entryOnly) Wentry[B->id].of(rc).erase(v);
                    for (CFGBlock* B : entryAndExit) {
                        Wentry[B->id].of(rc).erase(v);
                        Wexit[B->id].of(rc).erase(v);
                    }
                    CFG_DEBUG_PRINT("BeladySpill",
                        "  dead-header-residency v%d at %s: evicted before use on every path "
                        "(%zu block(s) released)\n", static_cast<int>(v.num()), blockId(H).c_str(),
                        entryOnly.size() + entryAndExit.size());
                    if (trace)
                        std::fprintf(stderr, "[SPILL-HDR-DROP] %s: v%d at %s, %zu block(s)\n",
                                     fn->name.c_str(), static_cast<int>(v.num()), blockId(H).c_str(),
                                     entryOnly.size() + entryAndExit.size());
                }
            }
        }
    }
}

// Step 3.7: a constant hoisted out of a loop into its free seats.
void BeladyRun::hoistFreeConstants() {
    // ---- step 3.7: HOIST A CONSTANT INTO FREE SEATS --------------------
    //
    // The remat-chain hoist (ssa_pipeline) decides BEFORE allocation and has to guess the
    // pressure; it guesses from the IR of its own slot, and later passes add to it. So a loop
    // the allocator ends up running at 10 of 15 can still recompute `mov r, imm` every
    // iteration with registers idle. Here the pressure is KNOWN: blockMaxWg is what this
    // sweep keeps resident (at an
    // `#asm` point, its transit values plus its pins). A constant defined in loop L, defined
    // exactly once (never reloaded or rematerialized, so nothing else names it) and never
    // spilled, moves to L's preheader while L's post-spill peak plus the hoisted count stays
    // within k; it becomes resident across L. Every block of L gets it in Wentry and Wexit and
    // the preheader in Wexit, so every predecessor of every L block holds it: the joins agree
    // and connect emits nothing for it. Loops with a callee-confining site (a call, or an
    // `#asm` that pins every volatile GPR) are skipped: the value would need a callee-saved
    // seat, and the sub-budget is not tracked per loop.
    tempPhase.reset(); tempPhase.emplace("Belady::F3.constHoist");   // TEMP-BELADY-PHASES
    static const bool hoistFreeConsts = kSpillHoistFreeConstants.asBool();
    if (hoistFreeConsts) {
        const bool trace = !spillTraceName().empty() && fn &&
            std::string(fn->name.c_str()).find(spillTraceName()) != std::string::npos;
        am.getResult<BlockFrequencyAnalysis>(cfg);   // the displacement pricing reads freq()
        std::vector<LoopInfo*> ls;
        for (auto& Lp : cfg.loops) if (Lp && Lp->header) ls.push_back(Lp.get());
        std::sort(ls.begin(), ls.end(),
                  [](LoopInfo* a, LoopInfo* b) { return a->depth() > b->depth(); });
        // Defs per vreg over the whole function: exactly one means no reload / remat clone
        // names it anywhere. Counted once: the loop below only MOVES a def (a constant from
        // a loop to its preheader) and marks transit values spilled, whose stores step 3
        // emits later, so no count changes from one loop to the next (recounting per loop
        // would be loops x instructions).
        std::unordered_map<VReg, uint32_t> defCount;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (const Instruction& I : blk->irBlock->instructions) {
                const VReg d = InstrAccess::getDef(I);
                if (x64::isVirtualReg(d)) ++defCount[d];
            }
        }
        for (LoopInfo* L : ls) {
            CFGBlock* ph = loopEntryPred(L);
            if (!ph || !ph->reachable || !ph->irBlock || L->contains(ph)) {
                CFG_DEBUG_PRINT("BeladySpill", "  const-hoist skip %s: no dedicated preheader\n",
                                blockId(L->header).c_str());
                continue;
            }
            bool hasCall = false;
            uint32_t peak = 0;
            for (CFGBlock* LB : L->blocks) {
                if (!LB->reachable || !LB->irBlock) continue;
                peak = std::max(peak, blockMaxWg[LB->id]);
                for (const Instruction& I : LB->irBlock->instructions)
                    if (isCalleeConfiningSite(fn, I, RegCls::Gpr, k_gpr_)) { hasCall = true; break; }
            }
            if (hasCall) {
                CFG_DEBUG_PRINT("BeladySpill", "  const-hoist skip %s: callee-confining site in the loop\n",
                                blockId(L->header).c_str());
                continue;
            }
            struct Move { CFGBlock* B; size_t idx; VReg v; };
            std::vector<Move> cands;
            for (CFGBlock* LB : L->blocks) {
                if (!LB->reachable || !LB->irBlock) continue;
                const auto& ins = LB->irBlock->instructions;
                for (size_t j = 0; j < ins.size(); ++j) {
                    const Instruction& I = ins[j];
                    if (I.op != Op::MOV_RI) continue;
                    const VReg v = InstrAccess::getDef(I);
                    if (!x64::isVirtualReg(v) || classifyVreg(v, fn) != RegClass::GPR) continue;
                    if (defCount[v] != 1 || spilled.count(v) || isForced(v)) {
                        CFG_DEBUG_PRINT("BeladySpill", "  const-hoist reject v%d in %s: %s\n",
                            static_cast<int>(v.num()), blockId(LB).c_str(),
                            defCount[v] != 1 ? "more than one def (reloaded or rematerialized)"
                                             : spilled.count(v) ? "spilled" : "forced");
                        continue;
                    }
                    cands.push_back({LB, j, v});
                }
            }
            if (cands.empty()) continue;
            // Hottest definition first: it is the one rebuilt most often.
            std::stable_sort(cands.begin(), cands.end(), [](const Move& a, const Move& b) {
                return BlockFrequencyAnalysis::freq(a.B) > BlockFrequencyAnalysis::freq(b.B);
            });
            // A seat can also come from a TRANSIT value: resident across all of L (in Wentry and
            // Wexit of every block) and never defined or used in it. Moving it to memory for L
            // costs a store at its def and a reload on each exit edge that wants it -- about
            // one per ENTRY of L -- where the constant costs one instruction per execution of
            // its block. So it pays when that block runs well more often than L is entered.
            // Except a value a phi past one of L's exits takes from L: the phi pass ran earlier
            // and kept that phi resident because the value was resident at L's exit, and
            // displacing it now would leave the phi's operand nowhere.
            auto feedsExitPhi = [&](VReg t) {
                for (CFGBlock* LB : L->blocks) {
                    if (!LB->reachable) continue;
                    for (CFGBlock* S : LB->successors) {
                        if (!S || !S->reachable || !S->irBlock || L->contains(S)) continue;
                        for (size_t j = 0; j < S->predecessors.size(); ++j) {
                            if (S->predecessors[j] != LB) continue;
                            for (const Instruction& I : S->irBlock->instructions) {
                                if (I.op != OpRegistry::PHI) break;
                                if (j < I.callArgs.size() && I.callArgs[j] == t) return true;
                            }
                        }
                    }
                }
                return false;
            };
            std::vector<VReg> transit;
            {
                std::unordered_set<VReg> rdefs, ruses;
                collectRegionDefsUses(L->blocks, rdefs, ruses);
                VRegSet headerPhis;
                for (const Instruction& I : L->header->irBlock->instructions)
                    if (I.op == OpRegistry::PHI) headerPhis.insert(InstrAccess::getDef(I));
                for (VReg t : Wentry[L->header->id].gpr) {
                    if (rdefs.count(t) || ruses.count(t) || headerPhis.count(t)) continue;
                    if (unspillable.count(t) || isForced(t)) continue;
                    if (feedsExitPhi(t)) {
                        CFG_DEBUG_PRINT("BeladySpill", "  const-hoist keep v%d resident in %s: a phi past an exit takes it\n",
                                        static_cast<int>(t.num()), blockId(L->header).c_str());
                        continue;
                    }
                    bool throughout = true;
                    for (CFGBlock* LB : L->blocks) {
                        if (!LB->reachable) continue;
                        if (!Wentry[LB->id].gpr.count(t) || !Wexit[LB->id].gpr.count(t)) {
                            throughout = false;
                            break;
                        }
                    }
                    if (throughout) transit.push_back(t);
                }
                std::sort(transit.begin(), transit.end());
            }
            int freeSeats = static_cast<int>(k_gpr_) - static_cast<int>(peak);
            std::vector<Move> moves;
            std::vector<VReg> displaced;
            // Executions of the constant's block per ENTRY of L, from the PROVEN trip count
            // scaled by how often the block runs within an iteration (BFI only for that ratio).
            auto perEntry = [&](const Move& c) -> double {
                auto tit = provenTrips.find(L);
                if (tit == provenTrips.end()) return 0.0;
                const uint64_t hf = BlockFrequencyAnalysis::freq(L->header);
                const double share = hf ? static_cast<double>(BlockFrequencyAnalysis::freq(c.B)) /
                                          static_cast<double>(hf) : 1.0;
                return static_cast<double>(tit->second) * std::min(share, 1.0);
            };
            for (const Move& c : cands) {
                if (freeSeats > 0) { moves.push_back(c); --freeSeats; continue; }
                if (transit.empty()) break;
                // A displacement costs about one restore per entry; demand a clear multiple.
                const double runs = perEntry(c);
                if (runs < 4.0) {
                    CFG_DEBUG_PRINT("BeladySpill",
                        "  const-hoist no displacement for v%d in %s: %s\n",
                        static_cast<int>(c.v.num()), blockId(L->header).c_str(),
                        provenTrips.count(L) ? "def runs < 4x per entry" : "trip count not proven");
                    break;
                }
                const VReg t = transit.back();
                transit.pop_back();
                displaced.push_back(t);
                moves.push_back(c);
                CFG_DEBUG_PRINT("BeladySpill",
                    "  const-hoist TRANSIT-DISPLACED v%d for v%d in %s (def runs %.1f per entry, proven trip %lld)\n",
                    static_cast<int>(t.num()), static_cast<int>(c.v.num()), blockId(L->header).c_str(), runs,
                    (long long)provenTrips[L]);
            }
            if (moves.empty()) {
                CFG_DEBUG_PRINT("BeladySpill", "  const-hoist skip %s: no free seat (post-spill peak %u, k %u)\n",
                                blockId(L->header).c_str(), peak, k_gpr_);
                continue;
            }
            for (VReg t : displaced) {
                markSpilled(t, "transit displaced by a hoisted constant");
                for (CFGBlock* LB : L->blocks) {
                    Wentry[LB->id].gpr.erase(t);
                    Wexit[LB->id].gpr.erase(t);
                }
            }
            const uint32_t hoisted = static_cast<uint32_t>(moves.size());
            // Erase from the loop (highest index first within a block), then append to the
            // preheader in the original order.
            std::vector<Instruction> lifted;
            for (const Move& m : moves) lifted.push_back(m.B->irBlock->instructions[m.idx]);
            std::vector<Move> byIdx = moves;
            std::sort(byIdx.begin(), byIdx.end(), [](const Move& a, const Move& b) {
                return a.B != b.B ? a.B->id < b.B->id : a.idx > b.idx;
            });
            for (const Move& m : byIdx)
                m.B->irBlock->instructions.erase(m.B->irBlock->instructions.begin() + m.idx);
            auto& phIns = ph->irBlock->instructions;
            size_t at = tailInsertPos(ph->irBlock);
            for (const Instruction& I : lifted) phIns.insert(phIns.begin() + (at++), I);
            for (const Move& m : moves) {
                hoistedConstants.insert(m.v);
                Wexit[ph->id].gpr.insert(m.v);
                for (CFGBlock* LB : L->blocks) {
                    if (!LB->reachable) continue;
                    Wentry[LB->id].gpr.insert(m.v);
                    Wexit[LB->id].gpr.insert(m.v);
                }
                CFG_DEBUG_PRINT("BeladySpill",
                    "  hoist-free-constant v%d out of %s (post-spill peak %u, hoisted %u, k %u)\n",
                    static_cast<int>(m.v.num()), blockId(L->header).c_str(), peak, hoisted, k_gpr_);
                if (trace)
                    std::fprintf(stderr, "[SPILL-CONST-HOIST] %s: v%d out of %s, peak %u + %u of %u\n",
                                 fn->name.c_str(), static_cast<int>(m.v.num()), blockId(L->header).c_str(),
                                 peak, hoisted, k_gpr_);
            }
            // The seats are taken now, for any enclosing loop processed later (a displaced
            // transit value gave its seat back inside L only).
            const uint32_t net = hoisted - static_cast<uint32_t>(displaced.size());
            for (CFGBlock* LB : L->blocks) blockMaxWg[LB->id] += net;
            blockMaxWg[ph->id] += hoisted;
        }
    }
}

// Step 3: the store after the def, for every spilled value.
void BeladyRun::storeAfterDefs() {
    // ---- step 3: STORE-after-def for every spilled value --------------
    // After 3.6 / 3.7, which can still add to `spilled` (a transit value displaced by a hoisted
    // constant needs its slot written), and before connect, which reloads from those slots.
    // Under kSpillStoreAtDrop a value step 4b may store where it is dropped instead is
    // deferred to step 4b, which needs connect's reloads to decide.
    tempPhase.reset(); tempPhase.emplace("Belady::F4.storeAfterDef");   // TEMP-BELADY-PHASES
    entryLiveInSpillSlots_.clear();
    if (!spilled.empty()) {
        // The walk stored values where it evicted them; a value whose store stays after its
        // def (forced to memory, or with no IR def to store after) loses those stores here,
        // before any index below is taken.
        if (storeAtDrop) {
            const DefSites hasIrDef = firstDefSites();
            for (auto& blk : cfg.blocks) {
                if (!blk->reachable) continue;
                auto& ins = blk->irBlock->instructions;
                ins.erase(std::remove_if(ins.begin(), ins.end(), [&](const Instruction& I) {
                    return I.op == OpRegistry::SPILL && (!hasIrDef.count(I.rs1) || isForced(I.rs1));
                }), ins.end());
            }
        }
        // defSite[v] = (block, idx) of v's single IR def (skip RELOADs).
        const DefSites defSite = firstDefSites();
        PendingStores pending;
        for (VReg v : spilled) {
            int32_t slot = slotForVreg(v);
            RegClass c = classifyVreg(v, fn);
            auto it = defSite.find(v);
            if (it == defSite.end()) {
                // No IR def: parameter / hidden-ret-ptr /
                // closure-env. Emit NO entry-block SPILL: the
                // post-rename param vreg would otherwise be live from
                // entry-implicit-def to the SPILL, sharing a clique
                // with every other entry-live-in param (an over-k
                // clique in a high-arity function). cc_lowering
                // instead emits a direct `MOV_MR slot,paramReg`
                // (register-passed) or `MOV_RM scratch,
                // slot(StackParam,idx); MOV_MR slot(Spill,k),scratch`
                // (stack-passed) at its post-pipeline insertion point,
                // which writes the slot before any RELOAD reads it.
                // Hand the pre-rename -> slot mapping off to
                // ssaReconstruct so the paramUpdaters callback can
                // publish `fn->spilledParamSlots[post-rename]`.
                entryLiveInSpillSlots_[v] = slot;
                recordSpill(c);
                CFG_DEBUG_PRINT("BeladySpill",
                    "  defer v%d entry-spill to cc_lowering (slot=%d)\n",
                    static_cast<int>(v.num()), slot);
                continue;
            }
            CFGBlock* db = it->second.first;
            size_t di = it->second.second;
            if (!db || !db->reachable) continue;
            if (storeAtDrop && !isForced(v)) {
                deferredStores.push_back(v);
                continue;
            }
            pending[db].push_back({storeAfterDefAt(db, di), defStoreOf(v)});
            recordSpill(c);
            if (cfgDebugActive()) {
                // Where the store runs against why it exists: a transit drop is decided at a
                // loop header, but its store executes at the def's frequency.
                std::string why = spillWhy.count(v) ? spillWhy.at(v) : std::string("?");
                auto dr = droppedAt.find(v);
                if (dr != droppedAt.end()) {
                    char dropTxt[96];
                    snprintf(dropTxt, sizeof(dropTxt), " at %s (entered f=%.4g)", blockId(dr->second).c_str(),
                             static_cast<double>(BlockFrequencyAnalysis::freq(dr->second)));
                    why += dropTxt;
                }
                CFG_DEBUG_PRINT("BeladySpill", "  store v%d after def in %s (slot=%d, store f=%.4g) -- %s\n",
                    static_cast<int>(v.num()), blockId(db).c_str(), slot,
                    static_cast<double>(BlockFrequencyAnalysis::freq(db)), why.c_str());
            }
        }
        std::sort(deferredStores.begin(), deferredStores.end());   // `spilled` is unordered
        deferredSet = VRegSet(deferredStores.begin(), deferredStores.end());
        insertPending(pending);
    }
}

// Where `v`, dropped on the edge out of P, is stored: at P's tail, but ahead of the constants the
// const hoist put there. It dropped `v` to seat one of them, so after them both would be live.
size_t BeladyRun::dropStorePos(CFGBlock* P, VReg v) {
    const auto& ins = P->irBlock->instructions;
    size_t at = tailInsertPos(P->irBlock);
    while (at > 0) {
        const VReg d = InstrAccess::getDef(ins[at - 1]);
        if (d == NO_REG || d == v || !hoistedConstants.count(d)) break;
        --at;
    }
    return at;
}

// Steps 3b and 4: the edges a deferred value is dropped on, and connect -- every CFG edge
// reconciled -- with its coupling code placed.
void BeladyRun::connectEdges() {
    // ---- step 3b: the edges a deferred value is dropped on --------------
    // Resident at the predecessor's exit, absent from the successor's entry set, live into
    // it: the register is given up on that edge, so a store there is one of the places
    // step 4b may write the slot. Read now, while the liveness and the edges are the
    // pre-connect ones. An edge out of a single-successor block gets its store here, at the
    // tail, so connect's reloads for the successor land AFTER it and the dropped value is
    // never live beside them; the others are placed by step 4b.
    tempPhase.reset(); tempPhase.emplace("Belady::G.connectPrep");   // TEMP-BELADY-PHASES
    if (!deferredStores.empty()) {
        for (auto& sp : cfg.blocks) {
            CFGBlock* S = sp.get();
            if (!S->reachable || !S->irBlock) continue;
            for (CFGBlock* P : S->predecessors) {
                if (!P || !P->reachable || !P->irBlock) continue;
                double ef = static_cast<double>(BlockFrequencyAnalysis::edgeFreq(P, S));
                if (!(ef > 0.0)) ef = std::min(freqOf(P), freqOf(S));
                origEdgeCost[{P->id, S->id}] = ef;
                for (const VRegSet* ex : { &Wexit[P->id].gpr, &Wexit[P->id].xmm, &Wexit[P->id].mask }) {
                    for (VReg v : *ex) {
                        if (!deferredSet.count(v) || !isLiveAt(S, 0, v)) continue;
                        if (heldAtEntry(S, v)) continue;
                        dropEdgesOf[v].push_back({P, S});
                        if (P->successors.size() != 1) continue;
                        auto& ins = P->irBlock->instructions;
                        ins.insert(ins.begin() + static_cast<ptrdiff_t>(dropStorePos(P, v)), slotStoreOf(v));
                        CFG_DEBUG_PRINT("BeladySpill", "  store-at-drop v%d at %s's tail (edge to %s)\n",
                                        static_cast<int>(v.num()), blockId(P).c_str(), blockId(S).c_str());
                    }
                }
            }
        }
    }

    // ---- step 4: connect — reconcile every CFG edge -------------------
    // needReloadOnEdge collects per-block tail insertions (edgeReloads) so multiple reloads
    // at one block's tail apply without index shifting. One reload per (pred, vreg): a
    // reload placed before pred's terminator serves all of pred's out-edges.
    // Coupling code for edges out of a multi-successor block (criticalEdgeCode) is placed ON
    // the edge after the walk (insertOnEdge: succ's head, or a split block for a critical
    // edge). Keyed by (pred id, succ id), ordered so any minted blocks are deterministic.
    // connectReloadedAt: blocks where a connect reload of each vreg has already been emitted.
    // `edgeReloadDone` dedups per (pred, vreg), which covers the several
    // out-edges of ONE pred but nothing across preds -- so a value needed deep
    // in a nest could be reloaded FROM THE SAME SLOT once per nesting level,
    // the reload site routinely SHALLOWER than the use (kSpillResidency's
    // dominating-reload skip addresses this).
    // ---- Residency-skip FEASIBILITY budget (kSpillResidency) ----------------
    //
    // Skipping an edge reload because a dominating reload already loaded `v`
    // does not create a value out of nothing: it EXTENDS v's live range from
    // that dominating block to here, so v is resident across everything in
    // between. That is NOT self-correcting at this point in the pass: `connect`
    // runs AFTER the Wentry/MIN sweep has finished, so there is no second
    // spill round to absorb the extra pressure. The extended ranges flow
    // straight into the colourer, which can then fail outright.
    //
    // So the skip needs the budget the paper already specifies -- BH-4.2.3's
    // `freeLoop = k - loop.maxPressure`: a value may be held resident across a
    // loop only while the loop's own peak residency leaves room for it. Peaks
    // come from the completed Wexit sets, which are final by the time connect
    // runs.
    if (kSpillResidency) {
        for (auto& Lp : cfg.loops) {
            const LoopInfo* L = Lp.get();
            uint32_t pg = 0, px = 0;
            for (CFGBlock* blk : L->blocks) {
                if (!blk || !blk->reachable) continue;
                pg = std::max(pg, static_cast<uint32_t>(Wexit[blk->id].gpr.size()));
                px = std::max(px, static_cast<uint32_t>(Wexit[blk->id].xmm.size()));
            }
            loopPeakG[L] = pg;
            loopPeakX[L] = px;
        }
    }
    // (residencyHoldFits charges that budget; needReloadOnEdge places each edge's code.)
    // The mem-resident phi-arg case is handled by the pre-step-3 pass above: a
    // phi with any mem-resident input is spilled to slot-resident, so
    // SpilledPhiLower materialises it at-use.

    // defBlockOf / phiResultVregs are built above (before the needReloadOnEdge
    // lambda) so the per-edge availability guard and this join-consistency
    // force pass share one map.

    tempPhase.reset(); tempPhase.emplace("Belady::H.connect");   // TEMP-BELADY-PHASES
    for (auto& sBlk : cfg.blocks)
        if (sBlk->reachable) connectInto(sBlk.get());
    placeEdgeCode();
}

// Connect for every in-edge of `s`: the values s expects resident on entry, and its phi
// operands, reloaded (or recomputed) where the predecessor does not hold them.
void BeladyRun::connectInto(CFGBlock* s) {
        // Phi results at `s` are produced by the phi itself, not carried in.
        VRegSet sPhiResults;
        for (const Instruction& I : s->irBlock->instructions) {
            if (I.op != OpRegistry::PHI) break;
            VReg r = InstrAccess::getDef(I);
            if (x64::isVirtualReg(r)) sPhiResults.insert(r);
        }
        // Join-consistency: a non-phi spilled value reloaded on some in-edge of
        // `s` but Wexit-resident on others must reload on ALL in-edges (one
        // consistent slot source). Guarded by STRICT dominance of the def over
        // `s` (⇒ dominates every pred ⇒ slot current on every in-edge), which
        // admits loop-invariants and excludes loop-carried values.
        VRegSet forceReloadAtSucc;
        auto computeForce = [&](const VRegSet& wentryCls, RegClass c) {
            for (VReg v : wentryCls) {
                if (!x64::isVirtualReg(v) || sPhiResults.count(v) || !spilled.count(v)) continue;
                if (rematChains.count(v)) continue;      // no slot to reload from
                if (phiResultVregs.count(v)) continue;   // loop-carried: see note
                auto dbIt = defBlockOf.find(v);
                if (dbIt == defBlockOf.end() ||
                    !DominanceAnalysis::strictlyDominates(dbIt->second, s))
                    continue;
                bool anyReload = false, anyResident = false;
                for (CFGBlock* pp : s->predecessors) {
                    if (!pp || !pp->reachable || !visited[pp->id]) continue;
                    if (wexitHas(pp, c, v)) anyResident = true; else anyReload = true;
                }
                if (anyReload && anyResident) forceReloadAtSucc.insert(v);
            }
        };
        // WHICH edge pays for the consistency. The force above resolves a mixed
        // merge by making EVERY in-edge reload, and at a loop header the mix is
        // structural and permanent: the ENTRY edge lacks the value (it was
        // evicted outside the loop) while the BACK edge carries it resident. So
        // the tie is always broken toward reloading, and the reload lands on the
        // hottest edge in the group (e.g. a back edge running once per inner
        // iteration forced to match an entry edge running once per outer one).
        //
        // A back-edge pred of the join's own loop is never the right edge to
        // charge when some pred OUTSIDE that loop is what needs the reload: the
        // outside edge executes at most once per execution of the loop, the back
        // edge once per iteration. Skip the force there and let the merge be
        // mixed, which is what a phi at the join expresses and what
        // ssaReconstruct's IDF placement already builds for these values (the
        // connect reload reuses the original name, so the join is a
        // multiple-def merge either way).
        auto insideJoinLoop = [&](CFGBlock* b) {
            const LoopInfo* JL = s->loop;
            if (!JL || s != JL->header) return false;   // join is not a loop header
            for (const LoopInfo* L = b ? b->loop : nullptr; L; L = L->parent)
                if (L == JL) return true;
            return false;
        };
        static const bool freqAwareForce = kForceReloadFreqAware.asBool();
        static const bool joinInitUsual = kJoinInitUsual.asBool();
        auto forceOnEdge = [&](CFGBlock* p, VReg v, RegClass c) -> bool {
            if (!forceReloadAtSucc.count(v)) return false;
            // A join that keeps a value only some predecessors hold (initUsual) is a
            // mixed merge by design; forcing the reload onto the edges that hold it
            // would put it back on the hot path it exists to spare. The merge is the
            // multiple-def case ssaReconstruct builds a phi for, as at a loop header
            // under force-reload-freq-aware.
            if (joinInitUsual && !(s->loop && s == s->loop->header) && wexitHas(p, c, v))
                return false;
            if (!freqAwareForce) return true;
            // A loop header can have more than one ENTRY edge, and one may hold the value
            // while another lost it in a loop of its own. Charging the holder reloads what
            // is already there, on whichever entry runs most. The header's phi merges the
            // two.
            static const bool residentEntryUsual = kHeaderEntryResidentUsual.asBool();
            if (residentEntryUsual && !insideJoinLoop(p) && wexitHas(p, c, v)) return false;
            if (!insideJoinLoop(p)) return true;          // an entry edge: charge it
            if (!wexitHas(p, c, v)) return true;          // it needs the reload anyway
            // Resident on a back edge, and the demand came from outside the
            // loop. Charging this edge is the frequency inversion.
            for (CFGBlock* pp : s->predecessors) {
                if (!pp || !pp->reachable || !visited[pp->id]) continue;
                if (!insideJoinLoop(pp) && !wexitHas(pp, c, v)) return false;
            }
            return true;
        };
        computeForce(Wentry[s->id].gpr, RegClass::GPR);
        computeForce(Wentry[s->id].xmm, RegClass::XMM);
        computeForce(Wentry[s->id].mask, RegClass::MASK);
        for (size_t j = 0; j < s->predecessors.size(); ++j) {
            CFGBlock* p = s->predecessors[j];
            if (!p || !p->reachable || !visited[p->id]) continue;
            // (1) Non-phi values `s` expects resident on entry.
            //
            // BeladySpill's standard edge-correction. It emits RELOAD at
            // p's tail only when Wexit[p] doesn't already contain v
            // (needReloadOnEdge -> wexitHas early-return), so it's free
            // in the common case where Wentry was derived by intersection.
            //
            // It does real work in two cases:
            //  - Loop headers: Wentry[header] is computed conservatively
            //    from live-in (headerEntrySet), not from intersection of
            //    Wexit (the back-edge pred hasn't been visited at RPO
            //    entry time). Wexit[backedge] can lack v while
            //    Wentry[header] still expects it register-resident; this
            //    iteration emits the RELOAD that makes Wentry honest at
            //    the back edge.
            //  - Irreducible fallback in joinEntrySet: all preds unvisited
            //    -> Wentry = liveIn. Same Wentry-vs-Wexit gap, handled
            //    by the same iteration.
            //
            // The work belongs here (vreg-level RELOAD, needs Wentry/Wexit,
            // pre-coloring); not phi_destruct (post-coloring, physreg-level),
            // not step 5's reconstruction (renaming, not insertion).
            for (VReg v : Wentry[s->id].gpr)
                if (!sPhiResults.count(v))
                    needReloadOnEdge(p, v, s, forceOnEdge(p, v, RegClass::GPR));
            for (VReg v : Wentry[s->id].xmm)
                if (!sPhiResults.count(v))
                    needReloadOnEdge(p, v, s, forceOnEdge(p, v, RegClass::XMM));
            for (VReg v : Wentry[s->id].mask)
                if (!sPhiResults.count(v))
                    needReloadOnEdge(p, v, s, forceOnEdge(p, v, RegClass::MASK));
            // (2) Phi-operand edge reload. A phi operand that is
            // memory-resident at p's exit (not in Wexit[pred]) and is a remat
            // value has no slot to reload from, so it must be recomputed on
            // the edge directly. A non-remat one is reloaded here only on a
            // LOOP-ENTRY edge the pre-step-3 pass accepted (entryEdgeReloads);
            // every other phi with such an operand had its RESULT spilled there,
            // so SpilledPhiLower materialises it at-use.
            for (const Instruction& I : s->irBlock->instructions) {
                if (I.op != OpRegistry::PHI) break;
                if (j >= I.callArgs.size()) continue;
                VReg v = I.callArgs[j];
                if (!x64::isVirtualReg(v)) continue;
                RegClass vc = classifyVreg(v, fn);
                if (wexitHas(p, vc, v)) continue;  // reg-resident: plain copy
                if (rematChains.count(v)) {
                    // Remat phi operand: it has no slot, so it can't be
                    // deferred to a post-coloring slot reload. Recompute it
                    // on the edge directly. Deduped against needReloadOnEdge's
                    // edgeReloadDone set.
                    needReloadOnEdge(p, v, s, /*force=*/false);
                    continue;
                }
                if (entryEdgeReloads.count({ p, v })) {
                    needReloadOnEdge(p, v, s, /*force=*/false);
                    continue;
                }
                if (!spilled.count(I.rd))
                    throw std::runtime_error(
                        "BeladySpill: phi v" + std::to_string(static_cast<int>(I.rd.num())) + " in " + blockId(s) +
                        " is register-resident but its operand v" + std::to_string(static_cast<int>(v.num())) +
                        " from " + blockId(p) + " is neither resident nor reloaded");
            }
        }
}

// The coupling code connect collected, placed: tail reloads in one range insert per block,
// and the code for edges out of multi-successor blocks on the edge itself.
void BeladyRun::placeEdgeCode() {
    tempPhase.reset(); tempPhase.emplace("Belady::I.edgeCode");   // TEMP-BELADY-PHASES
    for (auto& [p, rls] : edgeReloads) {
        if (rls.empty()) continue;
        auto& ins = p->irBlock->instructions;
        size_t at = tailInsertPos(p->irBlock);
        // ONE range insert, not one per reload. Inserting k reloads singly at
        // consecutive positions shifts the block tail k times -- O(n*k).
        // Inserting the range at `at` yields the same final order an
        // increasing-position loop would.
        ins.insert(ins.begin() + static_cast<ptrdiff_t>(at),
                   std::make_move_iterator(rls.begin()),
                   std::make_move_iterator(rls.end()));
    }
    // That coupling code goes ON its edge: insertOnEdge puts it at succ's head, or mints one
    // block on a critical edge (re-keying the successor's phis), so it runs once per traversal
    // of THAT edge.
    bool mintedEdgeBlocks = false;
    tempPhase.reset(); tempPhase.emplace("Belady::I2.edgeInsert");   // TEMP-BELADY-PHASES
    {
        std::vector<EdgeInsertion> onEdges;
        for (auto& [key, e] : criticalEdgeCode)
            if (!e.code.empty()) onEdges.push_back({ e.pred, e.succ, e.code });
        const std::vector<EdgeInsertResult> placed = insertOnEdges(cfg, onEdges, "spill.edge");
        for (size_t i = 0; i < onEdges.size(); ++i) {
            const EdgeInsertion& e = onEdges[i];
            if (!placed[i].at)
                throw std::runtime_error(std::string("BeladySpill: cannot place coupling code on edge ") +
                                         blockId(e.pred) + "->" + blockId(e.succ));
            mintedEdgeBlocks |= placed[i].split;
            CFG_DEBUG_PRINT("BeladySpill", "  connect: %zu instr(s) on edge %s->%s (%s)\n",
                            e.instrs.size(), blockId(e.pred).c_str(), blockId(e.succ).c_str(),
                            placed[i].split ? "split" : "at succ head");
        }
    }
    // New blocks: dominance, loops and liveness all change. ssaReconstruct re-fetches what it
    // needs after its own Instrs invalidation, which would keep a stale CFG-level result.
    if (mintedEdgeBlocks) am.invalidate(ChangeKind::Cfg);
}

// Step 4b: each deferred value's store placed where it leaves its register, or after its def.
void BeladyRun::storeAtDrops() {
    tempPhase.reset(); tempPhase.emplace("Belady::I3.storeAtDrop");   // TEMP-BELADY-PHASES

    // ---- step 4b: STORE WHERE THE VALUE LEAVES ITS REGISTER (kSpillStoreAtDrop) ----
    //
    // Step 3's one store after the def runs as often as the def. A value defined on a hot
    // path and evicted only on a cold one (e.g. around a cold call) then pays a store
    // every iteration for a slot read once in a while.
    // The walk and step 3b already wrote the slot where the value leaves its register (an
    // eviction, an edge into a block that does not hold it); this decides, per value, which
    // of the two placements it keeps. The drop placement is kept when
    //   - every RELOAD of the value still reads a current slot: a must-analysis over the
    //     IR as connect left it ("on every path, a store since the last def"), adding a
    //     store on an edge into a block whose head reloads the value where the predecessor
    //     still holds it (a region restore past a non-dedicated exit), and
    //   - its stores run less often than the def.
    // Never moved: a phi that SpilledPhiLower makes a memory phi (an operand out of a
    // register at its predecessor), nor any operand of one, whose slot that pass reads on
    // the edge. SpilledPhiLower recognises a memory phi by its FLAG_STORE_AFTER_DEF store,
    // which only a phi kept at its def gets.
    //
    // The walk's stores sit IN FRONT of whatever needed the seat, so the value is never
    // live past the point it was evicted at: a store-at-eviction placement would store
    // after it and break clique == peak pressure.
    if (!deferredStores.empty()) {
        nOrig = Wexit.size();
        VRegSet atDef;
        { cfg_pass_timer::Scope t("StoreAtDrop::memoryPhis"); atDef = memoryPhisAtDef(); }
        { cfg_pass_timer::Scope t("StoreAtDrop::dropUnheld"); dropUnheldStores(); }
        { cfg_pass_timer::Scope t("StoreAtDrop::indexSlotEvents"); indexSlotEvents(); }
        DefSites defsNow;
        { cfg_pass_timer::Scope t("StoreAtDrop::firstDefSites"); defsNow = firstDefSites(); }
        std::unordered_map<VReg, Plan> plans;
        { cfg_pass_timer::Scope t("StoreAtDrop::plan"); plans = planDropStores(atDef, defsNow); }
        { cfg_pass_timer::Scope t("StoreAtDrop::commit"); commitDropStores(plans, defsNow); }
    }

    // Last point where SPILL/RELOAD name the value they move; step 5 renames the reloads.
    // IntegratedSpillColor checks again after SpilledPhiLower, which stores into these
    // slots too.
    if (verifyRecon)
        verifySpillSlotValues(cfg, snapshotPhis(cfg), freshToOrig, entryLiveInSpillSlots_,
                              "post-spill");
}

// A block connect minted sits on one edge: its own predecessor holds what it holds.
CFGBlock* BeladyRun::origOf(CFGBlock* Q) {
            if (Q->id < nOrig) return Q;
            return Q->predecessors.size() == 1 ? Q->predecessors[0] : nullptr;
}

bool BeladyRun::heldAtExit(CFGBlock* Q, VReg v) {
            const CFGBlock* P = origOf(Q);
            return P && P->id < nOrig && Wexit[P->id].has(classifyVreg(v, fn), v);
}

double BeladyRun::edgeCostOf(CFGBlock* Q, CFGBlock* S) {
            const CFGBlock* P = origOf(Q);
            auto it = P ? origEdgeCost.find({P->id, S->id}) : origEdgeCost.end();
            return it != origEdgeCost.end() ? it->second : freqOf(S);
}

// The current edge an original (P, S) became: itself, or P -> X -> S through a block
// connect minted on it.
CFGBlock* BeladyRun::currentEdge(CFGBlock* P, CFGBlock* S) {
            if (std::find(P->successors.begin(), P->successors.end(), S) != P->successors.end())
                return P;
            for (CFGBlock* X : P->successors)
                if (X && X->id >= nOrig && X->successors.size() == 1 && X->successors[0] == S)
                    return X;
            return nullptr;
}

// Memory phis: a spilled phi result that keeps its store after the phis. Forced and
// walk-decided ones were never deferred; a deferred one with an operand that is
// neither held at its predecessor's exit nor reloaded there for it joins them.
VRegSet BeladyRun::memoryPhisAtDef() {
        VRegSet atDef;
        for (auto& bp : cfg.blocks) {
            CFGBlock* S = bp.get();
            if (!S->reachable || !S->irBlock) continue;
            for (const Instruction& I : S->irBlock->instructions) {
                if (I.op != OpRegistry::PHI) break;
                if (!deferredSet.count(I.rd)) continue;
                for (size_t j = 0; j < I.callArgs.size() && j < S->predecessors.size(); ++j) {
                    const VReg a = I.callArgs[j];
                    if (!x64::isVirtualReg(a) || rematChains.count(a)) continue;
                    CFGBlock* P = origOf(S->predecessors[j]);
                    if (heldAtExit(S->predecessors[j], a)) continue;
                    if (P && entryEdgeReloads.count({ P, a })) continue;
                    atDef.insert(I.rd);
                    break;
                }
            }
        }
        return atDef;
}

// Erase every site, one compaction per block (an erase per site moves the block's
// tail each time: 70M instruction moves for an 8,000-statement block).
void BeladyRun::eraseAll(std::vector<Site>& sites) {
            std::sort(sites.begin(), sites.end(), [](const Site& a, const Site& b) {
                return a.B->id != b.B->id ? a.B->id < b.B->id : a.idx < b.idx;
            });
            for (size_t i = 0; i < sites.size();) {
                CFGBlock* B = sites[i].B;
                std::vector<char> dead(B->irBlock->instructions.size(), 0);
                for (; i < sites.size() && sites[i].B == B; ++i) dead[sites[i].idx] = 1;
                eraseMarked(B->irBlock->instructions, dead);
            }
            sites.clear();
}

void BeladyRun::collectDropStores() {
            dropStores.clear();
            for (auto& bp : cfg.blocks) {
                CFGBlock* B = bp.get();
                if (!B->reachable || !B->irBlock) continue;
                const auto& ins = B->irBlock->instructions;
                for (size_t k = 0; k < ins.size(); ++k)
                    if (ins[k].op == OpRegistry::SPILL && deferredSet.count(ins[k].rs1))
                        dropStores[ins[k].rs1].push_back({B, k});
            }
}

// A store the walk or step 3b placed must be where the value is in its register:
// after a def or reload of it in the block, or with it held on entry. Step 3.6 can
// take away the entry residency an eviction ended; that store is then dropped here,
// and the edge into the loop carries the value's store instead.
void BeladyRun::dropUnheldStores() {
        collectDropStores();
        std::vector<Site> eraseSites;
        for (auto& [v, sites] : dropStores) {
            for (const Site& s : sites) {
                const auto& ins = s.B->irBlock->instructions;
                bool held = false;
                size_t k = s.idx;
                while (k > 0) {
                    --k;
                    if (ins[k].op != OpRegistry::SPILL && InstrAccess::getDef(ins[k]) == v) { held = true; break; }
                }
                if (!held) held = heldAtEntry(s.B, v);
                if (!held) {
                    eraseSites.push_back(s);
                    CFG_DEBUG_PRINT("BeladySpill", "  store-at-drop v%d: store in %s dropped (not held there)\n",
                                    static_cast<int>(v.num()), blockId(s.B).c_str());
                }
            }
        }
        if (!eraseSites.empty()) {
            eraseAll(eraseSites);
            collectDropStores();
        }
}

// The slot-event index (readsOf, storesOf, defsOf, phiUsesOf, spillsBySlot) and allBlocks.
void BeladyRun::indexSlotEvents() {
        for (auto& bp : cfg.blocks)
            if (bp->reachable && bp->irBlock) allBlocks.push_back(bp.get());
        for (auto& bp : cfg.blocks) {
            CFGBlock* B = bp.get();
            if (!B->reachable || !B->irBlock) continue;
            const auto& ins = B->irBlock->instructions;
            for (size_t k = 0; k < ins.size(); ++k) {
                const Instruction& I = ins[k];
                if (I.op == OpRegistry::RELOAD) {
                    if (deferredSet.count(I.rd)) readsOf[I.rd].push_back({ B, k });
                    continue;
                }
                if (I.op == OpRegistry::SPILL) {
                    if (deferredSet.count(I.rs1)) storesOf[I.rs1].push_back({ B, k });
                    spillsBySlot[I.spillSlot()].push_back({ { B, k }, I.rs1 });
                    continue;
                }
                if (I.op == OpRegistry::PHI)
                    for (size_t j = 0; j < I.callArgs.size() && j < B->predecessors.size(); ++j)
                        if (deferredSet.count(I.callArgs[j])) phiUsesOf[I.callArgs[j]].push_back({ B, j });
                const VReg d = InstrAccess::getDef(I);
                if (x64::isVirtualReg(d) && deferredSet.count(d)) defsOf[d].push_back({ B, k });
            }
        }
}

std::set<std::pair<size_t, size_t>> BeladyRun::siteSet(const std::vector<Site>& sites) {
            std::set<std::pair<size_t, size_t>> s;
            for (const Site& x : sites) s.insert({ x.B->id, x.idx });
            return s;
}

// Whether B is in L; a block connect minted, when both ends of its edge are.
bool BeladyRun::inLoopOrOnItsEdge(const LoopInfo* L, CFGBlock* B) {
            if (B->id < nOrig) return L->contains(B);
            return B->predecessors.size() == 1 && B->successors.size() == 1 &&
                   L->contains(B->predecessors[0]) && L->contains(B->successors[0]);
}

bool BeladyRun::edgeInRoots(const ForeignHoist& h, CFGBlock* Q, CFGBlock* S) {
            for (const LoopInfo* L : h.roots)
                if (inLoopOrOnItsEdge(L, Q) && inLoopOrOnItsEdge(L, S)) return true;
            return false;
}

// Over `blocks` (cfg.blocks order) with `source`'s entry state stale: the whole
// function from its entry, or -- a value with one def D -- only the blocks that
// reach one of the value's reads, stores, phi uses or drop edges without passing
// back through D. Every predecessor of such a block but D's is one too, and the def
// makes the slot stale in D's block whatever arrived, so the two solve the same
// greatest fixpoint on the blocks either one reads. The narrow form is what keeps
// the step linear: the whole-function one is values x instructions x rounds.
bool BeladyRun::analyzeOver(VReg v, const std::vector<CFGBlock*>& blocks, const CFGBlock* source,
                            const SlotEvents& evs, Plan& plan, std::string& why,
                            const ForeignHoist* hoist) {
            static const std::vector<SlotEvent> kNone;
            auto eventsOf = [&](const CFGBlock* B) -> const std::vector<SlotEvent>& {
                auto it = evs.find(B->id);
                return it == evs.end() ? kNone : it->second;
            };
            std::set<std::pair<size_t, size_t>> edgeSet;
            std::vector<std::pair<CFGBlock*, CFGBlock*>> edges;
            auto addEdge = [&](CFGBlock* Q, CFGBlock* S) {
                if (edgeSet.insert({ Q->id, S->id }).second) edges.push_back({ Q, S });
            };
            for (const DropEdge& e : dropEdgesOf[v]) {
                if (e.P->successors.size() == 1 && e.P->id < nOrig) continue;   // stored in 3b
                CFGBlock* Q = currentEdge(e.P, e.S);
                if (!Q) { why = "a drop edge no longer exists"; return false; }
                if (hoist && edgeInRoots(*hoist, Q, e.S)) continue;
                addEdge(Q, e.S);
            }
            if (hoist)
                for (const auto& [Q, S] : hoist->entryEdges) addEdge(Q, S);
            const size_t nb = cfg.numBlocks();
            // The blocks solved over, by id: a successor outside them is not this solve's.
            std::vector<char> member(nb, 0);
            for (CFGBlock* B : blocks) member[B->id] = 1;
            // Counted under PHORM_COMPILE_TIMINGS: solves, edge-repair rounds, and block visits
            // in thousands.
            std::map<std::string, uint64_t>* const tally = cfg_pass_timer::g_accum;
            if (tally) (*tally)["StoreAtDrop::Solves(1ms=1)"] += 1000000;
            for (int round = 0; round < 64; ++round) {
                if (tally) (*tally)["StoreAtDrop::Rounds(1ms=1)"] += 1000000;
                std::vector<char> in(nb, 1), out(nb, 1);
                auto edgeIn = [&](CFGBlock* Q, CFGBlock* S) -> bool {
                    return out[Q->id] || edgeSet.count({ Q->id, S->id });
                };
                // One block: the slot state after it, from the state on entry.
                auto transfer = [&](const CFGBlock* B, bool cur) -> bool {
                    for (const SlotEvent& e : eventsOf(B)) {
                        if (e.ev == SlotEv::Store) cur = true;
                        else if (e.ev == SlotEv::Stale) cur = false;
                    }
                    return cur;
                };
                // From "current everywhere" down to the greatest fixpoint, which is the same
                // whatever order the blocks are taken in (a state only ever falls). Each block
                // once, then a block again only when a predecessor's exit state fell: sweeping
                // the whole list until nothing changed took a sweep per block of the longest
                // chain, about a thousand over a 3,000-block function for each value solved
                // whole.
                std::vector<CFGBlock*> work(blocks.begin(), blocks.end());
                std::vector<char> queued(nb, 0);
                for (CFGBlock* B : blocks) queued[B->id] = 1;
                size_t visits = 0;
                for (size_t head = 0; head < work.size(); ++head) {
                    CFGBlock* B = work[head];
                    queued[B->id] = 0;
                    ++visits;
                    bool e = B != source;
                    if (e)
                        for (CFGBlock* Q : B->predecessors)
                            if (Q && Q->reachable && !edgeIn(Q, B)) { e = false; break; }
                    const bool o = transfer(B, e);
                    const bool exitFell = o != (out[B->id] != 0);
                    in[B->id] = e;
                    out[B->id] = o;
                    if (!exitFell) continue;
                    for (CFGBlock* S : B->successors)
                        if (S && member[S->id] && !queued[S->id]) { queued[S->id] = 1; work.push_back(S); }
                }
                if (tally) (*tally)["StoreAtDrop::BlockVisits(1ms=1000)"] += 1000 * visits;
                // Check every read of the slot for v against the solution.
                bool repaired = false;
                for (CFGBlock* B : blocks) {
                    bool cur = in[B->id] != 0, atHead = true;
                    for (const SlotEvent& e : eventsOf(B)) {
                        if (e.ev == SlotEv::Store) {
                            if (cur) plan.redundant.push_back({ B, e.idx });
                            cur = true;
                            atHead = false;
                        } else if (e.ev == SlotEv::Stale) {
                            cur = false;
                            atHead = false;
                        } else if (!cur) {
                            // Read where no path stored it. Stored on every edge into this
                            // block that still holds v, if the read is the block's first
                            // touch of v; otherwise the drop placement cannot serve it.
                            if (!atHead) { why = "a reload inside " + blockId(B) + " reads no store"; return false; }
                            for (CFGBlock* Q : B->predecessors) {
                                if (!Q || !Q->reachable || edgeIn(Q, B)) continue;
                                if (!heldAtExit(Q, v)) {
                                    why = "a reload at " + blockId(B) + "'s head is reached from " +
                                          blockId(Q) + " with no store and v out of a register";
                                    return false;
                                }
                                addEdge(Q, B);
                                repaired = true;
                            }
                        }
                    }
                }
                // A phi operand v on an edge where v is out of a register is read from the
                // slot (connect's entry-edge reload, SSA reconstruction's edge reload).
                for (const PhiUse& u : phiUsesOf[v]) {
                    CFGBlock* Q = u.B->predecessors[u.j];
                    if (!Q || !Q->reachable) continue;
                    if (heldAtExit(Q, v) || edgeIn(Q, u.B)) continue;
                    why = "phi operand on " + blockId(Q) + "->" + blockId(u.B) + " has no store";
                    return false;
                }
                if (repaired) { plan.redundant.clear(); continue; }
                // Solved. Keep the edge stores the solution needs, and price the plan.
                for (const auto& [Q, S] : edges) {
                    if (out[Q->id]) continue;   // the slot is already current there
                    plan.edges.push_back({ Q, S });
                    plan.cost += edgeCostOf(Q, S);
                }
                if (hoist) plan.redundant.insert(plan.redundant.end(), hoist->absent.begin(), hoist->absent.end());
                const auto red = siteSet(plan.redundant);
                for (const Site& s : dropStores[v])
                    if (!red.count({ s.B->id, s.idx })) plan.cost += freqOf(s.B);
                return true;
            }
            why = "edge repair did not converge";
            return false;
}

// v's slot events per block, in instruction order.
BeladyRun::SlotEvents BeladyRun::eventsFor(VReg v) {
            SlotEvents evs;
            for (const Site& s : readsOf[v]) evs[s.B->id].push_back({ s.idx, SlotEv::Read });
            for (const Site& s : storesOf[v]) evs[s.B->id].push_back({ s.idx, SlotEv::Store });
            for (const Site& s : defsOf[v]) evs[s.B->id].push_back({ s.idx, SlotEv::Stale });
            for (const SpillAt& sp : spillsBySlot[slotForVreg(v)])
                if (sp.value != v) evs[sp.at.B->id].push_back({ sp.at.idx, SlotEv::Stale });
            for (auto& [b, list] : evs)
                std::sort(list.begin(), list.end(),
                          [](const SlotEvent& a, const SlotEvent& c) { return a.idx < c.idx; });
            return evs;
}

bool BeladyRun::analyzeWhole(VReg v, Plan& plan, std::string& why) {
            return analyzeOver(v, allBlocks, cfg.entry, eventsFor(v), plan, why, nullptr);
}

// The blocks v's analysis reads, or nothing when the narrow form does not apply.
std::vector<CFGBlock*> BeladyRun::narrowBlocks(VReg v, const SlotEvents& evs, CFGBlock*& D) {
            const auto& defs = defsOf[v];
            if (defs.size() != 1) return {};   // rematerialised: several defs
            D = defs[0].B;
            auto dit = evs.find(D->id);
            if (dit != evs.end())
                for (const SlotEvent& e : dit->second)
                    if (e.idx < defs[0].idx && e.ev != SlotEv::Stale) return {};   // a use ahead of the def
            std::vector<char> inSet(cfg.numBlocks(), 0);
            std::vector<CFGBlock*> work;
            auto mark = [&](CFGBlock* B) {
                if (B && B->reachable && B->irBlock && !inSet[B->id]) { inSet[B->id] = 1; work.push_back(B); }
            };
            for (const Site& s : readsOf[v]) mark(s.B);
            for (const Site& s : storesOf[v]) mark(s.B);
            for (const PhiUse& u : phiUsesOf[v]) mark(u.B->predecessors[u.j]);
            for (const DropEdge& e : dropEdgesOf[v]) {
                CFGBlock* Q = currentEdge(e.P, e.S);
                if (Q) mark(Q);
            }
            mark(D);
            while (!work.empty()) {
                CFGBlock* B = work.back();
                work.pop_back();
                if (B == D) continue;
                for (CFGBlock* P : B->predecessors) mark(P);
            }
            // Reached from the entry without D: a use D does not dominate, so the entry's
            // own stale state would matter. Not expected; the whole form answers it.
            if (cfg.entry && cfg.entry != D && inSet[cfg.entry->id]) return {};
            std::vector<CFGBlock*> blocks;
            for (CFGBlock* B : allBlocks) if (inSet[B->id]) blocks.push_back(B);
            return blocks;
}

// Under PHORM_VERIFY the first kOracleChecks narrowed values of each function are
// also solved whole and compared: every function gets checked, and the check stays
// bounded where the whole form is the quadratic this narrowing avoids.
bool BeladyRun::analyze(VReg v, Plan& plan, std::string& why) {
            constexpr size_t kOracleChecks = 32;
            SlotEvents evs;
            { CFG_PASS_TIME("StoreAtDrop::eventsFor"); evs = eventsFor(v); }
            CFGBlock* D = nullptr;
            std::vector<CFGBlock*> blocks;
            { CFG_PASS_TIME("StoreAtDrop::narrowBlocks"); blocks = narrowBlocks(v, evs, D); }
            if (blocks.empty()) {
                CFG_PASS_TIME("StoreAtDrop::solveWhole");
                return analyzeOver(v, allBlocks, cfg.entry, evs, plan, why, nullptr);
            }
            bool ok = false;
            { CFG_PASS_TIME("StoreAtDrop::solveNarrow");
              ok = analyzeOver(v, blocks, D, evs, plan, why, nullptr); }
            if (verifyRecon && oracleChecks++ < kOracleChecks) {
                CFG_PASS_TIME("Verify::StoreAtDropWhole");
                Plan whole;
                std::string wwhy;
                const bool wok = analyzeWhole(v, whole, wwhy);
                auto sameSites = [](const std::vector<Site>& a, const std::vector<Site>& b) {
                    if (a.size() != b.size()) return false;
                    for (size_t i = 0; i < a.size(); ++i)
                        if (a[i].B != b[i].B || a[i].idx != b[i].idx) return false;
                    return true;
                };
                if (ok != wok || (ok && (plan.edges != whole.edges || !sameSites(plan.redundant, whole.redundant) ||
                                         plan.cost != whole.cost)))
                    phorm_verify::record("BeladySpill", std::string(fn ? fn->name.c_str() : "?"),
                                         "store-at-drop v" + std::to_string(static_cast<int>(v.num())),
                                         "the narrowed must-analysis agrees with the whole-function one",
                                         std::string("narrow ") + (ok ? "ok" : "failed (" + why + ")") +
                                             ", whole " + (wok ? "ok" : "failed (" + wwhy + ")") +
                                             "; edge stores " + std::to_string(plan.edges.size()) + " vs " +
                                             std::to_string(whole.edges.size()) + ", redundant stores " +
                                             std::to_string(plan.redundant.size()) + " vs " +
                                             std::to_string(whole.redundant.size()) + ", cost " +
                                             std::to_string(plan.cost) + " vs " + std::to_string(whole.cost));
            }
            return ok;
}

// What a store after the def costs: the def block's frequency.
double BeladyRun::defCostOf(VReg v, const DefSites& defs) {
            auto it = defs.find(v);
            return it == defs.end() ? 0.0 : freqOf(it->second.first);
}

// A moved store may run in the def's loop or one enclosing it, never in a loop the
// def is outside: block frequency is good at branch odds within a loop and poor at
// trip counts, and a store moved INTO a loop is a bet on the trip count (measured: a
// once-a-call store estimated far cheaper inside its candidate loop than it ran, 3%
// slower). An edge store runs
// at most once per traversal, so it counts as in the shallower endpoint's loop.
bool BeladyRun::enclosesOrIs(const LoopInfo* outer, const LoopInfo* inner) {
            for (const LoopInfo* l = inner; l; l = l->parent)
                if (l == outer) return true;
            return outer == nullptr;
}

const LoopInfo* BeladyRun::edgeLoop(CFGBlock* Q, CFGBlock* S) {
            const CFGBlock* P = origOf(Q);
            const LoopInfo* lp = P ? P->loop : nullptr;
            const LoopInfo* ls = S->loop;
            return enclosesOrIs(lp, ls) ? lp : ls;
}

// The outermost loops a plan's stores run in that the def (in loop `ld`) is outside.
std::vector<const LoopInfo*> BeladyRun::foreignLoops(VReg v, const Plan& plan, const LoopInfo* ld) {
            std::vector<const LoopInfo*> roots;
            auto add = [&](const LoopInfo* l) {
                const LoopInfo* root = nullptr;
                for (; l && !enclosesOrIs(l, ld); l = l->parent) root = l;
                if (root && std::find(roots.begin(), roots.end(), root) == roots.end()) roots.push_back(root);
            };
            const auto red = siteSet(plan.redundant);
            for (const Site& s : dropStores[v])
                if (!red.count({ s.B->id, s.idx })) add(s.B->loop);
            for (const auto& [Q, S] : plan.edges) add(edgeLoop(Q, S));
            return roots;
}

// A plan with stores in a loop the def is outside stores on that loop's entry edges
// instead, where v is still in its register: once per entry, from the def's side.
// Keeping the store after the def is no answer for a phi: that makes it a memory
// phi, reloaded at every use in its own loop.
bool BeladyRun::hoistOutOfForeignLoops(VReg v, const std::vector<const LoopInfo*>& roots,
                                       const LoopInfo* ld, Plan& out, std::string& why) {
            ForeignHoist h;
            h.roots = roots;
            for (const LoopInfo* L : roots)
                for (CFGBlock* P : L->header->predecessors) {
                    if (!P || !P->reachable || inLoopOrOnItsEdge(L, P)) continue;
                    if (!heldAtExit(P, v)) {
                        why = "v is out of a register on " + blockId(P) + "->" + blockId(L->header);
                        return false;
                    }
                    h.entryEdges.push_back({ P, L->header });
                }
            std::set<std::pair<size_t, size_t>> absentSet;
            for (const Site& s : dropStores[v])
                for (const LoopInfo* L : roots)
                    if (inLoopOrOnItsEdge(L, s.B)) { h.absent.push_back(s); absentSet.insert({ s.B->id, s.idx }); break; }
            auto evs = eventsFor(v);
            for (auto& [b, list] : evs)
                list.erase(std::remove_if(list.begin(), list.end(), [&, b = b](const SlotEvent& e) {
                    return e.ev == SlotEv::Store && absentSet.count({ b, e.idx });
                }), list.end());
            if (!analyzeOver(v, allBlocks, cfg.entry, evs, out, why, &h)) return false;
            if (!foreignLoops(v, out, ld).empty()) {
                why = "its entry-edge stores still run in a loop the def is outside";
                return false;
            }
            return true;
}

// Each deferred value's plan, where its drop stores run less often than the def; the rest
// join `atDef`.
std::unordered_map<VReg, BeladyRun::Plan> BeladyRun::planDropStores(VRegSet& atDef,
                                                                    const DefSites& defsNow) {
        std::unordered_map<VReg, Plan> plans;
        for (VReg v : deferredStores) {
            if (atDef.count(v)) continue;
            Plan plan;
            std::string why;
            const double defCost = defCostOf(v, defsNow);
            bool ok = analyze(v, plan, why);
            auto d = defsNow.find(v);
            const LoopInfo* ld = d != defsNow.end() ? d->second.first->loop : nullptr;
            const std::vector<const LoopInfo*> roots =
                ok && d != defsNow.end() ? foreignLoops(v, plan, ld) : std::vector<const LoopInfo*>{};
            if (ok && d == defsNow.end()) {
                ok = false;
                why = "no def";
            } else if (ok && !roots.empty()) {
                Plan hoisted;
                std::string hwhy;
                { CFG_PASS_TIME("StoreAtDrop::hoistForeign");
                  ok = hoistOutOfForeignLoops(v, roots, ld, hoisted, hwhy); }
                if (ok) {
                    CFG_DEBUG_PRINT("BeladySpill", "  store-at-drop v%d: stores out of %zu loop(s) the def is outside, onto %zu entry edge(s)\n",
                                    static_cast<int>(v.num()), roots.size(), hoisted.edges.size());
                    plan = std::move(hoisted);
                } else {
                    why = "a store would run in a loop the def is outside, and " + hwhy;
                }
            }
            if (ok && plan.cost < defCost) {
                plans.emplace(v, std::move(plan));
                continue;
            }
            atDef.insert(v);
            CFG_DEBUG_PRINT("BeladySpill", "  store-at-drop v%d: kept after def (%s)\n", static_cast<int>(v.num()),
                            ok ? "the drop stores run as often" : why.c_str());
        }
        // The operands of every memory phi are read from their own slots on the edge, which
        // only a store after the def keeps current; and an operand that is itself a phi
        // becomes a memory phi in turn.
        for (bool changed = true; changed; ) {
            changed = false;
            for (auto& bp : cfg.blocks) {
                if (!bp->reachable || !bp->irBlock) continue;
                for (const Instruction& I : bp->irBlock->instructions) {
                    if (I.op != OpRegistry::PHI) break;
                    const bool memPhi = spilled.count(I.rd) && (!deferredSet.count(I.rd) || atDef.count(I.rd));
                    if (!memPhi) continue;
                    for (VReg a : I.callArgs) {
                        if (!plans.count(a)) continue;
                        plans.erase(a);
                        atDef.insert(a);
                        changed = true;
                        CFG_DEBUG_PRINT("BeladySpill",
                            "  store-at-drop v%d: kept after def (an operand of memory phi v%d)\n",
                            static_cast<int>(a.num()), static_cast<int>(I.rd.num()));
                    }
                }
            }
        }
        return plans;
}

// Commit. Erasures first, highest index first per block, then insertions.
void BeladyRun::commitDropStores(const std::unordered_map<VReg, Plan>& plans,
                                 const DefSites& defsNow) {
        std::vector<Site> eraseSites;
        for (VReg v : deferredStores) {
            auto pit = plans.find(v);
            if (pit == plans.end()) {
                for (const Site& s : dropStores[v]) eraseSites.push_back(s);
                continue;
            }
            for (const Site& s : pit->second.redundant) eraseSites.push_back(s);
        }
        eraseAll(eraseSites);

        // Stores after the def first, where step 3 would have put them, from positions read
        // after the erasures above; then the edge stores, which only add at block heads,
        // block tails, or in blocks of their own.
        const DefSites defsAfterErase = firstDefSites();
        PendingStores atDefStores;
        for (VReg v : deferredStores) {
            recordSpill(classifyVreg(v, fn));
            if (plans.count(v)) continue;
            auto it = defsAfterErase.find(v);
            if (it == defsAfterErase.end())
                throw std::runtime_error("BeladySpill: deferred store of v" + std::to_string(static_cast<int>(v.num())) +
                                         " has no def");
            CFGBlock* db = it->second.first;
            atDefStores[db].push_back({ storeAfterDefAt(db, it->second.second), defStoreOf(v) });
        }
        insertPending(atDefStores);

        bool mintedStoreBlocks = false;
        std::map<std::pair<size_t, size_t>, EdgeCode> storeEdgeCode;
        for (VReg v : deferredStores) {
            auto pit = plans.find(v);
            if (pit == plans.end()) continue;
            const Instruction st = slotStoreOf(v);
            CFG_DEBUG_PRINT("BeladySpill",
                "  store-at-drop v%d: %zu edge store(s), cost %.4g against the def's %.4g\n",
                static_cast<int>(v.num()), pit->second.edges.size(), pit->second.cost, defCostOf(v, defsNow));
            for (const auto& [Q, S] : pit->second.edges) {
                auto& qi = Q->irBlock->instructions;
                if (Q->id >= nOrig) {
                    qi.insert(qi.begin(), st);                      // ahead of connect's code
                } else if (S->predecessors.size() == 1) {
                    auto& si = S->irBlock->instructions;            // ahead of connect's code
                    si.insert(si.begin() + static_cast<ptrdiff_t>(cfgAfterPhis(*S->irBlock)), st);
                } else if (Q->successors.size() == 1) {
                    // Only a repair edge reaches here (a drop edge out of a one-successor
                    // block was stored in 3b): v is resident INTO S, so a store after
                    // connect's tail reloads lengthens nothing.
                    qi.insert(qi.begin() + static_cast<ptrdiff_t>(tailInsertPos(Q->irBlock)), st);
                } else {
                    EdgeCode& e = storeEdgeCode[{ Q->id, S->id }];
                    e.pred = Q;
                    e.succ = S;
                    e.code.push_back(st);
                }
            }
        }
        std::vector<EdgeInsertion> storesOnEdges;
        for (auto& [key, e] : storeEdgeCode) storesOnEdges.push_back({ e.pred, e.succ, e.code });
        const std::vector<EdgeInsertResult> storesPlaced = insertOnEdges(cfg, storesOnEdges, "spill.store");
        for (size_t i = 0; i < storesOnEdges.size(); ++i) {
            if (!storesPlaced[i].at)
                throw std::runtime_error(std::string("BeladySpill: cannot place a store on edge ") +
                                         blockId(storesOnEdges[i].pred) + "->" +
                                         blockId(storesOnEdges[i].succ));
            mintedStoreBlocks |= storesPlaced[i].split;
        }
        if (mintedStoreBlocks) am.invalidate(ChangeKind::Cfg);
}

// Step 5: SSA reconstruction over the spilled subset, and the slot-written check.
// A split recomputes v right after a call, and reconstruction renames the uses the recompute
// dominates. When none is left on the original name (v was read only after the call), its
// def is dead: `cvtsi2sd x138, v128; call heavy; cvtsi2sd x150, v128` keeps the first
// conversion for nothing. DCE's rule (a virtual def, no side effects, no uses), over the ops
// a split recomputes, to a fixpoint: a dead copy can leave its source dead.
void BeladyRun::dropDeadSplitOriginals() {
    for (bool changed = true; changed;) {
        changed = false;
        std::unordered_map<VReg, size_t> uses;
        for (auto& b : cfg.blocks) {
            if (!b->reachable || !b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions) {
                VRegList us;
                InstrAccess::getUses(in, us);
                for (VReg u : us) ++uses[u];
            }
        }
        for (auto& b : cfg.blocks) {
            if (!b->reachable || !b->irBlock) continue;
            auto& ins = b->irBlock->instructions;
            const size_t before = ins.size();
            ins.erase(std::remove_if(ins.begin(), ins.end(), [&](const Instruction& in) {
                const VReg d = InstrAccess::getDef(in);
                if (d == NO_REG || !x64::isVirtualReg(d) || uses.count(d) ||
                    InstrAccess::hasSideEffects(in.op) || !isRematFromLiveCandidate(in, fn))
                    return false;
                CFG_DEBUG_PRINT("BeladySpill", "  split leaves %s dead\n", renderInstr(in).c_str());
                return true;
            }), ins.end());
            changed |= ins.size() != before;
        }
    }
}

void BeladyRun::reconstructAndCheck() {
    // ---- step 5: SSA reconstruction over the spilled subset ------------
    //
    // Steps 1-4 leave the IR non-strict (RELOAD reuses the original SSA
    // name, giving the value multiple defs). Step 5 splits each spilled
    // live range at SPILL/RELOAD boundaries so post-spill liveness is
    // accurate and chordal coloring's omega-clique check works, using the
    // `placePhisAtIDF + renameDominatorTree` primitives in
    // `ssa_rename.{h,cpp}`.
    { CFG_PASS_TIME("Ssa::Belady::Reconstruct");
      spiller.ssaReconstruct(cfg, am, verifyRecon ? &freshToOrig : nullptr); }

    // Non-vacuity test: deliberately corrupt the reconstructed IR so the verifier
    // MUST fire. INJECT=swap swaps rs1<->rs2 of genuine instrs (any whose two
    // operands carry different values is now a per-position wrong wiring);
    // INJECT=phi reverses a phi's operands (a per-edge wrong-epoch routing).
    if (verifyRecon) {
        static const std::string inj = kReconInject.asStr();
        if (inj == "swap") {
            for (auto& blk : cfg.blocks) {
                if (!blk->reachable) continue;
                for (auto& in : blk->irBlock->instructions) {
                    if (in.op == OpRegistry::PHI || in.op == OpRegistry::SPILL || in.op == OpRegistry::RELOAD ||
                        isRegToRegMove(in.op)) continue;
                    if (x64::isVirtualReg(in.rs1) && x64::isVirtualReg(in.rs2) && in.rs1 != in.rs2)
                        std::swap(in.rs1, in.rs2);
                }
            }
        } else if (inj == "phi") {
            for (auto& blk : cfg.blocks) {
                if (!blk->reachable) continue;
                for (auto& in : blk->irBlock->instructions) {
                    if (in.op != OpRegistry::PHI) break;
                    if (in.callArgs.size() == 2 && in.callArgs[0] != in.callArgs[1]) {
                        std::swap(in.callArgs[0], in.callArgs[1]);
                        break;
                    }
                }
            }
        }
    }

    // PHORM_VERIFY: reconstruction-equivalence against the PRE-SPILL ground truth.
    if (verifyRecon)
        verifyReconstructionEquivalence(cfg, preSpillIr, freshToOrig, "post-recon");
    if (numCallSplits > 0) dropDeadSplitOriginals();

    // ---- consistency check: every RELOAD's slot is written on every path to
    //      it. A store after the def meets that by dominating the reload; the
    //      stores step 4b places where a value leaves its register meet it path
    //      by path with none dominating, so the test is a must-analysis, not
    //      dominance. A violation means the post-spill IR reads garbage
    //      (PHORM_VERIFY's spill-slot-value check also asks WHICH value).
    //
    //      Entry-live-in spilled vregs have NO SPILL in the IR --
    //      cc_lowering writes their slot at entry from the incoming
    //      paramReg/StackParam slot. Those slots (recorded in
    //      `entryLiveInSpillSlots_`) count as written on entry.
    //
    //      A verifier check, so it runs under PHORM_VERIFY and a violation is a finding
    //      (unconditional, it can cost a quarter of the spiller on a function with
    //      hundreds of loops). ----
    tempPhase.reset(); tempPhase.emplace("Belady::J.tail");   // TEMP-BELADY-PHASES
    if (verifyRecon) {
        CFG_PASS_TIME("Verify::ReloadSlotWritten");
        size_t nslots = 0;
        auto widen = [&](int32_t slot) {
            if (slot < 0)
                throw std::logic_error("BeladySpill: a spill slot below zero in " +
                                       std::string(fn ? fn->name.c_str() : "?"));
            nslots = std::max(nslots, static_cast<size_t>(slot) + 1);
        };
        for (auto& [orig, slot] : entryLiveInSpillSlots_) { (void)orig; widen(slot); }
        // Each block's own SPILLs, once: out = in | written.
        std::vector<std::vector<int32_t>> spillsIn(cfg.numBlocks());
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (const Instruction& I : blk->irBlock->instructions)
                if (I.op == OpRegistry::SPILL || I.op == OpRegistry::RELOAD) {
                    widen(I.spillSlot());
                    if (I.op == OpRegistry::SPILL) spillsIn[blk->id].push_back(I.spillSlot());
                }
        }
        BitVector entryWritten(nslots);
        for (auto& [orig, slot] : entryLiveInSpillSlots_) { (void)orig; entryWritten.set(slot); }
        // Slots written on every path into / out of each block; `reached` false = no
        // path from entry has been seen yet (the meet's top).
        std::vector<BitVector> writtenIn(cfg.numBlocks(), BitVector(nslots));
        std::vector<BitVector> writtenOut(cfg.numBlocks(), BitVector(nslots));
        std::vector<bool> reached(cfg.numBlocks(), false);
        const std::vector<CFGBlock*> order = cfg.reversePostOrder();
        for (bool changed = true; changed; ) {
            changed = false;
            for (CFGBlock* b : order) {
                if (!b->reachable) continue;
                bool any = b == cfg.entry;
                BitVector w = any ? entryWritten : BitVector(nslots);
                for (CFGBlock* p : b->predecessors) {
                    if (!p || !p->reachable || !reached[p->id]) continue;
                    if (!any) { w = writtenOut[p->id]; any = true; continue; }
                    w &= writtenOut[p->id];
                }
                if (!any) continue;
                BitVector o = w;
                for (int32_t s : spillsIn[b->id]) o.set(s);
                if (!reached[b->id] || !(writtenIn[b->id] == w) || !(writtenOut[b->id] == o)) {
                    reached[b->id] = true;
                    writtenIn[b->id] = std::move(w);
                    writtenOut[b->id] = std::move(o);
                    changed = true;
                }
            }
        }
        for (CFGBlock* b : order) {
            if (!b->reachable || !reached[b->id]) continue;
            BitVector w = writtenIn[b->id];
            const auto& ins = b->irBlock->instructions;
            for (size_t i = 0; i < ins.size(); ++i) {
                if (ins[i].op == OpRegistry::SPILL) { w.set(ins[i].spillSlot()); continue; }
                if (ins[i].op != OpRegistry::RELOAD) continue;
                const int32_t slot = ins[i].spillSlot();
                if (!w.test(slot))
                    phorm_verify::record("BeladySpill", std::string(fn ? fn->name.c_str() : "?"),
                                         blockId(b) + "@" + std::to_string(i),
                                         "every RELOAD's slot is written on every path to it",
                                         "RELOAD v" + std::to_string(static_cast<int>(ins[i].rd.num())) + " slot " +
                                             std::to_string(slot) + " is reached on a path with "
                                             "no SPILL to the slot");
            }
        }
    }
}

static void copyThenSpillResidentParams(CFG& cfg, Function* fn,
                                        std::unordered_map<VReg, int32_t>& entryLiveInSpillSlots);
static void verifyPostReconStrictSsa(CFG& cfg);

// ============================================================================
// Step 5 -- SSA reconstruction over the spilled subset, run inside
// BeladySpiller::run.
// ============================================================================
//
// A vreg is "spilled" iff some SPILL or RELOAD names it (or it has
// multiple non-phi defs from rematerialization). For each spilled
// vreg, collect its def-blocks (original def + each RELOAD site),
// seed entry as an implicit def-block when the vreg is a live-in
// param/hidden-ret-ptr, place phis at the IDF of those def-block sets
// (pruned to live-in to avoid spurious back-edge phis at loop
// headers — see Choi-Cytron-Lengauer), and Cytron-rename so each
// pre-spill range and each post-reload range gets a distinct SSA
// name. Non-spilled vregs pass through unchanged (their rename
// stacks stay empty; renameField is a no-op).
//
// Pre: ReachabilityAnalysis + DominanceAnalysis computed on `cfg`
// AFTER step 4's IR mutations. We invalidate first because steps 2-4
// inserted SPILL/RELOAD/PHI instructions that the prior fetches don't
// reflect.
// ============================================================================
void BeladySpiller::ssaReconstruct(CFG& cfg, AnalysisManager& am,
                                   VRegToVReg* freshToOrig) {
    numPhisInsertedRename_ = 0;
    numFreshNames_ = 0;
    numSpilledVregs_ = 0;

    Function* fn = cfg.function;
    if (!fn) return;
    const size_t numBlocks = cfg.numBlocks();
    if (numBlocks == 0) return;

    // Steps 2-4 inserted SPILL/RELOAD instructions into existing blocks
    // (no block/edge change -- critical edges were pre-split), so this is an
    // Instrs-only mutation : dominance / reachability / RegionMap survive,
    // only liveness-class analyses rebuild.
    am.invalidate(ChangeKind::Instrs);
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);

    // ---- step 0: identify the spilled subset ----------------------------
    VRegSet spilled;
    // VRegToU32 : count semantic (0 = no defs), pre-sized to numVars.
    VRegToU32 nonPhiDefCount(computeMaxVReg(cfg) + 1, 0u);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& instr : blk->irBlock->instructions) {
            if (instr.op == OpRegistry::RELOAD &&
                x64::isVirtualReg(instr.rd)) {
                spilled.insert(instr.rd);
            } else if (instr.op == OpRegistry::SPILL &&
                       x64::isVirtualReg(instr.rs1)) {
                spilled.insert(instr.rs1);
            }
            // Rematerialization gives a vreg several non-phi defs (its
            // original + each recompute site) — non-strict SSA, same
            // failure mode. (Spilled+reloaded values land here via their
            // RELOAD defs; harmless dedup.)
            if (instr.op != OpRegistry::PHI) {
                const VReg d = InstrAccess::getDef(instr);
                if (x64::isVirtualReg(d)) {
                    size_t di = d.num();
                    if (di < nonPhiDefCount.size() &&
                        ++nonPhiDefCount[di] >= 2)
                        spilled.insert(d);
                }
            }
        }
    }
    numSpilledVregs_ = static_cast<uint32_t>(spilled.size());
    if (spilled.empty()) return;

    CFG_DEBUG_PRINT("BeladySpill[E2]",
                    "%s: %zu spilled vregs to re-rename\n",
                    fn->name.c_str(), spilled.size());

    // ---- step 1: collect def-blocks, restricted to the spilled subset ----
    // Dense std::vector<BitVector> indexed by VReg ; only spilled vregs get
    // a non-empty slot (a non-spilled vreg's slot stays size 0).
    std::vector<BitVector> defBlocks(computeMaxVReg(cfg) + 1);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& instr : blk->irBlock->instructions) {
            const VReg def = InstrAccess::getDef(instr);
            if (!x64::isVirtualReg(def)) continue;
            if (!spilled.count(def)) continue;
            markDefBlock(defBlocks, def, blk->id, numBlocks);
        }
    }

    // Implicit-def seeds for spilled vregs that are live-in to entry
    // (parameters and the hidden return pointer arrive via the ABI and
    // have no IR-level def because CC-lowering runs AFTER this pipeline).
    // Without an entry-block implicit def, a SPILL at the top of entry
    // would read an unrenamed name and the pre-spill live range would
    // never get split — chordal coloring would still see the original
    // clique. Update Function::paramVirtRegs / hiddenRetPtrVReg in
    // lockstep so CC-lowering emits the COPY into the renamed name.
    auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!liveness || liveness->numVars == 0) return;
    const RegionalLivenessResult* regional = liveness->regionalIfEnabled(cfg, am);

    // When a spilled param is renamed, ALSO publish
    // `fn->spilledParamSlots[fresh] = FrameSlotId{Spill, slot}` so
    // cc_lowering can recognize the spilled param and emit the direct
    // slot-store (instead of the usual COPY paramVreg, paramReg). The
    // slot index comes from step 3's `entryLiveInSpillSlots_` mapping,
    // which is keyed by the pre-rename name.
    auto publishParamSpillSlot = [this, fn](VReg orig, VReg fresh) {
        auto it = entryLiveInSpillSlots_.find(orig);
        if (it == entryLiveInSpillSlots_.end()) return;
        fn->spilledParamSlots[fresh] =
            makeFrameSlot(FrameSlotKind::Spill,
                          static_cast<uint32_t>(it->second));
    };

    std::unordered_map<VReg, std::function<void(VReg)>> paramUpdaters;
    for (size_t i = 0; i < fn->paramVirtRegs.size(); ++i) {
        VReg orig = fn->paramVirtRegs[i];
        if (!x64::isVirtualReg(orig)) continue;
        paramUpdaters[orig] = [fn, i, orig, publishParamSpillSlot](VReg fresh) {
            fn->paramVirtRegs[i] = fresh;
            publishParamSpillSlot(orig, fresh);
        };
    }
    if (x64::isVirtualReg(fn->hiddenRetPtrVReg)) {
        VReg origHidden = fn->hiddenRetPtrVReg;
        paramUpdaters[origHidden] = [fn, origHidden, publishParamSpillSlot](VReg fresh) {
            fn->hiddenRetPtrVReg = fresh;
            publishParamSpillSlot(origHidden, fresh);
        };
    }
    // Clear stale entries from a prior invocation so a previously
    // spilled param that this run leaves register-resident doesn't
    // poison cc_lowering with a phantom slot.
    fn->spilledParamSlots.clear();

    std::vector<ImplicitDefSeed> implicitDefs;
    auto entryAliveAt = [&](VReg v) -> bool {
        if (v.num() >= liveness->numVars) return false;
        return isLiveVReg(*liveness, regional, cfg.entry, 0, v);
    };
    for (VReg v : spilled) {
        if (v.num() >= liveness->numVars) continue;
        if (!entryAliveAt(v)) continue;
        markDefBlock(defBlocks, v, cfg.entry->id, numBlocks);
        auto pu = paramUpdaters.find(v);
        std::function<void(VReg)> updater =
            (pu != paramUpdaters.end()) ? pu->second : std::function<void(VReg)>();
        implicitDefs.push_back({v, std::move(updater)});
        CFG_DEBUG_PRINT("BeladySpill[E2]",
            "implicit-def seed: spilled v%d is live-in to entry%s\n",
            static_cast<int>(v.num()), (pu != paramUpdaters.end()) ? " (param)" : "");
    }

    // ---- step 2: place phis at the IDF, pruned to live-in ----------------
    // [BH-4.4.2] mandatory post-spill SSA
    // reconstruction: phi at the IDF of the def + reload set, Sastry-Ju rename.
    //
    // Without pruning, a spilled per-iteration update (def in body,
    // RELOAD in latch) has its IDF reach the loop header via the back
    // edge, so a spurious header phi is placed — but it's dead on entry
    // (the loop-carried phi already merges on the back edge). That
    // spurious phi survives, forces a garbage entry-edge slot reload,
    // and occupies an XMM across the loop. `liveness` was fetched above
    // on the pre-rename IR; still valid (no mutation since).
    auto liveInGate = phiLiveInGate(liveness.get(), regional);
    PhiPlacement phiPlacement = placePhisAtIDF(cfg, defBlocks, liveInGate);
    numPhisInsertedRename_ = phiPlacement.numPhisPlaced;

    // ---- step 3: Cytron-rename gated on the spilled subset --------------
    // The rename's own minter. It is a SECOND one for this pass (the remat path in
    // `run` holds the first), and that is safe only because it is seeded here: every
    // remat clone `run` emitted is already spliced into the IR by now, so the rescan
    // sees those names. It is also NOT hoistable to a shared one, because
    // `ssaReconstruct` is a separate member the pass calls into, and threading a
    // minter through would outlive the rescan point that makes this correct.
    VRegMinter minter(cfg);

    auto isParticipating = [&spilled](VReg v) {
        return spilled.count(v) > 0;
    };
    // Class inheritance is the minter's job now; this callback exists ONLY for the
    // provenance the reconstruction-equivalence verifier needs -- every fresh name
    // maps back to the pre-rename (post-spill, name-reused = original) vreg it
    // reconstructs. That is the STABLE identity remat/spill insertion can't break
    // (positional ordinals can -- remat inserts genuine MOV_RIs).
    auto noteFresh = [&](VReg orig, VReg fresh) {
        if (freshToOrig) (*freshToOrig)[fresh] = orig;
    };

    RenameResult rr = renameDominatorTree(cfg, phiPlacement, minter,
                                          isParticipating, noteFresh,
                                          implicitDefs);
    numFreshNames_ = rr.numFreshNames;

    // Bridge: publish spilledParamSlots for params deferred in step 3 that
    // the implicit-def seed above did NOT cover. The seed only renames+publishes
    // params still LIVE-IN to entry post-spill; a param whose post-spill def
    // is its own RELOAD (e.g. a high-arity stack-passed param read once) is
    // no longer entry-live-in, so the seed skips it and its param updater
    // never fires. Left unpublished, RegRewrite drops paramVirtRegs[i] to
    // NO_REG and cc_lowering emits no home store -- every reload then reads an
    // unwritten slot. A non-seeded param keeps
    // its original (un-renamed) vreg, which is still the entryLiveInSpillSlots_
    // key, so publish directly. Seeded params already have an entry (keyed by
    // their fresh name) and are skipped by the count() guard.
    auto bridgeDeferredParam = [&](VReg pv) {
        if (!x64::isVirtualReg(pv) || fn->spilledParamSlots.count(pv)) return;
        auto it = entryLiveInSpillSlots_.find(pv);
        if (it == entryLiveInSpillSlots_.end()) return;
        fn->spilledParamSlots[pv] =
            makeFrameSlot(FrameSlotKind::Spill,
                          static_cast<uint32_t>(it->second));
        CFG_DEBUG_PRINT("BeladySpill[E2]",
            "  bridge: spilledParamSlots[v%d] = Spill slot %d "
            "(step-3 deferred, not [E2]-seeded)\n",
            static_cast<int>(pv.num()), (int)it->second);
    };
    for (VReg pv : fn->paramVirtRegs) bridgeDeferredParam(pv);
    bridgeDeferredParam(fn->hiddenRetPtrVReg);

    copyThenSpillResidentParams(cfg, fn, entryLiveInSpillSlots_);

    CFG_DEBUG_PRINT("BeladySpill[E2]",
                    "%s: spilled=%zu phis_inserted=%u fresh_names=%u "
                    "edge_reloads=%u\n",
                    fn->name.c_str(), spilled.size(),
                    numPhisInsertedRename_, numFreshNames_, rr.numEdgeReloads);

    // DIAG: full post-Belady IR -- shows whether the
    // carried phis are SPILL'd (markers on phi rds), and what the peeled entry
    // block holds at its tail. Filter by function name like DUMP_ALLOC_IN.
    static const std::string dumpPostBelady = kDumpPostBelady.asStr();
    dumpRawIrIfNamed(cfg, "POST_BELADY", dumpPostBelady);

    if (phorm_verify::enabled()) verifyPostReconStrictSsa(cfg);
}

    // ---- copy-then-spill fallback for params with a RESIDENT use ----------
    // The store-without-copy fold (spilledParamSlots: cc_lowering writes the
    // incoming physreg straight to the slot and emits NO register COPY) is only
    // sound when EVERY use of the param goes through a RELOAD — its colour-
    // register is never written. Loop rotation can leave a DIRECT use of the
    // post-rename param name (e.g. the guard's `CMP i,n` in the entry block, or
    // resident `IMUL`/`MOV` uses on a no-reload path), which would read that
    // unwritten register (works only by luck while the ABI reg still holds it).
    //
    // Production (LLVM/GCC) never skips the register def: a param is COPY'd to a
    // vreg at entry and spilled normally; the bare-store is a fold applied only
    // when the register has no resident use. Mirror that: for any spilled param
    // with a surviving direct use, UN-publish its slot (so cc_lowering emits the
    // ordinary `COPY paramVreg,paramReg`) and insert an explicit
    // `SPILL paramVreg,slot` at entry -- cc_lowering places the COPY directly
    // before that SPILL, so the register is written for the resident uses and
    // the slot for the reloaded ones (the hidden return pointer included).
static void copyThenSpillResidentParams(CFG& cfg, Function* fn,
                                        std::unordered_map<VReg, int32_t>& entryLiveInSpillSlots) {
    if (fn && !fn->spilledParamSlots.empty() && cfg.entry && cfg.entry->irBlock) {
        VRegSet residentParam;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (auto& instr : blk->irBlock->instructions) {
                VRegList us;
                InstrAccess::getUses(instr, us);
                for (VReg u : us)
                    if (fn->spilledParamSlots.count(u)) residentParam.insert(u);
            }
        }
        InstrVec entrySpills;
        for (VReg pv : residentParam) {
            auto sit = fn->spilledParamSlots.find(pv);
            if (sit == fn->spilledParamSlots.end()) continue;
            const int32_t slot = static_cast<int32_t>(frameSlotIndex(sit->second));
            fn->spilledParamSlots.erase(sit);   // → cc_lowering takes the COPY path
            // This param is no longer deferred to cc_lowering — it now has a
            // materialized SPILL. Drop it from the deferred map (keyed by the
            // pre-rename vreg; the slot index uniquely links the two) so the
            // spill accounting `numSpills == #SPILL-instrs + #deferred` holds.
            for (auto eit = entryLiveInSpillSlots.begin();
                 eit != entryLiveInSpillSlots.end(); ++eit) {
                if (eit->second == slot) { entryLiveInSpillSlots.erase(eit); break; }
            }
            entrySpills.push_back(Instr::spill(pv, slot));
            CFG_DEBUG_PRINT("BeladySpill[E2]",
                "  copy-then-spill: param v%d has a resident use → "
                "entry SPILL + cc_lowering COPY (slot=%d)\n", static_cast<int>(pv.num()), slot);
        }
        if (!entrySpills.empty()) {
            auto& ins = cfg.entry->irBlock->instructions;
            size_t at = std::min(afterEntryPrologue(cfg.entry->irBlock), ins.size());
            for (auto& sp : entrySpills)
                ins.insert(ins.begin() + at, std::move(sp));
        }
    }
}

// PHORM_VERIFY: strict-SSA dominance check on the JUST-reconstructed IR
// (before CssaIsolate / coloring). Splits "step 5's rename left a non-strict use"
// (fires HERE) from "a later pass introduced it" (clean here, fires only at
// post-coloring). A single-def virtual whose def-block does not dominate a
// non-phi use-block is a reconstruction escape -> the interference graph's
// strict-SSA liveness will under-compute it.
static void verifyPostReconStrictSsa(CFG& cfg) {
    const Function* fn = cfg.function;
        CFG_PASS_TIME("Verify::BeladyPostRecon");
        std::unordered_map<VReg, CFGBlock*> defBlk;
        std::unordered_set<VReg> multiDef;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (auto& in : blk->irBlock->instructions) {
                VReg d = InstrAccess::getDef(in);
                if (!x64::isVirtualReg(d)) continue;
                if (!defBlk.emplace(d, blk.get()).second) multiDef.insert(d);
            }
        }
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (auto& in : blk->irBlock->instructions) {
                if (in.op == OpRegistry::PHI) continue;   // phi uses are per-edge
                VRegList us; InstrAccess::getUses(in, us);
                for (VReg u : us) {
                    if (!x64::isVirtualReg(u) || multiDef.count(u)) continue;
                    auto it = defBlk.find(u);
                    if (it == defBlk.end()) continue;     // undefined: other checks catch
                    if (!DominanceAnalysis::dominates(it->second, blk.get()))
                        fprintf(stderr, "[POST-RECON-NONSTRICT] %s: use of v%d at "
                                "%s NOT dominated by its def in %s\n",
                                fn ? fn->name.c_str() : "?", static_cast<int>(u.num()),
                                blockId(blk.get()).c_str(),
                                blockId(it->second).c_str());
                }
            }
        }
}



// ============================================================================
// sinkSpillsToDef -- see belady_spill.h for the rationale and the soundness note
// ============================================================================
// See belady_spill.h for the shape being targeted and why the payoff is
// pressure relief rather than the fold itself.
void computeMemPinCandidates(CFG& cfg, VRegSet& out, MemPinCandidates* classesOut) {
    out.clear();
    if (classesOut) {
        classesOut->members.clear();
        classesOut->repOf.clear();
        classesOut->byRep.clear();
    }
    static const bool memPinVars = kMemPinVars.asBool();
    static const int memPinMax = kMemPinMax.asInt();
    Function* fn = cfg.function;
    if (!memPinVars || !fn) return;

    // Phi/COPY congruence classes: one accumulating variable is one class
    // however many SSA names it wears. Shared with the cost model in run();
    // see buildCongruenceClasses for why both need the SAME classes.
    // Classes plus which loops update them in place, from the shared helper --
    // the across-call victim rank consumes the same two maps.
    std::unordered_map<VReg, VReg> parent;
    std::unordered_map<VReg, std::unordered_set<const LoopInfo*>> updateLoops;
    computeInLoopUpdateClasses(cfg, parent, updateLoops);
    auto find = [&](VReg v) -> VReg {
        auto it = parent.find(v);
        return it == parent.end() ? v : it->second;
    };

    // A class is disqualified by any def that is not a foldable self-update, or
    // by any use outside the class's own phis and self-updates.
    // Reason per rejected class, not just a count, so the trace says which
    // condition fired.
    std::unordered_map<VReg, const char*> bad;
    std::unordered_map<VReg, std::vector<VReg>> members;
    for (auto& [v, r] : parent) members[r].push_back(v);

    // Which loop each class is updated in. A read OUTSIDE that loop (the
    // epilogue `return a0+a1+...` that every accumulator has) costs one reload
    // and is fine; a read INSIDE it (e.g. an accumulator feeding a call's
    // arguments every iteration) is what makes memory residency lose. Treating
    // any read as fatal would reject nearly every class, since the epilogue read
    // alone is enough.
    // Loops that contain a full-clobber call. A memory-resident accumulator pays
    // a store-to-load forward on its per-iteration dependency, and that only
    // pays for itself where the loop has latency to hide it behind (measured: a
    // win with a non-inlined call in the hot loop, a regression in a tight
    // scalar loop with nothing to hide behind).
    //
    // This is a PROXY for profitability, not a model of it. The principled test
    // is "pin only what the spiller would spill anyway", which needs the spilled
    // set (not exposed) and snapshot/restore of the IR plus Function state.
    std::unordered_set<const LoopInfo*> loopsWithCall;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock || !blk->loop) continue;
        for (const Instruction& I : blk->irBlock->instructions)
            if (InstrAccess::isFullClobberCall(I.op)) { loopsWithCall.insert(blk->loop); break; }
    }

    auto classOf = [&](VReg v) -> VReg {
        return (x64::isVirtualReg(v) && parent.count(v)) ? find(v) : NO_REG;
    };

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& I : blk->irBlock->instructions) {
            if (I.op == OpRegistry::PHI) continue;
            const VReg d = InstrAccess::getDef(I);
            VRegList uses;
            InstrAccess::getUses(I, uses);
            const VReg dClass = classOf(d);
            MemDestAlu md{};
            const bool foldable = memDestAluFor(I.op, md);

            // A COPY inside the class is web plumbing, not a real update, so it
            // neither qualifies nor disqualifies.
            if (InstrAccess::copySource(I) != NO_REG &&
                dClass != NO_REG && classOf(I.rs1) == dClass) continue;

            // Two-address IR: rd is the accumulator being read AND written, so
            // this is the self-update test -- not a search of the use list.
            const bool selfUpdate = isReadModifyWrite(I.op);

            for (VReg u : uses) {
                const VReg uc = classOf(u);
                if (uc == NO_REG) continue;
                if (uc == dClass && foldable) continue;      // the class's own fold
                // Any non-update read INSIDE A LOOP forces the value back into a
                // register every iteration, and that added load is what makes
                // pinning lose (measured: the instruction saving is about the
                // same where it wins and where it loses; the loads differ).
                //
                // Not compared against the update's own LoopInfo by pointer: that
                // would let reads from a sibling or enclosing loop through, and
                // those are per-iteration reloads just the same.
                if (blk->loop) bad.emplace(uc, "read-in-a-loop");
            }
            // A def in the class that is not a foldable self-update (a plain
            // MOV, a call result) leaves no way to update it in place.
            // A def that is not a foldable self-update only disqualifies the
            // class if it is INSIDE the loop the class is updated in. Outside
            // it, it is the variable's one-time initialiser (`a0 = 1`, a MOV_RI
            // in entry) and simply becomes a store to the slot.
            if (dClass != NO_REG && (!selfUpdate || !foldable)) {
                auto lit = updateLoops.find(dClass);
                if (lit != updateLoops.end() && lit->second.count(blk->loop))
                    bad.emplace(dClass, opToString(I.op));   // name the offender
            }
        }
    }

    // Params and the hidden return pointer arrive in registers; the spiller's
    // `unspillable` already overrides forcedSpill, but excluding them here keeps
    // the reported candidate set honest.
    for (VReg pv : fn->paramVirtRegs)
        if (x64::isVirtualReg(pv) && parent.count(pv)) bad.emplace(find(pv), "param");
    if (x64::isVirtualReg(fn->hiddenRetPtrVReg) && parent.count(fn->hiddenRetPtrVReg))
        bad.emplace(find(fn->hiddenRetPtrVReg), "hidden-ret-ptr");

    size_t classes = 0;
    std::unordered_map<std::string, int> why;
    for (auto& [rep, vs] : members) {
        auto b = bad.find(rep);
        if (b != bad.end()) { ++why[b->second]; continue; }
        // POSITIVE requirement, not just the absence of disqualifiers: the class
        // must actually be updated in place inside a loop. A value only READ in
        // the loop (a transit value) has no fused update to gain and would
        // simply be reloaded at every use -- yet it passes every negative test
        // vacuously.
        auto lit = updateLoops.find(rep);
        if (lit == updateLoops.end()) { ++why["no-in-loop-update"]; continue; }
        bool inLoop = false, hidden = false;
        for (const LoopInfo* L : lit->second) {
            if (!L) continue;
            inLoop = true;
            if (loopsWithCall.count(L)) hidden = true;
        }
        if (!inLoop) { ++why["update-not-in-a-loop"]; continue; }
        if (!hidden) { ++why["no-call-to-hide-the-round-trip"]; continue; }
        // BUDGET (`mem-pin-max`). Every test above is a QUALIFICATION -- can
        // this class live in memory -- and none of them asks HOW MANY should.
        // So every qualifying accumulator would be pinned (more than gcc keeps
        // in memory, measured), and a pinned class pays a memory
        // read-modify-write every iteration, the most expensive residency
        // there is.
        //
        // A count cap is deliberately crude. The principled test is "pin only
        // what the spiller would spill anyway", which needs the spilled set and
        // snapshot/restore of the IR -- see loopsWithCall above. This measures
        // whether fewer pins is the right DIRECTION.
        if (memPinMax >= 0 && classes >= static_cast<size_t>(memPinMax)) {
            ++why["over-mem-pin-max"];
            continue;
        }
        ++classes;
        for (VReg v : vs) {
            out.insert(v);
            if (classesOut) {
                classesOut->members.insert(v);
                classesOut->repOf[v] = rep;
                classesOut->byRep[rep].push_back(v);
            }
        }
    }
    if (cfgDebugActive()) {
        std::string tally;
        for (auto& [r, n] : why) tally += "  " + r + "=" + std::to_string(n);
        CFG_DEBUG_PRINT("BeladySpill",
            "%s: mem-pin %zu/%zu classes qualify (%zu values) rejected:%s\n",
            fn->name.c_str(), classes, members.size(), out.size(), tally.c_str());
        // Render the DEFS of each class. A tally says which predicate fired; only
        // the instructions say why, and reading them is what this pass's
        // candidate test has to be derived from.
        for (auto& [rep, vs] : members) {
            std::string line = "  class v" + std::to_string(static_cast<int>(rep.num())) + " defs:";
            for (auto& blk : cfg.blocks) {
                if (!blk->reachable || !blk->irBlock) continue;
                for (const Instruction& I : blk->irBlock->instructions) {
                    VReg d = InstrAccess::getDef(I);
                    if (!x64::isVirtualReg(d) || !parent.count(d) || find(d) != rep)
                        continue;
                    std::string r;
                    try { r = renderInstr(I); } catch (...) { r = "<corrupt>"; }
                    line += "\n      [" + blockId(blk.get()) +
                            (blk->loop ? " inLoop" : " noLoop") + "] " + r;
                }
            }
            CFG_DEBUG_PRINT("BeladySpill", "%s\n", line.c_str());
        }
    }
}

size_t sinkSpillsToDef(CFG& cfg, AnalysisManager& am) {
    static const bool sinkSpillToDef = kSinkSpillToDef.asBool();
    if (!sinkSpillToDef || !cfg.function) return 0;
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);   // void result; queried statically below

    // def site of every vreg, and how many SPILLs write each slot. A slot with
    // more than one writer is left alone: the single-writer property is what
    // makes moving the store earlier unobservable, so it is checked, not assumed.
    std::unordered_map<VReg, std::pair<CFGBlock*, size_t>> defSite;
    std::unordered_map<int32_t, std::vector<CFGBlock*>> slotWriterBlocks;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (ins[i].op == OpRegistry::SPILL)
                slotWriterBlocks[ins[i].spillSlot()].push_back(blk.get());
            if (ins[i].op == OpRegistry::RELOAD) continue;
            VReg d = InstrAccess::getDef(ins[i]);
            if (x64::isVirtualReg(d)) defSite.emplace(d, std::make_pair(blk.get(), i));
        }
    }

    // A slot normally has TWO writers, and they are not unrelated values sharing
    // storage: one in `entry` seeding the variable (`a0 = 1`) and one in the loop
    // storing the updated value. They are the same variable's home, so requiring
    // a single writer would make the pass a no-op. What actually has to hold is that the store does
    // not move ABOVE another writer of the same slot: every other writer's block
    // must still strictly precede the new position.
    auto otherWritersPrecede = [&](int32_t slot, CFGBlock* dst, CFGBlock* src) {
        for (CFGBlock* w : slotWriterBlocks[slot]) {
            if (w == src) continue;                    // the store being moved
            if (w == dst) return false;                // same block: ordering unknown here
            if (!DominanceAnalysis::dominates(w, dst)) return false;
        }
        return true;
    };

    struct Move { CFGBlock* from; size_t at; CFGBlock* to; size_t after; Instruction ins; };
    std::vector<Move> moves;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (ins[i].op != OpRegistry::SPILL) continue;
            const VReg v = ins[i].rs1;
            const char* why = nullptr;
            CFGBlock* D = nullptr;
            auto it = defSite.find(v);
            if (!x64::isVirtualReg(v))                  why = "not-a-vreg";
            else if (it == defSite.end())               why = "no-def-site";
            else if ((D = it->second.first) == blk.get()) why = "already-at-def";
            else if (!DominanceAnalysis::dominates(D, blk.get())) why = "def-does-not-dominate";
            else if (!otherWritersPrecede(ins[i].spillSlot(), D, blk.get()))
                                                        why = "would-cross-another-writer";
            if (why) {
                CFG_DEBUG_PRINT("BeladySpill",
                    "  sink-skip v%d slot=%d in %s: %s (writers=%zu)\n",
                    static_cast<int>(v.num()), ins[i].spillSlot(), blockId(blk.get()).c_str(), why,
                    slotWriterBlocks[ins[i].spillSlot()].size());
                continue;
            }
            moves.push_back({blk.get(), i, D, it->second.second, ins[i]});
        }
    }
    if (moves.empty()) return 0;

    // Erase back-to-front per block so earlier indices stay valid, then insert.
    std::sort(moves.begin(), moves.end(), [](const Move& a, const Move& b) {
        if (a.from != b.from) return a.from < b.from;
        return a.at > b.at;
    });
    for (auto& m : moves)
        m.from->irBlock->instructions.erase(
            m.from->irBlock->instructions.begin() + static_cast<ptrdiff_t>(m.at));
    std::sort(moves.begin(), moves.end(), [](const Move& a, const Move& b) {
        if (a.to != b.to) return a.to < b.to;
        return a.after > b.after;
    });
    for (auto& m : moves) {
        auto& dst = m.to->irBlock->instructions;
        size_t at = std::min(m.after + 1, dst.size());
        dst.insert(dst.begin() + static_cast<ptrdiff_t>(at), m.ins);
    }
    CFG_DEBUG_PRINT("BeladySpill", "%s: sank %zu spill stores to their def\n",
                    cfg.function->name.c_str(), moves.size());
    am.invalidate(ChangeKind::Instrs);
    return moves.size();
}
