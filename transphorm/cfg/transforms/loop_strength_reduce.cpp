#include <transphorm/cfg/transforms/loop_strength_reduce.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>                // memBasePos / memBaseReg
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>              // writesMemory: an indexed store pays for its index
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>                 // kScev

#include <transphorm/cfg/analyses/affine_iv.h>       // collectAffineIVs / LoopIV: the counter's exit test
#include <transphorm/cfg/analyses/block_frequency.h>   // averageTripCount: measured, not guessed
#include <transphorm/cfg/analyses/dominance.h>       // cross-loop hoisted-base reuse must dominate
#include <transphorm/cfg/analyses/kept_liveness.h>   // KeptLiveness: the pressure queries' rows
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/regional_liveness.h> // forEachLiveVReg: invariants live out of a loop
#include <transphorm/cfg/analyses/register_pressure.h> // computePressure: the loop's real headroom
#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analyses/scev_expander.h>   // materialize the dominating shared index
#include <transphorm/cfg/analyses/ssa_liveness.h>      // liveness feeding the shared pressure model
#include <transphorm/cfg/cfg_access.h>               // loopBodyCost: the store-density denominator
#include <transphorm/cfg/cfg_debug.h>                // CFG_DEBUG_PRINT / cfgDebugActive
#include <transphorm/cfg/transforms/cfg_edit.h>                    // insertPosBeforeTerminators (hoist point)
#include <transphorm/cfg/transforms/dominating_condition.h>         // decidedByDominatingGuard: the loop is entered
#include <transphorm/cfg/transforms/loop_invariance.h>             // loopEntryPred: the hoist target for invariant bases
#include <transphorm/cfg/transforms/ssa_pipeline.h>               // allocatableGprCount -- the register budget
#include <transphorm/cfg/verify.h>                                 // phorm_verify: the kept-liveness oracle

#include <algorithm>
#include <climits>
#include <cstddef>
#include <optional>
#include <unordered_map>
#include <vector>
#include <map>
#include <tuple>
#include <functional>

// A rewrite that starts or stops reading a value defined above its loop changes liveness
// outside the loop's region; the kept rows take that change where it is. Off, such a rewrite
// marks all liveness stale and the next loop rebuilds it for the whole function: the same
// rows, and the arm a compile-time A/B runs against.
Flag kLsrKeptLivenessLocal{"lsr-kept-liveness-local", FlagTier::Internal, CacheImpact::RuntimeOnly, true,
    "LSR: update the kept liveness where a rewrite starts or stops reading a value from above its loop, instead of rebuilding the function's liveness"};

Flag kLsrFreshIndexIv{"lsr-fresh-index-iv", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "LSR: a formula's index that is a recurrence of its loop reuses only a phi or an invariant, else is built as a new IV; =0 reuses any in-loop def with its SCEV (a shift of the counter)"};

bool isLegalAddressingMode(VReg base, VReg index, int scale, int64_t disp) {
    (void)base;   // one base register is always addressable
    if (scale != 1 && scale != 2 && scale != 4 && scale != 8) return false;
    if (index == NO_REG && scale != 1) return false;         // scale needs an index
    if (disp < INT32_MIN || disp > INT32_MAX) return false;  // disp32 only
    return true;
}

// The outermost loop, from `L` outward, in which `term` is still invariant: where the
// materializer places it (LLVM's SCEVExpander climbs the same way, on isLoopInvariant).
// One climb for the placement, its register-span cost and its trace. It asks invariance,
// not "an AddRec of the parent loop itself": that test would hoist a term carrying a
// NESTED loop's IV out past the loop where it varies.
static LoopInfo* hoistLoopFor(const ScalarEvolution& sev, const Scev* term, LoopInfo* L) {
    LoopInfo* hl = L;
    while (hl && hl->parent && sev.isLoopInvariant(term, hl->parent)) hl = hl->parent;
    return hl;
}

const Scev* governingAddRec(const Scev* s, LoopInfo* L) {
    if (!s || !L) return nullptr;
    // Each node's answer once: it depends on the node alone, and an expression is a DAG
    // that shares operands -- recomputed per path, a chain of `(h << 1) + h` links is
    // 2^depth.
    std::unordered_map<const Scev*, const Scev*> memo;
    std::function<const Scev*(const Scev*)> gov = [&](const Scev* t) -> const Scev* {
        if (auto it = memo.find(t); it != memo.end()) return it->second;
        const Scev* r = nullptr;
        switch (t->kind) {
            case ScevKind::AddRec:
                r = (t->loop == L) ? t : nullptr;
                break;
            case ScevKind::Add:
            case ScevKind::Mul: {
                // Exactly one operand may evolve with L (base + scale*iv + offset):
                // two independent recurrences of the SAME loop can't share one index.
                const Scev* found = nullptr;
                bool clash = false;
                for (const Scev* op : t->operands) {
                    const Scev* g = gov(op);
                    if (!g) continue;
                    if (found && found != g) { clash = true; break; }
                    found = g;
                }
                r = clash ? nullptr : found;
                break;
            }
            case ScevKind::SExt:
            case ScevKind::ZExt:
                // A widened narrow IV (the strfind `movx`-of-index shape): governed by
                // the inner recurrence.
                r = t->operands.empty() ? nullptr : gov(t->operands[0]);
                break;
            default:
                r = nullptr;
                break;
        }
        memo[t] = r;
        return r;
    };
    return gov(s);
}

namespace {
// The register address of a memory ACCESS -- nothing for an op with no memory
// operand, for LEA (pure address arithmetic, no access), and for a slot address,
// which has no base or index to retarget. The rewrite hands a modified copy back
// through setMemOperand, which knows which operand slots the op keeps them in.
std::optional<RegAddr> accessRegAddr(const Instruction& I) {
    if (I.op == Op::LEA_R) return std::nullopt;
    if (memBasePos(I.op) == MemBasePos::None) return std::nullopt;
    const MemOperand a = memOperand(I);
    if (const RegAddr* r = std::get_if<RegAddr>(&a)) return *r;
    return std::nullopt;
}

// Does `s` contain a VARIABLE multiply (a Mul with >=2 non-constant operands,
// e.g. `i*n`)? This is the base-hoist PROFIT gate. Hoisting an invariant that
// carries a real per-iteration multiply out of the loop removes an expensive
// IMUL each iteration -- a clear win (matmul row base `C[i*n+j]`). Hoisting a
// bare-additive invariant (strfind's `h[i+j]`, offset `i`) only removes a cheap
// ADD that OoO already absorbs, while adding a live base register on the hot
// path -- a net loss (measured ~17% on strfind). So base-hoist only when this
// holds; a constant scale (`i*4`) is a shift, not a variable multiply, and does
// NOT qualify.
bool hasVariableMul(const Scev* s) {
    return scevDagContains<false>(s, [](const Scev* n) {
        if (n->kind != ScevKind::Mul) return false;
        int nonConst = 0;
        for (const Scev* op : n->operands) if (op->kind != ScevKind::Constant) ++nonConst;
        return nonConst >= 2;
    });
}

// A CONST-scaled IV invariant: a Mul carrying a constant factor with |c| > 1
// (`i*8` = Mul(i, 8)). Hoisting `base + scale*inv` out of the inner loop removes
// the per-iteration shl/imul that recomputes the scale each iteration; unlike a
// bare-additive invariant (strfind's `i`, measured a net loss for the extra live
// base register) it removes real per-iteration work. Gated by kLsrScaledBase.
bool hasConstScaleMul(const Scev* s) {
    return scevDagContains<false>(s, [](const Scev* n) {
        if (n->kind != ScevKind::Mul) return false;
        for (const Scev* op : n->operands)
            if (op->kind == ScevKind::Constant && (op->constVal > 1 || op->constVal < -1))
                return true;
        return false;
    });
}

// Resolve a use to its instruction by ADDRESS IDENTITY. Scans the recorded
// block for the memop whose access address is the interned node recorded at
// collection. Position-free by design: this pass inserts into block instruction
// vectors while it works, which invalidates both raw pointers and indices.
// The address alone does not identify the instruction: a read-modify-write's
// `addsd [a]` and `movsd [a], x` share one address, and so does the `add` that
// COMPUTES that address (getAccessAddr answers for address arithmetic too).
// Match the access DIRECTION as well, and require a real indexed memory operand
// so an address computation cannot impersonate the access it feeds.
Instruction* resolveUse(const LsrUse& u, ScalarEvolution& sev) {
    if (!u.memBlk || !u.memBlk->irBlock || !u.addrScev) return nullptr;
    for (auto& I : u.memBlk->irBlock->instructions) {
        // Direction is "is it a STORE"; everything else carrying a memory
        // operand reads. isMemLoad is too narrow here -- a fused
        // arithmetic-with-memory op (`addsd xmm1, [a]`, which is exactly the
        // access we are trying to fold) is not classified as a load, so keying
        // on it drops the use entirely.
        if (!accessRegAddr(I)) continue;               // no memory operand to retarget
        if (u.isLoad == isMemStore(I.op)) continue;   // wrong direction
        if (sev.getAccessAddr(I) == u.addrScev) return &I;
    }
    return nullptr;
}
} // namespace

// ===========================================================================
// Formula / cost / selection. See the header for why this exists.
// ===========================================================================

void LsrFormula::canonicalize() {
    // Constants belong in baseOffset, never in baseRegs, or the same address
    // yields two different formulae depending on how it was decomposed.
    std::vector<const Scev*> keep;
    for (const Scev* r : baseRegs) {
        if (!r) continue;
        if (r->kind == ScevKind::Constant) { baseOffset += r->constVal; continue; }
        keep.push_back(r);
    }
    // Deterministic order + dedup: two formulae over the same terms must be
    // equal regardless of the order the decomposition produced them in. By the
    // node's interned ID, as getAdd orders an Add's operands -- NOT by pointer:
    // pointer order follows the heap, which differs between runs, so the expander
    // would sum the base terms -- and the emitted `lea` order its registers --
    // differently from run to run.
    std::sort(keep.begin(), keep.end(),
              [](const Scev* a, const Scev* b) { return a->id < b->id; });
    keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
    baseRegs.swap(keep);
    if (!scaledReg) scale = 1;
}

bool LsrFormula::operator==(const LsrFormula& o) const {
    return scaledReg == o.scaledReg && scale == o.scale &&
           baseOffset == o.baseOffset && baseRegs == o.baseRegs;
}

std::vector<const Scev*> LsrFormula::heldRegs() const {
    std::vector<const Scev*> out;
    auto hold = [&out](const Scev* r) {
        if (!r || r->kind == ScevKind::Constant) return;
        for (const Scev* e : out) if (e == r) return;
        out.push_back(r);
    };
    if (scaledReg) hold(scaledReg);
    for (const Scev* r : baseRegs) hold(r);
    return out;
}

// GCC's target_reg_cost / target_spill_cost / target_res_regs, derived as
// init_set_costs derives them: a reg->reg move, a store plus a load, and a
// fixed reserve of three.
static const unsigned kRegCost   = 1;
static const unsigned kSpillCost = 2;
static const unsigned kResRegs   = 3;
// gcc's COSTS_N_INSNS(1): one instruction in the units an address register is
// priced in (LsrCost::scalar).
static const unsigned kInsnCostUnits = 4;
// The clobbered-register count subtracted from the budget when the body calls:
// the Win64 caller-saved GPRs (rax rcx rdx r8 r9 r10 r11).
static const unsigned kClobberedRegs = 7;
// The store density (stores / loopBodyCost per iteration) from which a loop is
// STORE-BOUND, and an indexed store's extra uop is worth a pointer increment to
// avoid (LsrCost::addrCost). Measured anchors: memcpy_loop at 0.364 ran 10.0%
// faster with its stores off a pointer; clamp_loop at 0.062 ran 2.8% slower and
// matmul.tiled at 0.078 1.6% slower. A quarter sits inside that interval.
static const double kStoreBoundDensity = 0.25;
// GCC's param_avg_loop_niter default, used when the trip count is unknown.
static const unsigned kAvgLoopNiter = 10;

unsigned LsrCost::pressure(unsigned avail) const {
    if (!avail) return 0;
    unsigned availableRegs = avail;
    if (bodyHasCall)
        availableRegs = availableRegs > kClobberedRegs
                          ? availableRegs - kClobberedRegs : 1;
    const unsigned nCands = numCands;
    const unsigned needed = baselineRegs + numRegs;
    // Registers in instructions, then in cost units; n_new and n_cands raw.
    unsigned cost;
    if (needed + kResRegs < availableRegs)
        cost = numRegs;
    else if (needed <= availableRegs)
        cost = kInsnCostUnits * kRegCost * needed;
    else if (nCands <= availableRegs)
        cost = kInsnCostUnits * (kRegCost * availableRegs + kSpillCost * (needed - availableRegs));
    else
        cost = kInsnCostUnits * (kRegCost * availableRegs
                                 + kSpillCost * (nCands - availableRegs) * 2
                                 + kSpillCost * (needed - nCands));
    // Prefer eliminating induction variables where all else is equal.
    return cost + nCands;
}

// GCC's adjust_setup_cost, INCLUDING its `round_up_p`. A preheader cost is paid
// once per loop ENTRY, so it is divided by how many times the body runs.
//
// Rounding a small setup all the way to ZERO is what makes a hoist look free,
// and GCC says so at the call site this mirrors: "Cost of small invariant
// expression adjusted against loop niters is usually zero, which makes it
// difficult to be differentiated from candidate based on loop invariant
// variables. Secondly, the generated invariant expression may not be hoisted
// out of loop by following pass. We penalize the cost by rounding up in order
// to neutralize such effects."
//
// That is the strfind case: hoisting `rdx + rcx` out of a char-compare loop
// that runs about ONCE pays a lea and a callee-saved register per entry to
// save two instructions per iteration it never gets.
// With the floor, a nonzero setup stays nonzero however many trips are assumed.
static unsigned adjustSetupCost(unsigned cost, unsigned niters, bool roundUp) {
    if (!niters) return cost;
    if (niters > cost) return (roundUp && cost != 0) ? 1u : 0u;
    return roundUp ? (cost + niters - 1) / niters : cost / niters;
}

unsigned LsrCost::scalar() const {
    // Per-iteration work: the increments each new recurrence needs, the IV
    // multiplies and a non-free scale. NOT immCost: a displacement that folds
    // costs nothing on x86 (ix86_address_cost has no displacement term) and
    // one that does not is already an add in numBaseAdds; its bit count is
    // LLVM's ImmCost, a late tiebreak (betterThan), never instructions -- summed
    // here it would charge an access at `+28` five instructions.
    const unsigned perIter = addRecCost + numIVMuls + scaleCost;
    // Setup: materializing the base terms, and the adds that sum them. Both
    // land in a preheader here, so both amortize.
    const unsigned setup = setupCost + numBaseAdds;
    // Live range is NOT amortized by the trip count the way setup is. Setup is
    // work done once per loop entry; a span is a register HELD for the whole
    // time the loop runs, so it competes with everything inside it on every
    // iteration. Charged at kRegCost per level, the same unit numRegs uses,
    // because that is what it is: one more register occupied, one level deeper.
    // roundUp: this setup IS the "small invariant expression" GCC's comment
    // names -- materializing base terms into the preheader -- so it gets the
    // floor rather than rounding to free.
    // In gcc's units: everything above is instructions, COSTS_N_INSNS(1) = 4
    // each, and addrCost is already in units (LsrCost::addrCost).
    const unsigned inInsns = perIter + adjustSetupCost(setup, niters, /*roundUp=*/true)
                           + kRegCost * regSpan;
    return kInsnCostUnits * inInsns + pressure(availRegs) + addrCost;
}

bool LsrCost::betterThan(const LsrCost& o) const {
    // GCC's shape, not LLVM's: ONE scalar cost, then a tiebreak -- comp_cost is
    // {cost, complexity} and iv_ca_cost folds per-iteration work, amortized
    // setup and register pressure into that first number. A lexicographic order
    // (LLVM's `isLSRCostLess` 7-tuple) cannot express "a little more setup in
    // exchange for one less register", which is exactly the trade at a tile
    // boundary.
    //
    // The remaining terms stay as a deterministic tiebreak so equal-cost
    // formulae still order stably (GCC breaks ties on `complexity`), the
    // register count first: LSR exists to reduce register pressure, so a
    // formula that saves a register outranks one that saves an add -- spending
    // a register to remove an ADD the out-of-order engine already absorbs costs
    // a spill.
    if (illegal != o.illegal) return !illegal;
    const unsigned lhs = scalar(), rhs = o.scalar();
    if (lhs != rhs) return lhs < rhs;
    if (numRegs != o.numRegs) return numRegs < o.numRegs;
    if (addRecCost != o.addRecCost) return addRecCost < o.addRecCost;
    if (numIVMuls != o.numIVMuls) return numIVMuls < o.numIVMuls;
    if (numBaseAdds != o.numBaseAdds) return numBaseAdds < o.numBaseAdds;
    if (scaleCost != o.scaleCost) return scaleCost < o.scaleCost;
    if (addrCost != o.addrCost) return addrCost < o.addrCost;
    if (immCost != o.immCost) return immCost < o.immCost;
    return setupCost < o.setupCost;
}

// Setup cost of materializing one term, bounded by a depth limit (LLVM's
// getSetupCost shape): a recurrence costs whatever its START costs, and an n-ary
// node the operations it performs plus its operands'.
//
// It is STRUCTURAL, not positional: what a preheader materialization costs is
// the arithmetic it contains, and the loop it lands in is already priced by the
// terms that put it there. Weighting it by loop depth instead makes the last
// tiebreak in the ordering swing by four orders of magnitude and quietly become
// the primary criterion.
//
// Counted in INSTRUCTIONS EXECUTED, gcc's force_var_cost, not LLVM's leaves:
// scalar() sums setup with per-iteration work as instructions, and a leaf count
// there would charge an invariant already in a register (an Unknown) one
// instruction it never runs, overpricing every indexed form against a pointer by
// exactly the base the pointer copies anyway. A value in a register
// is free, a constant folds into the operation that consumes it, and each
// n-ary node or extension is the operations it performs. Where a term must be
// materialized as a value of its own, rateRegister adds the floor.
static unsigned getSetupCost(const Scev* r, unsigned depth) {
    if (!r) return 0;
    if (r->kind == ScevKind::Unknown || r->kind == ScevKind::Constant) return 0;
    if (depth == 0) return 0;
    switch (r->kind) {
        case ScevKind::AddRec:
            return getSetupCost(r->operands.empty() ? nullptr : r->operands[0],
                                depth - 1);
        case ScevKind::SExt:
        case ScevKind::ZExt:
        case ScevKind::Trunc:
            return 1 + getSetupCost(r->operands.empty() ? nullptr : r->operands[0],
                                    depth - 1);
        case ScevKind::Add:
        case ScevKind::Mul:
        case ScevKind::UDiv: {
            unsigned sum = r->operands.empty() ? 0u : unsigned(r->operands.size() - 1);
            for (const Scev* op : r->operands) sum += getSetupCost(op, depth - 1);
            return sum;
        }
        default:
            return 0;
    }
}

// Two's-complement bits an immediate needs, matching APInt::getSignificantBits.
// A displacement is not free just because it encodes: a disp8 is cheaper in
// bytes than a disp32, and LLVM prices exactly that.
static unsigned significantBits(int64_t v) {
    uint64_t u = (v < 0) ? ~static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
    unsigned lead = 0;
    while (lead < 64 && ((u >> (63 - lead)) & 1) == 0) ++lead;
    return 64 - lead + 1;                       // + the sign bit
}

LsrCost rateFormula(const ScalarEvolution& sev, const LsrFormula& f, LoopInfo* L,
                    const std::set<const Scev*>& regs,
                    const std::vector<LsrFixup>& fixups) {
    LsrCost c;

    // RateRegister, per term. LLVM gates this on `Regs.insert(Reg).second`:
    // a register already in the working set costs nothing, so a formula reusing an existing hoisted base beats an
    // equal one that mints a fresh value.
    auto rateRegister = [&](const Scev* r) {
        if (!r) return;
        if (r->kind == ScevKind::AddRec) {
            if (r->loop != L) {
                // A recurrence of a loop that does not CONTAIN this one belongs
                // to a sibling: LSR for this loop has no business adding an
                // induction variable to it, and the value does not even exist
                // on this path. LLVM calls Lose() here.
                bool encloses = false;
                for (LoopInfo* a = L; a; a = a->parent)
                    if (a == r->loop) { encloses = true; break; }
                if (!encloses) { c.illegal = true; return; }
                // Otherwise it is invariant with respect to this loop: a plain
                // register, no recurrence to advance.
                ++c.numRegs;
                return;
            }
            // A recurrence of THIS loop is an increment every iteration, and a
            // CANDIDATE in GCC's sense -- an induction variable the loop must
            // now maintain, priced apart from an invariant when it spills.
            ++c.addRecCost;
            ++c.numCands;
            // A non-constant step is itself a register the loop must keep.
            if (r->step && r->step->kind != ScevKind::Constant && !regs.count(r->step))
                ++c.numRegs;
        }
        ++c.numRegs;
        // How many loop LEVELS this register must stay occupied. The
        // materializer places a term at the outermost loop where it is still
        // invariant (the same climb applyFormulae does), so the span is the
        // distance from there down to the use. Charged only for a register
        // this formula actually MINTS: one already in the running set was paid
        // for by whoever introduced it.
        {
            LoopInfo* hoist = hoistLoopFor(sev, r, L);
            const size_t useDepth   = L ? L->depth() : 0;
            const size_t hoistDepth = hoist ? hoist->depth() : 0;
            if (useDepth > hoistDepth)
                c.regSpan += static_cast<unsigned>(useDepth - hoistDepth);
        }
        // gcc's determine_iv_cost floors a candidate's initialization at one
        // instruction ("there will at least be a regcopy or a const set"): an IV
        // is overwritten by its step, so even a start already in a register is
        // copied on every entry. A constant held in a register of its own is a
        // `mov`. An invariant already in a register costs nothing.
        unsigned setup = getSetupCost(r, 6);           // LLVM's SetupCostDepthLimit
        if ((r->kind == ScevKind::AddRec || r->kind == ScevKind::Constant) && setup == 0)
            setup = 1;
        c.setupCost += setup;
        // A register that is a product AND evolves with the loop is an IV
        // multiply. An invariant product is not: it is computed once.
        if (r->kind == ScevKind::Mul && governingAddRec(r, L) != nullptr)
            ++c.numIVMuls;
    };

    // A base register is materialized ONCE in the preheader, so a loop-varying
    // base is both a per-iteration recompute and -- expanded at the preheader --
    // a use of a value that does not exist there yet. LLVM permits an AddRec
    // base because its expander inserts at the USE and climbs the dominator
    // tree; ours materializes into the preheader, so this is a legality limit
    // of the expansion strategy, not a cost judgement. Asked as variance, not as
    // governingAddRec: that answers null for TWO recurrences of the loop (its clash
    // case), which would admit a whole `A[i * n + i]` address as a base.
    for (const Scev* r : f.baseRegs)
        if (!sev.isLoopInvariant(r, L)) { ++c.addRecCost; c.illegal = true; }

    for (const Scev* r : f.heldRegs())
        if (!regs.count(r)) rateRegister(r);

    // x86 addresses one base + one scaled index, so every base term past the
    // first needs a separate ADD. LLVM counts those in NumBaseAdds because its
    // BaseRegs may hold an AddRec, which puts the add INSIDE the loop -- that is
    // exactly what the term measures ("determine how many (unfolded) adds we'll
    // need inside the loop"). Here a base register is loop-invariant by
    // construction and applyFormulae emits the sum into a preheader, so the
    // same instruction runs once per loop ENTRY. It is setup, and charging it
    // per iteration prices a hoisted sum as if it ran every trip -- which makes
    // it lose to minting a second induction variable that genuinely does.
    if (f.baseRegs.size() > 1) c.setupCost += unsigned(f.baseRegs.size() - 1);

    // Immediates are tallied PER ACCESS, not once for the formula. A group's
    // members each carry their own offset, and a formula is only as good as
    // what every member can encode: one member whose displacement does not fold
    // costs a separate ADD, which is invisible if only the formula's own
    // baseOffset is priced.
    const VReg kDummy = physGpr(x64::RAX);   // isLegalAddressingMode reads only its presence
    for (const LsrFixup& fx : fixups) {
        const int64_t total = f.baseOffset + fx.offset;
        if (total != 0) c.immCost += significantBits(total);
        // A second address register (LsrCost::addrCost), and on a STORE an
        // instruction more. The pointer form has none: its recurrence IS the base.
        if (f.scaledReg && !f.pointerForm())
            c.addrCost += fx.store ? 1 + kInsnCostUnits : 1;
        if (total != 0 &&
            !isLegalAddressingMode(f.baseRegs.empty() ? NO_REG : kDummy,
                                   f.scaledReg ? kDummy : NO_REG,
                                   static_cast<int>(f.scale), total))
            ++c.numBaseAdds;
    }

    // Scale is free only when it rides an index register in the SIB byte; a
    // scale with no index has to become a shift or multiply.
    if (f.scale != 1) {
        if (!f.scaledReg) ++c.scaleCost;
        else if (f.scale != 2 && f.scale != 4 && f.scale != 8) ++c.scaleCost;
    }

    // A base register is REQUIRED. x86 can encode `[index*scale + disp32]` with
    // no base, but our memory-form rows cannot (the encoder rejects it:
    // "DISP_ZERO_BASE_OK on memory-form row with NO_REG base"), and
    // isLegalAddressingMode deliberately ignores the base -- so the model must
    // carry this capability itself rather than discover it at emit time. The
    // pointer form is the exception by construction: applyFormulae writes its
    // register into the BASE slot, so it is `[ptr + disp]`, never an index alone.
    if (f.baseRegs.empty() && !f.pointerForm()) c.illegal = true;

    // Legality is about the SHAPE (is there an index, is the scale encodable,
    // does the displacement fit), so stand-in registers are enough here -- the
    // real vregs are not chosen until the winner is expanded.
    if (!isLegalAddressingMode(f.baseRegs.empty() ? NO_REG : kDummy,
                               f.scaledReg ? kDummy : NO_REG,
                               static_cast<int>(f.scale), f.baseOffset))
        c.illegal = true;
    return c;
}

// `s / d` when provably exact (definition below).
static const Scev* exactSDiv(ScalarEvolution& sev, const Scev* s, int64_t d);

std::vector<LsrFormula> generateFormulae(ScalarEvolution& sev, LoopInfo* L,
                                         const Scev* addr) {
    std::vector<LsrFormula> out;
    if (!addr || !L) return out;

    // Split the address into loop-invariant and loop-variant parts -- LLVM's
    // initialMatch "Good"/"Bad" split. Everything invariant becomes a baseReg;
    // the single recurrence becomes the scaled register.
    std::vector<const Scev*> invariants;
    const Scev* rec = nullptr;
    int64_t recCoeff = 1;
    int64_t constOff = 0;
    bool ok = true;

    std::function<void(const Scev*)> split = [&](const Scev* s) {
        if (!ok || !s) return;
        // A typed (1-4 byte) Add or Mul is its result WRAPPED into its type: its
        // operands are separate 64-bit terms only when it cannot wrap. `a + i16(i)`
        // past 32767 is negative, and splitting it into sext(a) + i would read 64 KB
        // past the element it names.
        const bool exact = sev.cannotWrap(s);
        if (s->kind == ScevKind::Add && exact) { for (const Scev* o : s->operands) split(o); return; }
        if (s->kind == ScevKind::Constant) { constOff += s->constVal; return; }
        // Asked as variance: governingAddRec's null is also TWO recurrences of L in one term.
        if (sev.isLoopInvariant(s, L)) { invariants.push_back(s); return; }
        // A loop-variant term: it must be the recurrence, optionally scaled by a
        // constant (`{j,+,1} * 8`). A variable coefficient (`n * {i,+,1}`) has no
        // x86 encoding, so it stays whole and is materialized as a base instead.
        if (rec) { ok = false; return; }
        if (s->kind == ScevKind::AddRec) { rec = s; recCoeff = 1; return; }
        if (s->kind == ScevKind::Mul && exact) {
            int64_t c = 1; const Scev* r = nullptr; int nonConst = 0;
            for (const Scev* o : s->operands) {
                if (o->kind == ScevKind::Constant) { c *= o->constVal; continue; }
                r = o; ++nonConst;
            }
            if (nonConst == 1 && r && r->kind == ScevKind::AddRec) {
                rec = r; recCoeff = c; return;
            }
        }
        // A variable coefficient of L's recurrence (`n * {i,+,1}`) varies with no encoding: as
        // a base it is illegal (rateFormula), and folded into a pointer recurrence's start it
        // would make `{v + n * {i,+,1}, +, s}` -- a start varying in its own loop, expanded
        // in the preheader before `i` exists (`A[i * n + i]`). No formula.
        ok = false;
    };
    split(addr);

    // The whole-address fallback is only offered when the address is
    // loop-INVARIANT. For a loop-varying address it would be a per-iteration
    // recompute of exactly the collapsed form this pass exists to remove, and
    // rateFormula rejects it anyway -- generating it would only add noise.
    if (sev.isLoopInvariant(addr, L)) {
        LsrFormula whole;
        whole.baseRegs.push_back(addr);
        whole.canonicalize();
        out.push_back(whole);
    }
    if (!ok) return out;

    auto add = [&out](LsrFormula f) {
        f.canonicalize();
        for (const LsrFormula& e : out) if (e == f) return;
        out.push_back(std::move(f));
    };

    // --- GenerateScales: base(s) + rec*coeff + const -------------------------
    // The natural form. Offered for every encodable coefficient; an unencodable
    // one (a variable multiply, `n*8`) simply has no candidate here and falls
    // back to whatever else is generated.
    const bool encodable =
        recCoeff == 1 || recCoeff == 2 || recCoeff == 4 || recCoeff == 8;
    if (rec && encodable) {
        LsrFormula f;
        f.baseRegs   = invariants;
        f.scaledReg  = rec;
        f.scale      = recCoeff;
        f.baseOffset = constOff;
        add(f);

        // --- GenerateConstantOffsets ----------------------------------------
        // Same address, constant moved between the displacement and a base
        // term. Worth generating because the two price differently: a
        // displacement is free in the addressing mode, while a base term is a
        // register -- but a base term SHARED with a neighbouring use is free in
        // turn, which only the cost model can weigh.
        if (constOff != 0) {
            LsrFormula g;
            g.baseRegs = invariants;
            g.baseRegs.push_back(sev.getConstant(constOff));
            g.scaledReg  = rec;
            g.scale      = recCoeff;
            g.baseOffset = 0;
            add(g);
        }

        // --- GenerateCombinations -------------------------------------------
        // Sum several invariant base terms into ONE, trading numBaseAdds (an
        // add per extra term, every iteration) for a single register that the
        // next use with the same address gets for free.
        //
        // The sum is UNTYPED (64-bit), as decomposeAffine's is: these are terms
        // of an ADDRESS, each already exact at its own width (a typed term stays
        // a nested node). Giving the sum the first typed term's width would type
        // the POINTER too -- `block + (blen - 8)` emitted as a 32-bit add and a
        // movsxd, and stored through the truncated address.
        if (invariants.size() > 1) {
            const Scev* sum = invariants.front();
            bool okSum = true;
            for (size_t i = 1; i < invariants.size() && okSum; ++i) {
                const Scev* nxt = sev.getAdd({sum, invariants[i]}, 0, false);
                if (!nxt) { okSum = false; break; }
                sum = nxt;
            }
            if (okSum && sum) {
                LsrFormula h;
                h.baseRegs   = {sum};
                h.scaledReg  = rec;
                h.scale      = recCoeff;
                h.baseOffset = constOff;
                add(h);
            }
        }
    }

    // --- The POINTER induction variable ---------------------------------------
    // The whole address as ONE recurrence of this loop -- the invariant terms
    // folded into its start, the scaled step as its step -- addressed
    // `[ptr + disp]` (LsrFormula::pointerForm). gcc's first candidate for every
    // address use is this one (add_candidate (iv->base, iv->step)); here it is
    // also the only form for a coefficient the scale field cannot encode
    // (aos_dot's `p + 12*i`), which otherwise has no candidate at all.
    //
    // The pointer register is 64-bit, so it equals `invariants + c*rec` only if
    // `rec` itself does not wrap in its width -- the same condition every
    // other formula's narrow register is held to.
    static const bool pointerIvOn = kLsrPointerIv.asBool();
    if (pointerIvOn && rec && !invariants.empty() && !rec->operands.empty() &&
        rec->step && rec->step->kind == ScevKind::Constant &&
        lsrNarrowIndexSound(sev, rec, {})) {
        std::vector<const Scev*> startOps = invariants;
        const Scev* recStart = rec->operands[0];
        if (recCoeff != 1) recStart = sev.getMul2(sev.getConstant(recCoeff), recStart, 0, false);
        startOps.push_back(recStart);
        const Scev* start = sev.getAdd(startOps, 0, false);
        const Scev* ptr = start
            ? sev.getAddRec(start, sev.getConstant(recCoeff * rec->step->constVal), L,
                            8, /*noWrap=*/false, ScevSign::Unknown)
            : nullptr;
        if (ptr) {
            LsrFormula p;
            p.scaledReg  = ptr;
            p.scale      = 1;
            p.baseOffset = constOff;
            add(p);
        }
    }

    // --- GenerateScales -----------------------------------------------------
    // Re-express the recurrence at each encodable scale by dividing it EXACTLY,
    // start and step together. The quotient is a recurrence the loop already
    // advances -- `{v241*8,+,64} / 8` = `{v241,+,8}` -- so the address rides an
    // existing induction variable instead of needing one of its own, which is
    // the difference between a loop advancing one IV and two.
    //
    // Dividing only the step and keeping the start as a base term does NOT give
    // the same address (`F * {start,+,S}` is `{F*start,+,F*S}`), and it
    // fabricates a recurrence nothing else uses -- so the result is never live
    // and never wins. Exactness is what makes the quotient the existing IV.
    if (rec && recCoeff == 1) {
        for (int64_t k : {8, 4, 2}) {
            const Scev* q = exactSDiv(sev, rec, k);
            if (!q) continue;
            LsrFormula f;
            f.baseRegs   = invariants;
            f.scaledReg  = q;
            f.scale      = k;
            f.baseOffset = constOff;
            add(f);
        }
    }

    // --- GenerateReassociations ---------------------------------------------
    // Peel each invariant term out on its own, leaving the rest summed. A term
    // peeled this way can match a term a NEIGHBOURING use already holds in a
    // register, which is exactly how unrolled siblings come to share one base --
    // and it is invisible to any rule that only looks at one use at a time.
    if (rec && encodable && invariants.size() > 1) {
        for (size_t skip = 0; skip < invariants.size(); ++skip) {
            LsrFormula f;
            f.scaledReg  = rec;
            f.scale      = recCoeff;
            f.baseOffset = constOff;
            f.baseRegs.push_back(invariants[skip]);
            for (size_t i = 0; i < invariants.size(); ++i)
                if (i != skip) f.baseRegs.push_back(invariants[i]);
            add(f);
        }
    }
    (void)sev;
    return out;
}

// `s / d`, or nullptr when the division is not provably exact -- LLVM's
// getExactSDiv, which is what makes GenerateScales sound.
//
// The whole expression divides, start and step together, NOT just the step:
// `F * {start,+,S}` is `{F*start,+,F*S}`, so re-expressing `{start,+,S}` at
// scale F requires `start/F` to be exact as well. Dividing only the step, and
// carrying the start as a separate base term, yields a DIFFERENT address and
// invents a recurrence nothing else in the loop uses -- so it is never a
// register that is already live, and never worth choosing. Exactness is what
// makes the quotient an IV the loop already advances:
// `{v134*8,+,32} / 8` = `{v134,+,4}`.
static const Scev* exactSDiv(ScalarEvolution& sev, const Scev* s, int64_t d) {
    if (!s || d == 0) return nullptr;
    if (d == 1) return s;
    switch (s->kind) {
        case ScevKind::Constant:
            return (s->constVal % d == 0) ? sev.getConstant(s->constVal / d) : nullptr;
        case ScevKind::Mul: {
            // A typed product divides only where it is exact (scev.h, cannotWrap).
            if (!sev.cannotWrap(s)) {
                CFG_DEBUG_PRINT("LSR", "      no quotient by %lld: the product %s can wrap its type\n",
                                (long long)d, sev.str(s).c_str());
                return nullptr;
            }
            // Divide exactly one constant factor; the rest is carried through.
            std::vector<const Scev*> ops;
            bool done = false;
            for (const Scev* o : s->operands) {
                if (!done && o->kind == ScevKind::Constant && o->constVal % d == 0) {
                    const int64_t q = o->constVal / d;
                    done = true;
                    if (q == 1) continue;             // drop a unit factor
                    ops.push_back(sev.getConstant(q));
                    continue;
                }
                ops.push_back(o);
            }
            if (!done) return nullptr;
            if (ops.empty()) return sev.getConstant(1);
            if (ops.size() == 1) return ops[0];
            return sev.getMul(std::move(ops), s->typeWidth, s->typeSigned);
        }
        case ScevKind::Add: {
            if (!sev.cannotWrap(s)) {   // a typed sum, as the product above
                CFG_DEBUG_PRINT("LSR", "      no quotient by %lld: the sum %s can wrap its type\n",
                                (long long)d, sev.str(s).c_str());
                return nullptr;
            }
            std::vector<const Scev*> ops;
            for (const Scev* o : s->operands) {
                const Scev* q = exactSDiv(sev, o, d);
                if (!q) return nullptr;               // one term fails => not exact
                ops.push_back(q);
            }
            if (ops.size() == 1) return ops[0];
            return sev.getAdd(std::move(ops), s->typeWidth, s->typeSigned);
        }
        case ScevKind::AddRec: {
            if (s->operands.empty() || !s->step) return nullptr;
            // A sub-word recurrence is its value WRAPPED into its width, and `d * (s / d)`
            // is that value only while it does not wrap: `{i*4,+,4}` at 2 bytes passes 32767
            // where `4 * {i,+,1}` at 64 bits keeps counting, and `[base + i*4]` then reads
            // 64 KB past the element the program names.
            if (s->width >= 1 && s->width <= 4 && !s->noWrap && !sev.valueFits(s, s->width, true)) {
                CFG_DEBUG_PRINT("LSR", "      no quotient by %lld: %s can wrap its %d-byte width\n",
                                (long long)d, sev.str(s).c_str(), s->width);
                return nullptr;
            }
            const Scev* st = exactSDiv(sev, s->operands[0], d);
            const Scev* sp = exactSDiv(sev, s->step, d);
            if (!st || !sp) return nullptr;
            // An AddRec's width is `width` (the IV's); `typeWidth` belongs to a
            // typed Add/Mul and is 0 here -- passing it would make every quotient a
            // width-0 recurrence, which the narrow-register check rejects.
            // An exact quotient wraps only where the dividend does, and keeps
            // its sign under a positive divisor: it inherits those facts, never
            // gains them.
            return sev.getAddRec(st, sp, s->loop, s->width,
                                 s->noWrap, d > 0 ? s->sign : ScevSign::Unknown);
        }
        default:
            return nullptr;   // Unknown / ext / udiv: not divisible symbolically
    }
}

// Split a constant offset out of an address: `addr == stripped + k`.
//
// This is what lets accesses that differ ONLY by a constant share one formula.
// LLVM groups exactly this way -- an LSRUse holds many fixups with a common
// base and per-fixup offsets, and one formula serves them all with each
// offset folded into the displacement. Without the split, matmul's four
// unrolled accesses look like four unrelated uses, each free to pick its own
// index, and the cost of an index is never amortised across the group.
static const Scev* splitConstOffset(ScalarEvolution& sev, const Scev* addr,
                                    int64_t& k) {
    k = 0;
    if (!addr || addr->kind != ScevKind::Add) return addr;
    std::vector<const Scev*> rest;
    for (const Scev* o : addr->operands) {
        if (o->kind == ScevKind::Constant) { k += o->constVal; continue; }
        rest.push_back(o);
    }
    if (rest.empty() || k == 0) { k = 0; return addr; }
    if (rest.size() == 1) return rest[0];
    return sev.getAdd(std::move(rest), addr->typeWidth, addr->typeSigned);
}

// Aggregate one use's cost into a running total, deriving the instruction count
// from the totals BEFORE and AFTER -- LLVM's Cost::RateFormula tail, which does
// the same against its Prev* snapshots.
void addLsrCost(LsrCost& acc, const LsrCost& c, unsigned regNum) {
    const unsigned prevRegs    = acc.numRegs;
    const unsigned prevAddRec  = acc.addRecCost;
    const unsigned prevAdds    = acc.numBaseAdds;

    acc.numRegs     += c.numRegs;
    acc.numCands    += c.numCands;
    acc.addRecCost  += c.addRecCost;
    acc.numIVMuls   += c.numIVMuls;
    acc.numBaseAdds += c.numBaseAdds;
    acc.immCost     += c.immCost;
    acc.scaleCost   += c.scaleCost;
    acc.addrCost    += c.addrCost;
    acc.setupCost   += c.setupCost;
    acc.regSpan     += c.regSpan;
    acc.illegal     |= c.illegal;

    // Pressure is NOT folded in here -- see LsrCost::availRegs. It is a
    // nonlinear function of the RUNNING register total, so a per-formula delta
    // would double-count; betterThan prices it from the accumulated total, as
    // GCC's iv_ca_recount_cost recomputes it for the whole set.
    (void)prevRegs;
    acc.availRegs = regNum;

    // A new recurrence is an increment the loop executes; an unfolded base term
    // is an ADD. Both are instructions the formula added.
    acc.insns += (acc.addRecCost  - prevAddRec);
    acc.insns += (acc.numBaseAdds - prevAdds);
}

// Joint selection over ALL uses, with backtracking -- LLVM's SolveRecurse.
//
// Choosing per use greedily cannot work here: the FIRST use takes whatever is
// locally cheapest, every later use then finds those registers already in the
// working set and free, and the first choice is unrecoverable. On matmul that
// locks in a byte-stepping IV for the addresses while the trip test keeps its
// own counter, so the loop advances TWO IVs and pays an extra `add` every
// iteration. The globally better
// answer -- every use riding the existing IV with a scale -- is locally WORSE
// for the first use, which is precisely the trade LLVM notes a greedy pass
// cannot make: "a formula scoring worse in isolation might be chosen because it
// enables better register reuse across the full set of uses".
//
// Bounded: candidates per use are already few, and `steps` caps the search so a
// pathological function cannot blow up compile time.
static void solveRecurse(const ScalarEvolution& sev,
                         const std::vector<std::vector<LsrFormula>>& cands,
                         const std::vector<std::vector<LsrFixup>>& fixups,
                         LoopInfo* L, size_t i,
                         std::vector<const LsrFormula*>& work,
                         std::set<const Scev*>& regs,
                         const LsrCost& cur,
                         std::vector<const LsrFormula*>& best,
                         LsrCost& bestCost, size_t& steps, unsigned regNum) {
    if (++steps > 20000) return;                 // search cap
    if (i == cands.size()) {
        // Every complete solution, priced: which form each use took and what the
        // total came to. The per-candidate lines above rate a formula ALONE; this
        // is the joint cost the choice is actually made on.
        if (cfgDebugActive()) {
            std::string forms;
            for (const LsrFormula* f : work)
                forms += f->pointerForm() ? " ptr" : (f->baseRegs.empty() ? " ?" : " idx*" + std::to_string(f->scale));
            CFG_DEBUG_PRINT("LSR", "      solution%s -> scalar=%u (perIter=%u setup=%u regs=%u span=%u addr=%u imm=%u)%s\n",
                            forms.c_str(), cur.scalar(), cur.addRecCost + cur.numIVMuls + cur.scaleCost,
                            cur.setupCost + cur.numBaseAdds, cur.numRegs, cur.regSpan, cur.addrCost, cur.immCost,
                            (best.empty() || cur.betterThan(bestCost)) ? " BEST so far" : "");
        }
        if (best.empty() || cur.betterThan(bestCost)) { best = work; bestCost = cur; }
        return;
    }
    // Prune: a partial solution already no better than the best complete one
    // cannot improve, since every term below only adds cost.
    if (!best.empty() && !cur.betterThan(bestCost)) return;

    for (const LsrFormula& f : cands[i]) {
        LsrCost c = rateFormula(sev, f, L, regs, fixups[i]);
        if (c.illegal) continue;
        LsrCost next = cur;
        addLsrCost(next, c, regNum);

        std::vector<const Scev*> added;
        for (const Scev* r : f.heldRegs()) if (regs.insert(r).second) added.push_back(r);

        work.push_back(&f);
        solveRecurse(sev, cands, fixups, L, i + 1, work, regs, next, best, bestCost,
                     steps, regNum);
        work.pop_back();

        for (const Scev* r : added) regs.erase(r);
    }
}

// Insert into a preheader ahead of its terminator group, and tell the expander: the block
// is one this pass wrote (it may be an outer loop's preheader, outside the region of the
// loop being rewritten) and the value is defined there.
void emitBeforeTerm(ScevExpander& exp, CFGBlock* ph, const Instruction& insn) {
    // `insertPosBeforeTerminators` covers both hazards a preheader hoist faces.
    // Its group start comes from firstTerminatorPos, so a drop that drop
    // elaboration interleaved between the Jcc and the jmp cannot strand this on
    // the fall-through edge alone; and its compare skip matters because what is
    // emitted here SETS FLAGS -- `add_rr` from the sum builder, and
    // `shl_ri` / `imul_ri` / `add_rr` from the shape path's base hoist
    // (LsrRun::hoistBase) -- which landing between a two-way preheader's `cmp` and
    // its `jcc` would silently rewrite the guard's condition.
    auto& ins = ph->irBlock->instructions;
    ins.insert(ins.begin() + insertPosBeforeTerminators(ins), insn);
    exp.noteConsumerWrite(ph, insn);
}

// Select and apply the best formula for each use in `L`.
//
// This is the whole point of the model: the address is RE-DERIVED from its SCEV
// and expanded fresh, so it does not matter what shape the address arrived in
// -- collapsed into one register, folded into a SIB, or anything else. Sharing
// is priced through `regs` (a register already there is free), never vetoed by
// a use count, which is what lets a read-modify-write's load and store both
// address the same base.
// The step of the IV an index names, when that index is `L`'s header phi: the value
// the back edge carries, the block defining it, and the recurrence's constant step.
// `block` is null when the index is not that phi or the step is not a constant.
struct HeaderPhiStep {
    VReg      stepped = NO_REG;
    CFGBlock* block   = nullptr;
    int64_t   step    = 0;
};

static HeaderPhiStep headerPhiStep(const ScevExpander& exp, LoopInfo* L, VReg idx, const Scev* rec) {
    HeaderPhiStep hs;
    CFGBlock* latch = exp.latchOf(L);
    if (!L || !L->header || !L->header->irBlock || !latch || idx == NO_REG) return hs;
    if (!ScalarEvolution::isAddRec(rec) || !ScalarEvolution::isConstant(rec->step)) return hs;
    if (cfgPredSlot(L->header, latch) < 0) return hs;
    VReg stepped = NO_REG;
    for (const Instruction& in : L->header->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) break;
        if (in.rd == idx) stepped = cfgPhiArgFrom(in, L->header, latch);
    }
    CFGBlock* stepBlk = stepped == NO_REG ? nullptr : exp.defBlockOf(stepped);
    if (!stepBlk || !L->contains(stepBlk)) return hs;
    hs.stepped = stepped;
    hs.block   = stepBlk;
    hs.step    = rec->step->constVal;
    return hs;
}

// Whether `v` is defined in block `B` before `op`, which is in B.
static bool defPrecedesIn(const CFGBlock* B, VReg v, const Instruction* op) {
    for (const Instruction& in : B->irBlock->instructions) {
        if (&in == op) return false;
        if (InstrAccess::getDef(in) == v) return true;
    }
    return false;
}

// Whether `op`, in block `B`, runs after the step on every path into it within the
// iteration: by position when both are in one block, by dominance otherwise -- the
// step usually sits in the header and the access in the latch.
static bool accessAfterStep(const HeaderPhiStep& hs, const Instruction* op, const CFGBlock* B) {
    if (!hs.block || !B || !B->irBlock) return false;
    if (hs.block != B) return DominanceAnalysis::dominates(hs.block, B);
    return defPrecedesIn(B, hs.stepped, op);
}

// Whether `v` is available at `op` in block `B`: defined elsewhere (the expander placed or
// found it where it dominates B), or before `op` when it is defined in B.
static bool definedBefore(const ScevExpander& exp, VReg v, const Instruction* op, CFGBlock* B) {
    if (v == NO_REG || !B || !B->irBlock || exp.defBlockOf(v) != B) return true;
    return defPrecedesIn(B, v, op);
}

// A recurrence of the loop that applyFormulae materialized, and its header phi:
// what replaceExitTest may move the exit test onto. Handed over rather than
// re-derived because the phi is new -- SCEV analyzed the loop before it existed.
struct MaterializedRec { const Scev* rec; VReg phi; };

// The same address: what a rewrite onto the formula the access already uses leaves
// behind. A scale of 0 beside an index reads as 1, as collectLsrUses takes it.
static bool sameRegAddr(const RegAddr& a, const RegAddr& b) {
    auto scaleOf = [](const RegAddr& r) { return r.index != NO_REG && r.scale == 0 ? int8_t(1) : r.scale; };
    return a.base == b.base && a.index == b.index && scaleOf(a) == scaleOf(b) &&
           a.disp == b.disp && a.seg == b.seg;
}

// COLLECT and GROUP. Accesses whose addresses differ only by a constant are
// ONE use with per-access offsets -- LLVM's LSRUse over many LSRFixups --
// so a single formula serves them all and the cost of its index register is
// paid once for the group rather than once per access. Treated separately,
// matmul's first access would pick a byte-stepping index that every later
// access then finds "free", leaving the loop advancing two induction variables.
struct LsrGroup {
    const Scev* base = nullptr;              // address with constants removed
    std::vector<LsrUse*> members;
    std::vector<int64_t> offsets;            // per-member constant
    std::vector<LsrFixup> fixups;            // per-member offset + whether it stores
    int64_t minOff = 0, maxOff = 0;
};

// SEED the working set with the recurrences the loop ALREADY maintains.
// Without this the model only knows about registers it materialized itself,
// so riding the existing trip-counter IV scores as ADDING a register while
// minting a second, byte-stepping IV scores as free once its own base is in
// play -- and the loop ends up advancing two IVs, an extra `add` every
// iteration. An existing IV is a register that is already there,
// which is exactly what the model is supposed to price at zero.
void seedLsrRegs(ScalarEvolution& sev, LoopInfo* L, std::set<const Scev*>& regs,
                 const std::vector<VReg>& liveOutInvariants) {
    if (L->header && L->header->irBlock)
        for (const Instruction& I : L->header->irBlock->instructions) {
            if (I.op != OpRegistry::PHI) continue;
            VReg d = InstrAccess::getDef(I);
            if (d == NO_REG) continue;
            if (const Scev* s = sev.getSCEV(d);
                s && governingAddRec(s, L) != nullptr)
                regs.insert(s);
        }
    // And the invariants live out of the loop: they hold a register through it
    // regardless, so a formula using one as a base adds nothing.
    for (VReg v : liveOutInvariants)
        if (const Scev* s = sev.getSCEV(v); s && governingAddRec(s, L) == nullptr)
            regs.insert(s);
}

std::vector<LsrGroup> collectLsrGroups(ScalarEvolution& sev, std::vector<LsrUse>& uses,
                                       bool storeBound) {
    std::vector<LsrGroup> groups;
    for (LsrUse& u : uses) {
        Instruction* op = resolveUse(u, sev);
        if (!op || !u.addrScev) continue;
        if (!accessRegAddr(*op)) continue;
        int64_t k = 0;
        const Scev* stripped = splitConstOffset(sev, u.addrScev, k);
        if (!stripped) continue;
        LsrGroup* g = nullptr;
        for (LsrGroup& c : groups) if (c.base == stripped) { g = &c; break; }
        if (!g) { groups.push_back(LsrGroup{stripped, {}, {}, {}, k, k}); g = &groups.back(); }
        g->members.push_back(&u);
        g->offsets.push_back(k);
        g->fixups.push_back(LsrFixup{k, storeBound && writesMemory(op->op)});
        g->minOff = std::min(g->minOff, k);
        g->maxOff = std::max(g->maxOff, k);
    }
    return groups;
}

// A formula's cost alone: the loop's seed plus this formula, accumulated through the SAME
// path the solver uses, so the isolation ranking and the joint search agree on what
// "cheaper" means -- the instruction count only exists once a cost has been accumulated.
LsrCost rateLsrAlone(ScalarEvolution& sev, LoopInfo* L, const std::set<const Scev*>& regs,
                     const LsrCost& seed, unsigned regNum,
                     const std::vector<LsrFixup>& fixups, const LsrFormula& f) {
    LsrCost acc = seed;
    addLsrCost(acc, rateFormula(sev, f, L, regs, fixups), regNum);
    return acc;
}

// Debug dump of a group's ordered candidates.
void dumpGroupCandidates(ScalarEvolution& sev, LoopInfo* L, const LsrGroup& g,
                         const std::vector<LsrFormula>& cands,
                         const std::set<const Scev*>& regs, const LsrCost& seed,
                         unsigned regNum) {
    CFG_DEBUG_PRINT("LSR", "    group of %zu access(es), offsets %lld..%lld: %s\n",
                    g.members.size(), (long long)g.minOff,
                    (long long)g.maxOff, sev.str(g.base).c_str());
    // The ADDRESSING MODE each candidate gives its accesses, and what
    // that costs (addrCost): the choice between `[base + idx*s + d]` and
    // a pointer IV's `[ptr + d]` is made here.
    size_t indexedCands = 0, pointerCands = 0;
    for (const LsrFormula& f : cands) {
        if (f.pointerForm()) ++pointerCands;
        else if (f.scaledReg) ++indexedCands;
    }
    CFG_DEBUG_PRINT("LSR", "      candidates: %zu indexed, %zu pointer-IV ([ptr + disp])%s\n",
                    indexedCands, pointerCands,
                    pointerCands ? "" : " -- no pointer-IV form for this address");
    for (const LsrFormula& f : cands) {
        LsrCost c = rateLsrAlone(sev, L, regs, seed, regNum, g.fixups, f);
        CFG_DEBUG_PRINT("LSR",
            "      scale=%lld disp=%lld addr=%s -> insns=%u regs=%u addRec=%u"
            " ivMul=%u adds=%u addr=%u setup=%u span=%u%s\n",
            (long long)f.scale, (long long)f.baseOffset,
            f.pointerForm() ? "ptr+disp" : f.scaledReg ? "base+idx*s" : "base+disp",
            c.insns, c.numRegs, c.addRecCost, c.numIVMuls, c.numBaseAdds,
            c.addrCost, c.setupCost, c.regSpan, c.illegal ? " ILLEGAL" : "");
        // The costs alone do not say WHY one wins: everything turns on
        // which terms are already live and how deep each is placed.
        for (const Scev* r : f.baseRegs) {
            LoopInfo* hl = hoistLoopFor(sev, r, L);
            CFG_DEBUG_PRINT("LSR", "          base %s%s depth=%zu\n",
                            regs.count(r) ? "[LIVE] " : "[new]  ",
                            sev.str(r).c_str(), hl ? hl->depth() : 0);
        }
        if (f.scaledReg)
            CFG_DEBUG_PRINT("LSR", "          idx  %s%s\n",
                            regs.count(f.scaledReg) ? "[LIVE] " : "[new]  ",
                            sev.str(f.scaledReg).c_str());
    }
}

// The legal candidate formulae of one group, cheapest-first in isolation. False when the
// group has none and stays as it is.
bool prepareGroupCandidates(ScalarEvolution& sev, LoopInfo* L, const LsrGroup& g,
                            const std::set<const Scev*>& regs, const LsrCost& seed,
                            unsigned regNum, std::vector<LsrFormula>& cands) {
    cands = generateFormulae(sev, L, g.base);
    // A formula must be legal across the WHOLE offset range it serves, not
    // just at one member: the displacement it folds is the formula's own
    // plus each member's.
    std::vector<LsrFormula> legal;
    for (const LsrFormula& f : cands) {
        // Every register lands in a 64-bit address. A narrow one is sound only
        // when non-negative -- the default path's rule, for the same reason:
        // sext and zext of a narrow recurrence intern to ONE node, and its
        // register's upper half is not the extension the program asked for.
        const Scev* unsound = nullptr;
        for (const Scev* r : f.baseRegs)
            if (!lsrNarrowIndexSound(sev, r, {})) unsound = r;
        if (f.scaledReg && !lsrNarrowIndexSound(sev, f.scaledReg, {})) unsound = f.scaledReg;
        if (unsound) {
            CFG_DEBUG_PRINT("LSR", "      reject: narrow register %s not known non-negative\n",
                            sev.str(unsound).c_str());
            continue;
        }
        LsrFormula lo = f, hi = f;
        lo.baseOffset += g.minOff;
        hi.baseOffset += g.maxOff;
        if (rateFormula(sev, lo, L, regs, {}).illegal) continue;
        if (rateFormula(sev, hi, L, regs, {}).illegal) continue;
        legal.push_back(f);
    }
    if (legal.empty()) {
        CFG_DEBUG_PRINT("LSR", "    group of %zu access(es) kept as is, none of %zu formula(e) legal: %s\n",
                        g.members.size(), cands.size(), sev.str(g.base).c_str());
        return false;
    }
    cands.swap(legal);
    // Order each use's candidates cheapest-first IN ISOLATION. The search is
    // depth-first under a step cap, and the space (uses x formulae) is far
    // larger than any cap worth paying for, so the FIRST complete path is
    // what usually survives: ordered, that path is the greedy solution and
    // anything the search finds afterwards can only improve on it.
    // Unordered, it is whatever order the generators happened to run in.
    std::stable_sort(cands.begin(), cands.end(),
                     [&](const LsrFormula& a, const LsrFormula& b) {
                         return rateLsrAlone(sev, L, regs, seed, regNum, g.fixups, a)
                             .betterThan(rateLsrAlone(sev, L, regs, seed, regNum, g.fixups, b));
                     });
    if (cfgDebugActive()) dumpGroupCandidates(sev, L, g, cands, regs, seed, regNum);
    return true;
}

// Stamp every member of a group with the chosen formula. Re-resolve each one: expanding may
// have inserted into its block. Each member's own constant rides in the displacement,
// which is what lets one base + one index serve the whole group.
size_t stampGroupMembers(ScalarEvolution& sev, ScevExpander& exp, const LsrGroup& g,
                         const LsrFormula* best, VReg baseReg, VReg idxReg,
                         const HeaderPhiStep& hs, int64_t scale, size_t& stamped) {
    size_t changed = 0;
    for (size_t mi = 0; mi < g.members.size(); ++mi) {
        Instruction* op = resolveUse(*g.members[mi], sev);
        if (!op) continue;
        const bool post = accessAfterStep(hs, op, g.members[mi]->memBlk);
        const int64_t disp = best->baseOffset + g.offsets[mi] - (post ? hs.step * scale : 0);
        if (disp < INT32_MIN || disp > INT32_MAX) continue;
        std::optional<RegAddr> addr = accessRegAddr(*op);
        if (!addr) continue;
        const RegAddr before = *addr;

        const VReg ivReg = post ? hs.stepped : idxReg;
        // The expander reuses a def in the block it is asked about (available where it
        // inserts, at the block's end), so an access earlier in that block would read the
        // index before it is written.
        CFGBlock* memBlk = g.members[mi]->memBlk;
        if (!definedBefore(exp, ivReg, op, memBlk) ||
            (!best->pointerForm() && !definedBefore(exp, baseReg, op, memBlk))) {
            CFG_DEBUG_PRINT("LSR", "      access in %s keeps its address: v%d / v%d is defined after it\n",
                            blockId(memBlk).c_str(), (int)ivReg.num(), (int)baseReg.num());
            continue;
        }
        if (best->pointerForm()) {
            // The recurrence is the whole address: it is the BASE.
            addr->base  = ivReg;
            addr->index = NO_REG;
            addr->scale = 1;
        } else {
            addr->base  = baseReg;
            addr->index = ivReg;
            addr->scale = static_cast<int8_t>(scale);
        }
        addr->disp  = static_cast<int32_t>(disp);
        // The formula the access already has (base and index both [LIVE], no
        // new instruction) is the common choice, and is not a change: counting
        // it would make every loop invalidate liveness with the IR untouched.
        // It is still a
        // use on the formula's recurrence (`stamped`), which is what the exit
        // test replacement asks about.
        ++stamped;
        if (sameRegAddr(before, *addr)) continue;
        setMemOperand(*op, *addr);
        CFG_DEBUG_PRINT("LSR", "      access in %s %s v%d%s\n",
                        blockId(g.members[mi]->memBlk).c_str(),
                        best->pointerForm() ? "based on pointer IV" : "indexed by", (int)ivReg.num(),
                        post ? " -- the STEPPED value: it runs after the step"
                             : (hs.block ? " -- the header phi: it runs before the step" : ""));
        ++changed;
    }
    return changed;
}

// APPLY one group: its formula materialized once, then stamped onto every member.
size_t applyGroupFormula(ScalarEvolution& sev, ScevExpander& exp, LoopInfo* L,
                         CFGBlock* preheader, const LsrGroup& g, const LsrFormula* best,
                         std::set<const Scev*>& regs, std::vector<MaterializedRec>& recs,
                         size_t& stamped) {
    // Materialize. Every term goes through the expander, whose reuse map
    // returns a dominating existing definition when there is one -- so the
    // "already live" saving the cost model predicted is actually realized.
    // PLACEMENT is part of the cost, not an afterthought. A term materialized
    // in THIS loop's preheader is recomputed on every entry to this loop --
    // for matmul's j-loop, ~4.19M times -- so hoisting it to the outermost
    // loop where it is still invariant can be worth more than anything saved
    // inside the body.
    auto placeFor = [&](const Scev* term) -> CFGBlock* {
        LoopInfo* hl = hoistLoopFor(sev, term, L);
        CFGBlock* ph = loopEntryPred(hl);
        return (ph && ph->irBlock) ? ph : preheader;
    };

    VReg baseReg = NO_REG;
    CFGBlock* sumAt = preheader;
    bool failed = false;
    for (const Scev* r : best->baseRegs) {
        CFGBlock* at = placeFor(r);
        VReg v = exp.expandShared(r, at);
        if (v == NO_REG) { failed = true; break; }
        if (baseReg == NO_REG) { baseReg = v; sumAt = at; continue; }
        // The sum lives where BOTH terms are available: the inner of the two
        // placements, which is the one the other dominates.
        if (!DominanceAnalysis::dominates(at, sumAt)) sumAt = at;
        VReg sum = exp.mint();
        emitBeforeTerm(exp, sumAt, Instr::add_rr(sum, baseReg, v));
        baseReg = sum;
    }
    if (failed) return 0;

    // A recurrence of THIS loop as the index is an induction variable, priced as one add a
    // trip: it reuses only a free match (a phi, an invariant), never an in-loop computation
    // with its SCEV -- reusing `shl v, i, 4` for {0,+,64} keeps the shift, which the unroller
    // then recomputes in every copy. gcc's IVOPTS creates the candidate as a new IV likewise.
    VReg idxReg = NO_REG;
    if (best->scaledReg) {
        static const bool freshIndex = kLsrFreshIndexIv.asBool();
        const bool ownRec =
            freshIndex && best->scaledReg->kind == ScevKind::AddRec && best->scaledReg->loop == L;
        idxReg = ownRec ? exp.expandRecurrenceFresh(best->scaledReg, L->header, L)
                        : exp.expandShared(best->scaledReg, L->header);
        if (idxReg == NO_REG) return 0;
    }
    if (baseReg == NO_REG && idxReg == NO_REG) return 0;
    if (best->baseOffset < INT32_MIN || best->baseOffset > INT32_MAX) return 0;

    // POST-INCREMENT. An index that is the header's phi names the value from
    // before this iteration's step; an access after the step would keep it and
    // the stepped value live across the step, so the phi could not share the
    // step's register and the back edge would carry a copy (strlen_scalar,
    // +76%). Such an access reads the stepped value instead, its displacement
    // taking back one step -- gcc's stmt_after_increment, LLVM's PostInc.
    const HeaderPhiStep hs = idxReg != NO_REG
        ? headerPhiStep(exp, L, idxReg, best->scaledReg) : HeaderPhiStep{};
    const int64_t scale = best->scaledReg ? best->scale : 1;

    const size_t changed = stampGroupMembers(sev, exp, g, best, baseReg, idxReg, hs, scale, stamped);

    for (const Scev* r : best->heldRegs()) regs.insert(r);
    if (best->scaledReg && best->scaledReg->kind == ScevKind::AddRec &&
        best->scaledReg->loop == L)
        recs.push_back(MaterializedRec{best->scaledReg, idxReg});

    CFG_DEBUG_PRINT("LSR",
        "    formula for %zu access(es): base=v%d idx=v%d scale=%lld\n",
        g.members.size(), (int)baseReg.num(), (int)idxReg.num(), (long long)best->scale);
    return changed;
}

size_t applyFormulae(ScalarEvolution& sev, ScevExpander& exp, LoopInfo* L,
                     std::vector<LsrUse>& uses,
                     std::set<const Scev*>& regs, unsigned regNum,
                     unsigned baselineRegs, unsigned niters,
                     bool bodyHasCall, bool storeBound,
                     const std::vector<VReg>& liveOutInvariants,
                     std::vector<MaterializedRec>& recs, size_t& stamped) {
    stamped = 0;
    CFGBlock* preheader = loopEntryPred(L);
    if (!preheader || !preheader->irBlock) return 0;
    size_t changed = 0;
    // Every cost compared below starts from the loop's EXISTING pressure, so
    // "can this loop afford another register" is asked against what the loop
    // actually holds rather than against an empty machine.
    LsrCost seed;
    seed.baselineRegs = baselineRegs;
    seed.availRegs    = regNum;
    seed.niters       = niters;
    seed.bodyHasCall  = bodyHasCall;

    // Each phase timed apart: LSR::Apply.Formulae was 97 of blas.trsm_cm's 182 ms of LSR
    // (1,947 instructions, 2026-11-19) and one row could not say which phase.
    { CFG_PASS_TIME("LSR::F.SeedRegs"); seedLsrRegs(sev, L, regs, liveOutInvariants); }
    std::vector<LsrGroup> groups;
    { CFG_PASS_TIME("LSR::F.Groups"); groups = collectLsrGroups(sev, uses, storeBound); }
    if (groups.empty()) return 0;
    CFG_PASS_COUNT("LSR::F.Uses(1ms=1)", uses.size());
    CFG_PASS_COUNT("LSR::F.Groups(1ms=1)", groups.size());

    std::vector<LsrGroup*> solveUses;
    std::vector<std::vector<LsrFormula>> solveCands;
    std::vector<std::vector<LsrFixup>>   solveFixups;   // per-access offsets
    {
        CFG_PASS_TIME("LSR::F.Candidates");
        for (LsrGroup& g : groups) {
            std::vector<LsrFormula> cands;
            if (!prepareGroupCandidates(sev, L, g, regs, seed, regNum, cands)) continue;
            CFG_PASS_COUNT("LSR::F.Candidates(1ms=1)", cands.size());
            solveUses.push_back(&g);
            solveCands.push_back(std::move(cands));
            solveFixups.push_back(g.fixups);
        }
    }
    if (solveUses.empty()) return 0;

    // SOLVE jointly.
    std::vector<const LsrFormula*> work, chosen;
    LsrCost zero = seed, bestTotal;
    size_t steps = 0;
    {
        CFG_PASS_TIME("LSR::F.Solve");
        solveRecurse(sev, solveCands, solveFixups, L, 0, work, regs, zero, chosen,
                     bestTotal, steps, regNum);
    }
    CFG_PASS_COUNT("LSR::F.SolveSteps(1ms=1)", steps);
    if (chosen.size() != solveUses.size()) return 0;
    CFG_PASS_TIME("LSR::F.ApplyGroups");
    CFG_DEBUG_PRINT("LSR",
        "    solve: %zu use(s), %zu step(s), regBudget=%u"
        " -> insns=%u regs=%u baseAdds=%u setup=%u\n",
        solveUses.size(), steps, regNum, bestTotal.insns, bestTotal.numRegs,
        bestTotal.numBaseAdds, bestTotal.setupCost);

    // APPLY: one formula per GROUP, materialized once, then stamped onto every
    // member with that member's own constant folded into the displacement.
    for (size_t ui = 0; ui < solveUses.size(); ++ui) {
        const LsrFormula* best = chosen[ui];
        if (!best) continue;
        changed += applyGroupFormula(sev, exp, L, preheader, *solveUses[ui], best, regs, recs, stamped);
    }
    return changed;
}

void collectLsrUses(CFG& cfg, ScalarEvolution& sev, LoopInfo* L,
                    std::vector<LsrUse>& out) {
    (void)cfg;
    if (!L) return;
    for (CFGBlock* B : L->blocks) {
        if (!B || !B->reachable || !B->irBlock) continue;
        if (B->loop != L) continue;   // innermost members only (nested loops own theirs)
        for (auto& I : B->irBlock->instructions) {
            const std::optional<RegAddr> ra = accessRegAddr(I);
            // BASE-ONLY memop whose base is itself the induction expression:
            // `[v174 + 0]` where v174 = C + (i*n + j)*8. The address was already
            // collapsed into one register upstream, so there is no index to
            // decompose -- but the base IS a governing AddRec, so the SAME
            // decomposition applies with the base playing the index's role
            // (invariant part -> hoisted base, IV part -> phi*step). Admitting
            // it is what lets matmul's first unrolled group reach
            // `[rax + rdi*8 + 0]` like its three siblings instead of keeping a
            // `lea / shl / add` chain live in the hot body.
            // The index SLOT exists and is merely empty, so the rewrite below
            // has somewhere to put the index.
            // Gated on the formula path. A base-only memop is one whose whole
            // address was collapsed into a single register upstream, so nothing
            // is left to retarget -- the shape-matching path below can only
            // hoist a duplicate of an address that is already in a register,
            // which costs instructions rather than saving them. The formula path
            // re-derives the address from its SCEV, so the collapsed form does
            // not constrain it and these uses are exactly the ones it fixes.
            bool baseOnly = false;
            static const bool lsrFormulaGate = kLsrFormula.asBool();
            if (lsrFormulaGate && ra && ra->index == NO_REG) {
                // getAccessAddr as well: it is the predicate LSR's use grouping
                // keys on, so an access it does not model cannot be a use.
                VReg bb = ra->base;
                if (bb != NO_REG && sev.getAccessAddr(I) != nullptr &&
                    governingAddRec(sev.getSCEV(bb), L))
                    baseOnly = true;
            }
            // LSR must only consider accesses getAccessAddr models: anything else
            // collected as a use can only be skipped later -- it wastes a slot in
            // the group, distorts the `distinct` index count that gates
            // index-unify, and shows up as a spurious `rewrite SKIP (no index slot)`.
            if (ra && sev.getAccessAddr(I) == nullptr) continue;
            if (!baseOnly && (!ra || ra->index == NO_REG)) {
                // A BASE-ONLY memory operand inside the loop is the shape we can
                // never improve, because the address was already collapsed into
                // one register upstream -- and it is precisely the access that
                // most needs rewriting. matmul's first unrolled group lands here
                // (`lea / shl / add` then `[r11 + 0]`) while its three siblings
                // fold to `[rax + rdi*8 + 8/16/24]`. Report it: the asymmetry is
                // otherwise invisible, since no later gate rejects anything.
                if (ra && cfgDebugActive()) {
                    VReg bb = ra->base;
                    if (bb != NO_REG && governingAddRec(sev.getSCEV(bb), L))
                        CFG_DEBUG_PRINT("LSR",
                            "    collect SKIP (base-only memop, IV-derived base v%d): %s\n",
                            (int)bb.num(), renderInstr(I).c_str());
                    else
                        CFG_DEBUG_PRINT("LSR",
                            "    collect SKIP (base-only memop, base v%d not AddRec): %s\n",
                            (int)bb.num(), renderInstr(I).c_str());
                }
                continue;   // non-mem / non-indexed
            }
            VReg base = ra->base;

            // For a base-only use the base IS the index expression, and there is
            // no separate base register to add the hoisted invariant onto -- the
            // invariant is inside the AddRec's start, so `u.base` stays NO_REG
            // and the hoist below materializes the start by itself.
            const Scev* idxS = sev.getSCEV(baseOnly ? base : ra->index);
            const Scev* rec  = governingAddRec(idxS, L);
            // The IV may sit in the base instead (rare) -- check it too.
            if (!rec) rec = governingAddRec(sev.getSCEV(base), L);
            if (!rec) continue;

            LsrUse u;
            u.memBlk = B;
            u.addrScev = sev.getAccessAddr(I);
            if (!u.addrScev) continue;      // not a memory access after all
            u.isLoad = isMemStore(I.op) ? false : true;
            u.base = baseOnly ? NO_REG : base;
            u.index = baseOnly ? base : ra->index;
            u.scale = baseOnly ? 1 : (ra->scale ? ra->scale : 1);
            u.disp = ra->disp;
            u.indexScev = idxS;
            u.baseRec = rec;
            out.push_back(u);
        }
    }
}

namespace {
// Index-unify's profit threshold: how many DISTINCT index registers a group must
// share before collapsing them onto one IV pays for the lengthened carried
// recurrence. Measured, not chosen -- see the note at the gate itself
// (LsrRun::rewriteShapeUse) for the per-`distinct` wall-clock table.
const int kIndexUnifyMinDistinct = 4;

// Is `s` the R-term (R itself or const*R)? If so return its coefficient in `coeff`.
bool isRTerm(const Scev* s, const Scev* R, int64_t& coeff) {
    if (s == R) { coeff = 1; return true; }
    if (s->kind == ScevKind::Mul) {
        int64_t c = 1; const Scev* rest = nullptr; int restCount = 0;
        for (const Scev* op : s->operands) {
            if (op->kind == ScevKind::Constant) c *= op->constVal;
            else { rest = op; ++restCount; }
        }
        if (restCount == 1 && rest == R) { coeff = c; return true; }
    }
    return false;
}
} // namespace

bool decomposeAffine(const Scev* idx, const Scev* R, int64_t& scaleMul,
                     int64_t& constOffset, const Scev*& invariant,
                     ScalarEvolution* sev, std::vector<const Scev*>* strippedExts) {
    scaleMul = 0; constOffset = 0; invariant = nullptr;
    if (!idx || !R) return false;
    LoopInfo* L = R->loop;

    // Sum the address tree into (scaleMul*R + constOffset + invariant), recursing
    // through NESTED Adds -- getAdd does not always flatten (different typeWidth
    // subtrees stay nested; the unrolled `(i*n) + (j + K)` index is exactly that),
    // so a non-recursive walk would treat a nested `(R + const)` as one opaque
    // L-evolving term and fail. Look through a widening ext per term, as value
    // algebra, and record its operand: whether that is sound for a machine index is
    // the caller's question (lsrNarrowIndexSound).
    std::function<bool(const Scev*)> addTerm = [&](const Scev* op) -> bool {
        while ((op->kind == ScevKind::SExt || op->kind == ScevKind::ZExt) &&
               !op->operands.empty()) {
            if (strippedExts) strippedExts->push_back(op->operands[0]);
            op = op->operands[0];
        }
        // A typed (1-4 byte) Add or Mul is looked through the same way, as value
        // algebra, and recorded with the exts: the split is the exact 64-bit sum only
        // when it cannot wrap, and lsrNarrowIndexSound asks that.
        // A typed node that does not evolve with L is not looked through at all: taken
        // whole it is an ordinary invariant, exact as its own value (the expander
        // wraps it to its type), and needs no proof.
        const bool typedNarrow = (op->kind == ScevKind::Add || op->kind == ScevKind::Mul) &&
                                 op->typeWidth >= 1 && op->typeWidth <= 4;
        const bool typedInvariant = typedNarrow && governingAddRec(op, L) == nullptr;
        if (op->kind == ScevKind::Add && !typedInvariant) {
            if (typedNarrow && strippedExts) strippedExts->push_back(op);
            for (const Scev* sub : op->operands) if (!addTerm(sub)) return false;
            return true;
        }
        int64_t c = 0;
        if (op->kind == ScevKind::Constant) { constOffset += op->constVal; return true; }
        if (!typedInvariant && isRTerm(op, R, c)) {
            if (typedNarrow && strippedExts) strippedExts->push_back(op);
            if (scaleMul != 0) {
                CFG_DEBUG_PRINT("LSR", "    decompose: reject TWO R-terms\n");
                return false;                        // two R-terms: not affine in R
            }
            scaleMul = c; return true;
        }
#if 0
        // PARKED (compiled out): an index that is ITSELF an AddRec over L is a
        // WALKING ADDRESS, `{C + i*n*8, +, 8}` -- gcc's inner-loop form (3
        // GPRs, no index, no trip counter). With R = {Rstart, +, Rstep} and
        // Rstep dividing this step it equals k*R + (start - k*Rstart) for
        // k = step/Rstep, and folding -k*Rstart into constOffset keeps this a
        // pure SCEV inspection -- no nodes to build, so no ScalarEvolution&.
        //
        // It does not fire on the base-only memop shape, whose index arrives as
        // an `Add`, never an `AddRec`. Anything enabling it must re-verify the
        // no-wrap assumption on `start` before trusting it.
        if (op->kind == ScevKind::AddRec && op->loop == L &&
            op->step && R->step &&
            op->step->kind == ScevKind::Constant &&
            R->step->kind == ScevKind::Constant &&
            R->step->constVal != 0 && !op->operands.empty() &&
            !R->operands.empty() &&
            R->operands[0]->kind == ScevKind::Constant &&
            (op->step->constVal % R->step->constVal) == 0) {
            const int64_t k = op->step->constVal / R->step->constVal;
            const Scev* start = op->operands[0];
            // The start must not itself evolve with L, or this is not affine.
            if (governingAddRec(start, L) == nullptr) {
                if (scaleMul != 0) return false;     // two R-terms: not affine in R
                scaleMul = k;
                constOffset -= k * R->operands[0]->constVal;
                if (start->kind == ScevKind::Constant) {
                    constOffset += start->constVal;
                } else {
                    if (invariant) return false;     // >1 invariant term: bail
                    invariant = start;
                }
                return true;
            }
        }
#endif  // parked walking-address recognizer
        // Otherwise it must be a single loop-INVARIANT remainder (base-hoist part).
        if (governingAddRec(op, L) != nullptr) {
            CFG_DEBUG_PRINT("LSR", "    decompose: reject term EVOLVES with L (kind=%d)\n",
                            (int)op->kind);
            return false;                            // evolves with L, not via R
        }
        if (invariant) {
            // SEVERAL loop-invariant terms. This is the base-only memop shape:
            // the whole address was collapsed into one register upstream, so the
            // ARRAY BASE is folded INTO the address expression (`C + i*n*8 +
            // j*8`) where an indexed memop keeps its base in a register and
            // carries only `i*n`.
            //
            // Sum them into ONE invariant, which is what both references do:
            // LLVM's LSR splits operands into loop-invariant ("Good") and
            // loop-variant ("Bad") and calls SE.getAddExpr() on each group so
            // the invariants become a single BaseRegs entry
            // (LoopStrengthReduce.cpp initialMatch); GCC's IVOPTs consolidates
            // them through tree_to_aff_combination. A sum of invariants is
            // itself invariant, so it hoists exactly as well.
            //
            // Terms stay in BYTE units deliberately: GCC keeps addresses in
            // bytes throughout cost modelling and multiplies element size into
            // the step. Rescaling to element units to make this key match a
            // sibling access would be fighting that model to save one hoisted
            // value.
            if (!sev) {
                CFG_DEBUG_PRINT("LSR", "    decompose: reject >1 INVARIANT term (no sev)\n");
                return false;
            }
            // The sum is UNTYPED (64-bit): these are terms of an address, each
            // already exact, and address arithmetic does not wrap at 32 bits.
            // Adopting a term's narrow width would make a base like `(i + -(...)
            // + v16)` a w4 node -- a POINTER typed as a wrapping int, whose range
            // getRange clamps to int32. One width for every such sum also keeps
            // sibling accesses' invariants interning to one node (a base-only
            // address and its siblings).
            invariant = sev->getAdd({invariant, op}, 0, false);
            return true;
        }
        invariant = op; return true;
    };

    // `dec=N` on the use line says decomposition failed but not which term or
    // which rule rejected it. Name it.
    if (!addTerm(idx)) {
        CFG_DEBUG_PRINT("LSR", "    decompose FAIL (term rejected): idx.kind=%d R.kind=%d\n",
                        (int)idx->kind, (int)R->kind);
        return false;
    }
    if (scaleMul == 0) {                             // no R-term -> idx not governed by R
        CFG_DEBUG_PRINT("LSR", "    decompose FAIL (no R-term): idx.kind=%d R.kind=%d\n",
                        (int)idx->kind, (int)R->kind);
        return false;
    }
    return true;
}

bool decomposeIndex(const Scev* idx, const Scev* R, int64_t& scaleMul, int64_t& kOffset) {
    const Scev* inv = nullptr;
    // Null `outBaseReg`: this variant only accepts the no-invariant case anyway,
    // so recovering a base register could never change its answer.
    if (!decomposeAffine(idx, R, scaleMul, kOffset, inv, nullptr, nullptr)) return false;
    return inv == nullptr;                           // constant-offset case only
}

bool lsrNarrowIndexSound(ScalarEvolution& sev, const Scev* R,
                         const std::vector<const Scev*>& strippedExts) {
    // With scev-ext-addrec the SCEV of `movsxd v` IS v's narrow recurrence, so a
    // narrow R can reach the rewrite with no ext looked through at all: R itself is
    // checked, not only what was stripped.
    if (R->width < 8 && !sev.isKnownNonNegative(R)) return false;
    for (const Scev* op : strippedExts) {
        if (op->width < 8 && !sev.isKnownNonNegative(op)) return false;
        if (!sev.cannotWrap(op)) return false;   // a typed sum taken as exact
    }
    return true;
}

std::vector<LsrPlan> planLsr(ScalarEvolution& sev, const std::vector<LsrUse>& uses) {
    (void)sev;
    std::vector<LsrPlan> out;
    // A dummy virtual index reg for the legality query (the real one is minted by
    // ScevExpander; legality depends only on scale + disp, not identity).
    const VReg kDummyIdx = physGpr(x64::RAX);   // isLegalAddressingMode reads only its presence
    for (const LsrUse& u : uses) {
        int64_t scaleMul = 1, kOffset = 0;
        if (!decomposeIndex(u.indexScev, u.baseRec, scaleMul, kOffset)) continue;

        // address = base + u.scale * (scaleMul*R + kOffset)
        //         = base + (u.scale*scaleMul) * R + (u.scale*kOffset)
        int64_t newScale = static_cast<int64_t>(u.scale) * scaleMul;
        int64_t newDisp  = static_cast<int64_t>(u.disp) +
                           static_cast<int64_t>(u.scale) * kOffset;
        if (!isLegalAddressingMode(u.base, kDummyIdx, static_cast<int>(newScale), newDisp))
            continue;

        LsrPlan p;
        p.memOp = resolveUse(u, sev);   // consumed without further insertion
        p.base = u.base;
        p.indexRec = u.baseRec;               // shared recurrence -> shared index IV
        p.scale = static_cast<int>(newScale);
        p.disp = static_cast<int32_t>(newDisp);
        out.push_back(p);
    }
    return out;
}

// Operator-strength-reduction
// candidate scan. Reports body-defined values that are affine AddRecs of L with a
// constant step != +/-1 -- i.e. a value like `2i+7` / `16i+56` that currently
// needs a mul/shl-of-IV every iteration and could be strength-reduced to an
// additive IV (phi + add-by-step). Excludes the IV phi / carried phis (already
// additive). Diagnostic only; measures how many loops have OSR opportunities.
// Gated by PHORM_LSR_OSR_TRACE, narrowed by PHORM_CFG_DEBUG_FN.
static void scanOsrCandidates(CFG& cfg, ScalarEvolution& sev, LoopInfo* L) {
    if (!L || !L->header || !L->header->irBlock) return;
    const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
    if (!cfgDebugFnMatches(fn)) return;
    const std::string hlS = blockId(L->header);   // bind: blockId returns by value
    const char* hl = hlS.c_str();
    int cand = 0;
    for (CFGBlock* B : L->blocks) {
        if (!B || !B->reachable || !B->irBlock || B->loop != L) continue;
        for (auto& I : B->irBlock->instructions) {
            if (I.op == OpRegistry::PHI) continue;               // IV / carried phis
            VReg d = InstrAccess::getDef(I);
            if (d == NO_REG) continue;
            const Scev* s = sev.getSCEV(d);
            // governingAddRec sees through Add{AddRec,inv} / Mul / ext, so a body
            // value like `2i+7` (an Add of the {0,+,2} recurrence and 7) is caught.
            const Scev* rec = governingAddRec(s, L);
            // EVERY REJECTION IS PRINTED, not just the accepts. A scanner that
            // reports only what it found cannot answer "why is there no
            // candidate here", which is the question actually asked of it.
            // The SCEV string is included because the shape is the diagnosis.
            if (!rec) {
                std::fprintf(stderr, "[LSR-OSR-REJ] %s loop@%s v%d = %s defOp=%s"
                                     " -- no governing AddRec of this loop\n",
                             fn, hl, (int)d.num(), sev.str(s).c_str(), opToString(I.op));
                continue;
            }
            if (!rec->step || rec->step->kind != ScevKind::Constant) {
                std::fprintf(stderr, "[LSR-OSR-REJ] %s loop@%s v%d = %s defOp=%s"
                                     " -- step is not a constant\n",
                             fn, hl, (int)d.num(), sev.str(s).c_str(), opToString(I.op));
                continue;
            }
            int64_t step = rec->step->constVal;
            if (step == 1 || step == -1) {                       // already a cheap add
                std::fprintf(stderr, "[LSR-OSR-REJ] %s loop@%s v%d = %s defOp=%s"
                                     " -- step %lld is already an add\n",
                             fn, hl, (int)d.num(), sev.str(s).c_str(), opToString(I.op),
                             (long long)step);
                continue;
            }
            int64_t start = (!rec->operands.empty() &&
                             rec->operands[0]->kind == ScevKind::Constant)
                            ? rec->operands[0]->constVal : 0;
            std::fprintf(stderr, "[LSR-OSR] %s loop@%s v%d = {%lld,+,%lld}<L> defOp=%s"
                                 " -- strength-reducible to an additive IV\n",
                         fn, hl, (int)d.num(), (long long)start, (long long)step,
                         opToString(I.op));
            ++cand;
        }
    }
    if (cand) { std::fprintf(stderr, "[LSR-OSR] %s loop@%s : %d candidate(s)\n", fn, hl, cand); std::fflush(stderr); }
}

// Operator strength reduction.
// Materialize each body-affine LEAF value (`2i+7`, `16i+56` -- an IV scaled by a
// constant != +/-1, feeding a NON-affine consumer) as ONE additive IV via
// ScevExpander, and rewrite its uses onto that IV; the per-iteration mul/shl chain
// then dies (DCE). Gated PHORM_LSR_SCALAR_REDUCE (default-ON).
//
// Correctness contract:
//  * LEAF only: reduce a value that has a NON-affine use, not an intermediate
//    affine step (else we'd reduce `2i` whose only use is `+7` -- pointless churn).
//  * ALL uses in-loop: a loop-closed use would keep the old chain live (no win) and
//    the header-phi IV would not dominate the out-of-loop use.
//  * COLLECT (SCEV on the ORIGINAL IR) -> EXPAND-all -> REWRITE by fresh rescan.
//    expand() inserts into block instruction vectors (reallocating), so NO
//    Instruction* may be held across it -- only stable vreg numbers cross phases.
// (vreg -> its uses, each with the block it lives in) + (vreg -> defining instruction),
// shared by every loop of one OSR sweep: built per LOOP it would be loops x function.
// A loop that finds no candidate leaves the IR, and so the maps, exactly as they were.
// Built once, then kept current block by block: an edit moves or rewrites instructions only
// in the blocks it writes, so `refresh` re-indexes those and every other entry still points
// at a live instruction. The order of a use list is not meaningful (each reader asks about
// all of it).
struct OsrMaps {
    bool valid = false;
    std::unordered_map<VReg, std::vector<std::pair<Instruction*, CFGBlock*>>> usesOf;
    std::unordered_map<VReg, Instruction*> defOf;
    std::unordered_map<VReg, CFGBlock*> defBlockOf;
    std::unordered_map<CFGBlock*, std::vector<VReg>> named;   // what each block was indexed under
    void index(CFGBlock* b) {
        std::vector<VReg>& nm = named[b];
        nm.clear();
        if (!b->reachable || !b->irBlock) return;
        VRegList u;
        for (auto& I : b->irBlock->instructions) {
            u.clear();
            InstrAccess::getAllUses(I, u);
            for (VReg x : u) { usesOf[x].push_back({ &I, b }); nm.push_back(x); }
            VReg d = InstrAccess::getDef(I);
            if (d != NO_REG) { defOf[d] = &I; defBlockOf[d] = b; nm.push_back(d); }
        }
    }
    void build(CFG& cfg) {
        usesOf.clear();
        defOf.clear();
        defBlockOf.clear();
        named.clear();
        for (auto& b : cfg.blocks) index(b.get());
        valid = true;
    }
    void refresh(const std::vector<CFGBlock*>& blocks) {
        std::unordered_set<CFGBlock*> done;
        for (CFGBlock* b : blocks) {
            if (!done.insert(b).second) continue;
            for (VReg v : named[b]) {
                auto u = usesOf.find(v);
                if (u != usesOf.end())
                    std::erase_if(u->second, [&](const auto& pr) { return pr.second == b; });
                auto db = defBlockOf.find(v);
                if (db != defBlockOf.end() && db->second == b) { defBlockOf.erase(db); defOf.erase(v); }
            }
            index(b);
        }
    }
};

// A leaf candidate of osrReduceLoop's phase 1: vreg + folded recurrence.
// The start is held as SYMBOLIC PART + CONSTANT: `startSym` is the start with its
// constant terms removed (nullptr for a constant start), `start` the constants.
// Two members share an IV only when their symbolic parts are the same interned
// node, so `start` differences are real numbers -- falling back to 0 for a
// symbolic start would merge different values.
struct OsrCand {
    VReg v = NO_REG;
    const Scev* folded = nullptr;
    const Scev* startSym = nullptr;
    int64_t start = 0;
    int64_t step = 0;
};

// v := iv + delta, applied in osrReduceLoop's phase 3 by fresh rescan (expand
// invalidates Instruction*, so nothing may be held across it).
struct OsrOffset {
    VReg v = NO_REG;
    VReg iv = NO_REG;
    int64_t delta = 0;
};

// True iff v's SSA def-tree contains a genuine integer multiply / left-shift --
// i.e. reducing v ELIMINATES a multiply, which is OSR's entire purpose. A pure
// add/sub/lea/copy chain (a pointer-walk IV `p += elemsize`, or an address
// offset `base + i`) has NO multiply to reduce, AND its AddRec base is a runtime
// ADDRESS -- represented at this IR stage as a stack-slot sentinel constant
// (0x20000000-based). Materializing that sentinel as a preheader MOV_RI hands the
// loop a garbage pointer. The multiply is the ONLY trigger; we follow the
// additive/copy chain looking for one.
// Only a multiply INSIDE the loop counts: one computed outside (matmul's `i*n`
// in `i*n + j`) runs once whatever happens here, so reducing the sum removes
// nothing of it -- with symbolic starts absorbed by affineAddRec, such a sum
// would otherwise reduce on the strength of a multiply it never touches.
bool osrDefHasMul(const OsrMaps& maps, const std::unordered_set<CFGBlock*>& loopSet,
                  VReg v, int depth) {
    if (v == NO_REG || depth > 8) return false;
    auto bit = maps.defBlockOf.find(v);
    if (bit == maps.defBlockOf.end() || !loopSet.count(bit->second)) return false;
    auto it = maps.defOf.find(v);
    if (it == maps.defOf.end()) return false;   // param / phi / block live-in: no multiply
    const Instruction& D = *it->second;
    switch (D.op) {
        case Op::IMUL_RR: case Op::IMUL_RI: case Op::IMUL_RM:
        case Op::SHL_RR:  case Op::SHL_RI:  case Op::SHLX_RR:
            return true;
        case Op::ADD_RR:  case Op::SUB_RR:
            return osrDefHasMul(maps, loopSet, D.rs1, depth + 1) ||
                   osrDefHasMul(maps, loopSet, D.rs2, depth + 1);
        case Op::ADD_RI:  case Op::SUB_RI:
        case Op::LEA_R:   case Op::MOV_RR:  case Op::COPY:
        // An extension changes the width, not whether a multiply stands behind the
        // value. Without it, a no-wrap proof that makes `sext(2016 + 64k)` affine
        // would strand the chain: its source is skipped as having only affine users,
        // and the extension itself as having no multiply -- so nothing is reduced.
        case Op::MOVX_RR:
            return osrDefHasMul(maps, loopSet, D.rs1, depth + 1);
        default:
            return false;
    }
}

// Phase 1: collect leaf candidates (vreg + folded recurrence). SCEV on orig IR.
std::vector<OsrCand> osrCollectCands(ScalarEvolution& sev, LoopInfo* L, Function* fn,
                                     const OsrMaps& maps,
                                     const std::unordered_set<CFGBlock*>& loopSet, bool trace) {
    const auto& usesOf = maps.usesOf;
    // Is `U`'s RESULT itself affine-in-L? (an affine intermediate, not a real use.)
    // An extension never is: it changes the width, so it is where the value is
    // CONSUMED -- IVUsers' boundary. Its SCEV can equal its operand's (getExt's
    // identity fold), which would otherwise hide a narrow sum behind it.
    auto useIsAffine = [&](Instruction* U) -> bool {
        if (U->op == Op::MOVX_RR) return false;
        VReg ud = InstrAccess::getDef(*U);
        if (ud == NO_REG) return false;                    // store/branch/cmp: real use
        return sev.affineAddRec(sev.getSCEV(ud), L) != nullptr;
    };
    // Does `U` consume `v` as a memory ADDRESS operand (base or index)? Such a use
    // belongs to address-mode LSR (collectLsrUses/planLsr below), NOT scalar OSR:
    // reducing an address IV collides with the ScevExpander's existing address IV
    // (it returns the same vreg -- a self-map) and corrupts the walk. The classic
    // trap is a container copy loop `dst[i] = src[i]` whose element-scaled offset
    // `i * elemsize` is a genuine SHL yet only ever feeds the load/store address.
    auto useIsAddress = [&](Instruction* U, VReg v) -> bool {
        return memBaseReg(*U) == v || memIndexReg(*U) == v;
    };

    std::vector<OsrCand> cands;
    for (CFGBlock* B : L->blocks) {
        if (!B || !B->reachable || !B->irBlock || B->loop != L) continue;
        for (auto& I : B->irBlock->instructions) {
            if (I.op == OpRegistry::PHI) continue;
            VReg d = InstrAccess::getDef(I);
            if (d == NO_REG) continue;
            const Scev* folded = sev.affineAddRec(sev.getSCEV(d), L);
            if (!folded || !folded->step) continue;
            // Only a CONSTANT step is reduced. A symbolic one (`k*n` in the k loop, stepped by
            // n) was tried 2026-12-05 and measured slower: the new recurrence found no register
            // in a loop already over its budget and was loaded, added and stored back every
            // iteration (tiled_unroll4 +11.6% / +22.8% at 256). Traced,
            // not silent, so a loop that would want one is visible.
            if (folded->step->kind != ScevKind::Constant) {
                if (trace)
                    std::fprintf(stderr, "[LSR-OSR-SKIP] %s loop@%s v%d step=%s reason=a-symbolic-step\n",
                                 fn ? fn->name.c_str() : "?", blockId(L->header).c_str(), (int)d.num(),
                                 sev.str(folded->step).c_str());
                continue;
            }
            int64_t step = folded->step->constVal;
            if (step == 0) continue;
            auto it = usesOf.find(d);
            if (it == usesOf.end() || it->second.empty()) continue;   // dead -> DCE
            // The IV is built with 64-bit arithmetic. A narrow recurrence equals it in
            // every bit only when it provably stays in [0, 2^(8w)); otherwise only its
            // low `width` bytes do, and every use may read no more.
            const int w = folded->width;
            const bool narrowLowOnly = w >= 1 && w <= 4 &&
                                       !(folded->noWrap && sev.isKnownNonNegative(folded));
            bool allInLoop = true, anyArithUse = false, anyExtUse = false, readsWide = false;
            for (auto& pr : it->second) {
                if (!loopSet.count(pr.second)) { allInLoop = false; break; }
                // A genuine reducible use: consumed as a plain arithmetic operand --
                // neither an affine intermediate nor a memory base/index (LSR's job).
                if (!useIsAffine(pr.first) && !useIsAddress(pr.first, d)) anyArithUse = true;
                if (pr.first->op == Op::MOVX_RR) anyExtUse = true;
                if (narrowLowOnly &&
                    !InstrAccess::readsAtMostBytes(*pr.first, d, static_cast<uint8_t>(w)))
                    readsWide = true;
            }
            // Two reasons to reduce. (1) It removes a MULTIPLY (OSR proper): a
            // multiply in the def tree, step != +/-1. (2) It removes a narrow SUM
            // recomputed every iteration and consumed by an extension -- IVUsers'
            // sext boundary: `movsxd(i*n + j)` becomes `movsxd(iv)`, the shape clang
            // emits for a wrapping int index (no widening
            // without a no-wrap proof, so the sum stays 32-bit).
            const bool mulReason = step != 1 && step != -1 && osrDefHasMul(maps, loopSet, d, 0);
            static const bool narrowSumOn = kLsrOsrNarrowSum.asBool();
            const bool sumReason = narrowSumOn && narrowLowOnly && anyExtUse &&
                                   (I.op == Op::ADD_RR || I.op == Op::ADD_RI ||
                                    I.op == Op::SUB_RR || I.op == Op::SUB_RI ||
                                    I.op == Op::LEA_R);
            // Print WHY a candidate is not reduced (no silent "not reduced"). Only the filters below carry signal; dead or degenerate
            // values were dropped above.
            const char* why = !allInLoop                 ? "escapes-loop"
                            : !anyArithUse               ? "all-uses-affine-or-address"
                            : readsWide                  ? "a-use-reads-past-the-narrow-width"
                            : !mulReason && !sumReason   ? "no-multiply-and-no-narrow-sum"
                            :                              nullptr;
            if (trace && why && ((step != 1 && step != -1) || narrowLowOnly))
                std::fprintf(stderr, "[LSR-OSR-SKIP] %s loop@%s v%d step=%lld reason=%s\n",
                             fn ? fn->name.c_str() : "?",
                             blockId(L->header).c_str(), (int)d.num(), (long long)step, why);
            if (why) continue;
            const Scev* st = folded->operands.empty() ? nullptr : folded->operands[0];
            const Scev* startSym = nullptr;
            int64_t start = 0;
            if (st && st->kind == ScevKind::Constant) {
                start = st->constVal;
            } else if (st && st->kind == ScevKind::Add) {
                std::vector<const Scev*> rest;
                for (const Scev* o : st->operands) {
                    if (o->kind == ScevKind::Constant) start += o->constVal;
                    else rest.push_back(o);
                }
                startSym = rest.size() == 1 ? rest[0]
                                            : sev.getAdd(rest, st->typeWidth, st->typeSigned);
            } else {
                startSym = st;
            }
            cands.push_back({ d, folded, startSym, start, step });
        }
    }
    return cands;
}

// Phase 2: expand each folded recurrence to an additive IV (stable vreg map); fills
// `offsets` (members expressed as IV + delta) and `remap` (v -> materialized IV).
void osrExpandCands(ScevExpander& exp, LoopInfo* L, Function* fn,
                    const std::vector<OsrCand>& cands, bool trace,
                    std::vector<OsrOffset>& offsets, std::vector<std::pair<VReg, VReg>>& remap) {
    // Phase 2: expand each folded recurrence to an additive IV (stable vreg map).
    //
    // ONE IV PER RECURRENCE FAMILY, not one per candidate. `expandRecurrenceFresh`
    // is right for the reason given below -- plain `expand` hands back the very
    // chain being eliminated -- but calling it per candidate ALSO stops the new
    // IVs from being shared with each other, so N leaves of one family would get
    // N separate IVs, each live across the whole loop.
    //
    // SHARE ONE IV ACROSS A CONSTANT OFFSET, which is the case that actually
    // occurs. An unrolled body does NOT produce the same recurrence N times; it
    // produces `{0,+,32}`, `{4,+,32}`, `{8,+,32}`, ... -- one step, starts a
    // constant apart, so exact-SCEV dedup is correct and useless here. But
    // `{k,+,S}` is `{0,+,S} + k`, so ONE IV plus a constant covers the whole
    // family, and that constant is an ADD_RI which amMatchIndex already folds
    // into the memory displacement for free (the `[base + idx*4 + k*4]` form) --
    // LLVM's LSRUse/Formula carrying a BaseOffset. Without it an 8x-unrolled
    // `bins[data[i+k] & 255]` gets eight byte-offset PHIs in one header (11 spill
    // slots), every access addressing as `[rdx + rN]` instead of sharing
    // `[rdx + rsi*4 + N]`.
    //
    // The family key is the recurrence WITHOUT its start: (step node, loop,
    // width, signedness). Built from the parts rather than by interning a
    // zero-start node, since getAddRec is private to ScalarEvolution -- and the
    // parts are exactly what "same family" means.
    // The key also carries the start's SYMBOLIC part: `delta = c.start -
    // baseStart` is a difference of constants, true only between members whose
    // symbolic parts are the same node; sharing across different ones would merge
    // two values. `width` is the recurrence's own (`Scev::width`; an AddRec
    // carries no typeWidth).
    struct FamilyKey {
        const Scev* step;
        const LoopInfo* loop;
        int width;
        bool sign;
        const Scev* startSym;
        bool operator==(const FamilyKey& o) const {
            return step == o.step && loop == o.loop && width == o.width && sign == o.sign &&
                   startSym == o.startSym;
        }
    };
    struct FamilyKeyHash {
        size_t operator()(const FamilyKey& k) const {
            size_t h = std::hash<const void*>()(k.step);
            h = h * 31 + std::hash<const void*>()(k.loop);
            h = h * 31 + static_cast<size_t>(k.width);
            h = h * 31 + (k.sign ? 1u : 0u);
            h = h * 31 + std::hash<const void*>()(k.startSym);
            return h;
        }
    };
    struct Family { VReg iv = NO_REG; int64_t baseStart = 0; };
    std::unordered_map<FamilyKey, Family, FamilyKeyHash> familyOf;
    for (const OsrCand& c : cands) {
        // expandRecurrenceFresh, not expand: the plain reuse rule hands back any
        // dominating def with a matching SCEV, and for OSR that match is usually
        // the very computation being eliminated (hmap_u's `k*31` lowers to
        // `shl/sub` in the loop, whose SCEV IS {0,+,31}). Reducing a value to
        // that chain reports a rewrite and emits identical code.
        const FamilyKey key{ c.folded->step, L, c.folded->width,
                             c.folded->typeSigned, c.startSym };
        auto fam = familyOf.find(key);
        if (fam != familyOf.end() && fam->second.iv != NO_REG && fam->second.iv != c.v) {
            // Same family, different start: express this one as IV + delta and
            // let the address folder absorb the delta into the displacement.
            const int64_t delta = c.start - fam->second.baseStart;
            // The member becomes `iv + delta` as an ADD_RI, whose immediate is a
            // sign-extended imm32 on x86 (there is no add r64, imm64). A wider delta
            // cannot be one, nor a displacement for the address folder, so that
            // member takes its own IV below. (A stride of 2^32 would become
            // `add r13, 4294967296`, encoded as `add r13, 0`.)
            if (fitsSigned(delta, 4)) {
                if (delta == 0) {
                    remap.push_back({ c.v, fam->second.iv });
                } else {
                    offsets.push_back({ c.v, fam->second.iv, delta });
                }
                if (trace)
                    std::fprintf(stderr,
                        "[LSR-OSR-SHARE] %s loop@%s v%d -> IV v%d + %lld "
                        "{%lld,+,%lld}\n", fn ? fn->name.c_str() : "?",
                        blockId(L->header).c_str(), (int)c.v.num(), (int)fam->second.iv.num(),
                        (long long)delta, (long long)c.start, (long long)c.step);
                continue;
            }
            if (trace)
                std::fprintf(stderr,
                    "[LSR-OSR-SHARE] %s loop@%s v%d: delta %lld from IV v%d is not an "
                    "imm32 -> its own IV\n", fn ? fn->name.c_str() : "?",
                    blockId(L->header).c_str(), (int)c.v.num(), (long long)delta,
                    (int)fam->second.iv.num());
        }
        VReg iv = exp.expandRecurrenceFresh(c.folded, L->header, L);
        if (iv == NO_REG) continue;
        // Self-map: the expander already has a canonical IV for this recurrence and
        // it IS the candidate (c.v is the loop's own address/counter IV that a prior
        // pass materialized). Reducing v to itself strength-reduces nothing; recording
        // it would still flip didOSR and rewrite in place, corrupting the loop.
        if (iv == c.v) continue;
        // ScevExpander builds GPR arithmetic, and `iv` may be a register already in use, so
        // an XMM or mask candidate has no IV here: a register's file is fixed at its mint.
        if (InstrAccess::isXmmVirtual(c.v, fn) || InstrAccess::isMaskVirtual(c.v, fn))
            throw std::logic_error("LSR: v" + std::to_string(static_cast<int>(c.v.num())) + " in "
                                   + std::string(fn ? fn->name.c_str() : "?")
                                   + " is a non-GPR value with an integer recurrence");
        // No WIDTH carried from c.v, deliberately: `iv` came out of
        // ScevExpander, which builds 8-byte arithmetic whatever value it
        // reduces (see ScevExpander::mint). Inheriting c.v's narrow width would
        // claim a dword for a register the recurrence fills to 64 bits.
        remap.push_back({ c.v, iv });
        if (familyOf.find(key) == familyOf.end())
            familyOf[key] = Family{ iv, c.start };
        if (trace)
            std::fprintf(stderr, "[LSR-OSR-DO] %s loop@%s v%d -> IV v%d {%lld,+,%lld}\n",
                         fn ? fn->name.c_str() : "?", blockId(L->header).c_str(),
                         (int)c.v.num(), (int)iv.num(), (long long)c.start, (long long)c.step);
    }
}

// Phases 3 and 3b: rewrite the uses of the remapped values and the offset members.
void osrRewriteUses(LoopInfo* L, const std::vector<std::pair<VReg, VReg>>& remap,
                    const std::vector<OsrOffset>& offsets) {
    // Phase 3: rewrite uses by a FRESH rescan (usesOf's Instruction* may be stale
    // after expand's insertions). Every use of a reduced value was proven in-loop, so
    // the rescan is of L: nothing outside it names one.
    std::unordered_map<VReg, VReg> rm(remap.begin(), remap.end());
    auto sub = [&](VReg v) -> VReg { auto it = rm.find(v); return it != rm.end() ? it->second : v; };
    for (CFGBlock* b : L->blocks) {
        if (!b || !b->reachable || !b->irBlock) continue;
        for (auto& I : b->irBlock->instructions) {
            if (I.op == OpRegistry::PHI) {
                for (auto& a : I.callArgs) a = sub(a);
                continue;
            }
            I.rs1 = sub(I.rs1); I.rs2 = sub(I.rs2); I.rs3 = sub(I.rs3); I.mask = sub(I.mask);
            I.retValue = sub(I.retValue);
            for (auto& a : I.callArgs) a = sub(a);
            // A store's base is carried in rd (memBasePos == Rd) -- a use, not a def.
            if (memBasePos(I.op) == MemBasePos::Rd)
                I.rd = sub(I.rd);
        }
    }
    // Phase 3b: the offset family members. Their DEF is replaced by `iv + delta`
    // rather than their uses being remapped -- the uses then need no rewrite at
    // all, and the ADD_RI is what amMatchIndex folds into the memory
    // displacement, so for an address use it costs nothing. Done by fresh rescan
    // for the same reason phase 3 is: expand() invalidated every Instruction*. Of L
    // too: every member is defined in it.
    if (!offsets.empty()) {
        std::unordered_map<VReg, const OsrOffset*> offOf;
        for (const OsrOffset& o : offsets) offOf[o.v] = &o;
        for (CFGBlock* b : L->blocks) {
            if (!b || !b->reachable || !b->irBlock) continue;
            for (auto& I : b->irBlock->instructions) {
                if (I.op == OpRegistry::PHI) continue;
                const VReg d = InstrAccess::getDef(I);
                if (d == NO_REG) continue;
                auto it = offOf.find(d);
                if (it == offOf.end()) continue;
                Instruction add = Instr::add_ri(d, it->second->iv, it->second->delta);
                add.size = 8;                 // the expander builds 64-bit IVs
                I = add;
            }
        }
    }
}

size_t osrReduceLoop(CFG& cfg, ScalarEvolution& sev, ScevExpander& exp, LoopInfo* L,
                     OsrMaps& maps) {
    if (!L || !L->header || !L->header->irBlock) return 0;
    static const bool trace = kLsrOsrTrace.asBool();
    Function* fn = cfg.function;
    std::unordered_set<CFGBlock*> loopSet(L->blocks.begin(), L->blocks.end());

    // Both maps describe the IR as it stands (OsrMaps).
    if (!maps.valid) maps.build(cfg);
    const std::vector<OsrCand> cands = osrCollectCands(sev, L, fn, maps, loopSet, trace);
    if (cands.empty()) return 0;
    // Phase 2 inserts where the expander puts things and phase 3 rewrites inside L: those
    // blocks are re-indexed for the next loop, on every way out from here.
    const size_t touchMark = exp.writtenBlocks().size();
    auto refreshMaps = [&]() {
        std::vector<CFGBlock*> edited(L->blocks.begin(), L->blocks.end());
        const auto& t = exp.writtenBlocks();
        edited.insert(edited.end(), t.begin() + static_cast<std::ptrdiff_t>(touchMark), t.end());
        maps.refresh(edited);
    };

    std::vector<OsrOffset> offsets;
    std::vector<std::pair<VReg, VReg>> remap;              // v -> materialized IV
    osrExpandCands(exp, L, fn, cands, trace, offsets, remap);
    if (remap.empty() && offsets.empty()) { refreshMaps(); return 0; }

    osrRewriteUses(L, remap, offsets);
    if (trace) std::fflush(stderr);
    refreshMaps();
    return remap.size() + offsets.size();
}

// |b - i| as an unsigned magnitude, exact for any two int64s.
uint64_t exitTestDistance(int64_t b, int64_t i) {
    return b >= i ? static_cast<uint64_t>(b) - static_cast<uint64_t>(i)
                  : static_cast<uint64_t>(i) - static_cast<uint64_t>(b);
}

// One counter's attempt at exit-test replacement (replaceExitTest): the loop it runs on and the
// state the phases hand each other. Every phase returns false when the counter is declined.
struct ExitTestRun {
    CFG& cfg;
    ScalarEvolution& sev;
    ScevExpander& exp;
    LoopInfo* L;
    const std::vector<MaterializedRec>& recs;
    std::vector<CFGBlock*>& edited;
    CFGBlock* latch;
    CFGBlock* preheader;
    const char* fn;
    const LoopIV& iv;
    // Each value's defining instruction, as the IR stood when the replacement began.
    const DefInstrMap& defs;
    // The values live into one of the loop's exits or read by a phi there, when the caller
    // has liveness to say; null when it has not, and the reader scan covers the function.
    const std::unordered_set<VReg>* liveAfter;

    size_t cmpAt = SIZE_MAX;
    std::unordered_set<VReg> web{};
    const Instruction* cmpI = nullptr;
    const Instruction* advI = nullptr;
    std::unordered_set<VReg> readerDefs{};
    VReg rPhi = NO_REG;
    VReg rStepped = NO_REG;
    const Scev* rs = nullptr;
    int64_t K = 0;
    const Scev* Bs = nullptr;
    const Scev* Is = nullptr;
    OrderedCmp exitK = OrderedCmp::Lt;
    int64_t landOff = 0;
    uint8_t cmpSize = 0;
    bool constSpan = false;
    int64_t bC = 0;
    int64_t iC = 0;
    uint64_t absStep = 0;
    const Scev* endS = nullptr;
    VReg rUse = NO_REG;
    VReg endV = NO_REG;

    bool decline(const char* why) const;
    int64_t atCmpWidth(int64_t v) const;
    const Scev* toWide(const Scev* x);
    bool qualifies();
    bool findExitCompare();
    bool collectWeb();
    bool scanReaders();
    bool closeOverReaders(const std::vector<CFGBlock*>& blocks, std::unordered_set<VReg>& readers) const;
    bool findReplacement();
    bool setupBound();
    bool proveLanding();
    bool proveEntry();
    bool provePeriod();
    bool expandEnd();
    void rewriteCompare();
    void deleteCounter();
    bool tryReplace();
};

// EXIT-TEST REPLACEMENT: gcc's iv elimination (may_eliminate_iv / "Replacing
// exit test"), LLVM's LinearFunctionTestReplace. A counter that only drives its
// own exit test is an increment per iteration the loop does not need once some
// other recurrence of the loop can answer the test. ivopts treats that test as a
// USE in the same selection as the addresses; here it runs after the selection,
// over the recurrences it materialized.
//
// For a counter `c = {init,+,s}` exiting on `c <cmp> B` and a header recurrence
// `R = {R0,+,K*s}` with K > 0, the test becomes R's EQUALITY with its value where c
// lands: `c == Lc`  <=>  `R == R0 + K*(Lc - init)`, Lc = B for `>=` / `<=` (the
// counter steps onto B) and B + s for `>` / `<`. An ORDERED compare on R is not
// exact: R is any recurrence the formulas built (an address, a size_t index), its
// values are not proven to stay on one side of the compare's wrap point, and a
// signed one flips where R crosses 2^63. Equality is
// exact modulo 2^64 given three proofs, LLVM's LFTR and gcc's iv elimination alike:
//   landing -- c meets Lc exactly: a unit step, or a constant span s divides;
//   entry   -- c's first tested value has not passed Lc: init itself continues
//              (constants, a range, or a dominating guard -- the rotation's);
//   period  -- R does not come back round to its end value before c lands:
//              |K*s| times the number of tests stays below 2^64.
// The counter's phi, step and copies are then deleted: a dead phi<->step cycle is
// not something DCE removes.
//
// Declined whenever the counter has any other use, its exit value included --
// which after unrolling it usually does, since the remainder loop starts from it.
// `edited` gains the blocks it rewrote or deleted from (the expander records its own).
// `defs` is each value's defining instruction in the IR as it stands; `liveAfter`, the values
// live into the loop's exits or read by a phi there, or null (ExitTestRun::liveAfter).
bool replaceExitTest(CFG& cfg, ScalarEvolution& sev, ScevExpander& exp, LoopInfo* L,
                     const std::vector<MaterializedRec>& recs,
                     std::vector<CFGBlock*>& edited, const DefInstrMap& defs,
                     const std::unordered_set<VReg>* liveAfter) {
    if (!L || !L->header || !L->header->irBlock || L->backEdgeSources.size() != 1) return false;
    CFGBlock* latch = L->backEdgeSources[0];
    CFGBlock* preheader = loopEntryPred(L);
    if (!latch || !latch->irBlock || !preheader || !preheader->irBlock) return false;
    std::vector<LoopIV> ivs;
    if (!collectAffineIVs(cfg, L, ivs)) return false;
    const char* fn = cfg.function ? cfg.function->name.c_str() : "?";

    for (const LoopIV& iv : ivs) {
        ExitTestRun run{cfg, sev, exp, L, recs, edited, latch, preheader, fn, iv, defs, liveAfter};
        if (run.tryReplace()) return true;   // one counter per loop; the IR changed under the IV list
    }
    return false;
}

bool ExitTestRun::decline(const char* why) const {
    CFG_DEBUG_PRINT("LSR", "  exit-replace %s loop@%s counter v%d: declined, %s\n", fn,
                    blockId(L->header).c_str(), (int)iv.phiResult.num(), why);
    return false;
}

int64_t ExitTestRun::atCmpWidth(int64_t v) const {
    return cmpSize == 4 ? static_cast<int64_t>(static_cast<int32_t>(v)) : v;
}

// A 4-byte compare reads both sides as signed int32, so each is
// sign-extended FROM 4 bytes (getExt's width is the source width:
// `sext.4 v`) -- unless SCEV already holds it as an extension (a
// counter's start often is), where a second one builds a node that no
// longer cancels against the first.
const Scev* ExitTestRun::toWide(const Scev* x) {
    if (x->kind == ScevKind::Constant) return x;
    if (x->kind == ScevKind::SExt || x->kind == ScevKind::ZExt) return x;
    return sev.getExt(ScevKind::SExt, x, 4);
}

bool ExitTestRun::qualifies() {
    if (!iv.hasBound || iv.step == 0 || !iv.exitingBlock) return false;
    if (!iv.boundSigned || (iv.boundCmpSize != 4 && iv.boundCmpSize != 8)) {
        decline("not a signed 4- or 8-byte ordered test");
        return false;
    }
    if (!DominanceAnalysis::dominates(iv.exitingBlock, latch)) { decline("exit does not dominate the latch"); return false; }
    const Scev* cs = sev.getSCEV(iv.phiResult);
    if (!cs || cs->kind != ScevKind::AddRec || cs->loop != L || !cs->noWrap) {
        decline("counter not proven no-wrap");
        return false;
    }
    return true;
}

bool ExitTestRun::findExitCompare() {
    // The exit compare: the ordered Jcc in the exiting block and its CMP.
    auto& eins = iv.exitingBlock->irBlock->instructions;
    for (size_t k = 1; k < eins.size(); ++k)
        if (isRecognizedOrderedJump(eins[k].op) &&
            (eins[k - 1].op == Op::CMP_RR || eins[k - 1].op == Op::CMP_RI)) { cmpAt = k - 1; break; }
    if (cmpAt == SIZE_MAX) { decline("no ordered compare in the exiting block"); return false; }
    return true;
}

bool ExitTestRun::collectWeb() {
    auto& eins = iv.exitingBlock->irBlock->instructions;
    // The counter's web: phi, stepped value, and the copies/extensions that
    // carry one of them into the compare. Anything else reading the web
    // keeps the counter alive and makes the rewrite pointless.
    web = {iv.phiResult, iv.stepped};
    VReg v = eins[cmpAt].rs1;
    bool chainOk = true;
    while (!web.count(v)) {
        const Instruction* dp = defInstrOf(defs, v);
        if (!dp) { chainOk = false; break; }
        const Instruction& D = *dp;
        if (D.op != Op::COPY && D.op != Op::MOV_RR && D.op != Op::MOVX_RR) { chainOk = false; break; }
        web.insert(v);
        v = D.rs1;
    }
    if (!chainOk) { decline("the compare does not read the counter through copies"); return false; }
    cmpI = &eins[cmpAt];
    advI = (iv.advance && iv.advance->irBlock &&
            iv.advanceIdx >= 0 &&
            static_cast<size_t>(iv.advanceIdx) < iv.advance->irBlock->instructions.size())
        ? &iv.advance->irBlock->instructions[iv.advanceIdx] : nullptr;
    // The advance is the counter's step even when a copy carries it to the phi (`add v116,
    // v105, 1 ; mov v117, v116`, `stepped` the copy): its def is the web's too. The reader
    // scan below skips the advance, so without this its def would be neither web nor reader,
    // and the deletion would leave it reading the deleted phi.
    if (advI) {
        const VReg advDef = InstrAccess::getDef(*advI);
        if (advDef != NO_REG) web.insert(advDef);
    }
    return true;
}

bool ExitTestRun::scanReaders() {
    // What else READS the counter. The formula path has just moved every
    // address off it, so the old index arithmetic (`lea r, [i + i*2]`) still
    // reads it but now feeds nothing. Such readers are the transitive closure
    // of the web's uses, and they go with the counter -- they would otherwise
    // read a vreg that no longer exists. The counter is LIVE, and the rewrite
    // declined, if any reader escapes that closure: one with no result (a
    // store, a call), one with side effects, a phi, or one outside the loop
    // (an exit value). Only counter-derived values are ever considered: a
    // whole-function dead sweep would trust getAllUses for uses it does not
    // report (the return value), and delete live code.
    // Tracked by DEF VREG, not address: materializing the bound below inserts
    // into the preheader, which can move its instructions.
    //
    // A reader outside the loop reads a value the loop defines, so that value is live into
    // one of the loop's exits or read by a phi there: with `liveAfter` (those values) only
    // the loop's own blocks are scanned, where the scan of every block per loop was loops x
    // function.
    CFG_PASS_TIME("LSR::ExitTest.ScanReaders");
    bool otherUse = false;
    if (liveAfter) {
        std::vector<CFGBlock*> own;
        for (CFGBlock* b : L->blocks) if (b) own.push_back(b);
        otherUse = closeOverReaders(own, readerDefs);
        for (auto it = web.begin(); !otherUse && it != web.end(); ++it) otherUse = liveAfter->count(*it) != 0;
        for (auto it = readerDefs.begin(); !otherUse && it != readerDefs.end(); ++it) otherUse = liveAfter->count(*it) != 0;
        if (phorm_verify::enabled()) {
            CFG_PASS_TIME("Verify::LsrExitTestReaders");
            std::vector<CFGBlock*> all;
            for (auto& b : cfg.blocks) all.push_back(b.get());
            std::unordered_set<VReg> wholeReaders;
            const bool wholeOther = closeOverReaders(all, wholeReaders);
            if (wholeOther != otherUse || (!otherUse && wholeReaders != readerDefs))
                phorm_verify::record("lsr", fn, blockId(L->header), "exit-test-readers",
                                     std::string("the counter's readers by the loop's blocks and its exits' liveness (") +
                                         (otherUse ? "another use" : "none besides its own") + ", " +
                                         std::to_string(readerDefs.size()) + " dead reader(s)) against a scan of the function (" +
                                         (wholeOther ? "another use" : "none besides its own") + ", " +
                                         std::to_string(wholeReaders.size()) + ")");
        }
    } else {
        std::vector<CFGBlock*> all;
        for (auto& b : cfg.blocks) all.push_back(b.get());
        otherUse = closeOverReaders(all, readerDefs);
    }
    if (otherUse) { decline("the counter has another use (an exit value, an address)"); return false; }
    return true;
}

// The closure of the web's readers over `blocks`, into `readers` (the values those readers
// define). True when a reader escapes it: one with no result, one with side effects, a phi,
// or one outside the loop.
bool ExitTestRun::closeOverReaders(const std::vector<CFGBlock*>& blocks,
                                   std::unordered_set<VReg>& readers) const {
    std::unordered_set<CFGBlock*> loopBlocks(L->blocks.begin(), L->blocks.end());
    for (bool more = true; more; ) {
        more = false;
        for (CFGBlock* b : blocks) {
            if (!b || !b->reachable || !b->irBlock) continue;
            for (const Instruction& I : b->irBlock->instructions) {
                if (&I == cmpI || &I == advI) continue;
                const VReg d = InstrAccess::getDef(I);
                if (d != NO_REG && (web.count(d) || readers.count(d))) continue;
                VRegList us; InstrAccess::getAllUses(I, us);
                bool reads = false;
                for (VReg u : us) if (web.count(u) || readers.count(u)) { reads = true; break; }
                if (!reads) continue;
                if (d == NO_REG || InstrAccess::hasSideEffects(I.op) ||
                    I.op == OpRegistry::PHI || !loopBlocks.count(b))
                    return true;
                readers.insert(d);
                more = true;
            }
        }
    }
    return false;
}

bool ExitTestRun::findReplacement() {
    // A replacement: a recurrence the formulas just materialized for THIS
    // loop whose step is a positive whole multiple of the counter's.
    auto& hins = L->header->irBlock->instructions;
    const int latchSlot = cfgPredSlot(L->header, latch);
    if (latchSlot < 0) { decline("latch is not a header predecessor"); return false; }
    const size_t latchPos = static_cast<size_t>(latchSlot);
    for (const MaterializedRec& m : recs) {
        const Scev* s = m.rec;
        if (m.phi == iv.phiResult || s->operands.empty() ||
            !s->step || s->step->kind != ScevKind::Constant) continue;
        const int64_t S = s->step->constVal;
        if (S % iv.step != 0 || S / iv.step <= 0) continue;
        const Instruction* P = nullptr;
        for (const Instruction& I : hins)
            if (I.op == OpRegistry::PHI && I.rd == m.phi) { P = &I; break; }
        if (!P || P->callArgs.size() <= latchPos) continue;
        rPhi = m.phi; rStepped = P->callArgs[latchPos]; rs = s; K = S / iv.step;
        break;
    }
    if (rPhi == NO_REG) { decline("no other recurrence of this loop with a multiple step"); return false; }
    return true;
}

bool ExitTestRun::setupBound() {
    // The bound, R's value where the counter would reach B.
    Bs = iv.boundReg != NO_REG ? sev.getSCEV(iv.boundReg) : sev.getConstant(iv.boundConst);
    Is = sev.getSCEV(iv.init);
    if (!Bs || !Is || governingAddRec(Bs, L) || governingAddRec(Is, L)) {
        decline("bound or start not invariant");
        return false;
    }
    if (rs->width != 8) { decline("R is narrower than the 8-byte compare"); return false; }

    // Where c lands: B, or one step past it for a test that exits only beyond B.
    exitK = static_cast<OrderedCmp>(iv.boundCmpKind);
    if ((iv.step > 0 && exitK == OrderedCmp::Gt) || (iv.step < 0 && exitK == OrderedCmp::Lt))
        landOff = iv.step;
    else if (!(iv.step > 0 && exitK == OrderedCmp::Ge) && !(iv.step < 0 && exitK == OrderedCmp::Le)) {
        decline("the exit test runs against the step");
        return false;
    }
    cmpSize = static_cast<uint8_t>(iv.boundCmpSize);
    constSpan = Bs->kind == ScevKind::Constant && Is->kind == ScevKind::Constant;
    bC = constSpan ? atCmpWidth(Bs->constVal) : 0;
    iC = constSpan ? atCmpWidth(Is->constVal) : 0;
    absStep = iv.step > 0 ? static_cast<uint64_t>(iv.step)
                          : 0 - static_cast<uint64_t>(iv.step);
    return true;
}

bool ExitTestRun::proveLanding() {
    // Landing.
    if (absStep != 1 && !(constSpan && exitTestDistance(bC, iC) % absStep == 0)) {
        decline("a non-unit step may step over its bound");
        return false;
    }
    return true;
}

bool ExitTestRun::proveEntry() {
    // Entry: c's continue test holds on init.
    bool entered = false;
    if (constSpan) {
        switch (exitK) {
            case OrderedCmp::Lt: entered = !(iC <  bC); break;
            case OrderedCmp::Le: entered = !(iC <= bC); break;
            case OrderedCmp::Gt: entered = !(iC >  bC); break;
            case OrderedCmp::Ge: entered = !(iC >= bC); break;
        }
    } else {
        ScevPred cont = ScevPred::SLT;
        Op exitJcc = Op::X86_JGE;
        switch (exitK) {
            case OrderedCmp::Lt: cont = ScevPred::SGE; exitJcc = Op::X86_JL;  break;
            case OrderedCmp::Le: cont = ScevPred::SGT; exitJcc = Op::X86_JLE; break;
            case OrderedCmp::Gt: cont = ScevPred::SLE; exitJcc = Op::X86_JG;  break;
            case OrderedCmp::Ge: cont = ScevPred::SLT; exitJcc = Op::X86_JGE; break;
        }
        entered = sev.isKnownPredicate(cont, Is, Bs);
        if (!entered && cfg.function) {
            Instruction g;
            g.op   = iv.boundReg != NO_REG ? Op::CMP_RR : Op::CMP_RI;
            g.rs1  = iv.init;
            g.rs2  = iv.boundReg;
            g.imm  = iv.boundReg != NO_REG ? 0 : iv.boundConst;
            g.size = cmpSize;
            bool taken = false;
            entered = decidedByDominatingGuard(*cfg.function, L->header, g, exitJcc, defs, taken) &&
                      !taken;
        }
    }
    if (!entered) { decline("not proven entered with the counter before its bound"); return false; }
    return true;
}

bool ExitTestRun::provePeriod() {
    // Period: at most |B - init| / |s| + 2 tests, each moving R by |K*s|.
    uint64_t span = 0;
    if (constSpan) {
        span = exitTestDistance(bC, iC);
    } else if (cmpSize == 4) {
        span = 0xFFFFFFFFull;                 // two int32 values
    } else {
        const ScevRange rb = sev.getRange(Bs), ri = sev.getRange(Is);
        if (rb.full || ri.full) { decline("an 8-byte bound or start with no known range"); return false; }
        span = iv.step > 0 ? (rb.hi > ri.lo ? exitTestDistance(rb.hi, ri.lo) : 0)
                           : (ri.hi > rb.lo ? exitTestDistance(ri.hi, rb.lo) : 0);
    }
    const int64_t S = rs->step->constVal;
    const uint64_t absS = S > 0 ? static_cast<uint64_t>(S) : 0 - static_cast<uint64_t>(S);
    const uint64_t tests = span / absStep + 2;
    if (absS == 0 || tests < 2 || tests > UINT64_MAX / absS) {
        decline("R may come round to its end value before the counter lands");
        return false;
    }
    return true;
}

bool ExitTestRun::expandEnd() {
    auto& eins = iv.exitingBlock->irBlock->instructions;
    if (iv.boundCmpSize == 4) {
        Bs = toWide(Bs);
        Is = toWide(Is);
    }
    const Scev* diff = sev.getAdd({Bs, sev.getMul2(sev.getConstant(-1), Is, 0, false),
                                   sev.getConstant(landOff)}, 0, false);
    endS = sev.getAdd({rs->operands[0], sev.getMul2(sev.getConstant(K), diff, 0, false)}, 0, false);

    // Which R value the compare reads. A test on the stepped counter reads R's
    // stepped value when that is computed before the compare; otherwise R's
    // phi against the bound taken back one step.
    rUse = rPhi;
    if (iv.boundOnStepped) {
        auto it = defs.find(rStepped);
        bool before = false;
        if (it != defs.end()) {
            for (size_t k = 0; k < cmpAt; ++k) if (&eins[k] == it->second) { before = true; break; }
            if (!before)
                for (CFGBlock* b : L->blocks)
                    if (b != iv.exitingBlock && b->irBlock &&
                        DominanceAnalysis::dominates(b, iv.exitingBlock))
                        for (const Instruction& I : b->irBlock->instructions)
                            if (&I == it->second) before = true;
        }
        if (before) rUse = rStepped;
        else endS = sev.getAdd({endS, sev.getConstant(-rs->step->constVal)}, 0, false);
    }
    endV = exp.expandShared(endS, preheader);
    if (endV == NO_REG) {
        CFG_DEBUG_PRINT("LSR", "  exit-replace: bound %s at %s does not expand\n",
                        sev.str(endS).c_str(), blockId(preheader).c_str());
        decline("cannot materialize the bound");
        return false;
    }
    return true;
}

void ExitTestRun::rewriteCompare() {
    Instruction& cmp = iv.exitingBlock->irBlock->instructions[cmpAt];
    Instruction& jcc = iv.exitingBlock->irBlock->instructions[cmpAt + 1];
    bool continueTaken = false;
    for (CFGBlock* b : L->blocks)
        if (b->irBlock && b->irBlock == jcc.targetBlock) continueTaken = true;
    CFG_DEBUG_PRINT("LSR", "  exit-replace %s loop@%s: `%s` -> cmp v%d, v%d; %s (8 bytes; R = %s, K=%lld)\n",
                    fn, blockId(L->header).c_str(), renderInstr(cmp).c_str(),
                    (int)rUse.num(), (int)endV.num(), continueTaken ? "jne" : "je",
                    sev.str(rs).c_str(), (long long)K);
    cmp.op   = Op::CMP_RR;
    cmp.rs1  = rUse;
    cmp.rs2  = endV;
    cmp.imm  = 0;
    cmp.size = 8;
    jcc.op   = continueTaken ? Op::X86_JNE : Op::X86_JE;
}

void ExitTestRun::deleteCounter() {
    // Delete the counter -- its phi, its step, the copies into the old
    // compare -- and its readers.
    std::unordered_set<VReg> dead(web.begin(), web.end());
    dead.insert(readerDefs.begin(), readerDefs.end());
    exp.forget(dead);
    edited.push_back(iv.exitingBlock);
    for (auto& b : cfg.blocks) {
        if (!b->irBlock) continue;
        auto& ins = b->irBlock->instructions;
        const size_t had = ins.size();
        ins.erase(std::remove_if(ins.begin(), ins.end(), [&](const Instruction& I) {
                      const VReg d = InstrAccess::getDef(I);
                      return d != NO_REG && (web.count(d) != 0 || readerDefs.count(d) != 0);
                  }), ins.end());
        if (ins.size() != had) edited.push_back(b.get());
    }
}

bool ExitTestRun::tryReplace() {
    if (!qualifies()) return false;
    if (!findExitCompare()) return false;
    if (!collectWeb()) return false;
    if (!scanReaders()) return false;
    if (!findReplacement()) return false;
    if (!setupBound()) return false;
    if (!proveLanding()) return false;
    if (!proveEntry()) return false;
    if (!provePeriod()) return false;
    if (!expandEnd()) return false;
    rewriteCompare();
    deleteCounter();
    return true;
}

// A base the shape path hoisted into a preheader: the vreg holding it, and that block.
struct LsrHoistedBase { VReg v; CFGBlock* blk; };

// A loop's region for the formula path: its blocks plus its preheader, and the blocks it
// leaves to. See LsrRun::staleBlocks.
struct LsrRegion {
    CFGBlock* preheader;
    std::vector<CFGBlock*> blocks;
    std::unordered_set<CFGBlock*> inRegion;
    std::vector<CFGBlock*> exits;
};

// What a region's edits are judged against, read while liveness is current.
struct LsrRegionBefore {
    bool haveLiveIn = false;
    std::unordered_set<VReg> liveIn, exitLiveIn, reads, defs;
    std::vector<VReg> phys;
};

// What the formula path counts in a loop before the pass adds anything.
struct LsrLoopCensus {
    unsigned phiRegs = 0, phisSeen = 0, phisIV = 0, phisFP = 0;
    std::set<VReg> definedInLoop, invariantUses;
};

// The loop's trip estimate and body shape the formula costs read.
struct LsrLoopProfile {
    unsigned niters;
    const char* nitersSrc;
    bool bodyHasCall;
    bool storeBound;
};

// One shape-path group: the uses sharing governing recurrence `R`, and its shared index.
struct LsrShapeGroup {
    const Scev* R;
    size_t distinct;   // distinct index VALUES across the group
    // The shared index target is the recurrence's PHI. When R is the loop's
    // OWN IV, ScevExpander returns the existing phi via dominating-reuse (no
    // new IV, already live across the body). But R can also be a DERIVED
    // recurrence (e.g. `i*16` canonicalizes to {0,+,16} once getMul
    // distributes a constant into an AddRec), for which expand MINTS a new
    // IV phi + stepped add as a SIDE EFFECT. Materialize that LAZILY -- only
    // when a use actually commits to re-indexing onto it -- else a group whose
    // uses all fall through their rewrite gates (index-unify turned off, a
    // failed profit/legality gate) would ORPHAN the freshly-minted IV into a
    // dead phi<->step cycle that survives to regalloc (uncolored-vreg abort).
    VReg phi = NO_REG;
    bool phiTried = false;
};

// runLoopStrengthReduce's state across one function's loops.
struct LsrRun {
    CFG& cfg;
    AnalysisManager& am;
    Function* fn;
    ScalarEvolution& sev;
    ScevExpander& exp;
    // The register budget pressure is priced against -- LLVM's
    // `TTI->getNumberOfRegisters() - 1`. Read from the allocator that will
    // actually colour this function, so it tracks the frame-pointer policy
    // instead of assuming a fixed 16.
    const uint32_t allocatable;
    // The budget is `allocatable` itself, NOT one less. The reserve lives in
    // the pressure curve as GCC's target_res_regs rather than being folded into
    // the budget the way LLVM's `getNumberOfRegisters() - 1` does -- so there
    // is no separate budget variable here: `allocatable` IS it.
    size_t changed{};
    // The formula path's running working set, FUNCTION-scoped: a register a
    // previous use already brought into play is free for the next one, which is
    // how sharing gets priced instead of vetoed.
    std::set<const Scev*> formulaRegs{};
    // Hoisted bases, keyed (origBase, useScale, invariant) -> the vregs holding
    // `base + scale*inv`. FUNCTION-scoped, not per-loop: in a nest, several
    // loops legitimately want the SAME invariant (matmul's i*n and k*n are
    // invariant in every loop below the one that defines them), and a per-loop
    // map would make each of them expand its own copy -- several live values
    // holding one number (`mov rax,r9 / shl rax,3 / add rax,rcx` written to
    // different slots), inflating the register pressure that forces a spill.
    //
    // A vector per key, not a single vreg: a base hoisted into one loop's
    // preheader does not necessarily dominate another's, so reuse is gated on
    // DOMINANCE and a non-dominating entry falls through to a fresh expand
    // rather than being overwritten (which would strand the earlier loop's
    // users).
    //
    // The block is stored with the vreg, and reuse tests
    // DominanceAnalysis::dominates on it. ScevExpander::availableAt CANNOT be
    // used here: its defBlk_ map is built once at construction, so a vreg minted
    // afterwards is absent and it answers `true` ("param / entry value:
    // dominates all"). That silently admits a base from a sibling preheader and
    // produces a use of an undefined value that survives to RegRewrite
    // (`uncolored virtual register ... strict-ssa-undef`).
    std::map<std::tuple<VReg, int, const Scev*>, std::vector<LsrHoistedBase>> hoisted{};

    // LIVENESS IS REBUILT ONLY WHERE AN EDIT CAN HAVE MOVED IT. Rebuilding it after every
    // loop that changed would make the pass loops x function. A loop's edits land in its region,
    // the preheader plus the loop's blocks, and the preheader is the region's only entry
    // from outside, so liveness anywhere else changes only if the preheader's live-in set
    // does. After an edit that stays in the region, that set is recomputed from the region
    // alone (what it reads, plus what is live into its exits, less what it defines) and
    // compared with liveness's own: equal, and only the region is stale; different, or an
    // edit outside the region, and all of it is. A query touching stale blocks re-solves
    // just those (KeptLiveness, the rows every query here reads); only a query after an
    // edit that left the region rebuilds the whole function's liveness.
    std::unordered_set<CFGBlock*> staleBlocks{};
    bool staleAll{};
    KeptLiveness kept{};
    bool keptBuilt{};
    bool keptEdited{};   // the analysis's cached liveness no longer describes the IR

    // Each value's defining instruction for the exit-test replacement, built at the first one
    // and re-read over the blocks edited since (defStale) before each later one: a map of the
    // whole function per loop is loops x function.
    std::optional<DefInstrIndex> defIndex{};
    std::vector<CFGBlock*> defStale{};
    size_t defWrittenMark{};   // how many of the expander's written blocks the index has read
    const DefInstrMap& currentDefs();
    void noteDefEdits(const LsrRegion& rg, const std::vector<CFGBlock*>& more);

    // Fresh-vreg minting for hoisted-base computes emitted into a preheader.
    // MUST route through the expander's mint (`exp.mint()`), NOT a second local
    // counter: LSR interleaves exp.expand() with its own base mints, and two
    // counters both seeded from computeMaxVReg() hand out OVERLAPPING vreg
    // numbers -> an SSA double-def the graph-colouring allocator aliases onto one
    // register (a null-base miscompile).
    VReg mint() { return exp.mint(); }

    void formulaLoop(LoopInfo* L, std::vector<LsrUse>& uses);
    LsrRegion regionOf(LoopInfo* L);
    void refreshStaleLiveness(const LsrRegion& rg);
    void measurePressure(LoopInfo* L, const LsrRegion& rg, const LsrLoopCensus& census,
                         LsrRegionBefore& before, unsigned& lsrAvail,
                         std::vector<VReg>& liveOutInvariants);
    void verifyKeptLiveness(LoopInfo* L, const LsrRegion& rg, const LsrRegionBefore& before,
                            const PressureBudget& bud, const PressurePolicy& pol,
                            const PressureResult& pr);
    LsrLoopProfile profileLoop(LoopInfo* L);
    void applyLoop(LoopInfo* L, std::vector<LsrUse>& uses, const LsrRegion& rg,
                   const LsrRegionBefore& before, unsigned lsrAvail, unsigned baselineRegs,
                   const LsrLoopProfile& prof, const std::vector<VReg>& liveOutInvariants);
    void shapeLoop(LoopInfo* L, std::vector<LsrUse>& uses);
    bool ensurePhi(LsrShapeGroup& g, LoopInfo* L);
    void rewriteShapeUse(LoopInfo* L, LsrShapeGroup& g, LsrUse* u);
    bool hoistBase(LoopInfo* L, LsrUse* u, const Scev* inv, Instruction* uOp, VReg& newBase);
};

// The virtual registers the region reads and defines, and the physical-register mentions in
// order: those are not SSA, so any change to them counts as a change. A phi reads each input
// on the edge it arrives by, so an input counts where its predecessor is in the region: a
// phi in an exit reads on the region's edge, and a phi in the preheader reads on an edge
// from outside, which is no read of the region's (its input is live out of that
// predecessor, not into the preheader).
void readLsrRegion(const LsrRegion& rg, std::unordered_set<VReg>& reads,
                   std::unordered_set<VReg>& defs, std::vector<VReg>& phys) {
    VRegList u;
    for (CFGBlock* b : rg.blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                for (size_t p = 0; p < b->predecessors.size() && p < in.callArgs.size(); ++p) {
                    const VReg a = in.callArgs[p];
                    if (a == NO_REG || !rg.inRegion.count(b->predecessors[p])) continue;
                    if (x64::isVirtualReg(a)) reads.insert(a);
                    else phys.push_back(a);
                }
            } else {
                u.clear();
                InstrAccess::getAllUses(in, u);
                for (VReg x : u) {
                    if (x == NO_REG) continue;
                    if (x64::isVirtualReg(x)) reads.insert(x);
                    else phys.push_back(x);
                }
            }
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            if (x64::isVirtualReg(d)) defs.insert(d);
            else { phys.push_back(NO_REG); phys.push_back(d); }
        }
        phys.push_back(NO_REG);
    }
    for (CFGBlock* s : rg.exits) {
        if (!s->irBlock) continue;
        for (const Instruction& in : s->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) break;
            for (size_t p = 0; p < s->predecessors.size() && p < in.callArgs.size(); ++p) {
                if (!rg.inRegion.count(s->predecessors[p])) continue;
                const VReg a = in.callArgs[p];
                if (a == NO_REG) continue;
                if (x64::isVirtualReg(a)) reads.insert(a);
                else phys.push_back(a);
            }
        }
    }
}

// What this loop already needs, before the pass adds anything --
// GCC's regs_used, counted the way GCC counts it: the loop
// header's phis, skipping the ones that are induction variables
// (those are what the pass is choosing) and the ones that live in
// the other register file. A phi at the header is a value carried
// around the loop, which is exactly a register the loop occupies.
//
// Deliberately syntactic. A liveness-based peak would be a finer
// number, but liveness is not valid to query at this point in the
// pipeline -- asking for it here faulted inside computePressure --
// and GCC does not use one either.
LsrLoopCensus lsrLoopCensus(ScalarEvolution& sev, LoopInfo* L) {
    LsrLoopCensus c;
    if (L->header && L->header->irBlock) {
        for (const Instruction& in : L->header->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) continue;
            ++c.phisSeen;
            if (in.isRdFP()) { ++c.phisFP; continue; }
            if (in.rd == NO_REG) continue;
            const Scev* s = sev.getSCEV(in.rd);
            if (s && governingAddRec(s, L) != nullptr) { ++c.phisIV; continue; }
            ++c.phiRegs;
        }
    }
    // GCC's SECOND component: loop INVARIANTS the body actually uses.
    // On this nest the header carries only its own IV, so the phi count
    // alone reports 0 -- while the boundary is holding the three array
    // bases, the extents and the bounds. Those are the registers the
    // loop occupies, and leaving them out would make the model believe
    // an empty machine.
    for (CFGBlock* b : L->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (in.rd != NO_REG) c.definedInLoop.insert(in.rd);
    }
    for (CFGBlock* b : L->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) continue;   // edge values, not uses
            if (in.rs1 != NO_REG && !in.isRsFP() && !c.definedInLoop.count(in.rs1))
                c.invariantUses.insert(in.rs1);
            if (in.rs2 != NO_REG && !in.isRsFP() && !c.definedInLoop.count(in.rs2))
                c.invariantUses.insert(in.rs2);
        }
    }
    return c;
}

// FORMULA PATH (PHORM_LSR_FORMULA): re-derive each address from its SCEV,
// price the candidates against the registers already in play, and expand
// the winner. Replaces the shape-matching path wholesale for this
// loop -- the two must not both rewrite the same memops.
void LsrRun::formulaLoop(LoopInfo* L, std::vector<LsrUse>& uses) {
    const LsrLoopCensus census = lsrLoopCensus(sev, L);
    // A FULL MACHINE belongs in the BUDGET, not in n_old.
    //
    // GCC's `n_old` in estimate_reg_pressure_cost is the registers the
    // OTHER CANDIDATES hold -- the same units as `n_new`. Putting the
    // loop's whole peak there is badly wrong (tiled_unroll4 -1.53% ->
    // +25.33%): it drives every candidate into the spill regime, where the
    // pressure term swamps every address-quality difference and LSR
    // degenerates into "minimise register count".
    //
    // But the machine really IS full, and the model has to see it: on
    // tiled's hot loop the boundary count reports 4 of 15, so
    // `needed = 4 + 3 = 7`, `7 + kResRegs < 15`, and pressure() returns
    // ZERO -- LSR is told the formula is free, takes it, and the
    // allocator then spills (36 -> 44 reloads) for a hot body that does
    // not change at all.
    //
    // So split the two quantities where they belong:
    //   n_old      = carried phis -- the OTHER IVs, candidate scale.
    //   available  = allocatable MINUS the invariant pressure at the
    //                peak, i.e. the registers already committed to
    //                values LSR does not control.
    // `defsInRegion` is what the shared model splits on: a live vreg
    // defined OUTSIDE the loop is invariant, one defined inside is
    // local. LSR's candidates are local, so `invGprAtPeak` is exactly
    // "what LSR cannot have". Charging invariants to n_old as well
    // would double-count them, which is why they leave n_old here.
    const unsigned baselineRegs = census.phiRegs;
    unsigned lsrAvail     = allocatable;
    // Invariants live OUT of the loop: needed past it (or by the next
    // entry, in a nest), so they hold a register through the whole loop
    // whatever LSR picks, and the budget above already deducts them.
    // A formula reusing one adds no register. Charging it as new would
    // let a pointer IV tie the shared index on strfind's needle, although
    // the pointer keeps the needle base live too (every entry re-seeds it),
    // so it really costs one more register -- in a 3-register budget, a
    // spill of the base and a reload per haystack position.
    std::vector<VReg> liveOutInvariants;
    // This loop's region and the blocks it leaves to; see staleBlocks.
    const LsrRegion rg = regionOf(L);
    refreshStaleLiveness(rg);
    LsrRegionBefore before;
    measurePressure(L, rg, census, before, lsrAvail, liveOutInvariants);
    CFG_DEBUG_PRINT("LSR",
        "  loop@%s: n_old %u carried phi(s), budget %u of %u GPRs"
        " (invariant peak took %u) [%zu live invariant(s), %zu live out;"
        " header phis: %u seen, %u IVs of this loop, %u in the FP file]\n",
        blockId(L->header).c_str(),
        baselineRegs, lsrAvail, allocatable,
        allocatable > lsrAvail ? allocatable - lsrAvail : 0u,
        census.invariantUses.size(), liveOutInvariants.size(), census.phisSeen, census.phisIV,
        census.phisFP);
    const LsrLoopProfile prof = profileLoop(L);
    applyLoop(L, uses, rg, before, lsrAvail, baselineRegs, prof, liveOutInvariants);
}

LsrRegion LsrRun::regionOf(LoopInfo* L) {
    LsrRegion rg;
    rg.preheader = loopEntryPred(L);
    for (CFGBlock* b : L->blocks) if (b) rg.blocks.push_back(b);
    if (rg.preheader) rg.blocks.push_back(rg.preheader);
    rg.inRegion.insert(rg.blocks.begin(), rg.blocks.end());
    std::unordered_set<CFGBlock*> seenExit;
    for (CFGBlock* b : rg.blocks)
        for (CFGBlock* s : b->successors)
            if (s && !rg.inRegion.count(s) && seenExit.insert(s).second) rg.exits.push_back(s);
    return rg;
}

// Bring liveness current for `rg` before it is read: re-solve the stale blocks, or rebuild
// the function's liveness when an edit left its region. See staleBlocks.
void LsrRun::refreshStaleLiveness(const LsrRegion& rg) {
    if (!staleAll && staleBlocks.empty()) return;
    bool touches = staleAll || !rg.preheader;
    for (CFGBlock* b : rg.blocks) touches = touches || staleBlocks.count(b);
    for (CFGBlock* s : rg.exits) touches = touches || staleBlocks.count(s);
    if (touches && (staleAll || !keptBuilt)) {
        CFG_PASS_COUNT(staleAll ? "LSR::Pressure.DropsStaleAll(1ms=1)" : "LSR::Pressure.DropsUnbuilt(1ms=1)", 1);
        am.invalidate<SsaLivenessAnalysis>();
        keptBuilt = false;
        keptEdited = false;
        staleBlocks.clear();
        staleAll = false;
    } else if (touches) {
        CFG_PASS_TIME("LSR::Pressure.Resolve");
        std::vector<CFGBlock*> stale(staleBlocks.begin(), staleBlocks.end());
        std::sort(stale.begin(), stale.end(),
                  [](const CFGBlock* a, const CFGBlock* b) { return a->id < b->id; });
        kept.widen(static_cast<size_t>(exp.nextVReg()));
        kept.recomputeRegion(cfg, stale);
        staleBlocks.clear();
    }
}

// The region's state before any edit (`before`), the GPR budget left once the invariant
// peak is taken (`lsrAvail`), and the invariants live out of the loop.
void LsrRun::measurePressure(LoopInfo* L, const LsrRegion& rg, const LsrLoopCensus& census,
                             LsrRegionBefore& before, unsigned& lsrAvail,
                             std::vector<VReg>& liveOutInvariants) {
    CFG_PASS_TIME("LSR::Pressure");
    if (!keptBuilt) {
        CFG_PASS_TIME("LSR::Pressure.Build");
        CFG_PASS_COUNT("LSR::Pressure.Builds(1ms=1)", 1);
        keptBuilt = kept.build(cfg, am);
    }
    CFG_PASS_COUNT("LSR::Pressure.Loops(1ms=1)", 1);
    auto liveInto = [&](const CFGBlock* b, std::unordered_set<VReg>& into) {
        kept.liveInOf(*b).forEachSetBit([&](size_t v) { into.insert(cfg.function->regOf(VRegId{static_cast<uint32_t>(v)})); });
    };
    if (keptBuilt && rg.preheader && rg.preheader->irBlock) {
        { CFG_PASS_TIME("LSR::Pressure.LiveIn");
          liveInto(rg.preheader, before.liveIn);
          for (CFGBlock* s : rg.exits)
              if (s->irBlock) liveInto(s, before.exitLiveIn); }
        CFG_PASS_TIME("LSR::Pressure.ReadRegion");
        readLsrRegion(rg, before.reads, before.defs, before.phys);
        before.haveLiveIn = true;
    }
    if (!keptBuilt) return;
    std::unordered_set<VReg> defs(census.definedInLoop.begin(),
                                  census.definedInLoop.end());
    std::vector<CFGBlock*> loopBlocks(L->blocks.begin(), L->blocks.end());
    PressureBudget bud{ allocatable, kNoPressureBudget, kNoPressureBudget };
    PressurePolicy pol;
    pol.region       = &loopBlocks;
    pol.defsInRegion = &defs;
    PressureResult pr;
    { CFG_PASS_TIME("LSR::Pressure.Compute");
      pr = computePressureKept(cfg, cfg.function, kept, bud, pol); }
    CFG_PASS_TIME("LSR::Pressure.LiveOut");
    // Keep a floor: a loop whose invariants alone exceed the
    // file still gets to reason about candidates rather than
    // seeing a zero budget and refusing everything.
    lsrAvail = (pr.invGprAtPeak + kResRegs < allocatable)
                 ? allocatable - pr.invGprAtPeak
                 : kResRegs;
    std::unordered_set<CFGBlock*> inLoop(L->blocks.begin(), L->blocks.end());
    std::unordered_set<VReg> seen;
    for (CFGBlock* b : L->blocks) {
        if (!b) continue;
        for (CFGBlock* s : b->successors) {
            if (!s || inLoop.count(s) || !s->irBlock) continue;
            kept.liveInOf(*s).forEachSetBit([&](size_t vi) {
                const VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
                if (x64::isVirtualReg(v) && !census.definedInLoop.count(v) &&
                    seen.insert(v).second)
                    liveOutInvariants.push_back(v);
            });
        }
    }
    if (phorm_verify::enabled()) verifyKeptLiveness(L, rg, before, bud, pol, pr);
}

// The oracle: every answer measurePressure took from kept liveness, against liveness
// rebuilt now.
void LsrRun::verifyKeptLiveness(LoopInfo* L, const LsrRegion& rg, const LsrRegionBefore& before,
                                const PressureBudget& bud, const PressurePolicy& pol,
                                const PressureResult& pr) {
    CFG_PASS_TIME("Verify::LsrKeptLiveness");
    am.invalidate<SsaLivenessAnalysis>();
    auto fresh = am.getResult<SsaLivenessAnalysis>(cfg);
    const RegionalLivenessResult* freshRegional =
        fresh ? fresh->regionalIfEnabled(cfg, am) : nullptr;
    const PressureResult want = computePressure(cfg, cfg.function, fresh.get(),
                                                freshRegional, bud, pol);
    auto virtualLiveIn = [&](const CFGBlock* b) {
        std::vector<VReg> vs;
        forEachLiveVReg(*fresh, freshRegional, b, 0,
                        [&](VReg v) { if (x64::isVirtualReg(v)) vs.push_back(v); });
        std::sort(vs.begin(), vs.end());
        return vs;
    };
    auto virtualOf = [](const std::unordered_set<VReg>& s) {
        std::vector<VReg> vs;
        for (VReg v : s) if (x64::isVirtualReg(v)) vs.push_back(v);
        std::sort(vs.begin(), vs.end());
        return vs;
    };
    std::string diff;
    if (want.peakGpr != pr.peakGpr || want.invGprAtPeak != pr.invGprAtPeak)
        diff += " pressure kept gpr=" + std::to_string(pr.peakGpr) + "/inv " +
                std::to_string(pr.invGprAtPeak) + ", rebuilt " +
                std::to_string(want.peakGpr) + "/inv " +
                std::to_string(want.invGprAtPeak) + ";";
    // The vregs one side has and the other lacks, kept / rebuilt.
    auto delta = [](const std::vector<VReg>& kept, const std::vector<VReg>& rebuilt) {
        std::string s;
        for (VReg v : kept)
            if (!std::binary_search(rebuilt.begin(), rebuilt.end(), v)) s += " kept-only v" + std::to_string(v.num());
        for (VReg v : rebuilt)
            if (!std::binary_search(kept.begin(), kept.end(), v)) s += " rebuilt-only v" + std::to_string(v.num());
        return s;
    };
    if (before.haveLiveIn && virtualOf(before.liveIn) != virtualLiveIn(rg.preheader))
        diff += " preheader live-in (" + blockId(rg.preheader) + "):" +
                delta(virtualOf(before.liveIn), virtualLiveIn(rg.preheader)) + ";";
    std::unordered_set<VReg> exitsWant;
    for (CFGBlock* s : rg.exits)
        if (s->irBlock)
            for (VReg v : virtualLiveIn(s)) exitsWant.insert(v);
    if (before.haveLiveIn && virtualOf(before.exitLiveIn) != virtualOf(exitsWant))
        diff += " exit live-in:" + delta(virtualOf(before.exitLiveIn), virtualOf(exitsWant)) + ";";
    if (!diff.empty())
        phorm_verify::record("lsr", cfg.function ? cfg.function->name.c_str() : "?",
                             blockId(L->header), "kept-liveness-mismatch", diff);
}

LsrLoopProfile LsrRun::profileLoop(LoopInfo* L) {
    // GCC's avg_loop_niter, but PREFER the measured trip count over the
    // fixed guess (param_avg_loop_niter, kAvgLoopNiter = 10 for every loop
    // whose trip SCEV cannot pin down). `adjustSetupCost` divides setup by
    // this, so the estimate largely decides how cheap a hoist looks.
    //
    // The guess is wrong for strfind: its inner char-compare loop runs about
    // ONCE (an absent-needle scan mismatches at j=0 on 6 of 7 positions),
    // while the model assumes 10 and so prices the hoist near zero. LSR then
    // trades 2 instructions per iteration for a `lea` and an extra
    // callee-saved register per ENTRY -- a good trade at 10 trips, a loss
    // at 1.
    //
    // BlockFrequencyAnalysis::averageTripCount is the header's frequency
    // over the frequency arriving from OUTSIDE, i.e. exactly this
    // quantity. averageTripCount reads CFGBlock::frequency, so the analysis has to
    // have run: without this it silently reads zeros and reports "no
    // modelled entry" for every loop.
    am.getResult<BlockFrequencyAnalysis>(cfg);
    ScevTripCount tc = sev.getTripCount(L);
    unsigned niters = kAvgLoopNiter;
    const char* nitersSrc = "default estimate";
    if (tc.kind == ScevTripCount::Exact && tc.trip > 0) {
        niters = static_cast<unsigned>(tc.trip);
        nitersSrc = "exact";
    } else if (L->header) {
        const double avg = BlockFrequencyAnalysis::averageTripCount(L->header);
        // -1 means "no modelled entry", i.e. no basis to judge -- keep
        // the guess rather than read it as "never iterates".
        if (avg >= 1.0) {
            niters = static_cast<unsigned>(avg + 0.5);
            nitersSrc = "measured (BFI)";
        }
    }
    bool bodyHasCall = false;
    int stores = 0;
    for (CFGBlock* b : L->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (isCallOp(in.op)) bodyHasCall = true;
            if (writesMemory(in.op)) ++stores;
        }
    }
    // STORE DENSITY: the fraction of one iteration's instructions that
    // store. An indexed store costs only where stores bound the loop
    // (LsrCost::addrCost).
    const int bodyCost = loopBodyCost(L, /*checkCost=*/0);
    const double storeDensity = bodyCost > 0 ? double(stores) / double(bodyCost) : 0.0;
    const bool storeBound = storeDensity >= kStoreBoundDensity;
    CFG_DEBUG_PRINT("LSR",
        "  loop@%s: avg niters %u (%s), body has call: %s, stores %d of %d (density %.3f)\n",
        blockId(L->header).c_str(),
        niters, nitersSrc,
        bodyHasCall ? "yes" : "no", stores, bodyCost, storeDensity);
    // Each block's modelled frequency per header execution: whether an
    // access or an increment runs every iteration, which the cost model
    // assumes. In an early-exit loop the later blocks run less often.
    if (cfgDebugActive() && L->header && L->header->frequency) {
        std::string fr;
        for (CFGBlock* b : L->blocks)
            if (b) fr += " " + blockId(b) + "=" +
                         std::to_string(double(b->frequency) / double(L->header->frequency)).substr(0, 5);
        CFG_DEBUG_PRINT("LSR", "  loop@%s: freq/header:%s\n", blockId(L->header).c_str(), fr.c_str());
    }
    return LsrLoopProfile{niters, nitersSrc, bodyHasCall, storeBound};
}

// The blocks a loop's rewrite wrote besides what the expander records: its region (uses are
// rewritten in place there) and `more`. Nothing to keep until the index exists (it is built
// from the IR).
void LsrRun::noteDefEdits(const LsrRegion& rg, const std::vector<CFGBlock*>& more) {
    if (!defIndex) return;
    defStale.insert(defStale.end(), rg.blocks.begin(), rg.blocks.end());
    defStale.insert(defStale.end(), more.begin(), more.end());
}

const DefInstrMap& LsrRun::currentDefs() {
    const auto& written = exp.writtenBlocks();
    if (!defIndex) {
        CFG_PASS_TIME("LSR::ExitTest.DefIndexBuild");
        defIndex.emplace(cfg);
    } else {
        CFG_PASS_TIME("LSR::ExitTest.DefIndexRefresh");
        // Every block the expander wrote since the index was last current, whichever step
        // of whichever loop asked it to.
        defStale.insert(defStale.end(), written.begin() + static_cast<std::ptrdiff_t>(defWrittenMark),
                        written.end());
        std::sort(defStale.begin(), defStale.end());
        defStale.erase(std::unique(defStale.begin(), defStale.end()), defStale.end());
        for (CFGBlock* b : defStale)
            if (b) defIndex->refresh(b);
    }
    defStale.clear();
    defWrittenMark = written.size();
    if (phorm_verify::enabled()) defIndex->check(cfg, "LSR's exit-test replacement");
    return defIndex->map;
}

// Apply the formulae and the exit-test replacement, then record what the edits left stale.
void LsrRun::applyLoop(LoopInfo* L, std::vector<LsrUse>& uses, const LsrRegion& rg,
                       const LsrRegionBefore& before, unsigned lsrAvail, unsigned baselineRegs,
                       const LsrLoopProfile& prof, const std::vector<VReg>& liveOutInvariants) {
    CFG_PASS_TIME("LSR::Apply");
    std::vector<MaterializedRec> recs;
    const size_t emittedBefore = exp.numEmitted();
    const size_t touchMark = exp.writtenBlocks().size();
    std::vector<CFGBlock*> exitEdited;
    size_t stamped = 0;
    size_t applied = 0;
    { CFG_PASS_TIME("LSR::Apply.Formulae");
      applied = applyFormulae(sev, exp, L, uses, formulaRegs, lsrAvail, baselineRegs, prof.niters,
                              prof.bodyHasCall, prof.storeBound, liveOutInvariants, recs,
                              stamped); }
    changed += applied;
    static const bool exitReplace = kLsrExitReplace.asBool();
    bool exitMoved = false;
    if (stamped && exitReplace) {
        CFG_PASS_TIME("LSR::Apply.ExitTest");
        noteDefEdits(rg, {});   // what applyFormulae just rewrote
        // What is live past the loop, for the values the loop defines: no rewrite of this
        // loop adds or removes a read of one outside it, so the rows read before the edit
        // still answer. An exit's phi reads on the edge, which is in no block's live-in.
        std::unordered_set<VReg> liveAfter;
        if (before.haveLiveIn) {
            liveAfter = before.exitLiveIn;
            for (CFGBlock* s : rg.exits) {
                if (!s->irBlock) continue;
                for (const Instruction& in : s->irBlock->instructions) {
                    if (in.op != OpRegistry::PHI) break;
                    for (size_t p = 0; p < s->predecessors.size() && p < in.callArgs.size(); ++p)
                        if (in.callArgs[p] != NO_REG && rg.inRegion.count(s->predecessors[p]))
                            liveAfter.insert(in.callArgs[p]);
                }
            }
        }
        exitMoved = replaceExitTest(cfg, sev, exp, L, recs, exitEdited, currentDefs(),
                                    before.haveLiveIn ? &liveAfter : nullptr);
    }
    noteDefEdits(rg, exitEdited);
    if (exitMoved) ++changed;
    CFG_PASS_TIME("LSR::Apply.Stale");
    // The rewrite grew this loop's blocks; the next loop's pressure query
    // must not read liveness built for their old length. EXPANSION grows
    // them too, rewrite or not: a use can be materialized and then
    // declined, leaving its registers in the preheader. What counts is
    // what was EMITTED: an expansion that hands back an existing value
    // (the loop's own IV) and an access rewritten onto the address it had
    // change nothing liveness reads.
    if (!applied && !exitMoved && exp.numEmitted() == emittedBefore) return;
    bool inside = before.haveLiveIn;
    const auto& touched = exp.writtenBlocks();
    for (size_t i = touchMark; inside && i < touched.size(); ++i)
        inside = rg.inRegion.count(touched[i]) != 0;
    for (CFGBlock* b : exitEdited) inside = inside && rg.inRegion.count(b);
    if (!inside) {
        CFG_DEBUG_PRINT("LSR", "  loop@%s: an edit left the region: all liveness stale\n", blockId(L->header).c_str());
        CFG_PASS_COUNT("LSR::Stale.EditOutside(1ms=1)", 1);
        staleAll = true;
        return;
    }
    staleBlocks.insert(rg.blocks.begin(), rg.blocks.end());
    keptEdited = true;
    std::unordered_set<VReg> readsAfter, defsAfter;
    std::vector<VReg> physAfter;
    readLsrRegion(rg, readsAfter, defsAfter, physAfter);
    std::unordered_set<VReg> liveInAfter;
    for (VReg v : readsAfter) if (!defsAfter.count(v)) liveInAfter.insert(v);
    for (VReg v : before.exitLiveIn)
        if (x64::isVirtualReg(v) && !defsAfter.count(v)) liveInAfter.insert(v);
    size_t virtualBefore = 0;
    bool same = physAfter == before.phys;
    // In a nest the region's exits lead round the outer loop back to the region, so what is live
    // into them includes what the region reads: a value it reads no longer may have stopped being
    // live there too (a rewrite can drop the last read of a base that was live through the outer
    // loop for that read alone).
    if (L->parent)
        for (VReg v : before.reads)
            if (x64::isVirtualReg(v) && !readsAfter.count(v) && !before.defs.count(v)) same = false;
    for (VReg v : before.liveIn) {
        if (!x64::isVirtualReg(v)) continue;
        ++virtualBefore;
        same = same && liveInAfter.count(v);
    }
    // liveInAfter is a formula (read in the region and not defined in it, or live into an
    // exit); what was live into the preheader BEFORE came from liveness. The two are compared
    // below, so the formula has to give that set for the region as it was, or a difference
    // is the formula's and not the edit's.
    size_t formulaBefore = 0;
    bool formulaHolds = true;
    std::string formulaOff;
    auto formulaSays = [&](VReg v) {
        if (!x64::isVirtualReg(v) || before.defs.count(v)) return;
        ++formulaBefore;
        if (before.liveIn.count(v)) return;
        formulaHolds = false;
        formulaOff += " v" + std::to_string(v.num());
    };
    for (VReg v : before.reads) formulaSays(v);
    for (VReg v : before.exitLiveIn) if (!before.reads.count(v)) formulaSays(v);
    formulaHolds = formulaHolds && formulaBefore == virtualBefore;
    if (!formulaHolds) {
        CFG_DEBUG_PRINT("LSR", "  loop@%s: the region's reads do not give its live-in (%zu by the reads, %zu live; by the reads only:%s): all liveness stale\n",
                        blockId(L->header).c_str(), formulaBefore, virtualBefore, formulaOff.c_str());
        if (phorm_verify::enabled())
            phorm_verify::record("lsr", std::string(cfg.function ? cfg.function->name.c_str() : "?"),
                                 blockId(L->header), "live-in-formula",
                                 "what a loop's region reads and does not define, with what is live into its exits, is what is live into its preheader: " +
                                     std::to_string(formulaBefore) + " by the reads, " + std::to_string(virtualBefore) +
                                     " live; by the reads only:" + formulaOff);
    }
    // What the edit changed OUTSIDE the region, value by value.
    //   gained: read in the region now, defined above it, not live into it before (an
    //     expansion handed back from a sibling loop's). Liveness grows by exactly the blocks
    //     from where the value was live down to the preheader, and the kept rows take that now.
    //   dropped: read before and no longer. Where the value stays live through the region for
    //     a reader past an exit, nothing outside moved; in a nest that reader can be the region
    //     itself, reached round the outer loop, so there (and where no exit has it live) the
    //     blocks above that have it live join the stale blocks, to be re-solved with them.
    std::vector<VReg> gained, dropped;
    for (VReg v : liveInAfter)
        if (!before.liveIn.count(v)) gained.push_back(v);
    for (VReg v : before.reads)
        if (x64::isVirtualReg(v) && !before.defs.count(v) && !readsAfter.count(v) &&
            (L->parent || !before.exitLiveIn.count(v)))
            dropped.push_back(v);
    static const bool local = kLsrKeptLivenessLocal.asBool();
    const char* took = "region stale";
    std::vector<CFGBlock*> above;
    if (!formulaHolds || physAfter != before.phys) {
        CFG_PASS_COUNT(!formulaHolds ? "LSR::Stale.Formula(1ms=1)" : "LSR::Stale.Phys(1ms=1)", 1);
        staleAll = true;
    } else if (!local) {
        if (!same || virtualBefore != liveInAfter.size()) staleAll = true;
    } else {
        kept.widen(static_cast<size_t>(exp.nextVReg()));
        // Past a quarter of the function a rebuild is the cheaper way to the same rows.
        const size_t cap = cfg.numBlocks() / 4;
        for (VReg v : dropped)
            if (!kept.liveAbove(*rg.preheader, v, cap, above) || above.size() > cap) {
                CFG_PASS_COUNT("LSR::Stale.Above(1ms=1)", 1);
                staleAll = true;
                break;
            }
        if (!staleAll) {
            for (VReg v : gained) kept.extendLiveInto(*rg.preheader, v);
            staleBlocks.insert(above.begin(), above.end());
            if (!gained.empty() || !dropped.empty()) took = "region stale, liveness outside it updated";
        }
    }
    if (staleAll) took = "all stale";
    if (cfgDebugActive()) {
        auto names = [](const std::vector<VReg>& vs) {
            std::string s;
            for (VReg v : vs) s += " v" + std::to_string(v.num());
            return s.empty() ? std::string(" none") : s;
        };
        CFG_DEBUG_PRINT("LSR", "  loop@%s: edits in the region; preheader live-in %zu -> %zu virtual, %s; gained:%s; dropped:%s (%zu block(s) above join the stale ones); phys %s; nested %d\n",
                        blockId(L->header).c_str(), virtualBefore, liveInAfter.size(), took,
                        names(gained).c_str(), names(dropped).c_str(), staleAll ? size_t(0) : above.size(),
                        physAfter == before.phys ? "same" : "changed", L->parent ? 1 : 0);
    }
}

// The SHAPE-MATCHING path, for a loop the formula path does not take: each group of uses
// sharing a governing recurrence re-indexed onto that recurrence's shared IV.
void LsrRun::shapeLoop(LoopInfo* L, std::vector<LsrUse>& uses) {
    // Group the uses by governing recurrence (uses that CAN share an index).
    std::unordered_map<const Scev*, std::vector<LsrUse*>> byRec;
    for (LsrUse& u : uses) byRec[u.baseRec].push_back(&u);

    for (auto& kv : byRec) {
        std::vector<LsrUse*>& group = kv.second;
        // Distinct index VALUES (the index-unify benefit signal), keyed by the
        // interned SCEV, not the register: copies of one value are one register
        // to the allocator, so unifying them saves nothing and only revives the
        // pre-increment. Counting registers would read four copies of `i+1` as
        // 4 and rebase the load onto `i`, keeping `i` live past `i+1`.
        std::unordered_map<const Scev*, int> distinct;
        for (LsrUse* u : group) ++distinct[u->indexScev];
        CFG_DEBUG_PRINT("LSR", "  group R=%p : %zu use(s), %zu distinct index(es)\n",
            (const void*)kv.first, group.size(), distinct.size());
        LsrShapeGroup g{kv.first, distinct.size()};
        for (LsrUse* u : group) rewriteShapeUse(L, g, u);
    }
}

// The group's shared IV, minted on first need; false when it cannot be.
bool LsrRun::ensurePhi(LsrShapeGroup& g, LoopInfo* L) {
    if (!g.phiTried) {
        g.phiTried = true;
        // This inserts a phi at the front of the header, moving every
        // instruction after it. Uses are identified by their address
        // SCEV rather than by position, so no handle needs fixing up.
        g.phi = exp.expand(g.R, L->header);
    }
    return g.phi != NO_REG;
}

// Re-index `u` onto the group's shared IV: by index-unify when its index has no
// invariant part, by a hoisted base when it does.
void LsrRun::rewriteShapeUse(LoopInfo* L, LsrShapeGroup& g, LsrUse* u) {
    // Resolve FRESH each iteration, by address identity: everything
    // below may insert (expander emits, hoists, the shared-IV phi),
    // which moves instructions within their block.
    Instruction* uOp = resolveUse(*u, sev);
    if (!uOp) return;
    int64_t smU = 0, koU = 0; const Scev* inv = nullptr;
    std::vector<const Scev*> stripped;
    bool decOk = decomposeAffine(u->indexScev, g.R, smU, koU, inv, &sev,
                                 &stripped);
    CFG_DEBUG_PRINT("LSR",
        "    use idx=v%u dec=%s sm=%lld ko=%lld inv=%s distinct=%zu%s\n",
        u->index.num(), decOk ? "Y" : "N", (long long)smU, (long long)koU,
        inv ? "Y" : "N", g.distinct,
        u->base == NO_REG ? " [base-only use]" : "");
    if (!decOk) return;
    // Both rewrites below put R's register (and any invariant read through
    // an ext) into a 64-bit address. Unproven for a narrow value it is wrong
    // for a negative start: with a 32-bit IV IndVars could not widen, every
    // unrolled copy would index `[p + i*4 + 4k]` with `i` zero-extended.
    if (!lsrNarrowIndexSound(sev, g.R, stripped)) {
        CFG_DEBUG_PRINT("LSR",
            "    rewrite SKIP (a narrow value not known non-negative would "
            "index 64-bit): %s\n", renderInstr(*uOp).c_str());
        return;
    }

    int64_t newScale = static_cast<int64_t>(u->scale) * smU;
    if (!InstrAccess::isLeaScale(newScale)) return;
    int64_t newDisp = static_cast<int64_t>(u->disp) +
                      static_cast<int64_t>(u->scale) * koU;
    VReg newBase = u->base;

    if (inv == nullptr) {
        // INDEX-UNIFY (constant-offset split -> the phi), on by default
        // (kLsrIndexUnify) behind the profit gate below. Sound only as
        // far as decomposeAffine's extension stripping is: an index read
        // through an ext is unified only when SCEV proves the narrow
        // operand non-negative. A base-only use lands here too: its
        // address is ONE AddRec with no separate invariant to hoist, so
        // `inv` comes back null.
        static const bool lsrIndexUnify = kLsrIndexUnify.asBool();
        if (!lsrIndexUnify) {
            CFG_DEBUG_PRINT("LSR",
                "    rewrite SKIP (inv=null -> index-unify, flag off): %s\n",
                renderInstr(*uOp).c_str());
            return;
        }
        // PROFIT GATE, the same shape the base-hoist branch below
        // carries. Unifying replaces N distinct index registers with
        // ONE shared IV plus constant displacements, so the BENEFIT
        // scales with N while the COST -- reviving the pre-increment,
        // which lengthens the carried recurrence -- is fixed. Below
        // some N the fixed cost wins (unified unconditionally, it is
        // ~20% worse on strfind's tight carried-recurrence loop).
        //
        // Measured across the bench corpus, `distinct` per group and
        // the wall-clock each produced:
        //   1        matmul / byte_scan / array1d / strfind / sha1
        //   2        matmul, recur
        //   3        qsort_int           +12.2% REGRESSION
        //   5,8,16   mem_shapes, matmul   neutral
        //   12       aos_dot             -25.7% WIN
        // so 4 is where the data puts the boundary: it admits every
        // measured win and neutral case and refuses the only measured
        // loss; the neutral 5/8/16 groups are what make the high side
        // safe.
        //
        // `distinct` does not fully explain qsort on its own (a
        // mem_shapes group also sits at 3 and is neutral), so the
        // recurrence length matters too.
        if (static_cast<int>(g.distinct) < kIndexUnifyMinDistinct) {
            CFG_DEBUG_PRINT("LSR",
                "    rewrite SKIP (index-unify: %zu distinct < %d): %s\n",
                g.distinct, kIndexUnifyMinDistinct,
                renderInstr(*uOp).c_str());
            return;
        }
        if (!ensurePhi(g, L)) return;              // lazy: mint the shared IV now
        if (u->index == g.phi) return;
    } else if (!hoistBase(L, u, inv, uOp, newBase)) {
        return;
    }

    // Every `return` below silently leaves ONE access with its
    // address materialized into a GPR while its siblings fold into
    // `[base + index*scale + disp]`. On matmul that is visible as
    // three unrolled groups using `[rax + rdi*8 + 8/16/24]` and the
    // fourth doing `lea / shl / add` then `[r11 + 0]`. Name the reason
    // per use, or the asymmetry is invisible.
    const bool havePhi = ensurePhi(g, L);
    // RE-RESOLVE: `uOp` is stale by here. The fresh resolve at the
    // top of this iteration predates two insertions -- the base
    // hoists above (emitBeforeTerm, into the preheader) and ensurePhi's
    // expand (into the header). ensurePhi's comment argues no handle
    // needs fixing up because uses are keyed by address SCEV rather
    // than by position, and that is right about index SHIFTING and
    // silent about pointer INVALIDATION: an insert that grows the
    // block's instruction vector REALLOCATES it, so every
    // Instruction* into that block dangles, this one included. Spare
    // vector capacity can hide that; do not rely on incidental capacity:
    // re-resolve after inserting.
    uOp = resolveUse(*u, sev);
    if (!uOp) return;
    if (!havePhi) {
        CFG_DEBUG_PRINT("LSR", "    rewrite SKIP (no shared phi): %s\n",
                        renderInstr(*uOp).c_str());
        return;                                // lazy: mint the shared IV now
    }
    if (!isLegalAddressingMode(newBase, g.phi, static_cast<int>(newScale), newDisp)) {
        CFG_DEBUG_PRINT("LSR",
            "    rewrite SKIP (illegal am: base=v%d idx=v%d scale=%d disp=%lld): %s\n",
            (int)newBase.num(), (int)g.phi.num(), (int)newScale, (long long)newDisp,
            renderInstr(*uOp).c_str());
        return;
    }

    std::optional<RegAddr> addr = accessRegAddr(*uOp);
    if (!addr) {
        CFG_DEBUG_PRINT("LSR",
            "    rewrite SKIP (no index slot) %s: %s\n",
            u->memBlk ? blockId(u->memBlk).c_str() : "?",
            renderInstr(*uOp).c_str());
        return;
    }
    addr->base  = newBase;
    addr->index = g.phi;
    addr->scale = static_cast<int8_t>(newScale);
    addr->disp  = static_cast<int32_t>(newDisp);
    setMemOperand(*uOp, *addr);
    ++changed;
}

// BASE-HOIST -- the positive LSR transform -- for `u`, whose index has invariant part
// `inv`: `newBase` = the hoisted
// `u->base + u->scale*inv`, reused or emitted into the preheader. False to leave `u` alone.
bool LsrRun::hoistBase(LoopInfo* L, LsrUse* u, const Scev* inv, Instruction* uOp, VReg& newBase) {
    // PROFIT GATE: a
    // variable-multiply invariant (matmul's `i*n`, an expensive
    // per-iter IMUL removed) is worth the extra live base register;
    // a bare-additive invariant (strfind's `i`) is a net loss.
    // kLsrScaledBase (default-off) ALSO hoists a const-scaled-IV
    // invariant (`i*8` in buf[i*8+j]) -- hoisting `buf+i*8*scale` out
    // of the inner j-loop removes the per-iteration shl+add that
    // recomputes the index, unlike the bare-additive case.
    static const bool lsrScaledBase = kLsrScaledBase.asBool();
    bool scaledInv = lsrScaledBase && hasConstScaleMul(inv);
    CFG_DEBUG_PRINT("LSR", "    base-hoist inv=%s varMul=%d scaledInv=%d\n",
        sev.str(inv).c_str(), (int)hasVariableMul(inv), (int)scaledInv);
    if (!hasVariableMul(inv) && !scaledInv) return false;

    // PLACEMENT: hoist to the OUTERMOST enclosing loop where `inv`
    // is still invariant (`i*n` in matmul is invariant in the k- AND
    // j-loops -> hoist to the k-loop preheader, computed once per i,
    // not recomputed every k in the inner j-preheader). hoistLoopFor
    // asks invariance: "no single recurrence of the parent"
    // (governingAddRec's null) is also TWO of them, and would hoist
    // `i*n + i` out of the loop of i.
    LoopInfo* hl = hoistLoopFor(sev, inv, L);
    CFGBlock* preheader = loopEntryPred(hl);
    if (!preheader || !preheader->irBlock) return false;

    // AVAILABILITY: the hoisted base is `u->base + u.scale*inv`,
    // emitted into the preheader. `inv` is materialized via
    // exp.expand() (which returns NO_REG for a non-dominating
    // operand), but u->base is spliced in RAW below -- expand()
    // never vets it. A control-dependent base (an array pointer
    // loaded in a conditional loop-body arm, e.g. dp_fill's
    // per-branch data load) does NOT dominate the preheader, so
    // hoisting `add hb, u->base, ...` there reads an undefined
    // value and the use of u->base becomes non-strict SSA -- the
    // graph-colouring allocator then miscolours it (an uncoloured-
    // vreg abort / undefined-value cascade). Skip the hoist unless
    // u->base is available at the preheader.
    // A base-only use has NO base register to be available: its
    // invariant lives inside the AddRec start and is materialized
    // wholesale below, so the availability question does not
    // apply. Checking it would fail on NO_REG and silently drop
    // exactly the access this admits.
    if (u->base != NO_REG && !exp.availableAt(u->base, preheader)) {
        CFG_DEBUG_PRINT("LSR",
            "    rewrite SKIP (base v%d not available at preheader): %s\n",
            (int)u->base.num(), renderInstr(*uOp).c_str());
        return false;
    }

    // Fold `u.scale * inv` into a hoisted base computed once in the
    // preheader, shared across uses with the same (base,scale,inv).
    auto key = std::make_tuple(u->base, u->scale, inv);
    // Reuse any previously hoisted copy that is available here;
    // entries come from other loops in the nest, so availability
    // (dominance) is what makes reuse legal, not key equality.
    VReg reuse = NO_REG;
    auto it = hoisted.find(key);
    if (it != hoisted.end()) {
        for (const LsrHoistedBase& cand : it->second)
            if (cand.blk == preheader ||
                DominanceAnalysis::dominates(cand.blk, preheader)) {
                reuse = cand.v; break;
            }
    }
    CFG_DEBUG_PRINT("LSR",
        "    base-hoist key=(base=v%d, scale=%d, inv=%p) -> %s\n",
        (int)u->base.num(), u->scale, (const void*)inv,
        reuse != NO_REG ? "MEMO HIT"
                        : (it != hoisted.end()
                              ? "MISS (entry exists but not available here)"
                              : "MISS (will expand)"));
    if (reuse != NO_REG) {
        newBase = reuse;
        return true;
    }
    VReg invV = exp.expand(inv, preheader);
    // NO_REG here means the invariant cannot be materialized at the
    // inner preheader -- for buf[i*8+j] the outer `i` reaches int(i)
    // as an Unknown SCEV (`sext.4 v85`) whose def does not dominate
    // the j-preheader (a rotation/peel artifact), so the outer-IV
    // sext neither folds nor expands.
    CFG_DEBUG_PRINT("LSR", "    base-hoist: baseAvail=%d expand(inv)=%s%s\n",
        u->base == NO_REG ? 1 : (int)exp.availableAt(u->base, preheader),
        invV == NO_REG ? "NO_REG" : "ok",
        u->base == NO_REG ? " [base-only use]" : "");
    if (invV == NO_REG) return false;
    VReg scaled = invV;
    if (u->scale != 1) {
        scaled = mint();
        int sc = u->scale;
        bool pow2 = (sc & (sc - 1)) == 0;
        if (pow2) { int sh = 0; for (int t = sc; t > 1; t >>= 1) ++sh;
                    emitBeforeTerm(exp, preheader, Instr::shl_ri(scaled, invV,
                                                                 static_cast<uint8_t>(sh))); }
        else      emitBeforeTerm(exp, preheader, Instr::imul_ri(scaled, invV, sc));
    }
    // A base-only use has no base register to add onto: the
    // whole invariant (the AddRec's start, e.g. `C + i*n*8`)
    // is `scaled` itself, so it becomes the hoisted base
    // directly. Emitting `add hb, NO_REG, scaled` would
    // reference an undefined operand.
    VReg hb;
    if (u->base == NO_REG) {
        hb = scaled;
    } else {
        hb = mint();
        emitBeforeTerm(exp, preheader, Instr::add_rr(hb, u->base, scaled));
    }
    hoisted[key].push_back(LsrHoistedBase{hb, preheader});
    newBase = hb;
    return true;
}

size_t runLoopStrengthReduce(CFG& cfg, AnalysisManager& am, bool& didOSR, LoopScope scope) {
    didOSR = false;
    static const bool scevOn = kScev.asBool();
    if (!scevOn) return 0;
    Function* fn = cfg.function;
    if (!fn) return 0;
    am.getResult<LoopAnalysis>(cfg);
    // No loops, nothing to strength-reduce -- and returning BEFORE touching SCEV is
    // the point, because every SCEV expression is built lazily by its first
    // consumer and that build is not cheap: expression size is unbounded (getMul
    // distributes a constant over a flattened Add, so a value at arithmetic depth d
    // can carry 2^d operands): a loop-free function can spend seconds inside
    // `Ssa::Scev::Build` on work this pass would then not do.
    if (cfg.loops.empty()) return 0;
    auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);
    if (!sev) return 0;

    ScevExpander exp(cfg, *sev, am);
    LsrRun r{cfg, am, fn, *sev, exp, allocatableGprCount(fn->useRspAddressing)};

    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L || !L->header || !inLoopScope(L, scope)) continue;
        static const bool lsrOsrTrace = kLsrOsrTrace.asBool();
        if (lsrOsrTrace) scanOsrCandidates(cfg, *sev, L);   // diagnostic
        std::vector<LsrUse> uses;
        { CFG_PASS_TIME("LSR::Collect");
          collectLsrUses(cfg, *sev, L, uses); }
        CFG_DEBUG_PRINT("LSR", "%s: loop@%s -> %zu IV-derived use(s)\n",
            fn->name.c_str(),
            blockId(L->header).c_str(), uses.size());
        if (uses.empty()) continue;
        static const bool lsrFormula = kLsrFormula.asBool();
        if (lsrFormula) r.formulaLoop(L, uses);
        else            r.shapeLoop(L, uses);
    }
    // What a loop's edit left stale is never read by a later pass.
    if (r.staleAll || !r.staleBlocks.empty() || r.keptEdited) am.invalidate<SsaLivenessAnalysis>();
    size_t changed = r.changed;

    // Operator strength reduction (default-ON, PHORM_LSR_SCALAR_REDUCE). Runs
    // after the address-mode rewrite; both share `exp` and its vreg counter. Uses
    // cfg.loops as-is (the address rewrite -- PHORM_LSR_FORMULA -- is itself
    // default-off, so in the common config the CFG is unmutated here).
    static const bool lsrScalarReduce = kLsrScalarReduce.asBool();
    if (lsrScalarReduce) {
        size_t osrReduced = 0;
        OsrMaps osrMaps;
        for (auto& Lp : cfg.loops) {
            if (!inLoopScope(Lp.get(), scope)) continue;
            CFG_PASS_TIME("LSR::Osr");
            osrReduced += osrReduceLoop(cfg, *sev, exp, Lp.get(), osrMaps);
        }
        if (osrReduced) {
            didOSR = true;             // caller fires DCE to clear the dead mul/shl chains
            changed += osrReduced;
            // No high-water republish. EVERY name osrReduceLoop introduces comes out
            // of `exp` (`expandRecurrenceFresh` / `exp.mint`), and the expander's
            // VRegMinter publishes on each mint -- so a `computeMaxVReg(cfg) + 1`
            // rescan would only re-derive what is already there, at the cost of a
            // full IR walk on a default-ON path.
        }
    }
    return changed;
}
