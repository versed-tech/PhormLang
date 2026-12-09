#pragma once

// ============================================================================
// Loop Strength Reduction (LSR / ivopts).
// ============================================================================
//
// The principled loop pass that chooses induction-variable FORMULAE
// (base + scale*index + offset) over the whole loop with a register-cost model,
// querying isLegalAddressingMode to model what the x86 SIB form folds, then
// rewrites the IR via ScevExpander. `amMatchAddr` only legalizes the shape LSR
// picks (teaching amMatchAddr to do this would be the wrong layer).
//
// This header exposes the pieces separately so each is unit-testable in the
// [scev] suite:
//   isLegalAddressingMode + collectLsrUses (this file)
//   formula enumeration + cost model + selection
//   the rewrite (runLoopStrengthReduce)
//
// Runs at the post-foldAddressModes SSA-pipeline slot, so indexed mem ops
// are already in SIB form (base in rs1/rd, index in rs2, scale, disp).

#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <vector>
#include <set>
#include <cstdint>

// x86-64 addressing mode: [base + index*scale + disp32]. base/index are GPR
// vregs (NO_REG = absent). This is the isLegalAddressingMode target — the exact
// shape amMatchAddr legalizes and ISel folds into a mem operand at zero cost.
bool isLegalAddressingMode(VReg base, VReg index, int scale, int64_t disp);

// One induction-variable-derived address use inside a loop: an indexed load/store
// whose index (and/or base) evolves with the loop. Collected in SIB form.
struct LsrUse {
    // Identified by its ADDRESS, not by position. Instructions here have no
    // stable identity -- no id, and the owning vector reallocates and shifts
    // whenever this pass inserts (the shared-IV phi into the header, a hoist
    // into a preheader). A raw `Instruction*` dangles, and a recorded index
    // silently addresses whatever moved into that slot, so the rewrite declines
    // on a memop that was perfectly fine.
    //
    // The interned address SCEV is stable across insertion, because inserting
    // elsewhere does not change what this instruction computes. Resolution also
    // matches the access DIRECTION: the `addsd [a]` / `movsd [a], x` pair of a
    // read-modify-write share one address, and so does the arithmetic that
    // computes it.
    CFGBlock*   memBlk    = nullptr;
    const Scev* addrScev  = nullptr;
    bool     isLoad    = false;
    VReg     base      = NO_REG;    // rs1 (load) / rd (store)
    VReg     index     = NO_REG;    // rs2
    int      scale     = 1;
    int32_t  disp      = 0;
    const Scev* indexScev = nullptr;   // getSCEV(index)
    const Scev* baseRec   = nullptr;   // the governing AddRec of the loop, or null
};

// The AddRec of loop `L` that governs `s` (i.e. `s` is that AddRec, or an Add/Mul
// with exactly one operand that is/contains it). Returns nullptr if `s` does not
// evolve with `L`. Used to GROUP uses that can share one induction variable.
const Scev* governingAddRec(const Scev* s, LoopInfo* L);

// Collect every IV-derived indexed mem-op use in loop `L` (innermost members
// only), with its address decomposition + governing recurrence. Read-only.
void collectLsrUses(CFG& cfg, ScalarEvolution& sev, LoopInfo* L,
                    std::vector<LsrUse>& out);

// Decompose an index SCEV `idx` (governed by recurrence `R`) into the affine form
//   idx = scaleMul*R + constOffset + <invariant>
// where `invariant` is a single loop-INVARIANT SCEV remainder (a variable offset
// like the outer IV `i` in `h[i+j]`) or nullptr, and `constOffset` is the folded
// constant term. Handles idx == R, a widening ext, Add(R + const + invariant),
// and Mul(const, R). Returns false if `idx` isn't affine in R (two R-terms, R
// times a non-constant, or a non-invariant non-R term). The `invariant` feeds
// base-hoisting; constOffset feeds `disp`.
//
// `sev` may be null. When non-null, SEVERAL loop-invariant terms are SUMMED into
// one invariant instead of rejected. That admits the BASE-ONLY memop shape --
// `[v174 + 0]`, where the whole address was collapsed into one register upstream
// so the array base is folded INTO the address expression (`C + i*n*8 + j*8`)
// and the index carries two invariant terms rather than one.
//
// Summing is what both references do: LLVM's LSR splits operands into
// loop-invariant and loop-variant groups and calls SE.getAddExpr() on each, so
// the invariants become a single BaseRegs entry (LoopStrengthReduce.cpp
// initialMatch); GCC's IVOPTs consolidates them via tree_to_aff_combination.
// A sum of invariants is invariant, so it hoists exactly as well; a single-term
// rule would be a missing factory, not a soundness constraint. Terms of
// differing width are still refused (mixing truncation widths in getAdd is
// unsound), and with `sev` null the conservative bail stands.
//
// Units stay BYTES throughout, matching GCC, which multiplies element size into
// the step and keeps addresses in bytes for cost modelling and addressing-mode
// validation.
//
// The decomposition is VALUE algebra: it looks through a widening ext per term, and
// through a typed (1-4 byte) Add or Mul, as if the narrow value could not wrap.
// `strippedExts` (nullable) receives the operand of every ext and every typed node
// it looked through, so a caller that puts the result into a 64-bit index can ask
// for that proof (lsrNarrowIndexSound) -- the algebra cannot.
bool decomposeAffine(const Scev* idx, const Scev* R, int64_t& scaleMul,
                     int64_t& constOffset, const Scev*& invariant,
                     ScalarEvolution* sev, std::vector<const Scev*>* strippedExts);

// May R's register stand in a 64-bit SIB index for an index decomposeAffine read
// through `strippedExts`? A narrow R's register holds R zero-extended (a narrow op
// zeroes the upper half), and a looked-through ext matched its operand only if that
// operand did not wrap: both hold when SCEV proves the value non-negative. A
// looked-through typed Add or Mul is its operands' exact sum or product only when
// it cannot wrap (ScalarEvolution::cannotWrap).
bool lsrNarrowIndexSound(ScalarEvolution& sev, const Scev* R,
                         const std::vector<const Scev*>& strippedExts);

// The constant-offset special case (no invariant remainder): idx = scaleMul*R +
// kOffset. Equivalent to decomposeAffine with a null invariant. Used by the
// index-unify plan + fixtures.
bool decomposeIndex(const Scev* idx, const Scev* R, int64_t& scaleMul, int64_t& kOffset);

// ===========================================================================
// Formula / cost / selection -- the LLVM-shaped address model.
//
// WHY this exists rather than more address-rewriting rules. The pass below
// RETARGETS whatever address form IRGen and the address-mode folder happened to
// leave behind, which makes every result hostage to that shape. Concretely, on
// matmul's read-modify-write `C[cbase] = C[cbase] + a*B[bbase]`, the folder
// refuses to fold because the address has TWO uses (the load and the store) --
// `skip MOVSD_RM : base v174 has 2 uses (need 1)` -- so that one access keeps a
// materialized `lea / shl / add` chain while its three unrolled siblings, whose
// addresses each feed a single memop, fold to `[base + idx*8 + disp]`. No
// downstream repair can undo an address that arrives collapsed.
//
// LLVM never meets that problem: LSR does not edit the existing address, it
// re-derives each use's address from its SCEV, generates candidate FORMULAE,
// prices them, and expands the winner. Sharing is then a cost INPUT (a register
// already in the working set is free -- `if (Regs.insert(Reg).second)` in
// RatePrimaryRegister) instead of a veto, and a use count is never consulted.
// GCC's IVOPTs is the same shape via aff_combination + per-candidate costs.
//
//   Formula = BaseOffset + sum(BaseRegs) + Scale * ScaledReg
//
// Addresses are kept in BYTES throughout (GCC's model); the element size is
// folded into `scale` only when the addressing mode is emitted.
struct LsrFormula {
    std::vector<const Scev*> baseRegs;    // loop-invariant terms, summed
    const Scev* scaledReg = nullptr;      // the recurrence (the index)
    int64_t     scale      = 1;           // 1/2/4/8 once legal
    int64_t     baseOffset = 0;           // folded constants -> disp

    // A POINTER induction variable: the whole address is one recurrence of the
    // loop (`{p,+,48}`), written as the access's BASE with no index --
    // `[ptr + disp]`. gcc's first candidate for an address use is exactly this
    // (add_iv_candidate_for_use: `add_candidate (iv->base, iv->step)`), and
    // LLVM's initial formula keeps the address recurrence whole.
    bool pointerForm() const { return scaledReg && scale == 1 && baseRegs.empty(); }

    // Every register term this formula holds, once each: its recurrence and its
    // base terms. The ONE enumeration the rating, the joint search's working
    // set and the applied set all use. A pointer form's start is not among
    // them: like gcc (whose n_invs counts only the invariants a USE's cost
    // depends on, and a use expressed by its own candidate depends on none),
    // the start is setup, priced by rateRegister's getSetupCost.
    std::vector<const Scev*> heldRegs() const;

    // Canonical form so two formulae for the same address compare equal:
    // constants live only in baseOffset, baseRegs are deduplicated and ordered
    // by their interned SCEV pointer, and a scale with no scaledReg is 1.
    void canonicalize();
    bool operator==(const LsrFormula& o) const;
};

// Cost of a formula GIVEN the registers already in play. `regs` is the running
// working set: a register already there is free, which is what makes the model
// prefer reusing a hoisted base over minting an equal one.
struct LsrCost {
    // Instructions the choice costs, INCLUDING the ones register pressure will
    // force. This leads the comparison (LLVM's `Cost::isLess` tests `C.Insns`
    // ahead of the tuple whenever `lsr-insns-cost` is on, which is its default),
    // and it is the term that keeps the pass from buying an address improvement
    // with a spill. Registers past what the machine has are charged here as
    // fills, so a formula needing a 15th live value is priced as the reload it
    // will become rather than as a free register. Derived during accumulation,
    // not by rateFormula: like LLVM it depends on the RUNNING total (a register
    // is only over budget relative to everything already chosen), so a single
    // formula rated in isolation cannot know it.
    unsigned insns       = 0;
    // Registers the loop ALREADY needs, before this pass adds anything --
    // GCC's `n_old = data->regs_used` in ivopts_estimate_reg_pressure.
    //
    // Without it the pressure question is asked in a vacuum: comparing the
    // formulae's OWN register count against the machine's reads "regs=3 of 14,
    // free" on matmul's tile boundary while the allocator is already at 14
    // colours with 19 spill slots -- so the term never engages, and the model
    // buys an address improvement with a spill.
    // LLVM has the same blind spot; GCC does not, because it seeds the count
    // with the loop's existing header phis and live invariants.
    unsigned baselineRegs = 0;
    // Allocatable GPRs, carried so a comparison can price pressure. Pressure is
    // NOT accumulated into `insns`: it is a nonlinear function of the running
    // register total, so adding a delta per formula would double-count. GCC has
    // the same property and answers it the same way -- iv_ca_recount_cost
    // recomputes the whole set's cost rather than summing per-use deltas.
    unsigned availRegs   = 0;
    unsigned numRegs     = 0;   // registers this formula ADDS
    // Base terms that VARY with the loop. A base register is loop-invariant by
    // definition here -- it is materialized once in the preheader -- so a
    // loop-varying one means recomputing the whole address every iteration.
    // Without this term the trivial "materialize the entire address" formula
    // wins every comparison on register count (one base beats base+index) and
    // the pass degenerates into emitting exactly the collapsed addresses it
    // exists to remove. LLVM carries the same term as AddRecCost.
    unsigned addRecCost  = 0;
    // A base term carrying a VARIABLE multiply (`n * i`) costs a real IMUL,
    // which is why hoisting such a term out of the loop is the profitable case
    // and hoisting a bare additive one is not. LLVM: NumIVMuls.
    unsigned numIVMuls   = 0;
    unsigned numBaseAdds = 0;   // adds needed when >1 baseReg
    // Displacement that does NOT fit the addressing mode's disp8/disp32 for
    // free. A large or awkward immediate is a materialization, not a fold.
    unsigned immCost     = 0;
    // A scale other than 1 is free on x86 ONLY when there is an index register
    // to attach it to; otherwise it is a shift or multiply. LLVM: ScaleCost.
    unsigned scaleCost   = 0;
    // ACCESSES whose address needs an index register, in gcc's cost units,
    // per access per iteration: 1 for any (ix86_address_cost charges 1 per
    // address register, and get_address_cost adds it for every use), and an
    // instruction more for a STORE in a STORE-BOUND loop (kStoreBoundDensity).
    // LLVM's X86TTIImpl::getScalingFactorCost names why: an indexed store
    // cannot use the store-address port. That costs only where stores bound
    // the loop, measured both ways:
    // memcpy_loop's 8 stores off a pointer ran 10.0% faster on the E-core
    // (level on the P-core), while clamp_loop, 1 store in 16 instructions, ran
    // 2.8% SLOWER the same way -- the pointer's increment bought nothing. gcc's
    // flat unit sees neither, which is why gcc indexes both. Dropping the unit
    // for LOADS is wrong: aos_dot +2.1%, strided_sum +12.4%,
    // matmul_tiled +12.7% against the default.
    unsigned addrCost    = 0;
    unsigned setupCost   = 0;   // preheader materialization
    // LIVE-RANGE cost: loop LEVELS each new register must stay occupied.
    //
    // numRegs counts registers at a point; it cannot express how long one is
    // held. A term is materialized at the OUTERMOST loop where it is still
    // invariant, so a base hoisted to depth 1 and used at depth 6 occupies a
    // register through five intervening loops, while one materialized at the
    // use's own depth occupies it only there. Both score numRegs == 1.
    //
    // That blind spot lets the formula path buy an address improvement with 8
    // extra reloads on `tiled`: the winning candidate rates insns=0 regs=0
    // addRec=0 setup=1 -- cheapest on every other term -- while pinning two
    // bases and an index across the whole nest. Charging the SPAN is what makes
    // that choice visible; no reweighting of the other terms reaches it.
    unsigned regSpan     = 0;
    bool     illegal     = false;

    // New RECURRENCES this formula introduces -- GCC's n_cands, as against
    // n_invs (numRegs - numCands). The split matters twice in its model: an IV
    // spill is charged double, and the final `+ n_cands` prefers a set with
    // fewer induction variables among otherwise equal ones.
    unsigned numCands    = 0;
    // Body contains a call, so the call-clobbered registers are unavailable to
    // loop invariants: GCC drops `target_clobbered_regs` from the budget.
    bool     bodyHasCall = false;
    // The loop's average trip count -- GCC's avg_loop_niter. Setup is divided
    // by it, so this is what makes a preheader instruction cheap in a hot loop
    // and expensive in one that barely runs.
    unsigned niters      = 10;

    // GCC's ivopts_estimate_reg_pressure, all four regimes: one unit per new
    // register while comfortably under budget (with a reserve), one move per
    // register when close to it, a STORE+RELOAD per register past it, and past
    // THAT an IV's spill charged double because it reloads every iteration where
    // an invariant's reload can be hoisted. Plus `+ n_cands` to prefer fewer IVs.
    //
    // In GCC's COST UNITS, as scalar() sums them, not in instructions: the
    // register and spill terms are COSTS_N_INSNS-scaled (init_set_costs derives
    // target_reg_cost from one reg->reg move and target_spill_cost from a store
    // plus a load, so 1 and 2 instructions), while `n_new` and `n_cands` are
    // raw -- a quarter of an instruction each, the weight of one address
    // register. Scaling those by an instruction would make each new IV cost as
    // much as the add that advances it, so a pointer that saves eight indexed
    // addresses per increment would still tie the shared index. target_res_regs is 3.
    unsigned pressure(unsigned avail) const;

    // The single number GCC compares. Per-iteration work, plus setup AMORTIZED
    // over the trip count (adjust_setup_cost), plus pressure. Amortization is
    // the piece that lets one pass run over a whole loop nest: the same base
    // materialization is nearly free in a preheader entered once per 4M inner
    // iterations and dear in one entered every trip, and no depth weighting or
    // innermost-only restriction is needed to see it.
    unsigned scalar() const;

    // Lexicographic, cheapest first; an illegal formula always loses.
    bool betterThan(const LsrCost& o) const;
};

// Enumerate the legal ways to address `addr` inside `L`. Always returns at least
// the trivial "materialize the whole address" formula, so a caller can rely on a
// non-empty result for any address it can decompose.
std::vector<LsrFormula> generateFormulae(ScalarEvolution& sev, LoopInfo* L,
                                         const Scev* addr);

// Fold one formula's cost into a running total, deriving the instruction count
// the way LLVM's Cost::RateFormula does: registers beyond `regNum` (the target's
// allocatable count less one, mirroring `TTI->getNumberOfRegisters() - 1`) are
// charged as fills, and each new recurrence and each unfolded base add is an
// instruction. `regNum` of 0 disables the pressure term.
void addLsrCost(LsrCost& acc, const LsrCost& c, unsigned regNum);

// Price `f`, charging only registers NOT already in `regs`. `L` identifies the
// loop whose invariance the base terms are judged against.
//
// Setup is weighted by WHERE it lands. A term is materialized at the outermost
// loop in which it stays invariant, so a term that is invariant several levels
// up is paid for far less often than one pinned to the innermost preheader --
// 16 executions against ~4.19M on matmul's nest. Charging setup uniformly makes
// the model trade a cheap outer materialization for an expensive inner one and
// call it an improvement; it is LLVM's BlockFrequencyInfo weighting that stops
// that, with loop depth as the proxy here.
// One ACCESS of the use a formula serves (LLVM's LSRFixup): its constant offset,
// and whether it is a store in a STORE-BOUND loop, the one access an index
// register makes more expensive (LsrCost::addrCost).
struct LsrFixup {
    int64_t offset;
    bool    store;
};

// `fixups` are the per-ACCESS fixups of the use this formula serves. Immediates
// are priced per access, since a formula is only as good as what every member of
// the group can encode.
LsrCost rateFormula(const ScalarEvolution& sev, const LsrFormula& f, LoopInfo* L,
                    const std::set<const Scev*>& regs,
                    const std::vector<LsrFixup>& fixups);

// The chosen canonical address form for one use: `base + <materialize
// indexRec> * scale + disp`. All uses that share a governing recurrence get the
// SAME `indexRec`, so materializing it once (via ScevExpander's reuse) makes
// them share one index IV -- the register-minimizing selection.
struct LsrPlan {
    Instruction* memOp = nullptr;
    VReg     base     = NO_REG;   // the loop-invariant base (unchanged)
    const Scev* indexRec = nullptr;   // R: the shared recurrence for the index
    int      scale    = 1;
    int32_t  disp     = 0;
};

// Canonicalize each collected use onto its governing recurrence — fold the
// per-use constant offset into `disp` and the SCEV coefficient into `scale` —
// keeping ONLY the results that stay isLegalAddressingMode. Uses sharing a
// recurrence share `indexRec`. Read-only (produces a plan; the pass below applies it).
std::vector<LsrPlan> planLsr(ScalarEvolution& sev, const std::vector<LsrUse>& uses);

// The pass. PHORM_SCEV-gated (default-ON). Per loop, per governing
// recurrence group, unify the uses' indexed addresses onto ONE existing index IV
// (the majority index), folding each other use's constant offset into its `disp`
// -- a sound constant-fold (the address value is unchanged), that reduces the
// number of distinct index registers live in the loop without materializing a new
// IV or reviving a dead one. Returns the number of mem ops re-indexed. Runs at the
// post-foldAddressModes SSA-pipeline slot. Instruction-only mutation.
// `didOSR` is set true iff operator strength reduction (PHORM_LSR_SCALAR_REDUCE)
// reduced at least one value -- the caller fires a DCE to clear the freed mul/shl
// chains (as it does after unrolling). Always written (false if OSR is off / no-op).
// `scope`: every loop, or the vector loops only (the run ahead of the unroller).
enum class LoopScope : uint8_t;   // cfg_access.h
size_t runLoopStrengthReduce(CFG& cfg, AnalysisManager& am, bool& didOSR, LoopScope scope);
