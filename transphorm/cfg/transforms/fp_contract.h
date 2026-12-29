#pragma once

// ============================================================================
// fp_contract.h -- Ssa::FpContract: a*b + c into one fused multiply-add.
// ============================================================================
//
// Contract by default, anywhere -- gcc's -ffp-contract=fast, not clang's per-expression
// `on`. A scalar MULSD / MULSS whose only reader is an ADD or SUB of the same precision in the same block becomes
// one FMA_/FMS_ pseudo (one rounding instead of two):
//
//   a*b + c, c + a*b   ->  FMA  rd = a*b + c
//   a*b - c            ->  FMS  rd = a*b - c
//   c - a*b            ->  FNMA rd = -(a*b) + c   (flag fp-contract-fnma)
//
// gcc's convert_mult_to_fma rules where they apply: the multiply must become dead
// (here: exactly one reader; gcc also takes several readers when every one of them
// contracts), and the reader must be in the multiply's block -- which also keeps a
// product LICM hoisted out of a loop from being recomputed in it. FP copies between
// the two (an inlined helper's) are seen through and deleted with the multiply.
// Flag `fp-contract` (=0: separate multiply and add).
//
// Runs in the SSA pipeline at every -O level, so a result does not depend on which of
// -O1 / -O2 built it. The legacy allocator's path, the -O0 default since 2026-12-13
// (ssa-regalloc=1 takes SSA there), does not run it: that IR is two-address (`mov t, a;
// mulsd t, b; mov r, t; addsd r, c`), where the product's name is written twice. There a
// rounding-sensitive multiply-add rounds twice, so a default -O0 build can differ from an
// optimized one in the last bit. Marc accepted that exception for -O0's compile speed.

#include <transphorm/cfg/transforms/loop_invariance.h>   // DefInstrMap, VReg

#include <cstddef>
#include <cstdint>

struct CFG;
struct Function;
class AnalysisManager;
enum class Op : uint16_t;

// The add or subtract an FMA can replace: the multiply that must feed it, and the
// fused pseudo it becomes. Scalar (SD / SS) and packed (PD / PS, the vectorizer's).
struct FmaShape {
    Op   mul;
    bool isAdd;
    Op   fused;
    bool packed;
};
// Whether `op` is such an add or subtract, its shape in `s`. SLP asks it too: a product
// this pass would fuse into its reader costs the scalar form nothing.
bool fmaShapeOf(Op op, FmaShape& s);

// Ssa::FpRecurrenceMark: sets FLAG_FP_UNFUSED on each add or subtract on a loop-carried FP
// chain (through a header phi, or through memory at a loop-invariant address) of a loop that
// carries fewer than `fp-contract-min-chains` chains, where an FMA's latency would sit on
// the recurrence. Runs ONCE, before any pass copies or reshapes a loop (rotation, peeling,
// versioning, unrolling, vectorizing): every later copy of the add, packed forms included,
// carries the mark, so which adds fuse is decided by the loop as written. A count taken
// after those passes differs between builds -- a peeled remainder's adds are no longer on a
// chain, an interleaved vector loop carries more -- and a scalar and a vectorized build then
// round differently. Returns how many it marked; needs the loops, requested from `am`.
size_t markUnfusedFpRecurrences(CFG& cfg, AnalysisManager& am);

// Contracts every eligible pair in `cfg` but the marked adds; returns how many.
size_t contractFpMulAdd(CFG& cfg);

// An FMA / FMS whose addend is a negation (`x ^ sign`, through FP copies) reads x and
// becomes the other: fma(a, b, -c) is a*b - c, exactly (a NaN c's sign aside, which IEEE
// leaves unspecified; gcc's match.pd folds the same). Scalar, or packed -- a widened loop's
// vxorps / vxorpd of a broadcast sign mask (the vectorizer widens before this runs). The
// negation dies when nothing else reads it. Run after contractFpMulAdd, whatever fp-contract
// says (flag fp-fma-neg-fold); returns how many. `flipped` is the other op; `wide` whether the
// lane is a double, `packed` whether the op is.
// The same step takes a negated MULTIPLICAND: an FMA reading one becomes an FNMA of its
// operand and the reverse (flag fp-fma-neg-mul-fold). FpConstFold then takes an FNMA's
// constant multiplicand as FMA_*_RCM's of the constant negated.
bool fmaNegationFlip(Op op, Op& flipped, bool& wide, bool& packed);
bool fmaMulNegationFlip(Op op, Op& flipped, bool& wide, bool& packed);
size_t foldNegatedFmaAddends(CFG& cfg);

// An FMS pseudo's FNMA twin: c - a*b contracts to the FNMA of FMS's operands.
Op fnmaOf(Op fms);

// The value `v` negates -- `x ^ sign` through FP copies, the sign mask either operand, a
// scalar constant or (packed) a broadcast of one -- or NO_REG.
VReg negationSource(VReg v, const DefInstrMap& defIns, const Function& fn, bool wide, bool packed);
