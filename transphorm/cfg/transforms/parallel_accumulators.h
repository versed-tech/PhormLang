#pragma once

// ============================================================================
// Parallel accumulators -- split a serial reduction chain across P registers
// ============================================================================
//
// An unrolled reduction threads ONE accumulator through every copy:
//
//     s1 = s0 + x0;  s2 = s1 + x1;  s3 = s2 + x2;  s4 = s3 + x3;   (s0 = phi, s4 back)
//
// so each add waits on the one before it: one add per cycle however many ALUs are
// free. For an operation that is associative and commutative EXACTLY -- integer +,
// ^, &, | and * under wrap -- the copies may alternate between P independent
// accumulators, each a header phi of its own starting at the operation's identity,
// combined once where the loop is left:
//
//     a1 = a0 + x0;  b1 = b0 + x1;  a2 = a1 + x2;  b2 = b1 + x3;   (exit: s = a + b)
//
// gcc's "variable expansion in the unroller" (loop-unroll.cc, expand_var_during_
// unrolling: an accumulator used in exactly one insn, P = 2 by default via
// max-variable-expansions-in-unroller); MSVC /O2 emits the same two-register shape
// for `s += a[i]`. FP + and * are NOT exact under reassociation and are left alone
// (gcc requires -fassociative-math).
//
// Runs after the unroller, on the loop as it stands, so it serves a hand-unrolled
// source loop as well; the unroller's runtime remainder stays serial and receives the
// combined value. A loop is changed only when the extra P-1 accumulators fit the
// allocator's GPR budget at the loop's peak (the shared pressure model).

#include <transphorm/cfg/analysis.h>

#include <unordered_set>

struct BasicBlock;

class ParallelAccumulators : public TransformBase {
public:
    const char* name() const override { return "ParallelAccumulators"; }
    uint32_t changeKind() const override { return ChangeKind::Cfg | ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

    // Loops by header block: when set, only those in `onlyHeaders`, never those in
    // `skipHeaders`. The pipeline skips a loop full unrolling just made innermost on
    // the first run, and visits it after it has been simplified and, if its result is
    // computable, closed: a split accumulator hides the closed form.
    const std::unordered_set<const BasicBlock*>* onlyHeaders = nullptr;
    const std::unordered_set<const BasicBlock*>* skipHeaders = nullptr;
};
