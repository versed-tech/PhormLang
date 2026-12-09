#pragma once

// ============================================================================
// Strength Reduction for IRGen2 Register-Based IR
// ============================================================================
//
// Replaces expensive operations with cheaper equivalents:
//
// 1. Multiplication by power of 2 → left shift
//    IMUL_RI rd, 2   → SHL_RI rd, 1
//    IMUL_RI rd, 4   → SHL_RI rd, 2
//
// 2. Unsigned division by power of 2 → right shift
//    UDIV with const → SHR_RI rd, shift
//
// 3. Unsigned modulo by power of 2 → bitwise AND
//    UMOD with const → AND_RI rd, (const - 1)
//
// 4. Multiply by -1 → NEG
//    IMUL_RI rd, -1  → NEG_R rd
//
// 5. Full-width multiply by 1 → copy
//    IMUL_RI rd, rs1, 1 → MOV_RR rd, rs1
//
// Dependencies: ReachabilityAnalysis

#include <transphorm/cfg/analyses/const_operand.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <vector>
#include <unordered_map>
#include <cstdint>

// File scope, not class members: `reduceConstMultiply` below is a free function
// (it has two callers, only one of which is this pass), so these must be
// reachable from outside the class.
inline bool isPowerOf2(int64_t n) { return n > 0 && (n & (n - 1)) == 0; }
inline int log2Int(int64_t n) {
    int result = 0;
    while (n > 1) { n >>= 1; ++result; }
    return result;
}

// Reduce a constant multiply IN PLACE: `IMUL_RI rd, rs1, imm` becomes a copy, NEG_R,
// SHL_RI, or a scaled LEA, per the rules above. Returns true if it rewrote.
//
// Exposed because this pass is NOT the only producer of constant multiplies:
// tail-recursion elimination SYNTHESIZES the accumulator updates
// (`m_acc *= m`), and it runs AFTER this pass, so an IMUL it emits would never
// be reduced. That matters -- the accumulator multiply sits on the loop-carried
// edge, where IMUL's ~3-cycle latency versus LEA's 1 is the whole difference.
// One rule, two callers, rather than a copy that can drift.
bool reduceConstMultiply(Instruction& instr);


class StrengthReduction : public TransformBase {
public:
    const char* name() const override { return "StrengthReduce"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

protected:
    // The IR is in strict SSA (one def per name, every def dominating its uses). Lets
    // the multiply-chain fold walk across blocks; before SSA it stays block-local.
    bool strictSsa_ = false;

private:
    // Resolve a divisor to a constant, following MOV/COPY: nearest def above the use in
    // this block, then across blocks to a DOMINATING unique def. Lives in
    // analyses/const_operand.h because const_prop needs the identical question answered
    // -- its `#asm` fold must see `4096 / sizeof<T>()` arriving through a cross-block
    // copy -- and a dominance-sensitive walk kept in two places can lose the dominance
    // clause in one of them. EVERY operand-is-constant question in this pass
    // goes through it. Mutable because an inserting sweep rebuilds it after each insert:
    // every entry holds an Instruction pointer into a block's vector.
    mutable ConstOperandResolver constRes_;

    // synthMulBudgetAt per block, for the run: the pass reads the liveness it requested
    // at its start and adds no blocks, so a block's budget cannot change. Counting the
    // live sets per call (per block per sweep, per chain link) would be blocks x values
    // words per sweep: 48M words for a 160-block scale function. -1 until asked.
    mutable std::vector<int> budgetOf_;
    int budgetAt(const CFGBlock& block) const;

    bool tryReduceInstruction(Instruction& instr) const;
    bool tryReduceMultiplyRI(Instruction& instr) const;
    bool tryReduceMultiplyRR(Instruction& instr, CFGBlock& block, size_t instrIdx) const;
    bool tryReduceFpMultiplyByTwo(Instruction& instr, CFGBlock& block, size_t instrIdx) const;
    bool tryReduceDivide(Instruction& instr, CFGBlock& block, size_t instrIdx, bool isUnsigned) const;
    bool tryReduceModulo(Instruction& instr, CFGBlock& block, size_t instrIdx, bool isUnsigned) const;

    // SIGNED power-of-2 division needs a 3-instruction bias sequence, not an
    // in-place rewrite like every helper above, so it runs as its own sweep
    // that can INSERT. See the definition for the identity and why the naive
    // shift is wrong.
    bool reduceSignedPow2Divides(CFG& cfg) const;

    // The MODULO twin of the sweep above, for the same reason it exists.
    // `tryReduceModulo` can only rewrite the UNSIGNED case in place, because
    // `x & (2^n - 1)` is never negative while `x % 2^n` follows the sign of x.
    // So a signed `t % 8` would stay a full IMOD -- ~20-26 cycles where gcc emits a
    // few ALU ops -- whether or not t could actually be negative.
    //
    //     x % 2^n  ==  x - ((x + bias) & ~(2^n - 1))
    //
    // built on the SAME bias the division sweep computes (0 when x >= 0,
    // 2^n - 1 when x < 0), so the two remain one identity rather than two rules
    // that can drift apart. Also an INSERTING sweep, for the same reason.
    bool reduceSignedPow2Modulos(CFG& cfg) const;

    // Signed 32-bit `x / d` and `x % d` for a constant d that is not a power of two:
    // a multiply by d's magic reciprocal, shifts and a sign fix-up instead of an idiv
    // (Hacker's Delight 10; LLVM TargetLowering::BuildSDIV). An INSERTING sweep.
    bool reduceSignedMagicDivides(CFG& cfg) const;

    // Unsigned 32-bit `x / d` and `x % d` for a constant d that is not a power of two: the
    // high half of a multiply by d's magic reciprocal and shifts (Hacker's Delight 10-10;
    // LLVM TargetLowering::BuildUDIV) instead of a div. An INSERTING sweep.
    bool reduceUnsignedMagicDivides(CFG& cfg) const;

    // `x % y` beside a `x / y` that dominates it, the divisor not a constant (the sweeps above
    // take those): `x - (x / y) * y`, an imul and a sub on the quotient already computed instead
    // of a second idiv. LLVM DivRemPairs' decomposition (lib/Transforms/Scalar/DivRemPairs.cpp);
    // it would PAIR them on x86 instead, where a divrem node yields both, and this IR has no
    // two-result instruction to pair into. The division may be in a dominating block when the
    // dividend, divisor and quotient are each one value there (strict SSA, or before SSA each
    // defined once in the function); otherwise earlier in the same block, none of the three
    // reassigned between. The pre-SSA run is the one every function gets. A remainder with no
    // such division before it but one AFTER it (`d = n % base; n /= base;`) takes that division
    // up to itself, leaving a copy of the quotient where it stood. An INSERTING sweep.
    bool decomposePairedRemainders(CFG& cfg) const;

    // Constant multiply -> a synthesized shift/lea/add/sub chain, chosen by a
    // COST MODEL rather than by a hand-listed set of constants (the shape gcc's
    // `synth_mult` has). Its own INSERTING sweep: a chain needs extra
    // instructions and fresh temps. See the definition for the cost model and
    // why the budget is what it is.
    bool reduceSynthMultiplies(CFG& cfg) const;

    // `(x * c1) * c2` -> `x * (c1 * c2)` where that shortens the dependence path from
    // x, block-locally; runs first, so the multiplies it rewrites are lowered by the
    // rules above. See the definition for why it is latency-gated.
    bool foldConstMultiplyChains(CFG& cfg) const;
};

// StrengthReduction over strict-SSA IR, for the runs inside the SSA pipeline.
class SsaStrengthReduction : public StrengthReduction {
public:
    SsaStrengthReduction() { strictSsa_ = true; }
    const char* name() const override { return "SsaStrengthReduce"; }
};

// One step of a synthesized constant multiply, applied to the running value.
// `k` is the shift amount; the accumulated value is always the left operand.
struct SynthMulStep {
    enum Kind {
        Shl,      // v = v << k                      1 insn
        LeaAdd,   // v = v + (v << k), k in 1..3      1 insn (lea [v + v*2^k])
        ShlAdd,   // v = v + (v << k)                 2 insns
        ShlSub,   // v = (v << k) - v                 2 insns
    };
    Kind kind;
    int k;
};

// Cheapest chain computing `x * t`, or false if nothing fits `budget` machine
// instructions. Exposed for testing: the search is the part worth pinning.
bool synthConstMultiply(uint64_t t, int budget, std::vector<SynthMulStep>& out);

// The synthesis budget the sweep uses at `block`, which depends on its pressure.
int synthMulBudgetAt(const CFGBlock& block);

