#include <transphorm/cfg/transforms/strength_reduce.h>

#include <inphorm/instr_table.h>   // latencyOf
#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>     // renderInstr
#include <transphorm/phorm_flags.h>           // kSynthMul

#include <transphorm/cfg/analyses/dominance.h>   // idom, for the dominating-def lookup
#include <transphorm/cfg/analyses/liveness.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/vreg_minter.h>

#include <string>
#include <algorithm>
#include <bit>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>


std::vector<DependencyRunner> StrengthReduction::dependencies() {
    // Liveness is for the synthesis sweep's PRESSURE term: an extra live temp
    // is free where registers are and a spill where they are not, so the block's
    // live count decides how much a constant multiply may be allowed to spend.
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
             CFG2_ANALYSIS_DEP(LivenessAnalysis) };
}

bool StrengthReduction::run(CFG& cfg, AnalysisManager& am) {
    CFG_DEBUG_PRINT("StrengthReduce", "%s: starting\n", cfg.function->name.c_str());

    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<LivenessAnalysis>(cfg);   // fills liveIn/liveOut for the pressure term
    budgetOf_.assign(cfg.numBlocks(), -1);  // read off that liveness, once per block
    // `idom` for the resolver's dominating-def lookup. Requested rather than assumed:
    // a stale chain would let it accept a def that does not dominate.
    am.getResult<DominanceAnalysis>(cfg);

    // The unique-def map the resolver's cross-block arm reads. Rebuilt per run because
    // every entry holds an Instruction pointer.
    constRes_.build(cfg);

    bool modified = false;
    size_t reduced = 0;

    if (foldConstMultiplyChains(cfg)) {
        modified = true;
        constRes_.build(cfg);   // the fold rewrote defs; every entry holds a pointer
    }

    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;

        size_t instrIdx = 0;
        for (Instruction& instr : block->irBlock->instructions) {
            bool changed = false;
            // Capture the pre-rewrite form so each reduction is traceable as
            // `before -> after`. A reduction that silently changes what the
            // instruction COMPUTES (rather than just how) is invisible in a
            // bare count, and this pass has already shipped one such
            // operand-direction bug (see tryReduceDivide's comment).
            std::string beforeStr;
            VReg b_rd = NO_REG, b_rs1 = NO_REG, b_rs2 = NO_REG;
            int64_t b_imm = 0;
            if (cfgDebugActive()) {
                try { beforeStr = renderInstr(instr); }
                catch (...) { beforeStr = "<unrenderable>"; }
                // renderInstr prints the 2-ADDRESS form, which hides rs1 --
                // precisely the field an operand-direction bug corrupts. Keep
                // the raw slots too.
                b_rd = instr.rd; b_rs1 = instr.rs1; b_rs2 = instr.rs2; b_imm = instr.imm;
            }
            switch (instr.op) {
                case Op::IMUL_RI:
                    changed = tryReduceMultiplyRI(instr);
                    break;
                case Op::IMUL_RR:
                    changed = tryReduceMultiplyRR(instr, *block, instrIdx);
                    break;
                case Op::IDIV_RR:
                    changed = tryReduceDivide(instr, *block, instrIdx, false);
                    break;
                case Op::UDIV_RR:
                    changed = tryReduceDivide(instr, *block, instrIdx, true);
                    break;
                case Op::IMOD_RR:
                    changed = tryReduceModulo(instr, *block, instrIdx, false);
                    break;
                case Op::UMOD_RR:
                    changed = tryReduceModulo(instr, *block, instrIdx, true);
                    break;
                case Op::MULSD_RR:
                case Op::MULSS_RR:
                    changed = tryReduceFpMultiplyByTwo(instr, *block, instrIdx);
                    break;
                default:
                    break;
            }
            if (changed) {
                modified = true;
                ++reduced;
                if (cfgDebugActive()) {
                    std::string afterStr;
                    try { afterStr = renderInstr(instr); }
                    catch (...) { afterStr = "<unrenderable>"; }
                    CFG_DEBUG_PRINT("StrengthReduce",
                        "  %s @%s:%zu  %s  ->  %s   [raw rd=v%d rs1=v%d rs2=v%d imm=%lld"
                        "  ->  rd=v%d rs1=v%d rs2=v%d imm=%lld]\n",
                        cfg.function->name.c_str(),
                        blockId(block.get()).c_str(), instrIdx,
                        beforeStr.c_str(), afterStr.c_str(),
                        (int)b_rd.num(), (int)b_rs1.num(), (int)b_rs2.num(), (long long)b_imm,
                        (int)instr.rd.num(), (int)instr.rs1.num(), (int)instr.rs2.num(),
                        (long long)instr.imm);
                }
            }
            ++instrIdx;
        }
    }

    // Separate sweeps: they INSERT, which the in-place loop above cannot do.
    // The multiply-chain fold ran BEFORE the loop above, so what it folded is
    // lowered by the loop and the synthesis sweep below like any other multiply.
    if (reduceSignedPow2Divides(cfg)) modified = true;
    if (reduceSignedPow2Modulos(cfg)) modified = true;
    if (reduceSignedMagicDivides(cfg)) modified = true;
    if (reduceUnsignedMagicDivides(cfg)) modified = true;
    if (decomposePairedRemainders(cfg)) modified = true;
    if (reduceSynthMultiplies(cfg)) modified = true;

    CFG_DEBUG_PRINT("StrengthReduce", "  %zu operations reduced\n", reduced);
    return modified;
}

bool StrengthReduction::tryReduceMultiplyRI(Instruction& instr) const {
    return reduceConstMultiply(instr);
}

// `x * 1` is `x`: a full-width copy, which copy propagation removes. The power-of-2
// rule below would otherwise take 1 as 2^0 and leave `shl x, 0` -- an instruction that
// survives to the final code (`n * sizeof<char>` in every string growth path); LLVM's
// InstSimplify folds `mul x, 1` to `x` the same way. Full width only (size 0 is IRGen's
// unstamped 64-bit ALU op): a narrow multiply truncates, and its shift is that truncation.
static bool reduceMultiplyByOne(Instruction& instr, VReg src) {
    if (instr.size != 0 && instr.size != 8) return false;
    instr.op = Op::MOV_RR;
    instr.rs1 = src;
    instr.rs2 = NO_REG;
    instr.imm = 0;
    instr.size = 8;
    instr.clearFlag(FLAG_SIGNED);
    return true;
}

bool reduceConstMultiply(Instruction& instr) {
    // IMUL_RI rd, imm  →  rd = rd * imm
    int64_t val = instr.imm;

    if (val == 1 && reduceMultiplyByOne(instr, instr.rs1)) return true;

    if (val == -1) {
        // x * -1 = -x
        instr.op = Op::NEG_R;
        instr.imm = 0;
        return true;
    }

    if (val > 0 && isPowerOf2(val)) {
        // x * 2^n = x << n
        int shift = log2Int(val);
        instr.op = Op::SHL_RI;
        instr.imm = shift;
        return true;
    }

    // x*3 / x*5 / x*9 = one LEA with a SIB scale: `lea rd, [x + x*2|4|8]`.
    // Worth a rule of its own because IMUL's latency -- `latencyOf(Op::IMUL_RR)`,
    // the one latency model, see inphorm/instr_table.h -- is paid on the
    // LOOP-CARRIED edge when the multiply is an accumulator update. tre_horner's
    // `m_acc *= 5` is exactly that: as IMUL the recurrence costs that per
    // iteration, as LEA it costs kAluLatency, and gcc emits the LEA pair
    // (`lea r8,[rdx+rdx*2]` / `lea rdx,[rdx+rdx*4]`) for the same loop.
    //
    // Restricted to size 4/8: the encoder has no 8/16-bit LEA form, and
    // escalating a narrow multiply to 64-bit would drop the truncation the
    // narrow op implies. Those keep the IMUL.
    if ((val == 3 || val == 5 || val == 9) &&
        (instr.size == 4 || instr.size == 8) && instr.rs1 != NO_REG) {
        instr.op    = Op::LEA_R;
        instr.imm   = 0;
        const int8_t scale = (val == 3) ? 2 : (val == 5) ? 4 : 8;
        setMemOperand(instr, RegAddr{instr.rs1, instr.rs1, scale, 0, 0});  // index == base
        return true;
    }

    return false;
}

// The bits of an FP constant `src` from the nearest def above `instrIdx`: a lift
// (`movq_xr` for a double, `movd_xr` for a float, `lift`) of an integer the resolver
// finds constant. The lift is looked for in the block only: pre-SSA a value can be
// redefined, and only the nearest def above the use speaks for it.
static bool findFpConstDefBefore(const CFGBlock& block, size_t instrIdx, VReg src, Op lift,
                                 const ConstOperandResolver& res, int64_t& outBits) {
    if (src == NO_REG) return false;
    for (int i = static_cast<int>(instrIdx) - 1; i >= 0; --i) {
        const Instruction& prev = block.irBlock->instructions[i];
        if (InstrAccess::getDef(prev) != src) continue;
        if (prev.op != lift) return false;
        return res.resolve(block, static_cast<size_t>(i), prev.rs1, outBits, 0);
    }
    return false;
}

// `x * 2.0` -> `x + x`, EXACT in IEEE arithmetic for every x: doubling is one exact
// operation either way (an overflow is inf both ways, a NaN propagates, -0.0 stays
// -0.0), so no fast-math licence is involved. MSVC emits it; it also makes both arms of
// `c ? x * 2.0 : x + 1.0` an add with the operand x, which select sinking then merges.
bool StrengthReduction::tryReduceFpMultiplyByTwo(Instruction& instr, CFGBlock& block,
                                                 size_t instrIdx) const {
    const bool isDouble = instr.op == Op::MULSD_RR;
    const Op lift = isDouble ? Op::MOVQ_XR : Op::MOVD_XR;
    const int64_t two = isDouble ? static_cast<int64_t>(0x4000000000000000ULL)
                                 : static_cast<int64_t>(0x40000000ULL);
    int64_t bits = 0;
    VReg live = NO_REG;
    if (findFpConstDefBefore(block, instrIdx, instr.rs2, lift, constRes_, bits)) live = instr.rs1;
    else if (findFpConstDefBefore(block, instrIdx, instr.rs1, lift, constRes_, bits)) live = instr.rs2;
    else return false;
    if (!isDouble) bits = static_cast<int64_t>(static_cast<uint32_t>(bits));
    if (bits != two) return false;
    instr.op = isDouble ? Op::ADDSD_RR : Op::ADDSS_RR;
    instr.rs1 = live;
    instr.rs2 = live;
    return true;
}

bool StrengthReduction::tryReduceMultiplyRR(Instruction& instr, CFGBlock& block, size_t instrIdx) const {
    // IMUL_RR is 3-address: `rd = rs1 * rs2` (commutative). Either operand
    // may be the MOV_RI constant; the OTHER one is the live value the
    // rewritten shift / neg must read from. The previous version blindly
    // checked rs1, ignored rs2, and emitted `SHL_RI rd, NO_REG, shift` —
    // which made the rewritten shift read from a garbage register, returning
    // 0 / NO_REG-indexed slot contents instead of `liveOperand << shift`.
    // Buffers and arrays exposed this because their element-offset compute
    // `i * sizeof(T)` strength-reduces to SHL_RI; with the rs1 wiped, the
    // offset went wild and the load SEGV'd.
    int64_t val = 0;
    VReg liveOperand = NO_REG;
    if (constRes_.resolve(block, instrIdx, instr.rs1, val, 0)) {
        liveOperand = instr.rs2;
    } else if (constRes_.resolve(block, instrIdx, instr.rs2, val, 0)) {
        liveOperand = instr.rs1;
    } else {
        return false;
    }
    if (val == 1 && reduceMultiplyByOne(instr, liveOperand)) return true;
    if (val == -1) {
        // x * -1 = -x  →  `rd = -liveOperand`
        instr.op = Op::NEG_R;
        instr.rs1 = liveOperand;
        instr.rs2 = NO_REG;
        instr.imm = 0;
        return true;
    }
    if (val > 0 && isPowerOf2(val)) {
        // x * 2^n = x << n  →  `rd = liveOperand << n`
        instr.op = Op::SHL_RI;
        instr.rs1 = liveOperand;
        instr.rs2 = NO_REG;
        instr.imm = log2Int(val);
        return true;
    }
    return false;
}

// Signed `x / 2^n` -> a bias-corrected arithmetic shift.
//
// The naive `x >> n` is WRONG for negative x: C rounds the quotient toward
// ZERO, an arithmetic shift rounds toward MINUS INFINITY (-7/4 == -1, but
// -7>>2 == -2). tryReduceDivide is right to refuse it. The standard fix adds a
// bias of (2^n - 1) when x is negative, so the truncation lands on the same
// side:
//
//     t    = x >> 63          ; all-ones if x < 0, else 0   (SAR by width-1)
//     bias = t >>> (64 - n)   ; 2^n - 1 if x < 0, else 0    (SHR, logical)
//     rd   = (x + bias) >> n  ; SAR
//
// Three cheap ALU ops replacing an IDIV (latencyOf(Op::IDIV_RR); the table
// carries the worst case because the instruction is data-dependent and varies
// 76-102 within one uarch alone). Both gcc and clang do the
// equivalent (they use `lea 3(%rbx)` + `cmovns` + `and $-4`, which fuses the
// following `*4` -- see the `(x/C)*C` note below).
//
// Found on matmul_tiled_unroll4, whose `j0 + ((j_end - j0) / 4) * 4` unroll
// bound compiled to an IDIV INSIDE the k-loop. gcc and clang emit ZERO
// divisions in that function; we emitted one per k-iteration, comparable to the
// entire inner loop's cost.
//
// Runs as a separate sweep because it INSERTS: every other helper here is an
// in-place one-to-one rewrite, and the main loop iterates instructions by
// reference while indexing, so inserting there would invalidate it.
// Append `in` at width `size`. `isSigned` sets FLAG_SIGNED, which a narrow step that
// can go negative needs: the interpreter re-canonicalizes a narrow result after each op
// and sign-extends it only under the flag (see reduceSignedPow2Divides).
static void pushSized(std::vector<Instruction>& out, Instruction in, uint8_t size, bool isSigned) {
    in.size = size;
    if (isSigned) in.setFlag(FLAG_SIGNED);
    out.push_back(in);
}

// The rounding bias both signed power-of-two rewrites add before shifting or
// masking: 0 when x >= 0, 2^n - 1 when x < 0, built as `(x >>s (bits-1)) >>u
// (bits-n)`. Appends its instructions to `out` and returns the bias vreg.
//
// For n == 1 that is `x >>u (bits-1)`: the arithmetic shift only smears the sign
// bit that the logical shift then extracts, so it is one op, not two. LLVM emits
// the single `srl` for exactly this case. It sits on the critical path of a
// binary search's midpoint, `lo + (hi - lo) / 2`.
static VReg emitSignedPow2Bias(VReg x, int n, uint8_t size, VRegMinter& minter,
                               std::vector<Instruction>& out) {
    const int bits = size * 8;
    const VReg tmpBias = minter.mint(size, /*isSigned=*/true);
    // LOGICAL, deliberately: it turns the all-ones sign mask into the small
    // positive bias 2^n - 1 rather than back into -1, so it must NOT carry
    // FLAG_SIGNED (the interpreter would sign-extend the narrow result).
    static const bool singleShift = kSdivPow2SingleShift.asBool();
    VReg biasSrc = x;
    if (!(n == 1 && singleShift)) {
        // FLAG_SIGNED: the interpreter re-canonicalizes a narrow result after each
        // op and sign-extends only when it is set; see reduceSignedPow2Divides.
        const VReg tmpSign = minter.mint(size, /*isSigned=*/true);
        pushSized(out, Instr::sar_ri(tmpSign, x, static_cast<uint8_t>(bits - 1)), size, true);
        biasSrc = tmpSign;
    }
    pushSized(out, Instr::shr_ri(tmpBias, biasSrc, static_cast<uint8_t>(bits - n)), size, false);
    return tmpBias;
}

// Signed `x % 2^n`. The unsigned form is a plain AND and is handled in place by
// tryReduceModulo; the signed form is not, because `x & (2^n - 1)` is never
// negative while `x % 2^n` takes the sign of x (-5 % 8 is -5, not 3).
//
//     x % 2^n  ==  x - ((x + bias) & ~(2^n - 1))
//
// with the same `bias` reduceSignedPow2Divides builds -- 0 when x >= 0 and
// 2^n - 1 when x < 0 -- because that expression IS `(x / 2^n) * 2^n`, and
// subtracting it from x is the definition of the remainder. Checked against the
// cases that matter: x=-5,n=3 gives bias 7, sum 2, and 0, so -5; x=-8 gives
// bias 7, sum -1, and -8, so 0; x=9 gives bias 0, and 8, so 1.
//
// Five ALU ops against an IMOD (latencyOf(Op::IMOD_RR)). Found because a bench kernel's
// `t % 8` on a plain non-negative loop counter emitted a full division where
// gcc emitted `and r8d, 0x7` -- but this is deliberately the GENERAL rewrite
// rather than a non-negativity special case, so it needs no proof about x and
// fires wherever the divisor is a constant power of two.
// The inserting walk every sweep below shares. For each instruction I = ins[i], `rewrite(block, i,
// I, minter, seq)` either declines (false) or turns I into the sequence's LAST instruction -- so its
// rd, and every use of it, stays -- and fills `seq` with the instructions that go before it,
// which are inserted; `afterInsert()` then runs. ONE minter per sweep (it owns the clamp above
// the physreg boundary and the high-water publish, vreg_minter.h).
template <class Rewrite, class AfterInsert>
static bool sweepInserting(CFG& cfg, Rewrite rewrite, AfterInsert afterInsert) {
    if (!cfg.function) return false;
    bool modified = false;
    VRegMinter minter(cfg);
    for (auto& block : cfg.blocks) {
        if (!block->reachable || !block->irBlock) continue;
        auto& ins = block->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            std::vector<Instruction> seq;
            if (!rewrite(*block, i, ins[i], minter, seq)) continue;
            ins.insert(ins.begin() + static_cast<long>(i), seq.begin(), seq.end());
            i += seq.size();
            afterInsert();
            modified = true;
        }
    }
    return modified;
}

// The division / remainder sweeps by a constant: for each `op` whose divisor `res` resolves to
// a constant, `rewrite(I, val, minter, seq)` as above; `res` is rebuilt after each insert
// (every entry holds an Instruction pointer).
template <class Rewrite>
static bool sweepConstDivisors(CFG& cfg, Op op, ConstOperandResolver& res, Rewrite rewrite) {
    return sweepInserting(
        cfg,
        [&](CFGBlock& block, size_t i, Instruction& I, VRegMinter& minter, std::vector<Instruction>& seq) {
            if (I.op != op || I.rs1 == NO_REG || I.rd == NO_REG) return false;
            int64_t val = 0;
            if (!res.resolve(block, i, I.rs2, val, 0)) return false;
            return rewrite(I, val, minter, seq);
        },
        [&]() { res.build(cfg); });
}

// A remainder that is only ever asked whether it is zero needs no sign: x % 2^n is zero
// exactly when x's low n bits are, whatever x's sign, so `x & (2^n - 1)` answers the same
// question in one op (`i % 2 == 0`, `k % 8 != 0`). Off: the general signed form below.
Flag kModPow2ZeroTest{"mod-pow2-zero-test", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "a signed x % 2^n whose result is only compared with zero becomes x & (2^n - 1)"};

// Whether every reader of `v` only asks whether it is zero: each is `cmp v, 0` or
// `test v, v`, and the flags it sets reach nothing but readers of ZF (je / jne / sete /
// setne / cmove / cmovne) before they are overwritten. `v` has ONE definition (the caller's
// check), so before SSA every reader reads that value. One scan of the function.
static bool onlyTestedForZero(const CFG& cfg, VReg v) {
    const Function& fn = *cfg.function;
    bool tested = false;
    VRegList uses;
    // Which reader keeps the general form, and why.
    auto refuse = [&](const CFGBlock& block, size_t at, const Instruction& in, const char* why) {
        CFG_DEBUG_PRINT("StrengthReduce", "  v%u keeps its sign: %s:%zu `%s` %s\n", v.num(),
                        blockId(&block).c_str(), at, renderInstr(in).c_str(), why);
        return false;
    };
    for (const auto& block : cfg.blocks) {
        if (!block->reachable || !block->irBlock) continue;
        const auto& ins = block->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const Instruction& in = ins[i];
            uses.clear();
            InstrAccess::getAllUses(in, uses);
            bool reads = false;
            for (VReg u : uses) reads = reads || u == v;
            if (!reads) continue;
            const bool zeroTest = (in.op == Op::CMP_RI && in.rs1 == v && in.imm == 0) ||
                                  (in.op == Op::TEST_RR && in.rs1 == v && in.rs2 == v);
            if (!zeroTest) return refuse(*block, i, in, "reads the value");
            // The compare's flags: ZF alone may be read until every flag is written again.
            bool overwritten = false;
            for (size_t j = i + 1; j < ins.size() && !overwritten; ++j) {
                if (InstrAccess::flagUses(ins[j], fn) & ~rflag::ZF)
                    return refuse(*block, j, ins[j], "reads more of the compare than whether it is zero");
                overwritten = (InstrAccess::flagDefs(ins[j], fn) & rflag::ALL) == rflag::ALL;
            }
            if (!overwritten && !flagsDeadAfter(*block, ins.size() - 1, fn))
                return refuse(*block, i, in, "sets flags that leave the block");
            tested = true;
        }
    }
    if (!tested) CFG_DEBUG_PRINT("StrengthReduce", "  v%u keeps its sign: nothing reads it\n", v.num());
    return tested;
}

bool StrengthReduction::reduceSignedPow2Modulos(CFG& cfg) const {
    static const bool zeroTest = kModPow2ZeroTest.asBool();
    const std::unordered_map<VReg, int> defCount =
        zeroTest && cfg.function ? vregDefCounts(cfg) : std::unordered_map<VReg, int>{};
    return sweepConstDivisors(cfg, Op::IMOD_RR, constRes_, [&](Instruction& I, int64_t val, VRegMinter& minter,
                                                    std::vector<Instruction>& seq) {
            if (!(val > 0 && isPowerOf2(val))) return false;
            const int n = log2Int(val);
            if (n == 0) return false;             // x % 1 == 0, left to the peephole

            const VReg x  = I.rs1;
            const VReg rd = I.rd;

            // The modulus' own width, so the sign bit sampled is the right one.
            const uint8_t size = I.size ? I.size : 8;
            const int bits = size * 8;
            if (n >= bits) return false;          // shift amounts must stay in range

            if (zeroTest) {
                auto dc = defCount.find(rd);
                const int defs = dc == defCount.end() ? 0 : dc->second;
                if (defs != 1)
                    CFG_DEBUG_PRINT("StrengthReduce", "  v%u keeps its sign: %d definitions\n",
                                    rd.num(), defs);
                if (defs == 1 && onlyTestedForZero(cfg, rd)) {
                    I.op = Op::AND_RI;
                    I.rs1 = x;
                    I.rs2 = NO_REG;
                    I.imm = val - 1;
                    CFG_DEBUG_PRINT("StrengthReduce",
                        "  signed %%%lld -> and %lld (v%u is only tested for zero, %d-bit)\n",
                        (long long)val, (long long)(val - 1), rd.num(), bits);
                    return true;
                }
            }

            // Each temp is a genuinely new value at the modulus' own width, so the
            // class is stated with the name rather than inherited.
            // FLAG_SIGNED on every sub-8-byte step for the reason the division
            // sweep documents at length: the interpreter re-canonicalizes a
            // narrow result after each op and SIGN-extends only when the flag is
            // set, so without it a negative intermediate becomes positive at 64
            // bits and the following arithmetic shift reads the wrong sign.
            const VReg tmpBias = emitSignedPow2Bias(x, n, size, minter, seq);
            const VReg tmpSum  = minter.mint(size, /*isSigned=*/true);
            const VReg tmpAnd  = minter.mint(size, /*isSigned=*/true);

            pushSized(seq, Instr::add_rr(tmpSum, tmpBias, x), size, true);
            // ~(2^n - 1) == -2^n. Clearing the low n bits of the biased value is
            // the truncated-toward-zero quotient scaled back up.
            pushSized(seq, Instr::and_ri(tmpAnd, tmpSum, -val), size, true);

            // The IMOD itself becomes the final subtract.
            I.op = Op::SUB_RR;
            I.rs1 = x;
            I.rs2 = tmpAnd;
            I.imm = 0;
            I.setFlag(FLAG_SIGNED);
            CFG_DEBUG_PRINT("StrengthReduce",
                "  signed %%%lld -> [sar]/shr/add/and/sub (v%u, %d-bit)\n",
                (long long)val, rd.num(), bits);
            return true;
        });
}

bool StrengthReduction::decomposePairedRemainders(CFG& cfg) const {
    if (!cfg.function) return false;
    // Every division by a register, keyed by its operands and kind; a remainder looks for the
    // one it pairs with. Pointers into block vectors: collected first, then the rewrite
    // inserts, so they are taken again per block below rather than kept across an insert.
    struct Div { const CFGBlock* block; size_t idx; VReg q; };
    auto key = [](const Instruction& in, Op divOp) {
        return std::to_string(static_cast<int>(divOp)) + ":" + std::to_string(in.rs1.num()) + ":" +
               std::to_string(in.rs2.num()) + ":" + std::to_string(in.size);
    };
    std::unordered_map<std::string, std::vector<Div>> divs;
    // How many definitions each name has, a parameter's arrival being one. Before SSA a name
    // with one is one value wherever it is read, exactly as in SSA, which is what lets a division
    // in a dominating block pair there too.
    const std::unordered_map<VReg, int> defCount = vregDefCounts(cfg);
    for (auto& block : cfg.blocks) {
        if (!block->reachable || !block->irBlock) continue;
        const auto& ins = block->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const Op op = ins[i].op;
            if ((op != Op::IDIV_RR && op != Op::UDIV_RR) || ins[i].rd == NO_REG || ins[i].rs1 == NO_REG ||
                ins[i].rs2 == NO_REG)
                continue;
            divs[key(ins[i], op)].push_back(Div{block.get(), i, ins[i].rd});
        }
    }
    if (divs.empty()) return false;
    return sweepInserting(
        cfg,
        [&](CFGBlock& block, size_t i, Instruction& I, VRegMinter& minter, std::vector<Instruction>& seq) {
            if ((I.op != Op::IMOD_RR && I.op != Op::UMOD_RR) || I.rd == NO_REG) return false;
            const bool isUnsigned = I.op == Op::UMOD_RR;
            // Why a remainder kept its division. Silence here reads exactly like a sweep that
            // never ran.
            auto decline = [&](const char* why) {
                CFG_DEBUG_PRINT("StrengthReduce", "  %s %s:%zu keeps v%d = v%d %% v%d -- %s\n",
                                cfg.function->name.c_str(), blockId(&block).c_str(), i, static_cast<int>(I.rd.num()),
                                static_cast<int>(I.rs1.num()), static_cast<int>(I.rs2.num()), why);
                return false;
            };
            const Op divOp = isUnsigned ? Op::UDIV_RR : Op::IDIV_RR;
            const std::string pairKey = key(I, divOp);
            auto it = divs.find(pairKey);
            // A division that runs before the remainder on every path, with the same values. In
            // strict SSA: earlier in this block or in a dominating block (a name is one value).
            // Before SSA a name can be assigned again, so: earlier in THIS block, with nothing
            // between redefining the dividend, the divisor or the quotient. A division's index is
            // from before any insert this sweep made; inserts land only at or after the remainder
            // being rewritten, which is after every same-block division it pairs with.
            auto& ins = block.irBlock->instructions;
            // An inline-asm block's outputs are not its getDef, so it reads as touching everything.
            auto redefines = [&](const Instruction& in, VReg q) {
                if (in.op == Op::ASM_BLOCK) return true;
                const VReg def = InstrAccess::getDef(in);
                return def != NO_REG && (def == I.rs1 || def == I.rs2 || def == q);
            };
            auto untouchedBetween = [&](size_t from, size_t to, VReg q) {
                for (size_t k = from + 1; k < to; ++k)
                    if (redefines(ins[k], q)) return false;
                return true;
            };
            auto definedOnce = [&](VReg v) {
                if (!x64::isVirtualReg(v)) return false;   // a physical register is many values
                auto c = defCount.find(v);
                return c == defCount.end() || c->second == 1;
            };
            const Div* pair = nullptr;
            const size_t known = it == divs.end() ? 0 : it->second.size();
            for (size_t n = 0; n < known; ++n) {
                const Div& d = it->second[n];
                // `n = n / b` leaves a dividend that is no longer the one it divided.
                if (d.q == I.rs1 || d.q == I.rs2) continue;
                const bool oneValue = strictSsa_ || (definedOnce(I.rs1) && definedOnce(I.rs2) && definedOnce(d.q));
                const bool before = d.block == &block
                    ? d.idx < i && (oneValue || untouchedBetween(d.idx, i, d.q))
                    : oneValue && DominanceAnalysis::dominates(d.block, &block);
                if (before) {
                    pair = &d;
                    break;
                }
            }
            const uint8_t size = I.size ? I.size : 8;
            const VReg x = I.rs1;
            const VReg y = I.rs2;
            VReg q = pair ? pair->q : NO_REG;
            if (!pair) {
                // The remainder FIRST (`d = n % base; n /= base;`, a digit loop). Every such
                // division the remainder runs before on every path, with the same operand values,
                // moves up to here: it traps exactly where the remainder would, and where it stood
                // is a copy of the quotient. Later in this block until an operand is assigned, and
                // in the blocks this one dominates when each operand is one value.
                //
                // In this block the scan follows plain copies of the operands: `n /= b` divides a
                // copy of n (`t = n; t = t / b; n = t`), which copy propagation leaves in a loop.
                std::vector<VReg> copiesOfX;
                std::vector<VReg> copiesOfY;
                auto among = [](const std::vector<VReg>& set, VReg v) {
                    return std::find(set.begin(), set.end(), v) != set.end();
                };
                auto sameDivision = [&](const Instruction& d) {
                    return d.op == divOp && d.rd != NO_REG && d.size == I.size &&
                           (d.rs1 == x || among(copiesOfX, d.rs1)) && (d.rs2 == y || among(copiesOfY, d.rs2));
                };
                std::vector<Instruction*> later;
                if (I.rd != x && I.rd != y) {   // `n %= b` leaves no dividend to divide
                    for (size_t k = i + 1; k < ins.size(); ++k) {
                        Instruction& in = ins[k];
                        if (sameDivision(in)) later.push_back(&in);
                        if (redefines(in, NO_REG)) break;
                        const VReg def = InstrAccess::getDef(in);
                        if (def == NO_REG) continue;
                        std::erase(copiesOfX, def);
                        std::erase(copiesOfY, def);
                        const bool wholeCopy = in.op == Op::MOV_RR && in.operandBytes() >= size && !in.isRdFP() &&
                                               !in.isRsFP() && x64::isVirtualReg(def);
                        if (!wholeCopy) continue;
                        if (in.rs1 == x || among(copiesOfX, in.rs1)) copiesOfX.push_back(def);
                        if (in.rs1 == y || among(copiesOfY, in.rs1)) copiesOfY.push_back(def);
                    }
                    copiesOfX.clear();   // another block's division names the operands themselves
                    copiesOfY.clear();
                    if (it != divs.end() && (strictSsa_ || (definedOnce(x) && definedOnce(y)))) {
                        std::vector<const CFGBlock*> seen;
                        for (const Div& d : it->second) {
                            if (d.block == &block || std::find(seen.begin(), seen.end(), d.block) != seen.end()) continue;
                            seen.push_back(d.block);
                            if (!DominanceAnalysis::dominates(&block, d.block)) continue;
                            for (Instruction& cand : d.block->irBlock->instructions)
                                if (sameDivision(cand)) later.push_back(&cand);
                        }
                    }
                }
                if (later.empty())
                    return decline(strictSsa_ ? "no such division dominates it or is dominated by it"
                                              : "no such division dominates it with its operands, quotient each "
                                                "assigned at most once, nor shares its block with them untouched");
                q = minter.mint(size, !isUnsigned);
                Instruction hoisted = *later.front();
                hoisted.rd = q;
                hoisted.rs1 = x;
                hoisted.rs2 = y;
                seq.push_back(hoisted);
                // The quotient is already canonical for its width, so the copy is a plain move.
                for (Instruction* d : later) *d = Instr::mov_rr(d->rd, q);
                // A later remainder of these operands pairs with the division now standing here.
                divs[pairKey].push_back(Div{&block, i, q});
                CFG_DEBUG_PRINT("StrengthReduce", "  %s %s:%zu: v%d = v%d / v%d moved up to its remainder (%zu division%s)\n",
                                cfg.function->name.c_str(), blockId(&block).c_str(), i, static_cast<int>(q.num()),
                                static_cast<int>(x.num()), static_cast<int>(y.num()), later.size(), later.size() == 1 ? "" : "s");
            }
            // FLAG_SIGNED on the narrow product for the reason the sweeps above give: the
            // interpreter re-canonicalizes a narrow result per op and sign-extends only on it.
            // The remainder's own signedness carries over, so an unsigned one stays unsigned.
            const VReg prod = minter.mint(size, !isUnsigned);
            pushSized(seq, Instr::imul_rr(prod, q, y), size, !isUnsigned);
            CFG_DEBUG_PRINT("StrengthReduce", "  %s %%: v%d = v%d - v%d * v%d\n", cfg.function->name.c_str(),
                            static_cast<int>(I.rd.num()), static_cast<int>(x.num()), static_cast<int>(q.num()), static_cast<int>(y.num()));
            // The remainder itself becomes the final subtract, so its rd and every use stay.
            I.op = Op::SUB_RR;
            I.rs1 = x;
            I.rs2 = prod;
            I.imm = 0;
            if (!isUnsigned) I.setFlag(FLAG_SIGNED);
            return true;
        },
        []() {});
}

bool StrengthReduction::reduceSignedPow2Divides(CFG& cfg) const {
    return sweepConstDivisors(cfg, Op::IDIV_RR, constRes_, [](Instruction& I, int64_t val, VRegMinter& minter,
                                                   std::vector<Instruction>& seq) {
            if (!(val > 0 && isPowerOf2(val))) return false;
            const int n = log2Int(val);
            if (n == 0) return false;             // x / 1, left to the peephole

            const VReg x  = I.rs1;
            const VReg rd = I.rd;

            // Operate at the division's own width so the sign bit is the right
            // one: a 4-byte IDIV must sample bit 31, not bit 63.
            const uint8_t size = I.size ? I.size : 8;
            const int bits = size * 8;

            // All three temps carry the DIVIDEND's value at the division's own
            // width, and every sub-8-byte step here is signed -- the same fact the
            // FLAG_SIGNED note below spells out. Stating it lets a spilled sign/bias
            // temp use that width instead of a full qword.
            //
            // The MINTER is what keeps these above the physreg boundary. A bare
            // `frameMaxValueId + 1` is not enough this early in the pipeline: the
            // counter can still be below `x64::kFirstVirtualReg`, so the "fresh"
            // vreg comes out as a PHYSICAL register (observed: `sar ecx, 31`
            // clobbering the incoming parameter).
            const VReg tmpBias = emitSignedPow2Bias(x, n, size, minter, seq);
            // A separate temp, for the biased dividend. Writing the add back into
            // tmpBias (`add tmpBias, x`, rd == rs1) would define tmpBias TWICE --
            // once by the SHR, once by the ADD -- a strict-SSA violation that
            // matters in two places:
            //   (a) run BEFORE SSA construction, the multi-def name trips LICM's
            //       `multiDefs` veto, which then refuses to hoist this whole
            //       chain (matmul_tiled_unroll4 would recompute
            //       `j0 + ((j_end - j0) / 4) * 4` at loop depth 5 on every entry
            //       to the innermost loop);
            //   (b) run AFTER SSA construction, it breaks SSA outright, and a
            //       multi-def name inflates omega above peak register-resident
            //       pressure and false-fails the chordal colourer into spurious
            //       spills.
            // A fresh destination costs one vreg and makes all three steps
            // single-def by construction.
            const VReg tmpSum = minter.mint(size, /*isSigned=*/true);

            // SHL/SHR/SAR_RI are THREE-address in the IR (`rd = rs1 >> imm`);
            // the `sar rd, imm` in ir_ops.h describes the MACHINE encoding, and
            // emit_prepare's 2-address lowering inserts the `mov rd, rs1` when
            // rd != rs1. The interpreter reads rs1 too, so writing rs1 here is
            // the correct and portable form.
            // FLAG_SIGNED is REQUIRED on every sub-8-byte step here, not
            // decoration. The interpreter models a GPR as one canonical int64
            // and re-canonicalizes after each op via canonicalizeNarrowValue,
            // which SIGN-extends only when FLAG_SIGNED is set and otherwise
            // ZERO-masks. Without it, `x + bias` = 0x80000003 (negative as an
            // int32) is widened to 0x0000_0000_8000_0003 -- positive at 64 bits
            // -- and the following SAR shifts a positive value, so INT_MIN/4
            // came out POSITIVE. The JIT was correct throughout (hardware
            // sign-extends per the machine op), making this an interpreter-only
            // wrong answer: exactly the divergence the flag exists to prevent.
            // The bias step (in emitSignedPow2Bias) is the ONE deliberate
            // exception: a LOGICAL shift of the sign mask must NOT sign-extend.
            pushSized(seq, Instr::add_rr(tmpSum, tmpBias, x), size, true);

            // The IDIV itself becomes the final arithmetic shift.
            I.op = Op::SAR_RI;
            I.rs1 = tmpSum;
            I.rs2 = NO_REG;
            I.imm = n;
            I.setFlag(FLAG_SIGNED);
            CFG_DEBUG_PRINT("StrengthReduce",
                "  signed /%lld -> [sar]/shr/add/sar (v%u, %d-bit)\n",
                (long long)val, rd.num(), bits);
            return true;
        });
}

// The magic reciprocal of a positive signed divisor at W bits, U the W-bit unsigned type
// (Hacker's Delight 10-1, as LLVM's SignedDivisionByConstantInfo::get, which is also
// width-generic): q = mulhs(x, m) [+ x when m reads negative] >> s, plus the sign bit.
// For ad = |d| >= 2 and not a power of two; the callers take the sign from d themselves.
template <typename U> struct SignedMagic { U m; int s; };

template <typename U> static SignedMagic<U> signedMagic(U ad) {
    constexpr int W = static_cast<int>(sizeof(U) * 8);
    const U two = U(1) << (W - 1);
    const U anc = two - 1 - two % ad;
    int p = W - 1;
    U q1 = two / anc, r1 = two - q1 * anc;
    U q2 = two / ad,  r2 = two - q2 * ad;
    U delta = 0;
    do {
        ++p;
        q1 <<= 1; r1 <<= 1;
        if (r1 >= anc) { ++q1; r1 -= anc; }
        q2 <<= 1; r2 <<= 1;
        if (r2 >= ad) { ++q2; r2 -= ad; }
        delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0));
    return SignedMagic<U>{U(q2 + 1), p - W};
}

// A constant in a register, at 8 bytes: no 64 x 64 multiply takes an immediate.
static VReg emitConstReg(int64_t v, bool isSigned, VRegMinter& minter, std::vector<Instruction>& out) {
    const VReg r = minter.mint(8, isSigned);
    out.push_back(Instr::mov_ri(r, v));
    return r;
}

// x * d at `size`: d an imm32 when it fits, which at 4 bytes it always does (the low 32
// bits of the product are the same either way).
static VReg emitMulConst(VReg x, int64_t d, uint8_t size, bool isSigned, VRegMinter& minter,
                         std::vector<Instruction>& out) {
    const VReg qd = minter.mint(size, isSigned);
    if (size == 4)
        pushSized(out, Instr::imul_ri(qd, x, static_cast<int32_t>(d)), 4, isSigned);
    else if (d >= INT32_MIN && d <= INT32_MAX)
        pushSized(out, Instr::imul_ri(qd, x, d), 8, isSigned);
    else
        pushSized(out, Instr::imul_rr(qd, x, emitConstReg(d, isSigned, minter, out)), 8, isSigned);
    return qd;
}

// `x / d` up to its last step, gcc's way (expmed.cc, expand_divmod): `t`, the shifted
// estimate from |d|'s magic, and `xsign` = x >> 31, the DIVIDEND's sign (-1 or 0). The
// quotient is t - xsign for d > 0 and xsign - t for d < 0. Taking the sign from x rather
// than from t (LLVM's `t + (t >>> 31)`) leaves one op after the estimate instead of two,
// and several divisions of one x share the shift: `v/7 + v/10 - v%3` was 9 fixup ops
// per element where gcc spends 5. 32-bit: the high half comes from one 64-bit imul of
// the sign-extended operands, so no register is fixed. 64-bit: from SMULH_RR, the
// one-operand imul's RDX, so the post-shift cannot fold into it. |d| fits: the type's
// minimum is a power of two, which the caller excludes.
static void emitSignedMagicQuotient(VReg x, int64_t d, uint8_t size, VRegMinter& minter,
                                    std::vector<Instruction>& out, VReg& t, VReg& xsign) {
    const uint64_t ad = d < 0 ? 0 - static_cast<uint64_t>(d) : static_cast<uint64_t>(d);
    if (size == 8) {
        const SignedMagic<uint64_t> mg = signedMagic<uint64_t>(ad);
        const int64_t m = static_cast<int64_t>(mg.m);
        VReg cur = minter.mint(8, /*isSigned=*/true);
        pushSized(out, Instr::smulh_rr(cur, x, emitConstReg(m, true, minter, out)), 8, true);
        if (m < 0) {   // |d|'s magic overflowed int64: add x back
            const VReg adj = minter.mint(8, /*isSigned=*/true);
            pushSized(out, Instr::add_rr(adj, cur, x), 8, true);
            cur = adj;
        }
        if (mg.s > 0) {
            const VReg sh = minter.mint(8, /*isSigned=*/true);
            pushSized(out, Instr::sar_ri(sh, cur, static_cast<uint8_t>(mg.s)), 8, true);
            cur = sh;
        }
        xsign = minter.mint(8, /*isSigned=*/true);
        pushSized(out, Instr::sar_ri(xsign, x, 63), 8, true);
        t = cur;
        return;
    }
    const SignedMagic<uint32_t> smg = signedMagic<uint32_t>(static_cast<uint32_t>(ad));
    struct { int32_t m; int s; } mg{static_cast<int32_t>(smg.m), smg.s};
    const VReg x64 = minter.mint(8, /*isSigned=*/true);
    Instruction ext{Op::MOVX_RR};   // sign-extend: size is the SOURCE width
    ext.rd = x64;
    ext.rs1 = x;
    pushSized(out, ext, 4, true);
    const VReg prod = minter.mint(8, /*isSigned=*/true);
    pushSized(out, Instr::imul_ri(prod, x64, mg.m), 8, false);
    // The high half, ARITHMETIC: the result is then the canonical sign-extended form
    // of the 32-bit value, which the interpreter's narrow ops below assume. With no
    // `+ x` between them the post-shift folds in: prod is a product of two 32-bit
    // values, so prod >> 32 already fits 32 bits and prod >> (32 + s) is exact (gcc's
    // `sar rsi, 0x22` for /10, where this emitted `sar 32 ; sar 2`).
    const bool addX = mg.m < 0;   // |d|'s magic overflowed int32: add x back
    const VReg hi = minter.mint(4, /*isSigned=*/true);
    const int foldShift = addX ? 0 : mg.s;
    pushSized(out, Instr::sar_ri(hi, prod, static_cast<uint8_t>(32 + foldShift)), 8, true);
    VReg cur = hi;
    if (addX) {
        const VReg adj = minter.mint(4, /*isSigned=*/true);
        pushSized(out, Instr::add_rr(adj, cur, x), 4, true);
        cur = adj;
        if (mg.s > 0) {
            const VReg sh = minter.mint(4, /*isSigned=*/true);
            pushSized(out, Instr::sar_ri(sh, cur, static_cast<uint8_t>(mg.s)), 4, true);
            cur = sh;
        }
    }
    xsign = minter.mint(4, /*isSigned=*/true);
    pushSized(out, Instr::sar_ri(xsign, x, 31), 4, true);
    t = cur;
}

bool StrengthReduction::reduceSignedMagicDivides(CFG& cfg) const {
    static const bool on = kSdivMagic.asBool();
    if (!on) return false;
    auto rewrite = [](Instruction& I, int64_t val, VRegMinter& minter, std::vector<Instruction>& seq) {
        const uint8_t size = I.size;
        if (size != 4 && size != 8) return false;
        if (size == 4 && (val < INT32_MIN || val > INT32_MAX)) return false;
        if (val == 0 || val == 1 || val == -1 || val == INT64_MIN) return false;
        if (isPowerOf2(val < 0 ? -val : val)) return false;   // the power-of-two sweeps' shape
        const VReg x = I.rs1;
        VReg t = NO_REG, xsign = NO_REG;
        emitSignedMagicQuotient(x, val, size, minter, seq, t, xsign);
        // x / d == t - xsign for d > 0, xsign - t for d < 0.
        const VReg qa = val > 0 ? t : xsign;
        const VReg qb = val > 0 ? xsign : t;
        const bool isDiv = I.op == Op::IDIV_RR;
        if (isDiv) {
            // The IDIV becomes the final subtract.
            I.op = Op::SUB_RR;
            I.rs1 = qa;
            I.rs2 = qb;
        } else {
            // x % d == x - (x / d) * d. The IMOD becomes the subtract.
            const VReg q = minter.mint(size, /*isSigned=*/true);
            pushSized(seq, Instr::sub_rr(q, qa, qb), size, true);
            I.op = Op::SUB_RR;
            I.rs1 = x;
            I.rs2 = emitMulConst(q, val, size, true, minter, seq);
        }
        I.imm = 0;
        I.setFlag(FLAG_SIGNED);
        CFG_DEBUG_PRINT("StrengthReduce", "  signed %d-bit %s %lld -> magic multiply (v%u)\n", size * 8,
                        isDiv ? "/" : "%", static_cast<long long>(val), I.rd.num());
        return true;
    };
    const bool divs = sweepConstDivisors(cfg, Op::IDIV_RR, constRes_, rewrite);
    const bool rems = sweepConstDivisors(cfg, Op::IMOD_RR, constRes_, rewrite);
    return divs || rems;
}

// The magic reciprocal of an unsigned divisor at W bits, U the W-bit unsigned type
// (Hacker's Delight 10-10, `magicu`, as LLVM's UnsignedDivisionByConstantInfo::get):
// q = mulhu(x, m) >> s, or when m needs W + 1 bits (`add`) q = (((x - t) >> 1) + t) >>
// (s - 1) with t = mulhu(x, m). d not 0 or 1. `leadingZeros` is how many of the dividend's
// top bits are known zero: a narrower dividend takes a smaller multiplier.
template <typename U> struct UnsignedMagic { U m; bool add; int s; };

template <typename U> static UnsignedMagic<U> unsignedMagic(U d, int leadingZeros) {
    constexpr int W = static_cast<int>(sizeof(U) * 8);
    const U two = U(1) << (W - 1);
    bool add = false;
    const U allOnes = U(U(~U(0)) >> leadingZeros);      // the largest dividend
    const U nc = U(allOnes - U(U(allOnes + 1) - d) % d);
    int p = W - 1;
    U q1 = two / nc, r1 = two - q1 * nc;
    U q2 = (two - 1) / d, r2 = (two - 1) - q2 * d;
    U delta = 0;
    do {
        ++p;
        if (r1 >= nc - r1) { q1 = 2 * q1 + 1; r1 = 2 * r1 - nc; }
        else { q1 = 2 * q1; r1 = 2 * r1; }
        if (r2 + 1 >= d - r2) {
            if (q2 >= two - 1) add = true;
            q2 = 2 * q2 + 1;
            r2 = 2 * r2 + 1 - d;
        } else {
            if (q2 >= two) add = true;
            q2 = 2 * q2;
            r2 = 2 * r2 + 1;
        }
        delta = d - 1 - r2;
    } while (p < 2 * W && (q1 < delta || (q1 == delta && r1 == 0)));
    return UnsignedMagic<U>{U(q2 + 1), add, p - W};
}

// How `x / d` is computed: the magic, and how many of d's trailing zero bits are shifted out
// of x first. An even d whose own magic needs the `add` fix-up is divided in two steps: x
// shifted right by d's trailing zeros, then the odd part's magic for a dividend that many
// bits narrower, which fits W bits (LLVM's UnsignedDivisionByConstantInfo::get, its even-
// divisor optimization; gcc's pre_shift in expmed.cc). x / 1000 at 64 bits is `shr 3`, a
// multiply and `shr 4`, where the fix-up form is a multiply, sub, shr, add and shr.
template <typename U> struct UnsignedDivide { UnsignedMagic<U> magic; int preShift; };

template <typename U> static UnsignedDivide<U> unsignedDivide(U d) {
    const UnsignedMagic<U> whole = unsignedMagic<U>(d, 0);
    if (!whole.add || (d & 1) != 0) return UnsignedDivide<U>{whole, 0};
    const int preShift = std::countr_zero(d);
    const UnsignedMagic<U> odd = unsignedMagic<U>(U(d >> preShift), preShift);
    if (odd.add)
        throw std::logic_error("unsignedDivide: the odd part of " + std::to_string(d) +
                               " still needs the add fix-up for a dividend narrowed by its trailing zeros");
    return UnsignedDivide<U>{odd, preShift};
}

// The `add` form's fix-up after t = mulhu(x, m), at `size`: (((x - t) >> 1) + t) >> (s - 1).
static VReg emitUnsignedAddFixup(VReg x, VReg t, int s, uint8_t size, VRegMinter& minter,
                                 std::vector<Instruction>& out) {
    const VReg dx = minter.mint(size, /*isSigned=*/false), half = minter.mint(size, /*isSigned=*/false),
               sum = minter.mint(size, /*isSigned=*/false);
    pushSized(out, Instr::sub_rr(dx, x, t), size, false);
    pushSized(out, Instr::shr_ri(half, dx, 1), size, false);
    pushSized(out, Instr::add_rr(sum, half, t), size, false);
    if (s <= 1) return sum;
    const VReg q = minter.mint(size, /*isSigned=*/false);
    pushSized(out, Instr::shr_ri(q, sum, static_cast<uint8_t>(s - 1)), size, false);
    return q;
}

// `x / d` unsigned at `size`. 32-bit: mulhu(x, m) is one 64-bit multiply of the
// zero-extended operands, whose product of two values below 2^32 is exact, and the
// post-shift folds into taking its high half; m from a register when it is 2^31 or more
// (an imm32 sign-extends). 64-bit: UMULH_RR, the one-operand mul's RDX.
static VReg emitUnsignedMagicQuotient(VReg x, uint64_t d, uint8_t size, VRegMinter& minter,
                                      std::vector<Instruction>& out) {
    if (size == 8) {
        const UnsignedDivide<uint64_t> dv = unsignedDivide<uint64_t>(d);
        const UnsignedMagic<uint64_t>& mg = dv.magic;
        VReg n = x;   // the dividend the magic multiplies: x, less d's trailing zeros
        if (dv.preShift != 0) {
            n = minter.mint(8, /*isSigned=*/false);
            pushSized(out, Instr::shr_ri(n, x, static_cast<uint8_t>(dv.preShift)), 8, false);
        }
        const VReg hi = minter.mint(8, /*isSigned=*/false);
        pushSized(out, Instr::umulh_rr(hi, n, emitConstReg(static_cast<int64_t>(mg.m), false, minter, out)), 8,
                  false);
        if (mg.add) return emitUnsignedAddFixup(x, hi, mg.s, 8, minter, out);   // no pre-shift with it
        if (mg.s == 0) return hi;
        const VReg q = minter.mint(8, /*isSigned=*/false);
        pushSized(out, Instr::shr_ri(q, hi, static_cast<uint8_t>(mg.s)), 8, false);
        return q;
    }
    const UnsignedDivide<uint32_t> dv = unsignedDivide<uint32_t>(static_cast<uint32_t>(d));
    const UnsignedMagic<uint32_t>& mg = dv.magic;
    const VReg x64 = minter.mint(8, /*isSigned=*/false);
    Instruction ext{Op::MOVX_RR};   // zero-extend: size is the SOURCE width
    ext.rd = x64;
    ext.rs1 = x;
    pushSized(out, ext, 4, false);
    VReg n = x64;   // as at 64 bits
    if (dv.preShift != 0) {
        n = minter.mint(8, /*isSigned=*/false);
        pushSized(out, Instr::shr_ri(n, x64, static_cast<uint8_t>(dv.preShift)), 8, false);
    }
    const VReg prod = minter.mint(8, /*isSigned=*/false);
    if (mg.m <= static_cast<uint32_t>(INT32_MAX))
        pushSized(out, Instr::imul_ri(prod, n, static_cast<int64_t>(mg.m)), 8, false);
    else
        pushSized(out, Instr::imul_rr(prod, n, emitConstReg(static_cast<int64_t>(mg.m), false, minter, out)), 8,
                  false);
    const VReg t = minter.mint(4, /*isSigned=*/false);
    pushSized(out, Instr::shr_ri(t, prod, static_cast<uint8_t>(32 + (mg.add ? 0 : mg.s))), 8, false);
    return mg.add ? emitUnsignedAddFixup(x, t, mg.s, 4, minter, out) : t;
}

bool StrengthReduction::reduceUnsignedMagicDivides(CFG& cfg) const {
    static const bool on = kUdivMagic.asBool();
    if (!on) return false;
    auto rewrite = [](Instruction& I, int64_t val, VRegMinter& minter, std::vector<Instruction>& seq) {
        const uint8_t size = I.size;
        if (size != 4 && size != 8) return false;
        const uint64_t d = size == 4 ? static_cast<uint64_t>(static_cast<uint32_t>(val)) : static_cast<uint64_t>(val);
        if (d < 2 || (d & (d - 1)) == 0) return false;   // x / 1, and the shifts' shape
        const VReg x = I.rs1;
        const VReg q = emitUnsignedMagicQuotient(x, d, size, minter, seq);
        const bool isDiv = I.op == Op::UDIV_RR;
        if (isDiv) {
            // The UDIV becomes a copy of the quotient.
            I.op = Op::MOV_RR;
            I.rs1 = q;
            I.rs2 = NO_REG;
        } else {
            // x % d == x - (x / d) * d. The UMOD becomes the subtract.
            I.op = Op::SUB_RR;
            I.rs1 = x;
            I.rs2 = emitMulConst(q, static_cast<int64_t>(d), size, false, minter, seq);
        }
        I.imm = 0;
        CFG_DEBUG_PRINT("StrengthReduce", "  unsigned %d-bit %s %llu -> magic multiply (v%u)\n", size * 8,
                        isDiv ? "/" : "%", static_cast<unsigned long long>(d), I.rd.num());
        return true;
    };
    const bool divs = sweepConstDivisors(cfg, Op::UDIV_RR, constRes_, rewrite);
    const bool rems = sweepConstDivisors(cfg, Op::UMOD_RR, constRes_, rewrite);
    return divs || rems;
}

// ---------------------------------------------------------------------------
// Constant multiply synthesis: the search, and the cost model that bounds it.
//
// SHAPE, after gcc's `synth_mult` (expmed.cc): rather than matching a hand-listed
// set of constants, search for the cheapest chain of shift / lea / add / sub
// steps computing `x * t`, and take it only if it beats the multiply. Written
// from the algorithm, not transcribed from gcc.
//
// THE COST MODEL, and why it is counted this way. Cost is in MACHINE
// INSTRUCTIONS, not algorithm steps, because the same identity costs differently
// depending on the shift: `v + (v << k)` is ONE `lea [v + v*2^k]` for k in 1..3
// (SIB scale tops out at 8) and TWO instructions otherwise. Counting steps would
// price `x*9` and `x*17` the same, and they are not the same.
//
// On x86-64 every step here is kAluLatency and 1 uop (shift, lea, add, sub),
// while `IMUL r32/r64` is latencyOf(Op::IMUL_RR) but only 1 uop at 1/cycle
// throughput. So a synthesized chain of length N trades N uops for that latency:
//
//     N = 1   strictly better    (1 cycle, 1 uop)
//     N = 2   better LATENCY, worse THROUGHPUT   (2 cycles, 2 uops)
//     N >= 3  measured a LOSS -- never take it
//
// kSynthMulBudget is therefore 2, which is also what gcc's model licenses on a
// modern x86 (`ix86_rtx_costs` prices SImode MULT around COSTS_N_INSNS(3), and
// synth_mult only accepts a cheaper synthesis). A budget of 2 admits any product
// of TWO factors drawn from {2^k, 3, 5, 9} -- so `x*10` becomes lea+shl and
// `x*45` becomes lea+lea, neither of which a `2^k +/- 1` rule can see.
//
// REGISTER PRESSURE IS PART OF THE COST, and leaving it out is what made the
// first version of this a net loss. The step kinds do not cost the same in
// registers:
//
//   Shl / LeaAdd    one input, one output -- exactly the IMUL's own footprint,
//                   so they are pressure-NEUTRAL and always safe
//   ShlAdd / ShlSub `cur` and `tmp` are both live at the add/sub, so they cost
//                   ONE MORE simultaneously-live value than the IMUL did
//
// That extra value is free where registers are free and costs a spill where they
// are not, which is exactly the split the bench showed when the pressure term was
// MISSING: hmap_mixed (peak 10 live GPRs, well inside 16) won 1.12%, while
// callpress (peak 34 live, massively oversubscribed) REGRESSED 0.76% and
// callpress_norec 1.99% -- callpress's hot loop grew 69 -> 75 instructions and
// 18 -> 19 stack refs from the added temps alone.
//
// So the budget is PRESSURE-DEPENDENT, which needs no new step-level logic: a
// budget of 1 admits precisely the two pressure-neutral kinds, and only a budget
// of 2 can reach the kinds that add a live value. With that term in, callpress
// compiles IDENTICALLY with the transform on and off (69 instrs / 18 stack, both
// arms) and the bench is hmap_mixed -1.59% with NO regressions anywhere -- which
// is why this is default ON.
// NOT `latencyOf(Op::IMUL_RR) - 1`, and do not "consolidate" it into that. When the
// table's IMUL latency was 4 that expression yielded 3 -- a budget the bench measured
// as a LOSS, because at N = 3 the binding cost is uop throughput and the extra
// simultaneously-live value, not latency. This is a MEASURED constant that a latency
// happens to bound from above, which is a different thing from a latency.
static const int kSynthMulBudget = 2;

// Above this many simultaneously-live values in a block, spend no extra
// registers there. Sized against the 16 GPRs minus the handful the ABI and the
// frame keep spoken for, so it marks "the allocator is already rationing".
static const size_t kSynthMulPressureCap = x64::NUM_GPRS - 4;

// The synthesis budget at `block`: pressure, as the count of values live across it. A
// block-level figure is deliberately coarse: it is a go/no-go on spending one register,
// not an allocation decision, and the allocator has the real numbers later.
int synthMulBudgetAt(const CFGBlock& block) {
    const size_t pressure = std::max(block.liveIn.count(), block.liveOut.count());
    return (pressure >= kSynthMulPressureCap) ? 1 : kSynthMulBudget;
}

int StrengthReduction::budgetAt(const CFGBlock& block) const {
    if (block.id >= budgetOf_.size())
        throw std::logic_error("StrengthReduction: block " + blockId(&block) +
                               " is past the run's blocks: the pass adds none");
    int& b = budgetOf_[block.id];
    if (b < 0) b = synthMulBudgetAt(block);
    return b;
}

bool synthConstMultiply(uint64_t t, int budget, std::vector<SynthMulStep>& out) {
    if (budget < 0) return false;
    if (t == 1) { out.clear(); return true; }      // x itself; no steps
    if (t == 0) return false;                      // handled by const folding
    if (budget == 0) return false;

    // Even: peel the trailing zeros into ONE shift and synthesize the odd part.
    // `x * 40` is `x * 5` then `<< 3`.
    if ((t & 1) == 0) {
        int k = 0;
        uint64_t odd = t;
        while ((odd & 1) == 0) { odd >>= 1; ++k; }
        std::vector<SynthMulStep> sub;
        if (!synthConstMultiply(odd, budget - 1, sub)) return false;
        out = sub;
        out.push_back({SynthMulStep::Shl, k});
        return true;
    }

    // Odd. Two families, tried cheapest-first so the returned chain is minimal
    // for this budget:
    //
    //   t = 2^k + 1   ->  v + (v << k)      lea when k <= 3, else shl+add
    //   t = 2^k - 1   ->  (v << k) - v      always shl+sub
    //
    // and then FACTORING through the one-instruction lea multipliers, which is
    // what lets a budget of 2 reach `x*45 = (x*9)*5`.
    std::vector<SynthMulStep> best;
    int bestCost = budget + 1;

    auto consider = [&](const std::vector<SynthMulStep>& cand, int cost) {
        if (cost < bestCost) { bestCost = cost; best = cand; }
    };

    if (isPowerOf2(static_cast<int64_t>(t - 1))) {
        const int k = log2Int(static_cast<int64_t>(t - 1));
        if (k >= 1) {
            const bool lea = (k <= 3);
            const int cost = lea ? 1 : 2;
            if (cost <= budget) {
                std::vector<SynthMulStep> c;
                c.push_back({lea ? SynthMulStep::LeaAdd : SynthMulStep::ShlAdd, k});
                consider(c, cost);
            }
        }
    }
    if (isPowerOf2(static_cast<int64_t>(t + 1))) {
        const int k = log2Int(static_cast<int64_t>(t + 1));
        if (k >= 1 && 2 <= budget) {
            std::vector<SynthMulStep> c;
            c.push_back({SynthMulStep::ShlSub, k});
            consider(c, 2);
        }
    }
    // Factor through 3 / 5 / 9 -- the multipliers a single lea can apply.
    const int leaFactors[3] = {3, 5, 9};
    for (int fi = 0; fi < 3; ++fi) {
        const uint64_t f = static_cast<uint64_t>(leaFactors[fi]);
        if (t % f != 0 || t == f) continue;
        std::vector<SynthMulStep> sub;
        if (!synthConstMultiply(t / f, budget - 1, sub)) continue;
        // `sub` may itself be multi-step, and a step is not one instruction:
        // price it by what it will actually emit.
        int subCost = 0;
        for (const SynthMulStep& s : sub)
            subCost += (s.kind == SynthMulStep::ShlAdd || s.kind == SynthMulStep::ShlSub) ? 2 : 1;
        if (subCost + 1 > budget) continue;        // +1 for this lea
        std::vector<SynthMulStep> c = sub;
        c.push_back({SynthMulStep::LeaAdd, (f == 3) ? 1 : (f == 5) ? 2 : 3});
        consider(c, subCost + 1);
    }

    if (bestCost > budget) return false;
    out = best;
    return true;
}

// Rewrite constant multiplies into synthesized chains, per the model above.
//
// Its own sweep because it INSERTS. Single-def by construction: every step
// writes a FRESH temp and only the LAST step reuses the multiply's own rd, so
// the multiply's destination -- and every downstream use of it -- is untouched.
// Writing a step back into a name that already has a definition is the strict-SSA
// multi-def bug this pass shipped once before; see the long note in
// reduceSignedPow2Divides for what it costs (a LICM hoist veto pre-SSA, spurious
// spills post-SSA).
//
// Signedness is INHERITED from the multiply rather than assumed: the interpreter
// re-canonicalizes a sub-8-byte result after every op, sign-extending only when
// FLAG_SIGNED is set and zero-masking otherwise, so forcing the flag here would
// make an unsigned multiply come back sign-extended in the interpreter while the
// JIT stayed correct -- exactly the silent interpreter-only divergence the flag
// exists to prevent.
bool StrengthReduction::reduceSynthMultiplies(CFG& cfg) const {
    // DEFAULT OFF. The identity is right and the transform does what it says --
    // with it on, the hmap ladder's D2 rung collapses from -2.44% to NOISE,
    // which is exactly "the compiler now does what the rung did". But it is NET
    // NEUTRAL on that kernel (gcc gap 11.02% with, 10.97/11.15% without),
    // because it fires on every eligible multiply including ones that are not
    // latency-bound, and each costs +3 instructions where the IMUL cost 1.
    //
    // gcc does not do this unconditionally either: `synth_mult` is a DP search
    // over shift/add/sub sequences, priced against the target's multiply cost,
    // and on a modern x86 (IMUL r32: 3-cycle latency but 1/cycle throughput) it
    // frequently keeps the multiply. The missing piece here is therefore the
    // COST MODEL, not the identity -- the sibling 3/5/9 LEA rule above earns its
    // keep by pointing at the LOOP-CARRIED edge specifically, and this needs the
    // same per-site test before it can be turned on.
    static const bool enabled = kSynthMul.asBool();
    if (!enabled) return false;
    Function* fn = cfg.function;
    if (!fn) return false;
    bool modified = false;

    // ONE minter for the sweep -- see reduceSignedPow2Modulos above.
    VRegMinter minter(cfg);

    for (auto& block : cfg.blocks) {
        if (!block->reachable || !block->irBlock) continue;
        auto& ins = block->irBlock->instructions;

        const int budget = budgetAt(*block);

        for (size_t i = 0; i < ins.size(); ++i) {
            // The live operand is whichever side is NOT the constant. IMUL_RR
            // is commutative and either slot may hold the MOV_RI, which is the
            // operand-direction bug tryReduceMultiplyRR documents.
            int64_t val = 0;
            VReg x = NO_REG;
            if (ins[i].op == Op::IMUL_RI) {
                val = ins[i].imm;
                x = ins[i].rs1;
            } else if (ins[i].op == Op::IMUL_RR) {
                if (constRes_.resolve(*block, i, ins[i].rs1, val, 0))      x = ins[i].rs2;
                else if (constRes_.resolve(*block, i, ins[i].rs2, val, 0)) x = ins[i].rs1;
                else continue;
            } else {
                continue;
            }
            if (x == NO_REG || ins[i].rd == NO_REG) continue;

            // Same width restriction as the LEA rule: escalating a narrow
            // multiply would drop the truncation the narrow op implies.
            const uint8_t size = ins[i].size ? ins[i].size : 8;
            if (size != 4 && size != 8) continue;

            // Negative and non-positive multipliers are left to the in-place
            // rules (x * -1 -> NEG). The search works on the magnitude only.
            if (val <= 0) continue;

            std::vector<SynthMulStep> chain;
            if (!synthConstMultiply(static_cast<uint64_t>(val), budget, chain))
                continue;
            if (chain.empty()) continue;                  // x * 1

            // Never turn a cheaper in-place rewrite into a dearer chain. A
            // single SHL (powers of two) or a single LEA (3/5/9) is already
            // emitted above; a one-step chain here is exactly those, so it is
            // only worth taking when the in-place rules did NOT fire -- which
            // they always do for those constants. Recomputing the emitted cost
            // rather than trusting the search keeps the two in step.
            int emitted = 0;
            for (const SynthMulStep& s : chain)
                emitted += (s.kind == SynthMulStep::ShlAdd ||
                            s.kind == SynthMulStep::ShlSub) ? 2 : 1;
            if (emitted > budget) continue;

            const bool sgn = ins[i].hasFlag(FLAG_SIGNED);

            // Each step's temp is a new value at the multiply's own width and
            // signedness. The minter is also what keeps it ABOVE the physreg
            // boundary -- a bare `frameMaxValueId + 1` can still land below
            // `x64::kFirstVirtualReg` this early in the pipeline and hand back a
            // PHYSICAL register.
            auto mint = [&]() -> VReg { return minter.mint(size, sgn); };

            // Emit the chain ahead of the multiply, threading a running value.
            // Every step writes a fresh temp; only the FINAL step reuses the
            // multiply's own rd, so downstream uses need no rewiring.
            std::vector<Instruction> pre;
            VReg cur = x;
            const VReg rd = ins[i].rd;
            for (size_t si = 0; si < chain.size(); ++si) {
                const SynthMulStep& s = chain[si];
                const bool last = (si + 1 == chain.size());
                // SHL_RI / LEA_R / ADD_RR / SUB_RR are all THREE-address in the
                // IR (`rd = rs1 op rs2`); emit_prepare inserts the `mov rd, rs1`
                // for the 2-address machine form when rd != rs1.
                switch (s.kind) {
                    case SynthMulStep::Shl: {
                        VReg d = last ? rd : mint();
                        pushSized(pre, Instr::shl_ri(d, cur, static_cast<uint8_t>(s.k)), size, sgn);
                        cur = d;
                        break;
                    }
                    case SynthMulStep::LeaAdd: {
                        // v + (v << k) as one `lea [v + v*2^k]`; the SIB scale
                        // is 2^k and tops out at 8, which is why k <= 3 here.
                        VReg d = last ? rd : mint();
                        pushSized(pre, Instr::lea_r_indexed(d, cur, cur, static_cast<int8_t>(1 << s.k), 0),
                                  size, false);
                        cur = d;
                        break;
                    }
                    case SynthMulStep::ShlAdd:
                    case SynthMulStep::ShlSub: {
                        VReg t = mint();
                        pushSized(pre, Instr::shl_ri(t, cur, static_cast<uint8_t>(s.k)), size, sgn);
                        VReg d = last ? rd : mint();
                        // Operand order matters for the subtract:
                        // `(v << k) - v`, never the reverse.
                        pushSized(pre, (s.kind == SynthMulStep::ShlAdd) ? Instr::add_rr(d, cur, t)
                                                                         : Instr::sub_rr(d, t, cur),
                                  size, sgn);
                        cur = d;
                        break;
                    }
                }
            }

            // Replace the multiply with the chain. The final step already
            // defines rd, so the IMUL itself is dropped.
            ins.erase(ins.begin() + static_cast<long>(i));
            ins.insert(ins.begin() + static_cast<long>(i), pre.begin(), pre.end());
            i += pre.size() - 1;
            constRes_.build(cfg);   // its entries point into the vector just edited
            modified = true;
            CFG_DEBUG_PRINT("StrengthReduce",
                "  *%lld -> %zu-step chain, %d insn(s)  (rd=v%u, %d-bit, %s)\n",
                (long long)val, chain.size(), emitted,
                rd.num(), (int)size * 8, sgn ? "signed" : "unsigned");
        }
    }
    return modified;
}

bool StrengthReduction::tryReduceDivide(Instruction& instr, CFGBlock& block, size_t instrIdx, bool isUnsigned) const {
    // IDIV_RR/UDIV_RR is 3-address: `rd = rs1 / rs2`. The divisor (rs2) is
    // what we test for a constant power-of-2; the dividend (rs1) is the live
    // operand the shift must read from. The previous version checked rs1
    // (which is the DIVIDEND, not the divisor) and on rewrite wiped rs1 to
    // NO_REG — both wrong. We additionally guard against `divisor == 1`
    // (shift by 0) and the trivial `divisor` being `rs1` (i.e. `rs1 / rs1`),
    // but practically those are screened by the `val > 0 && isPowerOf2(val)`
    // check and the requirement that the constant came from a MOV_RI def.
    // Signed division is still skipped: `x >> n` for negative `x` rounds
    // toward minus-infinity while `x / 2^n` rounds toward zero.
    if (!isUnsigned) return false;
    int64_t val = 0;
    if (!constRes_.resolve(block, instrIdx, instr.rs2, val, 0)) return false;
    if (!(val > 0 && isPowerOf2(val))) return false;
    instr.op = Op::SHR_RI;     // Logical right shift for unsigned
    // rs1 (the dividend) stays put — it's the value being shifted.
    instr.rs2 = NO_REG;
    instr.imm = log2Int(val);
    return true;
}

bool StrengthReduction::tryReduceModulo(Instruction& instr, CFGBlock& block, size_t instrIdx, bool isUnsigned) const {
    // IMOD_RR/UMOD_RR is 3-address: `rd = rs1 % rs2`. The divisor (rs2) is
    // the constant we look for; the dividend (rs1) is the live operand for
    // the rewritten AND. Same operand-direction bug as tryReduceDivide.
    // x % 2^n = x & (2^n - 1) — only safe for unsigned.
    if (!isUnsigned) return false;
    int64_t val = 0;
    if (!constRes_.resolve(block, instrIdx, instr.rs2, val, 0)) return false;
    if (!(val > 0 && isPowerOf2(val))) return false;
    instr.op = Op::AND_RI;
    // rs1 (the dividend) stays put — it's the value being masked.
    instr.rs2 = NO_REG;
    instr.imm = val - 1;
    return true;
}

// ---------------------------------------------------------------------------
// Constant-multiply chain fold: `(x * c1) * c2` -> `x * (c1 * c2)`.
//
// LLVM InstCombine's SimplifyAssociativeOrCommutative rule ("(A op B) op C ==> A op
// (B op C) if B op C simplifies"), with NO one-use requirement there either: the
// rewrite adds no instruction, it only makes the outer multiply read further up. That
// is what pays after an unroll. tre_horner's `m *= 5` unrolled eight times is a chain
// m1 = m0*5, m2 = m1*5, ..., each also read by its copy's `3*m_k`; with every copy
// reading m0 instead, one multiply per eight steps is loop-carried rather than eight.
// clang's loop is that shape and runs in 0.55x gcc's time.
//
// LATENCY-GATED, which LLVM's rule is not, because here the multiplies are already
// LOWERED when it runs (this pass is what lowers them) and a fold that does not
// shorten anything is undone: `m2 = m0*25` lowers to `lea t,[m0*5] ; lea m2,[t*5]`,
// CSE merges `t` with `m1`, and the chain is back -- in a fixpoint, forever. So a
// multiply is moved onto an ancestor only when the dependence depth from the chain's
// root strictly drops, measured with the one latency model and priced by the
// lowering this pass will actually apply. A CSE that merges equal values never
// lengthens a path, so it cannot undo a rewrite that shortened one.
//
// BLOCK-LOCAL, so it is sound before SSA construction as well as after: every link
// is a unique def in this block, and the value the rewrite reads instead must not be
// redefined between where the chain read it and the multiply.

// What a constant multiply's lowering costs on its dependence path: the rules in
// reduceConstMultiply, then the synthesis sweep, in the order the pass applies them.
static int constMultiplyDepth(int64_t k, uint8_t size, int budget) {
    if (k == 1 && size == 8) return 0;                       // a copy
    if (k == -1) return latencyOf(Op::NEG_R);
    if (k > 0 && isPowerOf2(k)) return latencyOf(Op::SHL_RI);
    if (k == 3 || k == 5 || k == 9) return latencyOf(Op::LEA_R);
    static const bool synth = kSynthMul.asBool();
    std::vector<SynthMulStep> chain;
    if (synth && k > 0 && synthConstMultiply(static_cast<uint64_t>(k), budget, chain) &&
        !chain.empty()) {
        int emitted = 0, depth = 0;
        for (const SynthMulStep& s : chain) {
            switch (s.kind) {
                case SynthMulStep::Shl:    emitted += 1; depth += latencyOf(Op::SHL_RI); break;
                case SynthMulStep::LeaAdd: emitted += 1; depth += latencyOf(Op::LEA_R); break;
                case SynthMulStep::ShlAdd:
                    emitted += 2; depth += latencyOf(Op::SHL_RI) + latencyOf(Op::ADD_RR); break;
                case SynthMulStep::ShlSub:
                    emitted += 2; depth += latencyOf(Op::SHL_RI) + latencyOf(Op::SUB_RR); break;
                default:
                    throw std::logic_error("constMultiplyDepth: unknown SynthMulStep kind");
            }
        }
        if (emitted <= budget) return depth;
    }
    return latencyOf(Op::IMUL_RI);
}

// `in` as `rd = src * c` at width `size`, if it is a constant multiply in any of the
// shapes this pass lowers one to.
struct ConstMulView { VReg src = NO_REG; int64_t c = 0; uint8_t size = 0; };
static bool constMulView(const Instruction& in, const CFGBlock& block, size_t idx,
                         const ConstOperandResolver& res, ConstMulView& out) {
    const uint8_t size = in.size ? in.size : 8;
    if (size != 4 && size != 8) return false;
    out.size = size;
    switch (in.op) {
        case Op::IMUL_RI:
            out.src = in.rs1; out.c = in.imm; break;
        case Op::SHL_RI:
            if (in.imm < 0 || in.imm >= size * 8) return false;
            out.src = in.rs1; out.c = static_cast<int64_t>(uint64_t(1) << in.imm); break;
        case Op::IMUL_RR: {
            int64_t v = 0;
            if (res.resolve(block, idx, in.rs1, v, 0))      { out.src = in.rs2; out.c = v; }
            else if (res.resolve(block, idx, in.rs2, v, 0)) { out.src = in.rs1; out.c = v; }
            else return false;
            break;
        }
        case Op::LEA_R: {
            const MemOperand mo = memOperand(in);
            const RegAddr* ra = std::get_if<RegAddr>(&mo);
            if (!ra || ra->seg != 0 || ra->disp != 0 || ra->index == NO_REG) return false;
            if (ra->base == ra->index)    { out.src = ra->index; out.c = ra->scale + 1; }
            else if (ra->base == NO_REG)  { out.src = ra->index; out.c = ra->scale; }
            else return false;
            break;
        }
        default:
            return false;
    }
    return out.src != NO_REG && out.src.num() >= x64::kFirstVirtualReg;
}

// The product at `size`, as the sign-extended immediate an IMUL_RI of that width holds.
static int64_t wrapProduct(int64_t a, int64_t b, uint8_t size) {
    const uint64_t p = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    return size == 4 ? static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(p)))
                     : static_cast<int64_t>(p);
}

bool StrengthReduction::foldConstMultiplyChains(CFG& cfg) const {
    static const bool enabled = kFoldMulChain.asBool();
    if (!enabled) return false;
    bool modified = false;
    for (auto& block : cfg.blocks) {
        if (!block->reachable || !block->irBlock) continue;
        InstrVec& ins = block->irBlock->instructions;
        const int budget = budgetAt(*block);
        for (size_t i = 0; i < ins.size(); ++i) {
            ConstMulView head;
            if (!constMulView(ins[i], *block, i, constRes_, head)) continue;

            // A program point: an instruction index in a block.
            struct At { const CFGBlock* block; size_t idx; };
            // The def of `v` that the read at `from` sees, or nothing. Before SSA only a
            // unique def above the read in this same block qualifies; in strict SSA any
            // unique def does, as long as it dominates the read, and every def does.
            auto defSeen = [&](VReg v, At from, At& def) -> bool {
                auto it = constRes_.fnDef.find(v);
                if (it == constRes_.fnDef.end()) return false;
                const CFGBlock* db = it->second.block;
                if (!db || !db->irBlock) return false;
                def = {db, static_cast<size_t>(it->second.instr - db->irBlock->instructions.data())};
                if (db == from.block) return def.idx < from.idx;
                return strictSsa_ && ConstOperandResolver::dominates(db, from.block);
            };
            auto instrAt = [](At a) -> const Instruction& { return a.block->irBlock->instructions[a.idx]; };
            // Link k is `v_k = src * c`, defined at `at`. Its source is followed through
            // value copies, so `src` is the furthest name holding that value and `read` is
            // where the chain reads it. Priced at what the multiply LOWERS to, not at its
            // current opcode: before lowering every link is still an IMUL.
            struct Link { At at; ConstMulView v; At read; int lat; };
            auto makeLink = [&](At at, ConstMulView v) -> Link {
                At read = at, d{};
                while (defSeen(v.src, read, d)) {
                    const VReg s = InstrAccess::valueCopySource(*cfg.function, instrAt(d));
                    if (s == NO_REG) break;
                    v.src = s;
                    read = d;
                }
                return {at, v, read, constMultiplyDepth(v.c, v.size, budgetAt(*at.block))};
            };
            std::vector<Link> links;
            links.push_back(makeLink({block.get(), i}, head));
            for (;;) {
                const Link& last = links.back();
                At d{};
                if (!defSeen(last.v.src, last.read, d)) {
                    if (cfgDebugActive()) {
                        auto it = constRes_.fnDef.find(last.v.src);
                        CFG_DEBUG_PRINT("StrengthReduce", "  %s @%s:%zu  mul-chain stops at v%d: %s\n",
                            cfg.function->name.c_str(), blockId(block.get()).c_str(), i,
                            (int)last.v.src.num(),
                            it ==constRes_.fnDef.end() ? "no unique def"
                            : it->second.block != last.read.block
                                ? (strictSsa_ ? "def does not dominate" : "defined in another block (pre-SSA)")
                                : "defined below the read");
                    }
                    break;
                }
                ConstMulView up;
                if (!constMulView(instrAt(d), *d.block, d.idx, constRes_, up) || up.size != head.size) {
                    CFG_DEBUG_PRINT("StrengthReduce", "  %s @%s:%zu  mul-chain stops at v%d: def %s is not a same-width constant multiply\n",
                        cfg.function->name.c_str(), blockId(block.get()).c_str(), i,
                        (int)last.v.src.num(), renderInstr(instrAt(d)).c_str());
                    break;
                }
                links.push_back(makeLink(d, up));
            }
            if (links.size() < 2) continue;

            // depth[k] = depth of link k's result from the root, the last link's source.
            const size_t n = links.size();
            std::vector<int> depth(n + 1, 0);
            for (size_t k = n; k-- > 0;) depth[k] = depth[k + 1] + links[k].lat;

            // Candidate j: read link j's source times c_0 * ... * c_j.
            int bestDepth = depth[0];
            size_t bestJ = 0;
            int64_t bestK = 0, prod = 1;
            for (size_t j = 0; j < n; ++j) {
                prod = wrapProduct(prod, links[j].v.c, head.size);
                if (j == 0) continue;
                if (head.size == 8 && prod != static_cast<int64_t>(static_cast<int32_t>(prod)))
                    continue;                           // IMUL_RI holds a 32-bit immediate
                // The value read instead must be the one the chain read: no def of it
                // between where link j reads it and the multiply. Strict SSA has one def
                // per name, so only the block-local pre-SSA walk can see one.
                if (!strictSsa_) {
                    const VReg src = links[j].v.src;
                    bool redefined = false;
                    for (size_t q = links[j].read.idx + 1; q < i && !redefined; ++q)
                        redefined = (InstrAccess::getDef(ins[q]) == src);
                    if (redefined) continue;
                }
                const int cand = depth[j + 1] + constMultiplyDepth(prod, head.size, budget);
                if (cand < bestDepth) { bestDepth = cand; bestJ = j; bestK = prod; }
            }
            if (cfgDebugActive()) {
                std::string chainStr;
                for (const Link& l : links)
                    chainStr += " [" + blockId(l.at.block) + ":" + std::to_string(l.at.idx) +
                                ": v" + std::to_string(l.v.src.num()) +
                                "*" + std::to_string(l.v.c) + " lat " + std::to_string(l.lat) + "]";
                CFG_DEBUG_PRINT("StrengthReduce", "  %s @%s:%zu  mul-chain%s  depth %d, best %d (j=%zu)\n",
                                cfg.function->name.c_str(), blockId(block.get()).c_str(), i,
                                chainStr.c_str(), depth[0], bestDepth, bestJ);
            }
            if (bestJ == 0) continue;
            // The lowering may write flags where the original did not (a LEA writes none).
            if (!flagsDeadAfter(*block, i, *cfg.function)) continue;

            Instruction& I = ins[i];
            std::string before;
            if (cfgDebugActive()) before = renderInstr(I);
            if (hasMemOperand(I.op)) dropMemOperand(I);
            I.op  = Op::IMUL_RI;
            I.rs1 = links[bestJ].v.src;
            I.rs2 = NO_REG;
            I.imm = bestK;
            I.size = head.size;
            CFG_DEBUG_PRINT("StrengthReduce", "  %s @%s:%zu  fold-mul-chain  %s  ->  %s"
                            "   [depth %d -> %d over %zu links]\n",
                            cfg.function->name.c_str(), blockId(block.get()).c_str(), i,
                            before.c_str(), renderInstr(I).c_str(),
                            depth[0], bestDepth, bestJ + 1);
            modified = true;
        }
    }
    return modified;
}

