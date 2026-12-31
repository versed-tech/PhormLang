#include <transphorm/cfg/transforms/const_prop.h>

#include <inphorm/ir_ops.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>   // Flag: fold-fp-div-pow2 is declared here
#include <platphorm/flat_map.h>

#include <transphorm/interp_flags.h>   // setCmpFlags / evalCond: the ONE compare semantics
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/mul_wide.h>   // mulWide64: the SMULH_RR / UMULH_RR fold
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>
#include <transphorm/sse_round.h>   // sseRound: the interpreter's own rounding

#include <transphorm/cfg/analyses/const_operand.h>
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/reaching_defs.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/vreg_minter.h>   // the evaluated FP constant's GPR

#include <cmath>
#include <cstddef>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>


namespace {
// RR → RI rewrite: when one operand of a binary RR op is a known constant,
// many x86-64 ops have an immediate-operand form that needs neither a
// physreg for the constant nor (for shifts/rotates) the implicit RCX
// dependency. ROL_RR rd, rs1, vCount → ROL_RI rd, rs1, imm removes the
// reason the JIT emits `mov rcx, <count>; rol rd, cl; mov rcx, [spill]`
// — the SHA-1 hot path (`_rotl(a, 5)`) had `5` as a constant vreg after
// auto-inline, but with no fold here the rotate stayed RR and forced the
// implicit RCX clobber that drove the regalloc fix on top of this commit.
// Returns OpRegistry::NOP if the original op has no RI form.
// The `imm` argument is the constant that would land in `instr.imm` after
// the rewrite (rs2's value on the non-commutative path, rs0's on the
// commutative one). Some opcodes are unconditionally safe; SHL / IMUL gate
// on the immediate to dodge the address-mode hazard described below.
inline Op rrToRI(Op op, int64_t imm) {
    switch (op) {
        case Op::ADD_RR:  return Op::ADD_RI;
        case Op::SUB_RR:  return Op::SUB_RI;
        case Op::AND_RR:  return Op::AND_RI;
        case Op::OR_RR:   return Op::OR_RI;
        case Op::XOR_RR:  return Op::XOR_RI;
        case Op::ROL_RR:  return Op::ROL_RI;
        case Op::ROR_RR:  return Op::ROR_RI;
        // SHR_RI / SAR_RI aren't SIB-foldable shapes (right-shifts don't
        // multiply an index) — amMatchAddr only matches SHL_RI / IMUL_RI as
        // scaled-index expressions, so the right-shift forms are
        // unconditionally safe to fold.
        case Op::SHR_RR:  return Op::SHR_RI;
        case Op::SAR_RR:  return Op::SAR_RI;
        // SHL_RI with imm ∈ [0, 3] is the x86 SIB scale-exponent shape, and
        // amMatchAddr / amMatchIndex (ssa_pipeline.cpp:1145-1148) recurses
        // through the RI's source vreg looking for a constant reaching def.
        // Pre-SSA loop counters have a `MOV_RI 0` initial-iteration def that
        // the matcher folds into disp=0, replacing `[base + i*scale]` with
        // `[base + disp]` — the buffer-find miscompile that motivated this
        // helper's original skip. imm > 3 is outside the SIB-scale range so
        // amMatchAddr bails to a leaf and no fold happens. The 0..3 range
        // stays RR (the address-mode IRGen path emits SHL_RI directly when
        // the rewrite would be sound, so anything reaching ConstProp in RR
        // form with imm ≤ 3 is exactly the dangerous case). Negative shift
        // counts are UB; leave them RR.
        case Op::SHL_RR:  return (imm > 3) ? Op::SHL_RI : OpRegistry::NOP;
        // IMUL_RI with imm ∈ {1, 2, 4, 8} is the SIB scale-factor shape
        // (amMatchAddr line 1151) — same hazard as SHL_RI for the matching
        // scale set. Any other constant multiplier is non-SIB and folds
        // safely.
        case Op::IMUL_RR:
            if (imm == 1 || imm == 2 || imm == 4 || imm == 8) return OpRegistry::NOP;
            return Op::IMUL_RI;
        default:          return OpRegistry::NOP;
    }
}

// Mirror of Interpreter::canonicalizeNarrowValue() — the folded constant
// must carry the same sub-word truncation/sign-extension that the runtime
// op would have applied via instr.size + FLAG_SIGNED. Without this, a fold
// of e.g. `SUB_RR/4u 0, 1` lands -1 (sign-extended int64) into the MOV_RI's
// imm; the runtime MOV_RI is not sized-aware, so subsequent uses see
// 0xFFFFFFFFFFFFFFFF instead of the expected 0xFFFFFFFF that a real u32
// subtract would have produced. Manifested as the u32 overflow tests
// regressing once the 3-address irgen change (a single rd-def) unblocked
// ConstProp on these arithmetic sequences.
inline int64_t applySizedTruncToValue(int64_t v, const Instruction& instr) {
    return narrowToWidth(v, instr.size, (instr.flags & FLAG_SIGNED) != 0);
}
} // namespace

// ---- scalar floating-point evaluation -----------------------------------------
//
// A scalar SSE op whose inputs are known constants computes a constant, as LLVM's
// ConstantFoldBinaryInstruction folds through APFloat. Evaluated here in the host's own
// binary64 / binary32 arithmetic, which is the target's: IEEE 754 at round-to-nearest-even,
// no flush to zero, one rounding per op, and division by zero giving the IEEE infinity, as
// the interpreter's DIVSD arm and the hardware give it with exceptions masked.
//
// A NaN never folds, in or out: x86 propagates and creates NaN payloads in its own way
// (the default NaN is negative), and a host-computed NaN need not match it bit for bit.
// Those few constant expressions stay runtime ops.

// What the op computes. `in` / `out` are the precisions: 'd' double, 's' float, 'i' a
// 64-bit integer (a GPR), 'w' the low 32 bits of a GPR read as a signed int32, 'u' an int32
// result written zero-extended (a 32-bit GPR write), 'b' raw bits (the and / or / xor of
// a sign mask, exact on every value, a NaN included).
enum class FpEval : uint8_t { None, Add, Sub, Mul, Div, Convert, TruncToInt, Sqrt, Round, Fma, And, Or, Xor };

struct FpEvalShape {
    FpEval kind;
    char in;
    char out;
    VReg a;            // first input
    VReg b;            // second input, NO_REG for one-input ops
    VReg c = NO_REG;   // an fma's addend
    int64_t imm = 0;   // a round's imm8 (sseRound)
};

// The ops the evaluator knows, with the operand each input comes from. The legacy SSE forms
// read rs1 (and rs2); the 3-operand VEX scalar forms read rs1 and rs2 too, while the VEX
// converts take their input from rs2 -- rs1 there only supplies
// the upper lanes, which a scalar value does not carry.
static FpEvalShape fpEvalShape(const Instruction& in) {
    switch (in.op) {
        case Op::ADDSD_RR:  case Op::VADDSD_RRR: return {FpEval::Add, 'd', 'd', in.rs1, in.rs2};
        case Op::SUBSD_RR:  case Op::VSUBSD_RRR: return {FpEval::Sub, 'd', 'd', in.rs1, in.rs2};
        case Op::MULSD_RR:  case Op::VMULSD_RRR: return {FpEval::Mul, 'd', 'd', in.rs1, in.rs2};
        case Op::DIVSD_RR:  case Op::VDIVSD_RRR: return {FpEval::Div, 'd', 'd', in.rs1, in.rs2};
        case Op::ADDSS_RR:  case Op::VADDSS_RRR: return {FpEval::Add, 's', 's', in.rs1, in.rs2};
        case Op::SUBSS_RR:  case Op::VSUBSS_RRR: return {FpEval::Sub, 's', 's', in.rs1, in.rs2};
        case Op::MULSS_RR:  case Op::VMULSS_RRR: return {FpEval::Mul, 's', 's', in.rs1, in.rs2};
        case Op::DIVSS_RR:  case Op::VDIVSS_RRR: return {FpEval::Div, 's', 's', in.rs1, in.rs2};
        case Op::CVTSI2SD_RR:      return {FpEval::Convert, 'i', 'd', in.rs1, NO_REG};
        case Op::CVTSI2SS_RR:      return {FpEval::Convert, 'i', 's', in.rs1, NO_REG};
        case Op::VCVTSI2SD_RR:     return {FpEval::Convert, 'i', 'd', in.rs2, NO_REG};
        case Op::VCVTSI2SS_RR:     return {FpEval::Convert, 'i', 's', in.rs2, NO_REG};
        case Op::CVTSI2SD_R32_RR:  return {FpEval::Convert, 'w', 'd', in.rs1, NO_REG};
        case Op::CVTSI2SS_R32_RR:  return {FpEval::Convert, 'w', 's', in.rs1, NO_REG};
        case Op::VCVTSI2SD_R32_RR: return {FpEval::Convert, 'w', 'd', in.rs2, NO_REG};
        case Op::VCVTSI2SS_R32_RR: return {FpEval::Convert, 'w', 's', in.rs2, NO_REG};
        case Op::CVTSD2SS_RR:      return {FpEval::Convert, 'd', 's', in.rs1, NO_REG};
        case Op::CVTSS2SD_RR:      return {FpEval::Convert, 's', 'd', in.rs1, NO_REG};
        case Op::VCVTSD2SS_RR:     return {FpEval::Convert, 'd', 's', in.rs2, NO_REG};
        case Op::VCVTSS2SD_RR:     return {FpEval::Convert, 's', 'd', in.rs2, NO_REG};
        case Op::CVTTSD2SI_RR: case Op::VCVTTSD2SI_RR:
            return {FpEval::TruncToInt, 'd', 'i', in.rs1, NO_REG};
        case Op::CVTTSS2SI_RR: case Op::VCVTTSS2SI_RR:
            return {FpEval::TruncToInt, 's', 'i', in.rs1, NO_REG};
        case Op::CVTTSD2SI_R32_RR: case Op::VCVTTSD2SI_R32_RR:
            return {FpEval::TruncToInt, 'd', 'u', in.rs1, NO_REG};
        case Op::CVTTSS2SI_R32_RR: case Op::VCVTTSS2SI_R32_RR:
            return {FpEval::TruncToInt, 's', 'u', in.rs1, NO_REG};
        case Op::SQRTSD_RR:   return {FpEval::Sqrt, 'd', 'd', in.rs1, NO_REG};
        case Op::SQRTSS_RR:   return {FpEval::Sqrt, 's', 's', in.rs1, NO_REG};
        case Op::VSQRTSD_RR:  return {FpEval::Sqrt, 'd', 'd', in.rs2, NO_REG};
        case Op::VSQRTSS_RR:  return {FpEval::Sqrt, 's', 's', in.rs2, NO_REG};
        case Op::ROUNDSD_RRI:   return {FpEval::Round, 'd', 'd', in.rs1, NO_REG, NO_REG, in.imm};
        case Op::ROUNDSS_RRI:   return {FpEval::Round, 's', 's', in.rs1, NO_REG, NO_REG, in.imm};
        case Op::VROUNDSD_RRRI: return {FpEval::Round, 'd', 'd', in.rs2, NO_REG, NO_REG, in.imm};
        case Op::VROUNDSS_RRRI: return {FpEval::Round, 's', 's', in.rs2, NO_REG, NO_REG, in.imm};
        case Op::FMA_SD_RRR:  return {FpEval::Fma, 'd', 'd', in.rs2, in.rs3, in.rs1};   // rs2 * rs3 + rs1
        case Op::FMA_SS_RRR:  return {FpEval::Fma, 's', 's', in.rs2, in.rs3, in.rs1};
        case Op::ANDPD_RR: case Op::ANDPS_RR:   // two-operand: no rs2 reads rs1
            return {FpEval::And, 'b', 'b', in.rs1, in.rs2 != NO_REG ? in.rs2 : in.rs1};
        case Op::ORPD_RR: case Op::ORPS_RR:
            return {FpEval::Or, 'b', 'b', in.rs1, in.rs2 != NO_REG ? in.rs2 : in.rs1};
        case Op::XORPD_RR:
            return {FpEval::Xor, 'b', 'b', in.rs1, in.rs2 != NO_REG ? in.rs2 : in.rs1};
        default: return {FpEval::None, 0, 0, NO_REG, NO_REG};
    }
}

// A register-to-register move between XMM values (MOVSD, MOVAPS, COPY, ...): its
// destination holds its source's scalar.
static bool isFpToFpMove(const Instruction& in) {
    return InstrAccess::moveSource(in) != NO_REG && in.isRdFP() && in.isRsFP() &&
           x64::isVirtualReg(in.rd);
}

// An operand's bits as the value of precision `p` ('d' or 's'; a float in the low 32).
static double fpValueOf(uint64_t bits, char p) {
    if (p == 's') {
        float f;
        const uint32_t lo = static_cast<uint32_t>(bits);
        std::memcpy(&f, &lo, sizeof(f));
        return static_cast<double>(f);   // exact: every float is a double
    }
    double d;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

static uint64_t bitsOfDouble(double d) {
    uint64_t bits;
    std::memcpy(&bits, &d, sizeof(bits));
    return bits;
}

static uint64_t bitsOfFloat(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

// The op's result for inputs `a` / `b` (bits, or the integer for an 'i' / 'w' input): an
// FP result as its bits (a float's in the low 32), an integer result as the value. nullopt
// where it must not fold: a NaN in or out, or a truncation the result width cannot hold
// (x86 then gives its integer-indefinite, which the interpreter does not model).
static std::optional<int64_t> evalFp(const FpEvalShape& s, int64_t a, int64_t b, int64_t c) {
    auto isNan = [](double v) { return v != v; };
    switch (s.kind) {
        case FpEval::And: return a & b;
        case FpEval::Or:  return a | b;
        case FpEval::Xor: return a ^ b;
        default: break;
    }
    if (s.kind == FpEval::Convert && (s.in == 'i' || s.in == 'w')) {
        const int64_t v = s.in == 'w' ? static_cast<int64_t>(static_cast<int32_t>(a)) : a;
        if (s.out == 's') return static_cast<int64_t>(bitsOfFloat(static_cast<float>(v)));
        return static_cast<int64_t>(bitsOfDouble(static_cast<double>(v)));
    }
    const double x = fpValueOf(static_cast<uint64_t>(a), s.in);
    if (isNan(x)) return std::nullopt;
    if (s.kind == FpEval::TruncToInt) {
        if (s.out == 'u') {   // int32, written zero-extended as a 32-bit GPR write is
            if (!(x > -2147483649.0 && x < 2147483648.0)) return std::nullopt;
            return static_cast<int64_t>(static_cast<uint32_t>(static_cast<int32_t>(x)));
        }
        // In [-2^63, 2^63) truncation is exact and defined.
        if (!(x >= -9223372036854775808.0 && x < 9223372036854775808.0)) return std::nullopt;
        return static_cast<int64_t>(x);
    }
    if (s.kind == FpEval::Convert) {   // between precisions
        if (s.out == 's') return static_cast<int64_t>(bitsOfFloat(static_cast<float>(x)));
        return static_cast<int64_t>(bitsOfDouble(x));
    }
    double y = 0.0;
    if (s.b != NO_REG) {
        y = fpValueOf(static_cast<uint64_t>(b), s.in);
        if (isNan(y)) return std::nullopt;
    }
    double z = 0.0;
    if (s.c != NO_REG) {
        z = fpValueOf(static_cast<uint64_t>(c), s.in);
        if (isNan(z)) return std::nullopt;
    }
    if (s.in == 's') {
        // In float, one rounding: the float operands' exact double values combined in
        // float arithmetic.
        const float fx = static_cast<float>(x);
        const float fy = static_cast<float>(y);
        float r = 0.0f;
        switch (s.kind) {
            case FpEval::Add:  r = fx + fy; break;
            case FpEval::Sub:  r = fx - fy; break;
            case FpEval::Mul:  r = fx * fy; break;
            case FpEval::Div:  r = fx / fy; break;
            case FpEval::Sqrt: r = std::sqrt(fx); break;
            case FpEval::Fma:  r = std::fma(fx, fy, static_cast<float>(z)); break;
            case FpEval::Round: r = sseRound(fx, s.imm); break;
            default: throw std::logic_error("evalFp: a float shape with no arithmetic");
        }
        if (r != r) return std::nullopt;
        return static_cast<int64_t>(bitsOfFloat(r));
    }
    double r = 0.0;
    switch (s.kind) {
        case FpEval::Add:  r = x + y; break;
        case FpEval::Sub:  r = x - y; break;
        case FpEval::Mul:  r = x * y; break;
        case FpEval::Div:  r = x / y; break;
        case FpEval::Sqrt: r = std::sqrt(x); break;
        case FpEval::Fma:  r = std::fma(x, y, z); break;
        case FpEval::Round: r = sseRound(x, s.imm); break;
        default: throw std::logic_error("evalFp: a double shape with no arithmetic");
    }
    if (isNan(r)) return std::nullopt;
    return static_cast<int64_t>(bitsOfDouble(r));
}

std::vector<DependencyRunner> ConstantPropagation::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

// The state of one ConstantPropagation::run: the reaching-definition constant maps built
// up front, and the per-block walk state the per-instruction phases share.
struct ConstPropRun {
    // An evaluated FP constant becomes `MOV_RI tmp, bits` before the op, which is rewritten
    // into the lift of tmp. The MOV_RIs are inserted after the walk, so no instruction index
    // the reaching definitions hold moves while they are still being read.
    // With `lift` set, the constant is wanted in an XMM register of its own beside the op
    // (which reads it as an operand): the lift of tmp into it, `liftBytes` wide, follows the
    // MOV_RI.
    struct FpConstInsert { BasicBlock* block; size_t at; VReg tmp; int64_t bits; VReg lift; uint8_t liftBytes; };

    // A successful `#asm` fold waiting for the marshal-out copy that DEFINES its
    // vreg, keyed by that vreg. Block-local like localConsts, and `phys` is the
    // register the asm block wrote so the entry can be dropped if anything else
    // writes that register before the marshal-out is reached -- the fold must never
    // outlive the register state it was derived from.
    struct PendingAsmConst { int64_t value; uint8_t width; VReg phys; };

    const ConstantPropagation& pass;
    CFG& cfg;
    const ReachingDefsResult& rda;
    ConstOperandResolver constRes;

    bool modified{};
    size_t folded{};

    FlatMap<size_t, int64_t> defToConst;
    FlatMap<size_t, int64_t> defToFpBits;
    std::vector<FpConstInsert> fpInserts;
    std::optional<VRegMinter> minter;

    // The walk's position: the block, and the instruction index within it.
    CFGBlock* block{};
    size_t instrIdx{};
    // Track locally known constants: VReg -> value
    VRegMap<int64_t> localConsts;
    // ...and XMM vregs known to hold constant bits (a float's in the low 32).
    VRegMap<int64_t> fpLocal;
    VRegMap<PendingAsmConst> pendingAsm;
    // The flags of the last flag-writer in this block, when it was a compare of two known
    // constants (a SETcc reading them is a constant).
    bool flagsKnown = false;
    CPUState knownFlags;

    ConstPropRun(const ConstantPropagation& pass_, CFG& cfg_, const ReachingDefsResult& rda_)
        : pass(pass_), cfg(cfg_), rda(rda_) {}

    void collectConstDefs();
    int64_t liftedBits(const Instruction& lift, int64_t gprValue) const;
    void collectFpDefs();
    std::optional<int64_t> resolveConst(VReg reg);
    std::optional<int64_t> resolveFp(VReg reg);
    bool applyPendingAsm(Instruction& instr);
    void cmpToImmediate(Instruction& instr);
    bool foldFpOp(Instruction& instr);
    bool foldBitMoveToGpr(Instruction& instr);
    bool foldFpIdentity(Instruction& instr);
    bool foldFpDivToMul(Instruction& instr);
    bool foldIntIdentity(Instruction& instr);
    bool foldIntAbsorb(Instruction& instr);
    bool foldKnownSetcc(Instruction& instr);
    void trackFlags(const Instruction& instr);
    void foldToConst(Instruction& instr, VReg def, int64_t v);
    bool foldMovx(Instruction& instr, VReg def, VReg use, int64_t val0);
    bool foldTwoUses(Instruction& instr, VReg def, const VRegList& uses);
    bool foldOneUse(Instruction& instr, VReg def, const VRegList& uses);
    bool foldPure(Instruction& instr);
    void trackDefs(Instruction& instr);
    void killWrittenPhys(Instruction& instr);
    void armAsmFold(Instruction& instr);
    void movRrToConst(Instruction& instr);
    void visitInstr(Instruction& instr);
    void walkBlock(CFGBlock& b);
    void insertFpConsts();
};

// Build map: defId -> constant value (for MOV_RI definitions)
void ConstPropRun::collectConstDefs() {
    for (const auto& def : rda.definitions()) {
        if (!def.block->reachable) continue;
        if (def.instrIndex >= def.block->irBlock->instructions.size()) continue;

        const Instruction& instr = def.block->irBlock->instructions[def.instrIndex];
        if (instr.op == Op::MOV_RI) {
            defToConst[def.defId] = instr.imm;
        }
    }
}

// A GPR's value lifted into an XMM register (MOVQ_XR, or MOVD_XR for a float's 32 bits)
// is how every FP constant is materialized, so an XMM vreg so defined holds known bits.
int64_t ConstPropRun::liftedBits(const Instruction& lift, int64_t gprValue) const {
    return lift.op == Op::MOVD_XR
        ? static_cast<int64_t>(static_cast<uint32_t>(gprValue)) : gprValue;
}

void ConstPropRun::collectFpDefs() {
    for (const auto& def : rda.definitions()) {
        if (!def.block->reachable) continue;
        if (def.instrIndex >= def.block->irBlock->instructions.size()) continue;
        const Instruction& instr = def.block->irBlock->instructions[def.instrIndex];
        if (instr.op != Op::MOVQ_XR && instr.op != Op::MOVD_XR) continue;
        auto srcDefs = rda.getDefsReachingUse(def.block, def.instrIndex, instr.rs1);
        if (srcDefs.size() == 1) {
            auto it = defToConst.find(srcDefs[0]->defId);
            if (it != defToConst.end()) {
                defToFpBits[def.defId] = liftedBits(instr, it->second);
                continue;
            }
        }
        int64_t viaCopy = 0;
        if (constRes.resolve(*def.block, def.instrIndex, instr.rs1, viaCopy, 0))
            defToFpBits[def.defId] = liftedBits(instr, viaCopy);
    }
    // ...and through XMM copies of those, to a fixed point: a copy is known once the unique
    // definition reaching its source is.
    for (bool grew = true; grew; ) {
        grew = false;
        for (const auto& def : rda.definitions()) {
            if (!def.block->reachable || defToFpBits.count(def.defId)) continue;
            if (def.instrIndex >= def.block->irBlock->instructions.size()) continue;
            const Instruction& instr = def.block->irBlock->instructions[def.instrIndex];
            if (!isFpToFpMove(instr)) continue;
            auto srcDefs = rda.getDefsReachingUse(def.block, def.instrIndex,
                                                  InstrAccess::moveSource(instr));
            if (srcDefs.size() != 1) continue;
            auto it = defToFpBits.find(srcDefs[0]->defId);
            if (it == defToFpBits.end()) continue;
            defToFpBits[def.defId] = it->second;
            grew = true;
        }
    }
}

// The constant a vreg is known to hold at the current position: from this block's walk, a
// unique reaching MOV_RI, or a copy chain of one.
std::optional<int64_t> ConstPropRun::resolveConst(VReg reg) {
    if (reg == NO_REG) return std::nullopt;

    // Check local constants first
    auto localIt = localConsts.find(reg);
    if (localIt != localConsts.end()) {
        return localIt->second;
    }

    // Check reaching defs
    auto defs = rda.getDefsReachingUse(block, instrIdx, reg);
    if (defs.size() == 1) {
        auto it = defToConst.find(defs[0]->defId);
        if (it != defToConst.end()) {
            return it->second;
        }
    }
    // Last: follow COPIES, including across blocks to a dominating unique
    // def. `defToConst` only knows a def that IS a MOV_RI, so a constant
    // arriving through `mov vDst, vSrc` from another block was invisible --
    // which is what kept the `#asm` fold from seeing `4096 / sizeof<T>()` in
    // `_stable_shelf0_cap` (it declined with "input v23 is not a constant"
    // while the final IR held `mov rcx, 256`, because v23 was a cross-block
    // copy of the folded value). Shared with StrengthReduction, which needs
    // the identical question for its divisors.
    int64_t viaCopy = 0;
    if (constRes.resolve(*block, instrIdx, reg, viaCopy, 0)) return viaCopy;
    return std::nullopt;
}

// The bits an XMM vreg is known to hold: from this block's walk, or a unique
// reaching definition that lifts or copies a constant.
std::optional<int64_t> ConstPropRun::resolveFp(VReg reg) {
    if (reg == NO_REG) return std::nullopt;
    auto localIt = fpLocal.find(reg);
    if (localIt != fpLocal.end()) return localIt->second;
    auto defs = rda.getDefsReachingUse(block, instrIdx, reg);
    if (defs.size() == 1) {
        auto it = defToFpBits.find(defs[0]->defId);
        if (it != defToFpBits.end()) return it->second;
    }
    return std::nullopt;
}

// An `#asm` block with constant inputs and a pure register body computes a
// constant (see foldAsmBlock). It is handled HERE and not in the isPure
// arm below because an ASM_BLOCK is deliberately NOT pure -- it carries
// side effects so DCE can never take it.
//
// The constant is materialized into the block's declared OUTPUT PHYSREG,
// not into its output vreg: the block's marshal-out copy still reads the
// named register, so writing the vreg here would be overwritten a moment
// later. Recording the physreg in `localConsts` is what lets the existing
// MOV_RR-from-a-constant rewrite further down carry the value into the
// vreg, and DCE takes the now-dead marshal-in copies.
// The armed rewrite, taken at the MARSHAL-OUT copy: that instruction is the
// output vreg's only definition, so replacing it with the constant makes a
// real constant DEF of a VREG -- which every later pass reads correctly --
// instead of asserting something about a register file the asm blocks share.
// Returns true when the instruction was rewritten (nothing else applies to it).
bool ConstPropRun::applyPendingAsm(Instruction& instr) {
    auto pend = pendingAsm.find(InstrAccess::getDef(instr));
    if (pend != pendingAsm.end() &&
        !instr.isRdFP() && !instr.isRsFP() &&
        x64::isPhysicalIndex(InstrAccess::copySource(instr))) {
        const VReg d = pend->first;
        const int64_t v = pend->second.value;
        CFG_DEBUG_PRINT("ConstProp",
            "  asm-fold APPLY %s: %s -> mov v%d, %lld\n",
            cfg.function->name.c_str(), renderInstr(instr).c_str(),
            static_cast<int>(d.num()), (long long)v);
        instr.op = Op::MOV_RI;
        instr.rs1 = NO_REG;
        instr.rs2 = NO_REG;
        instr.imm = v;
        localConsts[d] = v;
        pendingAsm.erase(pend);
        modified = true;
        ++folded;
        return true;
    }
    return false;
}

// A COMPARE against a constant takes it as an immediate. IRGen emits `p ==@ null`
// as `mov vZ, 0 ; cmp p, vZ`, and the RR->RI fold below never saw it: it is gated
// on a DEF, and a compare defines only flags. So the zero lived in a register to
// the end (`xor ecx, ecx ; cmp rax, rcx`, 221 times in run_string_tu) and was priced
// as an instruction by every pass that counts them -- LLVM has the constant as an
// operand (`icmp eq ptr %p, null`). Constant on the RIGHT only: swapping the
// operands would have to flip every flag consumer. The immediate must encode: a
// sign-extended imm32 at full width (size 0 is unset pre-allocation, i.e. full), and
// a value that round-trips the width below that.
void ConstPropRun::cmpToImmediate(Instruction& instr) {
    if (instr.op == Op::CMP_RR && instr.rs1 != NO_REG && instr.rs2 != NO_REG) {
        auto k = resolveConst(instr.rs2);
        if (k && !resolveConst(instr.rs1)) {
            const uint8_t w = instr.size;
            const bool encodes = (w == 0 || w >= 8)
                ? fitsSigned(*k, 4)
                : (narrowSigned(*k, w) == *k || narrowUnsigned(*k, w) == *k);
            if (encodes) {
                instr.op = Op::CMP_RI;
                instr.rs2 = NO_REG;
                instr.imm = *k;
                modified = true;
                ++folded;
            }
        }
    }
}

// A scalar FP op over known constants (evalFp). An FP result becomes a lift of a
// fresh GPR holding its bits, the GPR's MOV_RI inserted after the walk; an integer
// result (a truncation) becomes a MOV_RI in place. Returns true when it folded.
bool ConstPropRun::foldFpOp(Instruction& instr) {
    const FpEvalShape fs = fpEvalShape(instr);
    if (fs.kind != FpEval::None && x64::isVirtualReg(instr.rd)) {
        const bool intIn = fs.in == 'i' || fs.in == 'w';
        const auto va = intIn ? resolveConst(fs.a) : resolveFp(fs.a);
        const auto vb = fs.b != NO_REG ? resolveFp(fs.b) : std::optional<int64_t>{0};
        const auto vc = fs.c != NO_REG ? resolveFp(fs.c) : std::optional<int64_t>{0};
        const auto r = (va && vb && vc) ? evalFp(fs, *va, *vb, *vc) : std::nullopt;
        CFG_DEBUG_PRINT("ConstProp", "  fp-eval try %s: %s a=%s b=%s\n",
                        cfg.function->name.c_str(), renderInstr(instr).c_str(),
                        va ? "known" : "unknown", vb ? "known" : "unknown");
        if (r) {
            const VReg d = instr.rd;
            CFG_DEBUG_PRINT("ConstProp", "  fp-eval %s: %s -> 0x%llx\n",
                            cfg.function->name.c_str(), renderInstr(instr).c_str(),
                            (unsigned long long)*r);
            if (fs.out == 'i' || fs.out == 'u') {
                instr.op = Op::MOV_RI;
                instr.rs1 = NO_REG;
                instr.rs2 = NO_REG;
                instr.imm = *r;
                instr.size = 8;
                localConsts[d] = *r;
            } else {
                if (!minter) minter.emplace(cfg);
                const VReg tmp = minter->mint(8, false);
                fpInserts.push_back({block->irBlock, instrIdx, tmp, *r, NO_REG, 0});
                instr = Instr::lift_xr(d, tmp, fs.out == 's' ? 4 : 8);   // 'b': all 64
                fpLocal[d] = *r;
            }
            modified = true;
            ++folded;
            return true;
        }
    }
    return false;
}

// An op whose constant operand makes it the identity on every value -- x - (+0), x + (-0), x * 1,
// x / 1 (and 1 * x, -0 + x) -- as a move of the other operand. Exact for every x, -0 and the
// infinities included; a signaling NaN arrives unquieted, as gcc folds without -fsignaling-nans.
// math's log cores subtract a kshift of +0 on every fast path. Returns true when it folded.
bool ConstPropRun::foldFpIdentity(Instruction& instr) {
    static const bool on = kFoldFpIdentity.asBool();
    if (!on) return false;
    const FpEvalShape fs = fpEvalShape(instr);
    const bool arith = fs.kind == FpEval::Add || fs.kind == FpEval::Sub || fs.kind == FpEval::Mul ||
                       fs.kind == FpEval::Div;
    if (!arith || !(fs.in == 's' || fs.in == 'd') || !x64::isVirtualReg(instr.rd)) return false;
    const bool f32 = fs.in == 's';
    const int64_t negZero = f32 ? int64_t(0x80000000) : int64_t(0x8000000000000000ULL);
    const int64_t one = f32 ? int64_t(0x3F800000) : int64_t(0x3FF0000000000000);
    auto bitsOf = [&](VReg v) -> std::optional<int64_t> {
        const auto b = resolveFp(v);
        if (!b) return std::nullopt;
        return f32 ? int64_t(static_cast<uint32_t>(*b)) : *b;
    };
    // The constant that makes the op the identity, as the right operand and (commutative) the left.
    const std::optional<int64_t> idRight = fs.kind == FpEval::Sub ? std::optional<int64_t>(0)
                                         : fs.kind == FpEval::Add ? std::optional<int64_t>(negZero)
                                                                  : std::optional<int64_t>(one);
    const bool commutative = fs.kind == FpEval::Add || fs.kind == FpEval::Mul;
    VReg keep = NO_REG;
    if (bitsOf(fs.b) == idRight) keep = fs.a;
    else if (commutative && bitsOf(fs.a) == idRight) keep = fs.b;
    if (keep == NO_REG) return false;
    CFG_DEBUG_PRINT("ConstProp", "  fp-identity %s: %s\n", cfg.function->name.c_str(), renderInstr(instr).c_str());
    instr = f32 ? Instr::movss_rr(instr.rd, keep) : Instr::movsd_rr(instr.rd, keep);
    modified = true;
    ++folded;
    return true;
}

// The bits of 1/C when C is a power of two whose reciprocal is a normal number -- the divisors
// a multiply replaces exactly. `bits` is C's, a float's in the low 32.
static bool exactReciprocalBits(int64_t bits, bool f32, int64_t& recip) {
    const uint64_t u = f32 ? static_cast<uint64_t>(static_cast<uint32_t>(bits)) : static_cast<uint64_t>(bits);
    const int expBits = f32 ? 8 : 11;
    const int fracBits = f32 ? 23 : 52;
    const uint64_t expMax = (uint64_t(1) << expBits) - 1;                // all ones: infinity and NaN
    const uint64_t frac = u & ((uint64_t(1) << fracBits) - 1);
    const uint64_t exp = (u >> fracBits) & expMax;
    if (frac != 0 || exp == 0 || exp == expMax) return false;            // not a power of two, or zero / subnormal / infinite
    // C = 2^(exp - bias), so 1/C = 2^(bias - exp): biased, 2*bias - exp, which must be a normal exponent.
    const uint64_t bias = expMax >> 1;
    if (exp >= 2 * bias) return false;
    const uint64_t sign = u & (uint64_t(1) << (expBits + fracBits));
    recip = static_cast<int64_t>(sign | ((2 * bias - exp) << fracBits));
    return true;
}

Flag kFoldFpDivPow2{"fold-fp-div-pow2", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                    "constant propagation: x / C for a power-of-two C becomes x * (1/C)"};

// x / C for a C whose reciprocal is exact (exactReciprocalBits) as x * (1/C). Division by 2^k and
// multiplication by 2^-k round the same real number, so the result is the same bits for every x:
// a subnormal or an overflowing one, a zero, an infinity and a NaN included (LLVM's InstCombine
// does it without fast-math for exactly these divisors). The reciprocal is a fresh constant in an
// XMM register of its own, its MOV_RI and lift inserted after the walk. Returns true when it folded.
bool ConstPropRun::foldFpDivToMul(Instruction& instr) {
    static const bool on = kFoldFpDivPow2.asBool();
    const FpEvalShape fs = fpEvalShape(instr);
    if (!on || fs.kind != FpEval::Div || !(fs.in == 's' || fs.in == 'd') || !x64::isVirtualReg(instr.rd) ||
        !x64::isVirtualReg(fs.b))
        return false;
    const bool f32 = fs.in == 's';
    const auto divisor = resolveFp(fs.b);
    int64_t recip = 0;
    if (!divisor || !exactReciprocalBits(*divisor, f32, recip)) return false;
    Op mul;
    switch (instr.op) {
        case Op::DIVSD_RR:   mul = Op::MULSD_RR;   break;
        case Op::VDIVSD_RRR: mul = Op::VMULSD_RRR; break;
        case Op::DIVSS_RR:   mul = Op::MULSS_RR;   break;
        case Op::VDIVSS_RRR: mul = Op::VMULSS_RRR; break;
        default:
            throw std::logic_error(std::string("ConstPropRun::foldFpDivToMul: a divide with no multiply twin: ") +
                                   opToString(instr.op));
    }
    CFG_DEBUG_PRINT("ConstProp", "  fp-div-pow2 %s: %s\n", cfg.function->name.c_str(), renderInstr(instr).c_str());
    if (!minter) minter.emplace(cfg);
    const VReg tmp = minter->mint(8, false);
    const VReg reciprocal = minter->mintLike(fs.b);
    fpInserts.push_back({block->irBlock, instrIdx, tmp, recip, reciprocal, static_cast<uint8_t>(f32 ? 4 : 8)});
    instr.op = mul;
    instr.rs2 = reciprocal;
    fpLocal[reciprocal] = recip;
    modified = true;
    ++folded;
    return true;
}

// A SETcc reading the flags of a compare of two known constants is a constant: generic code's
// `sizeof<T>() == 8` is `mov v, 8 ; cmp v, 8 ; sete b`, and a sete left standing merged two
// inlined copies into a phi of bools the loop vectorizer has no lanes for. The flags by the
// interpreter's own compare (setCmpFlags / evalCond). A full-width MOV_RI of 0 or 1: a SETcc's
// value zero-extended. Returns true when it folded.
bool ConstPropRun::foldKnownSetcc(Instruction& instr) {
    static const bool on = kFoldKnownSetcc.asBool();
    if (!on || !flagsKnown || jccForSetccOp(instr.op) == OpRegistry::NOP || !x64::isVirtualReg(instr.rd)) return false;
    const int64_t v = evalCond(knownFlags.flags, instr.op) ? 1 : 0;
    CFG_DEBUG_PRINT("ConstProp", "  known-flags setcc %s: %s -> %lld\n", cfg.function->name.c_str(),
                    renderInstr(instr).c_str(), (long long)v);
    const VReg d = instr.rd;
    instr = Instr::mov_ri(d, v);
    localConsts[d] = v;
    modified = true;
    ++folded;
    return true;
}

// The flags after `instr`: a compare of two known constants sets them known; any other flag-writer
// makes them unknown.
void ConstPropRun::trackFlags(const Instruction& instr) {
    if (instr.op == Op::CMP_RI || instr.op == Op::CMP_RR) {
        const std::optional<int64_t> a = resolveConst(instr.rs1);
        const std::optional<int64_t> b = instr.op == Op::CMP_RI ? std::optional<int64_t>(instr.imm) : resolveConst(instr.rs2);
        flagsKnown = a && b;
        if (flagsKnown) setCmpFlags(knownFlags, *a, *b, instr.size);
        return;
    }
    if (InstrAccess::flagDefs(instr, *cfg.function) != 0) flagsKnown = false;
}

// An RI op whose immediate makes it the identity on every value -- x - 0, x + 0, x | 0, x ^ 0,
// x & -1 -- as a move of x. A narrower unsigned op's result is its low bytes zero-extended, so it
// becomes that extension, which goes where x is known to be zero-extended (a byte load's `x | 0`).
// A narrower signed one stays: its reader extends it, and an extension here would be a second. Not
// when a later instruction reads the op's flags, which a move does not set. The loop vectorizer's
// trip count `end - start` with a zero start was a second live copy of n. Returns true when it folded.
bool ConstPropRun::foldIntIdentity(Instruction& instr) {
    static const bool on = kFoldIntIdentity.asBool();
    if (!on || !x64::isVirtualReg(instr.rd) || instr.isRdFP()) return false;
    const bool narrow = instr.size == 1 || instr.size == 2 || instr.size == 4;
    if (instr.size != 8 && (!narrow || instr.hasFlag(FLAG_SIGNED))) return false;
    const bool zeroId = instr.op == Op::SUB_RI || instr.op == Op::ADD_RI || instr.op == Op::OR_RI ||
                        instr.op == Op::XOR_RI;
    const bool id = (zeroId && instr.imm == 0) || (instr.op == Op::AND_RI && instr.imm == -1);
    if (!id || flagsReadAfter(*block, instrIdx, *cfg.function)) return false;
    CFG_DEBUG_PRINT("ConstProp", "  int-identity %s: %s\n", cfg.function->name.c_str(), renderInstr(instr).c_str());
    const uint8_t width = instr.size;
    instr = Instr::mov_rr(instr.rd, instr.rs1);
    if (narrow) {
        instr.op = Op::MOVX_RR;   // no FLAG_SIGNED: zero-extend
        instr.size = width;
    }
    modified = true;
    ++folded;
    return true;
}

// An RI op whose immediate absorbs every value -- x * 0, x & 0 -- as the constant 0 (LLVM's
// InstSimplify). At any width: 0 is 0 zero- or sign-extended. foldToConst keeps the op when a
// later instruction reads its flags. Loop versioning's check multiplied a step by a zero IV start.
// Returns true when it folded.
bool ConstPropRun::foldIntAbsorb(Instruction& instr) {
    static const bool on = kFoldIntAbsorb.asBool();
    if (!on || !x64::isVirtualReg(instr.rd) || instr.isRdFP()) return false;
    if ((instr.op != Op::IMUL_RI && instr.op != Op::AND_RI) || instr.imm != 0) return false;
    CFG_DEBUG_PRINT("ConstProp", "  int-absorb %s: %s\n", cfg.function->name.c_str(), renderInstr(instr).c_str());
    foldToConst(instr, instr.rd, 0);
    return true;
}

// `bit_cast<u32>(c)` / `bit_cast<u64>(c)` of an FP constant (a movd / movq into a GPR): its bits,
// as the MOV_RI they are -- so what is computed from them folds too (math's powf tests a constant
// y's bits for its special values, and a vector loop has no lane mask for a branch on a register it
// cannot see is uniform). A movd's bits zero-extend. Returns true when it folded.
bool ConstPropRun::foldBitMoveToGpr(Instruction& instr) {
    const bool q = instr.op == Op::MOVQ_RX || instr.op == Op::VMOVQ_RX;
    if (!(q || instr.op == Op::MOVD_RX || instr.op == Op::VMOVD_RX) || !x64::isVirtualReg(instr.rd)) return false;
    const auto v = resolveFp(instr.rs1);
    if (!v) return false;
    const int64_t bits = q ? *v : static_cast<int64_t>(static_cast<uint32_t>(*v));
    CFG_DEBUG_PRINT("ConstProp", "  bit-move %s: %s -> 0x%llx\n", cfg.function->name.c_str(),
                    renderInstr(instr).c_str(), (unsigned long long)bits);
    const VReg d = instr.rd;
    instr.op = Op::MOV_RI;
    instr.rs1 = NO_REG;
    instr.rs2 = NO_REG;
    instr.imm = bits;
    instr.size = 8;
    localConsts[d] = bits;
    modified = true;
    ++folded;
    return true;
}

// The folded value, known to every later use either way. The instruction
// becomes a MOV_RI only when nothing reads its flags: MOV_RI sets none
// (flagsReadAfter). The abs lowering's `neg t, 42 ; cmovs` lost
// the NEG's flags here and selected on stale ones (inline_selftest,
// integral_selftest at -O0).
void ConstPropRun::foldToConst(Instruction& instr, VReg def, int64_t v) {
    localConsts[def] = v;
    if (flagsReadAfter(*block, instrIdx, *cfg.function)) return;
    instr.op = Op::MOV_RI;
    instr.rs1 = NO_REG;
    instr.rs2 = NO_REG;
    instr.imm = v;
    modified = true;
    ++folded;
}

// MOVX_RR is a width EXTENSION, not an ALU op, and its
// `size` means the opposite of what it means everywhere
// else here: the SOURCE width being extended FROM, with
// the destination always the full 64-bit register. That
// makes it wrong to route through foldUnary +
// applySizedTruncToValue on two counts:
//   - size == 0 means 4 for MOVX (see MOVX_RR in
//     interpreter_execution.cpp), where the shared
//     truncation helper passes the value through
//     untouched instead;
//   - the folded MOV_RI has to materialize the FULL
//     64-bit value. Leaving size = 4 makes row_for()
//     (encode_dispatch.cpp) pick the 32-bit MOV_RI row,
//     which ZERO-extends -- silently discarding the very
//     sign extension this instruction exists to perform.
//
// Without this fold a fully-unrolled loop stays
// unfolded. The unroller substitutes its induction
// variable per copy as `MOV_RI ivk, const`, but the uses
// reach the body through a MOVX_RR, so the constant died
// at the extension and nothing downstream folded: an 8x8
// nest unrolled to 64 copies still recomputed `i*8 + j`
// at runtime, 64 `shl` and 193 `add` for what is a
// compile-time constant plus a linear term.
// Returns true when `instr` was a MOVX_RR and was folded.
bool ConstPropRun::foldMovx(Instruction& instr, VReg def, VReg use, int64_t val0) {
    if (instr.op == Op::MOVX_RR &&
        !instr.isRdFP() && !instr.isRsFP()) {
        const uint8_t sz = instr.extendSourceBytes();
        const bool wasSigned = instr.hasFlag(FLAG_SIGNED);
        int64_t ext;
        if (sz >= 8) {
            ext = val0;
        } else if (instr.hasFlag(FLAG_SIGNED)) {
            const int shift = 64 - sz * 8;
            ext = (val0 << shift) >> shift;
        } else {
            const uint64_t mask =
                (uint64_t{1} << (sz * 8)) - 1;
            ext = static_cast<int64_t>(
                static_cast<uint64_t>(val0) & mask);
        }
        instr.op = Op::MOV_RI;
        instr.rs1 = NO_REG;
        instr.rs2 = NO_REG;
        instr.imm = ext;
        instr.size = 8;              // full-width dest
        instr.clearFlag(FLAG_SIGNED); // no longer extending
        localConsts[def] = ext;
        CFG_DEBUG_PRINT("ConstProp",
            "  MOVX fold %s: rd=v%d rs1=v%d sz=%u sgn=%d src=%lld -> %lld\n",
            cfg.function->name.c_str(), static_cast<int>(def.num()), static_cast<int>(use.num()),
            (unsigned)sz, (int)wasSigned,
            (long long)val0, (long long)ext);
        modified = true;
        ++folded;
        return true;
    }
    return false;
}

// Binary RR ops: rd = rs1 OP rs2 (2 uses). Returns true when `instr` was rewritten.
bool ConstPropRun::foldTwoUses(Instruction& instr, VReg def, const VRegList& uses) {
    auto val0 = resolveConst(uses[0]);
    auto val1 = resolveConst(uses[1]);

    if (val0 && val1) {
        auto result = pass.foldBinary(instr.op, *val0, *val1, instr.size);
        if (result) {
            foldToConst(instr, def, applySizedTruncToValue(*result, instr));
            return true;
        }
    }

    // RR-with-constant-rs2 -> RI rewrite. Cheaper
    // encoding (no MOV_RI for the constant, no extra
    // physreg pressure) and -- critically for SHA-1 --
    // the shift/rotate RI variant doesn't carry the
    // implicit RCX clobber that the RR variant does.
    // Commutative ops also accept the constant on the
    // LHS, so we'll swap and rewrite there too.
    //
    // x86-64 immediate-range guard: ALU-with-immediate
    // forms (ADD/SUB/AND/OR/XOR r/m64, imm32) only
    // encode a 32-bit *signed* immediate that gets
    // sign-extended to 64 bits at execution. There's
    // no r/m64, imm64 form. So if `val` doesn't fit in
    // int32 (e.g. an SSO-tag bitmask like
    // 0xFFFFFFFFFFFFFF80 or a high-bit constant from
    // `~b`), the RI form would silently encode a
    // different value and corrupt the SSO check. The
    // RR form has the constant in a register, no such
    // limit. Shifts/rotates encode a *count* (0-63
    // fits trivially) so they're exempt.
    auto fitsImm32 = [](int64_t v) { return fitsSigned(v, 4); };
    if (val1 && !val0 &&
        (isClCountShift(instr.op) || fitsImm32(*val1))) {
        Op riOp = rrToRI(instr.op, *val1);
        if (riOp != OpRegistry::NOP) {
            instr.op = riOp;
            instr.rs2 = NO_REG;
            instr.imm = *val1;
            // The folded RI result is `def = rs1 OP const`
            // with rs1 non-constant, so def is NOT a known
            // constant. This branch returns past the
            // general kill below, so kill the stale entry
            // here or a later read of def in this block
            // (e.g. a write-back `mov home, def`) picks up
            // a phantom constant from an earlier MOV_RI.
            localConsts.erase(def);
            modified = true;
            ++folded;
            return true;
        }
    }
    if (val0 && !val1) {
        // Commutative ops: ADD/IMUL/AND/OR/XOR -- swap
        // rs1/rs2 then fold rs2 into imm. SUB/SHL/SHR/
        // SAR/ROL/ROR are NOT commutative; skip them.
        bool commutes =
            instr.op == Op::ADD_RR  || instr.op == Op::IMUL_RR ||
            instr.op == Op::AND_RR  || instr.op == Op::OR_RR  ||
            instr.op == Op::XOR_RR;
        if (commutes && fitsImm32(*val0)) {
            Op riOp = rrToRI(instr.op, *val0);
            if (riOp != OpRegistry::NOP) {
                instr.op = riOp;
                instr.rs1 = uses[1];  // the variable side
                instr.rs2 = NO_REG;
                instr.imm = *val0;
                // def = (variable rs1) OP const -> non-const;
                // kill the stale entry (this branch skips the
                // general kill below). See the matching note
                // in the val1/!val0 branch above.
                localConsts.erase(def);
                modified = true;
                ++folded;
                return true;
            }
        }
    }
    return false;
}

// Binary RI / Unary R ops: 1 use (rs1). Returns true when `instr` was folded.
bool ConstPropRun::foldOneUse(Instruction& instr, VReg def, const VRegList& uses) {
    auto val0 = resolveConst(uses[0]);
    if (val0) {
        if (foldMovx(instr, def, uses[0], *val0)) return true;
        // Try unary fold first (NEG_R, NOT_R, INC_R, DEC_R)
        auto unaryResult = pass.foldUnary(instr.op, *val0);
        if (unaryResult) {
            foldToConst(instr, def, applySizedTruncToValue(*unaryResult, instr));
            return true;
        }
        // Otherwise binary RI (ADD_RI, SUB_RI, etc.)
        auto result = pass.foldBinaryRI(instr.op, *val0, instr.imm, instr.size);
        if (result) {
            foldToConst(instr, def, applySizedTruncToValue(*result, instr));
            return true;
        }
    }
    return false;
}

// Try to fold pure computations to constants. Post-3-address,
// RMW ops have explicit rs1/rs2 sources just like any other op,
// so the previous "skip RMW" guard is no longer needed.
// Returns true when `instr` was rewritten (nothing else applies to it).
bool ConstPropRun::foldPure(Instruction& instr) {
    if (InstrAccess::isPure(instr.op)) {
        VReg def = InstrAccess::getDef(instr);
        if (x64::isVirtualReg(def)) {
            VRegList uses;
            InstrAccess::getUses(instr, uses);

            if (uses.size() == 2 && foldTwoUses(instr, def, uses)) return true;
            if (uses.size() == 1 && foldOneUse(instr, def, uses)) return true;
        }
    }
    return false;
}

// Kill constant tracking for redefined registers
void ConstPropRun::trackDefs(Instruction& instr) {
    VReg def = InstrAccess::getDef(instr);
    if (def != NO_REG) {
        localConsts.erase(def);
        fpLocal.erase(def);
    }
    // A lift of a constant GPR defines an XMM constant (after the kill, which a
    // redefinition of the same name in the non-SSA pipeline needs first).
    if (instr.op == Op::MOVQ_XR || instr.op == Op::MOVD_XR) {
        if (auto c = resolveConst(instr.rs1)) fpLocal[instr.rd] = liftedBits(instr, *c);
    } else if (isFpToFpMove(instr)) {
        if (auto c = resolveFp(InstrAccess::moveSource(instr))) fpLocal[instr.rd] = *c;
    }
}

// ...AND every PHYSREG this instruction writes that `getDef` cannot report:
// an ASM_BLOCK's out() plus clobber() set, the opcode table's implicit defs
// (a CALL's caller-saved set, a divide's RDX), a TAIL_JMP's. `getDef`
// answers NO_REG for an ASM_BLOCK, so without this a constant tracked in a
// register the block overwrites SURVIVES the block and gets substituted
// afterwards -- measured: the two `#asm` ilog2 calls in one function share
// RAX, and folding the first one left `localConsts[RAX] = 10` standing
// across the second, which the MOV_RR rewrite below then planted where the
// second block's runtime result belonged (shelfcap's runtime arm returned
// 59347640000 against the correct 62873600000).
//
// Latent before the asm fold gave it something to carry: a marshal-in
// `mov rcx, <const>` already recorded a physreg constant that a later
// ASM_BLOCK clobbering RCX did not kill. Same shared helper as LICM's
// remat gate, and the same class of miss.
void ConstPropRun::killWrittenPhys(Instruction& instr) {
    InstrAccess::writtenPhysRegs(instr, *cfg.function).forEach([&](VReg r) {
        localConsts.erase(r);
        // An armed asm fold whose source register is overwritten before its
        // marshal-out is reached is no longer about the value it was derived
        // from, so it is dropped rather than applied later. This is the
        // invalidation the physreg-materializing versions of this fold did not
        // have, and it is why they carried a constant across a second block.
        for (auto it = pendingAsm.begin(); it != pendingAsm.end(); ) {
            if (it->second.phys == r) {
                CFG_DEBUG_PRINT("ConstProp",
                    "  asm-fold DROP %s: v%d's phys%d overwritten by %s\n",
                    cfg.function->name.c_str(), static_cast<int>(it->first.num()),
                    static_cast<int>(r.num()), renderInstr(instr).c_str());
                it = pendingAsm.erase(it);
            } else {
                ++it;
            }
        }
    });
}

// ARM an `#asm` constant fold, AFTER the kill above -- the block writes its
// own output register, so arming before the kill would have the kill
// immediately drop the entry it had just created.
//
// Nothing is rewritten here: the block stays as it is, and no PHYSICAL
// register is ever recorded as constant. See foldAsmBlock's note for the two
// versions of this that did materialize into the physreg, and how both ended
// with a later pass carrying "RAX == 10" across a second asm block that
// writes RAX.
void ConstPropRun::armAsmFold(Instruction& instr) {
    if (instr.op == Op::ASM_BLOCK) {
        VReg outVreg = NO_REG;
        uint8_t outWidth = 0;
        auto asmConst = pass.foldAsmBlock(
            instr, *cfg.function,
            [this](VReg reg) { return resolveConst(reg); }, outVreg, outWidth);
        if (asmConst) {
            // foldAsmBlock folded it, so the payload exists.
            const AsmBlockPayload& apl = *cfg.function->asmPayloadOf(instr);
            pendingAsm[outVreg] = PendingAsmConst{
                *asmConst, outWidth, physGpr(apl.outputPhysGPR[0])};
            CFG_DEBUG_PRINT("ConstProp",
                "  asm-fold ARM %s: v%d becomes %lld (width %u) at its marshal-out\n",
                cfg.function->name.c_str(), static_cast<int>(outVreg.num()),
                (long long)*asmConst, (unsigned)outWidth);
        }
    }
}

// Rewrite `MOV_RR rd, rs1` into `MOV_RI rd, imm` when rs1 is a
// known constant in this block. IRGen often inserts a MOV_RR
// between a MOV_RI and its consumer (e.g. sized-cast artifacts
// around `int n = 24; ... x << n`, where the SHL's count vreg is
// defined by a MOV_RR from the MOV_RI's vreg, not the MOV_RI
// itself). Without this rewrite, the SHL_RR's reaching-def
// lookup hits the MOV_RR (not in defToConst) and the rrToRI
// fold never fires. Materializing the constant fresh into rd
// makes the def visible to defToConst on the next pipeline
// iteration -- that's how matmul's cross-block constant flows
// collapse. The intra-block path also benefits via the
// localConsts assignment below. After the kill, so a
// self-redefining MOV_RR doesn't keep stale tracking. The
// original MOV_RI's other users (if any) keep it alive; DCE
// cleans either side when it becomes dead.
void ConstPropRun::movRrToConst(Instruction& instr) {
    if (instr.op == Op::MOV_RR && !instr.isRdFP() && !instr.isRsFP()) {
        auto localIt = localConsts.find(instr.rs1);
        if (localIt != localConsts.end()) {
            int64_t v = localIt->second;
            instr.op = Op::MOV_RI;
            instr.rs1 = NO_REG;
            instr.imm = v;
            localConsts[instr.rd] = v;
            modified = true;
            ++folded;
        }
    }
}

// One instruction of the walk. Every early `return` here is the original loop's
// `continue`: the caller advances `instrIdx` either way.
void ConstPropRun::visitInstr(Instruction& instr) {
    // For MOV_RI, record the constant
    if (instr.op == Op::MOV_RI) {
        localConsts[instr.rd] = instr.imm;
        return;
    }

    if (applyPendingAsm(instr)) return;
    cmpToImmediate(instr);
    if (foldKnownSetcc(instr)) return;
    trackFlags(instr);
    if (foldFpOp(instr)) return;
    if (foldBitMoveToGpr(instr)) return;
    foldFpIdentity(instr);   // a move now, tracked as one below
    foldFpDivToMul(instr);   // x / 1 went above; what is left of a power of two is a real scale
    foldIntIdentity(instr);
    if (foldIntAbsorb(instr)) return;
    if (foldPure(instr)) {
        foldIntIdentity(instr);   // an RR op whose constant operand became the immediate
        foldIntAbsorb(instr);
        return;
    }

    trackDefs(instr);
    killWrittenPhys(instr);
    armAsmFold(instr);
    movRrToConst(instr);
}

void ConstPropRun::walkBlock(CFGBlock& b) {
    block = &b;
    localConsts.clear();
    fpLocal.clear();
    pendingAsm.clear();
    flagsKnown = false;   // flags live into a block are a predecessor's

    instrIdx = 0;
    for (Instruction& instr : b.irBlock->instructions) {
        visitInstr(instr);
        ++instrIdx;
    }
}

// Each evaluated FP constant's MOV_RI, in front of the lift that now reads it: highest
// index first, so the earlier insertion points in a block stay where they were.
void ConstPropRun::insertFpConsts() {
    for (auto it = fpInserts.rbegin(); it != fpInserts.rend(); ++it) {
        auto& ins = it->block->instructions;
        if (it->lift != NO_REG)
            ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(it->at), Instr::lift_xr(it->lift, it->tmp, it->liftBytes));
        ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(it->at), Instr::mov_ri(it->tmp, it->bits));
    }
}

bool ConstantPropagation::run(CFG& cfg, AnalysisManager& am) {
    CFG_DEBUG_PRINT("ConstProp", "%s: starting\n", cfg.function->name.c_str());

    // Reaching definitions (cached by the AnalysisManager, invalidated by
    // changeKind -- no longer a per-pass throwaway recompute).
    auto rdaPtr = am.getResult<ReachingDefsAnalysis>(cfg);
    const ReachingDefsResult& rda = *rdaPtr;

    // `idom` for the copy resolver's cross-block arm, which accepts a def only if it
    // DOMINATES the use. Requested rather than assumed: a stale chain would let it take
    // a def that does not.
    am.getResult<DominanceAnalysis>(cfg);
    ConstPropRun st(*this, cfg, rda);
    st.constRes.build(cfg);

    st.collectConstDefs();
    st.collectFpDefs();

    // Process each reachable block
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        st.walkBlock(*block);
    }

    st.insertFpConsts();

    CFG_DEBUG_PRINT("ConstProp", "  %zu operations folded\n", st.folded);
    return st.modified;
}

// `size` is the instruction's operand width (0 = 64-bit). Shift folds mask
// the count exactly like the hardware and the interpreter do (count & 31 for
// 8/16/32-bit forms, & 63 for 64-bit) — folding `one << 40` on a 32-bit op at
// 64 bits would produce 2^40-then-truncate (0) where the unfolded runtime
// shift gives 1 << 8 (256): a fold-vs-runtime divergence. Negative counts
// decline (the checker rejects constant ones; a propagated negative stays a
// runtime shift).
std::optional<int64_t> ConstantPropagation::foldBinary(Op op, int64_t a, int64_t b,
                                                       uint8_t size) const {
    const int64_t cmask = (size && size < 8) ? 31 : 63;
    switch (op) {
        case Op::ADD_RR:  return a + b;
        case Op::SUB_RR:  return a - b;
        case Op::IMUL_RR: return a * b;
        case Op::AND_RR:  return a & b;
        case Op::OR_RR:   return a | b;
        case Op::XOR_RR:  return a ^ b;
        case Op::SHL_RR:  return (b >= 0) ? (a << (b & cmask)) : std::optional<int64_t>{};
        // Narrow before shifting -- same defect and same fix as the SHR_RI
        // arm below; see the comment there.
        case Op::SHR_RR: {
            if (b < 0) return std::nullopt;
            const uint64_t ua = static_cast<uint64_t>(narrowUnsigned(a, size));
            return static_cast<int64_t>(ua >> (b & cmask));
        }
        case Op::SAR_RR:  return (b >= 0) ? (a >> (b & cmask)) : std::optional<int64_t>{};
        // DIV / MOD. The guards are the whole content of these four arms, and each
        // one is a rule the hardware has, not a conservatism.
        //
        // NARROWED TO THE OPERAND WIDTH first, exactly as the SHR arm above is: the
        // emitter divides at `size` (CBW/CWD/CDQ/CQO then a sized DIV), so folding
        // the full 64-bit registers would answer a different question than the code
        // being replaced.
        //
        // A ZERO DIVISOR NEVER FOLDS: the interpreter throws and the hardware traps,
        // so folding would turn a diagnosed error into a silent wrong constant. Same
        // rule as declining a negative shift count above -- a fold may not invent a
        // value the unfolded code would never have produced.
        //
        // NEITHER DOES A QUOTIENT THAT DOES NOT FIT: x86 raises #DE when the quotient
        // is unrepresentable in the operand width, so `INT32_MIN / -1` traps at size 4
        // even though 2^31 is a fine 64-bit number, and `INT64_MIN / -1` is the same
        // rule at size 8. It applies to the MOD forms too, because ONE instruction
        // produces both results and it faults before either is written.
        //
        // Losing the DIV also loses its RDX remainder-clobber, which is SOUND: that
        // clobber exists so the allocator keeps values out of RDX ACROSS a div (the
        // `crossesDiv` mechanism), and with no div left there is nothing to cross.
        // Nothing reads RDX as a value -- the instruction table declares it a
        // clobber, not a def.
        case Op::UDIV_RR:
        case Op::UMOD_RR: {
            const uint64_t ua = static_cast<uint64_t>(narrowUnsigned(a, size));
            const uint64_t ub = static_cast<uint64_t>(narrowUnsigned(b, size));
            if (ub == 0) return std::nullopt;
            // An unsigned quotient is never larger than its dividend, so it always
            // fits the width and needs no overflow guard.
            return static_cast<int64_t>(op == Op::UDIV_RR ? (ua / ub) : (ua % ub));
        }
        case Op::IDIV_RR:
        case Op::IMOD_RR: {
            // Sign-extended FROM the operand width, so a narrow divide folds the
            // values the sized instruction would actually have seen.
            const int64_t sa = narrowSigned(a, size);
            const int64_t sb = narrowSigned(b, size);
            if (sb == 0) return std::nullopt;
            // Guarded BEFORE dividing: `INT64_MIN / -1` is UB in this compiler's own
            // language, so it cannot be computed and then range-checked.
            if (sa == INT64_MIN && sb == -1) return std::nullopt;
            const int64_t q = sa / sb;
            if (!fitsSigned(q, size)) return std::nullopt;   // #DE
            return op == Op::IDIV_RR ? q : (sa % sb);
        }
        // The high half of the 128-bit product: 8 bytes only, never a fault.
        case Op::SMULH_RR:
        case Op::UMULH_RR: {
            if (size != 8) return std::nullopt;
            uint64_t hi = 0, lo = 0;
            mulWide64(static_cast<uint64_t>(a), static_cast<uint64_t>(b), op == Op::SMULH_RR, &hi, &lo);
            return static_cast<int64_t>(hi);
        }
        default: return std::nullopt;
    }
}

std::optional<int64_t> ConstantPropagation::foldBinaryRI(Op op, int64_t a, int64_t imm,
                                                         uint8_t size) const {
    const int64_t cmask = (size && size < 8) ? 31 : 63;
    switch (op) {
        case Op::ADD_RI:  return a + imm;
        case Op::SUB_RI:  return a - imm;
        case Op::IMUL_RI: return a * imm;
        case Op::AND_RI:  return a & imm;
        case Op::OR_RI:   return a | imm;
        case Op::XOR_RI:  return a ^ imm;
        case Op::SHL_RI:  return (imm >= 0) ? (a << (imm & cmask)) : std::optional<int64_t>{};
        // A LOGICAL right shift must first NARROW the source to the operand
        // width, exactly as the interpreter does (`src &= kSizeMasks[size]`
        // in the SHR_RI arm) and as the hardware does by only reading EAX.
        // Folding the full int64 instead makes `(int32)-1 >>> 30` come out as
        // 0x3FFFFFFFF rather than 3 -- the sign bits above bit 31 are shifted
        // DOWN into the result instead of being absent. Caught as a wrong
        // quotient from signed power-of-2 division, whose bias step is exactly
        // `sign_mask >>> (32 - n)`: `-4 / 4` folded to -2 instead of -1.
        // SAR is unaffected (an arithmetic shift of the canonical sign-extended
        // int64 agrees with the narrow result), and SHL's low bits are the same
        // either way.
        case Op::SHR_RI: {
            if (imm < 0) return std::nullopt;
            const uint64_t ua = static_cast<uint64_t>(narrowUnsigned(a, size));
            return static_cast<int64_t>(ua >> (imm & cmask));
        }
        case Op::SAR_RI:  return (imm >= 0) ? (a >> (imm & cmask)) : std::optional<int64_t>{};
        default: return std::nullopt;
    }
}

std::optional<int64_t> ConstantPropagation::foldUnary(Op op, int64_t a) const {
    switch (op) {
        case Op::NEG_R: return -a;
        case Op::NOT_R: return ~a;
        case Op::INC_R: return a + 1;
        case Op::DEC_R: return a - 1;
        // Bit counts, taken from the shared definitions rather than re-derived here.
        // A fold that disagreed with the interpreter's arm about LZCNT(0) would make
        // a constant-argument `bits.ilog2` differ from a runtime one, which is the
        // divergence class the width helpers next to these were extracted for.
        // `bits.phorm` lowers ilog2 / ctz / popcount through `#asm`, so foldAsmBlock
        // is the main caller, but a vectorizer's TZCNT_RR on a constant folds here too.
        case Op::LZCNT_RR:  return lzcnt64(static_cast<uint64_t>(a));
        case Op::TZCNT_RR:  return tzcnt64(static_cast<uint64_t>(a));
        case Op::POPCNT_RR: return popcnt64(static_cast<uint64_t>(a));
        default: return std::nullopt;
    }
}

std::optional<int64_t> ConstantPropagation::foldAsmBlock(
    const Instruction& instr, const Function& fn,
    const std::function<std::optional<int64_t>(VReg)>& resolve,
    VReg& outVreg, uint8_t& outWidth) const {
    // EVERY exit below says why. A fold with a dozen silent declines is a fold nobody
    // can debug: the interesting question in practice is never "did it fire" (the IR
    // shows that) but "why not on MY block", and without this the only way to answer
    // is to re-read the pass. Same reason `phorm_actor_invoke_frame_dtor` traces its
    // skip arm, and the same correction this pass's const-branch fold already took.
    auto decline = [&](const char* why) -> std::optional<int64_t> {
        CFG_DEBUG_PRINT("ConstProp", "  asm-fold DECLINE fn=%s: %s\n",
                        fn.name.c_str(), why);
        return std::nullopt;
    };

    static const bool foldAsmOn = kFoldConstAsm.asBool();
    if (!foldAsmOn) return decline("fold-const-asm=0");
    if (instr.op != Op::ASM_BLOCK) return std::nullopt;   // not the shape; no trace
    const AsmBlockPayload* plp = fn.asmPayloadOf(instr);
    if (!plp) return decline("payload index out of range");
    const AsmBlockPayload& pl = *plp;

    CFG_DEBUG_PRINT("ConstProp",
        "  asm-fold TRY fn=%s: %zu instrs, in=%zu gpr/%zu xmm, out=%zu gpr/%zu xmm,"
        " clobGPR=0x%04x flags=%d pin=%d memR=%zu memW=%zu\n",
        fn.name.c_str(), pl.instructions.size(),
        pl.inputVregsGPR.size(), pl.inputVregsXMM.size(),
        pl.outputVregsGPR.size(), pl.outputVregsXMM.size(),
        pl.clobbers.fileMask(RegCls::Gpr), (int)pl.clobberFlags, (int)pl.isPinMode,
        pl.memReadRanges.size(), pl.memWriteRanges.size());

    // GPR-ONLY, ONE OUTPUT. Not a fundamental limit, a scoping one: an XMM lattice
    // needs a 128-bit value type where these primitives are int64_t, and a
    // multi-output block cannot become one MOV_RI. Both bail rather than
    // half-handling, since a wrong fold here would be silent at runtime.
    if (pl.pinned().fileMask(RegCls::Vec) != 0)
        return decline("XMM in the masks (GPR-only for now)");
    if (!pl.inputVregsXMM.empty() || !pl.outputVregsXMM.empty())
        return decline("XMM operands (GPR-only for now)");
    if (pl.outputVregsGPR.size() != 1 || pl.outputPhysGPR.size() != 1 ||
        pl.outputWidthGPR.size() != 1)
        return decline("not exactly one GPR output");
    // Its result must be a function of its register inputs alone: the shared purity
    // test (pin mode, memory ranges, memory-touching or impure instructions).
    const char* impure = nullptr;
    if (!InstrAccess::asmBlockIsPure(pl, &impure)) return decline(impure);

    // The lattice: one slot per GPR physreg. Seeded ONLY from the declared inputs, so
    // a register the body reads without declaring it stays unknown and bails --
    // reading an undeclared register is already undefined for `#asm`, and inventing a
    // value for it is how a fold produces an answer the runtime never would.
    std::optional<int64_t> regs[x64::NUM_GPRS];
    for (size_t i = 0; i < pl.inputVregsGPR.size() && i < pl.inputPhysGPR.size(); ++i) {
        const uint8_t phys = pl.inputPhysGPR[i];
        if (phys >= x64::NUM_GPRS) return decline("input physreg out of range");
        auto c = resolve(fn.regOf(VRegId{static_cast<uint32_t>(pl.inputVregsGPR[i])}));
        if (!c) {
            CFG_DEBUG_PRINT("ConstProp",
                "  asm-fold DECLINE fn=%s: input v%d (phys%u) is not a constant\n",
                fn.name.c_str(), pl.inputVregsGPR[i], (unsigned)phys);
            return std::nullopt;
        }
        CFG_DEBUG_PRINT("ConstProp", "  asm-fold   seed phys%u = %lld (from v%d)\n",
                        (unsigned)phys, (long long)*c, pl.inputVregsGPR[i]);
        regs[phys] = *c;
    }

    for (const EncoderInstruction& e : pl.instructions) {
        // The payload instruction as a compiler instruction, so the shared classifiers
        // can read it -- the interpreter's ASM_BLOCK arm does the same to reach
        // `executeInstr`. Compiler-only fields stay default; a pure register op touches
        // none of them.
        const Instruction in = fromEncoder(e);

        const VReg d = InstrAccess::getDef(in);
        if (!x64::isPhysicalIndex(d)) {
            CFG_DEBUG_PRINT("ConstProp",
                "  asm-fold DECLINE fn=%s: def is not a GPR physreg in %s\n",
                fn.name.c_str(), renderInstr(in).c_str());
            return std::nullopt;
        }

        VRegList uses;
        InstrAccess::getUses(in, uses);
        int64_t vals[2] = {0, 0};
        size_t nvals = 0;
        const char* unknownWhy = nullptr;
        for (VReg u : uses) {
            if (u == NO_REG) continue;
            if (x64::isVirtualReg(u)) { unknownWhy = "reads a vreg"; break; }
            if (!regs[hwIndex(u)]) { unknownWhy = "reads an undeclared/unknown physreg"; break; }
            if (nvals >= 2) { unknownWhy = "more than two register uses"; break; }
            vals[nvals++] = *regs[hwIndex(u)];
        }
        if (unknownWhy) {
            CFG_DEBUG_PRINT("ConstProp", "  asm-fold DECLINE fn=%s: %s in %s\n",
                            fn.name.c_str(), unknownWhy, renderInstr(in).c_str());
            return std::nullopt;
        }

        // The same three primitives in the same order the main loop uses, so the
        // ARITHMETIC is single-sourced. Only the shape dispatch is repeated, and a
        // shape reaching the wrong primitive yields nullopt rather than a wrong value.
        std::optional<int64_t> res;
        if (nvals == 2) {
            res = foldBinary(in.op, vals[0], vals[1], in.size);
        } else if (nvals == 1) {
            res = foldUnary(in.op, vals[0]);
            if (!res) res = foldBinaryRI(in.op, vals[0], in.imm, in.size);
        }
        if (!res) {
            CFG_DEBUG_PRINT("ConstProp",
                "  asm-fold DECLINE fn=%s: no fold for %s (%zu const uses)\n",
                fn.name.c_str(), renderInstr(in).c_str(), nvals);
            return std::nullopt;
        }
        regs[hwIndex(d)] = narrowToWidth(*res, in.size, (in.flags & FLAG_SIGNED) != 0);
        CFG_DEBUG_PRINT("ConstProp", "  asm-fold   step %s -> phys%u = %lld\n",
                        renderInstr(in).c_str(), d.num(), (long long)*regs[hwIndex(d)]);
    }

    const uint8_t phys = pl.outputPhysGPR[0];
    if (phys >= x64::NUM_GPRS) return decline("output physreg out of range");
    if (!regs[phys]) {
        CFG_DEBUG_PRINT("ConstProp",
            "  asm-fold DECLINE fn=%s: body never wrote the declared output phys%u\n",
            fn.name.c_str(), (unsigned)phys);
        return std::nullopt;
    }
    const VReg outV = fn.regOf(VRegId{static_cast<uint32_t>(pl.outputVregsGPR[0])});
    if (!x64::isVirtualReg(outV))
        return decline("output vreg is not a virtual register");

    outVreg = outV;
    outWidth = pl.outputWidthGPR[0];
    // The DECLARED output width, honoured exactly as the marshal-out move honours it:
    // `out(dl, r)` reads ONE byte, and handing back the 64-bit value would reintroduce
    // the stale-upper-bits miscompile that width field exists to prevent.
    const int64_t folded = narrowUnsigned(*regs[phys], outWidth);
    CFG_DEBUG_PRINT("ConstProp",
        "  asm-fold OK fn=%s: phys%u = %lld (width %u), out vreg v%d\n",
        fn.name.c_str(), (unsigned)phys, (long long)folded, (unsigned)outWidth, static_cast<int>(outV.num()));
    return folded;
}

