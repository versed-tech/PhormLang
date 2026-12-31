#include <transphorm/cfg/transforms/loop_vectorize.h>

#include <inphorm/avx_predicate.h>   // the branch compare's lane mask (predicated bodies)
#include <inphorm/encoder_instruction.h>   // kEvexZeroing: the masked tail's loads
#include <inphorm/instr_table.h>   // maskLaneBytes: the masked tail's sum updates
#include <inphorm/ir_ops.h>       // opToString, isCmovccRR
#include <inphorm/mem_access.h>   // isMemLoad / isMemStore
#include <inphorm/vreg.h>         // kXmmBytes, kYmmBytes
#include <inphorm/vreg_map.h>

#include <platphorm/flat_map.h>

#include <transphorm/callable_registry.h>   // CallableInfo::purity: a lane call's callee writes nothing
#include <transphorm/cfg_pass_timer.h>   // LoopVec::* phase attribution under PHORM_TIMINGS_DETAIL
#include <transphorm/field_tag.h>   // fieldTagOfWidth: a widened access keeps its field
#include <transphorm/global_at.h>        // an arm's gather inside its global
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ir_operand_shape.h>   // operandShape: which slots are XMM operands
#include <transphorm/mem_operand.h>   // isAggregateMemOp
#include <transphorm/op_registry.h>   // OpRegistry::PHI, jccToCmovcc, ucomisJccPredicate
#include <transphorm/phorm_flags.h>   // kTraceLoopVec / kLoopVectorize
#include <transphorm/pool_table.h>    // a filter's pack table
#include <transphorm/target_isa.h>    // targetIsa(): chooseVectorWidth's bits, sraQwords' level

#include <transphorm/cfg/analyses/affine_iv.h>
#include <transphorm/cfg/analyses/arm_tree_match.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/memory_location.h>   // accessClassOf / accessesSeparated
#include <transphorm/cfg/analyses/memory_ssa.h>        // a local buffer's escape (touchesPromotableLocal)
#include <transphorm/cfg/analyses/mention_index.h>     // the blocks naming a value (live-outs)
#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analyses/scev_expander.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>
#include <transphorm/cfg/transforms/loop_copy.h>         // cloneAsBoundedPrefix: a sentinel loop's scalar first trips
#include <transphorm/cfg/transforms/loop_invariance.h>   // instrInvariantInLoop
#include <transphorm/cfg/transforms/loop_unroll.h>      // fullUnrollTakes / fullUnrollNeverTakes
#include <transphorm/cfg/transforms/reg_budget.h>       // the outer nest's interleave budget
#include <transphorm/cfg/transforms/vec_build.h>         // vop, packedOf, packedMoveOf, hasZmmForm
#include <transphorm/cfg/verify.h>         // phorm_verify::enabled (MentionIndex::checkCovers)
#include <transphorm/cfg/vreg_minter.h>
#include <transphorm/cfg/ymm_legacy.h>   // firstStayingLegacyInYmm: whether a vector loop's exit cleans

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

// The widths this file builds at, by meaning. kLoopVecBytes is the
// vector a widened loop computes in, a ymm today: the readers P3's width-64 maps make the plan's
// width. kYmmBytes is a shape built on AVX2's two 128-bit lanes (gathers, groups of three, the
// lane folds), which stays a ymm. kXmmBytes is an xmm or one 128-bit half; kDwordBits a dword's
// bits in a vector shift or a lane's high half.
constexpr uint8_t kLoopVecBytes = kYmmBytes;
constexpr int kDwordBits = 32;

Flag kLoopVecCheckTripCap{"loop-vectorize-check-trip-cap", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                          "an overlap check of a constant-trip loop asks only the distance the whole trip covers when that is less than the vector window"};
Flag kLoopVecSplitChecks{"loop-vectorize-split-checks", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                         "an overlap check whose pairs of accesses conflict at far-apart distances refuses each range by itself; =0 refuses everything from the lowest to the highest"};
Flag kLoopVecMergeChecks{"loop-vectorize-merge-checks", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                         "the distances an overlap check refuses for two pointers into different objects are asked as one range first, each by itself only inside it; =0 asks each on every entry"};
Flag kLoopVecGlobalNames{"loop-vectorize-global-names", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                         "a global's address is one value wherever it is made: its rows' constant distances need no overlap check, and an outer nest over it widens; =0 takes each address instruction for a pointer of its own"};
Flag kLoopVecDirectionalChecks{"loop-vectorize-directional-checks", FlagTier::Tuning, CacheImpact::ModuleOutput, false,
                               "an overlap check of two same-size unit-stride accesses in one block refuses only the distance at which the later access reaches ahead of the earlier one (LLVM's diff check); =0 refuses both directions"};
// On: measured 2026-12-21 (beast, Zen 5, run-time trips): ten doubles added into a row the next
// call reloads took 3.4 ns at 256 bits against 7.3 with the 512-bit masked tail; twelve with
// nothing reloaded, 3.4 against 3.4.
Flag kLoopVecShortTrip256{"loop-vectorize-short-trip-256", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                          "a loop whose constant trip is under four 512-bit vectors and not whole ones runs at 256 bits; =0 takes 512 whenever every op has the form"};
Flag kLoopVecEpilogue{"loop-vectorize-epilogue", FlagTier::Tuning, CacheImpact::ModuleOutput, false,
                      "the scalar loop a 512-bit loop with no masked tail resumes in is planned again at 256 bits, one part (LLVM's epilogue vectorization)"};
// Off: measured 2026-12-04 (beast, 8 rounds, one binary) the range on every single window costs
// more than the false hits it saves: memchr_short +42.6% and early_exit_scan +59.5% at 256 bits,
// memchr_short +32.8% against the raw test's +17.3% at 512.
Flag kLoopVecRangeInWindow{"loop-vectorize-range-in-window", FlagTier::Tuning, CacheImpact::ModuleOutput, false,
                           "a grouped find-first loop's single windows test only the lanes of [init, bound); =0 tests them raw and drops a hit outside the range in the exit check"};
// On: measured 2026-12-04 (beast, 8 rounds, one binary, 512 against raw 256): memchr_short -11.3%
// (raw 512 +18.8%), early_exit_scan -7.5% (raw -10.7%), memchr_scalar -37.6% (raw -40.0%).
Flag kLoopVecMaskedFirstWindow{"loop-vectorize-masked-first-window", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                               "at 512 bits a counted, grouped find-first loop tests its first window at `init` itself, its loads masked to the lanes below the bound (fault-suppressed), then aligned windows from the next one up"};
// Off: measured 2026-12-21 (beast, Zen 5, 8 alternating rounds, one binary). The sum's add chain
// bounds the loop at either width, so lanes that only carry loaded values to an extract are
// overhead: a vec3 array summed per field (a group of three put in element order, then twelve
// extracts a vector) ran 3.89 / 11.14 / 459 ns widened against 2.85 / 6.32 / 361 scalar at
// n = 8 / 24 / 1000; a plain `s += x[i]` 2.42 / 3.03 / 346.5 against 2.02 / 2.95 / 345.7. A
// sum whose term the lanes compute (a dot product: 3.15 against 5.23 at n = 24) stays widened.
Flag kLoopVecOrderedLoadSums{"loop-vectorize-ordered-load-sums", FlagTier::Tuning, CacheImpact::ModuleOutput, false,
                             "widen a loop that only adds loaded floating-point values into sums kept in order (no lane arithmetic, no store); =0 leaves it the scalar loop"};
Flag kLoopVecExitAtHit{"loop-vectorize-exit-at-hit", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                       "a find-first vector loop hands the scalar loop the iteration of the window's first hit; =0 hands it the window's first element, to walk up to the hit"};
Flag kLoopVecWidePartIndex{"loop-vectorize-wide-part-index", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                           "a vector loop's part k takes its widened index as part 0's plus k*VF at 64 bits; =0 re-extends the 4-byte `iv + k*VF` in every part. Default ON"};
Flag kLoopVecWideIvIndex{"loop-vectorize-wide-iv-index", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                         "an extension of the IV plus a constant that SCEV keeps in range is the vector body's 64-bit `ext(viv)` plus that constant; =0 clones the narrow sum and its extension"};
Flag kLoopVecWideGroupIndex{"loop-vectorize-wide-group-index", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                            "a find-first group's window k takes its widened index as window 0's plus k*VF at 64 bits"};
Flag kLoopVecMaskedTail{"loop-vectorize-masked-tail", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                        "a 512-bit map or reduction runs the elements its vector loop leaves (and a trip shorter than one vector iteration) as masked vector iterations, GCC's masked epilogue, not the scalar loop; =0 keeps the scalar loop"};
Flag kLoopVecFullTail{"loop-vectorize-full-tail", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                      "where no masked tail runs, a map of several parts runs the whole vectors its vector loop leaves one part at a time before the scalar loop (a 98-byte to_lower: three 32-byte vectors, not one 64-byte step and 34 scalar bytes); =0 sends them all to the scalar loop"};
Flag kLoopVecHalfTail{"loop-vectorize-half-tail", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                      "a full-vector tail of eight lanes or more ends in one half-width vector where that many elements are left (a 31-byte to_lower: 16 bytes at once, then 15); =0 leaves them to the scalar loop"};
Flag kLoopVecZeroSelect{"loop-vectorize-zero-select", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                        "at 256 bits, a widened select with a zero arm is the other arm ANDed with the mask (`c ? d : 0`: vpand, one uop where vpblendvb is several on Intel); =0 blends"};
Flag kLoopVecFlipFold{"loop-vectorize-flip-fold", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                      "at 256 bits, the sign flip an unsigned lane compare needs goes into the add or subtract of a loop constant that made the value (`(x - k) ^ sign` is `x - (k ^ sign)`); =0 flips in the loop"};
Flag kLoopVecScalarFirst{"loop-vectorize-scalar-first", FlagTier::Tuning, CacheImpact::ModuleOutput, 16,
                         "a sentinel search (no trip count: a strlen) runs up to this many iterations as a scalar loop before its vector loop's windows, so a short one never pays for them; 0 goes straight to the windows"};
Flag kLoopVecShortSearch{"loop-vectorize-short-search", FlagTier::Tuning, CacheImpact::ModuleOutput, 8,
                         "a find-first loop bounded by an unsigned count runs scalar when it is entered for fewer iterations than this: its windows' set-up costs more; 0 asks nothing"};
Flag kLoopVecUnsignedSearch{"loop-vectorize-unsigned-search", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                            "a find-first loop bounded by an unsigned 64-bit count (`for 0..n` of a size_t) tests whole windows, as one with a signed bound does; =0 leaves it scalar"};

Flag kLoopVecFilter{"loop-vectorize-filter", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                    "a loop that keeps some of its elements (`if (p) { out[k] = x; ++k; }`) packs each vector's kept lanes and stores them at k under their own mask; =0 leaves it scalar"};
Flag kLoopVecCounts{"loop-vectorize-counts", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                    "a count of the elements a condition holds of (`if (a[i] == t) { ++n; }`) compares at the elements' width and adds each vector's POPCNT to a scalar n of any width; =0 leaves it to the lanes' own sums"};

static std::mutex g_loopVecReportsMu;
static std::vector<LoopVecReport> g_loopVecReports;

std::vector<LoopVecReport> takeLoopVecReports() {
    std::lock_guard<std::mutex> lock(g_loopVecReportsMu);
    std::vector<LoopVecReport> out;
    out.swap(g_loopVecReports);
    return out;
}

// What one access moves: the element its opcode loads or stores.
enum class VecElem { F64, F32, Int, Other };

// A register copy with a source: GPR or FP move (an FP add copies its left operand first:
// `movss x69, x61 ; addss x70, x69, x68`, so a copy is no member code of its own).
static bool isBodyRegCopy(const Instruction& in) {
    return (in.op == Op::MOV_RR || in.op == Op::COPY || isFpRegMove(in.op)) && in.rs1 != NO_REG;
}

// `v` followed back through the body's register copies (at most 16) to the value it copies.
static VReg throughBodyCopies(VReg v, const DefInstrMap& defIns,
                              const FlatSet<const Instruction*>& inBody) {
    for (int k = 0; k < 16; ++k) {
        const Instruction* d = defInstrOf(defIns, v);
        if (!d || !inBody.count(d) || !isBodyRegCopy(*d)) break;
        v = d->rs1;
    }
    return v;
}

// A 4-byte integer load an i32 lane takes: a plain `mov`, or the `movsxd` an `int` loads as.
static bool isDwordLoad(const Instruction& in) {
    return (in.op == Op::MOV_RM || in.op == Op::MOVX_RM) && in.size == 4;
}

static VecElem elemOf(Op op) {
    switch (op) {
        case Op::MOVSD_RM: case Op::MOVSD_MR:
        case Op::ADDSD_RM: case Op::SUBSD_RM: case Op::MULSD_RM: case Op::DIVSD_RM:
        case Op::ADDSD_RM_MEM: case Op::SUBSD_RM_MEM: case Op::MULSD_RM_MEM: case Op::DIVSD_RM_MEM:
            return VecElem::F64;
        case Op::MOVSS_RM: case Op::MOVSS_MR:
        case Op::ADDSS_RM: case Op::SUBSS_RM: case Op::MULSS_RM: case Op::DIVSS_RM:
        case Op::ADDSS_RM_MEM: case Op::SUBSS_RM_MEM: case Op::MULSS_RM_MEM: case Op::DIVSS_RM_MEM:
            return VecElem::F32;
        case Op::MOV_RM: case Op::MOVX_RM: case Op::MOV_MR: case Op::MOV_MI: return VecElem::Int;
        default: return VecElem::Other;
    }
}

// How an integer op widens at element width `bytes` (1, 2, 4 or 8): `packed` over operands `a`
// and `b`, each the scalar's rs1, its rs2, its immediate (broadcast), or the constant `k`
// (NEG is 0 - x, NOT x ^ -1, INC / DEC x +- 1). A shift by an immediate keeps it as the
// packed op's count (`shift`). A compare has no packed op: it only sets the flags a select
// reads, and `a` / `b` are what the mask compares. A multiply only at i16 and i32 (AVX2 has no
// VPMULLQ). An arithmetic right shift of i64 (`sraq`: AVX2 has no VPSRAQ) is the logical shift
// with the sign mask (VPCMPGTQ against zero) shifted into the vacated top bits. A rotate by an
// immediate (`rot`: AVX2 has no packed rotate) is the two shifts' OR, `packed` the left one.
// Narrow lanes (`bytes` 1 or 2) take the compares and the ops whose result's low `bytes` read only
// their operands' own: add, sub, the bit logic, and of words a multiply and a left shift (x86 has
// neither for bytes). Such an op computes the lane at any width; its bits above the lane are no
// lane's. A right shift of words brings bits in from above: narrowShiftOf.
struct IntLaneForm {
    enum class Src { Rs1, Rs2, Imm, Const };
    Op packed = OpRegistry::NOP;
    Src a = Src::Rs1, b = Src::Rs2;
    int64_t k = 0;
    bool shift = false;
    bool sraq = false;
    bool rot = false;
};

static bool intLaneFormOf(const Instruction& in, uint8_t bytes, IntLaneForm& f) {
    using S = IntLaneForm::Src;
    if (bytes == 1) switch (in.op) {
        case Op::ADD_RR: case Op::ADD_RI: case Op::SUB_RR: case Op::SUB_RI:
        case Op::AND_RR: case Op::AND_RI: case Op::OR_RR: case Op::OR_RI: case Op::XOR_RR: case Op::XOR_RI:
        case Op::NEG_R: case Op::NOT_R: case Op::INC_R: case Op::DEC_R:
        case Op::CMP_RR: case Op::CMP_RI:
            break;
        default: return false;
    }
    const Op add = packedIntOf(Op::ADD_RR, bytes), sub = packedIntOf(Op::SUB_RR, bytes),
             mul = packedIntOf(Op::IMUL_RR, bytes);
    auto form = [&](Op packed, S a, S b, int64_t k) {
        f = {packed, a, b, k, false, false, false};
        return true;
    };
    switch (in.op) {
        case Op::ADD_RR:  return form(add, S::Rs1, S::Rs2, 0);
        case Op::ADD_RI:  return form(add, S::Rs1, S::Imm, 0);
        case Op::SUB_RR:  return form(sub, S::Rs1, S::Rs2, 0);
        case Op::SUB_RI:  return form(sub, S::Rs1, S::Imm, 0);
        case Op::IMUL_RR: return mul != OpRegistry::NOP && form(mul, S::Rs1, S::Rs2, 0);
        case Op::IMUL_RI: return mul != OpRegistry::NOP && form(mul, S::Rs1, S::Imm, 0);
        case Op::AND_RR:  return form(Op::VPAND_RR, S::Rs1, S::Rs2, 0);
        case Op::AND_RI:  return form(Op::VPAND_RR, S::Rs1, S::Imm, 0);
        case Op::OR_RR:   return form(Op::VPOR_RR, S::Rs1, S::Rs2, 0);
        case Op::OR_RI:   return form(Op::VPOR_RR, S::Rs1, S::Imm, 0);
        case Op::XOR_RR:  return form(Op::VPXOR_RR, S::Rs1, S::Rs2, 0);
        case Op::XOR_RI:  return form(Op::VPXOR_RR, S::Rs1, S::Imm, 0);
        case Op::NEG_R:   return form(sub, S::Const, S::Rs1, 0);
        case Op::NOT_R:   return form(Op::VPXOR_RR, S::Rs1, S::Const, -1);
        case Op::INC_R:   return form(add, S::Rs1, S::Const, 1);
        case Op::DEC_R:   return form(sub, S::Rs1, S::Const, 1);
        case Op::TEST_RR: return form(Op::VPAND_RR, S::Rs1, S::Rs2, 0);
        case Op::TEST_RI: return form(Op::VPAND_RR, S::Rs1, S::Imm, 0);
        case Op::CMP_RR:  return form(OpRegistry::NOP, S::Rs1, S::Rs2, 0);
        case Op::CMP_RI:  return form(OpRegistry::NOP, S::Rs1, S::Imm, 0);
        case Op::SHL_RI: case Op::SHR_RI: case Op::SAR_RI:
            // A count of 0 leaves the flags; one of the width or more is masked by the scalar
            // shift and saturates the packed one.
            if (in.imm <= 0 || in.imm >= 8 * bytes) return false;
            {
                const bool sraq = in.op == Op::SAR_RI && bytes == 8;
                form(packedShiftImmOf(sraq ? Op::SHR_RI : in.op, bytes), S::Rs1, S::Imm, 0);
                f.sraq = sraq;
            }
            f.shift = true;
            return true;
        case Op::ROL_RI: case Op::ROR_RI:
            // At the lane's own width only: the bits a narrower rotate wraps are not the lane's.
            if (in.operandBytes() != bytes || in.imm <= 0 || in.imm >= 8 * bytes) return false;
            form(packedShiftImmOf(Op::SHL_RI, bytes), S::Rs1, S::Imm, 0);
            f.shift = true;
            f.rot = true;
            return true;
        default: return false;
    }
}

// Integer selects. A CMOVcc whose flags come from lane data is a blend on a per-lane mask. The
// flag source is a compare (`cmp a, b`), a test (`test a, b`: the flags of a & b), or a
// lane op whose result sets them (`neg`, `add`, ...: the flags of that result, R).
// Or an FP compare of FP lanes (`ucomis a, b`) only selects read (VecPlan::fpSelCmps): its
// mask is VCMPPD / PS on the predicate each select's condition names.
enum class LaneFlags { Cmp, Test, Result, Fp };

static LaneFlags laneFlagsOf(Op src) {
    switch (src) {
        case Op::CMP_RR: case Op::CMP_RI: return LaneFlags::Cmp;
        case Op::TEST_RR: case Op::TEST_RI: return LaneFlags::Test;
        case Op::UCOMISD_RR: case Op::UCOMISS_RR: return LaneFlags::Fp;
        default: return LaneFlags::Result;
    }
}

// A flag source a select can read per lane: a compare, a test, or a lane op whose flags
// are its result's -- not a multiply (IMUL leaves SF and ZF undefined) or a shift (whose
// flags also hold the bit shifted out).
// An extension a bit lane of `laneBytes` passes unchanged: from at least that width (a
// MOVX_RR's size is its source's, unset 4), so the lane's bits are the source's.
bool bitLaneIdentityExt(const Instruction& in, uint8_t laneBytes) {
    return in.op == Op::MOVX_RR && (in.size == 0 ? 4 : in.size) >= laneBytes;
}

// The CMOVcc of a SETcc's condition, or NOP: `setcc rd` is `cmovcc` between 0 and 1.
Op setccAsCmovcc(Op setcc) {
    switch (setcc) {
        case Op::SETE_R:  return Op::CMOVE_RR;
        case Op::SETNE_R: return Op::CMOVNE_RR;
        case Op::SETL_R:  return Op::CMOVL_RR;
        case Op::SETLE_R: return Op::CMOVLE_RR;
        case Op::SETG_R:  return Op::CMOVG_RR;
        case Op::SETGE_R: return Op::CMOVGE_RR;
        case Op::SETB_R:  return Op::CMOVB_RR;
        case Op::SETBE_R: return Op::CMOVBE_RR;
        case Op::SETA_R:  return Op::CMOVA_RR;
        case Op::SETAE_R: return Op::CMOVAE_RR;
        default: return OpRegistry::NOP;
    }
}

static bool laneFlagSource(const Instruction& in, uint8_t bytes) {
    IntLaneForm f;
    return intLaneFormOf(in, bytes, f) && !f.shift && in.op != Op::IMUL_RR && in.op != Op::IMUL_RI;
}

// The mask a CMOVcc blends on, and whether it picks rs1 where the mask is set (`swap`)
// rather than rs2. From a compare of A and B: Gt is A > B, Lt is B > A (VPCMPGT either
// way round), Eq, and their unsigned forms, which compare with the sign bits flipped.
// From a test or a result R: Zero is R == 0, Sign is R's sign bit, already a mask. From an FP
// compare: Fp, the lanes where `pred` holds of its operands.
enum class LaneMask { Gt, Lt, UGt, ULt, Eq, Zero, Sign, Fp };
struct LaneCond {
    LaneMask mask;
    bool swap;
    AvxPred pred = AvxPred::FALSE_OQ;
};

// The FP bit logic a scalar compare's masks combine with (`a && b` of two VCMPSD masks), its
// k-mask twin at 512 (kLogicOf), and the FP blend on such a mask.
static bool isFpMaskLogic(Op op) {
    return op == Op::ANDPD_RR || op == Op::ANDNPD_RR || op == Op::ORPD_RR || op == Op::XORPD_RR ||
           op == Op::ANDPS_RR || op == Op::ANDNPS_RR || op == Op::ORPS_RR || op == Op::XORPS_RR;
}

// Whether FP value `s` is a select's mask: a scalar FP compare's, or the FP logic of two such, read
// off its defs through copies. In the loop or out of it (a compare that does not vary, hoisted).
static bool isFpMaskValue(VReg s, const DefInstrMap& defIns, int depth) {
    const Instruction* d = s == NO_REG || depth > 8 ? nullptr : defInstrOf(defIns, s);
    if (!d) return false;
    if (d->op == Op::VCMPSD_RRRI || d->op == Op::VCMPSS_RRRI) return true;
    if (d->op == Op::COPY || isFpRegMove(d->op)) return isFpMaskValue(d->rs1, defIns, depth + 1);
    return isFpMaskLogic(d->op) && isFpMaskValue(d->rs1, defIns, depth + 1) && isFpMaskValue(d->rs2, defIns, depth + 1);
}

static Op kLogicOf(Op op) {
    switch (op) {
        case Op::ANDPD_RR: case Op::ANDPS_RR:   return Op::KANDQ_KKK;
        case Op::ANDNPD_RR: case Op::ANDNPS_RR: return Op::KANDNQ_KKK;   // rd = ~rs1 & rs2, as KANDNQ
        case Op::ORPD_RR: case Op::ORPS_RR:     return Op::KORQ_KKK;
        case Op::XORPD_RR: case Op::XORPS_RR:   return Op::KXORQ_KKK;
        default: throw std::logic_error(std::string("kLogicOf: ") + opToString(op) + " is no FP mask logic");
    }
}

static bool isFpBlendV(Op op) { return op == Op::VBLENDVPD_RR || op == Op::VBLENDVPS_RR; }

// FP logic of a compare's mask and a value that is a select against zero: `and v, m` is v where m
// holds, `andn m, v` (~m & v) v where it does not. Which operand is the mask, given which are
// masks (`k1`, `k2`): the value's lanes are kept where the mask holds (1) or does not (0), or -1
// for none of these (two masks, two values, OR / XOR, or `andn v, m`, a complemented value).
static int kMaskedZeroSide(Op op, bool k1, bool k2) {
    if (k1 == k2) return -1;
    if (op == Op::ANDPD_RR || op == Op::ANDPS_RR) return 1;
    if ((op == Op::ANDNPD_RR || op == Op::ANDNPS_RR) && k1) return 0;
    return -1;
}

static bool laneCondOf(Op cmov, LaneFlags src, LaneCond& c) {
    if (src == LaneFlags::Fp) {   // the predicate that holds where the condition's Jcc would be taken
        AvxPred pr;
        if (!ucomisJccPredicate(cmovccToJcc(cmov), pr)) return false;
        c = {LaneMask::Fp, false, pr};
        return true;
    }
    if (src == LaneFlags::Cmp) {
        switch (cmov) {
            case Op::CMOVE_RR:  c = {LaneMask::Eq, false};  return true;
            case Op::CMOVNE_RR: c = {LaneMask::Eq, true};   return true;
            case Op::CMOVG_RR:  c = {LaneMask::Gt, false};  return true;
            case Op::CMOVLE_RR: c = {LaneMask::Gt, true};   return true;
            case Op::CMOVL_RR:  c = {LaneMask::Lt, false};  return true;
            case Op::CMOVGE_RR: c = {LaneMask::Lt, true};   return true;
            case Op::CMOVA_RR:  c = {LaneMask::UGt, false}; return true;
            case Op::CMOVBE_RR: c = {LaneMask::UGt, true};  return true;
            case Op::CMOVB_RR:  c = {LaneMask::ULt, false}; return true;
            case Op::CMOVAE_RR: c = {LaneMask::ULt, true};  return true;
            default: return false;
        }
    }
    switch (cmov) {
        case Op::CMOVE_RR:  c = {LaneMask::Zero, false}; return true;
        case Op::CMOVNE_RR: c = {LaneMask::Zero, true};  return true;
        case Op::CMOVS_RR:  c = {LaneMask::Sign, false}; return true;
        case Op::CMOVNS_RR: c = {LaneMask::Sign, true};  return true;
        default: return false;
    }
}


// `scalar` in every lane of a `width`-byte vector.
static Instruction broadcastOf(ScevExpander& exp, bool f64, VReg scalar, uint8_t width) {
    return broadcastInto(exp.mintVector(width), scalar, f64);
}

// `scalar` in every lane of `laneBytes` (1, 2, 4 or 8) of a `width`-byte vector, appended to
// `out`: an XMM value broadcast, a GPR one (integer lanes, a sum's identity bits) moved across
// first. A byte or word lane takes the GPR's low ones.
static VReg splatOf(ScevExpander& exp, InstrVec& out, int laneBytes, bool gpr, VReg scalar, uint8_t width) {
    const bool wide = laneBytes == 8;
    if (gpr) {
        Instruction mv{wide ? Op::VMOVQ_XR : Op::VMOVD_XR};
        mv.rd = exp.mintVector(kXmmBytes);
        mv.rs1 = scalar;
        mv.size = wide ? 8 : 4;
        out.push_back(mv);
        scalar = mv.rd;
    }
    if (laneBytes >= 4) {
        out.push_back(broadcastOf(exp, wide, scalar, width));
        return out.back().rd;
    }
    Instruction bc{laneBytes == 1 ? Op::VPBROADCASTB_RR : Op::VPBROADCASTW_RR};
    bc.rd = exp.mintVector(width);
    bc.rs1 = scalar;
    bc.size = width;
    out.push_back(bc);
    return bc.rd;
}

// The packed form of scalar FP op `in` into `rd`, at rd's width, its operands through
// `vectorOf`: a compare keeps its predicate (imm), a blend its mask (rs3).
template <typename VectorOf>
static Instruction packedFpOp(const Instruction& in, VReg rd, VectorOf&& vectorOf) {
    const Op packed = packedOf(in.op);
    if (packed == OpRegistry::NOP)
        throw std::logic_error("packedFpOp: the plan admitted " + renderInstr(in) + " but it has no packed form");
    opshape::requireXmmRdRs1(packed, "packedFpOp");
    Instruction v{packed};
    v.rd = rd;
    v.rs1 = vectorOf(in.rs1);
    if (in.rs2 != NO_REG) v.rs2 = vectorOf(in.rs2);   // sqrt and round are unary
    if (in.rs3 != NO_REG) v.rs3 = vectorOf(in.rs3);
    v.imm = in.imm;
    v.size = static_cast<uint8_t>(vecWidth(rd.bytes()));
    v.flags |= in.flags & FLAG_FP_UNFUSED;   // fused as the scalar op is (fp_contract.h)
    return v;
}

// An FP op whose lanes are not the loop's element type (a double compare in an f32 loop
// reads a widened value, which the vector loop does not form).
// The loop-shape checks both vector plans share, each failure a decline: the bound defined
// outside the loop, a dedicated preheader, and a latch that compares the stepped IV (`stepped`,
// through copies) -- itself or the copy of it the latch tests; `latchCmp` is that compare.
static void checkSteppedLatch(LoopInfo* L, const AffineIV& iv, std::vector<std::string>& declines,
                              const Instruction*& latchCmp, VReg& stepped) {
    if (!iv.boundRematChain.empty()) declines.push_back("the bound is defined inside the loop");
    if (loopDedicatedPreheader(L) != iv.preheader) declines.push_back("no dedicated preheader");
    stepped = resolveCopy(L, iv.ivStepped);
    latchCmp = latchIvCompare(L, iv.latch->irBlock, iv.ivStepped);
    if (!latchCmp) declines.push_back("the latch does not compare the stepped IV");
}

static void declineOtherWidthFpOp(const Instruction& in, bool f64, std::vector<std::string>& declines) {
    const Op packed = packedOf(in.op);
    if (packed != OpRegistry::NOP && !packedIsLaneNeutral(packed) && packedIsF64(packed) != f64)
        declines.push_back("an FP op of the other element type (" + renderInstr(in) + ")");
}

// How a float / integer conversion of lane data widens: FP lanes into integer bit lanes
// (`toGpr`) or back, in a loop whose lanes are `laneBytes` wide. An f32 loop: `i32(f)` VCVTTPS2DQ,
// `float(i)` of an i32 VCVTDQ2PS (Packed). An f64 loop's qword lanes: `i32(d)` VCVTTPD2DQ then
// VPMOVZXDQ, as the scalar r32 write zero-extends (F64ToI32); `double(i)` of an i32 in each
// lane's low dword, those dwords packed by VPERMD then VCVTDQ2PD (I32ToF64); `double(i)` of an
// i64, which AVX2 has no packed instruction for, compiler-rt's __floatundidf in the lanes
// (I64ToF64, emitI64ToF64); `float(i)` of an i64 into an f64 loop's four half-width floats
// (halfF32), that double narrowed where it is exact, else a lane at a time (I64ToF32); `i64(d)`
// a lane at a time -- extracted, the scalar conversion, packed (PerLane; LLVM's AVX2 lowering).
enum class LaneCvtKind { None, Packed, F64ToI32, I32ToF64, I64ToF64, I64ToF32, PerLane };
struct LaneCvt {
    LaneCvtKind kind = LaneCvtKind::None;
    bool toGpr = false;
    Op op = OpRegistry::NOP;   // Packed's packed op; PerLane's scalar one
    uint8_t laneBytes = 0;
};
static LaneCvt laneCvtOf(Op op) {
    switch (op) {
        case Op::CVTTSS2SI_R32_RR: return {LaneCvtKind::Packed, true, Op::VCVTTPS2DQ_RR, 4};
        case Op::CVTSI2SS_R32_RR:  return {LaneCvtKind::Packed, false, Op::VCVTDQ2PS_RR, 4};
        case Op::CVTTSD2SI_R32_RR: return {LaneCvtKind::F64ToI32, true, Op::VCVTTPD2DQ_RR, 8};
        case Op::CVTSI2SD_R32_RR:  return {LaneCvtKind::I32ToF64, false, Op::VCVTDQ2PD_RR, 8};
        case Op::CVTTSD2SI_RR:     return {LaneCvtKind::PerLane, true, Op::CVTTSD2SI_RR, 8};
        case Op::CVTSI2SD_RR:      return {LaneCvtKind::I64ToF64, false, Op::CVTSI2SD_RR, 8};
        case Op::CVTSI2SS_RR:      return {LaneCvtKind::I64ToF32, false, Op::CVTSI2SS_RR, 8};
        default:                   return {};
    }
}

// How many high bits of integer `v` are known zero (0 .. 64), read off its def chain: a
// logical right shift, a mask, a zero extension or a narrow load, a constant, and a small add
// on one of those (the leading-zero part of LLVM's computeKnownBits).
static int knownHighZeros(VReg v, const DefInstrMap& defIns, int depth) {
    const Instruction* d = depth > 8 ? nullptr : defInstrOf(defIns, v);
    if (!d) return 0;
    const int ob = d->operandBytes();
    auto clz = [](uint64_t x) { return std::countl_zero(x); };
    switch (d->op) {
        case Op::COPY: case Op::MOV_RR:
            return d->rs1 == NO_REG ? 0 : knownHighZeros(d->rs1, defIns, depth + 1);
        case Op::MOV_RI:
            return clz(ob == 8 ? static_cast<uint64_t>(d->imm) : static_cast<uint32_t>(d->imm));
        case Op::SHR_RI:
            if (ob == 4) return 32 + static_cast<int>(d->imm & 31);
            if (ob != 8) return 0;
            return std::min(64, static_cast<int>(d->imm & 63) + knownHighZeros(d->rs1, defIns, depth + 1));
        case Op::AND_RI:
            if (ob == 4) return 32;
            if (ob != 8) return 0;
            return std::max(d->imm >= 0 ? clz(static_cast<uint64_t>(d->imm)) : 0,
                            knownHighZeros(d->rs1, defIns, depth + 1));
        case Op::AND_RR:
            if (ob != 8) return ob == 4 ? 32 : 0;
            return std::max(knownHighZeros(d->rs1, defIns, depth + 1), knownHighZeros(d->rs2, defIns, depth + 1));
        case Op::MOVX_RR: case Op::MOVX_RM: {
            if (d->hasFlag(FLAG_SIGNED)) return 0;
            // A zero extension's top bits, and its source's below them (`u64(x >> 8)` of a u32).
            const int ext = 64 - 8 * (d->size == 0 ? 4 : d->size);
            return d->op == Op::MOVX_RR ? std::max(ext, knownHighZeros(d->rs1, defIns, depth + 1)) : ext;
        }
        case Op::MOV_RM:
            return d->size == 4 ? 32 : 0;
        case Op::ADD_RI: case Op::INC_R: {
            // x + c with x < 2^(64 - z) and 0 <= c < 2^(64 - z): below 2^(65 - z).
            const int64_t c = d->op == Op::INC_R ? 1 : d->imm;
            const int z = ob == 8 ? knownHighZeros(d->rs1, defIns, depth + 1) : 0;
            return c >= 0 && z >= 2 && static_cast<uint64_t>(c) < (uint64_t(1) << (64 - z)) ? z - 1 : 0;
        }
        default: return 0;
    }
}

// `float(i)` by the 64-bit convert of an i32's value: in a loop of dword lanes the i32 convert
// (VCVTDQ2PS) of the lanes' dwords. The value is one when it is a dword sign-extended (an `int`
// loads as `movsxd`) or `knownHighZeros` shows it under 2^31 (a u32's `float(x >> 8)`
// zero-extends into the 64-bit register first).
// Only a value computed at 32 bits: one made from 64-bit data (`float(u64 >> 40)`) has qword
// lanes, an f64 loop's (I64ToF32), whatever its range.
static bool dwordValueToF32(const Instruction& in, const DefInstrMap& defIns) {
    if (in.op != Op::CVTSI2SS_RR) return false;
    const Instruction* d = defInstrOf(defIns, in.rs1);
    for (int k = 0; k < 8 && d && (d->op == Op::COPY || d->op == Op::MOV_RR) && d->size == 8; ++k)
        d = defInstrOf(defIns, d->rs1);
    if (!d) return false;
    const bool ext4 = (d->op == Op::MOVX_RR || d->op == Op::MOVX_RM) && (d->size == 0 ? 4 : d->size) == 4;
    if (ext4 && d->hasFlag(FLAG_SIGNED)) return true;
    return (ext4 || d->operandBytes() == 4) && knownHighZeros(in.rs1, defIns, 0) >= 33;
}

// laneCvtOf for `in` in a loop of `laneBytes` lanes: dwordValueToF32's in dword lanes is the i32 one.
static LaneCvt laneCvtOf(const Instruction& in, const DefInstrMap& defIns, int laneBytes) {
    if (laneBytes == 4 && dwordValueToF32(in, defIns)) return laneCvtOf(Op::CVTSI2SS_R32_RR);
    return laneCvtOf(in.op);
}

// The bytes a move between the register files carries as a value's bits, FP to GPR (`toGpr`)
// or GPR to FP; 0 for any other op.
static uint8_t bitMoveBytes(Op op, bool& toGpr) {
    toGpr = op == Op::MOVQ_RX || op == Op::MOVD_RX || op == Op::VMOVQ_RX || op == Op::VMOVD_RX;
    if (toGpr) return op == Op::MOVQ_RX || op == Op::VMOVQ_RX ? 8 : 4;
    return gprToXmmLiftBytes(op);
}

// The element an FP value holds, read off its def through copies: 4 a float, 8 a double, 0
// unknown (a phi). `known` answers first for a value whose vector is already made (0 to read on).
int fpValueBytes(VReg s, const DefInstrMap& defIns, const Function& fn,
                        const std::function<int(VReg)>& known, int depth) {
    if (s == NO_REG || depth > 8) return 0;
    if (const int k = known(s); k != 0) return k;
    const Instruction* d = defInstrOf(defIns, s);
    if (!d) {   // a parameter: its recorded type
        const Function::VRegType t = fn.typeOf(s);
        return t.xmm && t.known && (t.bytes == 4 || t.bytes == 8) ? t.bytes : 0;
    }
    switch (d->op) {
        case Op::MOVSS_RM: case Op::CVTSD2SS_RR: case Op::MOVD_XR: case Op::VMOVD_XR: return 4;
        case Op::CVTSI2SS_RR: case Op::CVTSI2SS_R32_RR: return 4;
        case Op::MOVSD_RM: case Op::CVTSS2SD_RR: return 8;
        case Op::CVTSI2SD_RR: case Op::CVTSI2SD_R32_RR: return 8;
        case Op::MOVQ_XR: case Op::VMOVQ_XR: {
            // The width the lift moves is its GPR's: a float materialized from a 64-bit constant
            // (log_special's -inf, IRGen's zero) arrives by movq, so the element is the
            // register's recorded type, 8 only where none is recorded.
            const Function::VRegType t = fn.typeOf(s);
            return t.xmm && t.known && t.bytes == 4 ? 4 : 8;
        }
        default: break;
    }
    if (isFpRegMove(d->op) || d->op == Op::COPY) return fpValueBytes(d->rs1, defIns, fn, known, depth + 1);
    // A select's element is its values', whatever its mask's width (a float picked on a double
    // compare's mask is a scalar `vblendvpd` of floats).
    if (isFpBlendV(d->op)) {
        const int unset = fpValueBytes(d->rs1, defIns, fn, known, depth + 1);
        return unset != 0 ? unset : fpValueBytes(d->rs2, defIns, fn, known, depth + 1);
    }
    // A value or zero, by the logic of a mask and the value, either way round: the value's.
    if (isFpMaskLogic(d->op) && isFpMaskValue(d->rs1, defIns, 0) && !isFpMaskValue(d->rs2, defIns, 0))
        return fpValueBytes(d->rs2, defIns, fn, known, depth + 1);
    const Op packed = packedOf(d->op);
    if (packed == OpRegistry::NOP) return 0;
    if (packedIsLaneNeutral(packed)) return fpValueBytes(d->rs1, defIns, fn, known, depth + 1);   // a sign mask's and / xor
    return packedIsF64(packed) ? 8 : 4;
}

// v1's FP vocabulary: add, sub, mul, div, sqrt, round, fma, the sign-mask and / or / xor
// (register or folded-load form), and the moves that
// carry an FP value. Every other FP-touching op declines the loop by name.
static bool inV1FpVocabulary(Op op) {
    if (op == Op::COPY) return true;
    return packedOf(op) != OpRegistry::NOP || isFpRegMove(op) || elemOf(op) == VecElem::F64 ||
           elemOf(op) == VecElem::F32;
}

static int elemBytes(VecElem e, const Instruction& in) {
    switch (e) {
        case VecElem::F64: return 8;
        case VecElem::F32: return 4;
        case VecElem::Int: return in.size;
        case VecElem::Other: return 0;
    }
    return 0;
}

// The bytes of the one element `in` loads or stores, 0 where it has no scalar element.
static int elementBytes(const Instruction& in) { return elemBytes(elemOf(in.op), in); }

// The alias tag an access carries, as a trace shows it.
static const char* classTag(const Instruction& in) {
    switch (accessClassOf(in)) {
        case MemAccessClass::IntScalar: return "[int]";
        case MemAccessClass::FpScalar:  return "[fp]";
        case MemAccessClass::Unknown:   return "[untagged]";
    }
    return "[?]";
}

// Does `in` compute the same value on every iteration of L, through in-loop defs too?
// instrInvariantInLoop answers for the operands' defs being OUTSIDE L; a constant rebuilt
// in the body (`mov v, imm` then `movq x, v`) is invariant only through its chain. A load,
// a call, a phi or a flag reader (instrInvariantInLoop) ends the chain as variant.
static bool invariantThroughChain(const Instruction& in, const LoopInfo* L, const DefBlockMap& defBlk,
                                  const DefInstrMap& defIns, const Function& fn, int depth) {
    if (depth > 8 || isMemLoad(in.op) || isMemStore(in.op) ||
        InstrAccess::entersOtherCode(in.op) || InstrAccess::hasSideEffects(in.op) ||
        in.op == OpRegistry::PHI || InstrAccess::flagUses(in, fn) != 0)
        return false;
    if (instrInvariantInLoop(in, L, defBlk, fn)) return true;
    VRegList uses;
    InstrAccess::getUses(in, uses);
    for (VReg u : uses) {
        auto blk = defBlk.find(u);
        if (blk == defBlk.end() || !blockInLoop(blk->second, L)) continue;
        const Instruction* def = defInstrOf(defIns, u);
        if (!def || !invariantThroughChain(*def, L, defBlk, defIns, fn, depth + 1)) return false;
    }
    return true;
}

// One memory access of the loop, with its address decomposed in the loop.
struct VecAccess {
    const Instruction* in;
    bool store;
    VecElem elem;
    const Scev* addr;     // byte address, or null
    bool affine;
    int64_t step;         // bytes per iteration when affine
    const Scev* start;    // first-iteration address when affine
};

// The register an address's recurrence in L is scaled by, when the scale is not a constant --
// the stride the vectorizer may speculate is 1. Two shapes: a recurrence whose step holds it
// (`{start,+,bytes * s}<L>`), or a product of a recurrence of L and it (`{0,+,1}<L> * s * 8`:
// this SCEV keeps an invariant factor outside the recurrence, where LLVM folds it into the
// step). s is an invariant register, or its sign or zero extension. LLVM's
// getStrideFromPointer, whose note applies: a profitability heuristic; the caller keeps the
// speculation only if, with s = 1, the address IS a unit-stride stream. NO_REG otherwise.
VReg symbolicStrideOf(ScalarEvolution& sev, const Scev* addr, LoopInfo* L) {
    auto invariantReg = [&](const Scev* s) -> VReg {
        if (s && (s->kind == ScevKind::SExt || s->kind == ScevKind::ZExt)) s = s->operands[0];
        return s && s->kind == ScevKind::Unknown && sev.isLoopInvariant(s, L) ? s->unknownReg : NO_REG;
    };
    // The one invariant register among `ops`, the rest constants or (with `recOk`) a
    // recurrence of L; NO_REG for any other mix.
    auto soleReg = [&](const std::vector<const Scev*>& ops, bool recOk) -> VReg {
        VReg reg = NO_REG;
        bool rec = false;
        for (const Scev* o : ops) {
            if (ScalarEvolution::isConstant(o)) continue;
            if (recOk && o->kind == ScevKind::AddRec && o->loop == L && !rec) { rec = true; continue; }
            const VReg r = invariantReg(o);
            if (r == NO_REG || reg != NO_REG) return NO_REG;
            reg = r;
        }
        return recOk && !rec ? NO_REG : reg;
    };
    VReg found = NO_REG;
    scevExprContains(addr, [&](const Scev* n) {
        if (found != NO_REG) return false;
        if (n->kind == ScevKind::AddRec && n->loop == L && n->step) {
            found = n->step->kind == ScevKind::Mul ? soleReg(n->step->operands, false) : invariantReg(n->step);
        } else if (n->kind == ScevKind::Mul) {
            found = soleReg(n->operands, true);
        }
        return false;
    });
    return found;
}

// An affine access whose step is not its element size.
struct StridedAccess {
    VecAccess a;
    int bytes;
    std::string what;
};

// Whether the members of a group are plain moves an interleave split takes: a pair of f64
// (movsd), f32 (movss), i64 or i32 (an 8- or 4-byte mov) -- the element types widenLoop
// splits with VUNPCKL/HPD (qwords) or VSHUFPS (dwords) -- or three of either (qwords permuted
// and blended, dwords blended then VPERMD), each through a register address the split can
// offset.
static bool interleaveMembers(const StridedAccess& s, const std::vector<const Instruction*>& byLane) {
    auto ok = [&](const Instruction* in) {
        switch (s.a.elem) {
            case VecElem::F64: return s.bytes == 8 && (in->op == Op::MOVSD_RM || in->op == Op::MOVSD_MR);
            case VecElem::F32: return s.bytes == 4 && (in->op == Op::MOVSS_RM || in->op == Op::MOVSS_MR);
            case VecElem::Int:
                if (s.bytes == 8) return (in->op == Op::MOV_RM || in->op == Op::MOV_MR) && in->size == 8;
                return s.bytes == 4 && (isDwordLoad(*in) || (in->op == Op::MOV_MR && in->size == 4));
            case VecElem::Other: return false;
        }
        throw std::logic_error("interleaveMembers: an unknown element kind");
    };
    if (byLane.size() != 2 && byLane.size() != 3) return false;
    for (const Instruction* in : byLane)
        if (!in || !ok(in) || !in->holdsOperand<OpndAddr>()) return false;
    return true;
}

// One pair of accesses' part of an overlap check, on D = d + off (off = oa - ob, d = baseA -
// baseB): with K = VF * element bytes, two unit-stride streams D apart never meet inside one
// vector iteration when |D| >= K, and across vector iterations the scalar order is kept. A
// loop run in P parts reorders accesses up to P vector iterations apart: the window is `width`
// (K, or an invariant point's bytes) plus (P - 1) * the check's sweep. `side` 0 refuses
// |D| < window. A same-size unit-stride pair in one block refuses only one side (LLVM's diff
// check, LoopAccessAnalysis tryToCreateDiffCheck): the vector body keeps each lane's accesses in
// the scalar order, so the pair conflicts only when the LATER access reaches into the window
// ahead of the earlier one -- side +1 (b earlier) refuses D in [0, window), side -1 (a earlier)
// D in (-window, 0]. The side let through is a later access BEHIND the earlier one: a load
// after a store reads a location the store wrote in an earlier lane, or a store after a load
// overwrites one already read, in the scalar order as in the vector's (a robots mass matrix row
// added into its parent's row, which lies before it). D == 0 stays refused, conservatively.
struct OverlapTerm {
    int64_t off;
    int64_t width;
    int side;
};

// The runtime overlap check for one pair of bases: the vector loop is entered only when
// d = baseA - baseB lies outside [dLo, dHi], the union of its terms' refused ranges (each a
// range of d: one sub and one unsigned compare, (d - dLo) <u (dHi - dLo + 1)). settleChecks
// fills dLo / dHi once the part count is known, and gives a pair whose terms' ranges lie far
// apart one check a range; capChecksByTrip may narrow them.
//
// HOISTED (planHoistedChecks): d = baseA - baseB decided outside the loops enclosing this
// one, LLVM's diff checks and hoisted range checks (LoopAccessAnalysis tryToCreateDiffCheck,
// LoopUtils expandBounds). `out` is the outermost loop the decision leaves -- it is made at
// that loop's preheader -- and `loops` how many loops that is. `lo == hi`: d is the same on
// every entry, and the decision is this check's own. Otherwise d takes the values lo .. hi
// (either order) over `out`'s trip, the decision being that all of them lie outside the
// window, which implies the check passes on every entry; failing it, the entry's own check
// decides.
struct OverlapCheck {
    const Scev* baseA;
    const Scev* baseB;
    std::vector<OverlapTerm> terms;
    int64_t sweep;
    int64_t dLo = 0;
    int64_t dHi = -1;
    LoopInfo* out = nullptr;
    int loops = 0;
    const Scev* lo = nullptr;
    const Scev* hi = nullptr;
    // Two streams' bytes per iteration (the larger |step|) and their constant offsets' widest
    // difference: with a constant trip T neither stream reaches past T * stepBytes from its
    // start, so |d| >= T * stepBytes + spread keeps the whole trips apart whatever the window
    // (capChecksByTrip). 0 for a pair of invariant points, which have no trip to cap by.
    int64_t stepBytes = 0;
    int64_t spread = 0;
    // Its place among the plan's checks as settled, before the cap drops any and hoisting
    // reorders them: a loop's epilogue, the same body, settles the same pairs in the same places.
    size_t pair = 0;
};

// Everything the vectorizer decides about one innermost loop, before any edit.
struct VecPlan {
    LoopInfo* L = nullptr;
    std::vector<std::string> declines;   // each one alone keeps the loop scalar
    std::vector<std::string> notes;      // facts that do not decide anything
    // An accepted sentinel loop this round leaves alone: its first trips are to run scalar
    // (ScalarFirst), and it is planned again behind that copy.
    bool scalarFirstPending = false;
    std::vector<OverlapCheck> checks;
    // The first `hoistedChecks` of `checks` are decided outside the enclosing loops, ahead of
    // the rest; `flagOut`, the deepest of their `out` loops, is where their one flag is made.
    size_t hoistedChecks = 0;
    // Neighbours in `checks` on one pair of bases, asked as one range before any of them: outside
    // [dLo, dHi], which covers all of theirs, every one passes; inside, each decides (mergeChecks).
    struct MergedCheck {
        size_t first;
        size_t count;
        int64_t dLo;
        int64_t dHi;
    };
    std::vector<MergedCheck> merged;
    // An epilogue whose checks the zmm loop's imply: that loop's failed-check block, which goes to
    // the scalar loop past the epilogue (dropProvedChecks). Else null, and `checks` are its own.
    BasicBlock* unproved = nullptr;
    LoopInfo* flagOut = nullptr;
    bool f64 = true;
    int vf = 4;
    // The vector the loop computes in (chooseVectorWidth): kLoopVecBytes, or a zmm at
    // vector-width 512 for a shape that has a 512-bit form. vf = vecBytes / the lane element.
    uint8_t vecBytes = kLoopVecBytes;
    bool shortTrip = false;   // 256 bits at a 512-bit target for its trip (shortTripKeeps256)
    // Vectors per vector iteration (choosePartCount): each body instruction is emitted for
    // every part before the next, as LLVM's VPlanUnroll inserts a recipe's parts after it, so
    // a stream's stores are adjacent -- two of them fill one cache line, where a store per
    // stream alternating between lines commits one a cycle. `carriedDistance`: a dependence
    // at a known distance >= VF, safe at this width only, so one part (LLVM interleaves only a
    // loop safe for any width).
    int parts = 1;
    bool carriedDistance = false;
    // An all-integer loop, its lanes `intBytes` (1, 2, 4 or 8) wide. `intData` is
    // its lane data: what flows from the integer data loads and the sums.
    bool intLanes = false;
    uint8_t intBytes = 0;
    bool narrowLanes() const { return intBytes == 1 || intBytes == 2; }
    // A descending loop (IV step -1 under a `>` / `>=` latch): a vector iteration is the VF
    // iterations k .. k-VF+1, lane 0 the lowest address (k-VF+1), every stream stepping down
    // by its element.
    bool descending = false;
    // Every value the IV takes in the loop is non-negative at its width (a signed latch keeps
    // it above a bound >= -1 counting down, or it counts up from a constant >= 0), so a
    // register holding it reads the same zero- or sign-extended: a wider lane may take it.
    bool ivNonNegative = false;
    VRegSet intData;
    // An FP flat sum's lane data (planFlatGroups, under fp-reassociate): the XMM values the
    // body defines. intData's counterpart; flatLane asks the right one.
    VRegSet fpData;
    // An FP loop's BIT LANES: a lane's FP value moved into a GPR as its bits (`bit_cast<u64>`,
    // MOVQ_RX / MOVD_RX at the element's width) and the integer lane ops over such values
    // (intLaneFormOf at that width) -- an exp's `bits(p) + (bits(n + magic) << 52)`. In a
    // vector the move is nothing: the same register read as integer lanes.
    VRegSet bitLanes;
    // The bit lanes that are bools, 0 or 1 a lane: a SETcc's, their copies, and a phi of bools
    // and 0 / 1 constants (`a || b`, `a && b` merged at their join). A compare of one at a wider
    // width than the lanes' (a bool tested as a qword) is the same compare at theirs.
    VRegSet boolLanes;
    // The bit lanes that are truths, zero or not a lane, and only ever tested against zero: the
    // bools, an FP compare's mask moved to a GPR (0 or all ones), and a phi of truths (`a || b`
    // with b's mask tested as a value). A zero test of one at a wider width is the lanes' own.
    VRegSet truthLanes;
    // An FP compare of FP lanes no branch reads, whose flags only bit-lane selects read (the
    // CMOVs if-conversion makes of `info[s] == 0 && d[s] <= 0 ? k : info[s]`): their mask.
    FlatSet<const Instruction*> fpSelCmps;
    // A compare of bit lanes that no branch reads: its flags only selects' (a CMOVcc of bit
    // lanes or invariants after it, a blend on its lane mask, whose result is bit lanes).
    FlatSet<const Instruction*> bitCmps;
    // i32 lanes: the high half of a 64-bit product of a lane and a 32-bit constant, shifted
    // (`imul r64, sext(v), C ; sar r64, k`, k in 32..63 -- division by a constant): each
    // `imul` its shift, widened together as mulhi (vpmuldq / vpmuludq on the even and odd
    // dwords) and a shift by k - 32. The imul makes no vector of its own.
    struct MulHi {
        const Instruction* shift;
        VReg lane;     // the multiplied lane value
        int64_t c;     // the constant
    };
    FlatMap<const Instruction*, MulHi> mulHi;
    // Flat groups (gcc's SLP reduction group, no load permutation): an integer sum over
    // whole interleave groups whose members each compute one expression (`s += p.x * q.x +
    // p.y * q.y + p.z * q.z` over a struct of three ints). The sum does not care which member
    // a lane holds, so a vector iteration reads VF iterations' groups as `flatU` plain
    // vectors (chunk c at +32c bytes), runs member 0's code on each and adds it in. Member
    // 0's loads are `flatLoads`, its value the sum takes `flatRoot`; the other members' code
    // and the adds that combined them are in `dropped`.
    int flatU = 0;
    VReg flatRoot = NO_REG;
    FlatSet<const Instruction*> flatLoads;
    // A group with gaps (`s += a[3i]`: one position of three): the positions present
    // (`flatPresent`, a bit each), the lowest of them the one whose code runs
    // (`flatFirst`); a chunk's lanes at the other positions are masked off before the add,
    // and the scalar loop keeps at least one iteration (emitVectorTrip's leaveOne).
    bool flatGaps = false;
    int flatFirst = 0;
    uint32_t flatPresent = 0;
    // A flat MAP (planFlatMap): every stream a full group of `mapG` elements, and member m's
    // code reading member m alone. A vector iteration's VF groups are then mapG plain vectors
    // (chunk c at +32c bytes), each computed in place with no deinterleave: lane l of chunk
    // c holds member (c VF + l) mod mapG. Members whose code is the same op for op are one
    // class, its lowest member (`mapRep[m]`) the code that runs, once a chunk; an operand
    // that differs between a class's members (`mapMixed`, by the representative's
    // instruction and slot) is a vector of each lane's member's value. A load group is read
    // at the first member the body reads, a store group written at the last (`mapAt`), the
    // value stored the classes' values blended by lane member.
    int mapG = 0;
    std::vector<int> mapRep;
    struct MapValue {
        VReg reg;      // NO_REG: `imm`
        int64_t imm;
    };
    enum class MapSlot { Rs1, Rs2, Imm };
    struct MapMixed {
        MapSlot slot;
        std::vector<MapValue> byMember;   // the class's members' values (others: the rep's)
    };
    FlatMap<const Instruction*, std::vector<MapMixed>> mapMixed;
    struct MapGroup {
        std::vector<const Instruction*> members;   // by member
        bool store;
        // The access cloned for the group's address, and its member: member 0's where its
        // address is computed before the group's moved access (one index for every group,
        // as the scalar loop had), else the moved access itself.
        const Instruction* src;
        int srcMember;
        std::vector<const Instruction*> again;   // a member's second load of its element: its vector too
    };
    std::vector<MapGroup> mapGroups;
    FlatMap<const Instruction*, size_t> mapAt;     // the access a group is moved at -> its group
    FlatSet<const Instruction*> mapCode;           // what runs once a chunk
    // A narrow value in a stream's address (an i16 `a + i`, an int `j + 1` of a second
    // induction) that SCEV cannot keep inside its width: the stream is contiguous only while
    // it does not wrap. Its machine value at the first iteration (`start`, expanded in VP's
    // dominator) moved by `step` an iteration must stay inside `width` over every iteration
    // the vector loop reads -- a check before it, else the scalar loop. A sentinel loop has
    // no trip: there the value must be the IV plus a small constant, which its wrap check
    // already keeps inside.
    // `i32`: a value converted to FP through dword lanes (ivConverts), read as a u32 (`width` 4)
    // or at 64 bits (8): every iteration's must be one an i32 holds.
    struct NarrowIndex {
        VReg value;
        uint8_t width;
        bool sgn;
        const Scev* start;
        int64_t step;
        bool i32;
    };
    std::vector<NarrowIndex> narrow;
    // Each integer extension of the body whose source is the IV plus a constant (the value here)
    // that SCEV keeps inside its width, with the extension's signedness, on the scalar loop --
    // countdown's `ext(k - 16)`. The vector body computes it as `ext(viv) + value + lane 0's
    // offset` at 64 bits (WidenRun::emitWideIvExt; gcc's split_constant_offset under -fwrapv,
    // proven from the range), so no narrow index sum reaches the unroller.
    FlatMap<const Instruction*, int64_t> wideIvExt;
    // Narrow lanes (narrowLanes: compares, copies, selects and the arithmetic whose lane reads only
    // its operands' lanes, intLaneFormOf): whether the loads sign-extend; each compare at a
    // wider width, with whether its lanes are sign-extended there (`narrowCmpSx`); and each
    // invariant such a compare reads (narrowGuards). The compare matches the lanes' compare only
    // while the invariant is in the extended lane's range; VC0 sends any other value to the
    // scalar loop.
    bool narrowSigned = false;
    FlatMap<const Instruction*, bool> narrowCmpSx;
    // Loads of an element narrower than the lanes, which extend into them as they load
    // (extendingLoadOf): the bytes of an int or i64 loop, the ints of an i64 one.
    FlatSet<const Instruction*> extLoads;
    // An f64 loop's i32 loads that only `double(...)` reads (cvt_i32_f64): `vcvtdq2pd` loads
    // and converts four at once, so they are FP data, and each convert is a copy.
    FlatSet<const Instruction*> cvtLoads;
    // An FP loop's integer data at the lanes' width, unit stride, loaded and stored as they are
    // (banded's per-system `info` selected by a compare of its doubles): bit lanes in memory, the
    // loads `vmovdqu` into bit lanes, the stores `vmovdqu` of them (markBitLanes, emitBitMove).
    FlatSet<const Instruction*> intMemLanes;
    // An f64 loop with float data (float in, double arithmetic, float out, and float
    // arithmetic beside it): each float value is HALF a vector -- four floats in an xmm, as
    // its double lanes are four in a ymm. Its loads and stores move 16 bytes, its ops are the
    // packed `ps` forms at 16, `double(f)` is `vcvtps2pd ymm, xmm` and `float(d)` is
    // `vcvtpd2ps xmm, ymm`. `f32Accesses` are its memory accesses (checkF32Accesses).
    bool halfF32 = false;
    FlatSet<const Instruction*> f32Accesses;
    // The converse, an f32 loop computing in double between its float data -- where the f64
    // loop's half-width floats cannot take that data (a float table read, a float sum): each
    // double VALUE is a pair of vectors, lanes 0-3 and 4-7, its ops the packed `pd` forms twice,
    // `double(f)` each half of the floats `vcvtps2pd`, `float(d)` both narrowed and joined. Its
    // doubles are values only: invariant loads (broadcast), no stream, gather or sum.
    // `pairBitMoves` are the `movq` of a double's bits that dword bit lanes read (the low
    // dwords of the pair, packed).
    bool pairF64 = false;
    FlatSet<const Instruction*> pairBitMoves;
    // Values the loop moves that lane data reads (`a[i] = i`, `x[i] + 2 * i`): affine in the
    // loop with a constant step, so lane j is lane 0's value plus j * step -- a splat of the
    // lane-0 value (the vector body computes it, as address arithmetic) plus a vector of the
    // lanes' offsets, built once in VP. Keyed by the value, its step per iteration.
    VRegMap<int64_t> ivLanes;
    // `double(v)` / `float(v)` of such a value, its step per lane: v's low dwords in lanes, then
    // VCVTDQ2PD / VCVTDQ2PS. A v read at more than its low dword's signed value fits one only in
    // a range, a check before the loop (`narrow`, its `i32`).
    FlatMap<const Instruction*, int64_t> ivConverts;
    // Every value of the two, with its value at `init`: its lanes are a counter of their own, one
    // add a vector iteration, where that expands before the loop (WidenRun::movedLanesOf).
    struct Moved {
        VReg value;
        const Scev* start;
    };
    std::vector<Moved> moved;
    // Gathers (`a[idx[i]]`): a load of an i32, f32, f64 or i64 at `base + index * scale +
    // disp`, `base` invariant and `index` an i32 the loop loads, sign-extended (so the address
    // is what the gathers' dword offsets make). `addr` are the ops between -- `shl index, k`
    // and the add of `base` -- which only the gather reads; the vector loop drops them.
    // `idxOps` are the index's load and extend when nothing else reads them: the gather then
    // loads the index stream itself as dwords, which every gather wants (an f64 / i64 one
    // four of them). Widened as one VPGATHERDD (i32), VGATHERDPS (f32) or VGATHERDPD (f64,
    // and i64, whose bits it moves the same); Ssa::LowerVecGather adds the mask.
    // `computed`: the index is no loaded stream but a value the loop computes from its lanes'
    // bits (a bit lane, which markBitLanes confirms) -- a table read at `bits(z) & 127`, exp's
    // 2^(j/128). An f64 loop's qword lanes are then the offsets: one VGATHERQPD of 8-byte
    // elements, whose result is a bit lane again when the element is an integer.
    // `perm`: a computed read of 4-byte elements in an f32 loop, from a const table of at most
    // 8 dwords at an index masked below 8 (planGathers): one VPERMD of the table, loaded into
    // a register once, by the dword lanes -- no gather.
    struct Gather {
        const Instruction* load;
        VReg base, index;
        uint8_t scale;
        int32_t disp;
        std::vector<const Instruction*> addr;
        VecElem elem;
        const Instruction* idxLoad;              // the index stream's load
        std::vector<const Instruction*> idxOps;  // owned: idxLoad and its extend, else empty
        bool computed;
        bool perm;
        bool armMasked;   // masked by its arm's lanes: under an arm, and not proven inside its global
    };
    std::vector<Gather> gathers;
    FlatSet<const Instruction*> gatherIdx;   // every gather's idxOps
    // A gather in a loop that stores: the vector loop runs only when the bytes it can read
    // -- base + [min, max] of the vtrip offsets it gathers, times scale, plus disp and the
    // element -- meet none of the stores' (VS scans the index stream for min and max, VSE
    // compares). A store the type system separates from the gather needs no check.
    struct GatherScan {
        size_t gather;                                          // into gathers
        const Scev* idxStart;                                   // the index stream at init
        std::vector<std::pair<const Scev*, int64_t>> stores;    // each stream's start and step
    };
    std::vector<GatherScan> gatherScans;
    struct NarrowGuard {
        VReg reg;
        uint8_t width;
        bool sx;   // the compare's lanes are sign-extended (its range a signed lane's, else an unsigned one's)
    };
    std::vector<NarrowGuard> narrowGuards;
    AffineIV iv;
    const Instruction* latchCmp = nullptr;
    const Instruction* advance = nullptr;
    // The body in execution order: the header's instructions, then the latch's when the
    // header falls straight into it. Phis, terminators and the exit test excluded -- the
    // vector loop has its own; the IV's step is kept as ordinary arithmetic.
    std::vector<const Instruction*> body;
    // A hand-unrolled body: the IV steps by VF and the body is VF isomorphic lane
    // statements at consecutive elements (`c[j] .. c[j+3]`). One vector iteration is one
    // original iteration; lane 0's statement is widened and the other lanes' FP ops and
    // accesses are `dropped` (their integer address arithmetic is left to DCE).
    bool grouped = false;
    FlatSet<const Instruction*> dropped;
    // A load of an address the iteration loaded before, with no store between that can write
    // it (planLoadReuse), by the earlier load: its vector is that load's. The source's
    // `y[i] = y[i] + b * x[i]` after `x[i] = ..` reads y[i] again because x might be y; inside
    // the vector loop the overlap checks say it is not (LLVM: LoopVersioning's noalias scopes,
    // then GVN).
    FlatMap<const Instruction*, const Instruction*> reloads;
    // The IV read after the loop: the value, whether it is the stepped IV (else the phi),
    // and the extensions between the IV and it (innermost first). On the middle block's
    // edge it is `vend` (stepped) or `vend - step` (phi), extended the same way.
    struct LiveOutIv {
        VReg v;
        bool stepped;
        std::vector<const Instruction*> exts;
    };
    std::vector<LiveOutIv> liveOut;
    // The `fp-reassociate` opt-in: an FP sum the loop carries, `acc = phi(init, next)`
    // with `next = acc + x` (or `x + acc`, `acc - x`) its one in-loop use. The vector loop
    // keeps a partial sum per lane from the identity -0.0 and the middle block adds them
    // into `init`: the source order changes, which is what the flag permits. `reads` are
    // the values after the loop that are `next`, through copies.
    // A sum kept in MEMORY instead (`*p = *p + x`, p invariant): `load` / `store` set and
    // `phi` null; the vector path loads the start once in VP and stores the total in VM.
    struct Reduction {
        const Instruction* phi = nullptr;
        const Instruction* update = nullptr;   // the last of its steps
        std::vector<const Instruction*> chain;   // a sum's steps, front first (`s = s + a + b`: two)
        VReg acc = NO_REG, next = NO_REG, init = NO_REG;
        bool f64 = true;
        bool isInt = false;       // an integer sum, `bytes` wide -- exact in any order
        // An integer product (`p = p * x`), exact in any order too (mod 2^w): every lane
        // starts at 1, and VM multiplies the lanes and `init`.
        bool product = false;
        // An FP sum taken in order (no fp-reassociate): VB keeps it scalar and adds each
        // vector of addends into it lane by lane, iteration order kept (gcc's fold-left).
        bool ordered = false;
        uint8_t bytes = 8;
        // Mixed widths: an i64 sum of an i32 lane extended (`sum += i64(v)`), `widenExt` the
        // extension. The lanes stay i32; the vector loop keeps two i64 accumulators, one a
        // half of each vector, widened by `vpmovsxdq` / `vpmovzxdq`.
        const Instruction* widenExt = nullptr;
        // An integer min / max (`m = x > m ? x : m`), its update a select: exact in any order.
        // Every lane starts at `init` (both are idempotent) and VM folds the lanes with the
        // same compare and blend, no add of `init`.
        bool minmax = false;
        bool isMax = false;
        bool minmaxUnsigned = false;
        // An FP min / max (planFpMinMax): VMAXPD / VMINPD lanes, exact but for which of
        // -0.0 and +0.0 survives a tie, so VM sends the scalar loop back to the start when the
        // result is a zero (`zeroReruns`). That rerun is why the plan admits one only in a loop
        // that stores nothing and carries no other reduction.
        // None where x is taken only when strictly better and `init` is a constant zero: a zero
        // result is then `init` itself, which every lane started at and none replaced.
        bool fpMinMax = false;
        bool zeroReruns = false;
        std::vector<VReg> reads;
        const Instruction* load = nullptr;
        const Instruction* store = nullptr;
        // The count of elements a filter loop keeps (`if (p) { out[k] = x; ++k; }`), LLVM's
        // conditional induction: +1 in the lanes that run block `keepBlock` (of Predicate::blocks),
        // merged by `join`. `ordered`, a scalar VB carries. A vector iteration packs the kept
        // lanes of each of `keepStores`' values, stores them at the count under their own mask
        // -- nothing past the last one kept -- and adds how many there were (emitFilter).
        // `keepAddr`: the stores' address arithmetic on the count, in body order. None of these
        // instructions is in VecPlan::body.
        bool filter = false;
        const Instruction* join = nullptr;
        int keepBlock = -1;
        std::vector<const Instruction*> keepStores{};
        std::vector<const Instruction*> keepAddr{};
        // A count of a condition with no block of its own (`n += a[i] == t`): each step adds or
        // subtracts a truth, 1 or 0, that nothing else reads, `truths` those values' definitions
        // (planCounts). `count`: taken as one -- `ordered`, a scalar VB carries, each truth in VB
        // the number of lanes it holds in, so n's width is not the lanes'. Else an integer sum.
        // Also a count some paths of the body step and others do not (`if (a && b) { ++n; }`,
        // planPathCount), those merged by `join`: it grows by the lanes that took a stepping one
        // (emitPathCounts), or shrinks by them (`down`).
        bool count = false;
        bool down = false;
        std::vector<const Instruction*> truths{};
        bool counted() const { return filter || count; }
    };
    std::vector<Reduction> reductions;
    // The instructions a filter's count, addresses and stores are, which only emitFilter makes, and
    // a path count's steps and merges, which only emitPathCounts does.
    FlatSet<const Instruction*> filterOps;
    const Reduction* filter() const {
        const auto it = std::find_if(reductions.begin(), reductions.end(), [](const Reduction& r) { return r.filter; });
        return it == reductions.end() ? nullptr : &*it;
    }
    // The conditions counts count, each by the instruction that reads its flags, with the CMOVcc
    // whose condition it is (truthCondition), and what is between them and the counts' steps, those
    // included: scalars in the vector loop, no lane data (WidenRun::emitCount).
    FlatMap<const Instruction*, Op> countConds;
    FlatSet<const Instruction*> countOps;
    // The path counts' steps, each with the condition (of countConds) it is under within its block,
    // null for none, and the conditions so read. (Their merges: pathMerges.)
    FlatMap<const Instruction*, const Instruction*> pathSteps;
    FlatSet<const Instruction*> pathConds;
    // FP loads at an address the loop does not move: loaded once in VP, broadcast.
    std::vector<const Instruction*> hoisted;
    // Interleave groups under an IV of step 1 (cmul_aos's real and imaginary parts): two
    // f64 accesses that tile a stride of 16 bytes, `lane` 0 and 1 by offset. A vector
    // iteration loads the group as two vectors and splits them into the even and the odd
    // elements, each in order (VUNPCKL/HPD then VPERMPD); a store group goes the reverse way.
    // Loads are made at lane 0's load, stores at the later of the two.
    struct Interleave {
        bool store;
        // The members by element offset: a pair (f64, i64, f32, i32), or three qwords.
        std::vector<const Instruction*> lane;
    };
    std::vector<Interleave> interleaves;
    // Whether interleave group data meets data in element order (a unit-stride stream). If
    // every stream of the loop is a group, all of its vectors share the split's order (qwords
    // 0,2,1,3), the store groups undo it, and no VPERMPD is needed.
    bool interleaveInOrder = false;
    // The header's other inductions (`j` beside `i`: {init,+,step} in L). The vector loop
    // gives each a phi stepping a whole vector iteration at a time, so the lane-0 arithmetic
    // reading it sees lane 0's value, and the scalar loop a resume value.
    struct Induction {
        const Instruction* phi;
        VReg init;
        int64_t step;
    };
    std::vector<Induction> inductions;
    // A body with branches (DAG predication): any acyclic body from the
    // header to the latch, its blocks predicated as LLVM's VPlanPredicator and GCC's tree-if-conv
    // do. A block runs under its mask -- the header every lane, any other the OR of its in-edges',
    // an edge its source's mask AND the side's lanes of the source's branch (all of the source's
    // for an unconditional edge) -- its stores, loads and calls masked by it, its other ops (pure,
    // so they cannot fault) in every lane. A value a block merges (a phi) is a blend over its
    // in-edges, made at the block's start: every incoming value is made by then, the blocks being
    // emitted in topological order.
    struct Branch {
        const Instruction* cmp = nullptr;   // the compare `jcc` reads
        Op jcc = OpRegistry::NOP;           // its Jcc: lanes it sends go to `taken`, the rest to `fall`
        int block = -1;                     // into Predicate::blocks
        int taken = -1;
        int fall = -1;
    };
    struct InEdge {
        int src = -1;                       // into Predicate::blocks
        int branch = -1;                    // src's branch (-1: its one successor)
        bool taken = false;                 // the branch's Jcc side, or its fall-through
    };
    struct PBlock {
        CFGBlock* blk = nullptr;
        std::vector<InEdge> in;             // empty: the header
        bool all = false;                   // on every path from the header (every lane runs it)
        int idom = -1;                      // its immediate dominator in the body (-1: the header)
    };
    struct Blend {
        const Instruction* phi;
        int block;
        std::vector<int> edgeOf;            // each of the phi's values: its edge, into PBlock::in
    };
    // A single-entry single-exit region: a branch side's block, entered by that edge alone, and
    // every block it dominates, all leaving to one block (its exit) -- contiguous in the block
    // order, nested in or apart from any other. Branched over (`skip`, loop-vectorize-arm-skip) in
    // a vector iteration where no lane takes the side: a rare path then costs its test, not its
    // work. A DAG join inside a region is no obstacle; a block reached from two regions is in
    // neither's.
    struct Region {
        int branch = -1;
        bool taken = false;                 // the side: the branch's Jcc side, or its fall-through
        int first = -1;                     // its blocks: [first, last] of Predicate::blocks
        int last = -1;
        int exit = -1;
        int parent = -1;                    // the innermost region holding it
        bool skip = false;
        // The branch's compare is an unsigned `t < 2^k` (pow2Window) and this side is t's lanes
        // with a bit at or above k: `vptest t, ~(2^k - 1)` says at once that no lane takes it.
        uint64_t window = 0;
        size_t ops = 0;                     // its body instructions
    };
    // Arm merging: a branch's two side regions (and nested
    // diamonds of them) whose values at their meeting block are one instruction tree on
    // different leaves, emitted as ONE tree -- the representative's, the last leaf region in
    // block order, so every compare's lanes exist there -- on leaves blended under each leaf
    // region's lanes. The other leaf regions are not emitted; scalar code keeps its branches.
    struct MergeGroup {
        std::vector<size_t> leafRegions;                   // in block order; the last represents
        FlatSet<const Instruction*> absorbed;   // the other leaf regions' instructions
        FlatSet<const Instruction*> nodes;      // its trees' nodes: lane ops, never hoisted
        VRegMap<VReg> rootOf;             // a group phi's result -> the representative's value
        // Each leaf of the representative's trees that differs between the regions, with each
        // leaf region's (aligned with leafRegions; the representative's own last).
        std::vector<std::pair<VReg, std::vector<VReg>>> leaves;
    };
    struct Predicate {
        std::vector<PBlock> blocks;         // topological: the header first, each after its predecessors
        std::vector<Branch> branches;
        std::vector<Blend> blends;
        std::vector<Region> regions;        // outermost first
        std::vector<MergeGroup> groups;
        FlatMap<const Instruction*, int> blockOf;   // a body instruction's block
        bool any() const { return !branches.empty(); }
        // In a block not every lane runs: its memory and calls masked.
        bool predicated(const Instruction* in) const {
            auto it = blockOf.find(in);
            return it != blockOf.end() && !blocks[static_cast<size_t>(it->second)].all;
        }
        bool isBranchCmp(const Instruction* in) const {
            return std::any_of(branches.begin(), branches.end(), [&](const Branch& b) { return b.cmp == in; });
        }
    };
    Predicate pred;
    std::vector<Blend> pathMerges;   // the path counts' phis, no blends of lanes (pathSteps)
    // The scalar compare and move a mask branch or a count's condition tests (an FP `==`:
    // `vcmpss ; movd ; test`): the test's lane mask, widened with it, not ops of their own
    // (maskBranchCompare).
    FlatSet<const Instruction*> maskFeeds;
    FlatMap<const Instruction*, const Instruction*> maskCmpOf;   // the `test` -> its vcmp
    // Calls made one lane at a time (a pure callee in a conditional arm, FP lanes in and out:
    // a library function's rare slow path -- fmod's out-of-window path, sin's huge-argument
    // reduction). Its arm is branched over when no lane takes it, and in the arm each lane
    // that does calls on its own element, the results packed into a vector (emitLaneCall).
    FlatSet<const Instruction*> laneCalls;
    // A find-first loop -- a second exit from the header, on a predicate of lane data,
    // to a block only it enters. The vector loop tests aligned windows and, at the first
    // window with a lane taking that exit, hands the scalar loop the window's start; the
    // scalar loop finds the exact exit and makes everything it reads. `cmp` / `jccToExit`
    // as Predicate's, `exitBlock` the early exit.
    struct EarlyExit {
        const Instruction* cmp = nullptr;
        Op jccToExit = OpRegistry::NOP;
        CFGBlock* exitBlock = nullptr;
        std::vector<const Scev*> streams;        // each read stream's address at `init`
        // A sentinel loop (strlen): the data exit is the loop's only one, from the latch,
        // and nothing counts the trip. The windows run until a hit.
        bool sentinel = false;
        // A sentinel IV narrower than the register wraps (nothing bounds it), and where it
        // wraps its addresses stop being contiguous: `s[len]` with an i16 `len` goes from
        // s+32767 to s-32768, which no window load follows. The windows stop short of the
        // wrap -- at the width's signed maximum when the address sign-extends the IV, its
        // unsigned maximum otherwise -- and the scalar loop goes on from there. 0: no wrap.
        uint8_t wrapWidth = 0;
        bool wrapSigned = false;
        // The blocks outside the loop that only the scalar loop reaches (planLiveOuts): what
        // is read in one, the scalar loop made. Of the blocks the plan saw; a widen's are not in it.
        FlatSet<const CFGBlock*> scalarBlocks;
    };
    EarlyExit early;
    // A find-first loop under an unsigned `i < bound` (a `size_t` count), 64 bits wide. Its first
    // window starts up to VF - 1 below `init`, so positions are signed; the entry check on
    // `bound` keeps them where both readings agree.
    bool unsignedSearch() const { return early.cmp && !early.sentinel && !iv.cmpSigned; }
    // An address the loop does not move, against one stream of the loop: overlap anywhere in
    // the trip sends it to the scalar loop (`p - start + pBytes - 1 <u trip*step + pBytes - 1`).
    // With `pointStep` the "point" is a stream of its own, of another step (an interleave
    // group against a unit-stride stream): its bytes are trip*pointStep + pointBytes from
    // `point`, and the two ranges must not meet anywhere in the trip.
    struct PointCheck {
        const Scev* point;
        int pointBytes;
        const Scev* start;
        int64_t step;
        int64_t pointStep;
    };
    std::vector<PointCheck> pointChecks;
    // Strides the plan SPECULATES are 1 (LLVM LoopAccessAnalysis's SymbolicStrides): an
    // access `p[i * s]` with s invariant, a runtime value the loop is versioned on, is a
    // unit-stride stream when s == 1 -- the way every unit-stride call of a BLAS routine
    // written for any increment runs. Any other value enters the scalar loop.
    std::vector<VReg> unitStrides;
};
using PlanLiveOut = VecPlan::LiveOutIv;
using PlanReduction = VecPlan::Reduction;

static bool readsAny(const Instruction& in, const VRegSet& regs) {
    VRegList uses;
    InstrAccess::getUses(in, uses);
    return std::any_of(uses.begin(), uses.end(), [&](VReg u) { return regs.count(u) != 0; });
}

// A register VP has: defined before the loop, or by invariant code VP gets a clone of.
static bool regInvariant(VReg reg, const LoopInfo* L, const DefBlockMap& defBlk, const DefInstrMap& defIns,
                         const Function& fn) {
    auto d = defBlk.find(reg);
    if (d == defBlk.end() || !L->contains(d->second)) return true;
    const Instruction* def = defInstrOf(defIns, reg);
    return def && invariantThroughChain(*def, L, defBlk, defIns, fn, 0);
}

// An access whose address registers VP has: what lets the access itself move out of the
// loop body (to VP or VM).
static bool addressInvariant(const Instruction& a, const LoopInfo* L, const DefBlockMap& defBlk,
                             const DefInstrMap& defIns, const Function& fn) {
    for (VReg reg : {memBaseReg(a), memIndexReg(a)})
        if (reg != NO_REG && !regInvariant(reg, L, defBlk, defIns, fn)) return false;
    return true;
}

// v's definition as a constant through whole-register copies (a constant hoisted, then copied
// where it is read), or null.
const Instruction* loopVecConstDef(VReg v, const DefInstrMap& defIns) {
    const Instruction* d = defInstrOf(defIns, v);
    for (int hops = 0; d && (d->op == Op::COPY || d->op == Op::MOV_RR) && hops < 8; ++hops)
        d = defInstrOf(defIns, d->rs1);
    return d && d->op == Op::MOV_RI ? d : nullptr;
}

// The CMOVcc whose condition holds where `in` makes 1, `in` making 0 elsewhere: a SETcc's, or a
// CMOVcc's of the constants 1 and 0. NOP for any other instruction.
Op truthCondition(const Instruction& in, const DefInstrMap& defIns) {
    if (const Op cc = setccAsCmovcc(in.op); cc != OpRegistry::NOP) return cc;
    const Op taken = cmovccToJcc(in.op);
    if (taken == OpRegistry::NOP) return OpRegistry::NOP;
    const Instruction* unset = loopVecConstDef(in.rs1, defIns);   // rd = cond ? rs2 : rs1
    const Instruction* set = loopVecConstDef(in.rs2, defIns);
    if (!unset || !set) return OpRegistry::NOP;
    if (unset->imm == 0 && set->imm == 1) return in.op;
    if (unset->imm == 1 && set->imm == 0) return jccToCmovcc(invertJccOp(taken));
    return OpRegistry::NOP;
}

// Whether the in-loop value `v` is computed from a lane's bits: a move of an FP value into a
// GPR (bitMoveBytes) at the lanes' `w` bytes, or a copy, an identity extension (a u32's zero
// extension at dword lanes) or an integer lane op (intLaneFormOf) over one. What makes a
// computed index a bit-lane gather's candidate; markBitLanes confirms it.
bool loopVecFromLaneBits(VReg v, uint8_t w, LoopInfo* L, const DefBlockMap& defBlk, const DefInstrMap& defIns,
                         int depth) {
    auto d = defBlk.find(v);
    if (depth > 16 || d == defBlk.end() || !L->contains(d->second)) return false;
    const Instruction* def = defInstrOf(defIns, v);
    if (!def) return false;
    bool toGpr = false;
    const uint8_t moved = bitMoveBytes(def->op, toGpr);
    if (moved == w) return toGpr;
    // A double's bits at dword lanes: an f32 loop's double pair, its low dwords (VecPlan::pairF64).
    static const bool pairs = kLoopVecF64Pairs.asBool();
    if (pairs && w == 4 && moved == 8 && toGpr) return true;
    // An FP lane's value converted to an integer at the lanes' width (markBitLanes' laneCvtOf
    // rule): `int(v * 2) & 7`, a table index from a lane's value rather than its bits.
    static const bool cvtIndex = kLoopVecCvtIndex.asBool();
    // A double's at dword lanes: an f32 loop's double pair truncated (F64ToI32 a half at a time).
    if (const LaneCvt cvt = laneCvtOf(def->op);
        cvtIndex && cvt.kind != LaneCvtKind::None && cvt.toGpr &&
        (cvt.laneBytes == w || (pairs && w == 4 && cvt.kind == LaneCvtKind::F64ToI32))) {
        auto sd = defBlk.find(def->rs1);
        return sd != defBlk.end() && L->contains(sd->second);
    }
    if (def->op == Op::COPY || def->op == Op::MOV_RR || bitLaneIdentityExt(*def, w))
        return loopVecFromLaneBits(def->rs1, w, L, defBlk, defIns, depth + 1);
    // A value merged at a join in the body (not the header's carried phi): each value lane bits or
    // a constant, as markBitLanes' phi rule has it (a clamp `z < lo ? lo : z` lowered to branches).
    if (def->op == OpRegistry::PHI) {
        if (d->second == L->header) return false;
        bool any = false;
        for (VReg a : def->callArgs) {
            if (loopVecFromLaneBits(a, w, L, defBlk, defIns, depth + 1)) {
                any = true;
                continue;
            }
            if (!loopVecConstDef(a, defIns)) return false;
        }
        return any;
    }
    // A select (a blend under markBitLanes' bitCmps): each side lane bits, a value from before
    // the loop or a constant. Two uniform sides are lanes too when the flags are a lane
    // compare's -- `(a >= c) ? 1 : 0`, atan's table index counted from a's bits -- which
    // markBitLanes confirms; here a candidate.
    LaneCond lc;
    if (laneCondOf(def->op, LaneFlags::Cmp, lc)) {
        auto side = [&](VReg s) {
            auto sd = defBlk.find(s);
            if (sd == defBlk.end() || !L->contains(sd->second)) return true;
            return loopVecConstDef(s, defIns) != nullptr;
        };
        const bool a = loopVecFromLaneBits(def->rs1, w, L, defBlk, defIns, depth + 1);
        const bool b = loopVecFromLaneBits(def->rs2, w, L, defBlk, defIns, depth + 1);
        return (a || side(def->rs1)) && (b || side(def->rs2));
    }
    IntLaneForm f;
    if (!intLaneFormOf(*def, w, f) || f.packed == OpRegistry::NOP) return false;
    return (f.a == IntLaneForm::Src::Rs1 && loopVecFromLaneBits(def->rs1, w, L, defBlk, defIns, depth + 1)) ||
           (f.b == IntLaneForm::Src::Rs2 && loopVecFromLaneBits(def->rs2, w, L, defBlk, defIns, depth + 1));
}

// `ld` as a gather (VecPlan::Gather): a load of an i32, f32, f64 or i64 at an invariant base
// plus an i32 a load in the loop sign-extended, times 1, 2, 4 or 8 -- as the addressing mode
// has it, or through the `shl` and `add` that compute it before addresses are folded. Nothing
// in `body` but the load reads those ops.
static bool gatherOf(const Instruction& ld, LoopInfo* L, const DefBlockMap& defBlk, const DefInstrMap& defIns,
                     const Function& fn, const std::vector<const Instruction*>& body, VecPlan::Gather& g) {
    const VecElem elem = isDwordLoad(ld) ? VecElem::Int
                       : ld.op == Op::MOVSS_RM ? VecElem::F32
                       : ld.op == Op::MOVSD_RM ? VecElem::F64
                       : ld.op == Op::MOV_RM && ld.size == 8 ? VecElem::Int
                       : VecElem::Other;
    if (elem == VecElem::Other) return false;
    const MemOperand mo = memOperand(ld);
    const RegAddr* ra = std::get_if<RegAddr>(&mo);
    if (!ra || ra->seg != 0) return false;
    g = VecPlan::Gather{&ld, NO_REG, NO_REG, 1, ra->disp, {}, elem, nullptr, {}, false, false, false};
    auto inLoop = [&](VReg r) {
        auto d = defBlk.find(r);
        return d != defBlk.end() && L->contains(d->second);
    };
    auto invariant = [&](VReg r) { return r != NO_REG && regInvariant(r, L, defBlk, defIns, fn); };
    VReg base = ra->base, index = ra->index;
    int64_t scale = index == NO_REG ? 0 : ra->scale;
    if (index == NO_REG && base != NO_REG && inLoop(base)) {
        // `add b, x, y` with x invariant, y `shl idx, k` or idx itself.
        const Instruction* add = defInstrOf(defIns, resolveCopy(L, base));
        if (!add || add->op != Op::ADD_RR || add->size != 8) return false;
        VReg x = add->rs1, y = add->rs2;
        if (!invariant(x)) std::swap(x, y);
        if (!invariant(x)) return false;
        g.addr.push_back(add);
        base = x;
        const Instruction* sh = defInstrOf(defIns, resolveCopy(L, y));
        if (sh && sh->op == Op::SHL_RI && sh->size == 8 && sh->imm >= 0 && sh->imm <= 3 && inLoop(sh->rd)) {
            g.addr.push_back(sh);
            index = sh->rs1;
            scale = int64_t(1) << sh->imm;
        } else {
            index = y;
            scale = 1;
        }
    }
    // Under the trace: why a load whose address took this shape is no gather.
    auto noGather = [&](const char* why) {
        if (kTraceLoopVec) std::fprintf(stderr, "[LoopVec]     no gather: %s: %s\n", renderInstr(ld).c_str(), why);
        return false;
    };
    if (!invariant(base) || scale == 0) return false;   // no indexed shape: not a candidate
    // The index: an i32 the loop LOADS, sign-extended -- by its load (`movsxd r, dword [..]`)
    // or after it (`movsxd r, v`) -- as the dword offsets of VPGATHERDD are. (An index the
    // loop computes, `a[i]` through `movsxd` of the IV, is a stream, not a gather.) Or any other
    // value the loop computes from lanes of the element's width (`computed`): a gather (8
    // bytes) or a table permute (4) only if it is a bit lane, which markBitLanes decides once
    // the lane type is known.
    index = resolveCopy(L, index);
    const Instruction* id = defInstrOf(defIns, index);
    if (!id || !inLoop(index)) return noGather("the index is not computed in the loop");
    // A dword lane's own value under its sign extension (`i64(int(v) & 7)`): at a 4-byte
    // read the lanes are dwords, so the extended index is the lane itself -- a computed index,
    // not a loaded one, when what it extends is no load.
    static const bool indexExt = kLoopVecIndexExt.asBool();
    if (indexExt && ld.size == 4 && id->op == Op::MOVX_RR && id->size == 4 && id->hasFlag(FLAG_SIGNED)) {
        const VReg src = resolveCopy(L, id->rs1);
        const Instruction* sd = defInstrOf(defIns, src);
        if (sd && inLoop(src) && !isMemLoad(sd->op)) {
            index = src;
            id = sd;
        }
    }
    const bool loadedIndex = (id->op == Op::MOVX_RM || id->op == Op::MOVX_RR) && id->size == 4 &&
                             id->hasFlag(FLAG_SIGNED);
    if (!loadedIndex) {
        const bool widthOk = ld.size == 8 ? elem == VecElem::F64 || elem == VecElem::Int
                           : ld.size == 4 && (elem == VecElem::F32 || elem == VecElem::Int);
        // A double read at dword bit lanes: an f32 loop's double pairs (VecPlan::pairF64).
        static const bool pairs = kLoopVecF64Pairs.asBool();
        const bool pairIndex = pairs && elem == VecElem::F64 && loopVecFromLaneBits(index, 4, L, defBlk, defIns, 0);
        if (!widthOk || (!pairIndex && !loopVecFromLaneBits(index, ld.size, L, defBlk, defIns, 0))) {
            // Under the trace: the index's definitions, breadth-first to a few levels, so a load
            // that is no gather says which value was not a lane's bits.
            if (kTraceLoopVec && widthOk) {
                std::string chain;
                std::vector<std::pair<VReg, int>> work{{index, 0}};
                for (size_t k = 0; k < work.size() && k < 24; ++k) {
                    const Instruction* di = defInstrOf(defIns, work[k].first);
                    chain += "\n[LoopVec]       " + std::string(static_cast<size_t>(2 * work[k].second), ' ') + "v" +
                             std::to_string(static_cast<int>(work[k].first.num())) + ": " + (di ? renderInstr(*di) : "no def");
                    if (!di || work[k].second >= 5) continue;
                    VRegList us;
                    if (di->op == OpRegistry::PHI) us.assign(di->callArgs.begin(), di->callArgs.end());
                    else InstrAccess::getUses(*di, us);
                    for (VReg u : us) work.push_back({u, work[k].second + 1});
                }
                std::fprintf(stderr, "[LoopVec]     no gather: the index of %s is no lane's bits:%s\n",
                             renderInstr(ld).c_str(), chain.c_str());
            }
            return false;
        }
        g.computed = true;
    }
    if (loadedIndex && id->op == Op::MOVX_RR) {
        const VReg src = resolveCopy(L, id->rs1);
        const Instruction* sd = defInstrOf(defIns, src);
        if (!sd || !inLoop(src) || !isMemLoad(sd->op) || (sd->op != Op::MOV_RM && sd->op != Op::MOVX_RM) ||
            sd->size != 4)
            return noGather("a sign-extended index whose source is no dword load");
    }
    g.base = base;
    g.index = index;
    g.scale = static_cast<uint8_t>(scale);
    // The address ops are the gather's alone (their copies too) -- or shared with a sibling
    // gather at the same index: two tables read at one `j << 3` (exp's 2^(j/128) and its
    // tail, `a[idx[i]] * b[idx[i]]`) each add their base to one shift. Such an `add` (an
    // invariant base plus one of these ops, read only as a load's base) is the sibling's
    // address, and the shift is then both gathers' own: dropped from the vector loop once.
    VRegSet mine;
    for (const Instruction* a : g.addr) mine.insert(a->rd);
    auto siblingAddress = [&](const Instruction& in) {
        if (in.op != Op::ADD_RR || in.size != 8) return false;
        const VReg other = mine.count(in.rs1) ? in.rs2 : mine.count(in.rs2) ? in.rs1 : NO_REG;
        if (other == NO_REG || !invariant(other)) return false;
        for (const Instruction* r : body)
            if (r != &in && readsAny(*r, VRegSet{in.rd}) &&
                !(isMemLoad(r->op) && memBaseReg(*r) == in.rd && memIndexReg(*r) == NO_REG && r->rs1 == in.rd))
                return false;
        return true;
    };
    for (bool grew = true; grew; ) {
        grew = false;
        for (const Instruction* in : body) {
            if (in == &ld || std::find(g.addr.begin(), g.addr.end(), in) != g.addr.end() || !readsAny(*in, mine))
                continue;
            if ((in->op == Op::COPY || in->op == Op::MOV_RR) && in->rd != NO_REG && mine.insert(in->rd).second) {
                g.addr.push_back(in);
                grew = true;
                continue;
            }
            if (siblingAddress(*in)) continue;
            if (std::find(g.addr.begin(), g.addr.end(), in) == g.addr.end())
                return noGather(("an address op is read by " + renderInstr(*in)).c_str());
        }
    }
    // A computed index is lane data already (the bit lane of its qwords): nothing to own.
    if (g.computed) return true;
    // The index's load and extend, the gather's own when nothing else reads them (copies too).
    // Only where the lanes cannot carry the offsets: FP lanes, or four qwords. An i32 gather
    // in i32 lanes reads them as lane data, as before.
    g.idxLoad = id->op == Op::MOVX_RM ? id : defInstrOf(defIns, resolveCopy(L, id->rs1));
    if (elem == VecElem::Int && ld.size == 4) return true;
    std::vector<const Instruction*> idx;
    if (id != g.idxLoad) idx.push_back(id);
    idx.push_back(g.idxLoad);
    VRegSet idxVals;
    for (const Instruction* in : idx) idxVals.insert(in->rd);
    auto isIdx = [&](const Instruction* in) { return std::find(idx.begin(), idx.end(), in) != idx.end(); };
    bool owned = true;
    for (bool grew = true; grew && owned; ) {
        grew = false;
        for (const Instruction* in : body) {
            if (!readsAny(*in, idxVals) || isIdx(in) || in == &ld ||
                std::find(g.addr.begin(), g.addr.end(), in) != g.addr.end())
                continue;
            if ((in->op == Op::COPY || in->op == Op::MOV_RR) && in->rd != NO_REG && idxVals.insert(in->rd).second) {
                idx.push_back(in);
                grew = true;
                continue;
            }
            owned = false;
            break;
        }
    }
    if (owned) g.idxOps = std::move(idx);
    return true;
}

// `v` through FP register copies (`movsd x, y`) to the value they copy.
static VReg fpCopyRoot(const Function& fn, const DefInstrMap& defIns, VReg v) {
    for (int hops = 0; hops < 16; ++hops) {
        const Instruction* d = defInstrOf(defIns, v);
        if (!d) break;
        const VReg s = InstrAccess::fpCopySource(fn, *d);
        if (s == NO_REG) break;
        v = s;
    }
    return v;
}

// The value a sum's names reach in L: through integer and FP copies alike.
static VReg sumRoot(const Function& fn, const DefInstrMap& defIns, LoopInfo* L, VReg v) {
    return fpCopyRoot(fn, defIns, resolveCopy(L, v));
}

// The same over an index of L's definitions, for a scan that roots every use of the loop.
static VReg sumRoot(const Function& fn, const DefInstrMap& defIns, const LoopDefIndex& loopDefs, VReg v) {
    return fpCopyRoot(fn, defIns, resolveCopy(loopDefs, v));
}

// A sum's step kind: FP (fp-reassociate) adds / subtracts of one width, or integer adds /
// subtracts or multiplies of one lane width (integer, exact) -- one family a sum keeps to. 0: none.
// (An integer sum of 1 or 2 bytes widens only as a count: chooseLaneType.)
static int sumStepFamily(const Instruction& u) {
    const bool intW = u.size == 4 || u.size == 8;
    switch (u.op) {
        case Op::ADDSD_RR: case Op::SUBSD_RR: return 1;
        case Op::ADDSS_RR: case Op::SUBSS_RR: return 2;
        case Op::ADD_RR: case Op::SUB_RR: case Op::ADD_RI: case Op::SUB_RI:
            return intW || u.size == 1 || u.size == 2 ? 16 + u.size : 0;
        case Op::IMUL_RR: case Op::IMUL_RI: return intW ? 32 + u.size : 0;
        default: return 0;
    }
}

// A step that subtracts from the sum (which must be its minuend).
static bool isSumSubtract(Op op) {
    return op == Op::SUB_RR || op == Op::SUB_RI || op == Op::SUBSD_RR || op == Op::SUBSS_RR;
}

// A sum's steps from `acc` to `next`, front first: one `next = acc + x | x + acc | acc - x`,
// or a chain of them, each reading the one before (`s = s + a + b - c`), all of one family
// (sumStepFamily) and computed in L. `next` and `acc` already through copies; false with
// the reason otherwise.
static bool sumChain(const Function& fn, const DefInstrMap& defIns, const DefBlockMap& defBlk, LoopInfo* L,
                     VReg acc, VReg next, std::vector<const Instruction*>& chain, std::string& why) {
    // Whether `v` is a step of `family` in L, and so may carry the sum.
    auto stepOf = [&](VReg v, int family) -> const Instruction* {
        const Instruction* u = defInstrOf(defIns, v);
        auto d = defBlk.find(v);
        return u && d != defBlk.end() && L->contains(d->second) && sumStepFamily(*u) == family ? u : nullptr;
    };
    // Whether following steps of `family` from `v` reaches `acc` (the operand that carries it).
    // counted once a chain (a count a call, a map lookup by name, would cost more than the call)
    uint64_t calls = 0;
    struct Tally {
        uint64_t& n;
        ~Tally() { CFG_PASS_COUNT("LoopVec::P.sumChain.reachesCalls(1ms=1)", n); }
    } tally{calls};
    std::function<bool(VReg, int, int)> reaches = [&](VReg v, int family, int depth) {
        ++calls;
        if (v == acc) return true;
        const Instruction* u = depth < 16 ? stepOf(v, family) : nullptr;
        return u && (reaches(sumRoot(fn, defIns, L, u->rs1), family, depth + 1) ||
                     (!isSumSubtract(u->op) && reaches(sumRoot(fn, defIns, L, u->rs2), family, depth + 1)));
    };
    const Instruction* last = defInstrOf(defIns, next);
    auto d = defBlk.find(next);
    if (!last || d == defBlk.end() || !L->contains(d->second)) {
        why = "its new value is not computed in the loop";
        return false;
    }
    const int family = sumStepFamily(*last);
    if (family == 0 || !reaches(next, family, 0)) {
        why = "its step is not an add, subtract or multiply of the sum (" + renderInstr(*last) + ")";
        return false;
    }
    for (VReg v = next; v != acc; ) {
        const Instruction* u = stepOf(v, family);
        const bool sub = isSumSubtract(u->op);
        const VReg a = sumRoot(fn, defIns, L, u->rs1), b = sumRoot(fn, defIns, L, u->rs2);
        const bool viaA = reaches(a, family, 0), viaB = reaches(b, family, 0);
        if (viaA == viaB || (sub && !viaA)) {
            why = "a step reads the sum through both operands (" + renderInstr(*u) + ")";
            return false;
        }
        chain.insert(chain.begin(), u);
        v = viaA ? a : b;
    }
    return true;
}

// The sum `acc` -> `next` as a reassociable reduction: its steps (sumChain), and nothing in
// L reads `acc` or a step's partial value but the next step, or `next` but `carrier` -- the
// phi that carries it round, or the store that writes it back. A lane's partial sum is no
// value the source ever had.
static bool planSum(const Function& fn, LoopInfo* L, const DefBlockMap& defBlk,
                    const DefInstrMap& defIns, const Instruction* carrier, PlanReduction& r,
                    std::string& why) {
    const VReg next = sumRoot(fn, defIns, L, r.next);
    std::vector<const Instruction*> chain;
    {
        CFG_PASS_TIME("LoopVec::P.planSum.sumChain");
        if (!sumChain(fn, defIns, defBlk, L, r.acc, next, chain, why)) return false;
    }
    CFG_PASS_TIME("LoopVec::P.planSum.partialReads");
    const Instruction* u = chain.back();
    r.update = u;
    r.chain = chain;
    r.next = next;
    r.f64 = u->op == Op::ADDSD_RR || u->op == Op::SUBSD_RR;
    r.isInt = sumStepFamily(*u) >= 16;
    r.product = sumStepFamily(*u) >= 32;
    r.bytes = r.isInt ? u->size : (r.f64 ? 8 : 4);
    const FlatSet<const Instruction*> steps(chain.begin(), chain.end());
    VRegSet partial{r.acc, next};
    for (const Instruction* s : chain) partial.insert(s->rd);
    const LoopDefIndex loopDefs(L);
    for (CFGBlock* B : L->blocks)
        for (const Instruction& in : B->irBlock->instructions) {
            if (&in == carrier || steps.count(&in) || &in == r.load) continue;
            VRegList uses;
            InstrAccess::getUses(in, uses);
            for (VReg v : uses) {
                const VReg root = sumRoot(fn, defIns, loopDefs, v);
                if (!partial.count(root)) continue;
                if (isRegToRegMove(in.op) && in.rd != NO_REG)
                    continue;                                                   // resolved through
                // `next` written back every iteration (`tmp[i] = s` once store-to-load has
                // carried tmp[i] in a register): VM writes the total instead, if the point
                // pass finds the address invariant (else the sum declines there).
                if (root == next && r.phi && !r.store && isMemStore(in.op) &&
                    (isPlainFpMove(in.op) || (r.isInt && in.op == Op::MOV_MR && in.size == r.bytes)) &&
                    v == in.rs1 && memBaseReg(in) != v && memIndexReg(in) != v) {
                    r.store = &in;
                    continue;
                }
                why = "the partial sum is read in the loop (" + renderInstr(in) + ")";
                return false;
            }
        }
    return true;
}

// Whether a min / max's running value -- `acc` or its new value `next` -- is read in L by
// anything but `skip` (its carrier, its update and the update's compare) or a copy; `why`
// says what, for the running `what`.
static bool runningValueRead(const Function& fn, const DefInstrMap& defIns, LoopInfo* L,
                             std::initializer_list<const Instruction*> skip, VReg acc, VReg next,
                             const char* what, std::string& why) {
    const LoopDefIndex loopDefs(L);
    for (CFGBlock* B : L->blocks)
        for (const Instruction& in : B->irBlock->instructions) {
            if (std::find(skip.begin(), skip.end(), &in) != skip.end()) continue;
            VRegList uses;
            InstrAccess::getUses(in, uses);
            for (VReg v : uses) {
                const VReg root = sumRoot(fn, defIns, loopDefs, v);
                if (root != acc && root != next) continue;
                if ((in.op == Op::COPY || in.op == Op::MOV_RR || isFpRegMove(in.op)) && in.rd != NO_REG) continue;
                why = std::string("the running ") + what + " is read in the loop (" + renderInstr(in) + ")";
                return true;
            }
        }
    return false;
}

// The first instruction of the loop body that writes memory, or nullptr.
static bool storesMemory(const Instruction& in) { return isMemStore(in.op) || writesMemory(in.op); }

static const Instruction* firstStoreOf(const VecPlan& p) {
    for (const Instruction* in : p.body)
        if (storesMemory(*in)) return in;
    return nullptr;
}

// Whether the loop's lanes would compute nothing: every carried value an FP sum kept in order,
// no store, and every FP value the body makes a sum's step, a load or a copy. The lanes would
// then only carry loaded values to the extracts that feed the scalar chain.
static bool orderedSumsOfLoadsOnly(const Function& fn, const VecPlan& p) {
    if (p.reductions.empty()) return false;
    FlatSet<const Instruction*> steps;
    for (const VecPlan::Reduction& r : p.reductions) {
        if (!r.ordered || r.counted()) return false;
        steps.insert(r.chain.begin(), r.chain.end());
    }
    for (const Instruction* in : p.body) {
        if (storesMemory(*in)) return false;
        if (steps.count(in) || in->rd == NO_REG || !fn.typeOf(in->rd).xmm) continue;
        if (!isMemLoad(in->op) && !isFpRegMove(in->op) && in->op != Op::COPY) return false;
    }
    return true;
}

// An integer min / max kept in a register (see VecPlan::Reduction::minmax): `next` is a
// CMOVcc choosing between `acc` and `x` on the flags of `cmp x, acc` (either order) by an
// ordered condition. Max or min by which of the two the select takes when the compare
// holds. `acc` read by nothing else in L but copies. Fills `r` or says why not.
static bool planMinMax(const Function& fn, LoopInfo* L, const DefBlockMap& defBlk, const DefInstrMap& defIns,
                       const Instruction* carrier, PlanReduction& r, std::string& why) {
    const VReg next = sumRoot(fn, defIns, L, r.next);
    const Instruction* u = defInstrOf(defIns, next);
    auto d = defBlk.find(next);
    LaneCond lc;
    if (!u || d == defBlk.end() || !L->contains(d->second) || !laneCondOf(u->op, LaneFlags::Cmp, lc)) {
        why = "its new value is not a select in the loop";
        return false;
    }
    if (lc.mask != LaneMask::Gt && lc.mask != LaneMask::Lt && lc.mask != LaneMask::UGt && lc.mask != LaneMask::ULt) {
        why = "its select is on an equality (" + renderInstr(*u) + ")";
        return false;
    }
    // The flag writer the select reads: the last one before it in its block.
    const auto& ins = d->second->irBlock->instructions;
    const Instruction* cmp = nullptr;
    for (size_t i = 0; i < ins.size() && &ins[i] != u; ++i)
        if (InstrAccess::flagDefs(ins[i], fn) != 0) cmp = &ins[i];
    if (!cmp || cmp->op != Op::CMP_RR || (cmp->size != 4 && cmp->size != 8)) {
        why = "its select's flags are not a register compare of 4 or 8 bytes";
        return false;
    }
    const VReg l = sumRoot(fn, defIns, L, cmp->rs1), rr = sumRoot(fn, defIns, L, cmp->rs2);
    const VReg s1 = sumRoot(fn, defIns, L, u->rs1), s2 = sumRoot(fn, defIns, L, u->rs2);
    const VReg x = l == r.acc ? rr : l;
    if ((l == r.acc) == (rr == r.acc) || !((s1 == r.acc && s2 == x) || (s2 == r.acc && s1 == x))) {
        why = "its select does not choose between the value and what it is compared with";
        return false;
    }
    const VReg greater = lc.mask == LaneMask::Gt || lc.mask == LaneMask::UGt ? l : rr;
    const VReg picked = lc.swap ? s1 : s2;                // taken where the compare holds
    r.minmax = true;
    r.isMax = picked == greater;
    r.minmaxUnsigned = lc.mask == LaneMask::UGt || lc.mask == LaneMask::ULt;
    r.update = u;
    r.next = next;
    r.isInt = true;
    r.bytes = cmp->size;
    return !runningValueRead(fn, defIns, L, {carrier, u, cmp}, r.acc, next, r.isMax ? "max" : "min", why);
}

// An FP min / max kept in a register, as the if-converter leaves it: `next = maxsd(x, acc)` /
// `minsd(x, acc)`, or `vblendv` of x and acc on a `vcmps` of the two. Accepted only where x
// is taken exactly when it is strictly better and ordered (a NaN never enters, a NaN start
// stays), so each lane computes what the scalar loop computes on its elements; the lanes
// can then disagree only on which of two equal values survives, which matters only for
// -0.0 against +0.0, and VM falls back to the scalar loop from the start when the result is
// a zero (VecPlan::Reduction::fpMinMax). Fills `r` or says why not.
static bool planFpMinMax(const Function& fn, LoopInfo* L, const DefBlockMap& defBlk, const DefInstrMap& defIns,
                         const Instruction* carrier, PlanReduction& r, std::string& why) {
    const VReg next = sumRoot(fn, defIns, L, r.next);
    const Instruction* u = defInstrOf(defIns, next);
    auto d = defBlk.find(next);
    if (!u || d == defBlk.end() || !L->contains(d->second)) {
        why = "its new value is not computed in the loop";
        return false;
    }
    auto root = [&](VReg v) { return sumRoot(fn, defIns, L, v); };
    VReg x = NO_REG;
    bool isMax = false, f64 = true;
    bool strict = true;          // an x equal to acc is not taken (maxsd keeps its second)
    const Instruction* mask = nullptr;
    switch (u->op) {
        case Op::MAXSD_RR: case Op::MINSD_RR: case Op::MAXSS_RR: case Op::MINSS_RR:
            // maxsd(a, b) = a > b ? a : b, b when unordered: x first, acc second.
            if (root(u->rs2) != r.acc || root(u->rs1) == r.acc) {
                why = "its max / min does not take the running value second (" + renderInstr(*u) + ")";
                return false;
            }
            x = root(u->rs1);
            isMax = u->op == Op::MAXSD_RR || u->op == Op::MAXSS_RR;
            f64 = u->op == Op::MAXSD_RR || u->op == Op::MINSD_RR;
            break;
        case Op::VBLENDVPD_RR: case Op::VBLENDVPS_RR: {
            // rd = mask ? rs2 : rs1, the mask a compare `a pred b`.
            mask = defInstrOf(defIns, u->rs3);
            if (!mask || (mask->op != Op::VCMPSD_RRRI && mask->op != Op::VCMPSS_RRRI)) {
                why = "its blend's mask is not a scalar FP compare (" + renderInstr(*u) + ")";
                return false;
            }
            const VReg t = root(u->rs1), f = root(u->rs2), a = root(mask->rs1), b = root(mask->rs2);
            const bool xOnMask = t == r.acc && f != r.acc;     // x taken where the mask holds
            if (!xOnMask && !(f == r.acc && t != r.acc)) {
                why = "its blend does not choose between the running value and another";
                return false;
            }
            x = xOnMask ? f : t;
            if (!((a == x && b == r.acc) || (a == r.acc && b == x))) {
                why = "its blend's compare is not of the two values it chooses between";
                return false;
            }
            // Bit 4 picks signaling or quiet, which changes no result. Where the mask takes x,
            // the predicate must be an ordered relation (false on a NaN); where it keeps acc,
            // a negated one (true on a NaN). Either way x is taken when `a < b` (or <=) or
            // when `a > b` (or >=).
            const AvxPred pred = static_cast<AvxPred>(mask->imm & 0x0F);
            const bool lessOrdered = pred == AvxPred::LT_OS || pred == AvxPred::LE_OS;
            const bool greaterOrdered = pred == AvxPred::GT_OS || pred == AvxPred::GE_OS;
            const bool notLess = pred == AvxPred::NLT_US || pred == AvxPred::NLE_US;   // x taken when a < b (<=)
            const bool notGreater = pred == AvxPred::NGT_US || pred == AvxPred::NGE_US;
            if (xOnMask ? !(lessOrdered || greaterOrdered) : !(notLess || notGreater)) {
                why = "its blend's compare is not an ordered relation (" + renderInstr(*mask) + ")";
                return false;
            }
            const bool aLess = xOnMask ? lessOrdered : notLess;   // x taken when a < b (or <=)
            isMax = (a == x) != aLess;
            strict = xOnMask ? pred == AvxPred::LT_OS || pred == AvxPred::GT_OS
                             : pred == AvxPred::NLT_US || pred == AvxPred::NGT_US;
            f64 = u->op == Op::VBLENDVPD_RR;
            break;
        }
        default:
            why = "its new value is not a max, min or blend (" + renderInstr(*u) + ")";
            return false;
    }
    r.minmax = true;
    r.fpMinMax = true;
    int64_t start = 0;
    const bool zeroStart = constantBits(r.init, defIns, f64, start) &&
                           (static_cast<uint64_t>(start) << (f64 ? 1 : 33)) == 0;   // of either sign
    r.zeroReruns = !(strict && zeroStart);
    r.isMax = isMax;
    r.update = u;
    r.next = next;
    r.isInt = false;
    r.f64 = f64;
    r.bytes = f64 ? 8 : 4;
    return !runningValueRead(fn, defIns, L, {carrier, u, mask}, r.acc, next, isMax ? "max" : "min", why);
}

// A header FP phi as a reassociable reduction (see VecPlan::Reduction), or the reason not.
static bool planReduction(const Function& fn, LoopInfo* L, const AffineIV& iv, const Instruction& phi,
                          const DefBlockMap& defBlk, const DefInstrMap& defIns,
                          PlanReduction& r, std::string& why) {
    r = PlanReduction{};
    r.phi = &phi;
    r.acc = phi.rd;
    const auto& preds = iv.header->predecessors;
    for (size_t k = 0; k < preds.size() && k < phi.callArgs.size(); ++k) {
        if (preds[k] == iv.preheader) r.init = phi.callArgs[k];
        else if (preds[k] == iv.latch) r.next = phi.callArgs[k];
    }
    if (r.init == NO_REG || r.next == NO_REG) { why = "no preheader and latch inputs"; return false; }
    {
        CFG_PASS_TIME("LoopVec::P.planReduction.planSum");
        if (planSum(fn, L, defBlk, defIns, &phi, r, why)) return true;
    }
    std::string mmWhy;
    CFG_PASS_TIME("LoopVec::P.planReduction.minMax");
    if (fn.typeOf(phi.rd).xmm ? planFpMinMax(fn, L, defBlk, defIns, &phi, r, mmWhy)
                              : planMinMax(fn, L, defBlk, defIns, &phi, r, mmWhy))
        return true;
    why += "; not a min / max: " + mmWhy;
    return false;
}

// A sum the loop keeps in memory, `*p = *p + x` at an invariant `p` (atax's tmp[i]): the
// load is the sum, the store its new value (see VecPlan::Reduction).
static bool planMemorySum(const Function& fn, LoopInfo* L, const DefBlockMap& defBlk,
                          const DefInstrMap& defIns, const Instruction& load,
                          const Instruction& store, PlanReduction& r, std::string& why) {
    r = PlanReduction{};
    r.load = &load;
    r.store = &store;
    r.acc = load.rd;
    r.next = store.rs1;
    if (!planSum(fn, L, defBlk, defIns, &store, r, why)) return false;
    if (r.f64 != (load.op == Op::MOVSD_RM)) { why = "the load and the sum differ in element type"; return false; }
    for (const Instruction* a : {&load, &store})
        if (!addressInvariant(*a, L, defBlk, defIns, fn)) {
            why = "its address is computed in the loop (" + renderInstr(*a) + ")";
            return false;
        }
    return true;
}

// The lanes of a hand-unrolled body. Each access already has its lane (its offset in
// its interleave group); an op reading a lane's value takes that lane (an FP op, or an
// integer one of an integer body: its copies and arithmetic of loaded data), and the rest
// has none -- invariant work becomes a broadcast, address arithmetic reads only the IV. Lanes
// 1..U-1 must then be lane 0's statement over again -- the same ops in the same order, flags,
// immediates and address shapes (a LEA's scale and displacement), each value operand either the
// matching lane's counterpart or the same invariant (compared through FP copies only: an integer
// invariant each lane copies on its own declines; an access's address operands are its group's)
// -- and every access
// of a lane in the group its lane-0 counterpart is in. What passes is recorded in `dropped`:
// lane 0 is widened, and it covers the others. Returns false with a decline otherwise.
static bool planLanes(VecPlan& p, const Function& fn, const DefBlockMap& defBlk,
                      const DefInstrMap& defIns,
                      const FlatMap<const Instruction*, int>& accessLane,
                      const FlatMap<const Instruction*, const Scev*>& accessGroup,
                      std::vector<std::string>& declines) {
    const int U = p.vf;
    VRegMap<int> laneOf;
    std::vector<std::vector<const Instruction*>> lanes(static_cast<size_t>(U));
    auto fpRoot = [&](VReg v) { return fpCopyRoot(fn, defIns, v); };
    for (const Instruction* inp : p.body) {
        const Instruction& in = *inp;
        const bool fp = in.isFPOp() || (in.rd != NO_REG && fn.typeOf(in.rd).xmm);
        int lane = -1;
        if (auto al = accessLane.find(inp); al != accessLane.end()) {
            lane = al->second;
        } else if (fp && invariantThroughChain(in, p.L, defBlk, defIns, fn, 0)) {
            continue;                     // a broadcast
        } else {
            VRegList uses;
            InstrAccess::getUses(in, uses);
            for (VReg u : uses) {
                auto it = laneOf.find(u);
                if (it == laneOf.end()) continue;           // invariant
                if (lane >= 0 && lane != it->second) {
                    declines.push_back("lanes cross (" + renderInstr(in) + " reads lanes " +
                                       std::to_string(lane) + " and " + std::to_string(it->second) + ")");
                    return false;
                }
                lane = it->second;
            }
            if (lane < 0) {
                if (!fp) continue;        // integer work reading no lane: address arithmetic
                declines.push_back("an FP value no lane's load feeds (" + renderInstr(in) + ")");
                return false;
            }
        }
        if (isMemStore(in.op)) {
            auto it = laneOf.find(in.rs1);
            if (it != laneOf.end() && it->second != lane) {
                declines.push_back("a lane " + std::to_string(lane) + " store of a lane " +
                                   std::to_string(it->second) + " value (" + renderInstr(in) + ")");
                return false;
            }
        }
        if (const VReg d = InstrAccess::getDef(in); d != NO_REG) laneOf[d] = lane;
        lanes[static_cast<size_t>(lane)].push_back(inp);
    }
    for (int k = 1; k < U; ++k) {
        const auto& l0 = lanes[0];
        const auto& lk = lanes[static_cast<size_t>(k)];
        if (lk.size() != l0.size()) {
            declines.push_back("lane " + std::to_string(k) + " has " + std::to_string(lk.size()) +
                               " statement op(s), lane 0 has " + std::to_string(l0.size()));
            return false;
        }
        VRegMap<VReg> toLane0;
        for (size_t i = 0; i < l0.size(); ++i) {
            const Instruction& a = *l0[i];
            const Instruction& b = *lk[i];
            auto mismatch = [&](const char* why) {
                declines.push_back("lane " + std::to_string(k) + " is not lane 0 again (" + why +
                                   ": " + renderInstr(b) + " against " + renderInstr(a) + ")");
                return false;
            };
            if (a.op != b.op || a.size != b.size) return mismatch("another op");
            auto ga = accessGroup.find(&a), gb = accessGroup.find(&b);
            if ((ga == accessGroup.end()) != (gb == accessGroup.end()) ||
                (ga != accessGroup.end() && ga->second != gb->second))
                return mismatch("another access group");
            // The value operands: every use of an op, a store's value alone of an access (its
            // address is its group's, each lane its own offset).
            const bool access = ga != accessGroup.end();
            if ((!access || isMemStore(a.op)) && a.imm != b.imm) return mismatch("another immediate");
            // A LEA's scale and displacement (strength reduction's `x * 3` is `[x + x*2]`, `x * 5`
            // `[x + x*4]`), and the flags (a sign- against a zero-extension, an access's too); an
            // access's own displacement is its offset in the group.
            if (!access && !(a.operand() == b.operand())) return mismatch("another address shape");
            if (a.flags != b.flags) return mismatch("other flags");
            const opshape::OperandShape sh = opshape::operandShape(a.op);
            const opshape::Slot* slots[] = {&sh.rs1, &sh.rs2, &sh.rs3};
            auto reg = [](const Instruction& in, int s) {
                return s == 0 ? in.rs1 : s == 1 ? in.rs2 : in.rs3;
            };
            for (int s = 0; s < 3; ++s) {
                if (!slots[s]->isUse() || (access && !(isMemStore(a.op) && s == 0))) continue;
                const VReg va = reg(a, s), vb = reg(b, s);
                if (laneOf.count(va)) {
                    auto it = toLane0.find(vb);
                    if (it == toLane0.end() || it->second != va) return mismatch("an operand of another lane");
                } else if (fpRoot(va) != fpRoot(vb)) {
                    return mismatch("another invariant");
                }
            }
            if (const VReg d = InstrAccess::getDef(b); d != NO_REG) toLane0[d] = InstrAccess::getDef(a);
            p.dropped.insert(&b);
        }
    }
    return true;
}

// Blocks of L as one straight line from `from` to the latch M, each entered only from the
// one before and leaving only to the next -- what if-conversion leaves behind (`jmp
// ifexpr.end` per converted select) until a CFG cleanup merges them. Empty when not.
static std::vector<CFGBlock*> straightChain(const LoopInfo* L, CFGBlock* from, CFGBlock* M) {
    std::vector<CFGBlock*> order{from};
    for (CFGBlock* cur = from; cur != M;) {
        if (cur->successors.size() != 1) return {};
        CFGBlock* next = cur->successors[0];
        if (!L->contains(next) || next->predecessors.size() != 1 || next == L->header) return {};
        order.push_back(next);
        cur = next;
    }
    return order;
}

// The flag writer a block's `jcc ; jmp` reads, and which target each edge takes: false
// when the block does not end so, or its flags come from no compare.
static bool blockBranch(const CFG& cfg, const CFGBlock* B, const Instruction*& cmp, const Instruction*& jcc,
                        const Instruction*& jmp) {
    const auto& ins = B->irBlock->instructions;
    const size_t t = InstrAccess::firstTerminatorPos(ins);
    if (t == 0 || t + 2 != ins.size() || invertJccOp(ins[t].op) == OpRegistry::NOP || ins[t + 1].op != Op::X86_JMP)
        return false;
    jcc = &ins[t];
    jmp = &ins[t + 1];
    cmp = nullptr;
    for (size_t i = t; i-- > 0;)
        if (InstrAccess::flagDefs(ins[i], *cfg.function) != 0) {
            cmp = &ins[i];
            break;
        }
    return cmp && isBranchCompare(cmp->op);
}

// A register plus a constant; NO_REG: the constant.
struct RegPlusConst {
    VReg reg;
    int64_t add;
};

// `v` through its copies and the constants added to it (at most 16): `add v2, v1, 32 ; mov v3, v2`
// is v1 + 32. A sum's wrap is not asked about.
RegPlusConst regPlusConst(VReg v, const DefInstrMap& defIns) {
    int64_t add = 0;
    for (int k = 0; k < 16; ++k) {
        const Instruction* d = defInstrOf(defIns, v);
        if (!d) break;
        if (d->op == Op::MOV_RI) return {NO_REG, add + d->imm};
        if (d->size != 8 || d->rs1 == NO_REG) break;
        if (d->op == Op::ADD_RI) add += d->imm;
        else if (d->op == Op::SUB_RI) add -= d->imm;
        else if (d->op != Op::MOV_RR && d->op != Op::COPY) break;
        v = d->rs1;
    }
    return {v, add};
}

// Whether `bound - init` is at most `most` on the edge from -> to, by the branches taken on every
// way there: `n < 32` above a loop from 0, or `i + 32 > n` out of the loop that ran before it. A
// phi of `from` that `init` is takes its value on each way (a rotated loop's two ways out). For a
// loop's cost only (regPlusConst's sums). `depth` bounds the walk. The values are read off their
// defs, not as SCEVs: a loop counter's step names the counter as an opaque value there, and the
// two of one counter would not cancel.
bool edgeHoldsRangeUnder(const CFG& cfg, const DefInstrMap& defIns, const CFGBlock* from, const CFGBlock* to,
                         const RegPlusConst& bound, const RegPlusConst& init, int64_t most, int depth) {
    const Instruction *cmp, *jcc, *jmp;
    if (from->successors.size() == 2 && blockBranch(cfg, from, cmp, jcc, jmp) &&
        (cmp->op == Op::CMP_RR || cmp->op == Op::CMP_RI)) {
        const int rel = orderedCmpKind(jcc->targetBlock() == to->irBlock ? jcc->op : invertJccOp(jcc->op));
        if (rel >= 0) {
            RegPlusConst less = regPlusConst(cmp->rs1, defIns);
            RegPlusConst more = cmp->op == Op::CMP_RI ? RegPlusConst{NO_REG, cmp->imm} : regPlusConst(cmp->rs2, defIns);
            const auto holds = static_cast<OrderedCmp>(rel);
            if (holds == OrderedCmp::Gt || holds == OrderedCmp::Ge) std::swap(less, more);
            const bool strict = holds == OrderedCmp::Lt || holds == OrderedCmp::Gt;
            // less - more is at most 0 (-1): so is bound - init past what the two differ by.
            if (less.reg == bound.reg && more.reg == init.reg &&
                (bound.add - less.add) + (more.add - init.add) - (strict ? 1 : 0) <= most)
                return true;
        }
    }
    if (depth == 0 || from->predecessors.empty()) {
        CFG_DEBUG_PRINT("LoopVec", "%s: %s -> %s: no branch holds v%u%+lld at most %lld above v%u%+lld\n",
                        cfg.function->name.c_str(), blockId(from).c_str(), blockId(to).c_str(),
                        static_cast<unsigned>(bound.reg.num()), static_cast<long long>(bound.add),
                        static_cast<long long>(most), static_cast<unsigned>(init.reg.num()),
                        static_cast<long long>(init.add));
        return false;
    }
    for (size_t k = 0; k < from->predecessors.size(); ++k) {
        RegPlusConst start = init;
        for (const Instruction& in : from->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) break;
            if (init.reg == NO_REG || in.rd != init.reg || k >= in.callArgs.size() || in.callArgs[k] == NO_REG) continue;
            start = regPlusConst(in.callArgs[k], defIns);
            start.add += init.add;
        }
        if (!edgeHoldsRangeUnder(cfg, defIns, from->predecessors[k], from, bound, start, most, depth - 1)) return false;
    }
    return true;
}

// A find-first loop: the header H branching to a block X outside L that only H enters (the early exit)
// and into L, from where one straight line runs to the latch M. Fills `early` and returns
// the body's blocks in order, or empty with `why`.
static std::vector<CFGBlock*> earlyExitBody(const CFG& cfg, const LoopInfo* L, CFGBlock* H, CFGBlock* M,
                                            VecPlan::EarlyExit& early, std::string& why) {
    const Instruction *cmp, *jcc, *jmp;
    if (H->successors.size() != 2 || !blockBranch(cfg, H, cmp, jcc, jmp)) {
        why = "the header does not end in a compare and `jcc ; jmp`";
        return {};
    }
    CFGBlock* X = nullptr;
    CFGBlock* in = nullptr;
    for (CFGBlock* S : H->successors) (L->contains(S) ? in : X) = S;
    // The early exit is a block only H enters, or the latch's own exit (`while (i < n &&
    // s[i] == c)` rotates into both exits joining one block): then only H's edge into its
    // phis is the scalar loop's.
    if (!X || !in || (X->predecessors.size() != 1 && X != M->successors[0] && X != M->successors.back())) {
        why = "the header's exit is not to a block only it enters, nor the latch's exit";
        return {};
    }
    early.cmp = cmp;
    early.jccToExit = jcc->targetBlock() == X->irBlock ? jcc->op : invertJccOp(jcc->op);
    early.exitBlock = X;
    std::vector<CFGBlock*> chain = straightChain(L, in, M);
    if (chain.empty() || chain.size() + 1 != L->blocks.size()) {
        why = "the header's in-loop edge is not one straight line to the latch";
        return {};
    }
    chain.insert(chain.begin(), H);
    return chain;
}

// A sentinel loop (`while (s[i] != 0) ++i`, rotated): its one exit is the latch's branch on
// a compare of loaded data, and its IV of step 1 has no bound. Fills `iv` (bound fields
// unset) and `early`, and returns the body's blocks in order, or empty with `why`.
static std::vector<CFGBlock*> sentinelBody(CFG& cfg, LoopInfo* L, AffineIV& iv, VecPlan::EarlyExit& early,
                                           std::string& why) {
    CFGBlock* H = L->header;
    CFGBlock* M = nullptr;
    for (CFGBlock* B : L->blocks)
        for (CFGBlock* S : B->successors)
            if (S == H) {
                if (M) {
                    why = "more than one back edge";
                    return {};
                }
                M = B;
            }
    CFGBlock* P = loopDedicatedPreheader(L);
    if (!M || !P) {
        why = "no single latch and dedicated preheader";
        return {};
    }
    std::vector<LoopIV> ivs;
    collectAffineIVs(cfg, L, ivs);
    const LoopIV* unit = nullptr;
    for (const LoopIV& v : ivs) {
        if (v.step != 1 || v.header != H) continue;
        if (unit) {
            why = "two IVs of step 1";
            return {};
        }
        unit = &v;
    }
    if (!unit) {
        why = "no IV of step 1";
        return {};
    }
    const Instruction *cmp, *jcc, *jmp;
    if (M->successors.size() != 2 || !blockBranch(cfg, M, cmp, jcc, jmp)) {
        why = "the latch does not end in a compare and `jcc ; jmp`";
        return {};
    }
    CFGBlock* X = nullptr;
    for (CFGBlock* S : M->successors)
        if (!L->contains(S)) X = S;
    std::vector<CFGBlock*> chain = H == M ? std::vector<CFGBlock*>{H} : straightChain(L, H, M);
    if (!X || chain.size() != L->blocks.size()) {
        why = "the body is not one straight line to a latch that exits";
        return {};
    }
    iv.loop = L;
    iv.header = H;
    iv.preheader = P;
    iv.latch = M;
    iv.exit = X;
    iv.advance = unit->advance;
    iv.advanceIdx = unit->advanceIdx;
    iv.ivPhiIdx = unit->phiIdx;
    iv.ivPhiResult = unit->phiResult;
    iv.ivInit = unit->init;
    iv.ivStepped = unit->stepped;
    iv.step = 1;
    early.cmp = cmp;
    early.jccToExit = jcc->targetBlock() == X->irBlock ? jcc->op : invertJccOp(jcc->op);
    early.exitBlock = X;
    early.sentinel = true;
    return chain;
}

// 2^k when `cmp` and the Jcc sending lanes into an arm compare a qword or dword lane unsigned
// against a power of two (`t < 2^k`, or `t <= 2^k - 1`), an immediate or a constant past
// imm32's reach in a register, with `outside` whether the arm takes t >= 2^k; else 0.
uint64_t pow2Window(const Instruction& cmp, Op jcc, const DefInstrMap& defIns, bool& outside) {
    int64_t c = 0;
    if (cmp.size != 8 && cmp.size != 4) return 0;
    if (cmp.op == Op::CMP_RI) c = cmp.imm;
    else if (cmp.op != Op::CMP_RR || !constantBits(cmp.rs2, defIns, cmp.size == 8, c)) return 0;
    if (cmp.size == 4) c = static_cast<int64_t>(static_cast<uint32_t>(c));
    const bool below = jcc == Op::X86_JB || jcc == Op::X86_JAE;
    if (!below && jcc != Op::X86_JBE && jcc != Op::X86_JA) return 0;
    const uint64_t bound = static_cast<uint64_t>(c) + (below ? 0 : 1);
    if (bound < 2 || (bound & (bound - 1)) != 0) return 0;
    outside = jcc == Op::X86_JAE || jcc == Op::X86_JA;
    return bound;
}

// The predicated body (VecPlan::Predicate): every reachable block of the loop in topological order --
// reverse post-order from the header H, the back edge excluded, so each block after all its
// predecessors -- with its in-edges, in its predecessors' order (a phi's values are theirs), and
// its regions (VecPlan::Region), and the branches:
// a block other than the latch M with two successors, ending `cmp ; jcc ; jmp`. Any acyclic
// shape: triangles, diamonds, their nests, and the DAGs jump threading leaves (a shared test
// duplicated across two arms). A block is `all` where every path from H to M passes it -- it
// post-dominates H in the body -- and runs under no mask. Fills `pred` and returns the blocks
// in order, or empty with `why`.
static std::vector<CFGBlock*> predicatedBody(const CFG& cfg, LoopInfo* L, CFGBlock* H, CFGBlock* M,
                                             VecPlan::Predicate& pred, std::string& why) {
    auto inBody = [&](const CFGBlock* B) { return B && B->reachable && L->contains(B); };
    std::vector<CFGBlock*> live;
    for (CFGBlock* B : L->blocks)
        if (B->reachable) live.push_back(B);
    // Reverse post-order of a depth-first walk (iterative: the 1 MB main stack): each block after
    // its predecessors, and a single-entry single-exit region's blocks contiguous, as a branched-
    // over region's code must be (VecPlan::Region). A Kahn order is no such thing -- it interleaves
    // sibling arms. A branch's Jcc side is walked first, so its fall-through (an `if`'s then-arm)
    // comes first. A successor still on the walk's path is a cycle besides the loop's own.
    auto succsOf = [&](CFGBlock* B) {
        std::vector<CFGBlock*> out;
        if (B == M) return out;   // its successors are H and the exit
        const Instruction *cmp, *jcc, *jmp;
        if (B->successors.size() == 2 && blockBranch(cfg, B, cmp, jcc, jmp)) {
            for (const BasicBlock* t : {jcc->targetBlock(), jmp->targetBlock()})
                for (CFGBlock* S : B->successors)
                    if (S->irBlock == t && std::find(out.begin(), out.end(), S) == out.end()) out.push_back(S);
        } else {
            out = B->successors;
        }
        out.erase(std::remove_if(out.begin(), out.end(), [&](CFGBlock* S) { return !inBody(S) || S == H; }), out.end());
        return out;
    };
    enum class Mark : uint8_t { White, Grey, Black };
    FlatMap<const CFGBlock*, Mark> mark;
    for (CFGBlock* B : live) mark[B] = Mark::White;
    struct Frame { CFGBlock* b; std::vector<CFGBlock*> succs; size_t next; };
    std::vector<Frame> stack;
    std::vector<CFGBlock*> post;
    stack.push_back({H, succsOf(H), 0});
    mark[H] = Mark::Grey;
    while (!stack.empty()) {
        Frame& f = stack.back();
        if (f.next < f.succs.size()) {
            CFGBlock* S = f.succs[f.next++];
            const Mark ms = mark[S];
            if (ms == Mark::Grey) {
                why = "a cycle in the body besides the loop's own (" + blockId(S) + ")";
                return {};
            }
            if (ms == Mark::White) {
                mark[S] = Mark::Grey;
                stack.push_back({S, succsOf(S), 0});
            }
            continue;
        }
        mark[f.b] = Mark::Black;
        post.push_back(f.b);
        stack.pop_back();
    }
    std::vector<CFGBlock*> order(post.rbegin(), post.rend());
    if (order.size() != live.size()) {
        why = "a block of the body the header does not reach";
        return {};
    }
    if (order.back() != M) {
        why = "a block of the body reaches no latch (" + blockId(order.back()) + ")";
        return {};
    }
    FlatMap<const CFGBlock*, int> idx;
    for (size_t k = 0; k < order.size(); ++k) idx[order[k]] = static_cast<int>(k);
    pred.blocks.assign(order.size(), VecPlan::PBlock{});
    std::vector<int> branchOf(order.size(), -1);
    for (size_t k = 0; k < order.size(); ++k) {
        CFGBlock* B = order[k];
        pred.blocks[k].blk = B;
        if (B == M) continue;
        size_t succs = 0;
        for (CFGBlock* S : B->successors) succs += inBody(S) && S != H ? 1 : 0;
        if (succs != B->successors.size()) {
            why = "a block of the body leaves it other than at the latch (" + blockId(B) + ")";
            return {};
        }
        if (B->successors.size() == 1) continue;
        const Instruction *cmp, *jcc, *jmp;
        if (B->successors.size() != 2 || !blockBranch(cfg, B, cmp, jcc, jmp)) {
            why = "a block of the body does not end in a compare and `jcc ; jmp` (" + blockId(B) + ")";
            return {};
        }
        if (jcc->targetBlock() == jmp->targetBlock()) continue;   // both sides to one block: no condition
        VecPlan::Branch br;
        br.cmp = cmp;
        br.jcc = jcc->op;
        br.block = static_cast<int>(k);
        for (CFGBlock* S : B->successors) {
            if (S->irBlock == jcc->targetBlock()) br.taken = idx.at(S);
            else if (S->irBlock == jmp->targetBlock()) br.fall = idx.at(S);
        }
        if (br.taken < 0 || br.fall < 0) {
            why = "a branch whose targets are not its block's successors (" + blockId(B) + ")";
            return {};
        }
        branchOf[k] = static_cast<int>(pred.branches.size());
        pred.branches.push_back(br);
    }
    // In-edges, in each block's predecessors' order (an unreachable one is no edge).
    std::vector<std::vector<int>> edgeOfPred(order.size());
    for (size_t k = 1; k < order.size(); ++k) {
        CFGBlock* B = order[k];
        for (const CFGBlock* q : B->predecessors) {
            if (!inBody(q)) {
                edgeOfPred[k].push_back(-1);
                continue;
            }
            VecPlan::InEdge e;
            e.src = idx.at(q);
            e.branch = branchOf[static_cast<size_t>(e.src)];
            if (e.branch >= 0) e.taken = pred.branches[static_cast<size_t>(e.branch)].taken == static_cast<int>(k);
            edgeOfPred[k].push_back(static_cast<int>(pred.blocks[k].in.size()));
            pred.blocks[k].in.push_back(e);
        }
    }
    // Post-dominance of H in the body DAG, from the latch back: a block's set is itself and the
    // intersection over its successors'.
    const size_t n = order.size();
    std::vector<std::vector<bool>> pd(n, std::vector<bool>(n, false));
    for (size_t r = n; r-- > 0;) {
        CFGBlock* B = order[r];
        std::vector<bool> acc(n, true);
        bool any = false;
        if (B != M)
            for (CFGBlock* S : B->successors) {
                const std::vector<bool>& ps = pd[static_cast<size_t>(idx.at(S))];
                for (size_t c = 0; c < n; ++c) acc[c] = acc[c] && ps[c];
                any = true;
            }
        if (!any) acc.assign(n, false);
        acc[r] = true;
        pd[r] = std::move(acc);
    }
    for (size_t k = 0; k < n; ++k) pred.blocks[k].all = pd[0][k];
    // Dominators over the body DAG in its order (Cooper, Harvey and Kennedy's intersection): each
    // block's immediate one, the header's -1.
    std::vector<int> idom(n, -1);
    for (size_t k = 1; k < n; ++k) {
        int d = -1;
        for (const VecPlan::InEdge& e : pred.blocks[k].in) {
            if (d < 0) {
                d = e.src;
                continue;
            }
            int a = d, b = e.src;
            while (a != b) {
                while (a > b) a = idom[static_cast<size_t>(a)];
                while (b > a) b = idom[static_cast<size_t>(b)];
            }
            d = a;
        }
        idom[k] = d;
        pred.blocks[k].idom = d;
    }
    auto dominates = [&](int a, int b) {
        while (b > a) b = idom[static_cast<size_t>(b)];
        return a == b;
    };
    for (size_t bi = 0; bi < pred.branches.size(); ++bi)
        for (const bool taken : {true, false}) {
            const VecPlan::Branch& br = pred.branches[bi];
            const int S = taken ? br.taken : br.fall;
            if (pred.blocks[static_cast<size_t>(S)].in.size() != 1) continue;
            int last = S;
            while (last + 1 < static_cast<int>(n) && dominates(S, last + 1)) ++last;
            bool ok = last < static_cast<int>(n) - 1;   // the latch is no region's
            for (int k = last + 1; ok && k < static_cast<int>(n); ++k) ok = !dominates(S, k);   // contiguous
            int X = -1;
            for (int k = S; ok && k <= last; ++k)
                for (CFGBlock* T : order[static_cast<size_t>(k)]->successors) {
                    if (!inBody(T) || T == H) continue;
                    const int t = idx.at(T);
                    if (t >= S && t <= last) continue;
                    if (X >= 0 && X != t) ok = false;
                    X = t;
                }
            if (!ok || X < 0) continue;
            VecPlan::Region r;
            r.branch = static_cast<int>(bi);
            r.taken = taken;
            r.first = S;
            r.last = last;
            r.exit = X;
            pred.regions.push_back(r);
        }
    std::stable_sort(pred.regions.begin(), pred.regions.end(), [](const VecPlan::Region& a, const VecPlan::Region& b) {
        return a.first != b.first ? a.first < b.first : a.last > b.last;
    });
    for (size_t r = 0; r < pred.regions.size(); ++r)
        for (size_t q = r; q-- > 0;)
            if (pred.regions[q].first <= pred.regions[r].first && pred.regions[r].last <= pred.regions[q].last) {
                pred.regions[r].parent = static_cast<int>(q);
                break;
            }
    for (size_t k = 0; k < n; ++k)
        for (const Instruction& in : order[k]->irBlock->instructions) {
            if (in.op == OpRegistry::NOP || isBlockTerminator(in.op)) continue;
            pred.blockOf[&in] = static_cast<int>(k);
            if (k > 0 && in.op == OpRegistry::PHI) pred.blends.push_back({&in, static_cast<int>(k), edgeOfPred[k]});
        }
    return order;
}

// A BRANCH ON AN FP COMPARE'S MASK: `test g, g` of `g = movd / movq x` of `x = vcmpss / vcmpsd
// a, b, pred` -- an FP `==` lowers so, `ucomis` alone being unable to say "false on NaN". The
// scalar compare it tests, with the move in `mv`, or null. Its lanes are `vcmpps / vcmppd` of
// a and b: the mask itself, a lane at a time.
static const Instruction* maskBranchCompare(const Instruction& test, const DefInstrMap& defIns,
                                            const Instruction*& mv) {
    if (test.op != Op::TEST_RR || test.rs1 != test.rs2) return nullptr;
    mv = defInstrOf(defIns, test.rs1);
    if (!mv || !(mv->op == Op::MOVD_RX || mv->op == Op::VMOVD_RX || mv->op == Op::MOVQ_RX ||
                 mv->op == Op::VMOVQ_RX))
        return nullptr;
    const Instruction* c = defInstrOf(defIns, mv->rs1);
    return c && (c->op == Op::VCMPSS_RRRI || c->op == Op::VCMPSD_RRRI) ? c : nullptr;
}

// The AVX predicate of the lanes Jcc `taken` sends on, for a mask branch on `vcmp`: the
// compare's own for JNE (a lane set), its complement for JE -- p ^ 4, AVX's predicates p and
// p + 4 being exact complements, the unordered case included. False for any other Jcc.
static bool maskBranchPredicate(const Instruction& vcmp, Op taken, AvxPred& pr) {
    const int p = static_cast<int>(vcmp.imm) & 7;
    if (taken == Op::X86_JNE) pr = static_cast<AvxPred>(p);
    else if (taken == Op::X86_JE) pr = static_cast<AvxPred>(p ^ 4);
    else return false;
    return true;
}

// The lanes CMOVcc `cc`'s condition holds in after compare `cmp`: a flag writer (laneCondOf), or
// the vcmp a mask test reads (maskBranchCompare).
bool laneCondAfter(Op cc, const Instruction& cmp, LaneCond& c) {
    if (cmp.op != Op::VCMPSS_RRRI && cmp.op != Op::VCMPSD_RRRI) return laneCondOf(cc, laneFlagsOf(cmp.op), c);
    AvxPred pr;
    if (!maskBranchPredicate(cmp, cmovccToJcc(cc), pr)) return false;
    c = {LaneMask::Fp, false, pr};
    return true;
}

// How many instructions read `v` (`test v, v` is one; a phi on any edge), in the blocks that name it.
static size_t readsOf(VReg v, const MentionIndex& mentions) {
    size_t n = 0;
    VRegList uses;
    for (CFGBlock* b : mentions.blocksOf(v))
        for (const Instruction& in : b->irBlock->instructions) {
            uses.clear();
            if (in.op == OpRegistry::PHI) uses.assign(in.callArgs.begin(), in.callArgs.end());
            else InstrAccess::getUses(in, uses);
            if (std::find(uses.begin(), uses.end(), v) != uses.end()) ++n;
        }
    return n;
}

// A 32-bit integer op (an r32 op, size 4) on an f64 loop's qword bit lanes -- `k + 7` of an
// `i32(d)`: emitIntLaneForm's dword form, its high dwords cleared as the scalar write zero-extends,
// its flags from the operands shifted up 32 bits.
static bool dwordOnQword(const VecPlan& p, const Instruction& in) { return !p.intLanes && p.f64 && in.size == 4; }

// A compare of bools or truths at a wider width than the lanes' (`lb`), which is the same compare
// at theirs: two bools, a bool against an immediate, or a truth tested against zero.
static bool wideBoolCompare(const Instruction& c, const VecPlan& p, uint8_t lb) {
    if (c.size <= lb) return false;
    if (p.boolLanes.count(c.rs1) && (c.op == Op::CMP_RI || p.boolLanes.count(c.rs2))) return true;
    return p.truthLanes.count(c.rs1) &&
           ((c.op == Op::TEST_RR && c.rs2 == c.rs1) || (c.op == Op::CMP_RI && c.imm == 0));
}

// Whether an FP compare of doubles (`d64`) or of floats has a lane mask in plan `p`: one of the
// loop's own element; an f32 loop's double pairs, a half at a time; an f64 loop's half-width
// floats (halfF32), its four dword masks widened to the doubles' qwords (fpCompareMask).
static bool fpCompareHasLanes(const VecPlan& p, bool d64) {
    return !p.intLanes && (d64 == p.f64 || (d64 && p.pairF64) || (!d64 && p.halfF32));
}

// A branch on compare `c` taken by Jcc `taken` needs a lane mask: an FP `ucomis` of the
// loop's element type with an AVX predicate for `taken`, or an integer compare of lane data
// with a lane condition (the integer selects). `uniform` says whether a value is one for every lane
// (an invariant, broadcast). Declines by name otherwise.
static void declineNoLaneMask(const VecPlan& p, const Instruction& c, Op taken, const DefInstrMap& defIns,
                              const std::function<bool(VReg)>& uniform, std::vector<std::string>& declines) {
    AvxPred pred;
    LaneCond lc;
    const Instruction* mv = nullptr;
    if (const Instruction* vcmp = maskBranchCompare(c, defIns, mv)) {   // an FP `==`'s mask
        if (!fpCompareHasLanes(p, vcmp->op == Op::VCMPSD_RRRI))
            declines.push_back("a branch on an FP compare of the other element type (" + renderInstr(*vcmp) + ")");
        else if (!maskBranchPredicate(*vcmp, taken, pred))
            declines.push_back(std::string("a branch on an FP compare's mask that is not JE / JNE (") +
                               opToString(taken) + ")");
    } else if (c.op == Op::UCOMISD_RR || c.op == Op::UCOMISS_RR) {
        if (!fpCompareHasLanes(p, c.op == Op::UCOMISD_RR))
            declines.push_back("a branch on an FP compare of the other element type (" + renderInstr(c) + ")");
        else if (!ucomisJccPredicate(taken, pred))
            declines.push_back(std::string("a branch condition with no AVX predicate (") + opToString(taken) + ")");
    } else if (!p.intLanes && readsAny(c, p.bitLanes)) {
        // An FP loop's bit lanes compared (exp's `b - lo < span`), against an immediate,
        // other bit lanes or one value for every lane: at the element's width, as an int loop's.
        auto lane = [&](VReg r) { return p.bitLanes.count(r) || uniform(r); };
        const bool operandsLanes = (c.op == Op::CMP_RI || c.op == Op::TEST_RI) || (lane(c.rs1) && lane(c.rs2));
        const uint8_t lb = p.f64 ? 8 : 4;
        const bool dq = dwordOnQword(p, c);
        if ((c.size != lb && !wideBoolCompare(c, p, lb) && !dq) || !operandsLanes || !laneFlagSource(c, dq ? 4 : lb) ||
            !laneCondOf(jccToCmovcc(taken), laneFlagsOf(c.op), lc))
            declines.push_back("a branch on bit lanes with no lane condition at their width (" + renderInstr(c) + ", " +
                               opToString(taken) + ")");
    } else if (!p.intLanes || !readsAny(c, p.intData) || !laneFlagSource(c, p.intBytes) ||
               !laneCondOf(jccToCmovcc(taken), laneFlagsOf(c.op), lc)) {
        declines.push_back("a branch whose condition has no lane mask (" + renderInstr(c) + ", " +
                           opToString(taken) + ")");
    }
}

// The 4-byte extension an i64 sum adds (`sum += i64(v)`), when nothing but the sum's update
// reads it: the i32 lane value that sum widens. Null otherwise.
static const Instruction* widenedAddend(const Function& fn, const DefInstrMap& defIns, LoopInfo* L,
                                        const VecPlan::Reduction& r, const std::vector<const Instruction*>& body) {
    const Instruction* u = r.update;
    if (!u || r.load || !r.isInt || r.product || r.chain.size() != 1 || r.bytes != 8) return nullptr;
    const VReg a = sumRoot(fn, defIns, L, u->rs1) == r.acc ? u->rs2 : u->rs1;
    const Instruction* ext = defInstrOf(defIns, a);
    if (!ext || ext->op != Op::MOVX_RR || ext->size != 4) return nullptr;
    for (const Instruction* in : body)
        if (in != u && readsAny(*in, {ext->rd})) return nullptr;
    return ext;
}

// The interleave group `in` is a member of, or null.
static const VecPlan::Interleave* interleaveOf(const VecPlan& p, const Instruction* in) {
    for (const VecPlan::Interleave& g : p.interleaves)
        if (std::find(g.lane.begin(), g.lane.end(), in) != g.lane.end()) return &g;
    return nullptr;
}

// The widening sum (its index in p.reductions) whose extension or update `in` is, or -1.
static int widenSumOf(const VecPlan& p, const Instruction* in) {
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        const VecPlan::Reduction& r = p.reductions[ri];
        if (r.widenExt && (in == r.widenExt || in == r.update)) return static_cast<int>(ri);
    }
    return -1;
}

// The IV phi when `r` is it, or an extension of it to 8 bytes (`i64(i)`: a movsxd / mov of
// its 4 bytes, through copies) under ivNonNegative, where the extension changes no value;
// `r` otherwise.
static VReg ivRoot(const VecPlan& p, const DefInstrMap& defIns, VReg r) {
    if (!p.ivNonNegative) return r;
    VReg x = r;
    for (int hops = 0; hops < 8 && x != p.iv.ivPhiResult; ++hops) {
        const Instruction* d = defInstrOf(defIns, x);
        if (!d || !((d->op == Op::MOVX_RR && d->size == 4) || d->op == Op::COPY || d->op == Op::MOV_RR)) return r;
        x = d->rs1;
    }
    return x == p.iv.ivPhiResult ? x : r;
}

// A value the loop moves that lanes can carry (VecPlan::ivLanes): affine in L with a
// constant step (`k - i` too, the invariant folded into the recurrence's start), `width`
// bytes wide (the lanes', or 0 for any), in a loop whose vector iteration is VF consecutive
// iterations. Its step per iteration into `step`. A narrower IV is its lanes' values at a
// wider width when they are all non-negative (ivRoot). Lanes narrower than 8 bytes hold
// only a value's low bytes, so an extension or truncation from the lanes' width (a 32-bit
// move's, `u32(k - i)`) is the value under it there, when that is at least as wide.
// Its recurrence into `rec`. Why it is not, into `why` (for the trace).
static bool ivLaneStep(ScalarEvolution& sev, const VecPlan& p, const DefInstrMap& defIns, VReg r, int width,
                       int64_t& step, const Scev*& rec, std::string& why) {
    if (p.grouped || (p.iv.step != 1 && !p.descending) || p.iv.ivPhiResult == NO_REG) {
        why = "the loop's lanes are not consecutive iterations";
        return false;
    }
    const VReg root = ivRoot(p, defIns, r);
    const bool iv = root == p.iv.ivPhiResult;
    const Scev* v = sev.getSCEV(root);
    const bool lowBytes = v && width >= 1 && width < 8 && v->width == width &&
                          (v->kind == ScevKind::ZExt || v->kind == ScevKind::SExt || v->kind == ScevKind::Trunc);
    if (lowBytes) v = v->operands[0];
    const Scev* s = sev.affineAddRec(v, p.L);
    if (!ScalarEvolution::isAddRec(s) || s->loop != p.L || !ScalarEvolution::isConstant(s->step)) {
        why = "its SCEV is not affine in this loop with a constant step (" + sev.str(v) + ")";
        return false;
    }
    if (lowBytes ? s->width < width
                 : width != 0 && s->width != width &&
                       !(s->width < width && iv && p.ivNonNegative && p.iv.cmpWidth == s->width)) {
        why = "its recurrence is " + std::to_string(s->width) + " bytes wide, its lanes " + std::to_string(width) +
              (lowBytes ? " (under an extension from the lanes' width): " : ": ") + sev.str(s);
        return false;
    }
    // The step from one lane to the next: an iteration's, or in a descending loop (whose lane
    // j is j iterations EARLIER) its negation.
    step = p.descending ? -s->step->constVal : s->step->constVal;
    rec = s;
    return true;
}

// An int -> double convert (of the full register, or of its low 32 bits).
static bool isIntToF64(Op op) {
    return op == Op::CVTSI2SD_RR || op == Op::CVTSI2SD_R32_RR;
}

// A signed i32 load (`movsxd`) whose every reader in `body` converts it to a double: what
// `vcvtdq2pd` does from memory, four at a time.
static bool isConvertedI32Load(const Instruction& ld, const std::vector<const Instruction*>& body) {
    if (ld.op != Op::MOVX_RM || ld.size != 4 || !ld.hasFlag(FLAG_SIGNED)) return false;
    bool read = false;
    for (const Instruction* in : body) {
        if (in == &ld || !readsAny(*in, {ld.rd})) continue;
        if (!isIntToF64(in->op) || in->rs1 != ld.rd) return false;
        read = true;
    }
    return read;
}

// An int -> double or int -> float convert (of the full register, or of its low 32 bits).
static bool isIntToFP(Op op) {
    return isIntToF64(op) || op == Op::CVTSI2SS_RR || op == Op::CVTSI2SS_R32_RR;
}

// What an int -> FP convert reads, against its source's low dword as a signed number: that
// number (I32), the dword zero-extended (U32), or 64 bits of the source's own (I64).
enum class ConvertReads { I32, U32, I64, Unknown };
static ConvertReads convertReads(const Instruction& cvt, const DefInstrMap& defIns, const Function& fn) {
    if (cvt.op == Op::CVTSI2SD_R32_RR || cvt.op == Op::CVTSI2SS_R32_RR) return ConvertReads::I32;
    if (knownHighZeros(cvt.rs1, defIns, 0) >= 33) return ConvertReads::I32;   // under 2^31
    VReg v = cvt.rs1;
    const Instruction* d = defInstrOf(defIns, v);
    for (int k = 0; k < 8 && d && (d->op == Op::COPY || (d->op == Op::MOV_RR && d->size == 8)); ++k) {
        v = d->rs1;
        d = defInstrOf(defIns, v);
    }
    if (!d || d->op == OpRegistry::PHI) {
        const Function::VRegType ty = fn.typeOf(v);
        return ty.known && ty.bytes == 8 ? ConvertReads::I64 : ConvertReads::Unknown;
    }
    if (d->op == Op::MOVX_RR) {
        if (d->size != 4) return ConvertReads::Unknown;
        return d->hasFlag(FLAG_SIGNED) ? ConvertReads::I32 : ConvertReads::U32;
    }
    switch (d->operandBytes()) {
        case 4: return ConvertReads::U32;   // a 32-bit write clears the upper half
        case 8: return ConvertReads::I64;
        default: return ConvertReads::Unknown;
    }
}

// A byte load (`movzx` / `movsx`) whose every reader in `body`, through GPR copies, converts it
// to one FP type, `double(b)` or `float(b)` of a byte array: what an extending byte load
// (vpmovzxbd / vpmovsxbd) and vcvtdq2pd / vcvtdq2ps do, a vector of lanes at a time. Whether
// that type is double into `toF64` (when given).
static bool isConvertedByteLoad(const Instruction& ld, const std::vector<const Instruction*>& body, bool* toF64) {
    if (ld.op != Op::MOVX_RM || ld.size != 1) return false;
    std::vector<VReg> vals{ld.rd};   // the load's value and its copies
    int kind = -1;                   // 1: every reader makes a double; 0: a float
    for (size_t v = 0; v < vals.size(); ++v) {
        for (const Instruction* in : body) {
            if (in == &ld || !readsAny(*in, {vals[v]})) continue;
            if ((in->op == Op::MOV_RR || in->op == Op::COPY) && in->rs1 == vals[v] && in->rd != NO_REG) {
                if (vals.size() >= 8) return false;
                vals.push_back(in->rd);
                continue;
            }
            if (!isIntToFP(in->op) || in->rs1 != vals[v]) return false;
            const int k = isIntToF64(in->op) ? 1 : 0;
            if (kind >= 0 && k != kind) return false;
            kind = k;
        }
    }
    if (kind < 0) return false;
    if (toF64) *toF64 = kind == 1;
    return true;
}

// The instruction defining `v`, through GPR copies.
static const Instruction* defThroughCopies(const DefInstrMap& defIns, VReg v) {
    const Instruction* d = defInstrOf(defIns, v);
    for (int hops = 0; d && hops < 8 && (d->op == Op::MOV_RR || d->op == Op::COPY); ++hops)
        d = defInstrOf(defIns, d->rs1);
    return d;
}

// A plain 32-bit load: like any 32-bit write it zero-extends into the register (a u32).
static bool loadZeroExtends(const Instruction& ld) {
    return ld.op == Op::MOV_RM && ld.size == 4;
}

// The load that extends `from`-byte elements into `lane`-byte lanes as it loads, or NOP:
// a byte into an i32 lane, an i32 into an i64 one.
static Op extendingLoadOf(uint8_t from, uint8_t lane, bool sx) {
    if (from == 1 && lane == 4) return sx ? Op::VPMOVSXBD_RM : Op::VPMOVZXBD_RM;
    if (from == 1 && lane == 8) return sx ? Op::VPMOVSXBQ_RM : Op::VPMOVZXBQ_RM;
    if (from == 2 && lane == 4) return sx ? Op::VPMOVSXWD_RM : Op::VPMOVZXWD_RM;
    if (from == 2 && lane == 8) return sx ? Op::VPMOVSXWQ_RM : Op::VPMOVZXWQ_RM;
    if (from == 4 && lane == 8) return sx ? Op::VPMOVSXDQ_RM : Op::VPMOVZXDQ_RM;
    return OpRegistry::NOP;
}

// A `movx` of lane data that changes nothing: its operand, through copies, is a load that
// already made that extension of the same low bytes. IRGen widens an operand to the width
// it compares or computes at, after the load did.
// At byte and word lanes any extension from the lane's width or more is: it leaves the lane's own
// bits, and how the scalar register extends them matters only to a compare or a right shift at a
// wider width (narrowLaneExtension).
static bool isIdentityExtension(const VecPlan& p, const Instruction& in, const DefInstrMap& defIns) {
    if (in.op != Op::MOVX_RR || !p.intData.count(in.rs1)) return false;
    if (p.narrowLanes()) return in.extendSourceBytes() >= p.intBytes;
    const bool sx = in.hasFlag(FLAG_SIGNED);
    const Instruction* d = defInstrOf(defIns, in.rs1);
    for (int hops = 0; d && hops < 8 &&
                       (d->op == Op::MOV_RR || d->op == Op::COPY ||
                        (d->op == Op::MOVX_RR && d->size == in.size && d->hasFlag(FLAG_SIGNED) == sx));
         ++hops)
        d = defInstrOf(defIns, d->rs1);
    return d && d->size == in.size && (d->op == Op::MOVX_RM ? d->hasFlag(FLAG_SIGNED) == sx : loadZeroExtends(*d) && !sx);
}

// How an i64 lane value `v` came from 32 bits, through copies and repeated extensions: 1
// zero-extended (a u32 load), 2 sign-extended (an i32 load), 0 neither -- what decides
// whether a multiply of two such lanes is `vpmuludq` / `vpmuldq`.
static int ext32Kind(const VecPlan& p, VReg v, const DefInstrMap& defIns) {
    const Instruction* d = defInstrOf(defIns, v);
    for (int hops = 0; d && hops < 8 && (d->op == Op::MOV_RR || d->op == Op::COPY || isIdentityExtension(p, *d, defIns));
         ++hops)
        d = defInstrOf(defIns, d->rs1);
    if (!d || !p.extLoads.count(d) || d->size != 4) return 0;
    if (d->op == Op::MOVX_RM) return d->hasFlag(FLAG_SIGNED) ? 2 : 1;
    return loadZeroExtends(*d) ? 1 : 0;
}

// How the register holding an i32 lane value `v` extends it to 64 bits, through copies
// (MOV_RR copies all 64): 2 sign-extended (`movsxd`), 1 zero-extended (a 32-bit load or a
// `movzx`-style MOVX), 0 unknown.
static int i32RegExtension(VReg v, const DefInstrMap& defIns) {
    const Instruction* d = defInstrOf(defIns, v);
    for (int hops = 0; d && hops < 8 && (d->op == Op::MOV_RR || d->op == Op::COPY); ++hops)
        d = defInstrOf(defIns, d->rs1);
    if (!d || d->size != 4) return 0;
    if (d->op == Op::MOVX_RR || d->op == Op::MOVX_RM) return d->hasFlag(FLAG_SIGNED) ? 2 : 1;
    return loadZeroExtends(*d) ? 1 : 0;
}

// `imul` (8 bytes, in i32 lanes) as a mulhi (VecPlan::mulHi): a lane value times a constant
// -- the immediate, or a register a `mov` sets -- whose one reader in `body` takes the high
// half, an 8-byte SAR (the lane sign-extended, the constant in int32) or SHR (zero-extended,
// in uint32) by 32..63. False otherwise.
static bool mulHiOf(const Instruction& imul, const std::vector<const Instruction*>& body,
                    const DefInstrMap& defIns, VecPlan::MulHi& out) {
    if (imul.size != 8) return false;
    auto constantOf = [&](VReg r, int64_t& c) {
        const Instruction* k = defInstrOf(defIns, r);
        if (!k || k->op != Op::MOV_RI) return false;
        c = k->imm;
        return true;
    };
    VReg lane = imul.rs1;
    int64_t c = 0;
    if (imul.op == Op::IMUL_RI) c = imul.imm;
    else if (imul.op != Op::IMUL_RR) return false;
    else if (constantOf(imul.rs1, c)) lane = imul.rs2;
    else if (!constantOf(imul.rs2, c)) return false;
    const int ext = i32RegExtension(lane, defIns);
    if (ext == 2 ? (c < INT32_MIN || c > INT32_MAX) : (ext != 1 || c < 0 || c > int64_t(UINT32_MAX))) return false;
    const Instruction* shift = nullptr;
    for (const Instruction* in : body) {
        if (in == &imul || !readsAny(*in, {imul.rd})) continue;
        if (shift) return false;
        shift = in;
    }
    if (!shift || shift->op != (ext == 2 ? Op::SAR_RI : Op::SHR_RI) || shift->size != 8 || shift->rs1 != imul.rd ||
        shift->imm < 32 || shift->imm > 63)
        return false;
    out = {shift, lane, c};
    return true;
}

// A narrow lane's name in a decline: 1 or 2 bytes.
std::string narrowName(uint8_t lane) { return lane == 1 ? "byte" : "word"; }

// How the scalar register of `lane`-byte lane value `v` (1 or 2) extends its lane, through copies:
// 1 sign-extended (a `movsx` load or re-extension), 0 zero-extended, -1 neither (narrow arithmetic,
// whose bits above the lane no lane holds).
int narrowLaneExtension(VReg v, uint8_t lane, const DefInstrMap& defIns) {
    const Instruction* d = defInstrOf(defIns, v);
    for (int hops = 0; d && hops < 8 && (d->op == Op::MOV_RR || d->op == Op::COPY); ++hops)
        d = defInstrOf(defIns, d->rs1);
    if (!d) return -1;
    if ((d->op == Op::MOVX_RR && d->extendSourceBytes() == lane) || (d->op == Op::MOVX_RM && d->size == lane))
        return d->hasFlag(FLAG_SIGNED) ? 1 : 0;
    return -1;
}

// The shift of `lane`-byte lanes that immediate shift `in` is: its own op, but for a right shift
// wider than a narrow lane, which brings in the bits above it -- the lane's sign or zeros, as its
// operand's register extends it, whatever the scalar op does with its own top bits (a count is
// under the lane's width). OpRegistry::NOP where no extension is known.
Op narrowShiftOf(const Instruction& in, uint8_t lane, const DefInstrMap& defIns) {
    if (lane >= 4 || in.op == Op::SHL_RI || in.size == lane) return in.op;
    const int e = narrowLaneExtension(in.rs1, lane, defIns);
    return e < 0 ? OpRegistry::NOP : e == 1 ? Op::SAR_RI : Op::SHR_RI;
}

// A compare reading narrow lane data (bytes or words), at the compare's width w. At the lanes' own
// width it is their compare. Wider, each lane operand is its lane extended one way
// (narrowLaneExtension: a value narrow arithmetic computed has no extension, so it declines), and the
// compare orders as the lanes' compare -- unsigned for zero-extended lanes, as the Jcc says for
// sign-extended ones (laneMask, by VecPlan::narrowCmpSx) -- while each other operand lies in the
// extended lane's range: a constant checked here, an invariant at VC0 (a NarrowGuard), so it must be
// defined before the loop.
void planNarrowCompare(VecPlan& p, const Instruction& in, const LoopInfo* L, const DefBlockMap& defBlk,
                       const DefInstrMap& defIns, std::vector<std::string>& declines) {
    const uint8_t w = in.size, lane = p.intBytes;
    const std::string name = narrowName(lane);
    if (w != 1 && w != 2 && w != 4 && w != 8) {
        declines.push_back("a " + name + " compare with no width (" + renderInstr(in) + ")");
        return;
    }
    if (w < lane) {
        declines.push_back("a compare of part of a " + name + " lane (" + renderInstr(in) + ")");
        return;
    }
    if (w == lane) return;
    int ext = -2;
    for (VReg r : {in.rs1, in.op == Op::CMP_RR ? in.rs2 : NO_REG}) {
        if (r == NO_REG || !p.intData.count(r)) continue;
        const int e = narrowLaneExtension(r, lane, defIns);
        if (e < 0) {
            declines.push_back("a " + name + " compared wider than the " + name + ", of a value with no extension (" +
                               renderInstr(in) + ")");
            return;
        }
        if (ext >= 0 && e != ext) {
            declines.push_back("a compare of " + name + "s extended both ways (" + renderInstr(in) + ")");
            return;
        }
        ext = e;
    }
    const bool sx = ext == 1;
    p.narrowCmpSx[&in] = sx;
    // `v` as the compare reads it: sign-extended from w for sign-extended lanes, else unsigned.
    const int64_t values = int64_t(1) << (8 * lane);
    auto inRange = [&](int64_t v) {
        if (w < 8) {
            const int sh = 64 - 8 * w;
            v = sx ? (static_cast<int64_t>(static_cast<uint64_t>(v) << sh) >> sh)
                   : static_cast<int64_t>((static_cast<uint64_t>(v) << sh) >> sh);
        }
        return sx ? v >= -values / 2 && v < values / 2 : v >= 0 && v < values;
    };
    auto rangeDecline = [&]() {
        declines.push_back("a " + name + " compared with a constant outside the " + name + "'s range (" +
                           renderInstr(in) + ")");
    };
    if (in.op == Op::CMP_RI && !inRange(in.imm)) rangeDecline();
    for (VReg r : {in.rs1, in.op == Op::CMP_RR ? in.rs2 : NO_REG}) {
        if (r == NO_REG || p.intData.count(r)) continue;
        if (int64_t bits; constantBits(r, defIns, w == 8, bits)) {
            if (!inRange(bits)) rangeDecline();
            continue;
        }
        auto d = defBlk.find(r);
        if (d != defBlk.end() && L->contains(d->second)) {
            declines.push_back("a " + name + " compared with an invariant the loop computes (" + renderInstr(in) + ")");
            continue;
        }
        const bool have = std::any_of(p.narrowGuards.begin(), p.narrowGuards.end(), [&](const VecPlan::NarrowGuard& g) {
            return g.reg == r && g.width == w && g.sx == sx;
        });
        if (!have) p.narrowGuards.push_back({r, w, sx});
    }
}

// The narrow values an access's address holds -- through its base and index registers'
// defs in L -- that SCEV cannot keep inside their width over the trip: a 1-4 byte result
// other than the IV (an i16 `a + i`, an `i * 4` shifted at 16 bits). Where one wraps the
// address jumps, so the access is a stream only while none does (VecPlan::narrow). Read off
// the instructions, not SCEV's widths (an AddRec carries its IV's width: `a[i]`'s
// `{0,+,4}/w4` is computed at 64 bits); copies and extensions pass through, and the IV is
// bounded by the latch test.
static void narrowAddressValues(ScalarEvolution& sev, const Function& fn, const Instruction& access, const LoopInfo* L,
                                VReg ivPhi, const DefBlockMap& defBlk, const DefInstrMap& defIns,
                                std::vector<VecPlan::NarrowIndex>& out) {
    std::vector<VReg> work{memBaseReg(access), memIndexReg(access)};
    VRegSet seen;
    while (!work.empty()) {
        const VReg r = work.back();
        work.pop_back();
        if (r == NO_REG || r == ivPhi || !seen.insert(r).second) continue;
        auto b = defBlk.find(r);
        if (b == defBlk.end() || !L->contains(b->second)) continue;   // invariant
        const Instruction* d = defInstrOf(defIns, r);
        if (!d) continue;
        int width = 8;
        bool sgn = false;
        if (d->op == OpRegistry::PHI) {   // another recurrence: its own width
            const Function::VRegType t = fn.typeOf(r);
            width = t.known ? t.bytes : 8;
            sgn = t.isSigned;
        } else if (d->op != Op::MOVX_RR && d->op != Op::MOV_RR && d->op != Op::COPY) {
            width = d->size;
            sgn = d->hasFlag(FLAG_SIGNED);
        }
        if (width >= 1 && width <= 4 && !sev.valueFits(sev.getSCEV(r), width, sgn))
            out.push_back({r, static_cast<uint8_t>(width), sgn, nullptr, 0, false});
        if (d->op == OpRegistry::PHI) continue;
        VRegList uses;
        InstrAccess::getUses(*d, uses);
        work.insert(work.end(), uses.begin(), uses.end());
    }
}

// Whether `v` is a flat sum's lane data: an integer loop's intData, an FP loop's fpData.
static bool flatLane(const VecPlan& p, VReg v) {
    return p.intLanes ? p.intData.count(v) != 0 : p.fpData.count(v) != 0;
}

// An interleave group of loads, members by lane, that only a flat sum can widen (integers,
// or FP under fp-reassociate), and its decline otherwise.
struct FlatGroup {
    std::vector<const Instruction*> byLane;
    std::string decline;
    bool asGroup;   // an interleave group if it is no flat sum (three qwords)
};

// Whether the loop is a flat sum over `groups` (VecPlan::flatU), and if so its plan: one
// integer sum of adds, every member computing the same code from its own loads -- member
// 0's, op for op, each operand the counterpart or the same invariant -- and the sum taking
// each member's result exactly once through adds. False with the reason otherwise.
static bool planFlatGroups(VecPlan& p, const std::vector<FlatGroup>& groups, const Function& fn,
                           const DefInstrMap& defIns, std::string& why) {
    const size_t U = groups.front().byLane.size();
    if (p.reductions.size() != 1) {
        why = "not one sum";
        return false;
    }
    const PlanReduction& r = p.reductions.front();
    // An FP sum only reassociated (fp-reassociate): the flat order adds the members across
    // the iterations, the source within each.
    const bool fpSum = !r.isInt && !r.ordered && !p.intLanes;
    if (!(r.isInt || fpSum) || r.counted() || r.product || r.minmax || r.load || r.store || r.widenExt || !r.phi) {
        why = "not a sum kept in a register (an FP one only under fp-reassociate)";
        return false;
    }
    auto flatAdd = [&](const Instruction& in) {   // the sum's add, at its width
        return r.isInt ? in.op == Op::ADD_RR && in.size == r.bytes : in.op == (r.f64 ? Op::ADDSD_RR : Op::ADDSS_RR);
    };
    for (const Instruction* s : r.chain)
        if (!flatAdd(*s)) {
            why = "a step of the sum that is not an add (" + renderInstr(*s) + ")";
            return false;
        }
    if (fpSum)
        for (const Instruction* in : p.body) {
            const VReg d = InstrAccess::getDef(*in);
            if (d != NO_REG && fn.typeOf(d).xmm) p.fpData.insert(d);
        }
    if (!p.inductions.empty() || !p.ivLanes.empty() || !p.interleaves.empty() || !p.hoisted.empty() ||
        p.descending || p.early.cmp || !p.mulHi.empty()) {
        why = "more than loads, lane code and the sum";
        return false;
    }
    // The positions present (a group with gaps has null ones), the same in every group; the
    // lowest is the template the others must repeat.
    uint32_t present = 0;
    for (size_t m = 0; m < U; ++m)
        if (groups.front().byLane[m]) present |= 1u << m;
    std::vector<size_t> members;
    for (size_t m = 0; m < U; ++m)
        if (present & (1u << m)) members.push_back(m);
    if (members.empty()) {
        why = "no member";
        return false;
    }
    const size_t first = members.front();
    FlatMap<const Instruction*, std::pair<size_t, size_t>> loadAt;   // -> (group, member)
    for (size_t g = 0; g < groups.size(); ++g) {
        if (groups[g].byLane.size() != U) {
            why = "groups of different sizes";
            return false;
        }
        for (size_t m = 0; m < U; ++m) {
            if (static_cast<bool>(groups[g].byLane[m]) != static_cast<bool>(present & (1u << m))) {
                why = "groups with different gaps";
                return false;
            }
            if (groups[g].byLane[m]) loadAt[groups[g].byLane[m]] = {g, m};
        }
    }
    // Each lane value's member (-1: an add combining members), and each member's code in order.
    VRegMap<int> tag;
    std::vector<std::vector<const Instruction*>> code(U);
    FlatSet<const Instruction*> combine;
    const FlatSet<const Instruction*> steps(r.chain.begin(), r.chain.end());
    VRegSet partial{r.acc};   // the sum's values, through copies
    for (const Instruction* s : r.chain) partial.insert(s->rd);
    std::vector<const Instruction*> partialCopies;   // dropped with the steps: the sum is VB's
    // A value through the body's register copies (an FP add copies its left operand first:
    // `movss x69, x61 ; addss x70, x69, x68`), so a copy is no member code of its own.
    const FlatSet<const Instruction*> inBody(p.body.begin(), p.body.end());
    auto isCopy = isBodyRegCopy;
    auto through = [&](VReg v) { return throughBodyCopies(v, defIns, inBody); };
    std::vector<const Instruction*> laneCopies;   // copies of lane values, decided below
    for (const Instruction* in : p.body) {
        if (isMemStore(in->op)) {
            why = "a store (" + renderInstr(*in) + ")";
            return false;
        }
        if (auto it = loadAt.find(in); it != loadAt.end()) {
            tag[in->rd] = static_cast<int>(it->second.second);
            code[it->second.second].push_back(in);
            continue;
        }
        if (isMemLoad(in->op)) {
            why = "a load in no group (" + renderInstr(*in) + ")";
            return false;
        }
        const VReg d = InstrAccess::getDef(*in);
        if (d == NO_REG || !flatLane(p, d) || steps.count(in)) continue;
        if (isCopy(*in) && partial.count(in->rs1)) {
            partial.insert(d);
            partialCopies.push_back(in);
            continue;
        }
        if (isCopy(*in)) {
            laneCopies.push_back(in);
            continue;
        }
        // (A select reads flags some member's compare wrote, and the members interleave in
        // the body; the flags every ALU op writes are otherwise dead.)
        if (InstrAccess::flagUses(*in, fn) != 0) {
            why = "lane code that reads the flags (" + renderInstr(*in) + ")";
            return false;
        }
        VRegList uses;
        InstrAccess::getUses(*in, uses);
        int t = -2;   // none seen yet
        bool mixed = false;
        for (VReg u : uses) {
            if (!flatLane(p, u)) continue;   // an invariant: the counterparts must share it
            auto it = tag.find(through(u));
            if (it == tag.end()) {
                why = "lane data from outside the groups (" + renderInstr(*in) + ")";
                return false;
            }
            if (t == -2) t = it->second;
            else if (t != it->second) mixed = true;
        }
        if (t >= 0 && !mixed) {
            tag[d] = t;
            code[static_cast<size_t>(t)].push_back(in);
            continue;
        }
        if (!flatAdd(*in)) {
            why = "members combined other than by an add (" + renderInstr(*in) + ")";
            return false;
        }
        tag[d] = -1;
        combine.insert(in);
    }
    // Member m's code is the first member's: op for op, a lane operand the counterpart's (the
    // same position in its own code), any other operand the same register.
    FlatMap<const Instruction*, size_t> pos;
    for (size_t m : members) {
        if (code[m].size() != code[first].size()) {
            why = "members of different code";
            return false;
        }
        for (size_t k = 0; k < code[m].size(); ++k) pos[code[m][k]] = k;
    }
    auto counterpart = [&](VReg a, VReg b, size_t m) {
        a = through(a);
        b = through(b);
        auto ta = tag.find(a);
        if (ta == tag.end()) return a == b;
        auto tb = tag.find(b);
        const Instruction* da = defInstrOf(defIns, a);
        const Instruction* db = defInstrOf(defIns, b);
        return ta->second == static_cast<int>(first) && tb != tag.end() && tb->second == static_cast<int>(m) &&
               da && db && pos.at(da) == pos.at(db);
    };
    for (size_t k = 0; k < code[first].size(); ++k) {
        const Instruction& a = *code[first][k];
        for (size_t m : members) {
            if (m == first) continue;
            const Instruction& b = *code[m][k];
            bool same = a.op == b.op && a.size == b.size && a.flags == b.flags && a.imm == b.imm;
            if (same && loadAt.count(&a))
                same = loadAt.count(&b) && loadAt.at(&b).first == loadAt.at(&a).first;
            else if (same)   // a LEA's scale and displacement too: `x * 3` against `x * 5`
                same = a.operand() == b.operand() && counterpart(a.rs1, b.rs1, m) && counterpart(a.rs2, b.rs2, m);
            if (!same) {
                why = "member " + std::to_string(m) + " does not repeat member " + std::to_string(first) + " (" +
                      renderInstr(b) + " for " + renderInstr(a) + ")";
                return false;
            }
        }
    }
    // The values the sum takes: each member's once, through the combining adds.
    std::vector<VReg> leaf(U, NO_REG);
    std::function<bool(VReg)> collect = [&](VReg v) {
        v = through(v);
        auto it = tag.find(v);
        if (it == tag.end()) return false;
        if (it->second == -1) {
            const Instruction* c = defInstrOf(defIns, v);
            return collect(c->rs1) && collect(c->rs2);
        }
        VReg& slot = leaf[static_cast<size_t>(it->second)];
        if (slot != NO_REG) return false;
        slot = v;
        return true;
    };
    for (const Instruction* s : r.chain)
        if (!collect(partial.count(s->rs1) ? s->rs2 : s->rs1)) {
            why = "the sum does not take each member's value once through adds";
            return false;
        }
    for (size_t m : members)
        if (leaf[m] == NO_REG || (m != first && !counterpart(leaf[first], leaf[m], m))) {
            why = "the sum takes member " + std::to_string(m) + "'s value from elsewhere in its code";
            return false;
        }
    // Nothing else reads a member's values: only its own code, and its value the combining.
    const FlatSet<const Instruction*> copySet(laneCopies.begin(), laneCopies.end());
    FlatMap<const Instruction*, int> codeMember;   // a member's code -> the member
    for (size_t m = 0; m < U; ++m)
        for (const Instruction* in : code[m]) codeMember[in] = static_cast<int>(m);
    for (const Instruction* in : p.body) {
        if (copySet.count(in)) continue;           // a copy is its source, read where it is
        VRegList uses;
        InstrAccess::getUses(*in, uses);
        auto cm = codeMember.find(in);
        for (VReg u : uses) {
            auto it = tag.find(through(u));
            if (it == tag.end()) continue;
            const bool combining = combine.count(in) || steps.count(in);
            const bool ok = it->second == -1 ? combining
                          : (cm != codeMember.end() && cm->second == it->second) ||
                            (combining && through(u) == leaf[static_cast<size_t>(it->second)]);
            if (!ok) {
                why = "a member's value read elsewhere (" + renderInstr(*in) + ")";
                return false;
            }
        }
    }
    // Cost, in instructions, as FlatMapRun::costOk counts it: a chunk (VF slots of the
    // groups) runs the first member's code once, a mask when the groups have gaps, and the
    // sum's add, against the scalar loop's VF / U groups of every member's code, the
    // combining adds and the sum's step. A group with gaps reads all U slots to keep its
    // members, so a wide group in wide lanes reads more than the scalar loop does: an int
    // field of a 32-byte struct summed into a size_t is 3 a chunk of 4 against 2 a struct of
    // 8, and widened ran 2.1x slower (bench/cpp_std's array traverse).
    const size_t vectorOps = code[first].size() + (members.size() != U ? 1 : 0) + 1;
    size_t scalarOps = combine.size() + r.chain.size();
    for (size_t m : members) scalarOps += code[m].size();
    why = std::to_string(vectorOps) + " vector instructions a chunk of " + std::to_string(p.vf) +
          " against " + std::to_string(scalarOps) + " scalar a struct of " + std::to_string(U);
    if (U * vectorOps >= static_cast<size_t>(p.vf) * scalarOps) return false;
    p.flatU = static_cast<int>(U);
    p.flatRoot = leaf[first];
    p.flatFirst = static_cast<int>(first);
    p.flatPresent = present;
    p.flatGaps = members.size() != U;
    for (const FlatGroup& g : groups) p.flatLoads.insert(g.byLane[first]);
    for (size_t m : members)
        if (m != first) p.dropped.insert(code[m].begin(), code[m].end());
    p.dropped.insert(combine.begin(), combine.end());
    p.dropped.insert(r.chain.begin(), r.chain.end());
    p.dropped.insert(partialCopies.begin(), partialCopies.end());
    // A copy goes with what it copies: kept for the first member's values (VB widens that
    // code), dropped for another member's or a combined value.
    for (const Instruction* c : laneCopies) {
        auto it = tag.find(through(c->rs1));
        if (it == tag.end() || it->second != static_cast<int>(first)) p.dropped.insert(c);
    }
    return true;
}

// The state planFlatMap's phases share: the plan being made, the loop's analyses, and what
// each phase learns of the groups' members.
struct FlatMapRun {
    VecPlan& p;
    const std::vector<std::vector<const Instruction*>>& groups;
    const FlatMap<const Instruction*, std::vector<const Instruction*>>& dups;
    const std::vector<VecAccess>& accesses;
    const FlatMap<const Instruction*, const VecAccess*>& accessIndex;
    const FlatMap<const Instruction*, int>& bodyPos;
    ScalarEvolution& sev;
    LoopInfo* L;
    const DefBlockMap& defBlk;
    const DefInstrMap& defIns;
    const Function& fn;
    std::string& why;

    FlatMapRun(VecPlan& p_, const std::vector<std::vector<const Instruction*>>& groups_,
               const FlatMap<const Instruction*, std::vector<const Instruction*>>& dups_,
               const std::vector<VecAccess>& accesses_,
               const FlatMap<const Instruction*, const VecAccess*>& accessIndex_,
               const FlatMap<const Instruction*, int>& bodyPos_, ScalarEvolution& sev_, LoopInfo* L_,
               const DefBlockMap& defBlk_, const DefInstrMap& defIns_, const Function& fn_, std::string& why_)
        : p(p_), groups(groups_), dups(dups_), accesses(accesses_), accessIndex(accessIndex_), bodyPos(bodyPos_),
          sev(sev_), L(L_), defBlk(defBlk_), defIns(defIns_), fn(fn_), why(why_) {}

    const size_t G = groups.front().size();
    const uint8_t laneBytes = p.intLanes ? p.intBytes : (p.f64 ? 8 : 4);
    FlatMap<const Instruction*, std::pair<size_t, size_t>> memberOf{};   // -> (group, member)
    std::vector<bool> isStoreGroup = std::vector<bool>(groups.size());
    FlatMap<const Scev*, std::vector<int64_t>> storedAt{};
    FlatMap<const Scev*, int> firstStore{};   // a base's first store in the body
    std::vector<const VecAccess*> lead = std::vector<const VecAccess*>(groups.size(), nullptr);   // member 0's record
    FlatSet<const Instruction*> inBody{};
    VRegMap<int> tag{};
    std::vector<std::vector<const Instruction*>> code = std::vector<std::vector<const Instruction*>>(G);
    FlatMap<const Instruction*, size_t> pos{};
    std::vector<int> rep = std::vector<int>(G, -1);
    FlatMap<const Instruction*, std::vector<VecPlan::MapMixed>> mixed{};

    bool eligible();
    uint8_t elemBytesOf(const Instruction& in) const;
    bool plainMove(const Instruction& in) const;
    bool indexMembers();
    bool checkOverlaps();
    VReg through(VReg v);
    bool laneData(const Instruction& in, VReg d);
    bool vpValue(VReg r);
    bool tagMembers();
    bool isLane(VReg v);
    bool repeatsOperand(VReg ra, VReg rb, size_t r, size_t m);
    bool immOperand(const Instruction& a);
    bool repeats(size_t r, size_t m);
    void classify();
    bool costOk();
    bool findMixed();
    void commitPlan();
};

// Rejects a group size, plan state or lane width a flat map cannot handle.
bool FlatMapRun::eligible() {
    if (G < 2 || G > 8) {
        why = "a group of " + std::to_string(G);
        return false;
    }
    if (!p.reductions.empty() || !p.inductions.empty() || !p.ivLanes.empty() || !p.gathers.empty() ||
        !p.hoisted.empty() || p.descending || p.early.cmp || p.pred.any() || p.grouped || !p.mulHi.empty() ||
        p.flatU || !p.cvtLoads.empty() || !p.ivConverts.empty()) {
        why = "more than group loads, lane code and group stores";
        return false;
    }
    if (laneBytes < 4) {   // the stores' blends are by dword
        why = "lanes of " + std::to_string(laneBytes) + " byte(s)";
        return false;
    }
    return true;
}

uint8_t FlatMapRun::elemBytesOf(const Instruction& in) const {
    if (in.op == Op::MOVSD_RM || in.op == Op::MOVSD_MR) return 8;
    if (in.op == Op::MOVSS_RM || in.op == Op::MOVSS_MR) return 4;
    return in.size;
}

bool FlatMapRun::plainMove(const Instruction& in) const {
    if (!p.intLanes) return isPlainFpMove(in.op);
    return in.op == Op::MOV_RM || in.op == Op::MOVX_RM || in.op == Op::MOV_MR || in.op == Op::MOV_MI;
}

// Every group member and its repeats placed in the body at a register address, a plain move of
// the lanes' width, and every access of the loop one of them.
bool FlatMapRun::indexMembers() {
    for (size_t g = 0; g < groups.size(); ++g) {
        if (groups[g].size() != G) {
            why = "groups of different sizes";
            return false;
        }
        isStoreGroup[g] = isMemStore(groups[g][0]->op);   // (position 0 is always present)
        for (size_t m = 0; m < G; ++m) {
            const Instruction* in = groups[g][m];
            if (!in) {
                if (isStoreGroup[g]) {
                    why = "a store group with gaps";
                    return false;
                }
                continue;   // a load group's gap: read whole if a store group writes it (below)
            }
            // Every access is moved by its place in the body, through a register address.
            auto placed = [&](const Instruction* x) {
                if (bodyPos.count(x) && x->holdsOperand<OpndAddr>()) return true;
                why = "a group member outside the body or not at a register address (" + renderInstr(*x) + ")";
                return false;
            };
            if (!placed(in)) return false;
            auto d = dups.find(in);
            const std::vector<const Instruction*> none;
            for (const Instruction* x : d == dups.end() ? none : d->second) {
                if (!placed(x)) return false;
                if (x->op != in->op || x->size != in->size || x->flags != in->flags) {
                    why = "a second load of a member's element of another form (" + renderInstr(*x) + ")";
                    return false;
                }
                memberOf[x] = {g, m};   // the same element again: the member's vector
            }
            if (!plainMove(*in) || elemBytesOf(*in) != laneBytes || p.extLoads.count(in)) {
                why = "a group member no plain move of the lanes' width";
                return false;
            }
            memberOf[in] = {g, m};
        }
    }
    for (const VecAccess& a : accesses)
        if (!memberOf.count(a.in)) {
            why = "an access outside the groups (" + renderInstr(*a.in) + ")";
            return false;
        }
    return true;
}

bool FlatMapRun::checkOverlaps() {
    // A chunk reads its load groups before it writes its store groups: a load group and a
    // store group of one base must name the same elements (`p[i].x = f(p[i].x)`), so that
    // moving the accesses cannot reorder two that meet. Store groups by base, then each
    // load group looked up.
    for (size_t g = 0; g < groups.size(); ++g) {
        auto it = accessIndex.find(groups[g][0]);
        if (it == accessIndex.end()) {
            why = "a group member with no access record";
            return false;
        }
        lead[g] = it->second;
        if (!isStoreGroup[g]) continue;
        const Scev* base = sev.rangeBaseOf(lead[g]->start);
        storedAt[base].push_back(ScalarEvolution::constOffsetOf(lead[g]->start));
        for (const Instruction* st : groups[g]) {
            auto [f, fresh] = firstStore.emplace(base, bodyPos.at(st));
            if (!fresh) f->second = std::min(f->second, bodyPos.at(st));
        }
    }
    // A second load of an element is its member's first only while nothing has stored there.
    for (size_t g = 0; g < groups.size(); ++g) {
        if (isStoreGroup[g]) continue;
        auto f = firstStore.find(sev.rangeBaseOf(lead[g]->start));
        if (f == firstStore.end()) continue;
        for (const Instruction* in : groups[g]) {
            auto d = in ? dups.find(in) : dups.end();
            if (d == dups.end()) continue;
            for (const Instruction* x : d->second)
                if (bodyPos.at(x) > f->second) {
                    why = "a second load of an element after a store to its base (" + renderInstr(*x) + ")";
                    return false;
                }
        }
    }
    for (size_t g = 0; g < groups.size(); ++g) {
        if (isStoreGroup[g]) continue;
        auto it = storedAt.find(sev.rangeBaseOf(lead[g]->start));
        const bool gaps = std::find(groups[g].begin(), groups[g].end(), nullptr) != groups[g].end();
        if (it == storedAt.end()) {
            if (gaps) {   // its gaps' bytes may be no memory the loop may touch
                why = "a load group with gaps no store group writes whole";
                return false;
            }
            continue;
        }
        const int64_t off = ScalarEvolution::constOffsetOf(lead[g]->start);
        for (int64_t s : it->second)
            if (s != off) {
                why = "a load group and a store group of one base at different elements";
                return false;
            }
    }
    return true;
}

VReg FlatMapRun::through(VReg v) {
    return throughBodyCopies(v, defIns, inBody);
}

bool FlatMapRun::laneData(const Instruction& in, VReg d) {
    if (d == NO_REG) return false;
    if (p.intLanes) return p.intData.count(d) != 0;
    return fn.typeOf(d).xmm && !invariantThroughChain(in, L, defBlk, defIns, fn, 0);
}

// A value the widener can splat in VP: defined before the loop, or a constant.
bool FlatMapRun::vpValue(VReg r) {
    auto b = defBlk.find(r);
    int64_t bits;
    return b == defBlk.end() || !L->contains(b->second) || constantBits(r, defIns, laneBytes == 8, bits);
}

bool FlatMapRun::tagMembers() {
    // Member tags, through register copies.
    inBody.insert(p.body.begin(), p.body.end());
    for (const Instruction* in : p.body) {
        if (auto it = memberOf.find(in); it != memberOf.end()) {
            const int m = static_cast<int>(it->second.second);
            if (isMemStore(in->op)) {
                if (in->op != Op::MOV_MI) {
                    auto t = tag.find(through(in->rs1));
                    if (t != tag.end() && t->second != m) {
                        why = "member " + std::to_string(m) + " stores member " + std::to_string(t->second) +
                              "'s value (" + renderInstr(*in) + ")";
                        return false;
                    }
                    if (t == tag.end() && laneData(*in, in->rs1)) {
                        why = "a store of lane data from outside the groups (" + renderInstr(*in) + ")";
                        return false;
                    }
                    if (t == tag.end() && !vpValue(in->rs1)) {   // splat in VP
                        why = "a store of a value the loop computes from no group (" + renderInstr(*in) + ")";
                        return false;
                    }
                }
            } else {
                tag[in->rd] = m;
            }
            code[static_cast<size_t>(m)].push_back(in);
            continue;
        }
        if (isMemLoad(in->op) || isMemStore(in->op) || writesMemory(in->op)) {
            why = "an access in no group (" + renderInstr(*in) + ")";
            return false;
        }
        const VReg d = InstrAccess::getDef(*in);
        VRegList uses;
        InstrAccess::getUses(*in, uses);
        int t = -1;
        for (VReg u : uses) {
            auto it = tag.find(through(u));
            if (it == tag.end()) continue;
            if (t >= 0 && t != it->second) {
                why = "members mix (" + renderInstr(*in) + ")";
                return false;
            }
            t = it->second;
        }
        if (t < 0) {
            if (laneData(*in, d)) {
                why = "lane data from outside the groups (" + renderInstr(*in) + ")";
                return false;
            }
            continue;   // address arithmetic or an invariant
        }
        if (d == NO_REG || !laneData(*in, d) || InstrAccess::flagUses(*in, fn) != 0) {
            why = "a member's value read by something other than its lane code (" + renderInstr(*in) + ")";
            return false;
        }
        tag[d] = t;
        code[static_cast<size_t>(t)].push_back(in);
    }
    return true;
}

bool FlatMapRun::isLane(VReg v) {
    return tag.count(through(v)) != 0;
}

// Whether b's operand repeats a's: a lane operand the counterpart (the same place in
// member m's code as in member r's), any other operand anything that is not lane data.
bool FlatMapRun::repeatsOperand(VReg ra, VReg rb, size_t r, size_t m) {
    const VReg ta = through(ra), tb = through(rb);
    auto ia = tag.find(ta);
    auto ib = tag.find(tb);
    if (ia == tag.end()) return ib == tag.end();
    const Instruction* da = defInstrOf(defIns, ta);
    const Instruction* db = defInstrOf(defIns, tb);
    if (ib == tag.end() || ia->second != static_cast<int>(r) || ib->second != static_cast<int>(m) || !da || !db)
        return false;
    auto pa = pos.find(da), pb = pos.find(db);
    return pa != pos.end() && pb != pos.end() && pa->second == pb->second;
}

// An immediate a class's members may differ in: an integer lane op's operand. Not at byte
// lanes: a per-lane operand vector is a blend by dwords (blendByLane).
bool FlatMapRun::immOperand(const Instruction& a) {
    IntLaneForm f;
    return p.intLanes && p.intBytes != 1 && intLaneFormOf(a, p.intBytes, f) && f.packed != OpRegistry::NOP && !f.shift &&
           (f.a == IntLaneForm::Src::Imm || f.b == IntLaneForm::Src::Imm);
}

bool FlatMapRun::repeats(size_t r, size_t m) {
    if (code[r].size() != code[m].size()) return false;
    for (size_t k = 0; k < code[r].size(); ++k) {
        const Instruction& a = *code[r][k];
        const Instruction& b = *code[m][k];
        if (a.op != b.op || a.size != b.size || a.flags != b.flags) return false;
        if (auto ma = memberOf.find(&a); ma != memberOf.end()) {   // an access: of the same group
            auto mb = memberOf.find(&b);
            if (mb == memberOf.end() || mb->second.first != ma->second.first) return false;
            if (isMemStore(a.op) && a.op != Op::MOV_MI && !repeatsOperand(a.rs1, b.rs1, r, m)) return false;
            continue;
        }
        const opshape::OperandShape sh = opshape::operandShape(a.op);
        if (sh.rs1.isUse() && !repeatsOperand(a.rs1, b.rs1, r, m)) return false;
        if (sh.rs2.isUse() && !repeatsOperand(a.rs2, b.rs2, r, m)) return false;
        if (a.imm != b.imm && !immOperand(a)) return false;
        if (!(a.operand() == b.operand())) return false;   // a LEA's scale and displacement (`x * 3`, `x * 5`)
    }
    return true;
}

void FlatMapRun::classify() {
    // Each member's code in order, its instructions' places in it.
    for (size_t m = 0; m < G; ++m)
        for (size_t k = 0; k < code[m].size(); ++k) pos[code[m][k]] = k;
    // Classes: member m joins the first earlier representative whose code it repeats.
    for (size_t m = 0; m < G; ++m) {
        for (size_t r = 0; r < m && rep[m] < 0; ++r)
            if (rep[r] == static_cast<int>(r) && repeats(r, m)) rep[m] = static_cast<int>(r);
        if (rep[m] < 0) rep[m] = static_cast<int>(m);
    }
}

bool FlatMapRun::costOk() {
    // Cost, in instructions per chunk (VF elements): each class's code once, each load group
    // one load, each store group one store and a blend per class past the first -- against
    // the scalar loop's VF / G structs of every member's code. More classes is more of the
    // vector computed and thrown away.
    size_t classes = 0, scalarOps = 0, vectorOps = 0, loadGroups = 0, storeGroups = 0;
    for (size_t g = 0; g < groups.size(); ++g) (isStoreGroup[g] ? storeGroups : loadGroups) += 1;
    for (size_t m = 0; m < G; ++m) {
        scalarOps += code[m].size();
        if (rep[m] != static_cast<int>(m)) continue;
        ++classes;
        for (const Instruction* in : code[m]) vectorOps += !memberOf.count(in);
    }
    vectorOps += loadGroups + storeGroups * classes;
    if (G * vectorOps >= static_cast<size_t>(p.vf) * scalarOps) {
        why = std::to_string(classes) + " member classes: " + std::to_string(vectorOps) +
              " vector instructions a chunk against " + std::to_string(scalarOps) + " scalar a struct";
        return false;
    }
    return true;
}

bool FlatMapRun::findMixed() {
    auto isCopy = isBodyRegCopy;
    // The mixed operands: per representative instruction and slot, the class's members' values
    // where any differs from the representative's. Only a packed op takes one (its operand
    // read through the widener's lane-operand hook), and only in a slot of its own.
    for (size_t r = 0; r < G; ++r) {
        if (rep[r] != static_cast<int>(r)) continue;
        for (size_t k = 0; k < code[r].size(); ++k) {
            const Instruction& a = *code[r][k];
            if (memberOf.count(&a)) continue;   // a store takes each member's own value (widenLoop)
            const opshape::OperandShape sh = opshape::operandShape(a.op);
            auto record = [&](VecPlan::MapSlot slot, auto valueOf) {
                std::vector<VecPlan::MapValue> by(G, valueOf(a));
                bool differs = false;
                for (size_t m = r + 1; m < G; ++m) {
                    if (rep[m] != static_cast<int>(r)) continue;
                    by[m] = valueOf(*code[m][k]);
                    differs = differs || by[m].reg != by[r].reg || by[m].imm != by[r].imm;
                }
                if (differs) mixed[&a].push_back({slot, std::move(by)});
                return differs;
            };
            const bool m1 = sh.rs1.isUse() && !isLane(a.rs1) &&
                            record(VecPlan::MapSlot::Rs1, [](const Instruction& x) { return VecPlan::MapValue{x.rs1, 0}; });
            const bool m2 = sh.rs2.isUse() && !isLane(a.rs2) &&
                            record(VecPlan::MapSlot::Rs2, [](const Instruction& x) { return VecPlan::MapValue{x.rs2, 0}; });
            const bool mi = immOperand(a) &&
                            record(VecPlan::MapSlot::Imm, [](const Instruction& x) { return VecPlan::MapValue{NO_REG, x.imm}; });
            if (!(m1 || m2 || mi)) continue;
            IntLaneForm f;
            const bool packed = p.intLanes ? p.intBytes != 1 && intLaneFormOf(a, p.intBytes, f) &&
                                                 f.packed != OpRegistry::NOP && !f.shift
                                           : !isCopy(a) && packedOf(a.op) != OpRegistry::NOP && a.rs3 == NO_REG;
            if (!packed || ((m1 || m2) && a.rs1 == a.rs2)) {
                why = "members that differ in an operand of " + renderInstr(a) + " (no packed op takes it per lane)";
                return false;
            }
            // Its per-lane vector is built in VP, from registers defined there already.
            for (const VecPlan::MapMixed& x : mixed[&a])
                for (const VecPlan::MapValue& v : x.byMember) {
                    if (v.reg != NO_REG && !vpValue(v.reg)) {
                        why = "members that differ in an operand the loop computes (" + renderInstr(a) + ")";
                        return false;
                    }
                }
        }
    }
    return true;
}

void FlatMapRun::commitPlan() {
    // Each group moved to one access: a load group's first the body reads, a store group's last
    // it writes -- the clone of that member's access, moved back to member 0's element.
    p.mapGroups.clear();
    p.mapAt.clear();
    for (size_t g = 0; g < groups.size(); ++g) {
        size_t at = 0;
        for (size_t m = 0; m < G; ++m) {
            if (!groups[g][m]) continue;
            const int here = bodyPos.at(groups[g][m]), best = bodyPos.at(groups[g][at]);   // placed (above)
            if (isStoreGroup[g] ? here > best : here < best) at = m;
        }
        // Member 0's address registers, each defined before the moved access (or outside the
        // body), let it be the clone; a store's value is not part of its address.
        const Instruction* zero = groups[g][0];
        const int atPos = bodyPos.at(groups[g][at]);
        bool zeroReady = true;
        InstrAccess::forEachUseSlot(*zero, [&](VReg u) {
            if (isStoreGroup[g] && zero->op != Op::MOV_MI && u == zero->rs1) return;
            const Instruction* d = defInstrOf(defIns, u);
            auto dp = d ? bodyPos.find(d) : bodyPos.end();
            if (dp != bodyPos.end() && dp->second >= atPos) zeroReady = false;
        });
        std::vector<const Instruction*> again;   // the members' second loads of their element
        for (const Instruction* in : groups[g])
            if (auto d = in ? dups.find(in) : dups.end(); d != dups.end()) again.insert(again.end(), d->second.begin(), d->second.end());
        p.mapAt.emplace(groups[g][at], p.mapGroups.size());
        p.mapGroups.push_back({groups[g], isStoreGroup[g], zeroReady ? zero : groups[g][at],
                               zeroReady ? 0 : static_cast<int>(at), std::move(again)});
    }
    p.mapG = static_cast<int>(G);
    p.mapRep = rep;
    p.mapMixed = std::move(mixed);
    p.mapCode.clear();
    for (size_t m = 0; m < G; ++m)
        for (const Instruction* in : code[m]) {
            const bool access = memberOf.count(in) != 0;
            if (access ? p.mapAt.count(in) != 0 : rep[m] == static_cast<int>(m)) p.mapCode.insert(in);
            else p.dropped.insert(in);   // its group's moved access, or its class's representative, covers it
        }
    p.interleaves.clear();
}

// Whether the loop is a flat MAP over `groups` (VecPlan::mapG) -- every stream of the loop a
// full group, all of one size -- and if so its plan; false with the reason otherwise. Member
// m's code is what member m's loads feed, through to member m's stores, and may read no other
// member's values. Members whose code is the same op for op (a lane operand the counterpart's,
// an access one of the same group) are one class; an invariant or immediate that differs
// between them is mixed. Linear in the body: the classes compare G <= 8 members' code.
bool planFlatMap(VecPlan& p, const std::vector<std::vector<const Instruction*>>& groups,
                 const FlatMap<const Instruction*, std::vector<const Instruction*>>& dups,
                 const std::vector<VecAccess>& accesses,
                 const FlatMap<const Instruction*, const VecAccess*>& accessIndex,
                 const FlatMap<const Instruction*, int>& bodyPos, ScalarEvolution& sev,
                 LoopInfo* L, const DefBlockMap& defBlk, const DefInstrMap& defIns, const Function& fn,
                 std::string& why) {
    if (groups.empty()) {
        why = "no group";
        return false;
    }
    FlatMapRun run(p, groups, dups, accesses, accessIndex, bodyPos, sev, L, defBlk, defIns, fn, why);
    if (!run.eligible()) return false;
    if (!run.indexMembers()) return false;
    if (!run.checkOverlaps()) return false;
    if (!run.tagMembers()) return false;
    run.classify();
    if (!run.costOk()) return false;
    if (!run.findMixed()) return false;
    run.commitPlan();
    return true;
}

// Every value something reads, phi operands included, built once a round: a body instruction
// whose value nothing reads is dead (planLoop's isDead).
static VRegSet readAnywhere(const CFG& cfg) {
    VRegSet read;
    for (const auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            VRegList uses;
            InstrAccess::getUses(in, uses);
            read.insert(uses.begin(), uses.end());
            if (in.op == OpRegistry::PHI) read.insert(in.callArgs.begin(), in.callArgs.end());
        }
    }
    return read;
}

// Whether a read in `blk`, outside p's loop, is one only the scalar loop makes, so that the
// vector loop owes it no value: the planner's question of a value live out of the loop, and
// the widen's of a read it would point at the counted exit's merge.
static bool scalarLoopReads(const VecPlan& p, const CFGBlock* blk) { return p.early.scalarBlocks.count(blk) != 0; }

// The same of a phi's operand in `blk` on its edge from `pred`: an edge out of a block the
// scalar loop alone reaches, or out of a find-first loop itself by any way but the latch's to
// the counted exit (the vector loop joins that exit and takes no other).
static bool scalarLoopEdge(const VecPlan& p, const CFGBlock* blk, const CFGBlock* pred) {
    if (!p.early.exitBlock) return false;
    if (scalarLoopReads(p, pred)) return true;
    return p.L->contains(pred) && !(pred == p.iv.latch && blk == p.iv.exit);
}

// A read outside a loop of a value the loop defines, where a scan of cfg.blocks meets it.
struct VecReadSite {
    CFGBlock* blk;
    uint32_t instr, slot;
    int phiArg;   // >= 0: a phi's operand on that predecessor edge; -1: a getUses use
    VReg v;
};

// The reads outside L of values L defines, in the order a scan of cfg.blocks meets them: the
// blocks the mention index has naming any of L's defs (block-id order is that walk's), each
// read once. A phi's per-edge operands where `phiArgs`, else what getUses gives for it, as for
// every other instruction.
static std::vector<VecReadSite> readsOutside(const MentionIndex& mentions, const LoopInfo* L, bool phiArgs) {
    const FlatSet<const CFGBlock*> inL(L->blocks.begin(), L->blocks.end());
    VRegSet defs;
    VRegList defList;
    for (const CFGBlock* B : L->blocks) {
        if (!B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions)
            if (const VReg d = InstrAccess::getDef(in); d != NO_REG && defs.insert(d).second) defList.push_back(d);
    }
    std::vector<CFGBlock*> readers = mentions.blocksNaming(defList);
    std::sort(readers.begin(), readers.end(), [](const CFGBlock* a, const CFGBlock* b) { return a->id < b->id; });
    std::vector<VecReadSite> out;
    for (CFGBlock* B : readers) {
        if (inL.count(B) || !B->irBlock) continue;
        const InstrVec& ins = B->irBlock->instructions;
        for (uint32_t i = 0; i < ins.size(); ++i) {
            if (phiArgs && ins[i].op == OpRegistry::PHI) {
                for (uint32_t k = 0; k < ins[i].callArgs.size(); ++k)
                    if (defs.count(ins[i].callArgs[k])) out.push_back({B, i, k, static_cast<int>(k), ins[i].callArgs[k]});
                continue;
            }
            VRegList uses;
            InstrAccess::getUses(ins[i], uses);
            for (uint32_t s = 0; s < uses.size(); ++s)
                if (defs.count(uses[s])) out.push_back({B, i, s, -1, uses[s]});
        }
    }
    return out;
}

// What a zmm loop leaves for the plan of the scalar loop it resumes in (loop-vectorize-epilogue).
// `unproved`: the block its failed checks go through on the way to that loop's preheader; every
// other way there passed them with iterations left. `checks`: the ranges those checks refused.
// Null and empty where the loop keeps no such block (an outer nest).
struct ZmmRemainder {
    struct Refused {
        size_t pair;                      // OverlapCheck::pair
        int64_t stepBytes;
        std::vector<OverlapTerm> terms;
        int64_t dLo;
        int64_t dHi;
    };
    BasicBlock* unproved = nullptr;
    std::vector<Refused> checks;
};
using ZmmRemainders = FlatMap<const BasicBlock*, ZmmRemainder>;   // by the loop's header

// The mutate phase's bookkeeping on top of the round's mention index (kept current: every
// block an expansion or a widen writes into is noted, and a rename aliases its new name), so
// a live-out's merge visits only the blocks naming it. `grown` / `renamed`: the blocks that
// existed before the round that a widen inserted into (reallocating their instructions) or
// renamed a read in -- a later plan touching one is stale.
struct WidenUses {
    MentionIndex& mentions;
    FlatSet<CFGBlock*> grown, renamed;
    // A zmm loop whose scalar loop runs what its vector loop leaves (no masked tail, no trip of
    // whole vectors, a counted loop): the loop-vectorize-epilogue candidate.
    bool zmmRemainder = false;
    BasicBlock* unproved = nullptr;   // ZmmRemainder::unproved
};

static bool shareBase(const Scev* a, const Scev* b);

// One planLoop's working state: the loop, the indexes it reads, the plan it builds and the
// values its phases hand one another. planLoop calls the phases in order.
struct PlanRun {
    CFG& cfg;
    ScalarEvolution& sev;
    ScevExpander& exp;
    LoopInfo* L;
    const DefBlockMap& defBlk;
    const DefInstrMap& defIns;
    const ConstDefIndex& constDefs;
    const MentionIndex& mentions;
    const VRegSet& usedAnywhere;

    PlanRun(CFG& cfg_, ScalarEvolution& sev_, ScevExpander& exp_, LoopInfo* L_, const DefBlockMap& defBlk_,
            const DefInstrMap& defIns_, const ConstDefIndex& constDefs_, const MentionIndex& mentions_,
            const VRegSet& usedAnywhere_)
        : cfg(cfg_), sev(sev_), exp(exp_), L(L_), defBlk(defBlk_), defIns(defIns_), constDefs(constDefs_),
          mentions(mentions_), usedAnywhere(usedAnywhere_) {
        p.L = L;
    }

    const Function& fn = *cfg.function;
    // An f32 loop's double pairs ahead of the f64 loop's half-width floats where both could take
    // the loop: the second plan, after the first (half-width) one declined.
    bool pairsFirst = false;
    // The scalar loop a zmm loop resumes in, planned again (loop-vectorize-epilogue): 256 bits,
    // one part.
    const ZmmRemainder* epilogue = nullptr;
    // The function's MemorySSA, built on first request (planning edits nothing, so one stays
    // valid for every loop's plan).
    std::function<const MemorySSAResult&()> memorySsa;
    VecPlan p;
    std::vector<std::string>& declines = p.declines;
    std::vector<std::string>& notes = p.notes;

    int exits = 0;
    bool shapeOk = false;
    std::vector<CFGBlock*> sentinelOrder{};
    std::vector<VecAccess> accesses{};
    std::vector<VecAccess> points{};            // FP accesses at a loop-invariant address
    std::vector<StridedAccess> strided{};
    bool sawF64 = false, sawF32 = false, sawIntData = false;
    bool sawF32Convert = false;   // a float <-> double convert in the body (halfF32 lanes)
    FlatMap<const Instruction*, const VecAccess*> accessIndex{};
    FlatMap<const Instruction*, int> bodyPos{};
    std::vector<CFGBlock*> bodyBlocks{};   // the body's blocks in execution order (collectBody)
    int64_t ivStep = 1;   // iterations a vector lane spans
    FlatMap<const Instruction*, int> accessLane{};
    FlatMap<const Instruction*, const Scev*> accessGroup{};   // the group's base
    std::vector<FlatGroup> flatCands{};   // groups only a flat sum can widen
    // The full groups of an IV step of 1, which a flat map may take whole (planFlatMap), and
    // the declines of those no other plan takes, kept until it has been tried.
    std::vector<std::vector<const Instruction*>> mapCands{};
    FlatMap<const Instruction*, std::vector<const Instruction*>> mapDups{};   // member -> its repeats
    std::vector<std::string> mapDeclines{};
    FlatSet<const Instruction*> fromLanes{};
    VRegSet ivLaneNoted{};   // values whose ivLane verdict the trace already has
    // The register each global the loop addresses goes by (oneNamePerGlobal).
    struct GlobalName {
        ISymbol module;
        int32_t offset;
        VReg reg;
    };
    std::vector<GlobalName> globalNames{};
    // One value for every lane: the loop does not change it (a broadcast).
    const std::function<bool(VReg)> uniform = [this](VReg r) { return regInvariant(r, L, defBlk, defIns, fn); };

    bool isDead(const Instruction& in);
    bool separated(const Instruction& a, const Instruction& b);
    const Scev* oneNamePerGlobal(const Scev* addr);
    void collectBody(const std::vector<CFGBlock*>& order);
    void noteMaskFeeds();
    const VecAccess* accessOf(const Instruction* in);
    bool flatLoadOf(const StridedAccess& s);
    bool ivLane(VReg r);
    bool laneOperand(VReg r);
    bool readsLaneData(const Instruction& in);
    bool convertsMoved(const Instruction& cvt);

    void findShape();
    void planBody();
    const Instruction* carriedMerge(const Instruction& phi, VReg& init) const;
    bool planFilter(const Instruction& phi, std::string& why);
    const Instruction* soleTruth(VReg v, std::vector<const Instruction*>& between) const;
    bool planPathCount(const Instruction& phi, std::string& why);
    void checkCounts();
    void noteCountFeeds();
    void checkFilter();
    void planFilterChecks();
    void planPhis();
    void planLiveOuts();
    void scanAccesses();
    void planWideIvExts();
    void indexBody();
    void groupStrided();
    void planCounts();
    void takeCount(PlanReduction& r);
    void chooseLaneType();
    void checkF32Accesses();
    void markBitLanes();
    void checkSentinelNarrow();
    void planGroupedAndDescending();
    void planInvariantPoints();
    void checkReductionTypes();
    void growLaneData();
    void checkLaneReaders();
    void checkLaneStores();
    const GlobalVariable* gatherTable(const VecPlan::Gather& g, int64_t& lo, int64_t& mask);
    bool nonNegOrNan(VReg v, int depth);
    bool clampedTruncBound(const Instruction& trunc, int64_t& bound);
    bool intUpperBound(VReg v, int depth, int64_t& ub);
    bool edgeUpperBound(VReg v, CFGBlock* from, CFGBlock* to, int depth, int64_t& ub);
    bool gatherCannotFault(const VecPlan::Gather& g);
    bool tablePermutes(const VecPlan::Gather& g);
    bool readsConstTable(const VecPlan::Gather& g);
    void planGathers();
    void planFlatMaps();
    void planInterleaves();
    void planEarlyExit();
    void planBranches();
    void planMergeGroups();
    void chooseVectorWidth();
    bool shortTripKeeps256(int zmmLanes);
    std::string refusalAt512();
    void checkDependences();
    int pairSide(const VecAccess& onA, const VecAccess& onB);
    void choosePartCount();
    std::pair<int64_t, int64_t> refusedRange(const OverlapCheck& c, const OverlapTerm& t) const;
    void settleChecks();
    void capChecksByTrip();
    void dropProvedChecks();
    void planLoadReuse();
    void planHoistedChecks();
    void mergeChecks();
    void checkExpansions();
};

// The body in execution order, from its blocks: phis, terminators and the latch's IV
// test excluded, and pure code whose value nothing reads (if-conversion can leave a
// dead select behind, and it would decide the plan).
bool PlanRun::isDead(const Instruction& in) {
    const VReg d = InstrAccess::getDef(in);
    return d != NO_REG && !usedAnywhere.count(d) && InstrAccess::isPure(in.op) &&
           InstrAccess::flagDefs(in, fn) == 0;
}

// Whether two of loop L's accesses never touch the same bytes in ANY two iterations, so no
// runtime check pairs them: by what they are (accessesSeparated's type rules), else by the
// objects they name, as alias analysis proves it -- a local buffer no pointer reaches against
// a pointer's access (a reduction's partial sums against x and y). A proof between two
// DIFFERENT bases is taken; one within a base compares offsets, which separate the accesses
// of one iteration and not those of two -- except between two locals, whose spans
// (disjointWithinBase) are frame bytes the same in every iteration: an exact access's own,
// an indexed one's whole object (an index leaving its buffer is undefined). All locals share
// the frame as their base, and without that walk8's sweeps checked their row buffers against
// each other, using the buffers' addresses as values, so SRA could no longer promote them.
// MemorySSA is asked only when the type rules do not settle it.
static bool accessesDisjoint(const Instruction& a, const Instruction& b, const LoopInfo* L,
                             const std::function<const MemorySSAResult&()>& memorySsa) {
    if (accessesSeparated(a, b)) return true;
    const MemorySSAResult& m = memorySsa();
    auto locOf = [&](const Instruction& in) -> const MemoryLocation* {
        for (CFGBlock* B : L->blocks) {
            const auto& ins = B->irBlock->instructions;
            for (size_t i = 0; i < ins.size(); ++i)
                if (&ins[i] == &in) {
                    const MemoryAccess* acc = m.accessFor(B, static_cast<int>(i));
                    return acc ? &acc->loc : nullptr;
                }
        }
        return nullptr;
    };
    const MemoryLocation* la = locOf(a);
    const MemoryLocation* lb = locOf(b);
    if (!la || !lb) return false;
    bool disjoint = false;
    if (!sameMemoryBase(*la, *lb)) disjoint = alias(*la, *lb, &m.escInfo) == AliasResult::NoAlias;
    else if (isLocalSlot(*la) && isLocalSlot(*lb)) disjoint = disjointWithinBase(*la, *lb);
    else return false;
    CFG_DEBUG_PRINT("LoopVec", "    objects %s: %s | %s\n", disjoint ? "disjoint" : "may meet",
                    describeMemoryLocation(*la).c_str(), describeMemoryLocation(*lb).c_str());
    return disjoint;
}

bool PlanRun::separated(const Instruction& a, const Instruction& b) {
    return accessesDisjoint(a, b, L, memorySsa);
}

// `addr` with each global it starts from under one register: several GLOBAL_ADDRs of one variable
// (never merged across blocks nor moved out of a loop body) are one address, and as different
// registers they made different bases: the rows of one array compared at run time, and
// `g[i] += x` refused on every entry, its load and its store the same address in two registers.
// Any of the registers names the global at the preheader: the expander makes the address there.
const Scev* PlanRun::oneNamePerGlobal(const Scev* addr) {
    static const bool on = kLoopVecGlobalNames.asBool();
    if (!on || !addr) return addr;
    std::vector<VReg> regs;
    scevExprContains(addr, [&](const Scev* n) {
        if (n->kind == ScevKind::Unknown && std::find(regs.begin(), regs.end(), n->unknownReg) == regs.end())
            regs.push_back(n->unknownReg);
        return false;
    });
    for (const VReg v : regs) {
        const Instruction* def = defInstrOf(defIns, v);
        if (!def || def->op != OpRegistry::GLOBAL_ADDR) continue;
        const GlobalAddr g = std::get<GlobalAddr>(memOperand(*def));
        const auto known = std::find_if(globalNames.begin(), globalNames.end(), [&](const GlobalName& n) {
            return n.module == g.module && n.offset == g.offset;
        });
        if (known == globalNames.end()) {
            globalNames.push_back({g.module, g.offset, v});
            continue;
        }
        if (known->reg == v) continue;
        if (const Scev* named = sev.substituteUnknown(addr, v, sev.getSCEV(known->reg))) addr = named;
    }
    return addr;
}

void PlanRun::collectBody(const std::vector<CFGBlock*>& order) {
    bodyBlocks = order;
    for (CFGBlock* B : order)
        for (const Instruction& in : B->irBlock->instructions) {
            // The IV's step STAYS: CSE may have merged it with an `i + 1` the body
            // addresses through (conv1d's x[i + 1]), so it is lane-0 arithmetic
            // like any other; DCE drops it when nothing reads it.
            if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP || isBlockTerminator(in.op) ||
                &in == p.latchCmp || isDead(in))
                continue;
            p.body.push_back(&in);
        }
}

// A mask branch's move belongs to the branches while only their tests read it, and its compare
// while only that move does: then the scalar values need not exist at all. A compare selects read
// too (`live` of `const bool live = w != 0.0`, branched on and selected by) stays an op of the
// body, a lane mask, and each branch compares its operands again.
void PlanRun::noteMaskFeeds() {
    FlatSet<const Instruction*> tests;
    if (p.early.cmp) tests.insert(p.early.cmp);
    for (const VecPlan::Branch& b : p.pred.branches)
        if (b.cmp) tests.insert(b.cmp);
    FlatMap<const Instruction*, size_t> testsOfMove;
    const Instruction* mv = nullptr;
    for (const Instruction* c : tests)
        if (maskBranchCompare(*c, defIns, mv)) ++testsOfMove[mv];
    for (const Instruction* c : tests) {
        const Instruction* vcmp = maskBranchCompare(*c, defIns, mv);
        if (!vcmp || readsOf(mv->rd, mentions) != testsOfMove.at(mv)) continue;
        if (readsOf(vcmp->rd, mentions) == 1) p.maskFeeds.insert(vcmp);
        p.maskFeeds.insert(mv);
        p.maskCmpOf[c] = vcmp;
    }
}

const VecAccess* PlanRun::accessOf(const Instruction* in) {
    auto it = accessIndex.find(in);
    return it == accessIndex.end() ? nullptr : it->second;
}

// Loads a flat sum may take: integers, or plain FP loads under fp-reassociate.
bool PlanRun::flatLoadOf(const StridedAccess& s) {
    if (s.a.store || ivStep != 1) return false;
    if (s.a.elem == VecElem::Int) return true;
    return kFpReassociate && (s.a.elem == VecElem::F64 || s.a.elem == VecElem::F32) && isPlainFpMove(s.a.in->op);
}

// A lane operand: lane data, or a value every iteration shares (broadcast in VP).
// A value the loop moves, affine with a constant step, is a lane operand too (ivLanes).
// Its verdict, once a value, a note in the trace.
bool PlanRun::ivLane(VReg r) {
    int64_t step = 0;
    if (p.intBytes != 4 && p.intBytes != 8) return false;
    std::string why;
    const Scev* rec = nullptr;
    const bool lane = ivLaneStep(sev, p, defIns, r, p.intBytes, step, rec, why);
    if (ivLaneNoted.insert(r).second && defInstrOf(defIns, r) && !regInvariant(r, L, defBlk, defIns, fn))
        notes.push_back("v" + std::to_string(static_cast<int>(r.num())) +
                        (lane ? " is an index lane, step " + std::to_string(step) : " is no index lane: " + why));
    if (!lane) return false;
    if (p.ivLanes.emplace(r, step).second) p.moved.push_back({r, rec->operands[0]});
    return true;
}

// `double(v)` / `float(v)` of a value the loop moves (VecPlan::ivConverts): through its dword
// lanes, which hold it when an i32 does. Read as an i32 it always does; read as a u32 or at 64
// bits it does when its range says so, else under a check before the loop (VecPlan::narrow).
bool PlanRun::convertsMoved(const Instruction& cvt) {
    ConvertReads reads = convertReads(cvt, defIns, fn);
    if (reads != ConvertReads::I32 && p.ivNonNegative && p.iv.cmpWidth == 4 &&
        ivRoot(p, defIns, cvt.rs1) == p.iv.ivPhiResult)
        reads = ConvertReads::I32;   // an int counting up from 0: any extension is its value
    int64_t step = 0;
    const Scev* rec = nullptr;
    std::string why;
    auto no = [&](const std::string& reason) {
        notes.push_back("no convert of a moved value (" + renderInstr(cvt) + "): " + reason);
        return false;
    };
    if (reads == ConvertReads::Unknown) return no("what it reads of its source is not known");
    if (!ivLaneStep(sev, p, defIns, cvt.rs1, reads == ConvertReads::I64 ? 8 : 4, step, rec, why)) return no(why);
    p.moved.push_back({cvt.rs1, rec->operands[0]});
    if (reads == ConvertReads::I32) {
        p.ivConverts[&cvt] = step;
        return true;
    }
    const Scev* v = sev.getSCEV(cvt.rs1);
    const bool fits = sev.valueFits(v, 4, true) && (reads == ConvertReads::I64 || sev.valueFits(v, 4, false));
    if (!fits) {
        // A step past an i32 leaves one in two iterations.
        const int64_t perIter = reads == ConvertReads::U32 ? static_cast<int32_t>(rec->step->constVal)
                                                           : rec->step->constVal;
        if (perIter != static_cast<int32_t>(perIter)) return no("a step no i32 holds");
        if (p.early.cmp || p.early.sentinel) return no("a check of its range in a loop with no trip");
        const bool have = std::any_of(p.narrow.begin(), p.narrow.end(), [&](const VecPlan::NarrowIndex& q) {
            return q.i32 && q.value == cvt.rs1;
        });
        if (!have)
            p.narrow.push_back({cvt.rs1, static_cast<uint8_t>(reads == ConvertReads::U32 ? 4 : 8),
                                reads == ConvertReads::I64, rec->operands[0], perIter, true});
    }
    p.ivConverts[&cvt] = step;
    notes.push_back(std::string("a moved value converted through dword lanes") +
                    (fits ? "" : ", its range checked before the loop") + " (" + renderInstr(cvt) + ")");
    return true;
}

bool PlanRun::laneOperand(VReg r) {
    return p.intData.count(r) || regInvariant(r, L, defBlk, defIns, fn) || ivLane(r);
}

// The flags are lane data too, after a writer that reads lane data: a select that
// reads them is one value per lane whatever it selects between.
bool PlanRun::readsLaneData(const Instruction& in) {
    return readsAny(in, p.intData);
}

void PlanRun::findShape() {
    // Shape.
    for (CFGBlock* B : L->blocks)
        for (CFGBlock* S : B->successors)
            if (!L->contains(S)) ++exits;
    if (exits != 1 && exits != 2) declines.push_back(std::to_string(exits) + " exits");
    notes.push_back(std::to_string(L->blocks.size()) + " block(s)");

    // The transform's shape: the counted IV of step 1, a dedicated preheader, the header
    // holding the whole body and the latch nothing but the IV's step and exit test. A
    // find-first loop's early exit makes it uncounted to SCEV; its latch is still the
    // counted test analyzeAffineIV reads (a find-first loop). An uncounted loop of one exit may be a
    // sentinel loop, whose only exit is its data's.
    shapeOk = analyzeAffineIV(cfg, L, p.iv, constDefs);
    std::string sentinelWhy;
    if (!sev.isCountedLoop(L) && exits == 1) {
        if (!shapeOk) sentinelOrder = sentinelBody(cfg, L, p.iv, p.early, sentinelWhy);
        if (sentinelOrder.empty())
            declines.push_back("not a counted loop" +
                               (sentinelWhy.empty() ? std::string() : ", nor a sentinel loop: " + sentinelWhy));
        shapeOk = shapeOk || !sentinelOrder.empty();
    }
}

void PlanRun::planBody() {
    if (!shapeOk) {
        declines.push_back("no counted affine IV");
    } else if (p.early.sentinel) {
        p.advance = &p.iv.advance->irBlock->instructions[p.iv.advanceIdx];
        collectBody(sentinelOrder);
        notes.push_back("a sentinel loop: no count, the windows run until a hit");
        const uint8_t w = p.advance->size;
        if (w != 0 && w < 8) {
            p.early.wrapWidth = w;
            for (const Instruction* in : p.body) {
                const VReg src = in->op == Op::MOVX_RR ? resolveCopy(L, in->rs1) : NO_REG;
                if (src == NO_REG || in->size != w ||
                    (src != resolveCopy(L, p.iv.ivPhiResult) && src != resolveCopy(L, p.iv.ivStepped)))
                    continue;
                p.early.wrapSigned = in->hasFlag(FLAG_SIGNED);
                break;
            }
            notes.push_back(std::string("the windows stop short of the IV's ") +
                            (p.early.wrapSigned ? "signed" : "unsigned") + " wrap at " + std::to_string(w) +
                            " byte(s)");
        }
    } else {
        const AffineIV& iv = p.iv;
        // Descending: step -1 under a `>` / `>=` continue test (not an early exit, sentinel or
        // group; checked below).
        p.descending = iv.step == -1 && (iv.cmpKind == 2 || iv.cmpKind == 3);
        if (iv.cmpSigned && p.descending)
            p.ivNonNegative = iv.boundIsConst && iv.boundConst >= (iv.cmpKind == 2 ? -1 : 0);
        else if (iv.cmpSigned && iv.step == 1 && (iv.cmpKind == 0 || iv.cmpKind == 1)) {
            const Instruction* init = defInstrOf(defIns, resolveCopy(L, iv.ivInit));
            p.ivNonNegative = init && init->op == Op::MOV_RI && init->imm >= 0;
        }
        if (iv.step < 1 && !p.descending)
            declines.push_back("IV step " + std::to_string(iv.step) + " (descending, not -1 under `>` / `>=`)");
        // An inverted latch (`Jcc exit ; jmp header`, a rotated `while (i < n && ...)`) is no
        // obstacle: cmpKind is already its continue test, and the vector loop builds its own.
        // The stepped IV through copies: a `while (j < n) { ...; j += 4; }` body steps
        // into a value the latch compares and hands a COPY of it to the phi.
        VReg stepped = NO_REG;
        checkSteppedLatch(L, iv, declines, p.latchCmp, stepped);
        if (iv.advance && iv.advanceIdx >= 0)
            p.advance = &iv.advance->irBlock->instructions[iv.advanceIdx];
        // The body: one straight line of blocks, or one conditional arm.
        std::vector<CFGBlock*> order;
        std::string armWhy;
        if (exits == 2) {                      // find-first: the second exit is the header's
            std::string why;
            order = earlyExitBody(cfg, L, iv.header, iv.latch, p.early, why);
            if (order.empty()) declines.push_back("2 exits, " + why);
        } else {
            order = iv.latch == iv.header ? std::vector<CFGBlock*>{iv.header} : straightChain(L, iv.header, iv.latch);
            if (order.size() != L->blocks.size()) order.clear();
        }
        if (order.empty() && exits == 1 && iv.header != iv.latch) {
            order = predicatedBody(cfg, L, iv.header, iv.latch, p.pred, armWhy);
            if (order.empty()) p.pred = VecPlan::Predicate{};
        }
        if (order.empty()) {
            if (exits == 1)
                declines.push_back(std::to_string(L->blocks.size()) + " blocks, not one straight line" +
                                   (armWhy.empty() ? std::string(" or a body of branches") : ", " + armWhy));
        } else {
            collectBody(order);
        }
        // The trip comes from the IV itself (widenLoop): `bound - init`, plus one for `<=`.
        if (resolveCopy(L, iv.cmpLhs) != stepped)
            declines.push_back("the latch does not test the stepped IV");
        if (iv.cmpKind != 0 && iv.cmpKind != 1 && !p.descending)
            declines.push_back("the latch is not an ascending < or <= test");
        if (iv.cmpWidth != 1 && iv.cmpWidth != 2 && iv.cmpWidth != 4 && iv.cmpWidth != 8)
            declines.push_back("the latch compare has no width");
    }

}

// The merge in the body header phi `phi` takes its next value from, and what it starts at in
// `init`; null where the next value is no phi of the body.
const Instruction* PlanRun::carriedMerge(const Instruction& phi, VReg& init) const {
    const auto& preds = L->header->predecessors;
    VReg next = NO_REG;
    for (size_t k = 0; k < preds.size() && k < phi.callArgs.size(); ++k)
        (preds[k] == p.iv.preheader ? init : next) = phi.callArgs[k];
    const Instruction* join = next == NO_REG ? nullptr : defInstrOf(defIns, resolveCopy(L, next));
    if (init == NO_REG || !join || join->op != OpRegistry::PHI) return nullptr;
    const auto at = defBlk.find(join->rd);
    return at != defBlk.end() && L->contains(at->second) && at->second != L->header ? join : nullptr;
}

// The header phi `phi` as a filter's count (VecPlan::Reduction::filter): stepped by one in one
// block B not every lane runs, merged with its old value at the block B leads to, and read in the
// loop by nothing but that step, that merge and the addresses of stores in B, each one element a
// step. False with why; empty where it is not of the kind (no merge carries it round).
bool PlanRun::planFilter(const Instruction& phi, std::string& why) {
    static const bool on = kLoopVecFilter.asBool();
    if (!on || !p.pred.any() || p.early.exitBlock || p.iv.step != 1 || p.descending) return false;
    VReg init = NO_REG;
    const VReg k0 = phi.rd;
    const Instruction* join = carriedMerge(phi, init);
    if (!join) return false;
    const CFGBlock* J = defBlk.at(join->rd);
    // The merge: the step from B's edge alone, the old count from every other.
    const Instruction* step = nullptr;
    const CFGBlock* B = nullptr;
    for (size_t e = 0; e < join->callArgs.size() && e < J->predecessors.size(); ++e) {
        const VReg v = resolveCopy(L, join->callArgs[e]);
        if (v == k0) continue;
        const Instruction* d = defInstrOf(defIns, v);
        // The count, or its extension to address with, stepped at the count's own width.
        const Instruction* from = d ? defInstrOf(defIns, resolveCopy(L, d->rs1)) : nullptr;
        const bool ofCount = d && (resolveCopy(L, d->rs1) == k0 ||
                                   (from && from->op == Op::MOVX_RR && from->size == d->size && resolveCopy(L, from->rs1) == k0));
        if (step || !d || !((d->op == Op::ADD_RI && d->imm == 1) || d->op == Op::INC_R) || !ofCount) {
            why = "its merge takes a value that is not the count or the count plus one (" + renderInstr(*join) + ")";
            return false;
        }
        step = d;
        B = J->predecessors[e];
    }
    if (!step || step->size < 4) return false;
    const auto stepBlk = p.pred.blockOf.find(step);
    if (stepBlk == p.pred.blockOf.end() || p.pred.blocks[static_cast<size_t>(stepBlk->second)].blk != B ||
        B->successors.size() != 1 || p.pred.blocks[static_cast<size_t>(stepBlk->second)].all) {
        why = "its step is not in the block its merge takes it from (" + renderInstr(*step) + ")";
        return false;
    }
    // Everything the count reaches: address arithmetic, linear in it, into stores of B.
    PlanReduction r;
    r.filter = true;
    r.ordered = true;
    r.isInt = true;
    r.bytes = step->size;
    r.phi = &phi;
    r.update = step;
    r.acc = k0;
    r.next = join->rd;
    r.init = init;
    r.join = join;
    r.keepBlock = stepBlk->second;
    VRegSet onCount{k0};
    FlatSet<const Instruction*> steps{step};
    for (const CFGBlock* blk : bodyBlocks)
        for (const Instruction& in : blk->irBlock->instructions) {
            if (&in == &phi || &in == join || &in == step) continue;
            VRegList uses;
            InstrAccess::getUses(in, uses);
            if (in.op == OpRegistry::PHI) uses.assign(in.callArgs.begin(), in.callArgs.end());
            const bool ofStep = std::find(uses.begin(), uses.end(), step->rd) != uses.end();
            const bool ofJoin = std::find(uses.begin(), uses.end(), join->rd) != uses.end();
            const bool ofCount = std::any_of(uses.begin(), uses.end(), [&](VReg u) { return onCount.count(u) != 0; });
            if (!ofStep && !ofJoin && !ofCount) continue;
            // A copy on the way to the merge or round the loop (resolveCopy looks through it).
            if (isRegToRegMove(in.op) && !in.isRdFP()) {
                if (ofCount) onCount.insert(in.rd);
                steps.insert(&in);
                if (ofCount) r.keepAddr.push_back(&in);
                continue;
            }
            const bool store = isMemStore(in.op);
            const bool linear = in.op == Op::MOVX_RR || in.op == Op::LEA_R || in.op == Op::ADD_RR || in.op == Op::ADD_RI ||
                                in.op == Op::SHL_RI;
            if (ofStep || ofJoin || (!store && !linear) || (store && onCount.count(in.rs1)) ||
                p.pred.blockOf.count(&in) == 0) {
                why = "the count is read in the loop (" + renderInstr(in) + ")";
                return false;
            }
            // A narrow count addresses memory extended, and all past it is 64-bit arithmetic.
            const bool raw = step->size < 8 && std::any_of(uses.begin(), uses.end(), [&](VReg u) { return resolveCopy(L, u) == k0; });
            if (in.op != Op::MOVX_RR && (raw || (!store && in.size != 8))) {
                why = "a narrow count's address arithmetic (" + renderInstr(in) + ")";
                return false;
            }
            if (store) {
                if (p.pred.blockOf.at(&in) != r.keepBlock || elementBytes(in) == 0) {
                    why = "a store at the count outside the block that steps it, or of no element (" + renderInstr(in) + ")";
                    return false;
                }
                r.keepStores.push_back(&in);
                continue;
            }
            for (VReg u : uses)
                if (!onCount.count(u) && defBlk.count(u) && L->contains(defBlk.at(u))) {
                    why = "an address moved by more than the count (" + renderInstr(in) + ")";
                    return false;
                }
            // The count itself is extended; an extension of a sum of it could wrap apart from it.
            if (in.op == Op::MOVX_RR && resolveCopy(L, in.rs1) != k0) {
                why = "an extension of the count's arithmetic (" + renderInstr(in) + ")";
                return false;
            }
            onCount.insert(in.rd);
            r.keepAddr.push_back(&in);
        }
    if (r.keepStores.empty()) {
        why = "no store at the count";
        return false;
    }
    for (const Instruction* st : r.keepStores) {
        const Scev* a = sev.getAccessAddr(*st);
        const Scev* at0 = a ? sev.substituteUnknown(a, k0, int64_t{0}) : nullptr;
        const Scev* at1 = a ? sev.substituteUnknown(a, k0, int64_t{1}) : nullptr;
        const Scev* d = at0 && at1 ? sev.getMinus(at1, at0) : nullptr;
        if (!d || !ScalarEvolution::isConstant(d) || d->constVal != elementBytes(*st)) {
            why = "a store not one element a step of the count (" + renderInstr(*st) + (a ? ": " + sev.str(a) : std::string()) + ")";
            return false;
        }
    }
    p.filterOps.insert(steps.begin(), steps.end());
    p.filterOps.insert(r.keepAddr.begin(), r.keepAddr.end());
    p.filterOps.insert(r.keepStores.begin(), r.keepStores.end());
    std::erase_if(p.body, [&](const Instruction* in) { return p.filterOps.count(in) != 0; });
    std::erase_if(p.pred.blends, [&](const VecPlan::Blend& b) { return b.phi == join; });   // the count, no lanes
    p.reductions.push_back(std::move(r));
    return true;
}

// The truth of this loop (truthCondition) `v` is, that only `v`'s reader reads, through the copies
// and extensions `between` takes; null where it is none.
const Instruction* PlanRun::soleTruth(VReg v, std::vector<const Instruction*>& between) const {
    for (;;) {
        const auto at = defBlk.find(v);
        if (at == defBlk.end() || !L->contains(at->second) || readsOf(v, mentions) != 1) return nullptr;
        const Instruction* d = defInstrOf(defIns, v);
        if (!d) return nullptr;
        if (d->op != Op::COPY && d->op != Op::MOV_RR && d->op != Op::MOVX_RR)
            return truthCondition(*d, defIns) == OpRegistry::NOP ? nullptr : d;
        between.push_back(d);
        v = d->rs1;
    }
}

// What a count's step adds to the count `base`: 1 or -1 of its own, 0 for any other instruction.
int countStep(const Instruction& d, VReg base, const std::function<VReg(VReg)>& root) {
    if (d.op != Op::ADD_RI && d.op != Op::SUB_RI && d.op != Op::INC_R && d.op != Op::DEC_R) return 0;
    if (root(d.rs1) != base) return 0;
    if (d.op == Op::INC_R) return 1;
    if (d.op == Op::DEC_R) return -1;
    if (d.imm != 1 && d.imm != -1) return 0;
    return (d.op == Op::ADD_RI) == (d.imm == 1) ? 1 : -1;
}

// The header phi `phi` as a path count (VecPlan::Reduction::count): its next value a merge of paths
// each of which leaves it, steps it by one, or steps it under one more condition (`if (a && b)
// { ++n; }` once the inner `if` is a select: n, or b ? n + 1 : n), every step the same way, and
// nothing in the loop reads it but those. False with why; empty where no merge carries it round.
bool PlanRun::planPathCount(const Instruction& phi, std::string& why) {
    static const bool on = kLoopVecCounts.asBool();
    if (!on || !p.pred.any() || p.early.exitBlock) return false;
    VReg init = NO_REG;
    const Instruction* join = carriedMerge(phi, init);
    if (!join) return false;
    const VReg n0 = phi.rd;
    const std::function<VReg(VReg)> root = [&](VReg v) { return resolveCopy(L, v); };
    FlatSet<const Instruction*> own;   // the steps, the merges and the copies between them
    FlatMap<const Instruction*, const Instruction*> steps;
    FlatMap<const Instruction*, Op> conds;
    std::vector<VecPlan::Blend> merges;
    const Instruction* first = nullptr;
    int by = 0;
    auto step = [&](const Instruction* d) {   // is `d` the count's step, as the others are
        const int s = d ? countStep(*d, n0, root) : 0;
        if (s == 0 || (by != 0 && s != by) || (first && first->size != d->size)) return false;
        by = s;
        if (!first) first = d;
        own.insert(d);
        return true;
    };
    enum class Steps { Never, Sometimes, Always, Unknown };
    std::function<Steps(VReg)> walk = [&](VReg v) {
        v = root(v);
        if (v == n0) return Steps::Never;
        const auto at = defBlk.find(v);
        const Instruction* d = defInstrOf(defIns, v);
        if (at == defBlk.end() || !L->contains(at->second) || !d) return Steps::Unknown;
        if (steps.count(d)) return steps.at(d) ? Steps::Sometimes : Steps::Always;
        if (step(d)) {
            steps[d] = nullptr;
            return Steps::Always;
        }
        if (isCmovccRR(d->op) && cmovccToJcc(d->op) != OpRegistry::NOP) {   // rd = cond ? rs2 : rs1
            const bool stepsIf = root(d->rs1) == n0;
            if (!stepsIf && root(d->rs2) != n0) return Steps::Unknown;
            const Instruction* s = defInstrOf(defIns, root(stepsIf ? d->rs2 : d->rs1));
            if (!step(s) || d->operandBytes() < s->operandBytes()) return Steps::Unknown;
            conds[d] = stepsIf ? d->op : jccToCmovcc(invertJccOp(cmovccToJcc(d->op)));
            steps[d] = d;
            return Steps::Sometimes;
        }
        if (d->op == Op::ADD_RR || d->op == Op::SUB_RR) {   // of a truth
            const bool onRight = root(d->rs1) == n0;
            if (!onRight && (d->op == Op::SUB_RR || root(d->rs2) != n0)) return Steps::Unknown;
            std::vector<const Instruction*> between;
            const Instruction* truth = soleTruth(onRight ? d->rs2 : d->rs1, between);
            const int s = d->op == Op::ADD_RR ? 1 : -1;
            if (!truth || (by != 0 && s != by) || (first && first->size != d->size)) return Steps::Unknown;
            by = s;
            if (!first) first = d;
            own.insert(d);
            own.insert(between.begin(), between.end());
            conds[truth] = truthCondition(*truth, defIns);
            steps[d] = truth;
            return Steps::Sometimes;
        }
        if (d->op != OpRegistry::PHI) return Steps::Unknown;
        const auto bl = std::find_if(p.pred.blends.begin(), p.pred.blends.end(),
                                     [&](const VecPlan::Blend& b) { return b.phi == d; });
        if (bl == p.pred.blends.end()) return Steps::Unknown;
        if (own.insert(d).second) merges.push_back(*bl);
        bool never = true, always = true;
        for (size_t a = 0; a < d->callArgs.size(); ++a) {
            if (bl->edgeOf[a] < 0) continue;   // no path of the body
            const Steps s = walk(d->callArgs[a]);
            if (s == Steps::Unknown) return s;
            never = never && s == Steps::Never;
            always = always && s == Steps::Always;
        }
        return never ? Steps::Never : always ? Steps::Always : Steps::Sometimes;
    };
    if (walk(join->rd) != Steps::Sometimes || !first) {
        why = "its merge takes a value that is not the count or the count a step on (" + renderInstr(*join) + ")";
        return false;
    }
    // Nothing else of the loop reads the count on any path.
    VRegSet onCount{n0};
    for (const Instruction* in : own)
        if (steps.count(in) || in->op == OpRegistry::PHI || countStep(*in, n0, root) != 0) onCount.insert(in->rd);
    for (const auto& [in, cond] : conds)
        if (steps.count(in)) onCount.insert(in->rd);
    for (const CFGBlock* blk : bodyBlocks)
        for (const Instruction& in : blk->irBlock->instructions) {
            if (&in == &phi || own.count(&in) || steps.count(&in)) continue;
            VRegList uses;
            InstrAccess::getUses(in, uses);
            if (in.op == OpRegistry::PHI) uses.assign(in.callArgs.begin(), in.callArgs.end());
            if (std::none_of(uses.begin(), uses.end(), [&](VReg u) { return onCount.count(u) != 0; })) continue;
            if (!isRegToRegMove(in.op) || in.isRdFP()) {
                why = "the count is read in the loop (" + renderInstr(in) + ")";
                return false;
            }
            onCount.insert(in.rd);
            own.insert(&in);
        }
    PlanReduction r;
    r.count = true;
    r.down = by < 0;
    r.ordered = true;
    r.isInt = true;
    r.bytes = first->size;
    r.phi = &phi;
    r.update = first;
    r.acc = n0;
    r.next = join->rd;
    r.init = init;
    r.join = join;
    p.filterOps.insert(own.begin(), own.end());
    std::erase_if(p.body, [&](const Instruction* in) { return own.count(in) != 0; });
    std::erase_if(p.pred.blends, [&](const VecPlan::Blend& b) { return own.count(b.phi) != 0; });
    for (const auto& [in, cond] : steps) {
        p.pathSteps[in] = cond;
        if (cond) p.pathConds.insert(cond);
    }
    for (const auto& [in, cc] : conds) p.countConds[in] = cc;
    p.pathMerges.insert(p.pathMerges.end(), merges.begin(), merges.end());
    p.reductions.push_back(std::move(r));
    notes.push_back("a count of the paths that step v" + std::to_string(static_cast<int>(n0.num())) + ", " +
                    std::to_string(first->size) + " bytes");
    return true;
}

// Counts once the lanes are known. A path count's masks are its blocks' and its conditions', read
// after the body: no region holding one of those blocks is branched over.
void PlanRun::checkCounts() {
    if (std::none_of(p.reductions.begin(), p.reductions.end(), [](const PlanReduction& r) { return r.count; })) return;
    if (p.flatU || p.mapG) declines.push_back("a count beside a flat sum or map");
    FlatSet<int> read;
    for (const VecPlan::Blend& m : p.pathMerges) {
        read.insert(m.block);
        for (const VecPlan::InEdge& e : p.pred.blocks[static_cast<size_t>(m.block)].in) read.insert(e.src);
    }
    for (const Instruction* c : p.pathConds) read.insert(p.pred.blockOf.at(c));
    for (VecPlan::Region& g : p.pred.regions)
        if (std::any_of(read.begin(), read.end(), [&](int b) { return b >= g.first && b <= g.last; })) g.skip = false;
}

// A filter once the lanes are known: every value it stores one element a lane of the loop's
// vector, in a loop of no other machinery.
void PlanRun::checkFilter() {
    const PlanReduction* f = p.filter();
    if (!f) return;
    if (std::count_if(p.reductions.begin(), p.reductions.end(), [](const PlanReduction& r) { return r.filter; }) > 1)
        declines.push_back("two filters' counts in one loop");
    if (p.grouped || p.flatU || p.mapG || !p.interleaves.empty() || !p.gathers.empty() || !p.laneCalls.empty() ||
        p.halfF32 || p.pairF64 || !points.empty())
        declines.push_back("a filter beside a group, a gather, a lane call, lanes of two widths or an invariant access");
    const int lane = p.intLanes ? p.intBytes : p.f64 ? 8 : 4;
    if (lane < 4) declines.push_back("a filter of byte lanes (the pack tables move dwords and qwords)");
    for (const Instruction* st : f->keepStores) {
        const bool fp = isPlainFpMove(st->op);
        if (elementBytes(*st) != lane || fp == p.intLanes || (!fp && (st->op != Op::MOV_MR || !laneOperand(st->rs1))))
            declines.push_back("a filter stores a value that is no lane of the loop's (" + renderInstr(*st) + ")");
    }
    if (std::any_of(p.reductions.begin(), p.reductions.end(), [](const PlanReduction& r) { return r.zeroReruns; }))
        declines.push_back("a filter beside an FP min / max, whose zero result runs the loop again");
    // No region holding its block is branched over: the packing runs after the body, on values
    // and a mask made in it.
    for (VecPlan::Region& r : p.pred.regions)
        if (f->keepBlock >= r.first && f->keepBlock <= r.last) r.skip = false;
    notes.push_back("a filter: " + std::to_string(f->keepStores.size()) + " array(s) of kept elements at v" +
                    std::to_string(static_cast<int>(f->acc.num())));
}

// What a filter's stores may touch, [its first, trip elements on), against every other access of
// the loop: the count steps at most once an iteration, so that is every element it can write. And
// a narrow count must not wrap in the trip, or its addresses jump.
void PlanRun::planFilterChecks() {
    const PlanReduction* f = p.filter();
    if (!f || !declines.empty()) return;
    const Scev* from = sev.getSCEV(f->init);
    if (f->bytes < 8) {
        const auto ext = std::find_if(f->keepAddr.begin(), f->keepAddr.end(),
                                      [](const Instruction* in) { return in->op == Op::MOVX_RR; });
        if (ext == f->keepAddr.end()) {
            declines.push_back("a filter's narrow count addresses memory with no extension");
            return;
        }
        p.narrow.push_back({f->acc, f->bytes, (*ext)->hasFlag(FLAG_SIGNED), from, 1, false});
    }
    std::vector<const Scev*> starts;
    for (const Instruction* st : f->keepStores)
        starts.push_back(sev.substituteUnknown(sev.getAccessAddr(*st), f->acc, from));
    for (size_t i = 0; i < f->keepStores.size(); ++i) {
        const int bytes = elementBytes(*f->keepStores[i]);
        for (const VecAccess& a : accesses)
            if (!separated(*f->keepStores[i], *a.in))
                p.pointChecks.push_back({starts[i], bytes, a.start, a.step, bytes});
        for (size_t j = i + 1; j < f->keepStores.size(); ++j)
            if (!separated(*f->keepStores[i], *f->keepStores[j]))
                p.pointChecks.push_back({starts[i], bytes, starts[j], bytes, bytes});
    }
}

void PlanRun::planPhis() {
    // Phis: the induction, or a carried value -- an integer sum (exact in any order),
    // or under `fp-reassociate` an FP sum. A recurrence whose step itself varies (`s += i`)
    // is no induction the vector loop carries.
    // planPhis was 2.0 of blas.sgemv's 2.3 s of planning (2026-11-19): its three costs timed apart
    auto planRed = [&](const Instruction& in, PlanReduction& r, std::string& why) {
        CFG_PASS_TIME("LoopVec::P.planPhis.planReduction");
        CFG_PASS_COUNT("LoopVec::P.planPhis.planReductions(1ms=1)", 1);
        return planReduction(fn, L, p.iv, in, defBlk, defIns, r, why);
    };
    for (const Instruction& in : L->header->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) break;
        CFG_PASS_COUNT("LoopVec::P.planPhis.phis(1ms=1)", 1);
        const Scev* s;
        { CFG_PASS_TIME("LoopVec::P.planPhis.getSCEV"); s = sev.getSCEV(in.rd); }
        if (ScalarEvolution::isAddRec(s) && s->loop == L) {
            if (!ScalarEvolution::isConstant(s->step)) {
                declines.push_back("a recurrence whose step varies (v" +
                                   std::to_string(static_cast<int>(in.rd.num())) + ", " + sev.str(s) + ")");
                continue;
            }
            if (!shapeOk || in.rd == p.iv.ivPhiResult) continue;      // the IV
            VReg init = NO_REG;
            const auto& preds = L->header->predecessors;
            for (size_t k = 0; k < preds.size() && k < in.callArgs.size(); ++k)
                if (preds[k] == p.iv.preheader) init = in.callArgs[k];
            if (init == NO_REG)
                declines.push_back("an induction with no start from the preheader (" + renderInstr(in) + ")");
            else
                p.inductions.push_back({&in, init, s->step->constVal});
            continue;
        }
        const bool xmm = fn.typeOf(in.rd).xmm;
        if (!xmm && shapeOk) {
            PlanReduction r;
            std::string why;
            if (planRed(in, r, why) && r.isInt) {
                p.reductions.push_back(r);
                continue;
            }
            std::string filterWhy;
            if (planFilter(in, filterWhy)) continue;
            std::string pathWhy;
            if (planPathCount(in, pathWhy)) continue;
            declines.push_back("integer carried value v" + std::to_string(static_cast<int>(in.rd.num())) +
                               " is no sum: " + (why.empty() ? "not an integer add" : why) +
                               (filterWhy.empty() ? std::string() : "; no filter's count: " + filterWhy) +
                               (pathWhy.empty() ? std::string() : "; no path count: " + pathWhy));
            continue;
        }
        if (xmm && shapeOk && kFpReassociate) {
            PlanReduction r;
            std::string why;
            if (planRed(in, r, why)) {
                p.reductions.push_back(r);
                continue;
            }
            declines.push_back("FP carried value v" + std::to_string(static_cast<int>(in.rd.num())) +
                               " is no reassociable sum: " + why);
            continue;
        }
        // Without fp-reassociate, an FP sum is still a reduction, taken IN ORDER (gcc's
        // fold-left): the lanes compute what each iteration adds, and the vector loop applies
        // each lane's steps to the scalar sum, lane by lane.
        if (xmm && shapeOk && kLoopVecOrderedFp) {
            PlanReduction r;
            std::string why;
            if (planRed(in, r, why)) {
                r.ordered = !r.fpMinMax;          // a min / max is exact without the order
                p.reductions.push_back(r);
                continue;
            }
            declines.push_back("FP carried value v" + std::to_string(static_cast<int>(in.rd.num())) + " is no sum: " + why);
            continue;
        }
        declines.push_back(std::string(xmm ? "FP" : "integer") + " carried value v" +
                           std::to_string(static_cast<int>(in.rd.num())) +
                           (xmm ? " (a sum: fp-reassociate or loop-vectorize-ordered-fp)" : " (no counted loop shape)"));
    }

    // An in-order sum keeps its serial chain in the vector loop: over a trip full unrolling
    // flattens, widening buys nothing the flattening does not, and keeping the loop keeps the
    // enclosing one from becoming innermost (gcc's cunrolli likewise runs first).
    if (std::any_of(p.reductions.begin(), p.reductions.end(), [](const PlanReduction& r) { return r.ordered; })) {
        CFG_PASS_TIME("LoopVec::P.planPhis.fullUnrollTakes");
        if (fullUnrollTakes(cfg, L, sev, constDefs, mentions))
            declines.push_back("an in-order FP sum over a trip full unrolling flattens");
    }

}

void PlanRun::planLiveOuts() {
    // Values the loop defines and something after it reads. The IV is the one the vector
    // loop knows on its own exit: `vend` stepped, `vend - step` as the phi (tiled_unroll4's
    // hand-unrolled loop hands `j` to its remainder loop), merged on the middle block's
    // edge. A reduction's `next` is its total there. Anything else it does not produce, so
    // it declines.
    if (shapeOk) {
        const LoopDefIndex loopDefs(L);     // each read after the loop rooted by lookups
        const VReg phiRoot = resolveCopy(loopDefs, p.iv.ivPhiResult);
        const VReg stepRoot = resolveCopy(loopDefs, p.iv.ivStepped);
        VRegSet seen;
        // Find-first: the early exit is reached only from the scalar loop (the vector loop
        // hands it the first hit's iteration), which makes what is read there. So does every
        // block reached through it: the vector loop lands at the counted exit alone, and a
        // block that exit cannot reach without re-entering L is the scalar loop's -- a panic's
        // message printing the IV (asyncpc's width check) reads it blocks past the exit block.
        // A shared exit (the latch's too) is scanned like any other, its phis' edges from
        // the header skipped: only the scalar loop takes those (scalarLoopEdge).
        // (A sentinel loop's one exit is its latch's, reached only by the scalar loop.)
        const bool sharedExit = p.early.exitBlock && p.early.exitBlock == p.iv.exit && !p.early.sentinel;
        const bool ownExit = p.early.exitBlock && !sharedExit;
        // Reached from the counted exit, L not re-entered. None for a sentinel loop: its one exit
        // is the early exit (iv.exit is that block), and the vector loop lands at no exit at all.
        FlatSet<const CFGBlock*> afterCounted;
        if (ownExit && !p.early.sentinel) {
            std::vector<const CFGBlock*> work{p.iv.exit};
            afterCounted.insert(p.iv.exit);
            while (!work.empty()) {
                const CFGBlock* b = work.back();
                work.pop_back();
                for (const CFGBlock* s : b->successors)
                    if (!L->contains(s) && afterCounted.insert(s).second) work.push_back(s);
            }
        }
        // Kept on the plan: the widen asks the same of each reader it would point at its merge.
        p.early.scalarBlocks.clear();
        if (ownExit)
            for (const auto& b : cfg.blocks)
                if (!L->contains(b.get()) && !afterCounted.count(b.get())) p.early.scalarBlocks.insert(b.get());
        std::vector<VecReadSite> sites;
        {
            CFG_PASS_TIME("LoopVec::P.planLiveOuts.readsOutside");
            sites = readsOutside(mentions, L, p.early.exitBlock != nullptr);
        }
        CFG_PASS_COUNT("LoopVec::P.planLiveOuts.sites(1ms=1)", sites.size());
        for (const VecReadSite& site : sites) {
            CFGBlock* blk = site.blk;
            if (scalarLoopReads(p, blk)) continue;
            if (site.phiArg >= 0) {
                if (static_cast<size_t>(site.phiArg) >= blk->predecessors.size()) continue;
                if (scalarLoopEdge(p, blk, blk->predecessors[static_cast<size_t>(site.phiArg)])) continue;
            }
            const VReg u = site.v;
            if (!seen.insert(u).second) continue;
            bool reduced = false;
            for (PlanReduction& red : p.reductions) {
                const VReg root = sumRoot(fn, defIns, loopDefs, u);
                if (root == red.next) { red.reads.push_back(u); reduced = true; }
                else if (root == red.acc) {
                    declines.push_back("a sum read after the loop before its last step (v" +
                                       std::to_string(static_cast<int>(u.num())) + ")");
                    reduced = true;
                }
            }
            if (reduced) continue;
            // Down to the IV through copies and extensions (`movsxd` of an `int`
            // IV); each extension is replayed on the vector exit's value.
            std::vector<const Instruction*> exts;
            VReg r = resolveCopy(loopDefs, u);
            for (int hops = 0; hops < 8 && r != stepRoot && r != phiRoot; ++hops) {
                const Instruction* ext = defInstrOf(defIns, r);
                auto db = defBlk.find(r);
                if (!ext || ext->op != Op::MOVX_RR || db == defBlk.end() ||
                    !L->contains(db->second))
                    break;
                exts.insert(exts.begin(), ext);
                r = resolveCopy(loopDefs, ext->rs1);
            }
            if (r == stepRoot) p.liveOut.push_back({u, true, std::move(exts)});
            else if (r == phiRoot) p.liveOut.push_back({u, false, std::move(exts)});
            else declines.push_back("a value live out of the loop (v" +
                                    std::to_string(static_cast<int>(u.num())) + ", read in " +
                                    blockId(blk) + ")");
        }
    }

}

// Why the call `in` cannot be made one lane at a time (VecPlan::laneCalls), or nullptr: the shape
// half, asked while the body is scanned. A direct call to a callee that writes no memory
// (repeating it, or making it for some lanes only, is then the scalar loop's own effect), in a
// conditional arm (the lanes that take the arm call; the arm is branched over when none does),
// with an FP result and an argument. Its values' widths need the lane type, which the scan
// itself decides: laneCallWidthRefusal, from chooseLaneType.
const char* laneCallRefusal(const Instruction& in, const VecPlan& p) {
    if (in.op != OpRegistry::CALL || !in.callTarget()) return "not a direct call";
    if (in.callTarget()->purity == CallableInfo::Purity::NEITHER) return "a callee that may write memory";
    if (!p.pred.predicated(&in)) return "in a block every lane runs";
    if (!in.hasFlag(FLAG_RESULT_FP)) return "a result that is not FP";
    if (in.callArgs.empty()) return "no argument";
    return nullptr;
}

// The width half: every argument and the result an FP value of the loop's element type, or why
// not, the refused value named with its class and recorded width.
std::string laneCallWidthRefusal(const Instruction& in, const VecPlan& p, const Function& fn) {
    if (p.intLanes) return "an integer loop's";
    const uint8_t eb = p.f64 ? 8 : 4;
    auto refusal = [&](const char* what, VReg v) -> std::string {
        const Function::VRegType t = fn.typeOf(v);
        if (x64::isVirtualReg(v) && t.xmm && (!t.known || t.bytes == eb)) return std::string();
        return std::string(what) + " (v" + std::to_string(static_cast<int>(v.num())) + ": " +
               (t.xmm ? "xmm" : "gpr") + ", " + (t.known ? std::to_string(t.bytes) + " bytes" : "no width") +
               "; lanes " + std::to_string(eb) + " bytes)";
    };
    if (std::string why = refusal("a result that is not an FP lane", in.callResult()); !why.empty()) return why;
    for (VReg a : in.callArgs)
        if (std::string why = refusal("an argument that is not an FP lane", a); !why.empty()) return why;
    return std::string();
}

void PlanRun::scanAccesses() {
    // Body: calls, memory, arithmetic.
    // The index loads gathers own (VecPlan::Gather::idxOps): the gathers' dword offsets, not
    // lane data -- which is what lets an FP loop gather through an int index. Known before
    // the scan below types each access.
    if (kLoopVecGather)
        for (const Instruction* in : p.body)
            if (VecPlan::Gather g; isMemLoad(in->op) && gatherOf(*in, L, defBlk, defIns, fn, p.body, g))
                for (const Instruction* o : g.idxOps) p.gatherIdx.insert(o);
    noteMaskFeeds();
    for (CFGBlock* B : L->blocks) {
        for (const Instruction& in : B->irBlock->instructions) {
            if (p.filterOps.count(&in)) continue;   // checkFilter, planFilterChecks
            if (InstrAccess::entersOtherCode(in.op)) {
                if (const char* why = laneCallRefusal(in, p))
                    declines.push_back(std::string("a call or other code entry (") + opToString(in.op) +
                                       "): " + why);
                else
                    p.laneCalls.insert(&in);
                continue;
            }
            // A compare only sets flags: a select's (widened per lane), or the branch's
            // into a conditional arm (a lane mask), checked below.
            if (p.pred.isBranchCmp(&in) || &in == p.early.cmp || p.maskFeeds.count(&in)) continue;
            // An FP compare whose flags only selects read, each on a condition one AVX predicate
            // states: their mask (markBitLanes checks what they select).
            if (in.op == Op::UCOMISD_RR || in.op == Op::UCOMISS_RR) {
                const auto& ins = B->irBlock->instructions;
                bool readers = false, others = false;
                for (size_t k = static_cast<size_t>(&in - ins.data()) + 1; k < ins.size(); ++k) {
                    const Instruction& r = ins[k];
                    if (InstrAccess::flagUses(r, fn) != 0) {
                        const Op cc = setccAsCmovcc(r.op) != OpRegistry::NOP ? setccAsCmovcc(r.op) : r.op;
                        AvxPred pr;
                        if (ucomisJccPredicate(cmovccToJcc(cc), pr)) readers = true;
                        else others = true;
                    }
                    if (InstrAccess::flagDefs(r, fn) != 0) break;
                }
                if (readers && !others) {
                    p.fpSelCmps.insert(&in);
                    continue;
                }
            }
            if (InstrAccess::hasSideEffects(in.op) && !isMemStore(in.op) && !InstrAccess::isCompareOnly(in.op) &&
                !isBlockTerminator(in.op) && in.op != OpRegistry::PHI && &in != p.latchCmp) {
                declines.push_back("a side-effecting op (" + renderInstr(in) + ")");
                continue;
            }
            // `double(a[i])` of an i32 load: one `vcvtdq2pd` from memory; `double(b[i])` or
            // `float(b[i])` of a byte load: an extending load and a convert (cvtLoads, below).
            const Instruction* cvtSrc = isIntToFP(in.op) ? defInstrOf(defIns, in.rs1) : nullptr;
            const Instruction* byteSrc = isIntToFP(in.op) ? defThroughCopies(defIns, in.rs1) : nullptr;
            const bool convertsLoad = (cvtSrc && isConvertedI32Load(*cvtSrc, p.body)) ||
                                      (byteSrc && isConvertedByteLoad(*byteSrc, p.body, nullptr));
            // `double(f)` / `float(d)`: an f64 loop's half-width float lanes (halfF32, chosen with
            // the lane type, which declines the loop where its float data cannot be such).
            const bool convertsF32 = in.op == Op::CVTSS2SD_RR || in.op == Op::CVTSD2SS_RR;
            // `float(i)` of an i64 makes floats from qword lanes: those floats are half-width too
            // (not of a value under 2^31, which dword lanes convert: dwordValueToF32; not of a byte
            // load's, which its extending load makes dword lanes of).
            // `double(i)` / `float(i)` of a value the loop moves is neither: its dword lanes convert.
            const bool convertsIv = isIntToFP(in.op) && !convertsLoad &&
                                    !invariantThroughChain(in, L, defBlk, defIns, fn, 0) && convertsMoved(in);
            sawF32Convert = sawF32Convert || convertsF32 ||
                            (in.op == Op::CVTSI2SS_RR && !convertsLoad && !convertsIv && !dwordValueToF32(in, defIns));
            if (in.op == Op::CVTSI2SS_RR)
                notes.push_back("float(i64) of a value with " + std::to_string(knownHighZeros(in.rs1, defIns, 0)) +
                                " high zero bits (" + renderInstr(in) + ")");
            bool toGpr = false;
            const bool bitMove = kLoopVecBitLanes && bitMoveBytes(in.op, toGpr) != 0;   // decided by markBitLanes
            // A float / int32 conversion of lane data, too (an invariant one is the broadcast below).
            const bool laneCvt = kLoopVecBitLanes && laneCvtOf(in.op).kind != LaneCvtKind::None &&
                                 !invariantThroughChain(in, L, defBlk, defIns, fn, 0);
            if (in.op != OpRegistry::PHI && in.isFPOp() && !inV1FpVocabulary(in.op) && !convertsLoad && !convertsIv &&
                !convertsF32 && !bitMove && !laneCvt) {
                // An op on invariant inputs computes one value for every lane: a broadcast.
                if (invariantThroughChain(in, L, defBlk, defIns, fn, 0))
                    notes.push_back(std::string("invariant ") + opToString(in.op) +
                                    " in the body (a broadcast; LICM left it here)");
                else {
                    std::string d = "an FP op outside v1's add/sub/mul (" + renderInstr(in) + ")";
                    VRegList uses;
                    InstrAccess::getUses(in, uses);
                    for (VReg u : uses) {
                        const Instruction* def = defInstrOf(defIns, u);
                        auto blk = defBlk.find(u);
                        if (def && blk != defBlk.end() && blockInLoop(blk->second, L))
                            d += "\n[LoopVec]         in-loop operand def: " + renderInstr(*def);
                    }
                    declines.push_back(d);
                }
            }
            const bool ld = isMemLoad(in.op), st = isMemStore(in.op);
            if (!ld && !st) continue;
            // `a[idx[i]]`: one VPGATHERDD. Its address is no stream (SCEV gives it no step:
            // the offset is a loaded value it does not know).
            if (VecPlan::Gather g; ld && kLoopVecGather && gatherOf(in, L, defBlk, defIns, fn, p.body, g)) {
                // A computed gather's integer element is the bits of an FP loop's lanes (its
                // index is), not integer data.
                if (g.elem == VecElem::F64) sawF64 = true;
                else if (g.elem == VecElem::F32) sawF32 = true;
                else if (!g.computed) sawIntData = true;
                p.gathers.push_back(g);
                continue;
            }
            VecAccess a{&in, st, elemOf(in.op), oneNamePerGlobal(sev.getAccessAddr(in)), false, 0, nullptr};
            if (a.addr) a.affine = sev.affineInLoop(a.addr, L, a.step, a.start);
            // A symbolic stride: under `s == 1` (checked at entry, VecPlan::unitStrides) the
            // address is a unit-stride stream, and every later question -- its overlaps, its
            // dependences -- is asked of that address. Taken only when it IS unit stride.
            if (a.addr && !a.affine && a.elem != VecElem::Other && kLoopVecUnitStride) {
                const int bytes = elemBytes(a.elem, in);
                const VReg s = symbolicStrideOf(sev, a.addr, L);
                // LLVM's rule: not a stride known to be at least the trip count (a transpose's
                // `b[j * n + i]` over `j < n`), under which s == 1 means one iteration at most.
                // (getBackedgeTakenCount answers the BODY count, `bound - init`, not one less.)
                // Asked both ways: `n >= n` by identity, and a triangle's `k < j` under `j < n`
                // by the outer IV's own bound, which only the strict form `trip < s` reaches.
                const Scev* trip = s != NO_REG ? sev.getBackedgeTakenCount(L) : nullptr;
                const bool pointless = trip && (sev.isKnownPredicate(ScevPred::SGE, sev.getSCEV(s), trip) ||
                                                sev.isKnownPredicate(ScevPred::SLT, trip, sev.getSCEV(s)));
                if (s != NO_REG && pointless)
                    p.notes.push_back("stride v" + std::to_string(static_cast<int>(s.num())) + " not speculated: at least the "
                                      "trip count " + sev.str(trip));
                if (s != NO_REG && !pointless) {
                    const Scev* one = sev.substituteUnknown(a.addr, s, 1);
                    int64_t step = 0;
                    const Scev* start = nullptr;
                    if (one && sev.affineInLoop(one, L, step, start) && step == (p.descending ? -bytes : bytes)) {
                        a.addr = one;
                        a.affine = true;
                        a.step = step;
                        a.start = start;
                        if (std::find(p.unitStrides.begin(), p.unitStrides.end(), s) == p.unitStrides.end())
                            p.unitStrides.push_back(s);
                    }
                }
            }
            // A narrow index other than the IV (an i16 `a + i`, an `i * 4` recurrence) that may
            // wrap inside the trip: a stream only while it does not (VecPlan::narrow), so it
            // must at least move by a constant step.
            bool narrowWrap = false;
            if (a.affine && a.step != 0) {
                std::vector<VecPlan::NarrowIndex> found;
                narrowAddressValues(sev, fn, in, L, shapeOk ? p.iv.ivPhiResult : NO_REG, defBlk, defIns, found);
                for (VecPlan::NarrowIndex& nx : found) {
                    if (std::any_of(p.narrow.begin(), p.narrow.end(),
                                    [&](const VecPlan::NarrowIndex& q) { return q.value == nx.value && !q.i32; }))
                        continue;
                    if (!sev.affineInLoop(sev.getSCEV(nx.value), L, nx.step, nx.start)) {
                        narrowWrap = true;
                        break;
                    }
                    p.narrow.push_back(nx);
                }
            }
            const int bytes = elemBytes(a.elem, in);
            const std::string what = std::string(st ? "store " : "load ") + opToString(in.op);
            if ((a.elem == VecElem::F64 || a.elem == VecElem::F32) && !isPlainFpMove(in.op))
                declines.push_back("a folded FP load-op (" + what + "; only register forms widen)");
            if (a.elem == VecElem::Other) {
                declines.push_back("an access v1 has no scalar element for (" + what + ")");
            } else if (!a.affine) {
                declines.push_back("a non-affine address (" + what + (a.addr ? ": " + sev.str(a.addr) : std::string()) +
                                   ")");
            } else if (narrowWrap) {
                declines.push_back("an address whose narrow index moves by no constant step (" + what + ": " +
                                   sev.str(a.addr) + ")");
            } else if (a.step == 0) {
                // An FP load or store at one address for the whole loop: an invariant load
                // (loaded once, broadcast) or half of a sum kept in memory, decided below.
                // An integer store there may be a carried sum's write-back.
                if (isPlainFpMove(in.op) || (st && in.op == Op::MOV_MR && a.elem == VecElem::Int)) {
                    points.push_back(a);
                    continue;
                }
                if (st) declines.push_back("a store to an invariant address (" + what + ")");
                else declines.push_back("an invariant load in the body (" + what + "; LICM left it)");
            } else if (a.step != (p.descending ? -bytes : bytes)) {   // unit stride, either way
                strided.push_back({a, bytes, what});
            } else {
                if (a.elem == VecElem::F64) sawF64 = true;
                if (a.elem == VecElem::F32) sawF32 = true;
                if (a.elem == VecElem::Int && !p.gatherIdx.count(&in)) sawIntData = true;
            }
            accesses.push_back(a);
        }
    }
}

// VecPlan::wideIvExt: an integer extension of the body whose source is the IV plus a constant --
// through ADD_RI / SUB_RI at the extension's width, and copies -- where SCEV keeps the IV and the
// source inside that width with the extension's signedness over the scalar loop. Each lane of a
// vector iteration is an iteration the scalar loop runs (WidenRun applies it only where that
// holds), so its `ext(k + c)` is `ext(k) + c`: gcc's rule for distributing a conversion over a
// narrow sum under -fwrapv, the range proven rather than assumed.
void PlanRun::planWideIvExts() {
    static const bool wideIvIndex = kLoopVecWideIvIndex.asBool();
    const VReg ivPhi = p.iv.ivPhiResult;
    if (!wideIvIndex || ivPhi == NO_REG) return;
    for (const Instruction* in : p.body) {
        if (in->op != Op::MOVX_RR || in->isRdFP() || in->size < 1 || in->size > 4) continue;
        const bool sgn = in->hasFlag(FLAG_SIGNED);
        int64_t c = 0;
        VReg v = in->rs1;
        for (int depth = 0; depth < 8 && v != ivPhi; ++depth) {
            const Instruction* d = defInstrOf(defIns, v);
            if (!d) break;
            if ((d->op == Op::ADD_RI || d->op == Op::SUB_RI) && !d->isRdFP() && d->size == in->size &&
                d->imm >= -INT32_MAX && d->imm <= INT32_MAX) {
                c += d->op == Op::ADD_RI ? d->imm : -d->imm;
                v = d->rs1;
                continue;
            }
            const VReg src = InstrAccess::copySource(*d);
            if (src == NO_REG) break;
            v = src;
        }
        if (v != ivPhi || c < -INT32_MAX || c > INT32_MAX) continue;
        if (!sev.valueFits(sev.getSCEV(ivPhi), in->size, sgn) || !sev.valueFits(sev.getSCEV(in->rs1), in->size, sgn))
            continue;
        p.wideIvExt[in] = c;
        CFG_DEBUG_PRINT("LoopVec", "  index %s = ext(IV) %+lld at 64 bits: SCEV keeps it in range\n",
                        renderInstr(*in).c_str(), static_cast<long long>(c));
    }
}

void PlanRun::indexBody() {
    // Each access's record, and each body instruction's place in the body.
    for (const VecAccess& a : accesses) accessIndex.emplace(a.in, &a);
    for (size_t k = 0; k < p.body.size(); ++k) bodyPos.emplace(p.body[k], static_cast<int>(k));
    ivStep = shapeOk ? std::llabs(p.iv.step) : 1;   // iterations a vector lane spans
}

void PlanRun::groupStrided() {
    // A non-unit stride is a gather/scatter -- unless accesses sharing a base, a step
    // and a kind (load/store) tile the step exactly, which is a body unrolled by hand:
    // together they sweep the memory contiguously, and re-rolling recovers unit stride.
    // When the IV's step is that tile (`j += 4` over `c[j] .. c[j+3]`), the grouped plan widens the
    // group as one vector, each member a lane by its offset (LLVM's full interleave group,
    // which needs no gap handling); otherwise it is still a decline.
    // The candidate groups: the strided accesses of one direction, step, element size and
    // base, in the order their first member appears.
    std::vector<std::vector<size_t>> buckets;
    {
        std::map<std::tuple<bool, int64_t, int, const Scev*>, size_t> bucketOf;
        for (size_t j = 0; j < strided.size(); ++j) {
            const StridedAccess& t = strided[j];
            const auto key = std::make_tuple(t.a.store, t.a.step, t.bytes, sev.rangeBaseOf(t.a.start));
            auto [it, fresh] = bucketOf.emplace(key, buckets.size());
            if (fresh) buckets.emplace_back();
            buckets[it->second].push_back(j);
        }
    }
    for (const std::vector<size_t>& members : buckets) {
        const StridedAccess& s = strided[members.front()];
        const Scev* base = sev.rangeBaseOf(s.a.start);
        if (static_cast<int64_t>(members.size()) * s.bytes == s.a.step) {
            sawF64 = sawF64 || s.a.elem == VecElem::F64;
            sawF32 = sawF32 || s.a.elem == VecElem::F32;
            sawIntData = sawIntData || s.a.elem == VecElem::Int;
            // Lanes by offset: each member's constant offset from the lowest, in elements.
            int64_t lo = INT64_MAX;
            for (size_t j : members) lo = std::min(lo, ScalarEvolution::constOffsetOf(strided[j].a.start));
            std::vector<const Instruction*> byLane(members.size(), nullptr);
            bool lanesValid = true;
            for (size_t j : members) {
                const int64_t off = ScalarEvolution::constOffsetOf(strided[j].a.start) - lo;
                const int64_t lane = off / s.bytes;
                if (off % s.bytes != 0 || lane < 0 || lane >= static_cast<int64_t>(members.size()) ||
                    byLane[static_cast<size_t>(lane)]) {
                    lanesValid = false;
                    break;
                }
                byLane[static_cast<size_t>(lane)] = strided[j].a.in;
            }
            if (lanesValid && static_cast<int64_t>(members.size()) == ivStep) {   // grouped
                for (size_t lane = 0; lane < byLane.size(); ++lane) {
                    accessLane[byLane[lane]] = static_cast<int>(lane);
                    accessGroup[byLane[lane]] = base;
                }
            } else {
                const bool asGroup = lanesValid && ivStep == 1 && interleaveMembers(s, byLane);
                const std::string why = "an interleave group: " + std::to_string(members.size()) + " " +
                                        (s.a.store ? "stores" : "loads") + " at stride " +
                                        std::to_string(s.a.step) + " tile it, but not one member a "
                                        "lane per element of an IV step of " + std::to_string(ivStep);
                // Loads of three a flat sum may take try that first (no shuffles), and are a
                // group only if it fails; a pair is a group either way.
                if (lanesValid && ivStep == 1) mapCands.push_back(byLane);
                if (asGroup && (byLane.size() == 2 || !flatLoadOf(s)))
                    p.interleaves.push_back({s.a.store, byLane});
                else if (lanesValid && flatLoadOf(s))
                    flatCands.push_back({byLane, why, asGroup});
                else
                    mapDeclines.push_back(why);
            }
        } else {
            const std::string why = "stride " + std::to_string(s.a.step) + " bytes, element " +
                                    std::to_string(s.bytes) + " (gather/scatter: " + s.what + ")";
            // Loads at a stride of whole elements they do not tile: a flat sum with gaps might
            // take them (planFlatGroups), positions counted from the lowest.
            const int64_t G = s.bytes > 0 ? s.a.step / s.bytes : 0;
            bool gaps = flatLoadOf(s) && s.a.step > 0 &&
                        s.a.step % s.bytes == 0 && G >= 2 && G <= 8;
            std::vector<const Instruction*> byPos(gaps ? static_cast<size_t>(G) : 0, nullptr);
            int64_t lo = INT64_MAX;
            for (size_t j : members) lo = std::min(lo, ScalarEvolution::constOffsetOf(strided[j].a.start));
            for (size_t j : members) {
                if (!gaps) continue;
                const int64_t off = ScalarEvolution::constOffsetOf(strided[j].a.start) - lo;
                const int64_t pos = off / s.bytes;
                if (off % s.bytes != 0 || pos >= G || byPos[static_cast<size_t>(pos)])
                    gaps = false;
                else
                    byPos[static_cast<size_t>(pos)] = strided[j].a.in;
            }
            // A flat map may take loads with gaps too, read whole where a store group writes
            // the same elements (planFlatMap), and a second load of one element (`(p.x + q.x) *
            // q.x`) as a duplicate of the first; a sum has no store group.
            if (G >= 2 && G <= 8 && !s.a.store && ivStep == 1 && s.a.step > 0 && s.a.step % s.bytes == 0) {
                std::vector<const Instruction*> at(static_cast<size_t>(G), nullptr);
                std::vector<std::pair<const Instruction*, const Instruction*>> dups;   // (first, again)
                bool valid = true;
                for (size_t j : members) {
                    const int64_t off = ScalarEvolution::constOffsetOf(strided[j].a.start) - lo;
                    const int64_t q = off / s.bytes;
                    if (off % s.bytes != 0 || q >= G) valid = false;
                    else if (at[static_cast<size_t>(q)]) dups.push_back({at[static_cast<size_t>(q)], strided[j].a.in});
                    else at[static_cast<size_t>(q)] = strided[j].a.in;
                }
                if (valid) {
                    mapCands.push_back(at);
                    for (const auto& [first, again] : dups) mapDups[first].push_back(again);
                }
            }
            if (gaps) {
                sawIntData = true;
                flatCands.push_back({byPos, why, false});
            } else {
                mapDeclines.push_back(why);
            }
        }
    }
}

// The integer sums that only count (VecPlan::Reduction::truths): each step adds or subtracts a
// truth of this loop (truthCondition) that nothing else reads, through copies and extensions.
// chooseLaneType says which of them run as counts.
void PlanRun::planCounts() {
    static const bool on = kLoopVecCounts.asBool();
    if (!on) return;
    for (PlanReduction& r : p.reductions) {
        if (!r.isInt || r.counted() || r.product || r.minmax || r.load || r.store || !r.phi) continue;
        std::vector<const Instruction*> truths, between;
        VReg sum = r.acc;   // what the next step adds to
        for (const Instruction* step : r.chain) {
            if (step->op != Op::ADD_RR && step->op != Op::SUB_RR) break;
            const Instruction* d = soleTruth(sumRoot(fn, defIns, L, step->rs1) == sum ? step->rs2 : step->rs1, between);
            if (!d) break;
            truths.push_back(d);
            sum = step->rd;
        }
        if (truths.size() == r.chain.size()) r.truths = std::move(truths);
    }
}

// `r`, whose steps add truths, as a count: a scalar, its truths and steps no lane data.
void PlanRun::takeCount(PlanReduction& r) {
    r.count = true;
    r.ordered = true;
    for (size_t k = 0; k < r.chain.size(); ++k) {
        const Instruction* step = r.chain[k];
        const Instruction* truth = r.truths[k];
        p.countConds[truth] = truthCondition(*truth, defIns);
        p.countOps.insert(step);
        for (VReg from : {step->rs1, step->rs2}) {   // the operand that leads to the truth
            std::vector<const Instruction*> between;
            if (soleTruth(from, between) == truth) p.countOps.insert(between.begin(), between.end());
        }
    }
    notes.push_back("a count of " + std::to_string(r.truths.size()) + " condition(s) at v" +
                    std::to_string(static_cast<int>(r.acc.num())) + ", " + std::to_string(r.bytes) + " bytes");
}

// The mask tests whose flags only counts' conditions read (`n += x == t` of FP values): the vcmp's
// lanes are the condition's, and the vcmp and its move no ops of their own while nothing else
// reads them (noteMaskFeeds, for a branch's).
void PlanRun::noteCountFeeds() {
    for (size_t i = 0; i < p.body.size(); ++i) {
        const Instruction* mv = nullptr;
        const Instruction* test = p.body[i];
        const Instruction* vcmp = maskBranchCompare(*test, defIns, mv);
        if (!vcmp || p.pred.isBranchCmp(test) || test == p.early.cmp || readsOf(mv->rd, mentions) != 1) continue;
        bool counts = false, others = false;
        for (size_t k = i + 1; k < p.body.size(); ++k) {
            if (InstrAccess::flagUses(*p.body[k], fn) != 0) (p.countConds.count(p.body[k]) ? counts : others) = true;
            if (InstrAccess::flagDefs(*p.body[k], fn) != 0) break;
        }
        if (!counts || others) continue;
        if (readsOf(vcmp->rd, mentions) == 1) p.maskFeeds.insert(vcmp);
        p.maskFeeds.insert(mv);
        p.maskCmpOf[test] = vcmp;
    }
}

void PlanRun::chooseLaneType() {
    // An all-integer loop. Its lanes are as wide as its widest integer element -- a
    // store's, a sum's, a load's -- and a narrower load extends into them as it loads
    // (extendingLoadOf), giving its readers the value the scalar `movzx` / `movsx` /
    // `movsxd` made. An `int` loads as `movsxd` (MOVX_RM of 4 bytes) into an i32 lane all
    // the same: the lane validation below admits only 4-byte readers of it. Bytes alone make
    // byte lanes and words word lanes, which compare, copy, select and do the arithmetic whose
    // lane reads only its operands' lanes (planned below).
    // A loop that converts between float and double, or holds both, is an f64 loop whose
    // floats are half-width lanes (halfF32): four a vector iteration, as its doubles are. Its
    // float data must be unit-stride streams or a pair store group (each lane's two floats one
    // qword: Box-Muller's cos / sin halves) -- a float gather, a float sum, a float pair load, a
    // descending loop have no half-width form here.
    if (sawF32Convert || (sawF32 && sawF64)) {
        bool all = !p.descending;
        for (const VecPlan::Gather& g : p.gathers)
            if (g.elem == VecElem::F32) all = false;
        for (const PlanReduction& r : p.reductions)
            if (!r.isInt && !r.f64) all = false;
        for (const VecAccess& a : accesses) {
            if (a.elem != VecElem::F32) continue;
            const VecPlan::Interleave* g = interleaveOf(p, a.in);
            const bool pairStore = g && g->store && g->lane.size() == 2 && a.affine && a.step == 8;
            if ((a.affine && a.step == 4 && !g) || pairStore) p.f32Accesses.insert(a.in);
            else all = false;
        }
        // Else an f32 loop of double pairs (VecPlan::pairF64), where its doubles are values only.
        bool pairs = kLoopVecF64Pairs.asBool();
        for (const VecPlan::Gather& g : p.gathers)
            if ((g.elem == VecElem::F64 && !g.computed) || (g.elem == VecElem::Int && g.load->size == 8)) pairs = false;
        for (const PlanReduction& r : p.reductions)
            if (!r.isInt && r.f64) pairs = false;
        for (const VecAccess& a : accesses)
            if (a.elem == VecElem::F64) pairs = false;
        if ((!all || pairsFirst) && pairs) {
            p.f32Accesses.clear();
            sawF64 = false;
            sawF32 = true;
            p.pairF64 = true;
        } else if (!all) {
            declines.push_back("float data of an f64 loop that is not a unit-stride stream (a float gather, "
                               "a float sum, a stride, a descending loop), and double data an f32 loop's "
                               "pairs do not take (a double stream, gather or sum)");
            p.f32Accesses.clear();
        } else {
            sawF32 = false;
            sawF64 = true;
            p.halfF32 = true;
        }
    }
    // An FP loop whose only integer data are loads it converts to its own FP type: an f64 loop's
    // i32 loads (`vcvtdq2pd` from memory), and byte loads into either kind of lanes (an
    // extending load, four bytes into an xmm's dwords for double lanes, eight into a ymm's for
    // float lanes, then vcvtdq2pd / vcvtdq2ps). Those load as FP data, the loop stays an FP
    // loop. A byte converted to the other type than the lanes' (`float(b)` among half-width
    // floats, `double(b)` among an f32 loop's pairs) has no form here. A loop with no FP data
    // but FP sums (`s += double(b[i])`) takes the sums' type.
    const bool fpSumsOnly = !sawF64 && !sawF32 && !p.reductions.empty() &&
                            std::all_of(p.reductions.begin(), p.reductions.end(),
                                        [](const PlanReduction& r) { return !r.isInt && !r.load; });
    const bool sumsF64 = fpSumsOnly && p.reductions.front().f64;
    if (sawIntData && (sawF64 != sawF32 || fpSumsOnly)) {
        const bool lanesF64 = fpSumsOnly ? sumsF64 : sawF64;
        bool all = true;
        for (const VecAccess& a : accesses) {
            if (a.elem != VecElem::Int || !a.affine || a.step == 0) continue;
            bool toF64 = false;
            const bool i32 = lanesF64 && isConvertedI32Load(*a.in, p.body);
            const bool byte = isConvertedByteLoad(*a.in, p.body, &toF64) && toF64 == lanesF64;
            if (!a.store && (i32 || byte)) p.cvtLoads.insert(a.in);
            else all = false;
        }
        if (all && !p.cvtLoads.empty()) {
            sawIntData = false;
            sawF64 = lanesF64;
            sawF32 = !lanesF64;
        } else {
            p.cvtLoads.clear();
        }
    }
    // An FP loop whose integer data are all unit-stride loads and stores at its own element width
    // (no integer sum, no integer gather), or members of an interleave group at that width (the
    // group's vectors are shuffled as bits): its bit lanes, read and written as they are
    // (intMemLanes); the loop stays an FP loop. markBitLanes then requires what they store to be
    // bit lanes.
    if (sawIntData && sawF64 != sawF32 && kLoopVecBitLanes && !p.descending) {
        const uint8_t w = sawF64 ? 8 : 4;
        bool all = std::none_of(p.reductions.begin(), p.reductions.end(),
                                [](const PlanReduction& r) { return r.isInt && !r.counted() && r.truths.empty(); }) &&
                   std::none_of(p.gathers.begin(), p.gathers.end(),
                                [](const VecPlan::Gather& g) { return g.elem == VecElem::Int && !g.computed; });
        for (const VecAccess& a : accesses) {
            if (a.elem != VecElem::Int || p.gatherIdx.count(a.in)) continue;
            // An extending load at the lanes' width loads the lane's bits (an `int`'s `movsxd`);
            // what reads the extension markBitLanes checks at that width (bitLaneIdentityExt).
            const bool word = (a.in->op == Op::MOV_RM || a.in->op == Op::MOVX_RM || a.in->op == Op::MOV_MR ||
                               a.in->op == Op::MOV_MI) &&
                              a.in->size == w;
            // A store group writes its members' value registers: no immediate member.
            const VecPlan::Interleave* g = interleaveOf(p, a.in);
            const int64_t step = g ? static_cast<int64_t>(g->lane.size()) * w : w;
            if (word && a.affine && a.step == step && !(g && a.in->op == Op::MOV_MI)) p.intMemLanes.insert(a.in);
            else all = false;
        }
        if (all && !p.intMemLanes.empty()) sawIntData = false;
        else p.intMemLanes.clear();
    }
    // A loop with no data but FP sums (all of what it computes reaches memory through them),
    // or a `double` of a value it moves (nested_fp's `s + double(k)`): FP lanes all the
    // same -- of the sums' type, f64 for a convert.
    if (!sawIntData && !sawF64 && !sawF32) {
        const bool fpSums = !p.reductions.empty() && std::all_of(p.reductions.begin(), p.reductions.end(),
                                                                 [](const PlanReduction& r) { return !r.isInt && !r.load; });
        if (fpSums && !p.reductions.front().f64) sawF32 = true;
        else if (fpSums || !p.ivConverts.empty())
            (fpSums || std::any_of(p.ivConverts.begin(), p.ivConverts.end(),
                                   [](const auto& e) { return isIntToF64(e.first->op); })
                 ? sawF64 : sawF32) = true;
    }
    // A loop with no data but an integer reduction of what the IV computes (a product of the
    // counts, a sum of squares): the reduction is the lane data, its width the lanes'.
    const bool reductionOnly = !sawIntData && !sawF64 && !sawF32 && !p.reductions.empty() &&
                               std::all_of(p.reductions.begin(), p.reductions.end(),
                                           [](const PlanReduction& r) { return r.isInt && !r.load && !r.counted(); });
    if (reductionOnly) sawIntData = true;
    if (sawIntData && !kLoopVecInt) declines.push_back("integer data (loop-vectorize-int off)");
    if (sawIntData && kLoopVecInt) {
        if (sawF64 || sawF32) declines.push_back("mixed integer and FP data");
        uint8_t accessW = 0;
        for (const VecAccess& a : accesses)
            if (a.elem == VecElem::Int && a.affine && a.step != 0 && !p.gatherIdx.count(a.in))
                accessW = std::max(accessW, a.in->size);
        for (const VecPlan::Gather& g : p.gathers)
            if (g.elem == VecElem::Int) accessW = std::max(accessW, g.load->size);
        // An i64 sum of i32 lane values extended keeps the lanes i32 (widenExt); any other
        // sum is as wide as the lanes.
        uint8_t laneW = accessW;
        for (PlanReduction& r : p.reductions) {
            if (!r.isInt || r.counted() || !r.truths.empty()) continue;
            if (accessW == 4) r.widenExt = widenedAddend(fn, defIns, L, r, p.body);
            if (!r.widenExt) laneW = std::max(laneW, r.bytes);
        }
        // A sum of truths of the lanes' own width stays one: `acc - mask` a vector, where a count
        // is a mask move, a POPCNT and an add. Of any other width it is a count.
        for (PlanReduction& r : p.reductions) {
            if (r.truths.empty()) continue;
            if (accessW != 0 && (r.bytes != laneW || laneW < 4)) takeCount(r);
            else laneW = std::max(laneW, r.bytes);
        }
        if (std::any_of(p.reductions.begin(), p.reductions.end(),
                        [](const PlanReduction& r) { return r.isInt && !r.counted() && r.bytes < 4; }))
            declines.push_back("an integer sum of 1 or 2 bytes");
        bool sawNarrowLoad = false;
        for (const VecAccess& a : accesses) {
            if (a.elem != VecElem::Int || !a.affine || a.step == 0 || p.gatherIdx.count(a.in)) continue;
            const uint8_t w = a.in->size;
            const bool extends = a.in->op == Op::MOVX_RM || (!a.store && loadZeroExtends(*a.in));
            const bool narrowLoad = extends && w == laneW && laneW < 4;
            if (w != 1 && w != 2 && w != 4 && w != 8)
                declines.push_back("an integer element of " + std::to_string(w) +
                                   " bytes (integer lanes widen 1, 2, 4 and 8)");
            else if (w < laneW && (a.store || !extends ||
                                   extendingLoadOf(w, laneW, a.in->hasFlag(FLAG_SIGNED)) == OpRegistry::NOP))
                declines.push_back("an integer element of " + std::to_string(w) + " bytes in lanes of " +
                                   std::to_string(laneW) + " (" + renderInstr(*a.in) + ")");
            else if (w == 1 && laneW == 1 && !a.store && !extends)
                declines.push_back("a byte load that does not extend (" + renderInstr(*a.in) + ")");
            else if (w < laneW && p.extLoads.insert(a.in).second)
                notes.push_back(std::string("an extending load into lanes of ") + std::to_string(laneW) + ", " +
                                opToString(extendingLoadOf(w, laneW, a.in->hasFlag(FLAG_SIGNED))) + " (" +
                                renderInstr(*a.in) + ")");
            p.intBytes = laneW;
            if (narrowLoad) {
                const bool sx = a.in->hasFlag(FLAG_SIGNED);
                if (sawNarrowLoad && sx != p.narrowSigned)
                    declines.push_back(narrowName(laneW) + " loads of both signednesses (" + renderInstr(*a.in) + ")");
                p.narrowSigned = sx;
                sawNarrowLoad = true;
            }
        }
        if (reductionOnly || !p.gathers.empty()) p.intBytes = laneW;   // no lane access may set it
        p.intLanes = p.intBytes != 0;
    }
    if (!sawIntData)   // an FP loop has no integer sums, only counts
        for (PlanReduction& r : p.reductions)
            if (!r.truths.empty()) takeCount(r);
    if (sawF64 && sawF32) declines.push_back("mixed f32 and f64 data");
    if (!sawF64 && !sawF32 && !sawIntData) declines.push_back("no unit-stride data (nothing to widen)");
    p.f64 = !(sawF32 && !sawF64);
    for (CFGBlock* B : L->blocks)
        for (const Instruction& in : B->irBlock->instructions)
            if (!p.laneCalls.count(&in)) continue;
            else if (const std::string why = laneCallWidthRefusal(in, p, fn); !why.empty())
                declines.push_back(std::string("a call or other code entry (") + opToString(in.op) + "): " + why);
    // Half-width floats are an f64 loop's other element type, double pairs an f32 loop's.
    if (!p.intLanes && !p.halfF32 && !p.pairF64)
        for (const Instruction* in : p.body) declineOtherWidthFpOp(*in, p.f64, declines);
    // A moved value's convert makes the loop's own element, an f64 loop's half-width floats or an
    // f32 loop's double pairs.
    for (const auto& [cvt, step] : p.ivConverts) {
        const bool toF64 = isIntToF64(cvt->op);
        if (p.intLanes || (toF64 != p.f64 && !(toF64 ? p.pairF64 : p.halfF32))) {
            declines.push_back("a value the loop moves converted to an FP type the loop has no lanes of");
            break;
        }
    }
    // AVX: 4 doubles, 8 floats, 8 i32 or 4 i64 a ymm.
    const int elemBytesOfLoop = p.intLanes ? p.intBytes : (p.f64 ? 8 : 4);
    p.vf = kLoopVecBytes / elemBytesOfLoop;

}

// An f64 loop's half-width float accesses (halfF32) are 128-bit moves, which have no masked
// form in a conditional arm, no place in a flat group, and no window in a find-first loop:
// one there declines.
// An f32 loop's double pairs are built for a map loop's values: not in a find-first loop's
// windows, nor beside groups of accesses (a flat sum or map, an interleave, a hand-unrolled body).
void PlanRun::checkF32Accesses() {
    // An FP loop's integer data (intMemLanes) are each one `vmovdqu`, or an interleave group's
    // shuffled vectors: not a find-first loop's windows, nor a flat sum's or map's grouped accesses.
    if (!p.intMemLanes.empty()) {
        if (p.early.cmp) declines.push_back("an FP loop's integer data in a find-first loop");
        if (p.mapG || p.flatU || p.grouped)
            declines.push_back("an FP loop's integer data in a loop of grouped accesses");
    }
    if (p.pairF64) {
        if (p.early.cmp) declines.push_back("double pairs in a find-first loop");
        if (p.mapG || p.flatU || p.grouped || !p.interleaves.empty())
            declines.push_back("double pairs in a loop of grouped accesses");
    }
    if (!p.halfF32) return;
    if (p.early.cmp) declines.push_back("half-width float lanes in a find-first loop");
    for (const Instruction* in : p.f32Accesses) {
        if (p.pred.predicated(in))
            declines.push_back("a half-width float access in a block not every lane runs (" + renderInstr(*in) + ")");
        bool grouped = p.flatLoads.count(in) != 0;
        for (const VecPlan::MapGroup& g : p.mapGroups)
            grouped = grouped || std::find(g.members.begin(), g.members.end(), in) != g.members.end();
        if (grouped) declines.push_back("a half-width float access in a flat group (" + renderInstr(*in) + ")");
    }
}

// An FP loop's bit lanes (VecPlan::bitLanes): forward from each move of a lane's FP value into
// a GPR, at the element's width, through the integer lane ops over it (the vocabulary of
// integer lanes, intLaneFormOf, at that width: an exp's shift and add of the exponent bits);
// a move of such a value back into the FP file is lane data again. Anything else reading one
// -- a store of the bits, a compare, an address -- declines: those are not built. A move of an
// INVARIANT value either way is a broadcast, as before.
void PlanRun::markBitLanes() {
    if (p.intLanes || !kLoopVecBitLanes) return;
    const uint8_t w = p.f64 ? 8 : 4;
    auto inLoop = [&](VReg v) {
        auto b = defBlk.find(v);
        return b != defBlk.end() && blockInLoop(b->second, L);
    };
    // A gather's address ops are its own (dropped from the vector loop); a computed gather's
    // load reads its index's lanes as offsets (planGathers requires them to be bit lanes) and,
    // loading an integer, gives bit lanes.
    FlatSet<const Instruction*> gatherAddr;
    FlatMap<const Instruction*, const VecPlan::Gather*> computedAt;
    for (const VecPlan::Gather& g : p.gathers) {
        gatherAddr.insert(g.addr.begin(), g.addr.end());
        if (g.computed) computedAt[g.load] = &g;
    }
    // Its register operands: bit lanes, or one value for every lane.
    auto laneOrUniform = [&](VReg u) {
        return u == NO_REG || p.bitLanes.count(u) || regInvariant(u, L, defBlk, defIns, fn);
    };
    const Instruction* flagsFrom = nullptr;   // the last flag writer seen, while it is a bitCmps one
    VRegSet& bools = p.boolLanes;
    VRegSet& truths = p.truthLanes;
    // A value merged at a join: a GPR phi each of whose values is bit lanes or a constant that fits
    // a lane is bit lanes (pow's parity, `c ? bits(a) : bits(b)` as branches); a bool where each
    // is a bool or 0 / 1 (`a || b`'s and `a && b`'s, set on each edge); a truth where each is a
    // truth or 0 / 1 (b's FP mask tested as a value). The body holds no phis, so each block's are
    // visited before the first body instruction at or past it, in body order.
    FlatMap<const Instruction*, size_t> blockAt;
    for (size_t k = 0; k < bodyBlocks.size(); ++k)
        for (const Instruction& in : bodyBlocks[k]->irBlock->instructions) blockAt[&in] = k;
    auto constDef = [&](VReg v) { return loopVecConstDef(v, defIns); };
    auto boolConst = [&](VReg v) {
        const Instruction* d = constDef(v);
        return d && (d->imm == 0 || d->imm == 1);
    };
    auto laneConst = [&](VReg v) {   // a constant whose lane form is its own bits (it fits the lane)
        const Instruction* d = constDef(v);
        return d && (w == 8 || (d->imm >= INT32_MIN && d->imm <= UINT32_MAX));
    };
    size_t phisDone = 0;
    auto boolPhisThrough = [&](size_t last) {
        for (; phisDone <= last && phisDone < bodyBlocks.size(); ++phisDone)
            for (const Instruction& ph : bodyBlocks[phisDone]->irBlock->instructions) {
                if (ph.op != OpRegistry::PHI) break;
                if (fn.typeOf(ph.rd).xmm || ph.callArgs.empty()) continue;
                bool allLanes = true, allBool = true, allTruth = true;
                for (VReg a : ph.callArgs) {
                    const bool b = bools.count(a) || boolConst(a);
                    allBool = allBool && b;
                    allTruth = allTruth && (b || truths.count(a));
                    // An invariant (or the loop's copy of one) no wider than a lane is one value
                    // for every lane: its splat (`c ? k : info[s]`, k an argument).
                    const Function::VRegType t = fn.typeOf(a);
                    const bool uniformLane = regInvariant(a, L, defBlk, defIns, fn) && !t.xmm && t.known && t.bytes <= w;
                    allLanes = allLanes && (p.bitLanes.count(a) || laneConst(a) || uniformLane);
                }
                if (!allLanes) continue;
                p.bitLanes.insert(ph.rd);
                if (allTruth) truths.insert(ph.rd);
                if (allBool) bools.insert(ph.rd);
            }
    };
    for (const Instruction* in : p.body) {
        if (auto at = blockAt.find(in); at != blockAt.end()) boolPhisThrough(at->second);
        // The loop's integer data at its width (intMemLanes): a load is bit lanes; a store writes
        // them, or one value for every lane.
        if (p.intMemLanes.count(in)) {
            if (isMemLoad(in->op)) p.bitLanes.insert(in->rd);
            else if (in->op == Op::MOV_MR && !laneOrUniform(in->rs1))
                declines.push_back("an integer store of a value that is not bit lanes (" + renderInstr(*in) + ")");
            continue;
        }
        // An FP compare only selects read: its lanes' mask, at the loop's FP element (an f32 loop's
        // double pairs compare a half at a time).
        if (p.fpSelCmps.count(in)) {
            if (!fpCompareHasLanes(p, in->op == Op::UCOMISD_RR))
                declines.push_back("a select on an FP compare of the other element type (" + renderInstr(*in) + ")");
            else
                notes.push_back("bit lanes selected on an FP compare's mask (" + renderInstr(*in) + ")");
            flagsFrom = in;
            continue;
        }
        // The mask test a count's condition reads: its vcmp's lanes.
        if (const auto m = p.maskCmpOf.find(in);
            m != p.maskCmpOf.end() && !p.pred.isBranchCmp(in) && in != p.early.cmp) {
            if (!fpCompareHasLanes(p, m->second->op == Op::VCMPSD_RRRI))
                declines.push_back("a count on an FP compare of the other element type (" + renderInstr(*m->second) + ")");
            flagsFrom = m->second;
            continue;
        }
        // A count's condition (VecPlan::countConds): the lanes a compare of FP lanes or bit lanes holds in.
        if (const auto cond = p.countConds.find(in); cond != p.countConds.end()) {
            LaneCond c;
            if (!flagsFrom || !laneCondAfter(cond->second, *flagsFrom, c))
                declines.push_back("a count of a condition that is no lane compare's (" + renderInstr(*in) + ")");
            continue;
        }
        const Instruction* setsFlags = InstrAccess::flagDefs(*in, fn) != 0 ? in : nullptr;
        // A select on a bit-lane compare's flags: the compare's mask picks each lane. At the
        // lanes' width or wider (a u32's cmov at 8 bytes): a select moves each bit where it is,
        // so the lane's low bytes are picked the same.
        LaneCond lc;
        if (flagsFrom && InstrAccess::flagUses(*in, fn) != 0 && laneCondOf(in->op, LaneFlags::Cmp, lc) &&
            (in->size >= w || dwordOnQword(p, *in)) && InstrAccess::getDef(*in) != NO_REG) {
            if (!laneOrUniform(in->rs1) || !laneOrUniform(in->rs2))
                declines.push_back("a select of bit lanes and a value the loop computes in a GPR (" +
                                   renderInstr(*in) + ")");
            p.bitLanes.insert(InstrAccess::getDef(*in));
            continue;
        }
        // A SETcc of one: each lane's condition, 0 or 1 (a bool another compare then tests).
        if (flagsFrom && setccAsCmovcc(in->op) != OpRegistry::NOP && InstrAccess::getDef(*in) != NO_REG) {
            p.bitLanes.insert(InstrAccess::getDef(*in));
            bools.insert(InstrAccess::getDef(*in));
            truths.insert(InstrAccess::getDef(*in));
            continue;
        }
        if (setsFlags) flagsFrom = nullptr;
        if (p.countOps.count(in)) continue;
        // A compare's chain into a branch or an exit (an FP == moved to a GPR and tested) is
        // the lane mask's, which scanAccesses passed over the same way.
        if (p.pred.isBranchCmp(in) || in == p.early.cmp || p.maskFeeds.count(in)) continue;
        if (laneFlagsOf(in->op) == LaneFlags::Cmp && readsAny(*in, p.bitLanes) &&
            (in->size == w || wideBoolCompare(*in, p, w) || dwordOnQword(p, *in))) {
            const VReg rs2 = in->op == Op::CMP_RR ? in->rs2 : NO_REG;
            if (!laneOrUniform(in->rs1) || !laneOrUniform(rs2))
                declines.push_back("a compare of bit lanes and a value the loop computes in a GPR (" +
                                   renderInstr(*in) + ")");
            p.bitCmps.insert(in);
            flagsFrom = in;
            continue;
        }
        if (gatherAddr.count(in)) continue;
        if (auto c = computedAt.find(in); c != computedAt.end()) {
            if (c->second->elem == VecElem::Int && p.bitLanes.count(c->second->index)) p.bitLanes.insert(in->rd);
            continue;
        }
        bool toGpr = false;
        const VReg d = InstrAccess::getDef(*in);
        // A float / integer conversion (laneCvtOf): FP lanes into bit lanes, or back. `double(i)` of an
        // i32 load, of a byte load (through copies) or of the IV is emitConvert's (cvtLoads, ivConverts).
        if (const LaneCvt cvt = laneCvtOf(*in, defIns, w); cvt.kind != LaneCvtKind::None) {
            const VReg src = in->rs1;
            const Instruction* sdef = defThroughCopies(defIns, src);
            if (p.ivConverts.count(in) || (!cvt.toGpr && sdef && p.cvtLoads.count(sdef))) continue;
            const bool lanes = cvt.toGpr ? inLoop(src) : p.bitLanes.count(src) != 0;
            if (!lanes) {
                if (!cvt.toGpr && inLoop(src) && !invariantThroughChain(*in, L, defBlk, defIns, fn, 0))
                    declines.push_back("a GPR value the loop computes converted into FP lanes (" + renderInstr(*in) + ")");
                continue;   // an invariant's conversion: one scalar
            }
            // An f32 loop's double pairs: `double(i)` of dword lanes and `i32(d)` into them, a half
            // at a time (I32ToF64 / F64ToI32 on four lanes each).
            const bool pairCvt = p.pairF64 && w == 4 &&
                                 (cvt.kind == LaneCvtKind::I32ToF64 || cvt.kind == LaneCvtKind::F64ToI32);
            if (pairCvt) {
                if (cvt.toGpr) p.bitLanes.insert(d);
                continue;
            }
            if (cvt.laneBytes != w)
                declines.push_back("a float / integer conversion of " + std::to_string(cvt.laneBytes) +
                                   "-byte lanes in a loop of " + std::to_string(w) + "-byte lanes (" +
                                   renderInstr(*in) + ")");
            else if (cvt.toGpr)
                p.bitLanes.insert(d);
            continue;
        }
        const uint8_t mb = bitMoveBytes(in->op, toGpr);
        if (mb != 0) {
            const VReg src = in->rs1;
            if (toGpr) {
                if (!inLoop(src)) continue;   // an invariant's bits: one scalar
                // A double's bits in an f32 loop of pairs: its low dwords, which the readers of a
                // dword bit lane take alone (each one is checked at 4 bytes below).
                const bool pairBits = p.pairF64 && mb == 8 &&
                                      fpValueBytes(src, defIns, fn, [](VReg) { return 0; }, 0) == 8;
                if (pairBits) p.pairBitMoves.insert(in);
                if (mb != w && !pairBits) {
                    declines.push_back("a lane's bits moved at another width than its element's (" + renderInstr(*in) +
                                       ")");
                    continue;
                }
                p.bitLanes.insert(d);
                // An FP compare's mask: 0 or all ones a lane, a truth.
                const Instruction* sd = defInstrOf(defIns, src);
                if (sd && (sd->op == Op::VCMPSS_RRRI || sd->op == Op::VCMPSD_RRRI)) truths.insert(d);
            } else if (p.bitLanes.count(src)) {
                if (mb != w)
                    declines.push_back("bit lanes moved back at another width than the element's (" + renderInstr(*in) +
                                       ")");
            } else if (inLoop(src) && !invariantThroughChain(*in, L, defBlk, defIns, fn, 0)) {
                declines.push_back("a GPR value the loop computes moved into FP lanes (" + renderInstr(*in) + ")");
            }
            continue;
        }
        if (!readsAny(*in, p.bitLanes)) continue;
        // A copy is the same lanes, and so is an extension from at least the lanes' width (a
        // dword local's load, `mov r32, r32`, in float lanes). In qword lanes a `mov r32, r32`
        // keeps the low dword and zeroes the high (emitBitMove's dwordOnQword copy).
        if ((in->op == Op::COPY || in->op == Op::MOV_RR || bitLaneIdentityExt(*in, w)) && d != NO_REG) {
            p.bitLanes.insert(d);
            if (bools.count(in->rs1)) bools.insert(d);
            if (truths.count(in->rs1)) truths.insert(d);
            continue;
        }
        // A LEA of bit lanes (`k * 3` strength-reduced): at the lanes' width, or 32-bit on qword
        // lanes (laneLea).
        if (in->op == Op::LEA_R && d != NO_REG) {
            const MemOperand mo = memOperand(*in);
            const RegAddr* ra = std::get_if<RegAddr>(&mo);
            if (ra && (in->size == 0 || in->size == w || dwordOnQword(p, *in)) && laneOrUniform(ra->base) &&
                laneOrUniform(ra->index)) {
                p.bitLanes.insert(d);
            } else {
                declines.push_back("a LEA of bit lanes with no lane form (" + renderInstr(*in) + ")");
            }
            continue;
        }
        // An f64 loop's 32-to-64 extension of a bit lane: zero (the high dwords cleared) or sign
        // (shifted up 32 and arithmetically back).
        if (in->op == Op::MOVX_RR && w == 8 && in->extendSourceBytes() == 4 && d != NO_REG) {
            p.bitLanes.insert(d);
            if (!in->hasFlag(FLAG_SIGNED) && bools.count(in->rs1)) bools.insert(d);
            if (truths.count(in->rs1)) truths.insert(d);
            continue;
        }
        IntLaneForm f;
        const bool dq = dwordOnQword(p, *in);
        if (!intLaneFormOf(*in, dq ? 4 : w, f) || f.packed == OpRegistry::NOP || (in->size != w && !dq) ||
            d == NO_REG) {
            // A select names the flag writer it read and why that was not a bit-lane compare.
            std::string why;
            if (InstrAccess::flagUses(*in, fn) != 0) {
                const Instruction* src = nullptr;
                for (const Instruction* b : p.body) {
                    if (b == in) break;
                    if (InstrAccess::flagDefs(*b, fn) != 0) src = b;
                }
                why = !src ? "; no flag writer before it in the body"
                    : p.bitCmps.count(src) ? "; its flags are a bit-lane compare's, but it is " +
                                                 std::to_string(in->size) + " bytes"
                    : "; its flags are " + renderInstr(*src) + "'s, not a bit-lane compare's" +
                          (p.pred.isBranchCmp(src) ? " (a branch's)" : "");
            }
            declines.push_back("bit lanes read by an op that is not an integer lane op at " + std::to_string(w) +
                               " bytes (" + renderInstr(*in) + ")" + why);
            continue;
        }
        // Its register operands: bit lanes, or one value for every lane.
        for (VReg u : {f.a == IntLaneForm::Src::Rs1 ? in->rs1 : NO_REG, f.b == IntLaneForm::Src::Rs2 ? in->rs2 : NO_REG})
            if (u != NO_REG && !p.bitLanes.count(u) && !regInvariant(u, L, defBlk, defIns, fn))
                declines.push_back("bit lanes combined with a value the loop computes in a GPR (" + renderInstr(*in) +
                                   ")");
        p.bitLanes.insert(d);
    }
}

void PlanRun::checkSentinelNarrow() {
    // A sentinel loop's narrow indices (VecPlan::narrow) have no trip to check against. Its
    // wrap check keeps the IV VF - 1 inside its width, so the IV plus a constant within that
    // margin -- at the IV's signedness and its width or wider -- stays inside its own.
    if (p.early.sentinel && shapeOk && p.iv.ivPhiResult != NO_REG) {
        const Scev* ivS = sev.getSCEV(p.iv.ivPhiResult);
        for (const VecPlan::NarrowIndex& nx : p.narrow) {
            const bool sameStep = ScalarEvolution::isAddRec(ivS) && ScalarEvolution::isConstant(ivS->step) &&
                                  ivS->step->constVal == nx.step;
            const Scev* ivStart = ScalarEvolution::isAddRec(ivS) ? ivS->operands[0] : nullptr;
            // nx.start - ivStart, when it is a constant.
            bool constDiff = false;
            int64_t c = 0;
            if (ivStart && ScalarEvolution::isConstant(nx.start) && ScalarEvolution::isConstant(ivStart)) {
                constDiff = true;
                c = nx.start->constVal - ivStart->constVal;
            } else if (ivStart && sev.rangeBaseOf(nx.start) == sev.rangeBaseOf(ivStart)) {
                constDiff = true;
                c = ScalarEvolution::constOffsetOf(nx.start) - ScalarEvolution::constOffsetOf(ivStart);
            } else if (const Scev* d = ivStart ? sev.getMinus(nx.start, ivStart) : nullptr;
                       d && ScalarEvolution::isConstant(d)) {
                // Two starts that are another loop's recurrences a constant apart: the loop
                // entered where a scalar copy of it stopped (ScalarFirst).
                constDiff = true;
                c = d->constVal;
            }
            const bool wide = nx.width >= p.early.wrapWidth && nx.sgn == p.early.wrapSigned;
            if (!sameStep || !constDiff || p.early.wrapWidth == 0 || !wide || std::llabs(c) > p.vf - 1)
                declines.push_back("a narrow index of the sentinel loop that is not its IV plus a small "
                                   "constant (v" + std::to_string(static_cast<int>(nx.value.num())) + ")");
        }
    }

}

void PlanRun::planGroupedAndDescending() {
    // An IV of step VF over full interleave groups is a hand-unrolled body -- one
    // original iteration a vector. Every strided access must be a group member and the
    // lanes isomorphic; any other step stays a decline. At a 512-bit target a step of twice the
    // 256-bit VF is a group of 64 bytes: a zmm a group (chooseVectorWidth keeps it there or
    // declines it).
    if (shapeOk && ivStep > 1) {
        // planLanes reads the lane count from p.vf; undone below unless the body is grouped.
        const bool zmmStep = targetIsa().vectorBits >= 512 && ivStep == 2 * p.vf;
        const int vf256 = p.vf;
        if (zmmStep) {
            p.vf = static_cast<int>(ivStep);
            p.vecBytes = static_cast<uint8_t>(kMaxVecBytes);
        }
        if (ivStep != p.vf) {
            declines.push_back("IV step " + std::to_string(ivStep) + " is not the VF " +
                               std::to_string(p.vf) + " (a hand-unrolled body widens one group a vector)");
        } else {
            bool allGrouped = true;
            for (const VecAccess& a : accesses)
                if (a.affine && a.step != 0 && !accessLane.count(a.in)) {
                    declines.push_back("an access outside a full interleave group (" +
                                       renderInstr(*a.in) + ")");
                    allGrouped = false;
                }
            if (allGrouped && !accessLane.empty() &&
                planLanes(p, fn, defBlk, defIns, accessLane, accessGroup, declines)) {
                p.grouped = true;
                notes.push_back("hand-unrolled: a body of " + std::to_string(ivStep) +
                                " lanes, " + std::to_string(p.dropped.size()) +
                                " lane op(s) covered by lane 0");
            }
        }
        if (zmmStep && !p.grouped) {
            p.vf = vf256;
            p.vecBytes = static_cast<uint8_t>(kLoopVecBytes);
        }
    }

    // A descending loop takes maps, sums and lane data only: its windows run downward, which
    // the early-exit, group, induction and invariant-address machinery do not model.
    if (p.descending) {
        if (p.early.cmp) declines.push_back("a descending find-first loop");
        if (!p.inductions.empty()) declines.push_back("a second induction in a descending loop");
        if (!points.empty()) declines.push_back("an invariant-address access in a descending loop");
    }

}

void PlanRun::planInvariantPoints() {
    // The addresses the loop does not move. Loads only: an invariant load, loaded once in VP
    // and broadcast (widenLoop clones what is invariant through its operands there). One load
    // and one store: a sum kept in memory, under fp-reassociate. Either is safe only when no
    // other access of the loop meets the address: a runtime check against each stream (every
    // one for a sum, which writes; the stores for a load), and against each other point.
    struct Point { const Scev* addr; int bytes; bool writes; const Instruction* in; };
    std::vector<Point> pts;
    for (const VecAccess& a0 : points) {
        if (std::any_of(pts.begin(), pts.end(), [&](const Point& q) { return q.addr == a0.addr; }))
            continue;
        std::vector<const VecAccess*> lds, sts;
        for (const VecAccess& a : points)
            if (a.addr == a0.addr) (a.store ? sts : lds).push_back(&a);
        const int bytes = elemBytes(a0.elem, *a0.in);
        const std::string what = renderInstr(*a0.in);
        if (sts.empty()) {
            for (const VecAccess* l : lds) {
                if (!kLoopVecHoistLoads)
                    declines.push_back("an invariant load in the body (" + renderInstr(*l->in) +
                                       "; loop-vectorize-hoist-loads off)");
                else if ((l->elem == VecElem::F64) != p.f64 && !(p.pairF64 && l->elem == VecElem::F64))
                    declines.push_back("an invariant load of the other element type (" + renderInstr(*l->in) + ")");
                else if (!addressInvariant(*l->in, L, defBlk, defIns, fn))
                    declines.push_back("an invariant load whose address the loop computes (" + renderInstr(*l->in) + ")");
                else
                    p.hoisted.push_back(l->in);
            }
            pts.push_back({a0.addr, bytes, false, lds.front()->in});
            continue;
        }
        // A carried sum's write-back (`tmp[i] = s` every iteration): VM stores the total.
        if (lds.empty() && sts.size() == 1) {
            auto red = std::find_if(p.reductions.begin(), p.reductions.end(),
                                    [&](const PlanReduction& r) { return r.store == sts[0]->in; });
            if (red != p.reductions.end()) {
                if (!addressInvariant(*sts[0]->in, L, defBlk, defIns, fn))
                    declines.push_back("a sum written back where the loop computes the address (" + what + ")");
                pts.push_back({a0.addr, bytes, true, sts[0]->in});
                continue;
            }
        }
        if (sts.size() == 1 && lds.size() == 1) {
            if (!kFpReassociate) {
                declines.push_back("a sum kept in memory (" + what + "; fp-reassociate)");
                continue;
            }
            PlanReduction r;
            std::string why;
            if (!planMemorySum(fn, L, defBlk, defIns, *lds[0]->in, *sts[0]->in, r, why)) {
                declines.push_back("a sum kept in memory that is not reassociable: " + why);
                continue;
            }
            p.reductions.push_back(r);
            pts.push_back({a0.addr, bytes, true, sts[0]->in});
            continue;
        }
        declines.push_back("a store to an invariant address (" + what + ")");
    }
    // A carried sum stored where the loop MOVES (a running `out[i] = s`) is a value of every
    // iteration the vector loop never forms.
    for (const PlanReduction& r : p.reductions)
        if (r.phi && r.store && std::none_of(pts.begin(), pts.end(), [&](const Point& q) { return q.in == r.store; }))
            declines.push_back("the partial sum is read in the loop (stored where the loop moves: " +
                               renderInstr(*r.store) + ")");
    for (const Point& q : pts) {
        if (p.grouped) declines.push_back("an invariant-address access in a hand-unrolled body");
        for (const VecAccess& s : accesses) {
            if (!s.affine || s.step == 0 || (!q.writes && !s.store)) continue;
            if (separated(*q.in, *s.in)) continue;
            const bool have = std::any_of(p.pointChecks.begin(), p.pointChecks.end(), [&](const VecPlan::PointCheck& c) {
                return c.point == q.addr && c.start == s.start && c.step == s.step;
            });
            if (!have) p.pointChecks.push_back({q.addr, q.bytes, s.start, s.step, 0});
        }
    }
    for (size_t i = 0; i < pts.size(); ++i)
        for (size_t j = i + 1; j < pts.size(); ++j) {
            if (!pts[i].writes && !pts[j].writes) continue;
            if (separated(*pts[i].in, *pts[j].in)) continue;
            p.checks.push_back({pts[i].addr, pts[j].addr, {{0, std::max(pts[i].bytes, pts[j].bytes), 0}}, 0});
        }

}

void PlanRun::checkReductionTypes() {
    for (const PlanReduction& r : p.reductions) {
        if (r.filter) continue;   // a count, no lane's (checkFilter)
        const bool same = r.count || (r.isInt ? (p.intLanes && (r.bytes == p.intBytes || r.widenExt))
                                              : (!p.intLanes && r.f64 == p.f64));
        if (!same) declines.push_back("a sum of the other element type (" + renderInstr(*r.update) + ")");
        if (p.grouped) declines.push_back("a sum in a hand-unrolled body (a hand-unrolled body widens maps only)");
    }
    if (!kLoopVecOrderedLoadSums && orderedSumsOfLoadsOnly(fn, p))
        declines.push_back("in-order FP sums of values as loaded (the lanes compute nothing; the add chain bounds it)");
    if (!p.reductions.empty()) {
        const auto ordered = std::count_if(p.reductions.begin(), p.reductions.end(),
                                           [](const PlanReduction& r) { return r.ordered && !r.count; });
        notes.push_back(std::to_string(p.reductions.size()) + " sum(s), " +
                        (ordered ? std::to_string(ordered) + " in order (a scalar, the lanes added one by one)"
                                 : std::string("one partial sum a lane")));
    }

}

void PlanRun::growLaneData() {
    // Integer lane data: forward from the integer data loads and the sums. Every op that
    // reads it must be one the vector loop has a lane form of; integer code reached only
    // from the IV stays lane-0 address arithmetic.
    for (const VecAccess& a : accesses)
        if (!a.store && a.elem == VecElem::Int && a.affine && a.step != 0 && !p.gatherIdx.count(a.in))
            p.intData.insert(a.in->rd);
    for (const VecPlan::Gather& g : p.gathers)   // its offsets may be the gather's own
        if (g.elem == VecElem::Int) p.intData.insert(g.load->rd);
    for (const PlanReduction& r : p.reductions) {
        if (r.counted()) continue;
        p.intData.insert(r.acc);
        p.intData.insert(r.next);
    }
    // What the lane data reads that the IV alone computes (`s += i64(i) * i64(i)`,
    // `c[i] = i * i`): an operand of a lane-data reader or an integer store's value,
    // defined in the loop by a plain op whose every operand is a lane operand, is lane
    // data too. (The IV's step and the address arithmetic are affine: lane operands
    // already, they stay lane-0 arithmetic.)
    FlatSet<const Instruction*> inBody(p.body.begin(), p.body.end());
    auto computedFromLanes = [&](VReg r) {
        if (r == NO_REG || laneOperand(r)) return false;
        const Instruction* d = defInstrOf(defIns, r);
        if (!d || !inBody.count(d) || d->op == OpRegistry::PHI || isMemLoad(d->op) || isMemStore(d->op) ||
            InstrAccess::flagUses(*d, fn) != 0)
            return false;
        VRegList uses;
        InstrAccess::getUses(*d, uses);
        return !uses.empty() && std::all_of(uses.begin(), uses.end(), [&](VReg u) { return laneOperand(u); });
    };
    for (bool grew = true; grew; ) {
        grew = false;
        bool laneFlags = false;
        for (const Instruction* inp : p.body) {
            if (p.countConds.count(inp)) continue;   // a scalar, the lanes it holds in
            const VReg d = InstrAccess::getDef(*inp);
            const bool lane = readsLaneData(*inp) || (laneFlags && InstrAccess::flagUses(*inp, fn) != 0);
            if (InstrAccess::flagDefs(*inp, fn) != 0) laneFlags = lane;
            if (lane || inp->op == Op::MOV_MR) {
                VRegList uses;
                if (lane) InstrAccess::getUses(*inp, uses);
                else uses.push_back(inp->rs1);
                const bool access = isMemLoad(inp->op) || isMemStore(inp->op);
                for (VReg u : uses)
                    if (!(access && (u == memBaseReg(*inp) || u == memIndexReg(*inp))) && computedFromLanes(u)) {
                        p.intData.insert(u);
                        fromLanes.insert(defInstrOf(defIns, u));
                        grew = true;
                    }
            }
            if (d == NO_REG || p.intData.count(d) || isMemStore(inp->op) || !lane) continue;
            p.intData.insert(d);
            grew = true;
        }
        // A merge of lane data is lane data (the body holds no phis): `b[i] = a[i] > 0 ? c[i] + 1 :
        // d[i] * 2` once its two stores sink into one of the merged value (planBranches' blend).
        static const bool intMerge = kLoopVecIntMerge.asBool();
        if (intMerge)
            for (const VecPlan::Blend& bl : p.pred.blends) {
                const VReg d = bl.phi->rd;
                if (p.intData.count(d) || !readsLaneData(*bl.phi)) continue;
                p.intData.insert(d);
                grew = true;
            }
    }
}

void PlanRun::checkLaneReaders() {
    auto laneSources = [&](const Instruction& in, const IntLaneForm& f) {
        for (IntLaneForm::Src s : {f.a, f.b})
            if ((s == IntLaneForm::Src::Rs1 && !laneOperand(in.rs1)) ||
                (s == IntLaneForm::Src::Rs2 && !laneOperand(in.rs2)))
                return false;
        return true;
    };
    // A gather, its address ops and the index ops it owns: one gather, the rest dropped.
    FlatSet<const Instruction*> gatherOps(p.gatherIdx.begin(), p.gatherIdx.end());
    for (const VecPlan::Gather& g : p.gathers) {
        gatherOps.insert(g.load);
        gatherOps.insert(g.addr.begin(), g.addr.end());
    }
    const Instruction* flagSrc = nullptr;   // the last flag writer, when it reads lane data
    for (const Instruction* inp : p.body) {
        if (gatherOps.count(inp)) {
            if (InstrAccess::flagDefs(*inp, fn) != 0) flagSrc = nullptr;   // flags no lane has
            continue;
        }
        const Instruction& in = *inp;
        const bool readsFlags = InstrAccess::flagUses(in, fn) != 0;
        // (Lane data the IV alone computes reads none, but is widened all the same.)
        const auto cond = p.countConds.find(inp);
        const bool counts = cond != p.countConds.end();
        const bool readsData = counts || readsLaneData(in) || (readsFlags && flagSrc) || fromLanes.count(inp);
        const bool writesFlags = InstrAccess::flagDefs(in, fn) != 0;
        const Instruction* src = flagSrc;
        if (writesFlags) flagSrc = readsLaneData(in) ? &in : nullptr;
        if (!readsData) continue;
        if (widenSumOf(p, inp) >= 0) continue;   // a widening sum's extension or update
        if (readsFlags) {
            // A truth is its condition's lanes, 1 or 0 (truthLanes); a counted one their number.
            const Op truth = counts ? cond->second : setccAsCmovcc(in.op);
            const bool select = truth == OpRegistry::NOP;
            LaneCond c;
            if (!src)
                declines.push_back("a select of lane data on flags the loop moves (" + renderInstr(in) + ")");
            else if (!laneFlagSource(*src, p.intBytes) ||
                     !laneCondOf(select ? in.op : truth, laneFlagsOf(src->op), c))
                declines.push_back("a flag reader with no integer lane form (" + renderInstr(in) + " after " +
                                   renderInstr(*src) + ")");
            else if (select && (!laneOperand(in.rs1) || !laneOperand(in.rs2)))
                declines.push_back("a select of a value the loop moves (" + renderInstr(in) + ")");
            // Narrow arithmetic's flags are the lane's only at the lane's width.
            else if (p.narrowLanes() && laneFlagsOf(src->op) != LaneFlags::Cmp && src->size != p.intBytes)
                declines.push_back("a select on the flags of " + narrowName(p.intBytes) + " arithmetic wider than the " +
                                   narrowName(p.intBytes) + " (" + renderInstr(in) + " after " + renderInstr(*src) + ")");
            continue;
        }
        // A LEA computes, not addresses: `base + index * scale + disp` lane for lane
        // (x * 3 is `lea [x + x*2]`), at any width the lanes' fits in; not bytes' (no byte shift
        // scales the index).
        if (in.op == Op::LEA_R) {
            if (p.intBytes == 1) {
                declines.push_back("byte lane data read by an op with no byte lane form (" + renderInstr(in) + ")");
                continue;
            }
            const MemOperand mo = memOperand(in);
            const RegAddr* ra = std::get_if<RegAddr>(&mo);
            if (ra && (in.size == 0 || in.size >= p.intBytes) && (ra->base == NO_REG || laneOperand(ra->base)) &&
                (ra->index == NO_REG || laneOperand(ra->index)))
                continue;
            declines.push_back("a LEA of lane data with no integer lane form (" + renderInstr(in) + ")");
            continue;
        }
        const VReg base = memBaseReg(in), index = memIndexReg(in);
        if (p.intData.count(base) || p.intData.count(index)) {
            declines.push_back("a loaded value used as an address (gather: " + renderInstr(in) + ")");
            continue;
        }
        if (isMemStore(in.op)) {
            if (in.op != Op::MOV_MR || in.size != p.intBytes || !p.intData.count(in.rs1))
                declines.push_back("an integer store with no lane form (" + renderInstr(in) + ")");
            continue;
        }
        if (in.op == Op::MOV_RR || in.op == Op::COPY || isIdentityExtension(p, in, defIns)) continue;
        IntLaneForm f;
        if (p.narrowLanes()) {
            const std::string name = narrowName(p.intBytes);
            // A test's flags are the lane's only at its width (as any arithmetic's, above).
            const bool test = in.op == Op::TEST_RR || in.op == Op::TEST_RI;
            if (in.size >= p.intBytes && intLaneFormOf(in, p.intBytes, f) && laneSources(in, f) &&
                !(test && in.size != p.intBytes)) {
                if (f.packed == OpRegistry::NOP) planNarrowCompare(p, in, L, defBlk, defIns, declines);
                else if (f.shift && !f.rot && narrowShiftOf(in, p.intBytes, defIns) == OpRegistry::NOP)
                    declines.push_back("a right shift of a " + name + " with no extension (" + renderInstr(in) + ")");
                continue;
            }
            declines.push_back(name + " lane data read by an op with no " + name + " lane form (" + renderInstr(in) + ")");
            continue;
        }
        if (intLaneFormOf(in, p.intBytes, f) && in.size == p.intBytes && laneSources(in, f)) continue;
        // A 32-bit byte swap: `vpshufb` reversing each dword's bytes.
        if (in.op == Op::BSWAP_R && in.size == 4 && p.intBytes == 4) continue;
        // An i64 multiply: AVX2 has none, but `vpmuludq` multiplies 32-bit halves -- one
        // for two 32-bit lane values extended the same way, three otherwise (VPMULQ_RR).
        if (in.size == 8 && p.intBytes == 8 && laneOperand(in.rs1) &&
            ((in.op == Op::IMUL_RR && laneOperand(in.rs2)) || in.op == Op::IMUL_RI))
            continue;
        // i32 lanes: an 8-byte multiply by a constant whose high half a shift takes, the
        // pair mulhi (VecPlan::mulHi); the shift is admitted with it.
        if (VecPlan::MulHi mh; p.intBytes == 4 && mulHiOf(in, p.body, defIns, mh) && p.intData.count(mh.lane)) {
            p.mulHi[inp] = mh;
            continue;
        }
        if (p.intBytes == 4 && std::any_of(p.mulHi.begin(), p.mulHi.end(),
                                           [&](const auto& e) { return e.second.shift == inp; }))
            continue;
        declines.push_back("integer lane data read by an op with no integer lane form (" + renderInstr(in) + "; size " +
                           std::to_string(in.size) + " in lanes of " + std::to_string(p.intBytes) + ", rs1 " +
                           (laneOperand(in.rs1) ? "a lane operand" : "not") + ", rs2 " +
                           (in.rs2 == NO_REG ? "none" : laneOperand(in.rs2) ? "a lane operand" : "not") + ")");
    }
}

void PlanRun::checkLaneStores() {
    // A store of a value that is not lane data: a constant or an invariant, broadcast;
    // anything the loop moves (the IV) is not one value per lane.
    for (const VecAccess& a : accesses) {
        if (!a.store || a.elem != VecElem::Int || p.intData.count(a.in->rs1)) continue;
        if (a.in->size != p.intBytes)
            declines.push_back("an integer store of another width (" + renderInstr(*a.in) + ")");
        else if (a.in->op != Op::MOV_MI && !regInvariant(a.in->rs1, L, defBlk, defIns, fn) && !ivLane(a.in->rs1))
            declines.push_back("an integer store of a value the loop moves (" + renderInstr(*a.in) + ")");
    }
}

// Whether gather `g` can fault for no lane, whatever its lanes hold: its base a global's
// address and its index a value masked to [0, m] (`and x, m`), so every address it can form,
// base + [0, m] * scale + disp and the element's bytes, lies inside that one global. A
// gather under an arm's condition runs in every lane, the lanes the scalar loop would not
// read too, so it needs this.
// The global gather `g` reads, when its base is that global's address and its index a value
// masked to [0, mask] (`and x, mask`); `lo` the module-local offset of its element 0.
const GlobalVariable* PlanRun::gatherTable(const VecPlan::Gather& g, int64_t& lo, int64_t& mask) {
    if (!cfg.context) return nullptr;
    // Through copies, and for the index through extensions too: `i64(x & 7)` widens after its
    // mask. A zero extension keeps [0, mask]; a sign extension only a mask below the AND's sign
    // bit, checked below.
    bool signExtended = false;
    static const bool indexExt = kLoopVecIndexExt.asBool();
    auto defThrough = [&](VReg v, bool extensions) {
        extensions = extensions && indexExt;
        const Instruction* d = defInstrOf(defIns, v);
        for (int hops = 0; d && hops < 8; ++hops) {
            const bool copy = d->op == Op::COPY || d->op == Op::MOV_RR;
            const bool ext = extensions && d->op == Op::MOVX_RR;
            if (!copy && !ext) break;
            if (ext && d->hasFlag(FLAG_SIGNED)) signExtended = true;
            d = defInstrOf(defIns, d->rs1);
        }
        return d;
    };
    const Instruction* base = defThrough(g.base, false);
    const Instruction* index = defThrough(g.index, true);
    if (!base || base->op != OpRegistry::GLOBAL_ADDR || !index) return nullptr;
    // The index's bound: an `and` mask, or a truncation of a float clamped into [0, bound]
    // (clampedTruncBound) -- a table bucket from a value, `int(r8 < 7 ? r8 : 7)`. A 32-bit
    // truncation's [0, bound] survives either extension.
    static const bool clampIndex = kLoopVecClampIndex.asBool();
    int64_t bound = -1;
    if (index->op == Op::AND_RI && index->imm >= 0) {
        const int andBits = 8 * (index->size ? index->size : 8);
        if (signExtended && andBits < 64 && (index->imm >> (andBits - 1)) != 0) return nullptr;
        bound = index->imm;
    } else if (!(clampIndex && clampedTruncBound(*index, bound))) {
        if (kTraceLoopVec) {
            const Instruction* src = index->rs1 != NO_REG ? defInstrOf(defIns, index->rs1) : nullptr;
            std::fprintf(stderr, "[LoopVec]     table index unbounded: %s <- %s\n", renderInstr(*index).c_str(),
                         src ? renderInstr(*src).c_str() : "-");
        }
        return nullptr;
    }
    const OpndGlobal& at = operandAs<OpndGlobal>(*base, "a global address");
    lo = int64_t(at.offset) + g.disp;
    mask = bound;
    return globalAt(*cfg.context, at.module, lo);
}

// Whether the float `v` is >= 0 or a NaN, from its definition: a non-negative constant, a
// sign-clearing `and` (|x|), a sum, product, quotient, min, max or square root of such values, a
// blend or phi of them, through copies. No such op makes a negative from non-negative inputs;
// 0 * inf and 0 / 0 make a NaN.
bool PlanRun::nonNegOrNan(VReg v, int depth) {
    if (v == NO_REG || depth > 12) return false;
    int64_t bits = 0;
    if (constantBits(v, defIns, false, bits)) return (bits & 0x80000000) == 0;
    const Instruction* d = defInstrOf(defIns, v);
    if (!d) return false;
    auto both = [&](VReg a, VReg b) { return nonNegOrNan(a, depth + 1) && nonNegOrNan(b, depth + 1); };
    if (d->op == OpRegistry::PHI) {
        for (VReg a : d->callArgs)
            if (!nonNegOrNan(a, depth + 1)) return false;
        return !d->callArgs.empty();
    }
    switch (d->op) {
        case Op::COPY: case Op::MOVSS_RR: case Op::MOVAPS_RR: case Op::MOVAPD_RR:
            return nonNegOrNan(d->rs1, depth + 1);
        case Op::ANDPS_RR: case Op::VANDPS_RR: case Op::ANDPD_RR: case Op::VANDPD_RR: {   // |x| of a float is an andpd too
            int64_t m = 0;
            return (constantBits(d->rs1, defIns, false, m) && (m & 0x80000000) == 0) ||
                   (constantBits(d->rs2, defIns, false, m) && (m & 0x80000000) == 0) || both(d->rs1, d->rs2);
        }
        case Op::ADDSS_RR: case Op::VADDSS_RRR: case Op::MULSS_RR: case Op::VMULSS_RRR:
        case Op::DIVSS_RR: case Op::VDIVSS_RRR: case Op::MINSS_RR: case Op::VMINSS_RRR:
        case Op::MAXSS_RR: case Op::VMAXSS_RRR:
            return both(d->rs1, d->rs2);
        case Op::ADDSS_RM: case Op::MULSS_RM: case Op::DIVSS_RM:
        case Op::VADDSS_RC: case Op::VMULSS_RC: case Op::VDIVSS_RC:
            return (d->imm & 0x80000000) == 0 && nonNegOrNan(d->rs1, depth + 1);
        case Op::SQRTSS_RR:
            return nonNegOrNan(d->rs1, depth + 1);
        case Op::VSQRTSS_RR:
            return nonNegOrNan(d->rs2, depth + 1);
        case Op::VBLENDVPS_RR:
            return both(d->rs1, d->rs2);
        default:
            return false;
    }
}

// Whether `trunc` -- a truncation of a float, to 32 or 64 bits -- is in [0, bound]: its operand
// `min(x, C)` with C a constant in [0, 2^31) as the min's SECOND source (x86's min returns it
// when either is a NaN, so a NaN x gives C) and x >= 0 or a NaN. `bound` is floor(C).
bool PlanRun::clampedTruncBound(const Instruction& trunc, int64_t& bound) {
    if (trunc.op != Op::CVTTSS2SI_R32_RR && trunc.op != Op::VCVTTSS2SI_R32_RR && trunc.op != Op::CVTTSS2SI_RR &&
        trunc.op != Op::VCVTTSS2SI_RR)
        return false;
    const Instruction* m = defInstrOf(defIns, trunc.rs1);
    for (int hops = 0; m && hops < 4 && (m->op == Op::COPY || m->op == Op::MOVSS_RR); ++hops)
        m = defInstrOf(defIns, m->rs1);
    if (!m || (m->op != Op::MINSS_RR && m->op != Op::VMINSS_RRR)) return false;
    int64_t bits = 0;
    if (!constantBits(m->rs2, defIns, false, bits)) {
        if (kTraceLoopVec) std::fprintf(stderr, "[LoopVec]     clamp: the min's second source is no constant\n");
        return false;
    }
    float c = 0.0f;
    const uint32_t b32 = static_cast<uint32_t>(bits);
    std::memcpy(&c, &b32, 4);
    if (!(c >= 0.0f && c < 2147483648.0f)) return false;
    if (!nonNegOrNan(m->rs1, 0)) {
        if (kTraceLoopVec) {
            const Instruction* x = defInstrOf(defIns, m->rs1);
            std::fprintf(stderr, "[LoopVec]     clamp: not shown >= 0: %s\n", x ? renderInstr(*x).c_str() : "-");
        }
        return false;
    }
    bound = static_cast<int64_t>(c);
    return true;
}

// A constant upper bound on the integer `v`, read off its definitions: a constant, a copy, an add,
// an arithmetic shift right (monotone), `x >> 63` of an unsigned shift (0 or 1), and `min(x, C)`
// -- a cmov on `cmp x, C` taking C when x >= C, or x when x < C (rd = cc ? rs2 : rs1), or the
// same as branches: a phi, each input bounded along its edge (edgeUpperBound). What a
// strip-mined loop's trip is capped by: `min(n - base, CHUNK)`, halved for pairs.
bool PlanRun::intUpperBound(VReg v, int depth, int64_t& ub) {
    constexpr int64_t kLimit = int64_t(1) << 40;   // far from overflow in the adds below
    const Instruction* d = defInstrOf(defIns, v);
    // Where the walk stops, under trace-loopvec: the definition no rule below takes.
    auto stop = [&](const char* why) {
        if (kTraceLoopVec)
            std::fprintf(stderr, "[LoopVec]     bound cap: %s at %s\n", why, d ? renderInstr(*d).c_str() : "no def");
        return false;
    };
    if (depth > 8) return stop("past eight definitions");
    int64_t c = 0;
    if (constantBits(v, defIns, true, c)) {
        ub = c;
        return c < kLimit ? true : stop("a constant past 2^40");
    }
    if (!d) return stop("no definition");
    int64_t a = 0, b = 0;
    switch (d->op) {
        case Op::COPY:
            return intUpperBound(d->rs1, depth + 1, ub);
        case Op::MOV_RR:
            if (d->size != 8) return stop("a narrow move");
            return intUpperBound(d->rs1, depth + 1, ub);
        case Op::ADD_RR:
            if (!intUpperBound(d->rs1, depth + 1, a) || !intUpperBound(d->rs2, depth + 1, b)) return false;
            ub = a + b;
            return ub < kLimit;
        case Op::ADD_RI:
            if (!intUpperBound(d->rs1, depth + 1, a) || d->imm >= kLimit) return false;
            ub = a + d->imm;
            return ub < kLimit;
        case Op::SAR_RI:
            if (d->size != 8) return stop("a narrow shift");
            if (!intUpperBound(d->rs1, depth + 1, a)) return false;
            ub = a >> (d->imm & 63);
            return true;
        case Op::SHR_RI:
            if (d->size != 8 || d->imm != 63) return stop("a logical shift other than 63");
            ub = 1;
            return true;
        default:
            break;
    }
    if (d->op == OpRegistry::PHI) {
        auto pb = defBlk.find(v);
        if (pb == defBlk.end()) return stop("a phi with no block");
        CFGBlock* B = pb->second;
        if (d->callArgs.size() != B->predecessors.size()) return stop("a phi out of step with its block");
        int64_t best = INT64_MIN;
        for (size_t i = 0; i < d->callArgs.size(); ++i) {
            if (!edgeUpperBound(d->callArgs[i], B->predecessors[i], B, depth + 1, a)) return false;
            best = std::max(best, a);
        }
        ub = best;
        return true;
    }
    if (!isCmovccRR(d->op) || d->size != 8) return stop("no rule");
    // The compare the cmov reads: the last flag write before it in its block.
    auto blk = defBlk.find(v);
    if (blk == defBlk.end()) return stop("a cmov with no block");
    const InstrVec& ins = blk->second->irBlock->instructions;
    const Instruction* cmp = nullptr;
    for (const Instruction& in : ins) {
        if (&in == d) break;
        if (InstrAccess::flagDefs(in, fn) != 0) cmp = &in;
    }
    if (!cmp || cmp->size != 8) return stop("a cmov on no 8-byte compare");
    // The compared value and the cmov's own operand may be copies of one value.
    auto origin = [&](VReg r) { return ssaCopyOrigin(fn, r, defIns); };
    VReg x = origin(cmp->rs1);
    if (cmp->op == Op::CMP_RI) c = cmp->imm;
    else if (cmp->op != Op::CMP_RR || !constantBits(cmp->rs2, defIns, true, c)) return stop("a cmov on no compare with a constant");
    int64_t cr = 0;
    const bool takesC = (d->op == Op::CMOVGE_RR || d->op == Op::CMOVG_RR) && origin(d->rs1) == x &&
                        constantBits(d->rs2, defIns, true, cr) && cr == c;
    const bool keepsC = (d->op == Op::CMOVL_RR || d->op == Op::CMOVLE_RR) && origin(d->rs2) == x &&
                        constantBits(d->rs1, defIns, true, cr) && cr == c;
    if (!takesC && !keepsC) {
        if (kTraceLoopVec)
            std::fprintf(stderr, "[LoopVec]     bound cap: cmov rd v%d rs1 v%d rs2 v%d, compare %s (x v%d, C %lld)\n",
                         static_cast<int>(d->rd.num()), static_cast<int>(d->rs1.num()), static_cast<int>(d->rs2.num()),
                         renderInstr(*cmp).c_str(), static_cast<int>(x.num()), static_cast<long long>(c));
        return stop("a cmov that is not min(x, C) of its compare");
    }
    ub = c;
    return c < kLimit;
}

// A bound on `v` as it flows from `from` into `to`: a branch above the edge proving `cmp v, C`
// signed below C (or at most C) on the side the path takes. The walk goes up through blocks of
// one predecessor, so the path back is the only one and a branch found holds on the edge;
// a branch on anything else is passed (a loop's entry guard duplicated into an arm). Else
// `v`'s own bound (intUpperBound).
bool PlanRun::edgeUpperBound(VReg v, CFGBlock* from, CFGBlock* to, int depth, int64_t& ub) {
    const VReg x = ssaCopyOrigin(fn, v, defIns);
    CFGBlock* cur = from;
    CFGBlock* next = to;
    for (int hops = 0; cur && hops < 6; ++hops) {
        const Instruction *cmp = nullptr, *jcc = nullptr, *jmp = nullptr;
        if (cur->successors.size() == 2 && blockBranch(cfg, cur, cmp, jcc, jmp)) {
            int64_t c = 0;
            const bool withConst = cmp->size == 8 && (cmp->op == Op::CMP_RI ? (c = cmp->imm, true)
                                                     : cmp->op == Op::CMP_RR && constantBits(cmp->rs2, defIns, true, c));
            if (withConst && ssaCopyOrigin(fn, cmp->rs1, defIns) == x && c < (int64_t(1) << 40)) {
                const bool taken = jcc->targetBlock() == next->irBlock;
                const Op j = taken ? jcc->op : invertJccOp(jcc->op);   // what holds on this edge
                if (j == Op::X86_JL) { ub = c - 1; return true; }
                if (j == Op::X86_JLE) { ub = c; return true; }
                if (kTraceLoopVec)
                    std::fprintf(stderr, "[LoopVec]     bound cap: the edge's side of %s ; %s bounds v%d from below\n",
                                 renderInstr(*cmp).c_str(), renderInstr(*jcc).c_str(), static_cast<int>(x.num()));
                break;
            }
        }
        if (cur->predecessors.size() != 1) {
            if (kTraceLoopVec)
                std::fprintf(stderr, "[LoopVec]     bound cap: v%d's edge reaches a join (%zu in) before a branch on it\n",
                             static_cast<int>(x.num()), cur->predecessors.size());
            break;
        }
        next = cur;
        cur = cur->predecessors[0];
    }
    return intUpperBound(v, depth, ub);
}

bool PlanRun::gatherCannotFault(const VecPlan::Gather& g) {
    int64_t lo = 0, mask = 0;
    const GlobalVariable* gv = gatherTable(g, lo, mask);
    return gv && lo + mask * g.scale + g.load->size <= static_cast<int64_t>(gv->offset + gv->size);
}

// Whether `g` is a table permute (VecPlan::Gather::perm): 4-byte elements of a const global
// at an index below 8, the 32 bytes from element 0 inside the global -- one register's worth,
// read before the loop, which no store of the loop can change (a const global's bytes are
// reachable only through pointers to const).
bool PlanRun::tablePermutes(const VecPlan::Gather& g) {
    int64_t lo = 0, mask = 0;
    const GlobalVariable* gv = gatherTable(g, lo, mask);
    return gv && gv->isConst && g.scale == 4 && g.load->size == 4 && mask <= 7 &&
           lo + kYmmBytes <= static_cast<int64_t>(gv->offset + gv->size);
}

// Whether `g` reads only a const global (gatherCannotFault's bound), which no store can write.
bool PlanRun::readsConstTable(const VecPlan::Gather& g) {
    int64_t lo = 0, mask = 0;
    const GlobalVariable* gv = gatherTable(g, lo, mask);
    return gv && gv->isConst && gatherCannotFault(g);
}

void PlanRun::planGathers() {
    // A gather reads wherever its offsets point, so no store of the loop may be reordered
    // past one (v1: none in the loop), and each lane is one the scalar loop reads -- an arm's
    // gather masked by the arm's lanes (emitGather), no find-first window read ahead of the
    // trip.
    // An FP min / max's zero fallback reruns the scalar loop from the start, through VM's
    // edge to it: nothing else may carry state through the rerun, and the edge must exist.
    if (std::any_of(p.reductions.begin(), p.reductions.end(), [](const PlanReduction& r) { return r.zeroReruns; })) {
        if (std::any_of(p.reductions.begin(), p.reductions.end(), [](const PlanReduction& r) { return !r.fpMinMax; }))
            declines.push_back("an FP min / max beside another reduction (its zero fallback reruns the loop)");
        if (const Instruction* st = firstStoreOf(p))
            declines.push_back("an FP min / max in a loop that stores (its zero fallback reruns the loop): " +
                               renderInstr(*st));
    }
    if (std::any_of(p.reductions.begin(), p.reductions.end(), [](const PlanReduction& r) { return r.fpMinMax; })) {
        if (p.early.cmp) declines.push_back("an FP min / max in a find-first loop");
        if (p.grouped) declines.push_back("an FP min / max in a hand-unrolled body");
    }
    if (!p.gathers.empty()) {
        for (VecPlan::Gather& g : p.gathers) {
            if (g.computed && g.load->size == 4) {
                // A table read at dword bit lanes: a permute of one register's table, else a
                // gather by the dword lanes as offsets.
                if (p.intLanes || p.f64)
                    declines.push_back("a dword table read at a computed index outside an f32 loop (" +
                                       renderInstr(*g.load) + ")");
                else if (!p.bitLanes.count(g.index))
                    declines.push_back("a dword table read at a computed index that is not a bit lane (" +
                                       renderInstr(*g.load) + ")");
                else
                    g.perm = tablePermutes(g);
                continue;
            }
            if (g.computed && p.pairF64 && g.elem == VecElem::F64) {
                // A double pair's table read: two VGATHERDPDs, each by four of the dword lanes.
                if (!p.bitLanes.count(g.index))
                    declines.push_back("a double table read at a computed index that is not a bit lane (" +
                                       renderInstr(*g.load) + ")");
                continue;
            }
            if (g.computed) {
                // Its offsets are an f64 loop's qword lanes: bit lanes, at that width.
                if (p.intLanes || !p.f64)
                    declines.push_back("a gather at a computed index outside an f64 loop (" + renderInstr(*g.load) + ")");
                else if (!p.bitLanes.count(g.index))
                    declines.push_back("a gather at a computed index that is not a bit lane (" + renderInstr(*g.load) + ")");
                continue;
            }
            const bool fits = g.elem == VecElem::Int ? p.intLanes && p.intBytes == g.load->size
                            : !p.intLanes && (g.elem == VecElem::F64) == p.f64;
            if (!fits) declines.push_back("a gather of another element than the lanes' (" + renderInstr(*g.load) + ")");
            // Four qword lanes take four dword offsets, which only the gather's own load of
            // the index stream makes (the lane data would be the extended qwords).
            else if (g.load->size == 8 && g.idxOps.empty())
                declines.push_back("a qword gather through an index the loop also reads (" + renderInstr(*g.load) + ")");
        }
        // An FP sum kept in order adds the lanes one by one, so its chain bounds the loop
        // either way and the gather is overhead: measured +2% (f32 and f64, 4096 scattered
        // elements), against 0.32x / 0.49x with the sum reassociated.
        const bool fpGather = std::any_of(p.gathers.begin(), p.gathers.end(),
                                          [](const VecPlan::Gather& g) { return g.elem != VecElem::Int; });
        if (fpGather && std::any_of(p.reductions.begin(), p.reductions.end(),
                                    [](const PlanReduction& r) { return r.ordered && !r.counted(); }))
            declines.push_back("an FP gather feeding a sum kept in order (the add chain bounds it)");
        // A loop that stores: every store a stream, each one the type system does not separate
        // from a gather checked against the bytes that gather can read (VecPlan::GatherScan).
        std::vector<const Instruction*> stores;
        for (const Instruction* in : p.body)
            if (storesMemory(*in)) stores.push_back(in);
        for (size_t gi = 0; gi < p.gathers.size() && !stores.empty(); ++gi) {
            const VecPlan::Gather& g = p.gathers[gi];
            if (readsConstTable(g)) continue;   // no store writes a const global's bytes
            VecPlan::GatherScan s{gi, nullptr, {}};
            for (const Instruction* st : stores) {
                const VecAccess* sa = accessOf(st);
                if (!sa || !sa->affine || sa->step <= 0) {
                    declines.push_back("a gather in a loop that stores other than to a stream (" + renderInstr(*st) + ")");
                    continue;
                }
                if (!separated(*g.load, *st)) s.stores.push_back({sa->start, sa->step});
            }
            if (s.stores.empty()) continue;
            if (g.computed) {   // no index stream to scan for the bytes it reads
                declines.push_back("a gather at a computed index beside a store its type does not separate from it (" +
                                   renderInstr(*g.load) + ")");
                continue;
            }
            const VecAccess* ix = accessOf(g.idxLoad);
            const auto baseDef = defBlk.find(g.base);
            if (!ix || !ix->affine || ix->step != 4 || p.descending ||
                (baseDef != defBlk.end() && L->contains(baseDef->second))) {
                declines.push_back("a gather in a loop that stores, its offsets no ascending dword stream or its "
                                   "base computed in the loop (" + renderInstr(*g.load) + ")");
                continue;
            }
            s.idxStart = ix->start;
            p.gatherScans.push_back(std::move(s));
        }
        // A gather under an arm's condition that may read outside its global is masked by the
        // arm's lanes (emitGather): it reads what the scalar loop reads, so an index computed for
        // a lane that does not run (out of its table) faults nothing. One proven inside takes
        // every lane: the arm's mask would only make it wait for the arm's compare (exp/log/pow
        // f64 6-13% slower masked). Without the mask (the flag off) a gather that
        // may read outside is declined.
        static const bool maskedArmGathers = kLoopVecMaskedArmGathers.asBool();
        for (VecPlan::Gather& g : p.gathers) {
            if (!p.pred.predicated(g.load) || g.perm || gatherCannotFault(g)) continue;
            if (maskedArmGathers)
                g.armMasked = true;
            else
                declines.push_back("a gather under an arm's condition that may read outside its global (" +
                                   renderInstr(*g.load) + ")");
        }
        if (p.early.cmp) declines.push_back("a gather in a find-first loop");
        if (p.grouped) declines.push_back("a gather in a hand-unrolled body");
        // A bound the parent sets anew every entry (a CSR row's end) is a trip with nothing
        // to say it is long -- the unroller's call too. sparse_spmv's rows of 1 to 15 ran
        // +12.5% with the vector loop's entry test and remainder on every row. Not a STRIP-MINED
        // one, `min(rest, C)` with C several vector iterations: its trip is C on every entry
        // but the last (rng's normal fill, 128 pairs a chunk).
        const VReg boundReg = p.iv.boundIsConst || p.iv.boundResolvesToConst ? NO_REG : p.iv.boundReg;
        int64_t cap = 0;
        const bool stripMined = boundReg != NO_REG && intUpperBound(boundReg, 0, cap) && cap >= 8 * p.vf;
        if (shapeOk && !stripMined && perEntryTrip(L, boundReg, NO_REG) == PerEntryTrip::BoundVaries)
            declines.push_back("a gather in a loop whose bound its parent sets every entry (a CSR row)");
        else if (stripMined)
            notes.push_back("a strip-mined trip of at most " + std::to_string(cap) + ", not a CSR row's");
    }
}

void PlanRun::planFlatMaps() {
    // A flat map before the interleave groups' shuffles: on a copy, as a flat sum below.
    if (!mapCands.empty() && kLoopVecFlatMap) {
        std::string why;
        VecPlan trial = p;
        if (planFlatMap(trial, mapCands, mapDups, accesses, accessIndex, bodyPos, sev, L, defBlk, defIns, fn, why)) {
            p = std::move(trial);
            flatCands.clear();
            mapDeclines.clear();
            size_t classes = 0;
            for (size_t m = 0; m < p.mapRep.size(); ++m) classes += p.mapRep[m] == static_cast<int>(m);
            notes.push_back("a flat map over groups of " + std::to_string(p.mapG) + ": " + std::to_string(p.mapG) +
                            " vectors a group per vector iteration, " + std::to_string(classes) + " member class(es)");
        } else {
            notes.push_back("not a flat map: " + why);
        }
    }
    declines.insert(declines.end(), mapDeclines.begin(), mapDeclines.end());
    if (!flatCands.empty()) {
        std::string why;
        // On a copy: a failed attempt leaves state (its lane data) that a widened loop of
        // interleave groups must not inherit.
        VecPlan trial = p;
        if (planFlatGroups(trial, flatCands, fn, defIns, why)) {
            p = std::move(trial);
            notes.push_back("a flat sum over groups of " + std::to_string(p.flatU) + ": " +
                            std::to_string(p.flatU) + " vectors a group per vector iteration (" + why + ")");
        } else {
            for (const FlatGroup& g : flatCands) {
                if (g.asGroup) p.interleaves.push_back({false, g.byLane});
                else declines.push_back(g.decline + "; not a flat sum: " + why);
            }
        }
    }

}

void PlanRun::planInterleaves() {
    // Interleave groups: a load group is made at the first member the body reads, a store
    // group written at the last. Either moves an access past what lies between the members --
    // within one vector iteration, which is safe against another base (the overlap check
    // covers a vector iteration's whole span) and against the group's own base only where
    // the dependence test proves they never meet.
    if (!p.interleaves.empty()) {
        auto mayMeet = [&](const Instruction* x, const Instruction* member) {
            const VecAccess* ax = accessOf(x);
            const VecAccess* am = accessOf(member);
            if (!ax || !am || !ax->affine || !am->affine) return true;
            if (sev.rangeBaseOf(ax->start) != sev.rangeBaseOf(am->start)) return false;
            // One base and one step: x covers bytes [0, sx) of every step, the member [d, d + sm),
            // d its offset from x modulo the step -- disjoint ranges never meet in any pair of
            // iterations (a struct's fields: `p[i].a` against `p[j].b`).
            if (ax->step == am->step && ax->step > 0) {
                const int64_t s = ax->step;
                const int64_t d = ((ScalarEvolution::constOffsetOf(am->start) -
                                    ScalarEvolution::constOffsetOf(ax->start)) % s + s) % s;
                const int64_t sx = x->size ? x->size : 8, sm = member->size ? member->size : 8;
                if (d >= sx && d + sm <= s) return false;
            }
            return sev.testDependence(ax->addr, am->addr, L).kind != ScalarEvolution::ScevDepKind::Independent;
        };
        if (p.descending) declines.push_back("an interleave group in a descending loop");
        if (p.early.cmp || p.grouped)
            declines.push_back("an interleave group in a find-first loop or a hand-unrolled body");
        // A loop with branches: a group's vectors are full-width moves, made at a member's place,
        // so every member must be in a block every lane runs (Box-Muller's two stores, each after
        // its sin / cos arms).
        for (const VecPlan::Interleave& g : p.interleaves)
            for (const Instruction* m : g.lane)
                if (p.pred.predicated(m))
                    declines.push_back("an interleave group member in a block not every lane runs (" +
                                       renderInstr(*m) + ")");
        auto pos = [&](const Instruction* in) {
            auto it = bodyPos.find(in);
            return it == bodyPos.end() ? -1 : it->second;
        };
        size_t triples = 0;
        for (const VecPlan::Interleave& g : p.interleaves) {
            if (g.lane.size() == 3) ++triples;
            int lo = INT32_MAX, hi = -1;
            bool outside = false;
            for (const Instruction* m : g.lane) {
                const int at = pos(m);
                if (at < 0) outside = true;
                lo = std::min(lo, at);
                hi = std::max(hi, at);
            }
            if (outside) {
                declines.push_back("an interleave group member outside the body");
                continue;
            }
            for (int k = lo + 1; k < hi; ++k) {
                const Instruction* x = p.body[static_cast<size_t>(k)];
                if (!(g.store ? isMemLoad(x->op) : isMemStore(x->op))) continue;
                if (std::any_of(g.lane.begin(), g.lane.end(), [&](const Instruction* m) { return mayMeet(x, m); }))
                    declines.push_back("a memory access between an interleave group's members that may meet it (" +
                                       renderInstr(*x) + ")");
            }
        }
        // A pair's split leaves qwords in the order 0,2,1,3; a triple's lanes come out in element
        // order, so with one present every pair is put in element order too.
        for (const VecPlan::Interleave& g : p.interleaves)   // one vector of the members' element a lane
            if (g.lane.size() == 3 && p.vf * g.lane[0]->size != kYmmBytes)
                declines.push_back("a group of three " + std::to_string(g.lane[0]->size) + "-byte elements in a loop of " +
                                   std::to_string(p.vf) + " lanes");
        if (triples) p.interleaveInOrder = true;
        for (const VecAccess& a : accesses)
            if (a.affine && a.step != 0 && !interleaveOf(p, a.in)) p.interleaveInOrder = true;
        notes.push_back(std::to_string(p.interleaves.size()) + " interleave group(s), " + std::to_string(triples) +
                        " of three" + (p.interleaveInOrder ? ", put in element order" : ", left in the split's order"));
    }

}

void PlanRun::planEarlyExit() {
    // The find-first loop. The vector loop reads aligned windows ahead of the scalar
    // loop's reads (safe: an aligned 32-byte window lies in the page of an element the
    // scalar loop reads), so it may only READ: no store, no carried value but the IV, no
    // load hoisted out of the loop. The IV steps by 1 under a signed `<`, or an unsigned one at
    // 64 bits (VecPlan::unsignedSearch; a narrower one's index is zero-extended, and a window
    // below 0 would read 4 GiB off), so a window may start below `init` (the first, aligned
    // down) and `w < bound` ends the windows. The exit compare must give a lane mask, as an
    // arm's.
    if (p.early.cmp) {
        const Instruction& c = *p.early.cmp;
        // A constant trip under two vector iterations is the full unroll's
        // (full-unroll-max-upperbound): straight-line compares beat one masked window.
        const int64_t trip = p.early.sentinel ? -1 : constantTrip(p.iv);
        if (trip >= 0 && trip < 2 * static_cast<int64_t>(p.vf))
            declines.push_back("a find-first loop of a constant " + std::to_string(trip) +
                               " iterations, under two vector iterations (the full unroll's)");
        // What a loop of whole windows leaves, or a length under one: no window of it is whole.
        const RegPlusConst bound = p.iv.boundIsConst ? RegPlusConst{NO_REG, p.iv.boundConst}
                                                     : regPlusConst(p.iv.boundReg, defIns);
        const RegPlusConst init = p.iv.initIsConst ? RegPlusConst{NO_REG, p.iv.initConst}
                                                   : regPlusConst(p.iv.ivInit, defIns);
        if (!p.early.sentinel && trip < 0 && p.iv.preheader &&
            edgeHoldsRangeUnder(cfg, defIns, p.iv.preheader, L->header, bound, init, p.vf, 5))
            declines.push_back("a find-first loop of at most " + std::to_string(p.vf) +
                               " iterations by the branches before it, one vector's");
        for (const VecAccess& a : accesses)
            if (a.store) declines.push_back("a store in a find-first loop (" + renderInstr(*a.in) + ")");
        if (!points.empty()) declines.push_back("a find-first loop reads an address the loop does not move");
        if (!p.reductions.empty()) declines.push_back("a find-first loop carries a value besides its IV");
        // Its windows are aligned at one element width in every stream.
        if (!p.extLoads.empty() || !p.cvtLoads.empty())
            declines.push_back("a find-first loop over elements of two widths");
        const bool wideIv = p.iv.cmpWidth == 8 && (!p.advance || p.advance->size == 8);
        if (!p.early.sentinel && (p.iv.step != 1 || p.iv.cmpKind != 0 || (p.unsignedSearch() && !wideIv)))
            declines.push_back("a find-first loop's latch is not an `i < bound` of step 1, signed or 64 bits wide");
        if (p.unsignedSearch() && !kLoopVecUnsignedSearch.asBool())
            declines.push_back("a find-first loop under an unsigned bound (loop-vectorize-unsigned-search=0)");
        // A sentinel loop's vector code never reaches its exit: the scalar loop does.
        if (p.early.sentinel && !p.liveOut.empty())
            declines.push_back("a sentinel loop's IV read past its exit block");
        declineNoLaneMask(p, c, p.early.jccToExit, defIns, uniform, declines);
        notes.push_back("a find-first loop: aligned windows, the scalar loop at the first hit");
    }

}

void PlanRun::planBranches() {
    // The body's branches (VecPlan::Predicate). Each branch's compare must give a lane mask:
    // an FP compare of the loop's element type with an AVX predicate for its Jcc, or an integer
    // compare of lane data with a lane condition (the integer selects). A block not every lane runs may
    // store (masked) and compute; a load there would read lanes its mask rules out, so it
    // declines, but for a gather that cannot fault (planGathers checked it). A value a block
    // merges is a blend of FP lanes (VecPlan::Blend), made only where something reads it.
    if (!p.pred.any()) return;
    if (p.narrowLanes())
        declines.push_back("a branch over " + narrowName(p.intBytes) + " lanes (AVX2 has no " + narrowName(p.intBytes) +
                           " masked load or store)");
    for (const VecPlan::Branch& b : p.pred.branches) declineNoLaneMask(p, *b.cmp, b.jcc, defIns, uniform, declines);
    size_t masked = 0;
    for (const Instruction* in : p.body) {
        if (!p.pred.predicated(in)) continue;
        ++masked;
        if (isAggregateMemOp(in->op))
            declines.push_back("an aggregate memory op in a block not every lane runs (" + renderInstr(*in) + ")");
        if (p.extLoads.count(in) || p.cvtLoads.count(in))
            declines.push_back("an extending load in a block not every lane runs (no masked form: " +
                               renderInstr(*in) + ")");
        if (!isMemLoad(in->op)) continue;
        if (std::any_of(p.gathers.begin(), p.gathers.end(), [&](const VecPlan::Gather& g) { return g.load == in; }))
            continue;
        // A load there reads only its block's lanes (a masked load); one the vector loop would
        // hoist (an invariant address) would read the others too.
        const bool lane = std::any_of(accesses.begin(), accesses.end(), [&](const VecAccess& a) {
            return a.in == in && a.affine && a.step != 0;
        });
        if (!lane || std::find(p.hoisted.begin(), p.hoisted.end(), in) != p.hoisted.end())
            declines.push_back("a load in a block not every lane runs that is not one element a lane (" +
                               renderInstr(*in) + ")");
    }
    std::vector<VecPlan::Blend> used;
    static const bool intMerge = kLoopVecIntMerge.asBool();
    for (VecPlan::Blend& bl : p.pred.blends) {
        if (!usedAnywhere.count(bl.phi->rd)) continue;
        // Integer lane data merged in an integer loop: a blend on its lanes' masks, all ones or
        // none a lane, so vblendvps chooses dword and qword lanes alike (blendLanes).
        const bool intLaneMerge = intMerge && p.intLanes && (p.intBytes == 4 || p.intBytes == 8) &&
                                  !fn.typeOf(bl.phi->rd).xmm && p.intData.count(bl.phi->rd);
        if ((p.intLanes && !intLaneMerge) || (!p.intLanes && !fn.typeOf(bl.phi->rd).xmm && !p.bitLanes.count(bl.phi->rd))) {
            // Each value's definition, so a phi that was not a bool says which value was not one.
            std::string defs;
            for (VReg a : bl.phi->callArgs) {
                const Instruction* d = defInstrOf(defIns, a);
                defs += "; v" + std::to_string(static_cast<int>(a.num())) + ": " + (d ? renderInstr(*d) : "no def");
                for (int hops = 0; d && (d->op == Op::COPY || d->op == Op::MOV_RR || d->op == Op::MOVD_RX ||
                                         d->op == Op::MOVQ_RX || d->op == Op::MOVSS_RR || d->op == Op::MOVSD_RR) &&
                                   hops < 8;
                     ++hops) {
                    d = defInstrOf(defIns, d->rs1);
                    if (d) defs += " <- " + renderInstr(*d);
                }
            }
            declines.push_back("a merged value that is not FP lane data or bit lanes (" + renderInstr(*bl.phi) + defs +
                               ")");
        }
        used.push_back(std::move(bl));
    }
    p.pred.blends = std::move(used);
    if (!p.pred.blends.empty() && (p.flatU || p.mapG))
        declines.push_back("a merged value in a flat sum or map");
    planMergeGroups();
    // Regions branched over when no lane takes them: one of at least loop-vectorize-arm-skip
    // instructions, but a window's inside (no single test says no lane is in); and one holding a
    // lane call, the rare path it is there for.
    static const int skipMin = kLoopVecArmSkip.asInt();
    size_t skipped = 0;
    for (VecPlan::Region& r : p.pred.regions) {
        for (const Instruction* in : p.body)
            if (auto it = p.pred.blockOf.find(in); it != p.pred.blockOf.end() && it->second >= r.first &&
                                                   it->second <= r.last)
                ++r.ops;
        const VecPlan::Branch& br = p.pred.branches[static_cast<size_t>(r.branch)];
        bool outside = false;
        const uint64_t w = pow2Window(*br.cmp, r.taken ? br.jcc : invertJccOp(br.jcc), defIns, outside);
        r.window = outside ? w : 0;
        const bool calls = std::any_of(p.body.begin(), p.body.end(), [&](const Instruction* in) {
            auto it = p.pred.blockOf.find(in);
            return p.laneCalls.count(in) && it != p.pred.blockOf.end() && it->second >= r.first && it->second <= r.last;
        });
        r.skip = (!w || outside) && (calls || (skipMin > 0 && r.ops >= static_cast<size_t>(skipMin)));
    }
    // A merged group is one straight line: nothing in it to branch over.
    for (const VecPlan::MergeGroup& g : p.pred.groups)
        for (size_t ri = 0; ri < p.pred.regions.size(); ++ri) {
            const VecPlan::Region& r = p.pred.regions[ri];
            for (const auto& [in, k] : p.pred.blockOf)
                if (k >= r.first && k <= r.last && (g.absorbed.count(in) || g.nodes.count(in)))
                    p.pred.regions[ri].skip = false;
        }
    for (const VecPlan::Region& r : p.pred.regions) skipped += r.skip;
    if (!p.pred.groups.empty()) {
        size_t merged = 0;
        for (const VecPlan::MergeGroup& g : p.pred.groups) merged += g.leafRegions.size();
        notes.push_back(std::to_string(p.pred.groups.size()) + " group(s) of " + std::to_string(merged) +
                        " regions merged into one tree each");
    }
    notes.push_back(std::to_string(p.pred.branches.size()) + " branch(es), " + std::to_string(masked) +
                    " instruction(s) in blocks not every lane runs, " + std::to_string(p.pred.blends.size()) +
                    " merged value(s), " + std::to_string(skipped) + " of " + std::to_string(p.pred.regions.size()) +
                    " region(s) branched over when no lane takes them");
}

// Arm merging (VecPlan::MergeGroup), on regions. A group is a diamond -- a branch whose two sides
// are regions meeting at one block -- whose every side is a leaf region (its value computed in its
// own blocks, no region nested in it) or a region holding only a nested diamond's compare and that
// diamond, recursively; each phi at its meeting block (all of them in the group) is, along every
// path, one leaf region's value, and those values are one tree: the same pure FP ops in the same
// shape, differing only in leaves (operands from outside the region, or constants). Every
// instruction of a leaf region is a node of its trees or a constant's materialization; a region
// between holds only compares, its lanes' feeds and the nested phis. Outermost groups first: a
// nested diamond is a group of its own only where no enclosing one is.
void PlanRun::planMergeGroups() {
    static const bool on = kLoopVecMergeArms.asBool();
    if (!on) return;
    if (p.halfF32 || p.intLanes) return;
    std::vector<VecPlan::Region>& arms = p.pred.regions;
    const size_t n = arms.size();
    std::vector<std::vector<size_t>> kids(n);
    std::vector<int> depth(n, 0);
    for (size_t a = 0; a < n; ++a)
        if (arms[a].parent >= 0) {
            kids[static_cast<size_t>(arms[a].parent)].push_back(a);
            depth[a] = depth[static_cast<size_t>(arms[a].parent)] + 1;
        }
    // A region's instructions (its blocks', phis and lanes' feeds among them), and its own: less its
    // nested regions'.
    std::vector<FlatSet<const Instruction*>> body(n), own(n);
    for (const auto& [in, k] : p.pred.blockOf)
        for (size_t a = 0; a < n; ++a)
            if (k >= arms[a].first && k <= arms[a].last) body[a].insert(in);
    for (size_t a = 0; a < n; ++a) {
        own[a] = body[a];
        for (size_t k : kids[a])
            for (const Instruction* in : body[k]) own[a].erase(in);
    }
    // The other side of a's branch, where that is a region meeting a's at its exit.
    auto partnerOf = [&](size_t a) -> int {
        for (size_t b = 0; b < n; ++b)
            if (b != a && arms[b].branch == arms[a].branch && arms[b].exit == arms[a].exit) return static_cast<int>(b);
        return -1;
    };
    // The merges: a blend of two values, one by an edge from a region meeting at the blend's
    // block (the outermost such region holding the edge's source), the other by the other edge.
    struct Merge { const Instruction* phi; size_t arm; size_t armSlot; };
    std::vector<Merge> merges;
    for (const VecPlan::Blend& bl : p.pred.blends) {
        if (bl.phi->callArgs.size() != 2 || bl.edgeOf[0] < 0 || bl.edgeOf[1] < 0) continue;
        const VecPlan::PBlock& X = p.pred.blocks[static_cast<size_t>(bl.block)];
        for (size_t slot = 0; slot < 2; ++slot) {
            const int src = X.in[static_cast<size_t>(bl.edgeOf[slot])].src;
            size_t found = SIZE_MAX;
            for (size_t a = 0; a < n && found == SIZE_MAX; ++a)
                if (arms[a].exit == bl.block && src >= arms[a].first && src <= arms[a].last) found = a;
            if (found != SIZE_MAX) {
                merges.push_back({bl.phi, found, slot});
                break;
            }
        }
    }
    auto mergeOf = [&](const Instruction* phi) -> int {
        for (size_t k = 0; k < merges.size(); ++k)
            if (merges[k].phi == phi) return static_cast<int>(k);
        return -1;
    };
    auto isConst = [&](VReg v) {
        int64_t bits = 0;
        return v != NO_REG && constantBits(v, defIns, p.f64, bits);
    };
    // v computed in arm a's own blocks (a constant is a leaf wherever it is made, and so is a
    // nested diamond's merge: the representative's nested arms are emitted as they are).
    auto inside = [&](size_t a, VReg v) {
        const Instruction* d = defInstrOf(defIns, v);
        return d && own[a].count(d) && d->op != OpRegistry::PHI && !isConst(v);
    };
    auto fpCopyOrigin = [&](VReg v) {
        for (int hops = 0; hops < 16; ++hops) {
            const Instruction* d = defInstrOf(defIns, v);
            if (!d || !(isFpRegMove(d->op) || d->op == Op::COPY)) break;
            v = d->rs1;
        }
        return v;
    };
    auto treeOp = [&](const Instruction& in) {
        return (packedOf(in.op) != OpRegistry::NOP || isFpRegMove(in.op) || in.op == Op::COPY) &&
               InstrAccess::flagDefs(in, fn) == 0 && InstrAccess::flagUses(in, fn) == 0 && in.rd != NO_REG &&
               InstrAccess::isXmmVirtual(in.rd, &fn);
    };
    // A phi's values along every path: its leaf arms and their values, and the nested phis passed.
    struct Chain {
        std::vector<std::pair<size_t, VReg>> leaves;
        std::vector<const Instruction*> phis;
        std::vector<size_t> between;   // arms holding a nested diamond
    };
    std::function<bool(size_t, VReg, Chain&)> collect = [&](size_t a, VReg v, Chain& c) -> bool {
        if (arms[a].window) return false;
        const Instruction* d = defInstrOf(defIns, v);
        if (d && d->op == OpRegistry::PHI && own[a].count(d)) {
            const int k = mergeOf(d);
            if (k < 0) return false;
            const Merge& mg = merges[static_cast<size_t>(k)];
            const int q = partnerOf(mg.arm);
            if (q < 0 || kids[a].size() != 2 || arms[mg.arm].parent != static_cast<int>(a)) return false;
            c.phis.push_back(d);
            c.between.push_back(a);
            return collect(mg.arm, d->callArgs[mg.armSlot], c) &&
                   collect(static_cast<size_t>(q), d->callArgs[1 - mg.armSlot], c);
        }
        c.leaves.push_back({a, v});   // only the representative may hold nested arms (checked below)
        return true;
    };
    std::vector<size_t> order(merges.size());
    for (size_t k = 0; k < order.size(); ++k) order[k] = k;
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
        return depth[merges[x].arm] < depth[merges[y].arm];
    });
    FlatSet<const Instruction*> claimed;
    // Why a diamond's arms stay apart, in the trace's notes.
    auto reject = [&](const Instruction* phi, const char* why) {
        notes.push_back("arms merging v" + std::to_string(phi->rd.num()) + " not merged: " + why);
    };
    for (size_t k0 : order) {
        const Merge& m0 = merges[k0];
        if (claimed.count(m0.phi)) continue;
        const int y0 = partnerOf(m0.arm);
        if (y0 < 0) continue;   // a triangle: its other path is no arm
        // Every phi of the construct (its arms are this pair), each along every path.
        std::vector<size_t> ks;
        for (size_t k = 0; k < merges.size(); ++k)
            if (merges[k].arm == m0.arm || merges[k].arm == static_cast<size_t>(y0)) ks.push_back(k);
        std::vector<Chain> chains(ks.size());
        bool ok = true;
        for (size_t c = 0; c < ks.size() && ok; ++c) {
            const Merge& mg = merges[ks[c]];
            const int q = partnerOf(mg.arm);
            ok = q >= 0 && collect(mg.arm, mg.phi->callArgs[mg.armSlot], chains[c]) &&
                 collect(static_cast<size_t>(q), mg.phi->callArgs[1 - mg.armSlot], chains[c]);
            if (ok)
                std::sort(chains[c].leaves.begin(), chains[c].leaves.end(),
                          [](const std::pair<size_t, VReg>& x, const std::pair<size_t, VReg>& y) {
                              return x.first < y.first;
                          });
            if (ok && c > 0) {
                ok = chains[c].leaves.size() == chains[0].leaves.size();
                for (size_t i = 0; ok && i < chains[c].leaves.size(); ++i)
                    ok = chains[c].leaves[i].first == chains[0].leaves[i].first;
            }
        }
        if (!ok || chains.empty() || chains[0].leaves.size() < 2) {
            reject(m0.phi, "not a diamond of leaf arms and nested diamonds, each phi through the same arms");
            continue;
        }
        const size_t nLeaf = chains[0].leaves.size();
        const size_t R = chains[0].leaves.back().first;
        // An absorbed arm is not emitted at all, so it can hold no nested arm; the representative is
        // emitted in full, its nested diamonds' merges among its leaves.
        // emitted in full, its nested diamonds' merges among its leaves.
        for (size_t i = 0; i + 1 < nLeaf && ok; ++i) ok = kids[chains[0].leaves[i].first].empty();
        if (!ok) {
            reject(m0.phi, "an arm before the last holds a nested arm");
            continue;
        }
        // Each other leaf arm's trees against the representative's (ArmTreeMatcher, R as side 0):
        // its node for each of R's, and R's leaves' counterparts.
        std::vector<std::unique_ptr<ArmTreeMatcher>> st(nLeaf);
        for (size_t slot = 0; slot + 1 < nLeaf; ++slot) {
            const size_t X = chains[0].leaves[slot].first;
            ArmTreeMatcher::Hooks hooks;
            // Through FP copies, as select_sink's: a copy is no node, its source the value. A
            // select (a blend) is a leaf too: it chooses a value, if-conversion's form of a phi.
            hooks.node = [&, X](int side, VReg v) -> const Instruction* {
                const VReg o = fpCopyOrigin(v);
                const Instruction* d = defInstrOf(defIns, o);
                const bool leafOp = d && (isFpRegMove(d->op) || d->op == Op::COPY || d->op == Op::VBLENDVPD_RR ||
                                          d->op == Op::VBLENDVPS_RR);
                return inside(side == 0 ? R : X, o) && treeOp(*d) && !leafOp ? d : nullptr;
            };
            hooks.leaf = [&](int, VReg v) { return fpCopyOrigin(v); };
            hooks.common = [](VReg v0, VReg v1) { return v0 == v1; };
            hooks.constant = [&](VReg v, int64_t& bits) { return v != NO_REG && constantBits(v, defIns, p.f64, bits); };
            st[slot] = std::make_unique<ArmTreeMatcher>(std::move(hooks));
        }
        for (size_t c = 0; c < chains.size() && ok; ++c) {
            const VReg rootR = chains[c].leaves.back().second;
            for (size_t slot = 0; slot + 1 < nLeaf && ok; ++slot)
                ok = st[slot]->match(rootR, chains[c].leaves[slot].second) >= 0;   // a root that is a leaf: no tree
        }
        if (!ok) {
            reject(m0.phi, "the arms' values are not one tree");
            continue;
        }
        // R's own nodes: the same for every other arm (the trees are one shape).
        FlatSet<const Instruction*> repNodes;
        for (const ArmTreeMatcher::Node& nd : st[0]->nodes()) repNodes.insert(nd.d0);
        for (size_t slot = 1; slot + 1 < nLeaf && ok; ++slot) {
            ok = st[slot]->nodes().size() == repNodes.size();
            for (const ArmTreeMatcher::Node& nd : st[slot]->nodes()) ok = ok && repNodes.count(nd.d0);
        }
        if (!ok) {
            reject(m0.phi, "the arms' trees differ in shape");
            continue;
        }
        // R's leaves that differ in some arm, with each arm's (R's own last).
        std::map<VReg, std::vector<VReg>> leafMap;
        for (size_t slot = 0; slot + 1 < nLeaf; ++slot)
            for (const auto& [r, li] : st[slot]->leafValues0()) {
                const ArmTreeMatcher::Leaf& l = st[slot]->leaves()[static_cast<size_t>(-1 - li)];
                if (l.kind != ArmTreeMatcher::Leaf::Kind::Differ) continue;
                std::vector<VReg>& v = leafMap[r];
                if (v.empty()) v.assign(nLeaf, r);
                v[slot] = l.v1;
            }
        // Coverage: every instruction of an absorbed leaf arm a node, a copy or a constant's (it is
        // not emitted; the representative is, whatever it holds); of an arm between,
        // its nested compare, its lanes' feeds, the group's phis or a constant's.
        FlatSet<const Instruction*> groupPhis;
        for (size_t c = 0; c < chains.size(); ++c) {
            groupPhis.insert(merges[ks[c]].phi);
            for (const Instruction* q : chains[c].phis) groupPhis.insert(q);
        }
        auto constDef = [&](const Instruction* in) {
            const VReg d = InstrAccess::getDef(*in);
            return d != NO_REG && isConst(d);
        };
        for (size_t slot = 0; slot + 1 < nLeaf && ok; ++slot) {
            const size_t a = chains[0].leaves[slot].first;
            for (const Instruction* in : own[a]) {
                bool node = false;
                for (const ArmTreeMatcher::Node& nd : st[slot]->nodes()) node = node || nd.d1 == in;
                const bool copy = isFpRegMove(in->op) || in->op == Op::COPY;
                if (!node && !copy && !constDef(in)) {
                    ok = false;
                    break;
                }
            }
        }
        FlatSet<size_t> region;
        for (size_t c = 0; c < chains.size(); ++c) {
            for (const auto& [a, v] : chains[c].leaves) region.insert(a);
            for (size_t a : chains[c].between) region.insert(a);
        }
        for (size_t c = 0; c < chains.size() && ok; ++c)
            for (size_t a : chains[c].between)
                for (const Instruction* in : own[a])
                    if (!p.pred.isBranchCmp(in) && !p.maskFeeds.count(in) && !groupPhis.count(in) && !constDef(in)) {
                        ok = false;
                        break;
                    }
        for (size_t a : region) ok = ok && !arms[a].window;
        if (!ok) {
            reject(m0.phi, "an arm does other work than its tree (or is a window arm)");
            continue;
        }
        if (p.pairF64) {   // a merged tree's leaves and nodes are single vectors
            auto dbl = [&](VReg v) { return fpValueBytes(v, defIns, fn, [](VReg) { return 0; }, 0) == 8; };
            for (const Instruction* q : repNodes) ok = ok && !dbl(q->rd);
            for (const Instruction* q : groupPhis)
                for (VReg a : q->callArgs) ok = ok && !dbl(a);
            if (!ok) {
                reject(m0.phi, "double values in an f32 loop's pairs");
                continue;
            }
        }
        VecPlan::MergeGroup g;
        for (const auto& [a, v] : chains[0].leaves) g.leafRegions.push_back(a);
        for (size_t slot = 0; slot + 1 < nLeaf; ++slot)
            for (const Instruction* in : own[g.leafRegions[slot]]) g.absorbed.insert(in);
        g.nodes = repNodes;
        for (size_t c = 0; c < chains.size(); ++c) {
            const VReg rootR = chains[c].leaves.back().second;
            g.rootOf[merges[ks[c]].phi->rd] = rootR;
            for (const Instruction* q : chains[c].phis) g.rootOf[q->rd] = rootR;
        }
        for (auto& [a, v] : leafMap) g.leaves.push_back({a, v});
        for (const Instruction* q : groupPhis) claimed.insert(q);
        p.pred.groups.push_back(std::move(g));
    }
}

// OverlapTerm::side for a pair on two bases (`onA` the access on the check's baseA): -1 when
// onA comes first in the scalar order, +1 when onB does, 0 (both sides refused) unless that
// order is known and LLVM's one-sided rule holds -- the same access size, a unit ascending
// stride, one straight-line body (bodyPos: p.body's execution order; an arm's accesses run in
// another order under masks).
int PlanRun::pairSide(const VecAccess& onA, const VecAccess& onB) {
    static const bool on = kLoopVecDirectionalChecks.asBool();
    if (!on || p.pred.any() || p.grouped || p.descending || onA.step <= 0 || onA.step != onB.step) return 0;
    const int bytes = elemBytes(onA.elem, *onA.in);
    if (bytes != elemBytes(onB.elem, *onB.in) || onA.step != bytes) return 0;
    const auto pa = bodyPos.find(onA.in), pb = bodyPos.find(onB.in);
    if (pa == bodyPos.end() || pb == bodyPos.end()) return 0;
    return pa->second < pb->second ? -1 : 1;
}

void PlanRun::checkDependences() {
    // Dependence: every pair with a store.
    for (size_t i = 0; i < accesses.size(); ++i) {
        for (size_t j = i + 1; j < accesses.size(); ++j) {
            const VecAccess& a = accesses[i];
            const VecAccess& b = accesses[j];
            if (!a.store && !b.store) continue;
            if (!a.affine || !b.affine) continue;   // already a decline above
            if (separated(*a.in, *b.in)) continue;
            const ScalarEvolution::ScevDependence d = sev.testDependence(a.addr, b.addr, L);
            if (d.kind == ScalarEvolution::ScevDepKind::Independent) continue;
            if (d.kind == ScalarEvolution::ScevDepKind::LoopCarried) {
                // Grouped, a vector iteration is whole source iterations (`perVector`: one, or
                // two groups a zmm), so a carried distance of at least that many keeps its
                // order -- one under it falls inside a vector -- but the group moves each lane's
                // loads up to the group's first member and its stores down to the last
                // (LLVM's canReorderMemAccessesForInterleavedGroups), which a same-iteration
                // dependence BETWEEN lanes (`c[j+1] = f(c[j])`) does not survive.
                if (p.grouped && d.distanceKnown) {
                    const int64_t perVector = p.vf / ivStep;
                    if (d.distance != 0 && std::llabs(d.distance) >= perVector) continue;
                    if (d.distance != 0) {
                        declines.push_back("a dependence " + std::to_string(d.distance) + " iteration(s) apart within a vector of " +
                                           std::to_string(perVector) + " groups (" + renderInstr(*a.in) + " and " +
                                           renderInstr(*b.in) + ")");
                        continue;
                    }
                    auto la = accessLane.find(a.in), lb = accessLane.find(b.in);
                    if (la != accessLane.end() && lb != accessLane.end() && la->second == lb->second)
                        continue;
                    declines.push_back("a same-iteration dependence between lanes (" +
                                       renderInstr(*a.in) + " and " + renderInstr(*b.in) + ")");
                    continue;
                }
                // (A descending loop's distances are not read here in its direction: only the
                // same element of the same iteration passes.)
                if (d.distanceKnown && d.distance == 0) continue;
                if (d.distanceKnown && d.distance >= p.vf && !p.descending) {
                    p.carriedDistance = true;   // safe at VF, not for any width: one part
                    continue;
                }
                declines.push_back(d.distanceKnown
                    ? "a carried dependence at distance " + std::to_string(d.distance) +
                      " < VF " + std::to_string(p.vf)
                    : std::string("a carried dependence of unknown distance"));
                continue;
            }
            // Unknown. Same step, different bases: a runtime overlap check decides it.
            const Scev* ba = sev.rangeBaseOf(a.start);
            const Scev* bb = sev.rangeBaseOf(b.start);
            // Different steps on different bases (an interleave group against a unit-stride
            // stream): the two ranges the whole trip touches must not meet (a PointCheck with
            // a step of its own).
            if (a.step != b.step && ba != bb && a.step > 0 && b.step > 0) {
                const bool have = std::any_of(p.pointChecks.begin(), p.pointChecks.end(), [&](const VecPlan::PointCheck& c) {
                    return c.point == a.start && c.pointStep == a.step && c.start == b.start && c.step == b.step;
                });
                if (!have) p.pointChecks.push_back({a.start, elemBytes(a.elem, *a.in), b.start, b.step, a.step});
                continue;
            }
            if (a.step != b.step || ba == bb) {
                declines.push_back("an undecidable pair (" + std::string(opToString(a.in->op)) +
                                   " " + sev.str(a.addr) + " " + classTag(*a.in) + " vs " +
                                   opToString(b.in->op) + " " + sev.str(b.addr) + " " +
                                   classTag(*b.in) + ")");
                continue;
            }
            int64_t oa = ScalarEvolution::constOffsetOf(a.start), ob = ScalarEvolution::constOffsetOf(b.start);
            // The access on baseA after the swap below: a, or b when the bases swap.
            const VecAccess* onA = &a;
            const VecAccess* onB = &b;
            if (scevBefore(bb, ba)) {
                std::swap(ba, bb);
                std::swap(oa, ob);
                std::swap(onA, onB);
            }
            // The bytes the two streams sweep in one vector iteration: K at unit stride, more
            // for an interleave group (its stride times VF).
            const int64_t sweep = std::llabs(a.step) * p.vf / ivStep;
            auto it = std::find_if(p.checks.begin(), p.checks.end(), [&](const OverlapCheck& c) {
                return c.baseA == ba && c.baseB == bb;
            });
            if (it == p.checks.end()) {
                p.checks.push_back({ba, bb, {}, sweep});
                it = p.checks.end() - 1;
            } else {
                it->sweep = std::max(it->sweep, sweep);
            }
            it->terms.push_back({oa - ob, sweep, pairSide(*onA, *onB)});
            it->stepBytes = std::max<int64_t>({it->stepBytes, std::llabs(a.step), std::llabs(b.step)});
            it->spread = std::max<int64_t>(it->spread, std::llabs(oa - ob));
        }
    }
}

// The loop's vector (VecPlan::vecBytes): a zmm at vector-width 512 for
// an element-wise map or FMA chain over f64, f32, i32 or i64 lanes, straight-line, every FP op's
// packed form encodable at 64 bytes, its integer selects only min / max of the values compared
// (VPMAXSQ and kin), carrying at most reductions the zmm fold takes (integer sums, products and
// min / max, reassociated FP sums, FP min / max); any other shape keeps kLoopVecBytes, and says
// why in a note.
// Run once every shape is known and before anything reads VF (the dependence distances, the
// parts, the overlap checks).
void PlanRun::chooseVectorWidth() {
    if (targetIsa().vectorBits < 512 || !declines.empty()) return;
    if (epilogue) {
        if (p.vecBytes == kMaxVecBytes) declines.push_back("a hand-unrolled body of 64 bytes, which the epilogue's 256 bits cannot hold");
        else p.notes.push_back("256 bits: the epilogue of a zmm loop");
        return;
    }
    // A hand-unrolled body widens whole source groups: one of 64 bytes (planGroupedAndDescending
    // made it a zmm a group) is a zmm loop or none; one of 32 bytes at 512 bits is two groups a
    // zmm -- the groups are contiguous, so the vector of two consecutive iterations is one load,
    // every lane its member's statement (checkDependences then refuses a dependence between the
    // two iterations a vector holds).
    const bool zmmGroup = p.grouped && p.vecBytes == kMaxVecBytes;
    const std::string why = refusalAt512();
    if (!why.empty()) {
        if (zmmGroup) declines.push_back("a hand-unrolled body of 64 bytes, which 512 bits refuse: " + why);
        else p.notes.push_back("256 bits: " + why);
        return;
    }
    if (zmmGroup) return;
    const int elemBytes = p.intLanes ? p.intBytes : (p.f64 ? 8 : 4);
    if (shortTripKeeps256(kMaxVecBytes / elemBytes)) return;
    if (p.grouped) p.notes.push_back("512 bits: two groups of " + std::to_string(ivStep) + " a vector");
    p.vecBytes = static_cast<uint8_t>(kMaxVecBytes);
    p.vf = p.vecBytes / elemBytes;
}

// Whether a constant trip is too short for zmm vectors of `zmmLanes`: under one of them no vector
// iteration would run, and under four a remainder costs more than the wider body saves (its
// masked store stalls a reload of the same row). Whole zmm vectors leave no remainder.
bool PlanRun::shortTripKeeps256(int zmmLanes) {
    if (!kLoopVecShortTrip256.asBool() || p.grouped || p.early.cmp || p.early.sentinel) return false;
    const int64_t trip = constantTrip(p.iv);
    if (trip < p.vf || trip >= 4 * zmmLanes || trip % zmmLanes == 0) return false;
    p.shortTrip = true;
    p.notes.push_back("256 bits: a constant trip of " + std::to_string(trip));
    return true;
}

// Why the plan keeps 256 bits at a 512-bit target, or empty when it takes 512.
std::string PlanRun::refusalAt512() {
    const char* why = nullptr;
    if (p.intLanes && p.intBytes == 2) return "word lanes (no k-mask compare, blend or masked move of words)";
    if (std::any_of(p.reductions.begin(), p.reductions.end(),
                    [](const VecPlan::Reduction& r) { return r.ordered && !r.counted(); }))
        why = "an in-order FP sum";
    else if (std::any_of(p.reductions.begin(), p.reductions.end(), [](const VecPlan::Reduction& r) {
                 return r.minmax && !r.fpMinMax && packedMinMaxOf(r.bytes, r.isMax, r.minmaxUnsigned) == OpRegistry::NOP;
             }))
        why = "a min / max with no lane op";
    // Gathers are the EVEX forms at 512 (a k mask) and a table permute a VPERMD of the table in a
    // register (permTableReg). A gather loop that scans its offsets against its stores keeps its
    // scan at 32 bytes a step (emitGatherScans): the scan is its own loop over the vtrip offsets
    // the vector loop gathers, at either width, and a gather takes no masked tail (a tail's
    // accesses are whole-vector moves), so no offset past vtrip is gathered out of order.
    // A pair is one VPERMT2 a vector at 512, a group of three two (emitInterleaveZmm); an f64
    // loop's float pair store is two ymm unpacks and a block shuffle (emitInterleave).
    // A scalar FP compare's mask (an if-converted select's VCMPSD / VCMPSS, and the FP logic of two
    // such masks) is a k register at 512 (VCMPPD into k, KANDQ ...), where there is no compare into
    // a vector: so only where every read of it is a blend's mask (VBLENDMPD), more mask logic, or a
    // mask branch's feed -- never a value, a phi or a read past the loop.
    VRegSet kVals;
    // A mask from outside the body (a compare that does not vary) becomes a k too (maskOf).
    auto isMask = [&](VReg v) { return kVals.count(v) != 0 || isFpMaskValue(v, defIns, 0); };
    if (!why) {
        for (const Instruction* in : p.body)
            if (in->op == Op::VCMPSD_RRRI || in->op == Op::VCMPSS_RRRI) kVals.insert(in->rd);
        for (bool grew = true; grew;) {
            grew = false;
            for (const Instruction* in : p.body)
                if (isFpMaskLogic(in->op) && isMask(in->rs1) && isMask(in->rs2) && kVals.insert(in->rd).second)
                    grew = true;
        }
        for (const VReg v : kVals) {
            size_t reads = 0;
            for (const Instruction* in : p.body) {
                const bool blendMask = isFpBlendV(in->op) && !isMask(in->rs1) && !isMask(in->rs2);
                const bool logic = isFpMaskLogic(in->op) && kVals.count(in->rd);
                // A value ANDed with the mask (its lanes where the compare holds, zero elsewhere), or
                // ANDNed by it: a select against zero (kMaskedZeroSide).
                const bool zeroSelect = kMaskedZeroSide(in->op, isMask(in->rs1), isMask(in->rs2)) >= 0;
                for (const VReg* slot : {&in->rs1, &in->rs2, &in->rs3}) {
                    if (*slot != v) continue;
                    ++reads;
                    if (!(blendMask && slot == &in->rs3) && !logic && !zeroSelect && !p.maskFeeds.count(in))
                        return renderInstr(*in) + " reads an FP compare's mask as a value";
                }
            }
            if (reads != readsOf(v, mentions))
                return "an FP compare's mask v" + std::to_string(static_cast<int>(v.num())) +
                       " is read outside the body's blends";
        }
    }
    if (!why) {
        for (const Instruction* in : p.body) {
            // A k mask and the blends on it (above): their 512-bit forms are VCMPPD k and VBLENDMPD.
            if (kVals.count(InstrAccess::getDef(*in)) || (isFpBlendV(in->op) && isMask(in->rs3))) continue;
            if (isFpBlendV(in->op)) return renderInstr(*in) + " selects on a value that is no compare's mask";
            // Compares and selects are k-mask ones at 512 (laneMask, kBlend). A qword arithmetic
            // shift by a count is VPSRAQ (sraQwords); by a register, built on VPCMPGTQ into a vector.
            const bool qwordSar = p.intLanes && p.intBytes == 8 && in->op == Op::SAR_RR;
            if (qwordSar) return renderInstr(*in) + " (a qword arithmetic shift)";
            const Op packed = packedOf(in->op);
            if (packed == OpRegistry::NOP) continue;
            if (!hasZmmForm(packed)) return renderInstr(*in) + " has no 512-bit packed form";
        }
    }
    return why ? std::string(why) : std::string();
}

// How many vectors a vector iteration runs (VecPlan::parts). Only a plain map takes more than
// one: no carried value but the IV (a reduction's parts would need their own accumulators, as
// VPlan's do), one straight-line body (an arm's masks and merges are made per emission), and
// no window, gather or group machinery of its own. A part reorders accesses up to `parts`
// vector iterations apart, so each overlap check covers that many sweeps.
void PlanRun::choosePartCount() {
    static const int partsFlag = static_cast<int>(kLoopVecParts.asInt());
    if (partsFlag != 1 && partsFlag != 2 && partsFlag != 4 && partsFlag != 8)
        throw std::invalid_argument("loop-vectorize-parts must be 1, 2, 4 or 8, not " +
                                    std::to_string(partsFlag));
    p.parts = 1;
    if (partsFlag == 1 || !declines.empty()) return;
    const char* why = nullptr;
    if (epilogue) why = "the epilogue of a zmm loop (it runs fewer than a zmm part's lanes)";
    else if (p.carriedDistance) why = "a dependence at a distance safe only at VF";
    else if (!p.reductions.empty() || !p.inductions.empty()) why = "a carried value";
    else if (p.pred.any()) why = "an arm";
    else if (p.early.cmp != nullptr || p.early.sentinel) why = "an early exit";
    else if (p.grouped || p.flatU || p.mapG || !p.interleaves.empty()) why = "a grouped body";
    else if (p.descending) why = "a descending loop";
    else if (!p.gathers.empty() || !p.laneCalls.empty()) why = "a gather or lane call";
    else if (!p.ivLanes.empty() || !p.ivConverts.empty()) why = "the IV read as lane data";
    if (why) {
        p.notes.push_back(std::string("one part: ") + why);
        return;
    }
    p.parts = partsFlag;
    // More parts than a constant trip has vectors would leave the vector body nothing to run, and a
    // short trip of whole vectors must not leave one to a masked tail: its store does not forward
    // to the next load of the row (8 doubles in two zmm parts ran as a tail under a full mask).
    const int64_t trip = constantTrip(p.iv);
    const bool wholeVectors = trip > 0 && trip % p.vf == 0 && trip < 4 * static_cast<int64_t>(p.parts) * p.vf;
    auto tooMany = [&] {
        const int64_t step = static_cast<int64_t>(p.parts) * p.vf;
        return step > trip || (wholeVectors && trip % step != 0);
    };
    while (trip > 0 && p.parts > 1 && tooMany()) p.parts /= 2;
    p.notes.push_back(std::to_string(p.parts) + " parts");
}

// The range of d = baseA - baseB one term of check `c` refuses: its window its width plus the
// parts' reach, (P - 1) * sweep (OverlapTerm).
std::pair<int64_t, int64_t> PlanRun::refusedRange(const OverlapCheck& c, const OverlapTerm& t) const {
    const int64_t w = t.width + (p.parts - 1) * c.sweep;
    const int64_t lo = t.side > 0 ? 0 : -(w - 1);   // the refused range of D = d + off
    const int64_t hi = t.side < 0 ? 0 : w - 1;
    return {lo - t.off, hi - t.off};
}

// Each pair of bases' refused ranges of d, one check a range: the terms' own ranges, merged
// where they touch or lie closer than a vector iteration's sweep (no two streams of whole
// vectors fit between them, and one compare is cheaper than two). A single hull over them all
// refused the distances between far-apart terms as well: two rows of one table, each read there
// and written in a second table 2 KB on, conflict at 0 and at 2 KB either way, and the hull
// refused every pair of rows there is, so the loop never left its scalar copy.
void PlanRun::settleChecks() {
    static const bool split = kLoopVecSplitChecks.asBool();
    std::vector<OverlapCheck> settled;
    for (OverlapCheck& c : p.checks) {
        if (c.terms.empty()) throw std::logic_error("settleChecks: an overlap check with no term");
        std::stable_sort(c.terms.begin(), c.terms.end(), [&](const OverlapTerm& a, const OverlapTerm& b) {
            return refusedRange(c, a).first < refusedRange(c, b).first;
        });
        const size_t first = settled.size();
        for (const OverlapTerm& t : c.terms) {
            const auto [lo, hi] = refusedRange(c, t);
            if (settled.size() > first && (!split || lo - settled.back().dHi <= c.sweep)) {
                settled.back().terms.push_back(t);
                settled.back().dHi = std::max(settled.back().dHi, hi);
                continue;
            }
            OverlapCheck one = c;
            one.terms = {t};
            one.dLo = lo;
            one.dHi = hi;
            one.pair = settled.size();
            settled.push_back(std::move(one));
        }
    }
    p.checks = std::move(settled);
}

// A constant trip shorter than the window: the check's window (the parts' sweeps) asks for more
// distance than the two streams ever cover. Over T iterations a stream reaches at most
// T * stepBytes past its start, so two streams that far apart (plus their offsets' spread) never
// meet in any order of their accesses, LLVM's whole-trip bounds (LoopAccessAnalysis's
// RuntimePointerChecking over the pointers' start and end). The robots mass matrix's 10-double
// rows 80 bytes apart failed the 128-byte window of a two-part VF 8 and ran scalar.
void PlanRun::capChecksByTrip() {
    static const bool tripCap = kLoopVecCheckTripCap.asBool();
    if (!tripCap || !declines.empty() || p.checks.empty()) return;
    const int64_t T = constantTrip(p.iv);
    if (T <= 0) return;
    for (OverlapCheck& c : p.checks) {
        if (c.stepBytes <= 0) continue;
        const int64_t reach = T * c.stepBytes + c.spread;
        const int64_t lo = std::max(c.dLo, -(reach - 1)), hi = std::min(c.dHi, reach - 1);
        if (lo == c.dLo && hi == c.dHi) continue;
        p.notes.push_back("check [" + std::to_string(c.dLo) + ", " + std::to_string(c.dHi) + "] -> [" +
                          std::to_string(lo) + ", " + std::to_string(hi) + "] (a constant trip of " +
                          std::to_string(T) + ")");
        c.dLo = lo;
        c.dHi = hi;
    }
    // A range the cap emptied refuses nothing: the whole trips never meet.
    p.checks.erase(std::remove_if(p.checks.begin(), p.checks.end(),
                                  [](const OverlapCheck& c) { return c.dLo > c.dHi; }),
                   p.checks.end());
}

// An epilogue runs the zmm loop's own body over the rest of its trip, so its checks compare the
// same pairs over the same distances (each pair's bases advance together), with a shorter reach.
// Where the zmm loop's refused ranges cover them they cannot fail once that loop's have passed:
// LLVM's epilogue vectorization checks once, ahead of both loops, and a failure runs the scalar
// loop. All of them or none: one the zmm loop's do not cover (its trip cap narrowed it) keeps
// every check here.
void PlanRun::dropProvedChecks() {
    if (!epilogue || !epilogue->unproved || !declines.empty() || !p.iv.preheader) return;
    const InstrVec& way = epilogue->unproved->instructions;
    if (way.size() != 1 || way.front().targetBlock() != p.iv.preheader->irBlock) return;
    if (p.checks.size() != epilogue->checks.size()) return;
    for (const OverlapCheck& c : p.checks) {
        const auto z = std::find_if(epilogue->checks.begin(), epilogue->checks.end(),
                                    [&](const ZmmRemainder::Refused& r) { return r.pair == c.pair; });
        if (z == epilogue->checks.end() || z->stepBytes != c.stepBytes) return;
        const bool same = std::equal(c.terms.begin(), c.terms.end(), z->terms.begin(), z->terms.end(),
                                     [](const OverlapTerm& x, const OverlapTerm& y) { return x.off == y.off && x.side == y.side; });
        if (!same || c.dLo < z->dLo || c.dHi > z->dHi) return;
    }
    if (!p.checks.empty()) p.notes.push_back(std::to_string(p.checks.size()) + " overlap check(s) the zmm loop passed");
    p.checks.clear();
    p.unproved = epilogue->unproved;
}

// VecPlan::reloads. Inside the vector loop a store to another base cannot write a load's
// vector: every cross-base pair with a store was statically separated or given an overlap or
// point check (a sweep apart, or disjoint over the trip), else the plan declined. A store to
// the same base leaves it when it is a whole vector away. Anything else that writes memory,
// or a store to the address itself, ends the reuse. Straight-line bodies only: an arm's load
// runs under its own lanes.
void PlanRun::planLoadReuse() {
    if (!declines.empty() || p.pred.any() || p.grouped || p.flatU || p.mapG || !p.interleaves.empty() ||
        !p.gathers.empty() || !p.laneCalls.empty() || p.early.cmp != nullptr || p.early.sentinel)
        return;
    FlatMap<const Instruction*, const VecAccess*> accessOf;
    for (const VecAccess& a : accesses) accessOf[a.in] = &a;
    auto vectorBytes = [&](const VecAccess& a) { return int64_t(elemBytes(a.elem, *a.in)) * p.vf; };
    auto leaves = [&](const VecAccess& st, const VecAccess& ld) {
        if (st.addr == ld.addr || !st.affine || !ld.affine) return false;
        if (sev.rangeBaseOf(st.start) != sev.rangeBaseOf(ld.start)) return true;
        if (st.step != ld.step) return false;
        const int64_t c = std::llabs(ScalarEvolution::constOffsetOf(st.start) -
                                     ScalarEvolution::constOffsetOf(ld.start));
        return c >= vectorBytes(st) && c >= vectorBytes(ld);
    };
    auto plainLoad = [&](const Instruction* in) -> const VecAccess* {
        auto it = accessOf.find(in);
        if (it == accessOf.end() || it->second->store || !it->second->affine || it->second->step == 0) return nullptr;
        if (std::find(p.hoisted.begin(), p.hoisted.end(), in) != p.hoisted.end()) return nullptr;
        return isMemLoad(in->op) ? it->second : nullptr;
    };
    for (size_t i = 0; i < p.body.size(); ++i) {
        const VecAccess* l2 = plainLoad(p.body[i]);
        if (!l2) continue;
        for (size_t j = i; j-- > 0;) {
            const Instruction* w = p.body[j];
            const VecAccess* l1 = plainLoad(w);
            if (l1 && l1->addr == l2->addr && w->op == p.body[i]->op && w->size == p.body[i]->size) {
                auto root = p.reloads.find(w);
                p.reloads[p.body[i]] = root == p.reloads.end() ? w : root->second;
                break;
            }
            if (!mayClobberMemory(w->op)) continue;
            auto st = accessOf.find(w);
            if (st == accessOf.end() || !st->second->store || !leaves(*st->second, *l2)) break;
        }
    }
    if (!p.reloads.empty()) p.notes.push_back(std::to_string(p.reloads.size()) + " reload(s) reuse a vector");
}

// The one predecessor of X's header outside X, which every entry to X passes; null when
// there are several.
CFGBlock* outsidePreheader(LoopInfo* X) {
    CFGBlock* ph = nullptr;
    for (CFGBlock* pred : X->header->predecessors) {
        if (X->contains(pred)) continue;
        if (ph) return nullptr;
        ph = pred;
    }
    return ph;
}

Instruction withSize(Instruction in, uint8_t size) {
    in.size = size;
    return in;
}

// A hoisted check's decision at its preheader, a byte: 1 when the entries' own checks must
// decide. One difference: the check itself, d in [dLo, dHi] as (d - dLo) <u (dHi - dLo + 1). A
// range: not both ends above dHi, nor both below dLo (d is affine over the trip, so every value
// lies between them).
VReg hoistedConflict(ScevExpander& exp, const OverlapCheck& c, const char* fnName) {
    CFGBlock* ph = outsidePreheader(c.out);
    const VReg lo = exp.expand(c.lo, ph);
    const VReg hi = c.hi == c.lo ? lo : exp.expand(c.hi, ph);
    if (lo == NO_REG || hi == NO_REG)
        throw std::logic_error(std::string("runLoopVectorizer (") + fnName + "): a hoisted check's difference did not expand at " +
                               blockId(ph) + " though the plan admitted it");
    InstrVec& ins = ph->irBlock->instructions;
    size_t at = insertPosBeforeTerminators(ins);
    auto put = [&](const Instruction& in) { ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(at++), in); };
    const VReg bit = exp.mint();
    if (lo == hi) {
        const VReg t = exp.mint();
        put(Instr::add_ri(t, lo, -c.dLo));
        put(Instr::cmp_ri(t, c.dHi - c.dLo + 1));
        put(Instr::setb_r(bit));
        return bit;
    }
    auto side = [&](int64_t edge, bool above) {   // both ends past `edge`
        const VReg x = exp.mint(), y = exp.mint(), both = exp.mint();
        put(Instr::cmp_ri(lo, edge));
        put(above ? Instr::setge_r(x) : Instr::setle_r(x));
        put(Instr::cmp_ri(hi, edge));
        put(above ? Instr::setge_r(y) : Instr::setle_r(y));
        put(withSize(Instr::and_rr(both, x, y), 1));
        return both;
    };
    const VReg up = side(c.dHi + 1, true);
    const VReg down = side(c.dLo - 1, false);
    const VReg clear = exp.mint();
    put(withSize(Instr::or_rr(clear, up, down), 1));
    put(withSize(Instr::xor_ri(bit, clear, 1), 1));
    return bit;
}

// VecPlan::hoistedChecks. Each check's d = baseA - baseB is walked out of the enclosing loops,
// the parent first, while it is decided at the next one's preheader: d linear in that loop X,
// its value at iteration 0 the same as at iteration 1 (d does not move in X: the two bases
// advance together, their difference the arrays' distance) -- or, once only, moving by an
// invariant step over X's trip, where its first and last values bound every one (a stream
// against an array the rows pass). LLVM makes the first a diff check its expander hoists and
// widens the second's ranges over the outer loop (tryToCreateDiffCheck, expandBounds).
// Substituting iterations, not subtracting, is what cancels the row terms: SCEV keeps
// `({0,+,1}<X> + 1) * ld * 8` as a product, so a plain difference of two rows keeps both.
void PlanRun::planHoistedChecks() {
    static const bool hoist = kLoopVecHoistChecks.asBool();
    if (!hoist || !declines.empty() || p.checks.empty() || !L->parent) return;
    const Scev* zero = sev.getConstant(0);
    auto fixedIn = [&](const Scev* s, LoopInfo* X) -> const Scev* {   // s's value in X, or null
        const Scev* step = sev.stepIn(s, X);
        return step && step->kind == ScevKind::Constant && step->constVal == 0 ? sev.atIteration(s, X, zero) : nullptr;
    };
    for (OverlapCheck& c : p.checks) {
        const Scev* lo = sev.getMinus(c.baseA, c.baseB);
        const Scev* hi = lo;
        for (LoopInfo* X = L->parent; X; X = X->parent) {
            CFGBlock* ph = outsidePreheader(X);
            if (!ph) break;
            const Scev* nlo = fixedIn(lo, X);
            const Scev* nhi = lo == hi ? nlo : fixedIn(hi, X);
            if (lo == hi && !nlo && sev.isLinearIn(lo, X)) {   // moving in X: its range
                const Scev* btc = sev.getBackedgeTakenCount(X);
                if (btc && sev.isLoopInvariant(btc, X)) {
                    nlo = sev.atIteration(lo, X, zero);
                    nhi = nlo ? sev.atIteration(lo, X, btc) : nullptr;
                }
            }
            if (!nlo || !nhi || !sev.isLoopInvariant(nlo, X) || !sev.isLoopInvariant(nhi, X) ||
                !exp.canExpand(nlo, ph) || !exp.canExpand(nhi, ph))
                break;
            lo = nlo;
            hi = nhi;
            c.out = X;
            ++c.loops;
        }
        if (c.out) {
            c.lo = lo;
            c.hi = hi;
        }
    }
    auto mid = std::stable_partition(p.checks.begin(), p.checks.end(),
                                     [](const OverlapCheck& c) { return c.out != nullptr; });
    p.hoistedChecks = static_cast<size_t>(mid - p.checks.begin());
    if (p.hoistedChecks == 0) return;
    int fewest = INT32_MAX;
    for (size_t k = 0; k < p.hoistedChecks; ++k)
        if (p.checks[k].loops < fewest) {
            fewest = p.checks[k].loops;
            p.flagOut = p.checks[k].out;
        }
    notes.push_back((p.hoistedChecks == p.checks.size()
                         ? std::string("every overlap check")
                         : std::to_string(p.hoistedChecks) + " of " + std::to_string(p.checks.size()) +
                               " overlap checks") +
                    " decided out of " + std::to_string(fewest) + (fewest == 1 ? " loop" : " loops"));
}

// VecPlan::merged. Two pointers into different objects lie further apart than any of the distances
// their accesses conflict at: one range over all of those passes on every entry, where a pair of
// structs asked once for each pair of fields (a robots tree pass, 31 checks an entry of an
// eight-lane loop). Two places in one object do lie between those distances -- two rows of a table
// read there and written in another -- so their ranges stay as they are.
void PlanRun::mergeChecks() {
    static const bool on = kLoopVecMergeChecks.asBool();
    if (!on || !declines.empty()) return;
    size_t ranges = 0;
    for (size_t k = 0; k < p.checks.size();) {
        const OverlapCheck& c = p.checks[k];
        VecPlan::MergedCheck m{k, 1, c.dLo, c.dHi};
        // The hoisted checks are skipped as a whole: a run ends with them.
        const size_t end = k < p.hoistedChecks ? p.hoistedChecks : p.checks.size();
        while (k + m.count < end && p.checks[k + m.count].baseA == c.baseA && p.checks[k + m.count].baseB == c.baseB) {
            m.dLo = std::min(m.dLo, p.checks[k + m.count].dLo);
            m.dHi = std::max(m.dHi, p.checks[k + m.count].dHi);
            ++m.count;
        }
        k += m.count;
        if (m.count < 2 || shareBase(c.baseA, c.baseB) || !fitsSigned(-m.dLo, 4) || !fitsSigned(m.dHi - m.dLo + 1, 4)) continue;
        ranges += m.count;
        p.merged.push_back(m);
    }
    if (!p.merged.empty())
        notes.push_back(std::to_string(ranges) + " overlap checks asked as " + std::to_string(p.merged.size()) + " first");
}

void PlanRun::checkExpansions() {
    if (shapeOk)
        for (const OverlapCheck& c : p.checks)
            if (!exp.canExpand(c.baseA, p.iv.preheader) || !exp.canExpand(c.baseB, p.iv.preheader)) {
                declines.push_back("a check base does not expand at the preheader (" +
                                   sev.str(c.baseA) + " vs " + sev.str(c.baseB) + ")");
                break;
            }
    if (shapeOk)
        for (const VecPlan::PointCheck& c : p.pointChecks)
            if (!exp.canExpand(c.point, p.iv.preheader) || !exp.canExpand(c.start, p.iv.preheader)) {
                declines.push_back("an invariant address or stream start does not expand at the preheader (" +
                                   sev.str(c.point) + " vs " + sev.str(c.start) + ")");
                break;
            }
    if (shapeOk && !p.early.sentinel)
        for (const VecPlan::NarrowIndex& nx : p.narrow)
            if (!exp.canExpand(nx.start, p.iv.preheader)) {
                declines.push_back("a checked value's start does not expand at the preheader (" + sev.str(nx.start) + ")");
                break;
            }
    // Find-first: the read streams, whose 32-byte phases the vector loop's entry compares.
    if (shapeOk && p.early.cmp) {
        for (const VecAccess& a : accesses)
            if (a.affine && a.step != 0 && std::find(p.early.streams.begin(), p.early.streams.end(), a.start) ==
                                               p.early.streams.end())
                p.early.streams.push_back(a.start);
        for (const Scev* s : p.early.streams)
            if (!exp.canExpand(s, p.iv.preheader))
                declines.push_back("a find-first stream's start does not expand at the preheader (" + sev.str(s) + ")");
        if (p.early.streams.empty()) declines.push_back("a find-first loop that reads no stream");
    }
}

VecPlan planLoop(CFG& cfg, ScalarEvolution& sev, ScevExpander& exp, LoopInfo* L,
                 const DefBlockMap& defBlk, const DefInstrMap& defIns,
                 const ConstDefIndex& constDefs, const MentionIndex& mentions,
                 const VRegSet& usedAnywhere, bool pairsFirst, const ZmmRemainder* epilogue,
                 const std::function<const MemorySSAResult&()>& memorySsa) {
    std::optional<PlanRun> built;
    { CFG_PASS_TIME("LoopVec::P.Construct"); built.emplace(cfg, sev, exp, L, defBlk, defIns, constDefs, mentions, usedAnywhere); }
    PlanRun& run = *built;
    run.pairsFirst = pairsFirst;
    run.epilogue = epilogue;
    run.memorySsa = memorySsa;
    // Each step timed under its own name: planLoop took 66 ms a loop in blas.sgemv (2026-11-19)
    // and one row could not say which step.
    { CFG_PASS_TIME("LoopVec::P.findShape"); run.findShape(); }
    { CFG_PASS_TIME("LoopVec::P.planBody"); run.planBody(); }
    { CFG_PASS_TIME("LoopVec::P.planPhis"); run.planPhis(); }
    { CFG_PASS_TIME("LoopVec::P.planLiveOuts"); run.planLiveOuts(); }
    { CFG_PASS_TIME("LoopVec::P.scanAccesses"); run.scanAccesses(); }
    { CFG_PASS_TIME("LoopVec::P.planWideIvExts"); run.planWideIvExts(); }
    { CFG_PASS_TIME("LoopVec::P.indexBody"); run.indexBody(); }
    { CFG_PASS_TIME("LoopVec::P.groupStrided"); run.groupStrided(); }
    { CFG_PASS_TIME("LoopVec::P.planCounts"); run.planCounts(); }
    { CFG_PASS_TIME("LoopVec::P.chooseLaneType"); run.chooseLaneType(); }
    { CFG_PASS_TIME("LoopVec::P.noteCountFeeds"); run.noteCountFeeds(); }
    { CFG_PASS_TIME("LoopVec::P.markBitLanes"); run.markBitLanes(); }
    { CFG_PASS_TIME("LoopVec::P.checkSentinelNarrow"); run.checkSentinelNarrow(); }
    { CFG_PASS_TIME("LoopVec::P.planGroupedAndDescending"); run.planGroupedAndDescending(); }
    { CFG_PASS_TIME("LoopVec::P.planInvariantPoints"); run.planInvariantPoints(); }
    { CFG_PASS_TIME("LoopVec::P.checkReductionTypes"); run.checkReductionTypes(); }
    if (run.p.intLanes) {
        CFG_PASS_TIME("LoopVec::P.intLanes");
        run.growLaneData();
        run.checkLaneReaders();
        run.checkLaneStores();
    }
    { CFG_PASS_TIME("LoopVec::P.planGathers"); run.planGathers(); }
    { CFG_PASS_TIME("LoopVec::P.planFlatMaps"); run.planFlatMaps(); }
    { CFG_PASS_TIME("LoopVec::P.planInterleaves"); run.planInterleaves(); }
    { CFG_PASS_TIME("LoopVec::P.planEarlyExit"); run.planEarlyExit(); }
    { CFG_PASS_TIME("LoopVec::P.planBranches"); run.planBranches(); }
    { CFG_PASS_TIME("LoopVec::P.checkCounts"); run.checkCounts(); }
    { CFG_PASS_TIME("LoopVec::P.checkFilter"); run.checkFilter(); }
    { CFG_PASS_TIME("LoopVec::P.checkF32Accesses"); run.checkF32Accesses(); }
    { CFG_PASS_TIME("LoopVec::P.chooseVectorWidth"); run.chooseVectorWidth(); }
    { CFG_PASS_TIME("LoopVec::P.checkDependences"); run.checkDependences(); }
    { CFG_PASS_TIME("LoopVec::P.planFilterChecks"); run.planFilterChecks(); }
    { CFG_PASS_TIME("LoopVec::P.choosePartCount"); run.choosePartCount(); }
    { CFG_PASS_TIME("LoopVec::P.settleChecks"); run.settleChecks(); }
    { CFG_PASS_TIME("LoopVec::P.capChecksByTrip"); run.capChecksByTrip(); }
    { CFG_PASS_TIME("LoopVec::P.dropProvedChecks"); run.dropProvedChecks(); }
    { CFG_PASS_TIME("LoopVec::P.planLoadReuse"); run.planLoadReuse(); }
    { CFG_PASS_TIME("LoopVec::P.planHoistedChecks"); run.planHoistedChecks(); }
    { CFG_PASS_TIME("LoopVec::P.mergeChecks"); run.mergeChecks(); }
    { CFG_PASS_TIME("LoopVec::P.checkExpansions"); run.checkExpansions(); }
    return std::move(run.p);
}

static void reportPlan(const Function& fn, ScalarEvolution& sev, const VecPlan& p) {
    std::vector<std::string> checks;
    for (const OverlapCheck& c : p.checks)
        checks.push_back(sev.str(c.baseA) + " vs " + sev.str(c.baseB) + " (d not in [" +
                         std::to_string(c.dLo) + ", " + std::to_string(c.dHi) + "])");
    for (const VecPlan::NarrowGuard& g : p.narrowGuards)
        checks.push_back("v" + std::to_string(static_cast<int>(g.reg.num())) + " in the byte's range at width " +
                         std::to_string(g.width));
    for (const VecPlan::PointCheck& c : p.pointChecks)
        checks.push_back(sev.str(c.point) +
                         (c.pointStep ? " (a stream of step " + std::to_string(c.pointStep) + ")" : std::string()) +
                         " outside the stream from " + sev.str(c.start) + " (step " + std::to_string(c.step) + ")");
    for (VReg s : p.unitStrides)
        checks.push_back("v" + std::to_string(static_cast<int>(s.num())) + " == 1 (a runtime stride, speculated unit)");
    for (const VecPlan::GatherScan& s : p.gatherScans)
        for (const auto& [start, step] : s.stores)
            checks.push_back("what " + renderInstr(*p.gathers[s.gather].load) + " reads (offsets scanned from " +
                             sev.str(s.idxStart) + ") outside the store stream from " + sev.str(start) +
                             " (step " + std::to_string(step) + ")");
    LoopVecReport report{fn.name.c_str(), blockId(p.L->header), LoopVecVerdict::Decline, 0,
                         p.declines, checks, p.notes};
    std::string verdict;
    if (!p.declines.empty()) {
        verdict = "DECLINE";
    } else {
        report.verdict = checks.empty() ? LoopVecVerdict::Widen : LoopVecVerdict::WidenWithCheck;
        report.vf = p.vf;
        verdict = std::string(checks.empty() ? "WIDEN " : "WIDEN-WITH-CHECK ") +
                  (p.intLanes ? (p.narrowLanes() ? (p.narrowSigned ? "i" : "u") : "i") + std::to_string(8 * p.intBytes)
                              : (p.f64 ? "f64" : p.pairF64 ? "f32 (f64 pairs)" : "f32")) +
                  " VF " + std::to_string(p.vf) + (p.parts > 1 ? " x" + std::to_string(p.parts) + " parts" : "");
    }
    {
        std::lock_guard<std::mutex> lock(g_loopVecReportsMu);
        g_loopVecReports.push_back(std::move(report));
    }
    // One write per loop, so a parallel compile's workers never interleave inside it.
    std::string out = "[LoopVec] " + std::string(fn.name.c_str()) + " " + blockId(p.L->header) +
                      ": " + verdict + "\n";
    for (const std::string& r : p.declines) out += "[LoopVec]     decline: " + r + "\n";
    for (const std::string& c : checks)     out += "[LoopVec]     overlap check: " + c + "\n";
    for (const std::string& n : p.notes)    out += "[LoopVec]     note: " + n + "\n";
    // What the trip decisions read: the IV's init and bound as the analysis resolved them.
    const AffineIV& iv = p.iv;
    out += "[LoopVec]     iv: init " +
           (iv.initIsConst ? std::to_string(iv.initConst) : "v" + std::to_string(static_cast<int>(iv.ivInit.num()))) +
           ", bound " +
           (iv.boundIsConst ? std::to_string(iv.boundConst)
                            : "v" + std::to_string(static_cast<int>(iv.boundReg.num())) +
                                  (iv.boundResolvesToConst ? " = " + std::to_string(iv.boundResolvedConst) : "")) +
           ", step " + std::to_string(iv.step) + ", cmp " + std::to_string(iv.cmpKind) + ", constant trip " +
           std::to_string(constantTrip(iv)) + "\n";
    fputs(out.c_str(), stderr);
}

// The values expanded into a plan's preheader, before any block is built.
struct VecExpanded {
    std::vector<std::pair<VReg, VReg>> bases;  // per check, baseA and baseB
    VReg hoistFlag = NO_REG;                   // nonzero when a hoisted check may conflict
    std::vector<std::pair<VReg, VReg>> points; // per point check, the address and the stream start
    std::vector<VReg> streams;                 // find-first: each read stream's address at `init`
    std::vector<VReg> narrowStarts;            // per narrow index, its value at `init`
    std::vector<VReg> movedStarts;             // per moved value, the same; NO_REG where it does not expand
    // per gather scan, the index stream's start and each store stream's
    std::vector<std::pair<VReg, std::vector<VReg>>> gatherScans;
};

// The trip and its vector part, into `c0`: `bound - init` (+1 for `<=`) read unsigned at
// the compare's width, and `vtrip` the iterations the vector loop runs -- whole vectors
// (`trip & -VF`), or, for a hand-unrolled body, the trip rounded UP to whole groups (the
// source's last iteration runs every lane of its group whatever the bound). `leaveOne`: whole
// vectors of `trip - 1`, so at least one iteration is the scalar loop's (a flat sum with gaps
// reads its last group's gap, which only a later iteration's access keeps in bounds).
// A constant trip (constantTrip) is two constants, so the vector loop's trip is one scalar
// evolution can read: the unroller then sees it exact and unrolls by a divisor of it, with no
// remainder loop.
struct VectorTrip {
    VReg trip, vtrip;
    int64_t tripConst, vtripConst;   // their values when constants, else -1
};
// The vector loop's iterations of a constant trip T (as emitVectorTrip's arguments).
static int64_t constantVectorTrip(const AffineIV& iv, int64_t T, int vf, bool roundUp, bool leaveOne) {
    const int64_t m = -static_cast<int64_t>(vf);
    return roundUp ? ((T + iv.step - 1) & m) : leaveOne ? ((T - 1) & m) : (T & m);
}
static VectorTrip emitVectorTrip(ScevExpander& exp, const AffineIV& iv, VReg bound,
                                 int vf, bool roundUp, bool leaveOne, InstrVec& c0) {
    if (const int64_t T = constantTrip(iv); T > 0) {
        const int64_t vt = constantVectorTrip(iv, T, vf, roundUp, leaveOne);
        const VReg trip = exp.mint(), vtrip = exp.mint();
        c0.push_back(Instr::mov_ri(trip, T));
        c0.push_back(Instr::mov_ri(vtrip, vt));
        CFG_DEBUG_PRINT("LoopVec", "  constant trip %lld: trip v%u and vtrip v%u = %lld (%d a vector iteration) as constants\n",
                        static_cast<long long>(T), static_cast<unsigned>(trip.num()), static_cast<unsigned>(vtrip.num()),
                        static_cast<long long>(vt), vf);
        return {trip, vtrip, T, vt};
    }
    VReg trip = exp.mint();
    // Descending (step -1, a `>` / `>=` latch): `init - bound`.
    const bool down = iv.step < 0;
    c0.push_back(down ? Instr::sub_rr(trip, iv.ivInit, bound) : Instr::sub_rr(trip, bound, iv.ivInit));
    if (iv.cmpKind == 1 || iv.cmpKind == 3) {   // <= or >=
        const VReg t = exp.mint();
        c0.push_back(Instr::add_ri(t, trip, 1));
        trip = t;
    }
    if (iv.cmpWidth < 8) {
        const VReg t = exp.mint();
        Instruction z{Op::MOVX_RR};   // zero-extend from the compare's width
        z.rd = t;
        z.rs1 = trip;
        z.size = iv.cmpWidth;
        c0.push_back(z);
        trip = t;
    }
    const VReg vtrip = exp.mint();
    if (roundUp) {
        const VReg up = exp.mint();
        c0.push_back(Instr::add_ri(up, trip, iv.step - 1));
        c0.push_back(Instr::and_ri(vtrip, up, -static_cast<int64_t>(vf)));
    } else if (leaveOne) {
        const VReg less = exp.mint();
        c0.push_back(Instr::sub_ri(less, trip, 1));
        c0.push_back(Instr::and_ri(vtrip, less, -static_cast<int64_t>(vf)));
    } else {
        c0.push_back(Instr::and_ri(vtrip, trip, -static_cast<int64_t>(vf)));
    }
    return {trip, vtrip, -1, -1};
}

// `rd = init + n` (`init - n` counting down), the IV's value `n` iterations in: one constant
// when both are, so the loop it bounds is one the full unroller's affine recognition reads as
// constant-trip (it resolves a bound through copies, not arithmetic).
static Instruction ivAfter(VReg rd, const AffineIV& iv, VReg n, int64_t nConst, bool down, uint8_t size) {
    if (iv.initIsConst && nConst >= 0)
        return withSize(Instr::mov_ri(rd, down ? iv.initConst - nConst : iv.initConst + nConst), size);
    return withSize(down ? Instr::sub_rr(rd, iv.ivInit, n) : Instr::add_rr(rd, iv.ivInit, n), size);
}

// Build the vector loop beside the scalar one:
//
//   P  : ... ; jmp VCM / VC0                  (the check bases expanded here)
//   VCM: (<= only) bound == the width's maximum -> SP
//   VC0: trip = zext_w(bound - init (+1 for <=)) ; vtrip = trip & -VF ; vtrip == 0 -> SP
//   VCk: one runtime overlap check each ; overlap -> SP
//   VP : the body's invariant code and broadcasts ; vend = init + vtrip ; jmp VB
//   VB : viv = phi(init, vnext) ; the body, packed ; vnext = viv + VF ; vnext < vend -> VB
//   VM : vzeroupper ; vtrip == trip -> exit ; else SP
//   SP : resume = phi(init from every VC, vend from VM) ; jmp header
//
// The scalar loop is both the remainder and the fallback: its IV enters at `resume`,
// so nothing of it is copied. Edges change only through terminators and phi fixups;
// the caller rebuilds the edges once every loop is built.
// Whether a vector loop's exits clean the upper halves (VZEROUPPER): only when code in the
// function stays legacy-SSE in a ymm region -- an FP loop's own scalar loop, kept as the
// remainder, among it. Otherwise the VZEROUPPER only forces every 32-byte value live across
// it through memory (countdown_iv's lane ramp, hoisted out of the enclosing loop, stored
// and reloaded around it every row), and the ymm finalize's, before each call and return,
// is all the function needs, as LLVM's X86VZeroUpper places it. Asked before any loop is
// widened: what the vectorizer itself emits is VEX, or a move the finalize gives a twin.
static bool exitsCleanUpper(const CFG& cfg) {
    const Instruction* legacy = firstStayingLegacyInYmm(cfg);
    if (legacy)
        CFG_DEBUG_PRINT("LoopVec", "%s: vector exits clean the upper halves, for %s\n",
                        cfg.function->name.c_str(), renderInstr(*legacy).c_str());
    else
        CFG_DEBUG_PRINT("LoopVec", "%s: no legacy-SSE op stays, vector exits leave the upper halves\n",
                        cfg.function->name.c_str());
    return legacy != nullptr;
}

// One widenLoop's working state: the plan and expansion it reads, the blocks it builds and the
// values its phases hand one another. run() calls the phases in order.
struct WidenRun {
    CFG& cfg;
    ScevExpander& exp;
    const VecPlan& p;
    const VecExpanded& expanded;
    const DefBlockMap& defBlk;
    const DefInstrMap& defIns;
    const bool cleanUpper;
    std::vector<PhiFixup>& fixups;
    FlatSet<const BasicBlock*>& bodies;
    WidenUses& wu;

    WidenRun(CFG& cfg_, ScevExpander& exp_, const VecPlan& p_, const VecExpanded& expanded_,
             const DefBlockMap& defBlk_, const DefInstrMap& defIns_, bool cleanUpper_,
             std::vector<PhiFixup>& fixups_, FlatSet<const BasicBlock*>& bodies_, WidenUses& wu_)
        : cfg(cfg_), exp(exp_), p(p_), expanded(expanded_), defBlk(defBlk_), defIns(defIns_), cleanUpper(cleanUpper_),
          fixups(fixups_), bodies(bodies_), wu(wu_) {}

    const size_t firstNew = cfg.blocks.size();   // the blocks this widen makes start here
    const AffineIV& iv = p.iv;
    LoopInfo* L = p.L;
    BasicBlock* H = iv.header->irBlock;
    BasicBlock* P = iv.preheader->irBlock;
    BasicBlock* E = iv.exit->irBlock;
    const Function& fn = *cfg.function;
    const Instruction& ivPhi = H->instructions[iv.ivPhiIdx];
    const uint8_t W = p.vecBytes;
    // Half the loop's vector: an f64 loop's half-width elements -- its floats (halfF32), the
    // dwords an extending load gives a convert to doubles -- one per double lane.
    const uint8_t HW = W / 2;
    const int eb = p.intLanes ? p.intBytes : (p.f64 ? 8 : 4);
    const uint8_t ivSize = p.advance ? p.advance->size : 8;
    const bool w4 = p.intBytes == 4;

    // ---- the blocks ----
    int64_t headroom = 0;
    std::vector<BasicBlock*> vcs;
    BasicBlock* VCE = nullptr;   // the continue test on `init` (emitEntryCheck)
    // Per overlap check, its block in `vcs` and the block the chain enters it by (a merged range's
    // ahead of the first it covers); overlapEntry ends with the block past them all.
    std::vector<size_t> overlapAt, overlapEntry;
    size_t firstOverlap = 0, firstPoint = 0, firstStride = 0, firstNarrow = 0, firstGuard = 0, wrapCheck = 0,
           firstScan = 0;
    BasicBlock* VC0 = nullptr;
    BasicBlock* VP = nullptr;
    // VB is the block the body is emitted into: the loop's header VH, then, past a lane call,
    // its lanes' blocks; VT closes the loop -- VH, or with lane calls a block of its own.
    BasicBlock* VB = nullptr;
    BasicBlock* VH = nullptr;
    BasicBlock* VT = nullptr;
    BasicBlock* VM = nullptr;
    BasicBlock* SP = nullptr;
    BasicBlock* SF = nullptr;          // where a failed check goes: SP, or a zmm loop's own block before
                                       // it (ZmmRemainder::unproved)
    bool zeroTripAtVP = false;         // VP tests the zero vector trip, past the checks
    BasicBlock* VL = nullptr;
    BasicBlock* EXC = nullptr;
    BasicBlock* EX = nullptr;
    BasicBlock* EXW = nullptr;
    BasicBlock* VBE = nullptr;
    BasicBlock* VGE = nullptr;
    // ---- the masked tail (loop-vectorize-masked-tail) ----
    // The elements the vector loop leaves, and a trip shorter than one vector iteration, run as
    // masked vector iterations (GCC's masked epilogue): TC asks whether any are left, each
    // TBs[j] runs VF of them under the k mask `bzhi(-1, left)` -- its loads zero-masked, its
    // stores masked, each sum's update merge-masked -- and the next runs if any are still left.
    // There are `parts` of them, straight-line: what the vector loop leaves is under VF * parts.
    // VM then has the whole trip; the scalar loop stays the overlap checks' fallback. `tailPlanned`: the plan's shape takes one, so VP
    // (not VC0) tests the zero vector trip; `maskedTail`: the emitted body takes one too
    // (snapshotTail), else VP's zero-trip test enters the scalar loop.
    bool tailPlanned = false;
    bool maskedTail = false;
    // ---- the full-vector tail (loop-vectorize-full-tail) ----
    // Where no masked tail runs (AVX2, or masked tails off), a map of several parts leaves up to
    // VF * parts - 1 elements: as many whole vectors of them as there are run one part at a time
    // (LLVM's epilogue vectorization at the main loop's VF without its parts) -- TC asks whether a
    // whole vector is left, each TBs[j] runs one unmasked -- and fewer than VF go on to the scalar
    // loop, which resumes where the tail stopped (`tailResume`, VM's first phi). A map's parts
    // admit no sum, arm or carried value (choosePartCount), so the copy needs no mask or merge.
    // `fullTailPlanned`: this is the tail the plan takes; `fullTail`: the body was snapshotted.
    bool fullTailPlanned = false;
    bool fullTail = false;
    VReg tailResume = NO_REG;
    bool anyTail() const { return maskedTail || fullTail; }
    BasicBlock* TX = nullptr;          // VB's own exit: the IV and sums in loop-closed phis,
                                       // the form the unroller interleaving VB takes them in
    BasicBlock* TC = nullptr;
    std::vector<BasicBlock*> TBs;
    // The full tail's last step, half a vector: THC asks whether VF / 2 elements are left, TH runs
    // the one-part body at half its width. Null where it is not built (halfTailFits).
    BasicBlock* THC = nullptr;
    BasicBlock* TH = nullptr;
    VReg tend = NO_REG;                // init + trip: where the tail ends
    // The body's blocks in the order they were emitted (VH first, each branched-over arm and its
    // join, VT last): an order in which every value is made before a non-phi reads it.
    std::vector<BasicBlock*> bodyOrder;
    std::vector<InstrVec> tailBlocks;  // their one-part instructions (VH's past its phis)
    std::vector<VReg> tailAccPhi;      // each sum's accumulator phi in the vector body
    std::vector<std::pair<size_t, size_t>> tailUpdate;   // each sum's update: block, index in it
    std::vector<bool> tailSwap;        // ... whose operands swap to put the sum in rs1
    std::vector<BasicBlock*> TBEnds;   // masked iteration j's last block: its edge to VM
    std::vector<VReg> tcAcc;           // each sum entering the tail (TC's phi)
    std::vector<std::vector<VReg>> tbAccAfter;   // ... and after masked iteration j (TBs[j])
    bool e4 = false;
    bool sentinel = false;
    int64_t wrapLo = 0, wrapHi = 0;   // the IV's range at its width, where it wraps
    // A bounded find-first loop: the width its window starts are computed at (the `vec.check.max`
    // guard's width), the smallest value of that width, and the guard on `init` when it is
    // not a constant that fits.
    uint8_t guardWidth = 0;
    int64_t findLo = 0;
    bool findLowGuard = false;
    size_t findLowCheck = 0;

    // ---- the entry check ----
    VReg bound = NO_REG;
    VReg trip = NO_REG, vtrip = NO_REG;
    int64_t tripConst = -1, vtripConst = -1;   // VectorTrip's
    VReg w0 = NO_REG;
    VReg w0Off = NO_REG;

    // ---- the vector body ----
    int findGroup = 0;
    bool windowGroups = false;
    VReg wm = NO_REG;
    VReg viv = NO_REG, vnext = NO_REG, vend = NO_REG;
    // `ext(viv)` at the top of the body, zero- [0] and sign- [1] extended, for VecPlan::wideIvExt.
    VReg wideViv[2] = {NO_REG, NO_REG};
    VRegMap<VReg> M;
    VRegSet vec;              // scalar names whose counterpart is a vector
    VRegMap<VReg> bcast;      // scalar uniform value -> its broadcast
    InstrVec ph;
    int laneBytes = 0;
    bool wideLanes = false;
    FlatMap<int64_t, VReg> constSplat;
    VRegMap<VReg> flippedSplat;   // a value's broadcast -> it with every sign bit flipped (in VP)
    // A table permute's table address (VecPlan::Gather::perm), made in VP once per (module,
    // offset of element 0).
    std::map<std::pair<uint32_t, int64_t>, VReg> permTables;
    std::map<std::pair<VReg, int32_t>, VReg> permTableRegs;   // permTableReg's, by address and displacement
    // halfF32's half-width vectors: the scalar names whose vector is four floats, and the
    // splats of float constants and uniform floats (constSplat's and bcast's at 16 bytes).
    VRegSet halfVec;
    FlatMap<int64_t, VReg> constSplatHalf;
    VRegMap<VReg> bcastHalf;
    // pairF64's doubles: the scalar names whose vector is a pair (M holds lanes 0-3, pairHi lanes
    // 4-7), the 8-byte splats of double constants and uniform doubles, and each dword mask as
    // its two qword masks.
    VRegSet pairVec;
    VRegMap<VReg> pairHi;
    FlatMap<int64_t, VReg> constSplatPair;
    VRegMap<VReg> bcastPair;
    VRegMap<std::pair<VReg, VReg>> pairMasks;
    std::map<std::pair<int64_t, int>, VReg> laneOffsets;
    VReg bswapCtl = NO_REG;
    std::vector<VReg> vacc, identity;
    VRegSet scalarSum;
    std::vector<VReg> vind, indStart;
    std::vector<int64_t> indStep;
    std::vector<VReg> vaccHi = std::vector<VReg>(p.reductions.size(), NO_REG);
    std::vector<VReg> wideLo = std::vector<VReg>(p.reductions.size(), NO_REG);
    std::vector<VReg> wideHi = std::vector<VReg>(p.reductions.size(), NO_REG);
    std::vector<VReg> hiNext = std::vector<VReg>(p.reductions.size(), NO_REG);
    std::vector<int> vaccHiIdx = std::vector<int>(p.reductions.size(), -1);
    VReg ivLanesVec = NO_REG, ivLanesStart = NO_REG;
    int ivLanesIdx = -1;
    VRegMap<VReg> ivVectors;
    // The moved values whose lanes are a counter (movedLanesOf), their phis put into VH and
    // stepped by finishBody.
    struct MovedCounter {
        const Scev* start;
        int64_t step;
        int bytes;
        VReg phi, first, delta;
    };
    std::vector<MovedCounter> movedCounters;
    // Integer selects: the lane flags of the last flag writer that read lane data (planLoop
    // declined a select on any other), and the masks built from them so far.
    struct LaneFlagState {
        LaneFlags kind;
        VReg a, b;                 // a compare's operands, or the test's / result's vector
                                   // (and for a `neg` result, b its source: the abs idiom)
        uint8_t width;             // the flag writer's operand width
        bool bConst = false;       // a compare's b is the constant `bImm` (its immediate)
        int64_t bImm = 0;
        const Instruction* fpCmp = nullptr;   // Fp: the compare, whose operands each mask reads
        bool narrowSx = false;     // a narrow compare at a wider width: its lanes sign-extended (narrowCmpSx)
    };
    LaneFlagState flags{LaneFlags::Cmp, NO_REG, NO_REG, 0};
    std::map<LaneMask, VReg> masks;
    std::map<AvxPred, VReg> fpMasks;   // Fp flags' masks by predicate, made where first read
    // Predicated bodies (VecPlan::Predicate): each branch's lanes, made at its compare -- those its Jcc sends to
    // `taken`, and the fall side's as their complement where first read -- then, each made where
    // first read and kept, an edge's mask (its source's AND its side's lanes) and a block's (the
    // OR of its in-edges'); a block every lane runs has none. Its stores, loads and calls read
    // them; a block's phis are blends over its in-edges' masks, made at the block's start.
    // A branch a window region tests (VecPlan::Region::window) has its lanes made where first read,
    // from the compare's flags as they stood (`flags`, `mask`, `swap`): a vector iteration that
    // branches over the region makes none. `value` is the t its vptest reads.
    struct BranchLanes {
        VReg taken = NO_REG;
        VReg fall = NO_REG;
        bool lazy = false;
        LaneFlagState flags{LaneFlags::Cmp, NO_REG, NO_REG, 0};
        LaneMask mask = LaneMask::Eq;
        bool swap = false;
        VReg value = NO_REG;
    };
    std::vector<BranchLanes> branchLanes = std::vector<BranchLanes>(p.pred.branches.size());
    std::vector<std::vector<VReg>> edgeMasks;
    std::vector<VReg> blockMasks;
    // A branch side's lanes within given lanes (sideWithinMask), keyed by those lanes and the side.
    std::map<std::tuple<VReg, int, bool>, VReg> withinCache;
    VRegMap<VReg> halfMasks;   // a mask's four qwords as four dwords
    // Each branched-over region being emitted (VecPlan::Region::skip), outermost first: the block
    // that branched, the join after it, and every cache whose values live in the blocks before it,
    // restored on leaving -- what the region made does not reach on, but for what its exit's
    // blends read, joined with zero on the edge around it.
    struct RegionFrame {
        int region;
        BasicBlock* from;
        BasicBlock* join;
        std::map<LaneMask, VReg> masks;
        VRegMap<VReg> halfMasks;
        VRegMap<std::pair<VReg, VReg>> pairMasks;
        FlatMap<int64_t, VReg> constSplat, constSplatHalf, constSplatPair;
        VRegMap<VReg> bcast, bcastHalf, bcastPair, ivVectors;
        std::vector<BranchLanes> branchLanes;
        std::vector<std::vector<VReg>> edgeMasks;
        std::vector<VReg> blockMasks;
        std::map<std::tuple<VReg, int, bool>, VReg> withinCache;
        // The blends the region completes (completesIn): each blend, its other value's vector made
        // before the branch (a double pair's lanes 4-7 in `otherHi`), its width, and which of the
        // phi's values the region gives.
        struct Completes { size_t blend; VReg other; VReg otherHi; bool half; bool pair; size_t mine; };
        std::vector<Completes> completes;
        // The zero vector its join takes from the edge around it, made before the branch: a
        // splat made at the region's end sits inside a region enclosing it, which that edge
        // does not pass through.
        VReg aroundZero = NO_REG;
    };
    std::vector<RegionFrame> regionStack;
    std::vector<bool> blendDone = std::vector<bool>(p.pred.blends.size(), false);
    VReg zeroHalf = NO_REG;   // four float zeros, a half-width join's value around its region (halfZero)
    VRegMap<VReg> uniformMasks;   // a mask from outside the loop -> its lanes (maskOf)
    VReg zeroMask = NO_REG;   // a k register of no lane (maskZero), made in VP
    VReg laneOnesMask = NO_REG;   // a k register of every lane (laneOnes), made in VP
    // Each merge group's blended leaves (made at its representative's first instruction), and the
    // map vectorOf reads first while the representative's instructions are emitted.
    std::vector<VRegMap<VReg>> groupLeaves =
        std::vector<VRegMap<VReg>>(p.pred.groups.size());
    std::vector<bool> groupLeavesMade = std::vector<bool>(p.pred.groups.size(), false);
    const VRegMap<VReg>* leafSubst = nullptr;
    const FlatSet<const Instruction*>* leafNodes = nullptr;
    VReg exitMask = NO_REG;
    // A sum kept in memory: its start loaded once in VP (the address is invariant code VP
    // already holds), its store left to VM, which writes the total.
    std::vector<VReg> memStart = std::vector<VReg>(p.reductions.size(), NO_REG);
    // Each gather by its load, and the address ops it drops.
    FlatMap<const Instruction*, const VecPlan::Gather*> gatherAt;
    FlatSet<const Instruction*> gatherAddr;
    FlatMap<const VecPlan::Interleave*, size_t> storeSeen;   // a store group's members seen
    std::vector<std::pair<const Instruction*, int>> schedule;
    std::map<std::vector<VReg>, VReg> mapBlends;
    size_t mapLoadGroups = 0;
    bool mapLoadsFirst = false;
    FlatMap<size_t, std::vector<VReg>> mapLoaded;   // group -> each chunk's vector
    VReg flatAcc = NO_REG;
    // The lanes a compare sends each way: a find-first exit, or a branch's taken side (`branch` >= 0).
    struct BranchTarget { Op taken; VReg* mask; int branch; };
    std::vector<BranchTarget> targets;   // the branch the instruction in hand is the compare of

    // ---- the latch, the middle block and the scalar loop's entry ----
    std::vector<VReg> indNext;
    VReg e4Resume = NO_REG;
    std::vector<VReg> indResume = std::vector<VReg>(p.inductions.size(), NO_REG);   // into SP, from VM or EX
    std::vector<VReg> leaving;
    std::vector<VReg> leavingHi = std::vector<VReg>(p.reductions.size(), NO_REG);   // a widening sum's high halves
    std::vector<VReg> total;
    InstrVec vmAfterVz;   // what VM runs after its sums and VZEROUPPER, if any (legacy-encoded
                          // moves, which the ymm finalize makes VEX where the halves stay dirty)
    size_t vmAfterSums = 0;
    InstrVec vmPre;                                // computed in VM, after its sums
    VReg resumeIv = NO_REG;
    std::vector<VReg> resumeTotal;

    void run();
    void makeBlocks();
    VReg scaleByElem(InstrVec& out, VReg v, bool down);
    // A lane count as mask bits (or `down`, mask bits as lanes): VPMOVMSKB's a byte each, so
    // scaleByElem; a k mask's one a lane, so the count itself.
    VReg laneBits(InstrVec& out, VReg v, bool down);
    // A lane mask's bits in a GPR, in `out`: VPMOVMSKB (32, a bit per byte) or KMOVQ (a bit a lane).
    VReg maskBits(InstrVec& out, VReg mask);
    bool isMaskBitsOf(const Instruction& in, VReg mask) const;
    VReg laneOnes();   // a k mask of every lane and nothing above (maskNot's complement)
    VReg constMask(int64_t bits, InstrVec& out);
    BasicBlock* checkAfter(size_t next);
    void emitEntryCheck();
    void emitRangeChecks();
    void emitGatherScans();
    void startBody();
    VReg vectorOfImm(int64_t imm);
    VReg splatOfImm(int64_t imm);
    InstrVec& splatBlock();
    VReg qwordVector(int64_t bits);
    VReg permute(VReg src, int imm);
    VReg qwordRamp(int64_t bits, bool fp);
    VReg laneOffsetsOf(int64_t step, int kind);
    VReg bswapControl();
    void emitAccumulatorPhis();
    VReg movedLanesOf(VReg s, int64_t step, int bytes);
    VReg ivVectorOf(VReg s, int64_t step);
    VReg vectorOf(VReg s);
    // halfF32: whether scalar `s` is a float (its def's element, through copies), and its
    // vector at that width -- four floats in an xmm where a double's is four in a ymm.
    bool isFloatValue(VReg s, int depth);
    bool mergesFloats(const VecPlan::Blend& bl);
    VReg vectorOfFor(VReg s, bool half);
    VReg vectorOfHalf(VReg s);
    // pairF64: whether scalar `s` is a double, its pair's half `h` (lanes 0-3 or 4-7; a constant or
    // uniform double one 8-byte broadcast for both), and the pair a scalar names.
    bool isPairValue(VReg s);
    VReg pairOf(VReg s, int h);
    void setPair(VReg s, VReg lo, VReg hi);
    VReg halfOf(VReg v, int h, InstrVec& out);
    VReg joinHalves(VReg lo, VReg hi, InstrVec& out);
    VReg joinPairMasks(VReg klo, VReg khi);
    VReg pairMaskOf(VReg mask, int h);
    VReg blendPairHalf(VReg unset, VReg set, VReg mask, int h);
    VReg packQwordHalves(VReg lo, VReg hi);
    void widenToPair(VReg s, Op cvt, VReg x);
    VReg narrowPair(Op cvt, VReg s);
    // The lane masks' representation: a vector of all-ones lanes up to 256 bits, a k register at
    // 512 (kMasks: there is no vector-mask blend, masked move or compare at 512). Every mask is
    // made and combined through these, so the rest is the same at both widths.
    bool kMasks() const { return W == kMaxVecBytes; }
    // A hand-unrolled body of one group a vector: its trip, rounded up to whole groups, is whole
    // vectors, so the vector loop runs every source iteration and nothing resumes the scalar loop.
    // Two groups a zmm leave a group to it.
    bool groupedWhole() const { return p.grouped && p.vf == std::llabs(iv.step); }
    // A constant trip of whole vector iterations: the vector loop runs it all, so VM leaves
    // without its trip compare -- unless an FP min / max needs that compare for its fallback.
    bool constantWhole() const {
        return tripConst > 0 && vtripConst == tripConst && !p.grouped &&
               std::none_of(p.reductions.begin(), p.reductions.end(),
                            [](const PlanReduction& r) { return r.zeroReruns; });
    }
    // WidenUses::zmmRemainder: a counted zmm loop whose scalar loop runs the elements its vector
    // loop leaves -- no masked tail took them, the trip is not whole vectors, and no early exit
    // or whole group sends the scalar loop anything else.
    BasicBlock* unproved() const { return SF == SP ? nullptr : SF; }
    bool leavesZmmRemainder() const {
        return W == kMaxVecBytes && !maskedTail && !constantWhole() && !groupedWhole() && !e4 && !sentinel &&
               p.early.cmp == nullptr && !p.early.sentinel;
    }
    VReg maskAnd(VReg a, VReg b);
    VReg maskAndNot(VReg a, VReg b);   // ~a & b
    VReg maskOr(VReg a, VReg b);
    VReg maskNot(VReg a);
    VRegMap<VReg> complementOf;   // a mask maskNot made -> the mask it complements
    VReg maskZero();                   // no lane (in VP)
    VReg mintMaskValue();
    void maskAccess(Instruction& c, VReg k);   // a 512-bit load (zeroing) or store under k
    VReg laneMask(LaneMask m);
    VReg flippedThroughSum(VReg x, int64_t signBits);
    VReg fpCompareMask(const Instruction& src, AvxPred pr);
    VReg condMask(const LaneCond& c);
    VReg strictAgainstConst(LaneMask m);
    Instruction laneSelect(const Instruction& in);
    VReg maskOfBlock(const Instruction* inp);
    VReg sideLanes(int branch, bool taken);
    VReg edgeMask(int block, int edge);
    VReg edgeMaskModulo(int k, int e, const std::vector<VReg>& terms);
    VReg sideWithin(int src, int branch, bool taken);
    VReg sideWithinMask(VReg lanes, int branch, bool taken);
    struct ModLanes { VReg lanes; bool own; };
    ModLanes maskModulo(int block, const std::vector<VReg>& terms);
    VReg blockMask(int block);
    void maskIfInArm(const Instruction* inp, Instruction& st, Op masked);
    void maskLoadIfInArm(const Instruction* inp, Instruction& ld, Op masked);
    int memSumOf(const Instruction* in);
    int orderedSumOf(const Instruction* in);
    int mapMemberOf(int chunk, int lane);
    VReg blendByLane(const std::vector<VReg>& byLane, InstrVec& out);
    VReg mapOperand(const Instruction* inp, VecPlan::MapSlot slot, int chunk);
    void mapAccess(const Instruction* inp, int chunk);
    void flatChunk(const Instruction* inp, Instruction& c, int chunk, uint8_t elemBytes);
    VReg flatMask(int chunk);
    void prepareBody();
    void emitBody();
    void enterBlock(size_t k);
    void enterRegion(size_t r);
    void leaveRegion();
    void emitBlends(size_t k);
    int sideOfEdge(size_t k, int e, int b) const;
    bool completesIn(size_t ri, size_t bl, size_t& mine) const;
    void makeGroupLeaves(size_t g);
    bool lazyLanes(int branch) const;
    VReg groupLeafOf(VReg s);
    VReg blendLanes(VReg unset, VReg set, VReg mask, bool half);
    Instruction kBlend(VReg unset, VReg set, VReg k);
    VReg maskOf(VReg s);
    void maskedOrZero(const Instruction& in, VReg value, VReg mask, bool keep);
    VReg halfZero();
    Instruction kBlendAt(Op op, uint8_t width, VReg unset, VReg set, VReg k);
    VReg halfMaskOf(VReg mask);
    void emitScheduled(const Instruction* inp, int chunk);
    void emitFlatChunkSum(int chunk);
    bool emitHoistedLoad(const Instruction* inp);
    bool emitWidenSum(const Instruction* inp);
    bool emitOrderedSum(const Instruction* inp);
    Instruction carriedPhi(const PlanReduction& r);
    VReg truthMask(const Instruction& in, Op cc, bool full);
    VReg truthLanes(const Instruction& in);
    VRegMap<VReg> truthOf;   // truthLanes' vector -> the all-ones mask it was made from (256 bits)
    void foldTruthStep(Instruction& v) const;
    VReg lanesAsBits(VReg mask);
    VReg bitsSet(VReg bits);
    VReg lanesHeld(VReg mask);
    VRegSet countBits;       // lanesAsBits' results: a masked tail's leave out the lanes past it
    bool emitCount(const Instruction* inp);
    FlatMap<const Instruction*, VReg> pathLanes;   // a path count's condition -> the lanes it holds in
    std::optional<VReg> steppedLanes(VReg v, VReg within);
    void growCount(const PlanReduction& r, VReg by);
    void emitPathCounts();
    void emitFilter();
    bool emitGather(const Instruction* inp);
    void setGatherMask(Instruction& v, VReg armMask);
    VReg permTable(const VecPlan::Gather& g);
    VReg permTableReg(const VecPlan::Gather& g);
    bool emitConvert(const Instruction* inp);
    void collectBranchTargets(const Instruction* inp);
    bool emitFpBranch(const Instruction* inp);
    bool emitInterleave(const Instruction* inp);
    template <class Next>
    bool emitInterleaveZmm(const Instruction* inp, const VecPlan::Interleave& g, Next next);
    VReg pairPermuteIndex(bool merge, bool second);
    VReg pairIndex[4] = {NO_REG, NO_REG, NO_REG, NO_REG};   // pairPermuteIndex's, by (merge, second)
    VReg triplePermuteIndex(bool merge, int which, int step);
    std::map<int, VReg> tripleIndex;   // triplePermuteIndex's, by (merge, which, step)
    // The permute indices' lane ops into VP, at the loop's lane width: dwords or qwords, n lanes.
    struct IndexLanes {
        WidenRun* run = nullptr;
        int kind = 0;   // laneOffsetsOf's kind
        Op add = OpRegistry::NOP, sub = OpRegistry::NOP, sll = OpRegistry::NOP, srl = OpRegistry::NOP;
        int n = 0;
        int log2n = 0;
        VReg op(Op o, VReg a, VReg b) const;
        VReg shift(Op o, VReg a, int count) const;
    };
    IndexLanes indexLanes();
    bool emitIntLane(const Instruction* inp, int chunk);
    bool emitBitMove(const Instruction* inp, int chunk);
    // The integer lanes' width: an integer loop's, or an FP loop's bit lanes' (its element's).
    uint8_t intLaneBytes() const { return p.intLanes ? p.intBytes : (p.f64 ? 8 : 4); }
    bool emitMulHi(const Instruction* inp, VReg d);
    void emitIntLaneForm(const Instruction* inp, int chunk, VReg d, bool setsLaneFlags);
    void emitPlain(const Instruction* inp, int chunk);
    bool emitWideIvExt(const Instruction* inp);
    // A vector's 128-bit parts, laneOf's sources: two at 256 bits, four at 512.
    struct LaneParts {
        VReg xmm[4] = {NO_REG, NO_REG, NO_REG, NO_REG};
    };
    VReg laneOf(VReg v, int lane, const LaneParts& parts, uint8_t eb);
    LaneParts partsOf(VReg v);
    VReg packXmm(const VReg* lanes, uint8_t elemBytes);
    VReg packParts(const std::vector<VReg>& xmms, uint8_t width);
    VReg zeroHighDwords(VReg v);
    VReg laneLea(const Instruction& in, uint8_t lane);
    VReg sraQwords(VReg x, int64_t c);
    VReg emitI64ToF64(VReg x, int highZeros);
    VReg packLanes(const std::vector<VReg>& lanes, uint8_t elemBytes);
    VReg emitLaneConvert(const Instruction& in, const LaneCvt& lc);
    void emitLaneCall(const Instruction* inp);
    void finishBody();
    bool tailEligible() const;
    bool fullTailEligible() const;
    void foldMaskedAdds();
    void snapshotTail();
    void emitTail();
    void emitFullTail();
    bool halvesAsVector(const Instruction& in) const;
    bool halfTailFits() const;
    VReg tailCheckIv();
    // The blocks entering the scalar loop at its start: the checks, and VP when a planned tail
    // was given up (its zero-trip test enters it then).
    std::vector<BasicBlock*> startEdges() const {
        std::vector<BasicBlock*> s{SF};
        if (SF == SP) s.assign(vcs.begin(), vcs.end());
        if (zeroTripAtVP && !anyTail()) s.push_back(VP);
        return s;
    }
    // VB's body again for another vector at `base + k * VF` (the window groups' copies, a
    // map's parts): the part's IV, and one body instruction cloned under the part's names.
    VReg partIv(InstrVec& out, VReg base, int k);
    Instruction cloneForPart(const Instruction& in, VRegMap<VReg>& R);
    bool widenedIndexOfPart(InstrVec& out, const Instruction& in, VReg part0, int k,
                            VRegMap<VReg>& Rk, const char* refuse);
    void interleaveParts();
    void emitLatch();
    VReg inRangeLanes(InstrVec& out, VReg m);
    void emitVectorPreheader();
    void emitWindowGroups();
    void emitMaskedFirstWindow();
    size_t windowBodyEnd() const;
    BasicBlock* FX = nullptr;      // emitMaskedFirstWindow's exit at a hit
    VReg firstResume = NO_REG;     // ... and the iteration it resumes the scalar loop at
    void emitMiddlePhis();
    void emitMiddleTotals();
    void emitMiddleEnd();
    void emitExitValues();
    void emitResumeValues();
    void emitScalarEntry();
    VReg valueUnproved(VReg v) const;
};

void WidenRun::run() {
    // The phis of the header (its preheader edge moves to SP) and the exit (it gains VM),
    // snapshotted before any edge changes.
    recordPhiFixups({iv.header, iv.exit}, "loopvec-snapshot", fixups);
    if (p.unproved) recordPhiFixups({iv.preheader}, "loopvec-epilogue-preheader", fixups);
    makeBlocks();
    emitEntryCheck();
    emitRangeChecks();
    emitGatherScans();
    startBody();
    emitAccumulatorPhis();
    prepareBody();
    emitBody();
    finishBody();
    foldMaskedAdds();
    snapshotTail();
    interleaveParts();
    emitLatch();
    emitVectorPreheader();
    emitTail();
    emitMaskedFirstWindow();
    emitWindowGroups();
    emitMiddlePhis();
    emitMiddleTotals();
    emitMiddleEnd();
    emitExitValues();
    emitResumeValues();
    emitScalarEntry();
}

// The check-chain successor: block `next` of `vcs`, or VP past its end.
BasicBlock* WidenRun::checkAfter(size_t next) {
    return next < vcs.size() ? vcs[next] : VP;
}

void WidenRun::makeBlocks() {
    // VCM: `i <= bound` with bound the maximum of the compare's width and signedness
    // never ends -- the scalar loop keeps that. Excluding it is also what keeps
    // vend = init + vtrip <= bound + 1 representable, so the vector latch can be the
    // ordered `vnext < vend` the unroller recognizes (the interleave unrolls the body that way).
    // A grouped loop rounds the trip UP to whole groups -- the source's last iteration
    // runs all its lanes -- so vend reaches up to U-1 past a `<` bound: the same guard
    // keeps a bound within U-1 (or U, for `<=`) of the maximum on the scalar loop, where
    // the source's IV would wrap.
    // (A descending `i >= bound` is the mirror: never ends at the width's minimum.)
    // A sentinel loop has no bound: its latch compare is the data test, and its IV's wrap
    // is the wrap check's.
    headroom = p.early.sentinel ? 0
        : (p.grouped ? iv.step - 1 : 0) + (iv.cmpKind == 1 || iv.cmpKind == 3 ? 1 : 0);
    // A bounded find-first loop's windows are counted at the IV's own width: the first starts
    // up to VF - 1 elements BELOW `init` (the streams' 32-byte phase), and VL steps a window
    // from a start below `bound`, so its `viv + VF` reaches bound + VF - 1. Past either end of
    // the type the counter wraps and the window is read 4 GiB off (a byte search with
    // n = INT_MAX crashed). So `bound` must lie at least VF - 1 below the maximum and `init`
    // that far above the minimum, else the scalar loop: the same range the sentinel form's
    // wrap check asks of its `init`. A constant that fits needs no check (`i = 0`). An unsigned
    // search (VecPlan::unsignedSearch) has the same maximum for `bound`; its `init`, below
    // `bound` past the entry test, is then not negative and needs none.
    guardWidth = iv.cmpWidth;
    if (p.early.cmp && !p.early.sentinel) {
        guardWidth = std::min(iv.cmpWidth, ivSize);
        if (guardWidth == 0 || guardWidth > 8 || (p.unsignedSearch() && guardWidth != 8))
            throw std::logic_error("widenLoop: a bounded find-first loop with no usable compare width: " +
                                   renderInstr(*p.latchCmp));
        const int bits = 8 * guardWidth;
        const int64_t hi = bits == 64 ? INT64_MAX : (int64_t(1) << (bits - 1)) - 1;
        findLo = bits == 64 ? INT64_MIN : -(int64_t(1) << (bits - 1));
        const bool boundFits = iv.boundIsConst && iv.boundConst <= hi - (p.vf - 1) &&
                               (iv.cmpSigned || iv.boundConst >= 0);
        if (!boundFits) headroom += p.vf - 1;
        findLowGuard = iv.cmpSigned && !(iv.initIsConst && iv.initConst >= findLo + (p.vf - 1));
    }
    if (headroom > 0) vcs.push_back(cfgMakeBlock(cfg, "vec.check.max").ir);
    // A sentinel loop has no bound to test, and a constant trip of at least one passes it: its
    // `init` and `bound` are constants and the loop runs (a trip of 0 may be a do-while, which runs).
    // Neither has an epilogue whose every entry left the zmm loop with iterations to run.
    if (!p.early.sentinel && constantTrip(iv) <= 0 && !p.unproved) {
        VCE = cfgMakeBlock(cfg, "vec.check.entry").ir;
        vcs.push_back(VCE);
    }
    VC0 = cfgMakeBlock(cfg, "vec.check").ir;
    vcs.push_back(VC0);
    firstOverlap = vcs.size();
    if (p.hoistedChecks > 0) vcs.push_back(cfgMakeBlock(cfg, "vec.overlap.hoisted").ir);
    for (size_t k = 0, m = 0; k < p.checks.size(); ++k) {
        overlapEntry.push_back(vcs.size());
        if (m < p.merged.size() && p.merged[m].first == k) {
            vcs.push_back(cfgMakeBlock(cfg, "vec.overlap.all").ir);
            ++m;
        }
        overlapAt.push_back(vcs.size());
        vcs.push_back(cfgMakeBlock(cfg, "vec.overlap").ir);
    }
    firstPoint = vcs.size();
    overlapEntry.push_back(firstPoint);
    for (size_t k = 0; k < p.pointChecks.size(); ++k) vcs.push_back(cfgMakeBlock(cfg, "vec.point").ir);
    firstStride = vcs.size();
    for (size_t k = 0; k < p.unitStrides.size(); ++k) vcs.push_back(cfgMakeBlock(cfg, "vec.stride").ir);
    firstNarrow = vcs.size();
    for (size_t k = 0; k < expanded.narrowStarts.size(); ++k) vcs.push_back(cfgMakeBlock(cfg, "vec.narrow").ir);
    firstGuard = vcs.size();
    for (size_t k = 0; k < p.narrowGuards.size(); ++k) vcs.push_back(cfgMakeBlock(cfg, "vec.byte.range").ir);
    wrapCheck = vcs.size();
    if (p.early.sentinel && p.early.wrapWidth) vcs.push_back(cfgMakeBlock(cfg, "vec.wrap.check").ir);
    findLowCheck = vcs.size();
    if (findLowGuard) vcs.push_back(cfgMakeBlock(cfg, "vec.find.low").ir);
    firstScan = vcs.size();   // per gather scan: its preheader, loop and compare
    for (size_t k = 0; k < p.gatherScans.size(); ++k) {
        vcs.push_back(cfgMakeBlock(cfg, "vec.gather.scan.ph").ir);
        vcs.push_back(cfgMakeBlock(cfg, "vec.gather.scan").ir);
        vcs.push_back(cfgMakeBlock(cfg, "vec.gather.range").ir);
    }
    VP = cfgMakeBlock(cfg, "vec.ph").ir;
    VB = cfgMakeBlock(cfg, "vec.body").ir;
    VH = VT = VB;
    bodies.insert(VB);
    bodyOrder.push_back(VB);
    // A lane call or a branched-over region adds blocks as it is emitted, so the block closing
    // the loop is made here, before anything names it (the IV's and sums' phis take their next
    // values from VT): the body jumps into it at its end.
    const bool skips = std::any_of(p.pred.regions.begin(), p.pred.regions.end(),
                                   [](const VecPlan::Region& r) { return r.skip; });
    if (!p.laneCalls.empty() || skips) VT = cfgMakeBlock(cfg, "vec.body.end").ir;
    // Find-first: VB ends at its window's exit test; VL steps to the next window, EXC drops the
    // lanes outside [init, bound) from a hit, EX hands the scalar loop the window. A
    // sentinel loop has no bound: the windows run until a hit, and there is no middle block.
    e4 = p.early.cmp != nullptr;
    sentinel = p.early.sentinel;
    VM = sentinel ? nullptr : cfgMakeBlock(cfg, "vec.middle").ir;
    SP = cfgMakeBlock(cfg, "vec.scalar.ph").ir;
    VL = e4 ? cfgMakeBlock(cfg, "vec.latch").ir : nullptr;
    EXC = e4 ? cfgMakeBlock(cfg, "vec.exit.check").ir : nullptr;
    EX = e4 ? cfgMakeBlock(cfg, "vec.exit").ir : nullptr;
    // A sentinel IV that can wrap: EXW hands the scalar loop the window that would cross.
    EXW = sentinel && p.early.wrapWidth ? cfgMakeBlock(cfg, "vec.wrap.exit").ir : nullptr;
    if (EXW) {
        const int bits = 8 * p.early.wrapWidth;
        wrapLo = p.early.wrapSigned ? -(int64_t(1) << (bits - 1)) : 0;
        wrapHi = p.early.wrapSigned ? (int64_t(1) << (bits - 1)) - 1 : (int64_t(1) << bits) - 1;
    }
    // A constant trip of whole vector iterations leaves no remainder for a tail: one would never
    // run, and its indexed accesses keep a local buffer the loop sums into from scalar replacement.
    const int64_t T = constantTrip(iv);
    const bool remainder = T <= 0 || constantVectorTrip(iv, T, p.vf * p.parts, p.grouped, p.flatGaps) != T;
    tailPlanned = remainder && tailEligible();
    if (!tailPlanned && remainder && fullTailEligible()) tailPlanned = fullTailPlanned = true;
    static const bool epilogues = kLoopVecEpilogue.asBool();
    const bool apart = epilogues && W == kMaxVecBytes && remainder && !groupedWhole() && !e4 && !sentinel &&
                       (!tailPlanned || fullTailPlanned);
    SF = apart ? cfgMakeBlock(cfg, "vec.scalar.unproved").ir : SP;
    zeroTripAtVP = tailPlanned || apart;
}

// `v` elements as bytes (VPMOVMSKB's bits), or bytes as elements (`down`), into `out`.
VReg WidenRun::laneBits(InstrVec& out, VReg v, bool down) { return kMasks() ? v : scaleByElem(out, v, down); }

VReg WidenRun::maskBits(InstrVec& out, VReg mask) {
    const VReg m = exp.mint();
    if (kMasks()) {
        out.push_back(Instr::kmovq_rk(m, mask));
        return m;
    }
    Instruction mm{Op::VPMOVMSKB_YMM_RR};
    mm.rd = m;
    mm.rs1 = mask;
    mm.size = 4;
    out.push_back(mm);
    return m;
}

bool WidenRun::isMaskBitsOf(const Instruction& in, VReg mask) const {
    return (in.op == Op::VPMOVMSKB_YMM_RR || in.op == Op::KMOVQ_RK) && in.rs1 == mask;
}

// A k mask holding `bits` (a bit a lane), built in `out` through a GPR.
VReg WidenRun::constMask(int64_t bits, InstrVec& out) {
    const VReg g = exp.mint();
    const VReg k = exp.mintMask();
    out.push_back(Instr::mov_ri(g, bits));
    out.push_back(Instr::kmovq_kr(k, g));
    return k;
}

VReg WidenRun::laneOnes() {
    if (laneOnesMask == NO_REG) {   // in VP, which every use is dominated by
        const int lanes = W / laneBytes;
        laneOnesMask = constMask(lanes == 64 ? int64_t(-1) : (int64_t(1) << lanes) - 1, ph);
    }
    return laneOnesMask;
}

VReg WidenRun::scaleByElem(InstrVec& out, VReg v, bool down) {
    const uint8_t lg = eb == 8 ? 3 : eb == 4 ? 2 : eb == 2 ? 1 : 0;
    if (lg == 0) return v;
    const VReg r = exp.mint();
    out.push_back(down ? Instr::shr_ri(r, v, lg) : Instr::shl_ri(r, v, lg));
    return r;
}

void WidenRun::emitEntryCheck() {
    for (Instruction& in : P->instructions)
        if (in.targetBlock() == H) in.setTargetBlock(vcs[0]);

    // VC0: the trip and the vector trip. VCE has passed, so init < bound and
    // `bound - init` read unsigned at the compare's width w is the exact count; if the
    // true count ever exceeded 2^w the vector trip would only come out SMALLER, and the
    // scalar loop runs whatever it leaves.
    bound = iv.boundReg;
    if (iv.boundIsConst) {                     // in the first check, which dominates the rest
        bound = exp.mint();
        vcs[0]->instructions.push_back(Instr::mov_ri(bound, iv.boundConst));
    }
    if (headroom > 0) {
        if (guardWidth == 0 || guardWidth > 8)
            throw std::logic_error("widenLoop: a guarded latch with no compare width: " +
                                   renderInstr(*p.latchCmp));
        const int bits = 8 * guardWidth;
        // The largest bound the vector loop takes: the type's maximum less the headroom
        // (unsigned 64-bit read as the bit pattern; the compare is unsigned there), the signed
        // maximum for an unsigned search's signed positions.
        const int64_t maxv = iv.cmpSigned || p.unsignedSearch() ? (bits == 64 ? INT64_MAX : (int64_t(1) << (bits - 1)) - 1)
                                          : (bits == 64 ? int64_t(-1) : (int64_t(1) << bits) - 1);
        const int64_t minv = iv.cmpSigned ? (bits == 64 ? INT64_MIN : -(int64_t(1) << (bits - 1))) : 0;
        const VReg mx = exp.mint();
        InstrVec& cm = vcs[0]->instructions;
        const int64_t shortest = kLoopVecShortSearch.asInt();
        if (p.unsignedSearch() && !p.descending && iv.initIsConst && iv.initConst >= 0 && iv.initConst <= 4096) {
            // One signed compare for both ends: `bound + headroom` is negative for a bound past
            // the maximum, below `headroom` where the add wraps, and else tells a trip too
            // short for the windows' set-up. A search is entered often for a few elements (a
            // needle's bytes behind a filter), and then this is all it adds.
            cm.push_back(Instr::add_ri(mx, bound, headroom));
            cm.push_back(withSize(Instr::cmp_ri(mx, headroom + iv.initConst + shortest), iv.cmpWidth));
            cm.push_back(Instr::jl(SF));
        } else if (p.descending) {                // the smallest bound the vector loop takes
            cm.push_back(Instr::mov_ri(mx, minv + headroom));
            cm.push_back(withSize(Instr::cmp_rr(bound, mx), iv.cmpWidth));
            cm.push_back(iv.cmpSigned ? Instr::jl(SF) : Instr::jb(SF));
        } else {
            cm.push_back(Instr::mov_ri(mx, maxv - headroom));
            cm.push_back(withSize(Instr::cmp_rr(bound, mx), iv.cmpWidth));
            cm.push_back(iv.cmpSigned ? Instr::jg(SF) : Instr::ja(SF));
        }
        cm.push_back(Instr::jmp(vcs[1]));   // the entry test, or VC0
    }
    // VCE: the loop's own continue test on `init`, failing to the scalar loop. The trip below is
    // `bound - init`, the count only when the loop runs its test before its first iteration: a
    // do-while enters past its bound and runs once, where `bound - init` read unsigned is a huge
    // trip (a vector iteration then wrote past the one element, and `vend` wrapped below `init`).
    // A guarded loop passes it, and the dominating-condition pass removes it there.
    if (VCE) {
        InstrVec& ce = VCE->instructions;
        ce.push_back(withSize(Instr::cmp_rr(iv.ivInit, bound), iv.cmpWidth));
        switch (iv.cmpKind) {
            case 0: ce.push_back(iv.cmpSigned ? Instr::jge(SF) : Instr::jae(SF)); break;   // <
            case 1: ce.push_back(iv.cmpSigned ? Instr::jg(SF) : Instr::ja(SF)); break;     // <=
            case 2: ce.push_back(iv.cmpSigned ? Instr::jle(SF) : Instr::jbe(SF)); break;   // >
            case 3: ce.push_back(iv.cmpSigned ? Instr::jl(SF) : Instr::jb(SF)); break;     // >=
            default: throw std::logic_error("widenLoop: a latch compare kind " + std::to_string(iv.cmpKind));
        }
        ce.push_back(Instr::jmp(VC0));
    }
    InstrVec& c0 = VC0->instructions;
    const VectorTrip vt = sentinel ? VectorTrip{NO_REG, NO_REG, -1, -1}
                                   : emitVectorTrip(exp, iv, bound, p.vf * p.parts, p.grouped, p.flatGaps, c0);
    trip = vt.trip;
    vtrip = vt.vtrip;
    tripConst = vt.tripConst;
    vtripConst = vt.vtripConst;
    w0 = iv.ivInit;                       // the first window's start
    w0Off = NO_REG;                       // ... and how many elements below `init` it is
    if (e4) {
        // Windows are aligned to the vector's width in every stream (a window then never
        // crosses into a page the scalar loop does not read), so all streams must share a phase,
        // and lanes are elements only when a stream is element-aligned; else the scalar
        // loop. Any trip runs vectorized: the windows mask what lies outside it.
        // One stream of bytes has nothing to check: every address is element-aligned.
        const VReg a0 = expanded.streams[0];
        VReg acc = NO_REG;
        if (eb > 1) {
            acc = exp.mint();
            c0.push_back(Instr::and_ri(acc, a0, eb - 1));
        }
        for (size_t s = 1; s < expanded.streams.size(); ++s) {
            const VReg d = exp.mint(), m = exp.mint();
            c0.push_back(Instr::xor_rr(d, expanded.streams[s], a0));
            c0.push_back(Instr::and_ri(m, d, W - 1));
            if (acc == NO_REG) {
                acc = m;
                continue;
            }
            const VReg o = exp.mint();
            c0.push_back(Instr::or_rr(o, acc, m));
            acc = o;
        }
        const VReg phase = exp.mint();
        w0 = exp.mintLike(iv.ivPhiResult);
        c0.push_back(Instr::and_ri(phase, a0, W - 1));
        const VReg off = scaleByElem(c0, phase, true);
        w0Off = off;
        // At the register's full width, not the IV's: w0 may be below zero, and a 32-bit
        // sub leaves it zero-extended (-8 as 0xFFFFFFF8). An IV IndVars proved
        // non-negative indexes as the whole register, so that window read 4 GiB away. Every
        // later window starts above `init` and is the scalar loop's own representation.
        c0.push_back(Instr::sub_rr(w0, iv.ivInit, off));
        if (acc != NO_REG) {
            c0.push_back(Instr::cmp_ri(acc, 0));
            c0.push_back(Instr::jne(SF));
        }
    } else if (std::any_of(p.gathers.begin(), p.gathers.end(), [](const VecPlan::Gather& g) { return !g.perm; })) {
        // A gather's vector loop pays off from two vector iterations (measured, `a[idx[i]]`:
        // 13-21% faster from 16 elements, slower at 8 and 12); below, the scalar loop.
        // (Rows of 1 to 15 elements measured +36% vectorized.)
        c0.push_back(Instr::cmp_ri(vtrip, 2 * p.vf));
        c0.push_back(Instr::jb(SF));
    } else if (!zeroTripAtVP && vtripConst <= 0) {   // else VP tests it, past the overlap
        c0.push_back(Instr::cmp_ri(vtrip, 0));      // checks; a constant vector trip needs none
        c0.push_back(Instr::je(SF));
    }
    c0.push_back(Instr::jmp(checkAfter(firstOverlap)));
}

void WidenRun::emitRangeChecks() {
    // The hoisted checks' flag: clear, every one of them passes, and the entry skips them;
    // set, each decides here as the rest do.
    if (p.hoistedChecks > 0) {
        BasicBlock* B = vcs[firstOverlap];
        B->instructions.push_back(withSize(Instr::cmp_ri(expanded.hoistFlag, 0), 1));
        B->instructions.push_back(Instr::je(checkAfter(overlapEntry[p.hoistedChecks])));
        B->instructions.push_back(Instr::jmp(checkAfter(overlapEntry[0])));
    }
    // d = baseA - baseB of check k in [dLo, dHi], i.e. (d - dLo) <u (dHi - dLo + 1), enters `inside`.
    auto askRange = [&](BasicBlock* B, size_t k, int64_t dLo, int64_t dHi, BasicBlock* inside, BasicBlock* outside) {
        const VReg d = exp.mint();
        const VReg t = exp.mint();
        B->instructions.push_back(Instr::sub_rr(d, expanded.bases[k].first, expanded.bases[k].second));
        B->instructions.push_back(Instr::add_ri(t, d, -dLo));
        B->instructions.push_back(Instr::cmp_ri(t, dHi - dLo + 1));
        B->instructions.push_back(Instr::jb(inside));
        B->instructions.push_back(Instr::jmp(outside));
    };
    // A merged range: outside it, past every check it covers.
    for (const VecPlan::MergedCheck& m : p.merged)
        askRange(vcs[overlapEntry[m.first]], m.first, m.dLo, m.dHi, vcs[overlapAt[m.first]],
                 checkAfter(overlapEntry[m.first + m.count]));
    // VCk: a refused distance enters the scalar loop.
    for (size_t k = 0; k < p.checks.size(); ++k)
        askRange(vcs[overlapAt[k]], k, p.checks[k].dLo, p.checks[k].dHi, SF, checkAfter(overlapEntry[k + 1]));
    // VPk: an invariant address p inside a stream's bytes [start, start + trip*step) -- the
    // whole trip, the scalar remainder's iterations too -- enters the scalar loop.
    for (size_t k = 0; k < p.pointChecks.size(); ++k) {
        BasicBlock* B = vcs[firstPoint + k];
        const VecPlan::PointCheck& c = p.pointChecks[k];
        const VReg span = exp.mint(), lim = exp.mint(), d = exp.mint(), t = exp.mint();
        B->instructions.push_back(Instr::imul_ri(span, trip, c.step));
        B->instructions.push_back(Instr::sub_rr(d, expanded.points[k].first, expanded.points[k].second));
        if (c.pointStep == 0) {
            B->instructions.push_back(Instr::add_ri(lim, span, c.pointBytes - 1));
            B->instructions.push_back(Instr::add_ri(t, d, c.pointBytes - 1));
        } else {                                  // the point's own span, trip*pointStep + pointBytes - 1
            const VReg pspan = exp.mint(), pm1 = exp.mint();
            B->instructions.push_back(Instr::imul_ri(pspan, trip, c.pointStep));
            B->instructions.push_back(Instr::add_ri(pm1, pspan, c.pointBytes - 1));
            B->instructions.push_back(Instr::add_rr(lim, span, pm1));
            B->instructions.push_back(Instr::add_rr(t, d, pm1));
        }
        B->instructions.push_back(Instr::cmp_rr(t, lim));
        B->instructions.push_back(Instr::jb(SF));
        B->instructions.push_back(Instr::jmp(checkAfter(firstPoint + k + 1)));
    }
    // VSk: a stride the plan speculated is 1 (VecPlan::unitStrides) -- any other value, at
    // the register's own width, enters the scalar loop.
    for (size_t k = 0; k < p.unitStrides.size(); ++k) {
        BasicBlock* B = vcs[firstStride + k];
        const VReg s = p.unitStrides[k];
        const Function::VRegType ty = cfg.function->typeOf(s);
        Instruction c = Instr::cmp_ri(s, 1);
        c.size = ty.known && ty.bytes ? ty.bytes : 8;
        B->instructions.push_back(c);
        B->instructions.push_back(Instr::jne(SF));
        B->instructions.push_back(Instr::jmp(checkAfter(firstStride + k + 1)));
    }
    // VNk: a narrow index (VecPlan::narrow) must not wrap over the iterations the vector
    // loop reads. Its first value, extended from its width, is inside; moved by its step to
    // the last -- vtrip - 1, or for a find-first loop's windows up to VF - 1 past the trip at
    // either end -- it must be inside too, else the scalar loop.
    for (size_t k = 0; k < expanded.narrowStarts.size(); ++k) {
        BasicBlock* B = vcs[firstNarrow + k];
        const VecPlan::NarrowIndex& nx = p.narrow[k];
        const int bits = nx.i32 ? 32 : 8 * nx.width;
        const int64_t lo = nx.sgn ? -(int64_t(1) << (bits - 1)) : 0;
        // hi - lo. A u32 an i32 holds is under 2^31.
        const int64_t span = (int64_t(1) << (nx.i32 && !nx.sgn ? bits - 1 : bits)) - 1;
        VReg start = expanded.narrowStarts[k];
        if (nx.width < 8) {
            Instruction ext{Op::MOVX_RR};
            ext.rd = exp.mint();
            ext.rs1 = start;
            ext.size = nx.width;
            if (nx.sgn) ext.setFlag(FLAG_SIGNED);
            B->instructions.push_back(ext);
            start = ext.rd;
        }
        // `v` inside [lo, lo + span], unsigned after subtracting lo.
        auto within = [&](VReg v) {
            const VReg d = exp.mint(), lim = exp.mint();
            B->instructions.push_back(Instr::sub_ri(d, v, lo));
            B->instructions.push_back(Instr::mov_ri(lim, span));
            B->instructions.push_back(Instr::cmp_rr(d, lim));
            B->instructions.push_back(Instr::ja(SF));
        };
        auto inside = [&](VReg kReg, int64_t kAdd) {   // `start + step * k`
            const VReg kk = exp.mint(), m = exp.mint(), e = exp.mint();
            B->instructions.push_back(Instr::add_ri(kk, kReg, kAdd));
            B->instructions.push_back(Instr::imul_ri(m, kk, nx.step));
            B->instructions.push_back(Instr::add_rr(e, start, m));
            within(e);
        };
        // An i32's range is not its register's: the first value is checked too, and the trip,
        // past 2^32 steps of which none stays inside, so the last one's product is exact.
        // A tail runs the iterations past the vector trip in lanes too.
        const VReg count = tailPlanned ? trip : vtrip;
        if (nx.i32) {
            within(start);
            const VReg most = exp.mint();
            B->instructions.push_back(Instr::mov_ri(most, int64_t(1) << 32));
            B->instructions.push_back(Instr::cmp_rr(count, most));
            B->instructions.push_back(Instr::ja(SF));
        }
        if (e4) {
            const VReg zero = exp.mint();
            B->instructions.push_back(Instr::mov_ri(zero, 0));
            inside(zero, -(p.vf - 1));
            inside(trip, p.vf - 2);
        } else {
            inside(count, -1);
        }
        B->instructions.push_back(Instr::jmp(checkAfter(firstNarrow + k + 1)));
    }
    // A narrow compare's invariant read at the compare's width, outside the extended lane's
    // range (of bytes, zero-extended: [0, 255]; sign-extended: [-128, 127], biased by 128), enters
    // the scalar loop.
    const int64_t narrowValues = int64_t(1) << (8 * (p.narrowLanes() ? p.intBytes : 1));
    for (size_t k = 0; k < p.narrowGuards.size(); ++k) {
        BasicBlock* B = vcs[firstGuard + k];
        const VecPlan::NarrowGuard& g = p.narrowGuards[k];
        VReg v = g.reg;
        if (g.width < 8) {
            Instruction ext{Op::MOVX_RR};
            ext.rd = exp.mint();
            ext.rs1 = v;
            ext.size = g.width;
            if (g.sx) ext.setFlag(FLAG_SIGNED);
            B->instructions.push_back(ext);
            v = ext.rd;
        }
        if (g.sx) {
            const VReg t = exp.mint();
            B->instructions.push_back(Instr::add_ri(t, v, narrowValues / 2));
            v = t;
        }
        B->instructions.push_back(Instr::cmp_ri(v, narrowValues - 1));
        B->instructions.push_back(Instr::ja(SF));
        B->instructions.push_back(Instr::jmp(checkAfter(firstGuard + k + 1)));
    }
    // A sentinel IV that can wrap: the first window reaches up to VF - 1 elements below
    // `init` and above it, so `init` must lie in [lo + VF - 1, hi - (VF - 1)] at the IV's
    // width -- else the scalar loop.
    if (EXW) {
        BasicBlock* B = vcs[wrapCheck];
        const uint8_t w = p.early.wrapWidth;
        const VReg lo = exp.mint(), t = exp.mint(), span = exp.mint();
        B->instructions.push_back(Instr::mov_ri(lo, wrapLo + (p.vf - 1)));
        B->instructions.push_back(withSize(Instr::sub_rr(t, iv.ivInit, lo), w));
        B->instructions.push_back(Instr::mov_ri(span, (wrapHi - wrapLo) - 2 * (p.vf - 1)));
        B->instructions.push_back(withSize(Instr::cmp_rr(t, span), w));
        B->instructions.push_back(Instr::ja(SF));
        B->instructions.push_back(Instr::jmp(checkAfter(wrapCheck + 1)));
    }
    // A bounded find-first loop's `init`, the bound's mirror (makeBlocks): the first window
    // may not start below the type's minimum.
    if (findLowGuard) {
        BasicBlock* B = vcs[findLowCheck];
        const VReg lo = exp.mint();
        B->instructions.push_back(Instr::mov_ri(lo, findLo + (p.vf - 1)));
        B->instructions.push_back(withSize(Instr::cmp_rr(iv.ivInit, lo), guardWidth));
        B->instructions.push_back(Instr::jl(SF));
        B->instructions.push_back(Instr::jmp(checkAfter(findLowCheck + 1)));
    }
}

void WidenRun::emitGatherScans() {
    // VSk: the bytes a gather can read in a loop that stores (VecPlan::GatherScan). The scan
    // preheader seeds a min and a max, the scan folds in the vtrip offsets the vector loop
    // gathers, 32 bytes a step while a whole step fits, and the range block takes the last
    // 32 bytes once more -- a qword gather's vtrip may end 16 bytes into a step, and folding
    // an offset twice changes neither (vtrip >= 2 * VF offsets, so 32 bytes always exist). It
    // reduces them: [base + min * scale + disp, base + max * scale + disp + bytes) meeting a
    // store's [start, start + vtrip * step) -- (hi - sLo - 1) <u (hi - lo) + span - 1 -- enters
    // the scalar loop, which does not reorder.
    for (size_t k = 0; k < p.gatherScans.size(); ++k) {
        const VecPlan::GatherScan& s = p.gatherScans[k];
        const VecPlan::Gather& g = p.gathers[s.gather];
        BasicBlock* S0 = vcs[firstScan + 3 * k];
        BasicBlock* SL = vcs[firstScan + 3 * k + 1];
        BasicBlock* SE = vcs[firstScan + 3 * k + 2];
        const uint8_t sw = kYmmBytes;   // a gather's offsets, AVX2's
        auto splatDword = [&](InstrVec& out, int64_t c) {
            const VReg r = exp.mint();
            out.push_back(Instr::mov_ri(r, c));
            Instruction mv{Op::VMOVD_XR};
            mv.rd = exp.mintVector(kXmmBytes);
            mv.rs1 = r;
            mv.size = 4;
            out.push_back(mv);
            Instruction bc{Op::VPBROADCASTD_RR};
            bc.rd = exp.mintVector(sw);
            bc.rs1 = mv.rd;
            bc.size = sw;
            out.push_back(bc);
            return bc.rd;
        };
        InstrVec& a = S0->instructions;
        const VReg vbytes = exp.mint(), last = exp.mint(), zero = exp.mint();
        a.push_back(Instr::shl_ri(vbytes, vtrip, 2));
        a.push_back(Instr::sub_ri(last, vbytes, sw));   // the last whole step's offset
        a.push_back(Instr::mov_ri(zero, 0));
        const VReg mn0 = splatDword(a, INT32_MAX), mx0 = splatDword(a, INT32_MIN);
        a.push_back(Instr::jmp(SL));

        InstrVec& l = SL->instructions;
        Instruction kp = Instr::phi(exp.mint(), {});
        kp.size = 8;
        l.push_back(kp);
        auto vphi = [&]() {
            Instruction lanePhi = Instr::phi(exp.mintVector(sw), {});
            lanePhi.size = sw;
            l.push_back(lanePhi);
            return lanePhi.rd;
        };
        const VReg mnp = vphi(), mxp = vphi();
        // 32 bytes of offsets at `off`, folded into the min and the max.
        auto foldIn = [&](InstrVec& out, VReg off, VReg mnIn, VReg mxIn) {
            Instruction ld{Op::VMOVDQU_RM};
            ld.rd = exp.mintVector(sw);
            ld.size = sw;
            setMemOperand(ld, RegAddr{expanded.gatherScans[k].first, off, 1, 0, 0});
            out.push_back(ld);
            const Instruction mn = vop(Op::VPMINSD_RR, exp.mintVector(sw), mnIn, ld.rd, sw);
            const Instruction mx = vop(Op::VPMAXSD_RR, exp.mintVector(sw), mxIn, ld.rd, sw);
            out.push_back(mn);
            out.push_back(mx);
            return std::pair<VReg, VReg>{mn.rd, mx.rd};
        };
        const auto [mnL, mxL] = foldIn(l, kp.rd, mnp, mxp);
        const VReg kn = exp.mint();
        l.push_back(Instr::add_ri(kn, kp.rd, sw));
        l.push_back(Instr::cmp_rr(kn, last));
        l.push_back(Instr::jbe(SL));
        l.push_back(Instr::jmp(SE));
        addPhiFixup(fixups, SL, 0, "loopvec-gather-scan", {{S0, zero}, {SL, kn}});
        addPhiFixup(fixups, SL, 1, "loopvec-gather-scan-min", {{S0, mn0}, {SL, mnL}});
        addPhiFixup(fixups, SL, 2, "loopvec-gather-scan-max", {{S0, mx0}, {SL, mxL}});

        InstrVec& e = SE->instructions;
        const auto [mnT, mxT] = foldIn(e, last, mnL, mxL);   // the last 32 bytes, again
        auto fold = [&](Op op, VReg v) {   // v's dwords folded by op, sign-extended into a GPR
            Instruction hi = vop(Op::VEXTRACTI128_RRI, exp.mintVector(kXmmBytes), v, NO_REG, sw);
            hi.imm = 1;
            e.push_back(hi);
            const Instruction halves = vop(op, exp.mintVector(kXmmBytes), v, hi.rd, kXmmBytes);
            e.push_back(halves);
            VReg acc = halves.rd;
            for (int imm : {0x4E, 0xB1}) {   // the high qword down, then the odd dword
                Instruction sh = vop(Op::VPSHUFD_RI, exp.mintVector(kXmmBytes), acc, NO_REG, kXmmBytes);
                sh.imm = imm;
                e.push_back(sh);
                const Instruction m = vop(op, exp.mintVector(kXmmBytes), acc, sh.rd, kXmmBytes);
                e.push_back(m);
                acc = m.rd;
            }
            Instruction mv{Op::VMOVD_RX};
            mv.rd = exp.mint();
            mv.rs1 = acc;
            mv.size = 4;
            e.push_back(mv);
            Instruction sx{Op::MOVX_RR};
            sx.rd = exp.mint();
            sx.rs1 = mv.rd;
            sx.size = 4;
            sx.setFlag(FLAG_SIGNED);
            e.push_back(sx);
            return sx.rd;
        };
        const VReg lo32 = fold(Op::VPMINSD_RR, mnT), hi32 = fold(Op::VPMAXSD_RR, mxT);
        auto byteAt = [&](VReg off, int64_t extra) {   // base + off * scale + disp + extra
            const VReg m = exp.mint(), b = exp.mint(), r = exp.mint();
            e.push_back(Instr::imul_ri(m, off, g.scale));
            e.push_back(Instr::add_rr(b, g.base, m));
            e.push_back(Instr::add_ri(r, b, g.disp + extra));
            return r;
        };
        const VReg lo = byteAt(lo32, 0), hi = byteAt(hi32, g.load->size);
        const VReg len = exp.mint();
        e.push_back(Instr::sub_rr(len, hi, lo));
        for (size_t j = 0; j < s.stores.size(); ++j) {
            const VReg span = exp.mint(), d = exp.mint(), t = exp.mint(), sum = exp.mint(), lim = exp.mint();
            e.push_back(Instr::imul_ri(span, vtrip, s.stores[j].second));
            e.push_back(Instr::sub_rr(d, hi, expanded.gatherScans[k].second[j]));
            e.push_back(Instr::sub_ri(t, d, 1));
            e.push_back(Instr::add_rr(sum, len, span));
            e.push_back(Instr::sub_ri(lim, sum, 1));
            e.push_back(Instr::cmp_rr(t, lim));
            e.push_back(Instr::jb(SF));
        }
        const size_t next = firstScan + 3 * k + 3;
        e.push_back(Instr::jmp(checkAfter(next)));
    }
}

void WidenRun::startBody() {
    // A find-first loop with a bound tests its windows in groups first (built after VP,
    // below); the one-window loop VB is then entered from VBE, at the group's position.
    // A sentinel loop has no bound to keep a group's windows inside the scalar loop's pages.
    static const int findGroupFlag = kLoopVecFindGroup.asInt();
    findGroup = findGroupFlag;
    windowGroups = e4 && !sentinel && findGroup > 1 && p.inductions.empty() && p.ivLanes.empty() &&
                   p.ivConverts.empty();
    VBE = windowGroups ? cfgMakeBlock(cfg, "vec.single.ph").ir : nullptr;
    wm = windowGroups ? exp.mintLike(iv.ivPhiResult) : NO_REG;

    // VB's phi first, so its fixup index is 0.
    viv = exp.mintLike(iv.ivPhiResult);
    vnext = exp.mintLike(iv.ivPhiResult);
    vend = exp.mintLike(iv.ivPhiResult);
    {
        Instruction phi = ivPhi;
        phi.rd = viv;
        phi.callArgs.clear();
        VB->instructions.push_back(phi);
        addPhiFixup(fixups, VH, 0, "loopvec-viv",
                    {{windowGroups ? VBE : VP, windowGroups ? wm : w0}, {e4 ? VL : VT, vnext}});
    }

    // The body. `M` maps a scalar name to its counterpart: a VP clone for invariant code
    // (scalar), a VB clone for the lane-0 integer address arithmetic, a vector for FP data.
    M[iv.ivPhiResult] = viv;
    // A stride speculated to be 1 IS 1 in here (the entry check): its uses read a 1, so the
    // lane-0 address math folds (`i * s` is `i`), as LLVM's versioned loop does.
    for (VReg s : p.unitStrides) {
        const VReg one = exp.mintLike(s);
        const Function::VRegType ty = cfg.function->typeOf(s);
        ph.push_back(withSize(Instr::mov_ri(one, 1), ty.known && ty.bytes ? ty.bytes : 8));
        M[s] = one;
    }
    // A packed or VEX op of `size` bytes, both operands and the result in the FP file.
    // Integer lanes broadcast a GPR value; FP lanes an XMM one.
    laneBytes = eb;
    wideLanes = laneBytes == 8;
}

// A constant in every lane, one broadcast per value (a narrower lane keeps the low bits).
VReg WidenRun::vectorOfImm(int64_t imm) {
    if (laneBytes == 1) imm = static_cast<int8_t>(imm);
    else if (laneBytes == 2) imm = static_cast<int16_t>(imm);
    else if (!wideLanes) imm = static_cast<int32_t>(imm);
    if (auto it = constSplat.find(imm); it != constSplat.end()) return it->second;
    const VReg b = splatOfImm(imm);
    constSplat.emplace(imm, b);
    return b;
}

// A new splat of `imm` (already the lanes' width) where splats go (splatBlock), not cached.
VReg WidenRun::splatOfImm(int64_t imm) {
    InstrVec& at = splatBlock();
    const VReg bits = exp.mint();
    at.push_back(Instr::mov_ri(bits, imm));
    return splatOf(exp, at, laneBytes, true, bits, W);
}

// Where a splat goes: the preheader, or inside a region branched over (VecPlan::Region::skip) the
// region itself, so a constant only that region reads takes no register on the path around it --
// the next-use distance takes the nearest successor, and a constant read right past the region's
// test looked near on every iteration. Where the loop has room, the pressure-aware remat hoist
// lifts it back out.
InstrVec& WidenRun::splatBlock() { return !regionStack.empty() ? VB->instructions : ph; }

// Each lane's offset from lane 0 for a value stepping `step` an iteration (ivLanes):
// [0, step, 2 step, ...] at `kind` 4 (dwords), 8 (qwords) or 'd' (doubles), built once in
// VP from registers -- there is no vector constant pool. `vmovq` of a scalar s is
// [s, 0, 0, 0]; VPERMPD makes [0, s, 0, s] and [0, 0, s, s], whose a + b + b is [0, s, 2s,
// 3s]. Dwords spread the qword ramp of 1 to [0 .. 7] -- (q << 1) | (q << 33), plus 2^32 --
// and multiply by the step.
// [bits, 0] in an XMM, in VP.
VReg WidenRun::qwordVector(int64_t bits) {
    const VReg s = exp.mint();
    ph.push_back(Instr::mov_ri(s, bits));
    Instruction mv{Op::VMOVQ_XR};
    mv.rd = exp.mintVector(kXmmBytes);
    mv.rs1 = s;
    mv.size = 8;
    ph.push_back(mv);
    return mv.rd;
}

VReg WidenRun::permute(VReg src, int imm) {
    Instruction v = vop(Op::VPERMPD_RRI, exp.mintVector(W), src, NO_REG, W);
    v.imm = imm;
    ph.push_back(v);
    return v.rd;
}

VReg WidenRun::qwordRamp(int64_t bits, bool fp) {
    const VReg s = qwordVector(bits);
    const VReg a = permute(s, 0x11), b = permute(s, 0x05);
    const Op add = fp ? Op::VADDPD_RR : Op::VPADDQ_RR;
    const Instruction ab = vop(add, exp.mintVector(W), a, b, W);
    const Instruction r = vop(add, exp.mintVector(W), ab.rd, b, W);
    ph.push_back(ab);
    ph.push_back(r);
    if (W != kMaxVecBytes) return r.rd;
    // VPERMPD by an immediate permutes within each 256-bit half: at 512 the upper half of the
    // ramp is the (zero) upper half of `s`'s. It is the lower half plus 4 steps, inserted.
    int64_t four = bits * 4;
    if (fp) {
        double d;
        std::memcpy(&d, &bits, sizeof d);
        d *= 4;
        std::memcpy(&four, &d, sizeof four);
    }
    const VReg fourBits = exp.mint();
    ph.push_back(Instr::mov_ri(fourBits, four));
    const Instruction hi = vop(add, exp.mintVector(W), r.rd, splatOf(exp, ph, 8, true, fourBits, W), W);
    ph.push_back(hi);
    Instruction whole = vop(Op::VINSERTF64X4_RRRI, exp.mintVector(W), r.rd, hi.rd, W);
    whole.imm = 1;
    ph.push_back(whole);
    return whole.rd;
}

VReg WidenRun::laneOffsetsOf(int64_t step, int kind) {
    if (auto it = laneOffsets.find({step, kind}); it != laneOffsets.end()) return it->second;
    VReg r = NO_REG;
    if (kind == 8) {
        r = qwordRamp(step, false);
    } else if (kind == 'd') {
        const double d = static_cast<double>(step);
        int64_t bits;
        std::memcpy(&bits, &d, sizeof bits);
        r = qwordRamp(bits, true);
    } else {
        const VReg q = qwordRamp(1, false);
        auto shl = [&](int count) {
            Instruction v = vop(Op::VPSLLQ_RRI, exp.mintVector(W), q, NO_REG, W);
            v.imm = count;
            ph.push_back(v);
            return v.rd;
        };
        const Instruction pairs = vop(Op::VPOR_RR, exp.mintVector(W), shl(1), shl(33), W);
        ph.push_back(pairs);
        const VReg hiBit = exp.mint();
        ph.push_back(Instr::mov_ri(hiBit, int64_t(1) << kDwordBits));
        const Instruction idx = vop(Op::VPADDQ_RR, exp.mintVector(W), pairs.rd,
                                    splatOf(exp, ph, 8, true, hiBit, W), W);
        ph.push_back(idx);
        r = idx.rd;
        if (step != 1) {
            const VReg sv = exp.mint();
            ph.push_back(Instr::mov_ri(sv, step));
            const Instruction m = vop(Op::VPMULLD_RR, exp.mintVector(W), idx.rd, splatOf(exp, ph, 4, true, sv, W), W);
            ph.push_back(m);
            r = m.rd;
        }
    }
    laneOffsets.emplace(std::make_pair(step, kind), r);
    return r;
}

// VPSHUFB's control reversing each dword's bytes (a 4-byte bswap per lane): bytes
// 3 2 1 0 7 6 5 4 in the low qword of each 128-bit half, the same + 8 in the high one
// (its indices are within the half), built once in VP. At 512 bits the same in all four 128-bit
// lanes: VPERMPD by an immediate stays within each 256-bit half, so the upper one is inserted.
VReg WidenRun::bswapControl() {
    if (bswapCtl != NO_REG) return bswapCtl;
    const int64_t lo = 0x0405060700010203, hi = lo + 0x0808080808080808;
    const Instruction pair = vop(Op::VUNPCKLPD_RR, exp.mintVector(kXmmBytes), qwordVector(lo), qwordVector(hi), kXmmBytes);
    ph.push_back(pair);
    bswapCtl = permute(pair.rd, 0x44);   // qwords 0 1 0 1
    if (W == kMaxVecBytes) {
        Instruction whole = vop(Op::VINSERTF64X4_RRRI, exp.mintVector(W), bswapCtl, bswapCtl, W);
        whole.imm = 1;
        ph.push_back(whole);
        bswapCtl = whole.rd;
    }
    return bswapCtl;
}

// A phi for reduction `r` as the vector loop carries it, no operands yet: a vector of partial
// results, or the scalar of one kept in order or counted.
Instruction WidenRun::carriedPhi(const PlanReduction& r) {
    if (r.ordered) {
        Instruction phi = *r.phi;
        phi.rd = exp.mintLike(r.acc);
        phi.callArgs.clear();
        return phi;
    }
    Instruction phi = Instr::phi(exp.mintVector(W), {});
    phi.size = W;
    return phi;
}

void WidenRun::emitAccumulatorPhis() {
    // Each sum's partial sums, VB phis after the IV's (fixup indices 1..), from the add
    // identity -0.0 in every lane (x + -0.0 is x for every x, +0.0 included). planLoop
    // declined a sum of any other element type than the loop's.
    // The scalars VB carries in order (an ordered sum and its copies), which no vector names.
    for (const PlanReduction& r : p.reductions) {
        if (r.ordered) {                         // one scalar, from `init` itself
            const Instruction phi = carriedPhi(r);
            VB->instructions.push_back(phi);
            identity.push_back(r.init);
            vacc.push_back(phi.rd);
            M[r.acc] = phi.rd;
            scalarSum.insert(r.acc);
            continue;
        }
        // FP: -0.0 per lane; an integer sum: 0, every lane's bits.
        // A min / max starts every lane at `init` itself (idempotent, so it may repeat).
        // (An FP min / max's start is already an XMM value.)
        identity.push_back(r.minmax    ? splatOf(exp, ph, laneBytes, !r.fpMinMax, r.init, W)
                           : r.product ? vectorOfImm(1)
                                       : vectorOfImm(r.isInt ? 0 : r.f64 ? INT64_MIN : int64_t(0x80000000)));
        Instruction phi = r.phi ? *r.phi : Instr::phi(NO_REG, {});
        phi.rd = exp.mintVector(W);
        phi.callArgs.clear();
        phi.size = W;
        VB->instructions.push_back(phi);
        vacc.push_back(phi.rd);
        M[r.acc] = phi.rd;
        vec.insert(r.acc);
    }
    // Each other induction's VB phi, after the sums' (fixup indices 1 + sums ..): from its
    // value at w0 (`init - step * off` below the first window, at full width as w0 is), a
    // vector iteration's worth of its steps at a time (`indStep`). Its scalar step in the
    // body stays lane-0 arithmetic.
    for (const VecPlan::Induction& ind : p.inductions) {
        Instruction phi = *ind.phi;
        phi.rd = exp.mintLike(ind.phi->rd);
        phi.callArgs.clear();
        VB->instructions.push_back(phi);
        vind.push_back(phi.rd);
        M[ind.phi->rd] = phi.rd;
        indStep.push_back(ind.step * p.vf / iv.step);
        VReg start = ind.init;
        if (w0Off != NO_REG) {
            const VReg t = exp.mint();
            start = exp.mintLike(ind.phi->rd);
            ph.push_back(Instr::imul_ri(t, w0Off, ind.step));
            ph.push_back(Instr::sub_rr(start, ind.init, t));
        }
        indStart.push_back(start);
    }
    // Each widening sum's second accumulator, the vectors' high halves widened, after the
    // inductions' phis (`vaccHiIdx` its fixup index); `vacc` holds the low halves'.
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        if (!p.reductions[ri].widenExt) continue;
        Instruction phi = Instr::phi(exp.mintVector(W), {});
        phi.size = W;
        vaccHiIdx[ri] = static_cast<int>(VB->instructions.size());
        VB->instructions.push_back(phi);
        vaccHi[ri] = phi.rd;
    }
    // The IV as lane data, a VB phi of its own (`ivLanesIdx` its fixup index): each lane's
    // value from lane 0's at w0 (descending: the window's bottom, w0 - (VF - 1)) plus the
    // offsets, then a vector iteration's steps (VF * step) at a time -- one add, where
    // splatting lane 0's value again costs a move, a broadcast and the add.
    const auto ivLaneOfIv = std::find_if(p.ivLanes.begin(), p.ivLanes.end(),
                                         [&](const auto& e) { return ivRoot(p, defIns, e.first) == iv.ivPhiResult; });
    if (ivLaneOfIv != p.ivLanes.end()) {
        VReg lane0 = w0;
        if (p.descending) {
            lane0 = exp.mintLike(iv.ivPhiResult);
            ph.push_back(withSize(Instr::sub_ri(lane0, w0, p.vf - 1), ivSize));
        }
        const Instruction start = vop(laneBytes == 8 ? Op::VPADDQ_RR : Op::VPADDD_RR, exp.mintVector(W),
                                      splatOf(exp, ph, laneBytes, true, lane0, W),
                                      laneOffsetsOf(ivLaneOfIv->second, laneBytes),
                                      W);
        ph.push_back(start);
        ivLanesStart = start.rd;
        Instruction phi = Instr::phi(exp.mintVector(W), {});
        phi.size = W;
        ivLanesIdx = static_cast<int>(VB->instructions.size());
        VB->instructions.push_back(phi);
        ivLanesVec = phi.rd;
    }
}

// The lanes, `bytes` wide, of a value the loop moves by `step` a lane (VecPlan::moved), as a
// counter: its first vector iteration's lanes made in VP, then VF steps added each time. One add
// where splatting lane 0's value again is a move, a broadcast and an add, the first two on one
// port (`(3 * i + h) ^ a[i]`: 0.037 ns an element splat, 0.026 for a counter). Else lane 0's value
// this iteration -- the vector body's own clone of its arithmetic -- splat, plus the lanes'
// offsets: for a start that does not expand before the loop, a find-first loop's windows, which do
// not start at `init`, and a loop with a tail, whose copies of the body start from the IV alone.
VReg WidenRun::movedLanesOf(VReg s, int64_t step, int bytes) {
    const Op add = bytes == 8 ? Op::VPADDQ_RR : Op::VPADDD_RR;
    const auto m = std::find_if(p.moved.begin(), p.moved.end(), [&](const VecPlan::Moved& e) { return e.value == s; });
    if (m == p.moved.end()) throw std::logic_error("widenLoop: a moved value the plan does not list");
    const VReg init = expanded.movedStarts[static_cast<size_t>(m - p.moved.begin())];
    const int64_t delta = step * p.vf;
    if (init != NO_REG && !e4 && !tailPlanned && delta == static_cast<int32_t>(delta)) {
        for (const MovedCounter& c : movedCounters)
            if (c.start == m->start && c.step == step && c.bytes == bytes) return c.phi;
        VReg lane0 = init;
        if (p.descending) {   // the window's bottom, VF - 1 iterations on
            lane0 = exp.mint();
            ph.push_back(Instr::sub_ri(lane0, init, step * (p.vf - 1)));
        }
        const Instruction first = vop(add, exp.mintVector(W), splatOf(exp, ph, bytes, true, lane0, W),
                                      laneOffsetsOf(step, bytes), W);
        ph.push_back(first);
        const VReg by = exp.mint();
        ph.push_back(Instr::mov_ri(by, p.descending ? -delta : delta));
        movedCounters.push_back({m->start, step, bytes, exp.mintVector(W), first.rd, splatOf(exp, ph, bytes, true, by, W)});
        return movedCounters.back().phi;
    }
    const VReg lane0 = M.count(s) ? M.at(s) : s;
    const VReg b = splatOf(exp, VB->instructions, bytes, true, lane0, W);
    const Instruction v = vop(add, exp.mintVector(W), b, laneOffsetsOf(step, bytes), W);
    VB->instructions.push_back(v);
    return v.rd;
}

// A value the loop moves (ivLanes), in the loop's lanes.
VReg WidenRun::ivVectorOf(VReg s, int64_t step) {
    if (ivLanesVec != NO_REG && ivRoot(p, defIns, s) == iv.ivPhiResult) return ivLanesVec;
    if (auto it = ivVectors.find(s); it != ivVectors.end()) return it->second;
    const VReg v = movedLanesOf(s, step, laneBytes);
    ivVectors.emplace(s, v);
    return v;
}

// A merged group's blended leaf for `s`, through FP copies (the group's leaves are copy origins).
VReg WidenRun::groupLeafOf(VReg s) {
    for (int hops = 0; leafSubst && hops < 16; ++hops) {
        if (auto it = leafSubst->find(s); it != leafSubst->end()) return it->second;
        const Instruction* d = defInstrOf(defIns, s);
        if (!d || !(isFpRegMove(d->op) || d->op == Op::COPY)) break;
        s = d->rs1;
    }
    return NO_REG;
}

VReg WidenRun::vectorOf(VReg s) {
    if (p.pairF64 && (pairVec.count(s) || (!vec.count(s) && isPairValue(s)))) {
        const Instruction* d = defInstrOf(defIns, s);
        throw std::logic_error("widenLoop: a double of an f32 loop's pairs read as one vector: v" +
                               std::to_string(static_cast<int>(s.num())) + " = " + (d ? renderInstr(*d) : "?"));
    }
    if (const VReg g = groupLeafOf(s); g != NO_REG) return g;
    if (vec.count(s)) return M.at(s);
    if (auto it = p.ivLanes.find(s); it != p.ivLanes.end()) return ivVectorOf(s, it->second);
    // A uniform value through its register copies, so a copy and its source share one
    // splat (a select of the compared values is then recognizably theirs).
    for (int hops = 0; hops < 8; ++hops) {
        const Instruction* d = defInstrOf(defIns, s);
        if (!d || !(d->op == Op::COPY || (d->op == Op::MOV_RR && d->size >= laneBytes)) || vec.count(d->rs1))
            break;
        s = d->rs1;
    }
    if (int64_t bits; constantBits(s, defIns, wideLanes, bits)) return vectorOfImm(bits);
    const VReg u = M.count(s) ? M.at(s) : s;   // a VP clone, or defined before the loop
    if (auto it = bcast.find(u); it != bcast.end()) return it->second;
    // Moved across by its OWN class, not the loop's: an FP loop's bit lanes read integer
    // values too (pow_log's `bits(SH) - 0x800`), and a GPR broadcast as an XMM register reads
    // whatever that register number holds.
    const VReg b = splatOf(exp, splatBlock(), laneBytes, !InstrAccess::isXmmVirtual(u, &fn), u, W);
    bcast.emplace(u, b);
    return b;
}

bool WidenRun::isFloatValue(VReg s, int depth) {
    if (!p.halfF32) return false;
    auto made = [&](VReg v) { return halfVec.count(v) ? 4 : vec.count(v) ? 8 : 0; };
    return fpValueBytes(s, defIns, fn, made, depth) == 4;
}

// Whether merge `bl` of an f64 loop is of floats, half a vector: read off its values, any of them
// (a merge of two constants has none made yet, and its values are what tell its width).
bool WidenRun::mergesFloats(const VecPlan::Blend& bl) {
    const auto& args = bl.phi->callArgs;
    for (size_t a = 0; a < args.size(); ++a)
        if (bl.edgeOf[a] >= 0 && isFloatValue(args[a], 0)) return true;
    return false;
}

bool WidenRun::isPairValue(VReg s) {
    if (!p.pairF64) return false;
    auto made = [&](VReg v) { return pairVec.count(v) ? 8 : vec.count(v) ? 4 : 0; };
    return fpValueBytes(s, defIns, fn, made, 0) == 8;
}

void WidenRun::setPair(VReg s, VReg lo, VReg hi) {
    M[s] = lo;
    pairHi[s] = hi;
    vec.insert(s);
    pairVec.insert(s);
}

VReg WidenRun::pairOf(VReg s, int h) {
    for (int hops = 0; hops < 8 && !vec.count(s); ++hops) {
        const Instruction* d = defInstrOf(defIns, s);
        if (!d || !(d->op == Op::COPY || isFpRegMove(d->op))) break;
        s = d->rs1;
    }
    if (pairVec.count(s)) return h == 0 ? M.at(s) : pairHi.at(s);
    if (vec.count(s))
        throw std::logic_error("widenLoop: a double pair's operand is one vector: v" + std::to_string(static_cast<int>(s.num())));
    InstrVec& at = splatBlock();
    if (int64_t bits; constantBits(s, defIns, true, bits)) {
        if (auto it = constSplatPair.find(bits); it != constSplatPair.end()) return it->second;
        const VReg g = exp.mint();
        at.push_back(Instr::mov_ri(g, bits));
        const VReg b = splatOf(exp, at, 8, true, g, W);
        constSplatPair.emplace(bits, b);
        return b;
    }
    const VReg u = M.count(s) ? M.at(s) : s;   // a VP clone, or defined before the loop
    if (auto it = bcastPair.find(u); it != bcastPair.end()) return it->second;
    const VReg b = splatOf(exp, at, 8, !InstrAccess::isXmmVirtual(u, &fn), u, W);
    bcastPair.emplace(u, b);
    return b;
}

// Half h (0 the low, 1 the high) of vector `v`: its W/2 bytes, VEXTRACTF128 of a ymm or
// VEXTRACTF64X4 of a zmm.
VReg WidenRun::halfOf(VReg v, int h, InstrVec& out) {
    Instruction x = vop(W == kMaxVecBytes ? Op::VEXTRACTF64X4_RRI : Op::VEXTRACTF128_RRI, exp.mintVector(HW), v,
                        NO_REG, W);
    x.imm = h;
    out.push_back(x);
    return x.rd;
}

// The vector whose low half is `lo` and high half `hi` (W/2 bytes each): VINSERTF128 or VINSERTF64X4.
VReg WidenRun::joinHalves(VReg lo, VReg hi, InstrVec& out) {
    Instruction ins = vop(W == kMaxVecBytes ? Op::VINSERTF64X4_RRRI : Op::VINSERTF128_RRRI, exp.mintVector(W), lo,
                          hi, W);
    ins.imm = 1;
    out.push_back(ins);
    return ins.rd;
}

// At 512 bits, the dword lanes' k mask of a double pair's two halves' qword-lane k masks (eight
// bits each, the bits above them clear): klo's below khi's.
VReg WidenRun::joinPairMasks(VReg klo, VReg khi) {
    const Instruction up = Instr::kshiftq(false, exp.mintMask(), khi, 8);
    const Instruction k = Instr::k_rrr(Op::KORQ_KKK, exp.mintMask(), klo, up.rd);
    VB->instructions.push_back(up);
    VB->instructions.push_back(k);
    return k.rd;
}

// Half h of dword mask `mask` as four qword masks: its dwords h*4 .. h*4+3 sign-extended. At 512
// bits the mask is a k of sixteen lanes and half h its eight bits from 8h (the low half the k
// itself: an op on eight qwords reads its low eight bits).
VReg WidenRun::pairMaskOf(VReg mask, int h) {
    auto it = pairMasks.find(mask);
    if (it == pairMasks.end()) {
        if (kMasks()) {
            const Instruction hi = Instr::kshiftq(true, exp.mintMask(), mask, 8);
            VB->instructions.push_back(hi);
            it = pairMasks.emplace(mask, std::make_pair(mask, hi.rd)).first;
        } else {
            const Instruction lo = vop(Op::VPMOVSXDQ_RR, exp.mintVector(W), mask, NO_REG, W);   // reads the low 128
            VB->instructions.push_back(lo);
            const Instruction hi = vop(Op::VPMOVSXDQ_RR, exp.mintVector(W), halfOf(mask, 1, VB->instructions),
                                       NO_REG, W);
            VB->instructions.push_back(hi);
            it = pairMasks.emplace(mask, std::make_pair(lo.rd, hi.rd)).first;
        }
    }
    return h == 0 ? it->second.first : it->second.second;
}

// Half h of a double pair blend: `set`'s lanes where dword mask `mask` holds, `unset`'s elsewhere.
VReg WidenRun::blendPairHalf(VReg unset, VReg set, VReg mask, int h) {
    const Instruction b = kMasks() ? kBlendAt(Op::VBLENDMPD_RR, W, unset, set, pairMaskOf(mask, h))
                                   : Instr::vblendv_rr(Op::VBLENDVPD_RR, exp.mintVector(W), unset, set,
                                                       pairMaskOf(mask, h), W);
    VB->instructions.push_back(b);
    return b.rd;
}

// The low dword of each of a pair's eight qwords, in lane order: VSHUFPS 0x88 takes them as
// lo 0 1, hi 0 1 | lo 2 3, hi 2 3, and VPERMPD 0xD8 puts the qwords in order 0 2 1 3. At 512 bits
// (sixteen qwords) one VPERMT2PS of the two halves by the even dwords 0, 2, ..., 30.
VReg WidenRun::packQwordHalves(VReg lo, VReg hi) {
    if (W == kMaxVecBytes) {
        Instruction v = vop(Op::PERMT2_PS_RRR, exp.mintVector(W), laneOffsetsOf(2, 4), lo, W);
        v.rs3 = hi;
        VB->instructions.push_back(v);
        return v.rd;
    }
    Instruction s = vop(Op::VSHUFPS_RRRI, exp.mintVector(W), lo, hi, W);
    s.imm = 0x88;
    VB->instructions.push_back(s);
    Instruction q = vop(Op::VPERMPD_RRI, exp.mintVector(W), s.rd, NO_REG, W);
    q.imm = 0xD8;
    VB->instructions.push_back(q);
    return q.rd;
}

// Scalar `s`'s pair from eight dword lanes `x` (floats or ints): each half's four through
// widening convert `cvt` (VCVTPS2PD / VCVTDQ2PD ymm, xmm).
void WidenRun::widenToPair(VReg s, Op cvt, VReg x) {
    const Instruction lo = vop(cvt, exp.mintVector(W), x, NO_REG, W);   // reads the low half
    VB->instructions.push_back(lo);
    const Instruction hi = vop(cvt, exp.mintVector(W), halfOf(x, 1, VB->instructions), NO_REG, W);
    VB->instructions.push_back(hi);
    setPair(s, lo.rd, hi.rd);
}

// Double pair `s` as eight dword lanes: each half through narrowing convert `cvt` (VCVTPD2PS /
// VCVTTPD2DQ xmm, ymm -- its size the SOURCE's 32 bytes, VEX.L), the two joined.
VReg WidenRun::narrowPair(Op cvt, VReg s) {
    const Instruction lo = vop(cvt, exp.mintVector(HW), pairOf(s, 0), NO_REG, W);
    const Instruction hi = vop(cvt, exp.mintVector(HW), pairOf(s, 1), NO_REG, W);
    VB->instructions.push_back(lo);
    VB->instructions.push_back(hi);
    return joinHalves(lo.rd, hi.rd, VB->instructions);
}

VReg WidenRun::vectorOfFor(VReg s, bool half) {
    if (const VReg g = groupLeafOf(s); g != NO_REG) return g;
    if (vec.count(s)) return M.at(s);
    return half ? vectorOfHalf(s) : vectorOf(s);
}

// vectorOf for a float of half-width lanes: a 16-byte broadcast of the constant or uniform value.
VReg WidenRun::vectorOfHalf(VReg s) {
    for (int hops = 0; hops < 8; ++hops) {
        const Instruction* d = defInstrOf(defIns, s);
        if (!d || !(d->op == Op::COPY || isFpRegMove(d->op)) || vec.count(d->rs1)) break;
        s = d->rs1;
    }
    InstrVec& at = splatBlock();
    auto splat16 = [&](VReg scalar) {
        Instruction b = broadcastInto(exp.mintVector(HW), scalar, false);
        b.size = HW;
        at.push_back(b);
        return b.rd;
    };
    if (int64_t bits; constantBits(s, defIns, false, bits)) {
        if (auto it = constSplatHalf.find(bits); it != constSplatHalf.end()) return it->second;
        const VReg g = exp.mint();
        at.push_back(Instr::mov_ri(g, bits));
        Instruction mv{Op::VMOVD_XR};
        mv.rd = exp.mintVector(kXmmBytes);
        mv.rs1 = g;
        mv.size = 4;
        at.push_back(mv);
        const VReg b = splat16(mv.rd);
        constSplatHalf.emplace(bits, b);
        return b;
    }
    const VReg u = M.count(s) ? M.at(s) : s;
    if (auto it = bcastHalf.find(u); it != bcastHalf.end()) return it->second;
    const VReg b = splat16(u);
    bcastHalf.emplace(u, b);
    return b;
}

VReg WidenRun::mintMaskValue() { return kMasks() ? exp.mintMask() : exp.mintVector(W); }

VReg WidenRun::maskAnd(VReg a, VReg b) {
    const Instruction v = kMasks() ? Instr::k_rrr(Op::KANDQ_KKK, exp.mintMask(), a, b)
                                   : vop(Op::VPAND_RR, exp.mintVector(W), a, b, W);
    VB->instructions.push_back(v);
    return v.rd;
}

VReg WidenRun::maskAndNot(VReg a, VReg b) {
    const Instruction v = kMasks() ? Instr::k_rrr(Op::KANDNQ_KKK, exp.mintMask(), a, b)
                                   : vop(Op::VPANDN_RR, exp.mintVector(W), a, b, W);
    VB->instructions.push_back(v);
    return v.rd;
}

VReg WidenRun::maskOr(VReg a, VReg b) {
    const Instruction v = kMasks() ? Instr::k_rrr(Op::KORQ_KKK, exp.mintMask(), a, b)
                                   : vop(Op::VPOR_RR, exp.mintVector(W), a, b, W);
    VB->instructions.push_back(v);
    return v.rd;
}

// At 512 within the lanes (KXORQ with every lane's bit), so no k mask has a bit above them: a
// find-first loop's TZCNT reads a mask's GPR whole.
VReg WidenRun::maskNot(VReg a) {
    // The complement of one made here is what it was made from, which dominates it: a branch's
    // fall side under a compare whose own lanes are a complement (`<=` as not `>`).
    if (const auto it = complementOf.find(a); it != complementOf.end()) return it->second;
    const Instruction v = kMasks() ? Instr::k_rrr(Op::KXORQ_KKK, exp.mintMask(), a, laneOnes())
                                   : vop(Op::VPXOR_RR, exp.mintVector(W), a, vectorOfImm(-1), W);
    VB->instructions.push_back(v);
    complementOf.emplace(v.rd, a);
    return v.rd;
}

VReg WidenRun::maskZero() {
    if (!kMasks()) return vectorOfImm(0);
    if (zeroMask == NO_REG) {   // in VP, which every use is dominated by
        const VReg g = exp.mint();
        zeroMask = exp.mintMask();
        ph.push_back(Instr::mov_ri(g, 0));
        ph.push_back(Instr::kmovq_kr(zeroMask, g));
    }
    return zeroMask;
}

// A 512-bit whole-vector load or store under mask `k`: a load zeroes the lanes it skips (and so
// reads nothing there, nor faults), a store writes only k's. A dword integer stream moves as
// VMOVUPS: VMOVDQU's EVEX form (vmovdqu64) masks qwords.
void WidenRun::maskAccess(Instruction& c, VReg k) {
    // (A byte stream moves as VMOVDQU8, whose EVEX form masks bytes.)
    if (isMemLoad(c.op)) {
        if (c.op == Op::VMOVDQU_RM && laneBytes == 4) c.op = Op::VMOVUPS_RM;
        if (c.op == Op::VMOVDQU_RM && laneBytes == 1) c.op = Op::VMOVDQU8_RM;
        c.evexBits |= kEvexZeroing;
    } else if (isMemStore(c.op)) {
        if (c.op == Op::VMOVDQU_MR && laneBytes == 4) c.op = Op::VMOVUPS_MR;
        if (c.op == Op::VMOVDQU_MR && laneBytes == 1) c.op = Op::VMOVDQU8_MR;
    } else {
        throw std::logic_error("widenLoop: a masked access that neither loads nor stores: " + renderInstr(c));
    }
    if (maskLaneBytes(c.op) != laneBytes)
        throw std::logic_error("widenLoop: a masked access whose op masks no " + std::to_string(laneBytes) +
                               "-byte lane: " + renderInstr(c));
    c.mask = k;
}

// `x` with every lane's sign bit flipped, where x is `y - k`, `k - y` or `y + k` for a splat k:
// flipping a lane's top bit is adding it, which has no carry out, so the flip moves onto k and is
// made once, in VP. The sum x is left to whatever else reads it. NO_REG where x is no such sum.
// Not inside a region branched over, whose splats are the region's own (splatBlock).
VReg WidenRun::flippedThroughSum(VReg x, int64_t signBits) {
    static const bool on = kLoopVecFlipFold.asBool();
    if (!on || !regionStack.empty()) return NO_REG;
    const Op add = packedIntOf(Op::ADD_RR, laneBytes), sub = packedIntOf(Op::SUB_RR, laneBytes);
    const auto d = std::find_if(VB->instructions.rbegin(), VB->instructions.rend(),
                                [&](const Instruction& in) { return in.rd == x; });
    if (d == VB->instructions.rend() || (d->op != add && d->op != sub) || d->size != W) return NO_REG;
    auto flippedSplatOf = [&](VReg k) -> VReg {
        for (const auto& [imm, splat] : constSplat)
            if (splat == k) return vectorOfImm(imm ^ signBits);
        if (const auto it = flippedSplat.find(k); it != flippedSplat.end()) return it->second;
        if (std::none_of(bcast.begin(), bcast.end(), [&](const auto& e) { return e.second == k; })) return NO_REG;
        const Instruction f = vop(Op::VPXOR_RR, exp.mintVector(W), k, vectorOfImm(signBits), W);
        ph.push_back(f);
        flippedSplat.emplace(k, f.rd);
        return f.rd;
    };
    const Op op = d->op;
    VReg a = d->rs1, b = d->rs2;
    if (const VReg k = flippedSplatOf(b); k != NO_REG) b = k;
    else if (const VReg j = flippedSplatOf(a); j != NO_REG) a = j;
    else return NO_REG;
    const Instruction v = vop(op, exp.mintVector(W), a, b, W);
    VB->instructions.push_back(v);
    return v.rd;
}

VReg WidenRun::laneMask(LaneMask m) {
    // A narrow lane compared wider (planNarrowCompare): zero-extended lanes order unsigned
    // whatever the Jcc; sign-extended ones keep the Jcc's order, since sign extension
    // keeps both the signed and the unsigned order of the lanes.
    if (laneBytes < 4 && !flags.narrowSx && flags.width > laneBytes) {
        if (m == LaneMask::Gt) m = LaneMask::UGt;
        else if (m == LaneMask::Lt) m = LaneMask::ULt;
    }
    if (auto it = masks.find(m); it != masks.end()) return it->second;
    if (kMasks()) {
        // VPCMP[U]D / Q into k: the order and the signedness in the op and its predicate (1 LT,
        // 6 NLE, 0 EQ), no bias, no swap; a lane's sign bit is `a < 0`.
        if (laneBytes != 1 && laneBytes != 4 && laneBytes != 8)
            throw std::logic_error("widenLoop: a k-mask compare of " + std::to_string(laneBytes) + "-byte lanes");
        auto cmp = [&](bool uns, VReg x, VReg y, int pred) {
            const Op op = laneBytes == 8 ? (uns ? Op::VPCMPUQ_KRRI : Op::VPCMPQ_KRRI)
                        : laneBytes == 4 ? (uns ? Op::VPCMPUD_KRRI : Op::VPCMPD_KRRI)
                                         : (uns ? Op::VPCMPUB_KRRI : Op::VPCMPB_KRRI);
            const Instruction c = vcmpk(op, exp.mintMask(), x, y, W, pred);
            VB->instructions.push_back(c);
            return c.rd;
        };
        VReg r = NO_REG;
        switch (m) {
            case LaneMask::Gt:   r = cmp(false, flags.a, flags.b, 6); break;
            case LaneMask::Lt:   r = cmp(false, flags.a, flags.b, 1); break;
            case LaneMask::UGt:  r = cmp(true, flags.a, flags.b, 6); break;
            case LaneMask::ULt:  r = cmp(true, flags.a, flags.b, 1); break;
            case LaneMask::Eq:   r = cmp(false, flags.a, flags.b, 0); break;
            case LaneMask::Zero: r = cmp(false, flags.a, vectorOfImm(0), 0); break;
            case LaneMask::Sign: r = cmp(false, flags.a, vectorOfImm(0), 1); break;
            case LaneMask::Fp:
                throw std::logic_error("widenLoop: an FP compare's lanes are fpCompareMask's, not laneMask's");
        }
        masks.emplace(m, r);
        return r;
    }
    auto emit = [&](Op op, VReg x, VReg y) {
        const Instruction v = vop(op, exp.mintVector(W), x, y, W);
        VB->instructions.push_back(v);
        return v.rd;
    };
    // Unsigned order is signed order with every sign bit flipped.
    const int64_t signBits = laneBytes == 1 ? INT8_MIN : laneBytes == 2 ? INT16_MIN
                           : laneBytes == 4 ? INT32_MIN : INT64_MIN;
    auto biased = [&](VReg x) {
        // A constant b's flip is the constant's own (one splat), not an xor every iteration.
        if (x == flags.b && flags.bConst) return vectorOfImm(flags.bImm ^ signBits);
        if (const VReg f = flippedThroughSum(x, signBits); f != NO_REG) return f;
        return emit(Op::VPXOR_RR, x, vectorOfImm(signBits));
    };
    // The lanes' width: an int loop's elements, or a float loop's bit lanes (not w4 alone,
    // which would give qword compares on a float loop's dwords).
    const Op gt = packedCmpGtOf(laneBytes), eq = packedCmpEqOf(laneBytes);
    VReg r = NO_REG;
    switch (m) {
        case LaneMask::Gt:   r = emit(gt, flags.a, flags.b); break;
        case LaneMask::Lt:   r = emit(gt, flags.b, flags.a); break;
        case LaneMask::UGt:  r = emit(gt, biased(flags.a), biased(flags.b)); break;
        case LaneMask::ULt:  r = emit(gt, biased(flags.b), biased(flags.a)); break;
        case LaneMask::Eq:   r = emit(eq, flags.a, flags.b); break;
        case LaneMask::Zero: r = emit(eq, flags.a, vectorOfImm(0)); break;
        case LaneMask::Sign:
            // VBLENDV reads each lane's sign bit; words have none, and VPBLENDVB and VPMOVMSKB read
            // each byte's.
            r = laneBytes == 2 ? emit(gt, vectorOfImm(0), flags.a) : flags.a;
            break;
        case LaneMask::Fp:
            throw std::logic_error("widenLoop: an FP compare's lanes are fpCompareMask's, not laneMask's");
    }
    masks.emplace(m, r);
    return r;
}

// The complement of order mask `m` against a constant b as the opposite strict compare, no
// complement made: `x >= C` is `x > C - 1`, `x <= C` is `x < C + 1` (signed or unsigned, at the
// lanes' width; LLVM's canonical form for a branch's `uge`). NO_REG where the flags are no such
// compare or C - 1 / C + 1 leaves the width's range (then every lane, or none, holds).
VReg WidenRun::strictAgainstConst(LaneMask m) {
    static const bool on = kLoopVecStrictConst.asBool();
    if (!on || !flags.bConst || flags.kind != LaneFlags::Cmp || flags.width != laneBytes ||
        (laneBytes != 4 && laneBytes != 8))
        return NO_REG;
    const bool u = m == LaneMask::UGt || m == LaneMask::ULt;
    const bool down = m == LaneMask::Lt || m == LaneMask::ULt;   // ~(x < C): x > C - 1
    if (m != LaneMask::Gt && m != LaneMask::Lt && !u) return NO_REG;
    int64_t c = flags.bImm;
    if (laneBytes == 4) c = u ? int64_t(uint32_t(c)) : int64_t(int32_t(c));
    const int64_t lo = u ? 0 : laneBytes == 4 ? INT32_MIN : INT64_MIN;
    const int64_t hi = laneBytes == 4 ? (u ? int64_t(UINT32_MAX) : INT32_MAX) : (u ? int64_t(-1) : INT64_MAX);
    if (laneBytes == 8 && u) {   // unsigned 64-bit bounds, compared as unsigned
        if (down ? uint64_t(c) == 0 : uint64_t(c) == UINT64_MAX) return NO_REG;
    } else if (down ? c == lo : c == hi) {
        return NO_REG;
    }
    const LaneMask opp = m == LaneMask::Gt ? LaneMask::Lt : m == LaneMask::Lt ? LaneMask::Gt
                       : m == LaneMask::UGt ? LaneMask::ULt : LaneMask::UGt;
    // The compare against the moved constant, outside the masks' cache (they are flags.b's).
    const LaneFlagState saved = flags;
    std::map<LaneMask, VReg> savedMasks;
    savedMasks.swap(masks);
    flags.bImm = down ? c - 1 : c + 1;
    flags.b = vectorOfImm(flags.bImm);
    const VReg r = laneMask(opp);
    flags = saved;
    masks.swap(savedMasks);
    return r;
}

// `cmovcc rd, rs1, rs2` (rd = cc ? rs2 : rs1) as a blend: rs2's lane where the mask is set.
Instruction WidenRun::laneSelect(const Instruction& in) {
    LaneCond c;
    if ((flags.a == NO_REG && flags.kind != LaneFlags::Fp) || !laneCondOf(in.op, flags.kind, c))
        throw std::logic_error("widenLoop: a select with no lane flags: " + renderInstr(in));
    VReg x = vectorOf(in.rs1), y = vectorOf(in.rs2);
    if (c.swap) std::swap(x, y);              // y where the mask holds, else x
    // A select of the two values it compared is their max or min, one op where the lanes have
    // one (packedMinMaxOf: dwords, and qwords at v4) instead of a compare and a blend;
    // `t = -v ; t < 0 ? v : t` is |v| (vpabsd).
    if (flags.kind == LaneFlags::Cmp && c.mask != LaneMask::Eq) {
        // The greater of the two compared values: a for Gt / UGt, b for Lt / ULt.
        const bool gtA = c.mask == LaneMask::Gt || c.mask == LaneMask::UGt;
        const bool uns = c.mask == LaneMask::UGt || c.mask == LaneMask::ULt;
        const VReg greater = gtA ? flags.a : flags.b, lesser = gtA ? flags.b : flags.a;
        if ((y == greater && x == lesser) || (y == lesser && x == greater)) {
            const Op op = packedMinMaxOf(laneBytes, y == greater, uns);
            if (op != OpRegistry::NOP) return vop(op, exp.mintVector(W), flags.a, flags.b, W);
        }
    }
    if (laneBytes == 4 && flags.kind == LaneFlags::Result && c.mask == LaneMask::Sign && flags.b != NO_REG &&
        y == flags.b && x == flags.a)
        return vop(Op::VPABSD_RR, exp.mintVector(W), flags.b, NO_REG, W);
    const VReg m = condMask(c);
    if (kMasks()) return kBlend(x, y, m);
    // A zero arm: the other arm where the mask holds (or does not). Not a sign mask, whose lanes
    // are set in their top bit alone.
    static const bool zeroSelect = kLoopVecZeroSelect.asBool();
    if (const auto zero = constSplat.find(0); zeroSelect && c.mask != LaneMask::Sign && zero != constSplat.end()) {
        if (x == zero->second) return vop(Op::VPAND_RR, exp.mintVector(W), m, y, W);
        if (y == zero->second) return vop(Op::VPANDN_RR, exp.mintVector(W), m, x, W);
    }
    const Op blend = laneBytes < 4 ? Op::VPBLENDVB_RR : laneBytes == 4 ? Op::VBLENDVPS_RR : Op::VBLENDVPD_RR;
    return Instr::vblendv_rr(blend, exp.mintVector(W), x, y, m, W);
}

// `set`'s lanes where k mask `k` holds, `unset`'s elsewhere: VBLENDM by the lanes' width (as
// VBLENDV's PS / PD, the integer forms for an integer loop).
Instruction WidenRun::kBlend(VReg unset, VReg set, VReg k) {
    const Op op = laneBytes == 1 ? Op::VPBLENDMB_RR
                : laneBytes == 8 ? (p.intLanes ? Op::VPBLENDMQ_RR : Op::VBLENDMPD_RR)
                                 : (p.intLanes ? Op::VPBLENDMD_RR : Op::VBLENDMPS_RR);
    return kBlendAt(op, W, unset, set, k);
}

// The same by `op` at `width` bytes: an f64 loop's half-width floats (VBLENDMPS on a ymm, the k
// mask's bit i its float i as its double i's).
Instruction WidenRun::kBlendAt(Op op, uint8_t width, VReg unset, VReg set, VReg k) {
    Instruction b = vop(op, exp.mintVector(width), unset, set, width);
    b.mask = k;
    return b;
}

// The lanes running `inp`'s block (VecPlan::Predicate), NO_REG where every lane does.
VReg WidenRun::maskOfBlock(const Instruction* inp) {
    auto it = p.pred.blockOf.find(inp);
    if (it == p.pred.blockOf.end()) return NO_REG;
    return blockMask(it->second);
}

// The lanes branch `b` sends to its `taken` side, or the rest: the compare's lanes, made at the
// compare (BranchLanes::taken), and their complement where first read.
VReg WidenRun::sideLanes(int b, bool taken) {
    BranchLanes& l = branchLanes[static_cast<size_t>(b)];
    if (l.taken == NO_REG && l.lazy) {   // a window region's branch: from its compare's flags, here
        const LaneFlagState savedFlags = flags;
        std::map<LaneMask, VReg> savedMasks;
        savedMasks.swap(masks);
        flags = l.flags;
        VReg m = laneMask(l.mask);
        flags = savedFlags;
        masks.swap(savedMasks);
        if (l.swap) m = maskNot(m);
        l.taken = m;
    }
    if (l.taken == NO_REG)
        throw std::logic_error("widenLoop: a branch's lanes read before its compare: " +
                               renderInstr(*p.pred.branches[static_cast<size_t>(b)].cmp));
    if (taken) return l.taken;
    if (l.fall == NO_REG) l.fall = maskNot(l.taken);
    return l.fall;
}

// The lanes taking in-edge `e` of block `k`: its source's lanes AND its side's of the source's
// branch, or the source's alone for its one successor (LLVM's createEdgeMask). NO_REG: every lane.
VReg WidenRun::edgeMask(int k, int e) {
    if (edgeMasks.empty()) {
        edgeMasks.resize(p.pred.blocks.size());
        for (size_t b = 0; b < p.pred.blocks.size(); ++b) edgeMasks[b].assign(p.pred.blocks[b].in.size(), NO_REG);
    }
    VReg& cached = edgeMasks[static_cast<size_t>(k)][static_cast<size_t>(e)];
    if (cached != NO_REG) return cached;
    const VecPlan::InEdge& ed = p.pred.blocks[static_cast<size_t>(k)].in[static_cast<size_t>(e)];
    cached = sideWithin(ed.src, ed.branch, ed.taken);
    return cached;
}

// Block `src`'s lanes that branch `b` (-1: none, its one successor) sends to its `taken` side.
VReg WidenRun::sideWithin(int src, int b, bool taken) { return sideWithinMask(blockMask(src), b, taken); }

// The same within lanes `s` (NO_REG: every lane) standing for the source block's: an edge's mask
// built on maskModulo's lanes, sideWithin's own when s is the block's mask.
VReg WidenRun::sideWithinMask(VReg s, int b, bool taken) {
    if (b < 0) return s;
    if (s == NO_REG) return sideLanes(b, taken);
    // Each AND is made once: the cache is keyed by its lanes and side.
    const auto key = std::make_tuple(s, b, taken);
    if (auto it = withinCache.find(key); it != withinCache.end()) return it->second;
    // The fall side within the source's lanes: one ANDN of the Jcc side's, no complement made.
    const VReg side = sideLanes(b, true);
    const VReg both = taken ? maskAnd(s, side) : maskAndNot(side, s);
    withinCache[key] = both;
    return both;
}

// Block `k`'s lanes modulo `terms`, lanes an OR being built already holds: a block entered only by
// one branch's side whose other side's lanes are in terms adds nothing past its source's lanes
// (P & ~R with R in the OR gives OR | (P & ...) == OR | (... over P alone)), so that AND is dropped;
// a hop that is not one stays an AND on the lanes above it. `own` when nothing was dropped: the
// block's own mask, NOT made here -- a caller takes its cached edge mask, which a branched-over
// region left keeps for its exits where the block masks inside it are gone. Else `lanes`
// (NO_REG: every lane).
WidenRun::ModLanes WidenRun::maskModulo(int k, const std::vector<VReg>& terms) {
    const VecPlan::PBlock& sb = p.pred.blocks[static_cast<size_t>(k)];
    if (sb.all) return {NO_REG, false};
    if (sb.in.size() != 1 || sb.in[0].branch < 0) return {NO_REG, true};
    const VecPlan::InEdge& in = sb.in[0];
    const BranchLanes& l = branchLanes[static_cast<size_t>(in.branch)];
    // A branch with no lanes here -- inside a branched-over region already left, whose lanes do
    // not reach on -- leaves the block its own mask: nothing is rebuilt across it.
    if (l.taken == NO_REG && !l.lazy) {
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("LoopVec", "  mask %s: its branch's lanes are not here -- the block's own\n",
                            blockId(sb.blk).c_str());
        return {NO_REG, true};
    }
    const VReg other = in.taken ? l.fall : l.taken;
    if (other != NO_REG && std::find(terms.begin(), terms.end(), other) != terms.end()) {
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("LoopVec", "  mask %s: its branch's other side is in the OR -- the AND dropped\n",
                            blockId(sb.blk).c_str());
        const ModLanes up = maskModulo(in.src, terms);
        return up.own ? ModLanes{blockMask(in.src), false} : up;
    }
    const ModLanes up = maskModulo(in.src, terms);
    if (up.own) return {NO_REG, true};   // nothing dropped above: the block's own
    return {sideWithinMask(up.lanes, in.branch, in.taken), false};
}

// In-edge `e` of block `k`'s lanes, modulo `terms` (maskModulo).
VReg WidenRun::edgeMaskModulo(int k, int e, const std::vector<VReg>& terms) {
    const VecPlan::PBlock& b = p.pred.blocks[static_cast<size_t>(k)];
    const VecPlan::InEdge& ed = b.in[static_cast<size_t>(e)];
    static const bool orChain = kLoopVecOrChain.asBool();
    if (cfgDebugActive())
        CFG_DEBUG_PRINT("LoopVec", "  mask %s: edge from %s, branch %d (lanes %s)\n", blockId(b.blk).c_str(),
                        blockId(p.pred.blocks[static_cast<size_t>(ed.src)].blk).c_str(), ed.branch,
                        ed.branch < 0 ? "-" : (branchLanes[static_cast<size_t>(ed.branch)].taken != NO_REG ? "made"
                                               : branchLanes[static_cast<size_t>(ed.branch)].lazy ? "lazy" : "NONE"));
    const ModLanes mod = orChain ? maskModulo(ed.src, terms) : ModLanes{NO_REG, true};
    return mod.own ? edgeMask(k, e) : sideWithinMask(mod.lanes, ed.branch, ed.taken);
}

// The lanes running block `k`: the OR of its in-edges' (LLVM's createBlockInMask), NO_REG for a
// block every lane runs (VecPlan::PBlock::all, the header among them).
VReg WidenRun::blockMask(int k) {
    const VecPlan::PBlock& b = p.pred.blocks[static_cast<size_t>(k)];
    if (b.all) return NO_REG;
    if (blockMasks.empty()) blockMasks.assign(p.pred.blocks.size(), NO_REG);
    if (blockMasks[static_cast<size_t>(k)] != NO_REG) return blockMasks[static_cast<size_t>(k)];
    VReg acc = NO_REG;
    std::vector<VReg> terms;   // what acc ORs
    // The in-edges by their sources' place in the body (an OR in any order is the same lanes), so
    // an earlier branch's lanes are in acc before the edges of the blocks past its other side.
    std::vector<size_t> order(b.in.size());
    for (size_t e = 0; e < order.size(); ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return b.in[x].src < b.in[y].src; });
    for (const size_t e : order) {
        // An edge's lanes modulo what acc already holds (maskModulo): `a || b || c`'s block is
        // a | b | c, not a | (~a & b) | (~a & ~b & c), and `a || (b && c)`'s is a | (b & c).
        const VReg m = edgeMaskModulo(k, static_cast<int>(e), terms);
        terms.push_back(m);
        if (m == NO_REG)
            throw std::logic_error("widenLoop: an every-lane edge into a block not every lane runs (" +
                                   blockId(b.blk) + ")");
        if (acc == NO_REG) {
            acc = m;
            continue;
        }
        acc = maskOr(acc, m);
    }
    blockMasks[static_cast<size_t>(k)] = acc;
    return acc;
}

// A store in an arm under its block's lanes: VMASKMOV `masked` (the mask in rs3), or at 512 the
// store itself under the k mask.
void WidenRun::maskIfInArm(const Instruction* inp, Instruction& st, Op masked) {
    const VReg m = maskOfBlock(inp);
    if (m == NO_REG) return;
    if (kMasks()) {
        maskAccess(st, m);
        return;
    }
    st.op = masked;
    st.rs3 = m;
}

// A load in the arm, the packed load `ld` (base rs1) made the masked load: the mask
// in rs1, the address moved to rs2 / rs3; at 512 the load itself, zero-masked by k.
void WidenRun::maskLoadIfInArm(const Instruction* inp, Instruction& ld, Op masked) {
    const VReg m = maskOfBlock(inp);
    if (m == NO_REG) return;
    if (kMasks()) {
        maskAccess(ld, m);
        return;
    }
    const VReg base = memBaseReg(ld), index = memIndexReg(ld);
    ld.op = masked;
    ld.rs1 = m;
    ld.rs2 = NO_REG;
    ld.rs3 = NO_REG;
    setMemBaseReg(ld, base);
    setMemIndexReg(ld, index);
}

int WidenRun::memSumOf(const Instruction* in) {
    for (size_t ri = 0; ri < p.reductions.size(); ++ri)
        if (p.reductions[ri].load == in || p.reductions[ri].store == in) return static_cast<int>(ri);
    return -1;
}

// The ordered sum (its index) one of whose steps `in` is, or -1.
int WidenRun::orderedSumOf(const Instruction* in) {
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        const PlanReduction& r = p.reductions[ri];
        if (r.ordered && std::find(r.chain.begin(), r.chain.end(), in) != r.chain.end())
            return static_cast<int>(ri);
    }
    return -1;
}

int WidenRun::mapMemberOf(int chunk, int lane) {
    return (chunk * p.vf + lane) % p.mapG;
}

// A flat map's lane l of chunk c holds member (c VF + l) mod mapG. A vector of one value
// a lane is a blend of one vector per distinct value (VPBLENDD, a qword lane two dwords; at 512
// bits VPBLENDM on a constant k mask, a bit a lane); VF <= 16, so the distinct values are found
// by a scan.
VReg WidenRun::blendByLane(const std::vector<VReg>& byLane, InstrVec& out) {
    const int dw = laneBytes / 4;
    VReg acc = byLane[0];
    for (size_t l = 1; l < byLane.size(); ++l) {
        const VReg v = byLane[l];
        if (std::find(byLane.begin(), byLane.begin() + static_cast<std::ptrdiff_t>(l), v) !=
            byLane.begin() + static_cast<std::ptrdiff_t>(l))
            continue;   // blended in at its first lane
        int64_t bits = 0;
        for (size_t k = l; k < byLane.size(); ++k)
            if (byLane[k] == v)
                bits |= kMasks() ? int64_t(1) << k : int64_t((1 << dw) - 1) << (static_cast<int>(k) * dw);
        if (kMasks()) {   // the mask a constant: built once in VP, wherever the blend goes
            const Instruction b = kBlend(acc, v, constMask(bits, ph));
            out.push_back(b);
            acc = b.rd;
            continue;
        }
        Instruction b = vop(Op::VPBLENDD_RRRI, exp.mintVector(W), acc, v, W);
        b.imm = bits;
        out.push_back(b);
        acc = b.rd;
    }
    return acc;
}

// A mixed operand's vector for a chunk (VecPlan::mapMixed), built in VP from the members'
// invariant values, one per lane pattern; NO_REG if `inp`'s `slot` is no mixed operand.
VReg WidenRun::mapOperand(const Instruction* inp, VecPlan::MapSlot slot, int chunk) {
    if (!p.mapG) return NO_REG;
    auto it = p.mapMixed.find(inp);
    if (it == p.mapMixed.end()) return NO_REG;
    for (const VecPlan::MapMixed& mixed : it->second) {
        if (mixed.slot != slot) continue;
        std::vector<VReg> byLane(static_cast<size_t>(p.vf));
        for (int l = 0; l < p.vf; ++l) {
            const VecPlan::MapValue& v = mixed.byMember[static_cast<size_t>(mapMemberOf(chunk, l))];
            byLane[static_cast<size_t>(l)] = v.reg == NO_REG ? vectorOfImm(v.imm) : vectorOf(v.reg);
        }
        auto [b, fresh] = mapBlends.emplace(byLane, NO_REG);
        if (fresh) b->second = blendByLane(byLane, ph);
        return b->second;
    }
    return NO_REG;
}

void WidenRun::prepareBody() {
    for (const VecPlan::Gather& g : p.gathers) {
        gatherAt[g.load] = &g;
        gatherAddr.insert(g.addr.begin(), g.addr.end());
        gatherAddr.insert(g.idxOps.begin(), g.idxOps.end());
    }
    // A descending loop's phi is its window's top (k); the body addresses from the bottom,
    // k - (VF - 1), lane 0's iteration and the lowest address.
    if (p.descending) {
        const VReg low = exp.mintLike(iv.ivPhiResult);
        VB->instructions.push_back(withSize(Instr::sub_ri(low, viv, p.vf - 1), ivSize));
        M[iv.ivPhiResult] = low;
    }
    // VecPlan::wideIvExt's `ext(viv)`, once per signedness, here at the top of the body so it
    // dominates every use. Only where each lane is an iteration the scalar loop runs: not a
    // grouped plan (its trip rounds up past the scalar's) nor a find-first loop (its windows run
    // to a hit).
    if (!p.grouped && !p.early.cmp) {
        for (const auto& [ext, c] : p.wideIvExt) {
            const bool sgn = ext->hasFlag(FLAG_SIGNED);
            if (wideViv[sgn] != NO_REG) continue;
            Instruction e{Op::MOVX_RR};
            e.rd = exp.mintLike(ext->rd);
            e.rs1 = viv;
            e.size = ext->size;
            if (sgn) e.setFlag(FLAG_SIGNED);
            VB->instructions.push_back(e);
            wideViv[sgn] = e.rd;
        }
    }
    // The body in order, once. A flat sum (VecPlan::flatU) runs member 0's lane code once per
    // chunk of its groups -- chunk c read 32c bytes on -- the scalar code (addresses) only in
    // the first; a null entry ends a chunk, whose value then goes into the sum.
    // A flat map (VecPlan::mapG) runs its member code, VecPlan::mapCode, once per chunk.
    for (int chunk = 0; chunk < std::max({p.flatU, p.mapG, 1}); ++chunk) {
        for (const Instruction* inp : p.body) {
            if (p.maskFeeds.count(inp)) continue;   // a mask branch's compare and move: its branch makes the lanes
            const VReg d = InstrAccess::getDef(*inp);
            const bool perChunk = p.mapG ? p.mapCode.count(inp) != 0 : d != NO_REG && flatLane(p, d);
            if (chunk == 0 || perChunk) schedule.push_back({inp, chunk});
        }
        if (p.flatU) schedule.push_back({nullptr, chunk});
    }
    for (const VecPlan::MapGroup& g : p.mapGroups) mapLoadGroups += !g.store;
    mapLoadsFirst = kLoopVecFlatMapLoadsFirst && mapLoadGroups * static_cast<size_t>(p.mapG) <= 8;
    flatAcc = p.flatU ? M.at(p.reductions.front().acc) : NO_REG;
}

// A flat map's group, at the access it moves to: chunk c of the group, VF elements from
// member 0's element. A load gives every member's load its vector; a store writes each
// lane's member's value -- its class's lane data, or its own invariant or immediate.
// Every chunk's load vectors read at once, in chunk 0, where they fit in 8 registers: a
// store then never precedes a load in the body, which the unroller requires (its
// dependences are registers only). Legal: chunks touch disjoint elements, a load and a
// store group of one base name the same ones (planFlatMap), and the overlap check covers
// a vector iteration's span.
void WidenRun::mapAccess(const Instruction* inp, int chunk) {
    const size_t gi = p.mapAt.at(inp);
    const VecPlan::MapGroup& g = p.mapGroups[gi];
    auto at = [&](int ch) {
        Instruction c = cfgCloneRemap(*g.src, M);
        OpndAddr* a = c.operandIf<OpndAddr>();
        if (!a) throw std::logic_error("widenLoop: a flat map's access has no register address");
        a->disp += (ch * p.vf - g.srcMember) * laneBytes;
        c.size = W;
        return c;
    };
    if (!g.store) {
        auto load = [&](int ch) {
            Instruction c = at(ch);
            c.op = p.intLanes ? Op::VMOVDQU_RM : packedMoveOf(inp->op);
            c.rd = exp.mintVector(W);
            VB->instructions.push_back(c);
            return c.rd;
        };
        VReg v = NO_REG;
        if (mapLoadsFirst) {
            std::vector<VReg>& byChunk = mapLoaded[gi];
            if (chunk == 0)
                for (int ch = 0; ch < p.mapG; ++ch) byChunk.push_back(load(ch));
            v = byChunk.at(static_cast<size_t>(chunk));
        } else {
            v = load(chunk);
        }
        for (const Instruction* ld : g.members) {
            if (!ld) continue;   // a gap, read whole
            M[ld->rd] = v;
            vec.insert(ld->rd);
        }
        for (const Instruction* ld : g.again) {
            M[ld->rd] = v;
            vec.insert(ld->rd);
        }
        return;
    }
    Instruction c = at(chunk);
    std::vector<VReg> byLane(static_cast<size_t>(p.vf));
    for (int l = 0; l < p.vf; ++l) {
        const int k = mapMemberOf(chunk, l);
        const Instruction& own = *g.members[static_cast<size_t>(k)];
        const Instruction& rep = *g.members[static_cast<size_t>(p.mapRep[static_cast<size_t>(k)])];
        byLane[static_cast<size_t>(l)] = own.op == Op::MOV_MI ? vectorOfImm(own.imm)
                                       : vec.count(rep.rs1) ? M.at(rep.rs1)
                                                            : vectorOf(own.rs1);
    }
    c.op = p.intLanes ? Op::VMOVDQU_MR : packedMoveOf(inp->op);
    c.rs1 = blendByLane(byLane, VB->instructions);
    c.imm = 0;
    VB->instructions.push_back(c);
}

// Chunk c of a flat group's load: VF of its elements on (an extending load's element, the
// source's, is narrower than the lane).
void WidenRun::flatChunk(const Instruction* inp, Instruction& c, int chunk, uint8_t elemBytes) {
    if (!p.flatLoads.count(inp)) return;
    OpndAddr* a = c.operandIf<OpndAddr>();
    if (!a) throw std::logic_error("widenLoop: a flat group's load has no register address");
    a->disp += chunk * p.vf * elemBytes;
}

// A group with gaps: chunk c's lane l holds the group's element first + c*VF + l, kept
// when that position (mod the group's size G) is a member. Built once in VP: the lane
// index plus the chunk's start, its remainder by G (x * ceil(2^16 / G) >> 16 is x / G for
// these small x), compared with each member's position.
VReg WidenRun::flatMask(int chunk) {
    const bool q = laneBytes == 8;
    const int G = p.flatU;
    auto bin = [&](Op op, VReg a, VReg b) {
        const Instruction v = vop(op, exp.mintVector(W), a, b, W);
        ph.push_back(v);
        return v.rd;
    };
    const VReg x = bin(q ? Op::VPADDQ_RR : Op::VPADDD_RR, laneOffsetsOf(1, laneBytes),
                       vectorOfImm(p.flatFirst + chunk * p.vf));
    const Op mul = q ? Op::VPMULUDQ_RR : Op::VPMULLD_RR;
    Instruction quot = vop(packedShiftImmOf(Op::SHR_RI, laneBytes), exp.mintVector(W),
                           bin(mul, x, vectorOfImm((65536 + G - 1) / G)), NO_REG, W);
    quot.imm = 16;
    ph.push_back(quot);
    const VReg rem = bin(q ? Op::VPSUBQ_RR : Op::VPSUBD_RR, x, bin(mul, quot.rd, vectorOfImm(G)));
    // At 512 bits a compare writes a k mask (VPCMPD / Q, predicate 0), the masks ORed by KORQ.
    VReg mask = NO_REG;
    for (int m = 0; m < G; ++m) {
        if (!(p.flatPresent & (1u << m))) continue;
        VReg eq = NO_REG;
        if (kMasks()) {
            const Instruction c = vcmpk(q ? Op::VPCMPQ_KRRI : Op::VPCMPD_KRRI, exp.mintMask(), rem, vectorOfImm(m), W, 0);
            ph.push_back(c);
            eq = c.rd;
        } else {
            eq = bin(q ? Op::VPCMPEQQ_RR : Op::VPCMPEQD_RR, rem, vectorOfImm(m));
        }
        if (mask == NO_REG) {
            mask = eq;
        } else if (kMasks()) {
            const Instruction o = Instr::k_rrr(Op::KORQ_KKK, exp.mintMask(), mask, eq);
            ph.push_back(o);
            mask = o.rd;
        } else {
            mask = bin(Op::VPOR_RR, mask, eq);
        }
    }
    return mask;
}

void WidenRun::emitBody() {
    // The blocks in their order (VecPlan::Predicate), each entered before its first instruction:
    // the regions it leaves and enters, then its blends.
    size_t cur = 0;
    for (const auto& [inp, chunk] : schedule) {
        if (inp) {
            if (auto it = p.pred.blockOf.find(inp); it != p.pred.blockOf.end())
                while (cur < static_cast<size_t>(it->second)) enterBlock(++cur);
            // A merged group (VecPlan::MergeGroup): the other leaf regions are not emitted, the
            // representative reads its leaves blended under the leaf regions' lanes.
            bool absorbed = false;
            size_t repOf = SIZE_MAX;
            for (size_t g = 0; g < p.pred.groups.size(); ++g) {
                absorbed = absorbed || p.pred.groups[g].absorbed.count(inp) != 0;
                if (p.pred.groups[g].nodes.count(inp)) repOf = g;
            }
            if (absorbed) continue;
            if (repOf != SIZE_MAX) {
                makeGroupLeaves(repOf);
                leafSubst = &groupLeaves[repOf];
                leafNodes = &p.pred.groups[repOf].nodes;
            }
        }
        emitScheduled(inp, chunk);
        leafSubst = nullptr;
        leafNodes = nullptr;
    }
    while (cur + 1 < p.pred.blocks.size()) enterBlock(++cur);
    while (!regionStack.empty()) leaveRegion();
    emitPathCounts();
    emitFilter();
    if (VB != VT) {   // past a lane call or a region: into the block closing the loop
        VB->instructions.push_back(Instr::jmp(VT));
        VB = VT;
        bodyOrder.push_back(VT);
    }
}

// Into block k: out of each branched-over region not holding it (the innermost first), into each
// one starting at it (the outermost first), then its blends.
void WidenRun::enterBlock(size_t k) {
    while (!regionStack.empty()) {
        const VecPlan::Region& r = p.pred.regions[static_cast<size_t>(regionStack.back().region)];
        if (static_cast<int>(k) >= r.first && static_cast<int>(k) <= r.last) break;
        leaveRegion();
    }
    for (size_t r = 0; r < p.pred.regions.size(); ++r)
        if (p.pred.regions[r].skip && p.pred.regions[r].first == static_cast<int>(k)) enterRegion(r);
    emitBlends(k);
}

bool WidenRun::lazyLanes(int b) const {
    return std::any_of(p.pred.regions.begin(), p.pred.regions.end(), [&](const VecPlan::Region& r) {
        return r.branch == b && r.skip && r.window != 0;
    });
}

// Into region r's block, past it to its join where no lane takes its side, read off the
// branch's own lanes (never wrong, at worst entered with no lane, which its masks make a no-op):
// none of them for the Jcc side, all of them for the fall-through -- one movmsk either way, no
// complement made -- or, for a window's outside, `vptest t, ~(2^k - 1)`. At 512 bits, a KORTEST of
// the side's k mask, a window's as any other's.
void WidenRun::enterRegion(size_t ri) {
    const VecPlan::Region& r = p.pred.regions[ri];
    BranchLanes& l = branchLanes[static_cast<size_t>(r.branch)];
    // The branch past the region: ZF for no lane, or (a k mask's test) CF for every lane.
    bool skipOnCarry = false;
    if (kMasks()) {
        // A window's lanes too: its compare into k is one instruction, made here (lazyLanes).
        const VReg m = sideLanes(r.branch, true);
        VB->instructions.push_back(Instr::kortest(W / laneBytes, m, m));
        skipOnCarry = !r.taken;   // the fall-through side runs no lane when the Jcc side holds all
    } else if (r.window) {
        Instruction t{Op::VPTEST_RR};
        t.rs1 = l.value;
        t.rs2 = vectorOfImm(static_cast<int64_t>(~(r.window - 1)));
        t.size = W;
        VB->instructions.push_back(t);
    } else {
        const VReg m = exp.mint();
        Instruction mm{Op::VPMOVMSKB_YMM_RR};
        mm.rd = m;
        mm.rs1 = sideLanes(r.branch, true);
        mm.size = 4;
        VB->instructions.push_back(mm);
        VB->instructions.push_back(r.taken ? Instr::cmp_ri(m, 0) : withSize(Instr::cmp_ri(m, -1), 4));
    }
    // The blends this region completes: their other values' vectors, here before the branch, so
    // the join reads them from the edge around the region (a splat or an IV vector made inside it
    // would not dominate that use).
    std::vector<RegionFrame::Completes> completes;
    for (size_t bi = 0; bi < p.pred.blends.size(); ++bi) {
        size_t mine = 0;
        if (blendDone[bi] || !completesIn(ri, bi, mine)) continue;
        const VecPlan::Blend& bl = p.pred.blends[bi];
        const VReg other = bl.phi->callArgs[1 - mine];
        if (isPairValue(other) || isPairValue(bl.phi->callArgs[mine])) {
            completes.push_back({bi, pairOf(other, 0), pairOf(other, 1), false, true, mine});
            continue;
        }
        const bool half = mergesFloats(bl);
        completes.push_back({bi, vectorOfFor(other, half), NO_REG, half, false, mine});
    }
    // The join's zero around the region, made here before the branch. Not cached: the region's
    // own code keeps making its splats inside it (splatBlock), as it would without this one.
    static const bool zeroBefore = kLoopVecJoinZeroBefore.asBool();
    const auto cachedZero = constSplat.find(0);
    const VReg aroundZero = !zeroBefore ? NO_REG : cachedZero != constSplat.end() ? cachedZero->second : splatOfImm(0);
    BasicBlock* blk = cfgMakeBlock(cfg, "vec.arm").ir;
    BasicBlock* join = cfgMakeBlock(cfg, "vec.arm.join").ir;
    VB->instructions.push_back(skipOnCarry ? Instr::jb(join) : Instr::je(join));
    // A region is branched over on the bet that no lane usually takes it (its region's `skip`),
    // so the jump past it is the usual edge. Said on the jump, the region lays out and spills as
    // the cold side: a value its code evicts is restored at its end, not on the loop's back edge.
    VB->instructions.back().setFlag(FLAG_BRANCH_LIKELY);
    VB->instructions.push_back(Instr::jmp(blk));
    if (edgeMasks.empty()) {
        edgeMasks.resize(p.pred.blocks.size());
        for (size_t b = 0; b < p.pred.blocks.size(); ++b) edgeMasks[b].assign(p.pred.blocks[b].in.size(), NO_REG);
    }
    if (blockMasks.empty()) blockMasks.assign(p.pred.blocks.size(), NO_REG);
    RegionFrame f;
    f.region = static_cast<int>(ri);
    f.from = VB;
    f.join = join;
    f.masks = masks;
    f.halfMasks = halfMasks;
    f.pairMasks = pairMasks;
    f.constSplat = constSplat;
    f.constSplatHalf = constSplatHalf;
    f.constSplatPair = constSplatPair;
    f.bcast = bcast;
    f.bcastHalf = bcastHalf;
    f.bcastPair = bcastPair;
    f.ivVectors = ivVectors;
    f.branchLanes = branchLanes;
    f.edgeMasks = edgeMasks;
    f.blockMasks = blockMasks;
    f.withinCache = withinCache;
    f.completes = std::move(completes);
    f.aroundZero = aroundZero;
    regionStack.push_back(std::move(f));
    VB = blk;
    bodyOrder.push_back(blk);
}

// Out of the region into its join. What the rest reads of it -- the masks of its exit's in-edges
// from it, and the values its exit's blends take by them -- made at its end and joined with zero
// from the edge around it, where no lane took the region: those edges' lanes are then none, and so
// the blends take nothing from them. Every cache back to what the blocks before the region made.
void WidenRun::leaveRegion() {
    RegionFrame f = std::move(regionStack.back());
    regionStack.pop_back();
    const VecPlan::Region& r = p.pred.regions[static_cast<size_t>(f.region)];
    const size_t X = static_cast<size_t>(r.exit);
    auto inRegion = [&](int b) { return b >= r.first && b <= r.last; };
    // A double pair's value: `mine` lanes 0-3, `mineHi` 4-7.
    struct Out { VReg mine; VReg mineHi; bool half; VReg scalar; };
    std::vector<Out> outs;
    std::vector<std::pair<size_t, VReg>> edgeOuts;
    for (size_t e = 0; e < p.pred.blocks[X].in.size(); ++e)
        if (inRegion(p.pred.blocks[X].in[e].src)) edgeOuts.push_back({e, edgeMask(static_cast<int>(X), static_cast<int>(e))});
    // The blends it completes: at its end, the Jcc side's value where its lanes are set.
    struct Done { size_t blend; VReg blended; VReg other; VReg blendedHi; VReg otherHi; bool half; };
    std::vector<Done> done;
    for (const RegionFrame::Completes& c : f.completes) {
        const VecPlan::Blend& bl = p.pred.blends[c.blend];
        const VReg lanes = sideLanes(r.branch, true);
        if (c.pair) {
            VReg h[2];
            const VReg o[2] = {c.other, c.otherHi};
            for (int k = 0; k < 2; ++k) {
                const VReg mine = pairOf(bl.phi->callArgs[c.mine], k);
                h[k] = r.taken ? blendPairHalf(o[k], mine, lanes, k) : blendPairHalf(mine, o[k], lanes, k);
            }
            done.push_back({c.blend, h[0], c.other, h[1], c.otherHi, false});
            continue;
        }
        const VReg mine = vectorOfFor(bl.phi->callArgs[c.mine], c.half);
        done.push_back({c.blend, r.taken ? blendLanes(c.other, mine, lanes, c.half) : blendLanes(mine, c.other, lanes, c.half),
                        c.other, NO_REG, NO_REG, c.half});
    }
    for (size_t bi = 0; bi < p.pred.blends.size(); ++bi) {
        const VecPlan::Blend& bl = p.pred.blends[bi];
        if (static_cast<size_t>(bl.block) != X || blendDone[bi]) continue;
        if (std::any_of(done.begin(), done.end(), [&](const Done& d) { return d.blend == bi; })) continue;
        const Instruction& phi = *bl.phi;
        const bool half = mergesFloats(bl);
        for (size_t a = 0; a < phi.callArgs.size(); ++a) {
            if (bl.edgeOf[a] < 0 || !inRegion(p.pred.blocks[X].in[static_cast<size_t>(bl.edgeOf[a])].src)) continue;
            const VReg v = phi.callArgs[a];
            const Instruction* d = defInstrOf(defIns, v);
            auto db = d ? p.pred.blockOf.find(d) : p.pred.blockOf.end();
            if (db == p.pred.blockOf.end() || !inRegion(db->second)) continue;   // made before the region
            if (isPairValue(v)) outs.push_back({pairOf(v, 0), pairOf(v, 1), false, v});
            else outs.push_back({vectorOfFor(v, half), NO_REG, half, v});
        }
    }
    BasicBlock* const end = VB;
    VB->instructions.push_back(Instr::jmp(f.join));
    masks = std::move(f.masks);
    halfMasks = std::move(f.halfMasks);
    pairMasks = std::move(f.pairMasks);
    constSplat = std::move(f.constSplat);
    constSplatHalf = std::move(f.constSplatHalf);
    constSplatPair = std::move(f.constSplatPair);
    bcast = std::move(f.bcast);
    bcastHalf = std::move(f.bcastHalf);
    bcastPair = std::move(f.bcastPair);
    ivVectors = std::move(f.ivVectors);
    branchLanes = std::move(f.branchLanes);
    edgeMasks = std::move(f.edgeMasks);
    blockMasks = std::move(f.blockMasks);
    withinCache = std::move(f.withinCache);
    // Made before the region's branch, the zero dominates what follows its join: cached from here
    // on, as a zero first asked for here would have been.
    if (f.aroundZero != NO_REG && !constSplat.count(0)) constSplat.emplace(0, f.aroundZero);
    BasicBlock* J = f.join;
    auto joinZero = [&](VReg mine, bool half) {
        Instruction phi = Instr::phi(exp.mintVector(half ? HW : W), {});
        phi.size = half ? HW : W;
        addPhiFixup(fixups, J, static_cast<int>(J->instructions.size()), "loopvec-region-join",
                    {{end, mine}, {f.from, half ? halfZero() : f.aroundZero != NO_REG ? f.aroundZero : vectorOfImm(0)}});
        J->instructions.push_back(phi);
        return phi.rd;
    };
    // An edge's mask out of the region: its lanes there, none around it. At 512 a k register's
    // phi (no vector zero stands for a mask).
    auto joinNoLanes = [&](VReg m) {
        if (!kMasks()) return joinZero(m, false);
        Instruction phi = Instr::phi(exp.mintMask(), {});
        phi.size = 8;
        addPhiFixup(fixups, J, static_cast<int>(J->instructions.size()), "loopvec-region-join-mask",
                    {{end, m}, {f.from, maskZero()}});
        J->instructions.push_back(phi);
        return phi.rd;
    };
    for (const auto& [e, m] : edgeOuts) edgeMasks[X][e] = joinNoLanes(m);
    auto merged = [&](VReg blended, VReg other, bool half) {
        Instruction phi = Instr::phi(exp.mintVector(half ? HW : W), {});
        phi.size = half ? HW : W;
        addPhiFixup(fixups, J, static_cast<int>(J->instructions.size()), "loopvec-region-merge",
                    {{end, blended}, {f.from, other}});
        J->instructions.push_back(phi);
        return phi.rd;
    };
    for (const Done& d : done) {
        const VReg out = p.pred.blends[d.blend].phi->rd;
        const VReg lo = merged(d.blended, d.other, d.half);
        if (d.blendedHi != NO_REG) {
            setPair(out, lo, merged(d.blendedHi, d.otherHi, false));
        } else {
            M[out] = lo;
            vec.insert(out);
            if (d.half) halfVec.insert(out);
        }
        blendDone[d.blend] = true;
    }
    for (const Out& o : outs) {
        const VReg lo = joinZero(o.mine, o.half);
        if (o.mineHi != NO_REG) {
            setPair(o.scalar, lo, joinZero(o.mineHi, false));
            continue;
        }
        M[o.scalar] = lo;
        vec.insert(o.scalar);
        if (o.half) halfVec.insert(o.scalar);
    }
    VB = J;
    bodyOrder.push_back(J);
}

// The side of branch b block k's in-edge e comes by: 1 its Jcc side, 0 its fall-through -- an edge
// from b's own block, or out of a region on that side meeting at k. -1 where it is neither.
int WidenRun::sideOfEdge(size_t k, int e, int b) const {
    const VecPlan::InEdge& ed = p.pred.blocks[k].in[static_cast<size_t>(e)];
    const VecPlan::Branch& br = p.pred.branches[static_cast<size_t>(b)];
    if (ed.src == br.block) return ed.branch == b ? (ed.taken ? 1 : 0) : -1;
    for (const VecPlan::Region& r : p.pred.regions)
        if (r.branch == b && r.exit == static_cast<int>(k) && ed.src >= r.first && ed.src <= r.last) return r.taken ? 1 : 0;
    return -1;
}

// Whether region ri completes blend bl (its exit's): a two-value blend its own branch splits, one
// value by the region (`mine`), the other made before it -- outside the body, or in a block before
// the region (a diamond's first region's, its join included). Then the blend is made at the
// region's end and the join takes it or, around the region, the other value: a vector iteration
// that branches over the region runs no blend at all (the old arms' merges, made at an arm's end).
bool WidenRun::completesIn(size_t ri, size_t bi, size_t& mine) const {
    const VecPlan::Region& r = p.pred.regions[ri];
    const VecPlan::Blend& bl = p.pred.blends[bi];
    if (bl.block != r.exit || bl.phi->callArgs.size() != 2 || bl.edgeOf[0] < 0 || bl.edgeOf[1] < 0) return false;
    for (const VecPlan::MergeGroup& grp : p.pred.groups)
        if (grp.rootOf.count(bl.phi->rd)) return false;
    const size_t X = static_cast<size_t>(r.exit);
    const int B = p.pred.blocks[X].idom;
    if (B < 0 || p.pred.branches[static_cast<size_t>(r.branch)].block != B) return false;
    const int s0 = sideOfEdge(X, bl.edgeOf[0], r.branch), s1 = sideOfEdge(X, bl.edgeOf[1], r.branch);
    if (s0 < 0 || s1 < 0 || s0 == s1) return false;
    auto inRegion = [&](int b) { return b >= r.first && b <= r.last; };
    size_t m = SIZE_MAX;
    for (size_t a = 0; a < 2; ++a)
        if (inRegion(p.pred.blocks[X].in[static_cast<size_t>(bl.edgeOf[a])].src)) m = a;
    if (m == SIZE_MAX) return false;
    const Instruction* d = defInstrOf(defIns, bl.phi->callArgs[1 - m]);
    auto db = d ? p.pred.blockOf.find(d) : p.pred.blockOf.end();
    if (db != p.pred.blockOf.end() && db->second >= r.first) return false;   // not made before the region
    mine = m;
    return true;
}

// Group g's leaves (VecPlan::MergeGroup::leaves), once, before its representative's first
// instruction: each the first leaf region's, then each later one's in that region's lanes. The
// leaf regions' lanes are disjoint and cover the construct.
void WidenRun::makeGroupLeaves(size_t g) {
    if (groupLeavesMade[g]) return;
    groupLeavesMade[g] = true;
    const VecPlan::MergeGroup& grp = p.pred.groups[g];
    for (const auto& [mine, each] : grp.leaves) {
        VReg acc = vectorOf(each[0]);
        for (size_t s = 1; s < each.size(); ++s)
            acc = blendLanes(acc, vectorOf(each[s]), blockMask(p.pred.regions[grp.leafRegions[s]].first), false);
        groupLeaves[g][mine] = acc;
    }
}

// Block k's blends: each phi's first incoming value, then each other edge's in that edge's lanes
// (VecPlan::Blend; LLVM's convertPhisToBlends). A block's in-edges' lanes are disjoint and cover
// its own, so each lane takes the value of the path it came by. A merged group's phi takes the
// representative's tree, which already holds every lane's value.
void WidenRun::emitBlends(size_t k) {
    for (size_t bi = 0; bi < p.pred.blends.size(); ++bi) {
        const VecPlan::Blend& bl = p.pred.blends[bi];
        if (static_cast<size_t>(bl.block) != k || blendDone[bi]) continue;
        const Instruction& phi = *bl.phi;
        bool grouped = false;
        for (const VecPlan::MergeGroup& grp : p.pred.groups)
            if (auto it = grp.rootOf.find(phi.rd); it != grp.rootOf.end()) {
                M[phi.rd] = vectorOf(it->second);
                vec.insert(phi.rd);
                grouped = true;
            }
        if (grouped) continue;
        // Two values meeting where one branch split them: each lane in the block came by that
        // branch's taken side or its fall side, so its own lanes choose (lanes outside the block
        // are blended away wherever it is merged in turn) -- no AND with the branch's block's
        // mask, no OR of in-edges'. A DAG join takes its in-edges' masks.
        const int B = p.pred.blocks[k].idom;
        int b = -1;
        for (size_t q = 0; q < p.pred.branches.size() && B >= 0; ++q)
            if (p.pred.branches[q].block == B) b = static_cast<int>(q);
        if (b >= 0 && phi.callArgs.size() == 2 && bl.edgeOf[0] >= 0 && bl.edgeOf[1] >= 0) {
            const int s0 = sideOfEdge(k, bl.edgeOf[0], b), s1 = sideOfEdge(k, bl.edgeOf[1], b);
            if (s0 >= 0 && s1 >= 0 && s0 != s1) {
                // The Jcc side's value where its lanes are set, the other's elsewhere: the
                // compare's own lanes either way, no complement made for the fall side.
                const bool half = mergesFloats(bl);
                const size_t jt = s0 == 1 ? 0 : 1;
                if (isPairValue(phi.callArgs[0]) || isPairValue(phi.callArgs[1])) {
                    VReg h[2];
                    for (int hk = 0; hk < 2; ++hk)
                        h[hk] = blendPairHalf(pairOf(phi.callArgs[1 - jt], hk), pairOf(phi.callArgs[jt], hk),
                                              sideLanes(b, true), hk);
                    setPair(phi.rd, h[0], h[1]);
                    continue;
                }
                const VReg vt = vectorOfFor(phi.callArgs[jt], half), vf = vectorOfFor(phi.callArgs[1 - jt], half);
                M[phi.rd] = blendLanes(vf, vt, sideLanes(b, true), half);
                vec.insert(phi.rd);
                if (half) halfVec.insert(phi.rd);
                continue;
            }
        }
        const bool half = mergesFloats(bl);
        bool pair = false;
        for (size_t a = 0; a < phi.callArgs.size(); ++a)
            pair = pair || (bl.edgeOf[a] >= 0 && isPairValue(phi.callArgs[a]));
        if (pair) {
            VReg h[2] = {NO_REG, NO_REG};
            for (size_t a = 0; a < phi.callArgs.size(); ++a) {
                if (bl.edgeOf[a] < 0) continue;
                for (int hk = 0; hk < 2; ++hk) {
                    const VReg v = pairOf(phi.callArgs[a], hk);
                    h[hk] = h[hk] == NO_REG ? v : blendPairHalf(h[hk], v, edgeMask(bl.block, bl.edgeOf[a]), hk);
                }
            }
            if (h[0] == NO_REG) throw std::logic_error("widenLoop: a merged value with no reachable edge: " + renderInstr(phi));
            setPair(phi.rd, h[0], h[1]);
            continue;
        }
        // One blend per distinct value, on the OR of its in-edges' masks (each lane takes one
        // in-edge, so they are disjoint and the order is free), the value with the most in-edges
        // the base: `a || (b && c) ? 1 : 0` meets 0 on two edges, which blended one by one cost a
        // blend and an AND more (loop-vectorize-phi-group).
        static const bool phiGroup = kLoopVecPhiGroup.asBool();
        struct ValueEdges { VReg v; std::vector<int> edges; };
        std::vector<ValueEdges> groups;
        for (size_t a = 0; a < phi.callArgs.size(); ++a) {
            if (bl.edgeOf[a] < 0) continue;   // from an unreachable predecessor
            const VReg v = vectorOfFor(phi.callArgs[a], half);
            auto g = std::find_if(groups.begin(), groups.end(), [&](const ValueEdges& x) { return x.v == v; });
            if (!phiGroup || g == groups.end()) groups.push_back({v, {bl.edgeOf[a]}});
            else g->edges.push_back(bl.edgeOf[a]);
        }
        if (groups.empty()) throw std::logic_error("widenLoop: a merged value with no reachable edge: " + renderInstr(phi));
        size_t base = 0;
        for (size_t g = 1; phiGroup && g < groups.size(); ++g)
            if (groups[g].edges.size() > groups[base].edges.size()) base = g;
        if (cfgDebugActive() && phiGroup && groups.size() < phi.callArgs.size())
            CFG_DEBUG_PRINT("LoopVec", "  %s: %zu values on %zu edges, base v%d (%zu edges)\n",
                            renderInstr(phi).c_str(), groups.size(), phi.callArgs.size(),
                            static_cast<int>(groups[base].v.num()), groups[base].edges.size());
        VReg acc = groups[base].v;
        for (size_t g = 0; g < groups.size(); ++g) {
            if (g == base) continue;
            VReg m = NO_REG;
            for (const int e : groups[g].edges) {
                const VReg em = edgeMask(bl.block, e);
                m = m == NO_REG ? em : maskOr(m, em);
            }
            acc = blendLanes(acc, groups[g].v, m, half);
        }
        M[phi.rd] = acc;
        vec.insert(phi.rd);
        if (half) halfVec.insert(phi.rd);
    }
}

// The mask scalar mask `s` (isFpMaskValue) names. One made outside the loop is the same for every
// lane, and its low dword is all ones or all zeros whichever width was compared: at 512 bits those
// ones as a k of the loop's lanes, else that dword in every lane. Made in VP, once.
VReg WidenRun::maskOf(VReg s) {
    for (int hops = 0; hops < 8 && !vec.count(s); ++hops) {
        const Instruction* d = defInstrOf(defIns, s);
        if (!d || !(d->op == Op::COPY || isFpRegMove(d->op))) break;
        s = d->rs1;
    }
    if (vec.count(s)) return M.at(s);
    const VReg u = M.count(s) ? M.at(s) : s;
    if (auto it = uniformMasks.find(u); it != uniformMasks.end()) return it->second;
    VReg m = NO_REG;
    if (kMasks()) {
        const VReg lanes = laneOnes();
        const VReg bits = exp.mint();
        ph.push_back(Instr::movq_rx(bits, u));
        const Instruction k = Instr::kmovq_kr(exp.mintMask(), bits);
        ph.push_back(k);
        const Instruction v = Instr::k_rrr(Op::KANDQ_KKK, exp.mintMask(), k.rd, lanes);
        ph.push_back(v);
        m = v.rd;
    } else {
        Instruction b = broadcastInto(exp.mintVector(W), u, false);
        b.size = W;
        ph.push_back(b);
        m = b.rd;
    }
    uniformMasks.emplace(u, m);
    return m;
}

// `in`, a select of `value` against zero: its lanes where the mask holds (`keep`) or where it does
// not, zero elsewhere.
void WidenRun::maskedOrZero(const Instruction& in, VReg value, VReg mask, bool keep) {
    if (p.pairF64 && isPairValue(in.rd)) {   // a double pair: each half on its eight bits of k
        const VReg zero = splatOfImm(0);
        VReg h[2];
        for (int k = 0; k < 2; ++k) {
            const VReg v = pairOf(value, k);
            h[k] = keep ? blendPairHalf(zero, v, mask, k) : blendPairHalf(v, zero, mask, k);
        }
        setPair(in.rd, h[0], h[1]);
        return;
    }
    const bool half = isFloatValue(value, 0);
    const VReg v = vectorOfFor(value, half);
    if (kMasks()) {
        const VReg zero = half ? halfZero() : splatOfImm(0);
        M[in.rd] = keep ? blendLanes(zero, v, mask, half) : blendLanes(v, zero, mask, half);
    } else {
        const Instruction b = vop(keep ? Op::VPAND_RR : Op::VPANDN_RR, exp.mintVector(half ? HW : W),
                                  half ? halfMaskOf(mask) : mask, v, half ? HW : W);
        VB->instructions.push_back(b);
        M[in.rd] = b.rd;
    }
    CFG_DEBUG_PRINT("LoopVec", "  %s: %s is a select against zero on mask v%u, the value where it %s\n",
                    fn.name.c_str(), renderInstr(in).c_str(), static_cast<unsigned>(mask.num()),
                    keep ? "holds" : "does not");
    vec.insert(in.rd);
    if (half) halfVec.insert(in.rd);
}

// Half a vector of float zeros, in VP: made at that width (VEXTRACTF128 has no form that reads a zmm).
VReg WidenRun::halfZero() {
    if (zeroHalf != NO_REG) return zeroHalf;
    const VReg bits = exp.mint();
    ph.push_back(Instr::mov_ri(bits, 0));
    zeroHalf = splatOf(exp, ph, 4, true, bits, HW);
    return zeroHalf;
}

// `set`'s lanes where `mask` holds, `unset`'s elsewhere, in VB. A float merge of an f64
// loop's halfF32 lanes blends four floats on the mask narrowed to dwords.
VReg WidenRun::blendLanes(VReg unset, VReg set, VReg mask, bool half) {
    if (kMasks()) {
        const Instruction b = half ? kBlendAt(Op::VBLENDMPS_RR, HW, unset, set, mask) : kBlend(unset, set, mask);
        if (half)
            CFG_DEBUG_PRINT("LoopVec", "  %s: a half-width blend, VBLENDMPS ymm on k v%u\n", fn.name.c_str(),
                            static_cast<unsigned>(mask.num()));
        VB->instructions.push_back(b);
        return b.rd;
    }
    const uint8_t width = half ? HW : W;
    // An integer loop's lanes by their own width: p.f64 names an FP element and says nothing there
    // (a dword merge blended by qwords took each pair's upper lane's mask).
    const bool qword = p.intLanes ? p.intBytes == 8 : p.f64;
    const Op blend = half || !qword ? Op::VBLENDVPS_RR : Op::VBLENDVPD_RR;
    const Instruction b = Instr::vblendv_rr(blend, exp.mintVector(width), unset, set, half ? halfMaskOf(mask) : mask,
                                            width);
    VB->instructions.push_back(b);
    return b.rd;
}

VReg WidenRun::halfMaskOf(VReg mask) {
    if (auto it = halfMasks.find(mask); it != halfMasks.end()) return it->second;
    Instruction top = vop(Op::VEXTRACTF128_RRI, exp.mintVector(HW), mask, NO_REG, W);
    top.imm = 1;
    Instruction d = vop(Op::VSHUFPS_RRRI, exp.mintVector(HW), mask, top.rd, HW);   // dwords 0, 2 of each half
    d.imm = 0x88;
    VB->instructions.push_back(top);
    VB->instructions.push_back(d);
    halfMasks.emplace(mask, d.rd);
    return d.rd;
}

void WidenRun::emitScheduled(const Instruction* inp, int chunk) {
    if (!inp) {
        emitFlatChunkSum(chunk);
        return;
    }
    if (p.dropped.count(inp)) return;          // a lane lane 0's vector covers (grouped)
    if (auto r = p.reloads.find(inp); r != p.reloads.end()) {   // the earlier load's counterpart
        M[inp->rd] = M.at(r->second->rd);
        if (vec.count(r->second->rd)) vec.insert(inp->rd);
        if (pairVec.count(r->second->rd)) setPair(inp->rd, M.at(r->second->rd), pairHi.at(r->second->rd));
        return;
    }
    if (p.laneCalls.count(inp)) {
        emitLaneCall(inp);
        return;
    }
    if (p.mapG && p.mapAt.count(inp)) {
        mapAccess(inp, chunk);
        return;
    }
    if (emitHoistedLoad(inp)) return;
    const Instruction& in = *inp;
    if (emitWidenSum(inp)) return;
    if (emitCount(inp)) return;
    if ((isFpRegMove(in.op) || in.op == Op::COPY) && scalarSum.count(in.rs1)) {
        if (auto it = M.find(in.rs1); it != M.end()) M[in.rd] = it->second;
        scalarSum.insert(in.rd);
        return;
    }
    if (emitOrderedSum(inp)) return;
    if (gatherAddr.count(inp)) return;         // the gather's own address and index ops
    if (emitGather(inp)) return;
    if (emitConvert(inp)) return;
    collectBranchTargets(inp);
    if (emitFpBranch(inp)) return;
    if (emitInterleave(inp)) return;
    if (emitIntLane(inp, chunk)) return;
    if (emitBitMove(inp, chunk)) return;
    if (emitWideIvExt(inp)) return;
    emitPlain(inp, chunk);
}

// A VecPlan::wideIvExt extension -- an address index, the lane emitters having passed it -- as
// one 64-bit add off the body's `ext(viv)`: its constant plus lane 0's offset (a descending
// window's bottom is viv - (VF - 1)). False where prepareBody made no `ext(viv)` for it.
bool WidenRun::emitWideIvExt(const Instruction* inp) {
    const auto it = p.wideIvExt.find(inp);
    if (it == p.wideIvExt.end()) return false;
    const VReg wide = wideViv[inp->hasFlag(FLAG_SIGNED)];
    if (wide == NO_REG) return false;
    const int64_t off = it->second + (p.descending ? -static_cast<int64_t>(p.vf - 1) : 0);
    if (off == 0) {
        M[inp->rd] = wide;
        return true;
    }
    const VReg d = exp.mintLike(inp->rd);
    VB->instructions.push_back(withSize(Instr::add_ri(d, wide, off), 8));
    M[inp->rd] = d;
    return true;
}

// An FP loop's bit lanes (VecPlan::bitLanes): a move of a lane's bits between the register
// files is the vector itself, read as the other kind of lane; an integer lane op over them is
// its packed form at the element's width (emitIntLaneForm).
bool WidenRun::emitBitMove(const Instruction* inp, int chunk) {
    if (p.intLanes || (p.bitLanes.empty() && p.intMemLanes.empty())) return false;
    const Instruction& in = *inp;
    bool toGpr = false;
    if (p.pairBitMoves.count(inp)) {   // a double pair's bits as dword lanes: each qword's low dword
        M[in.rd] = packQwordHalves(pairOf(in.rs1, 0), pairOf(in.rs1, 1));
        vec.insert(in.rd);
        return true;
    }
    if (p.intMemLanes.count(inp)) {   // the loop's integer data at its width: moved as they are
        Instruction c = cfgCloneRemap(in, M);
        c.size = W;
        c.setFieldTag(fieldTagOfWidth(c.fieldTag(), W));
        const bool q = laneBytes == 8;
        if (isMemLoad(in.op)) {
            c.op = Op::VMOVDQU_RM;
            c.rd = exp.mintVector(W);
            M[in.rd] = c.rd;
            vec.insert(in.rd);
            maskLoadIfInArm(inp, c, q ? Op::VPMASKMOVQ_RM : Op::VPMASKMOVD_RM);
        } else {
            c.op = Op::VMOVDQU_MR;
            c.rs1 = in.op == Op::MOV_MI ? vectorOfImm(in.imm) : vectorOf(in.rs1);
            c.imm = 0;
            maskIfInArm(inp, c, q ? Op::VPMASKMOVQ_MR : Op::VPMASKMOVD_MR);
        }
        VB->instructions.push_back(c);
        return true;
    }
    if (bitMoveBytes(in.op, toGpr) != 0) {
        const bool lanes = toGpr ? p.bitLanes.count(in.rd) != 0 : p.bitLanes.count(in.rs1) != 0;
        if (!lanes) return false;
        // The source's VECTOR: an invariant the body rebuilds (a constant's `movq x, r` under
        // pressure LICM did not hoist) is a scalar in the preheader, which vectorOf splats.
        M[in.rd] = vectorOf(in.rs1);
        vec.insert(in.rd);
        return true;
    }
    // A float / integer conversion (laneCvtOf) on the source's lanes.
    if (const LaneCvt lc = laneCvtOf(in, defIns, laneBytes); lc.kind != LaneCvtKind::None) {
        const bool lanes = lc.toGpr ? p.bitLanes.count(in.rd) != 0 : p.bitLanes.count(in.rs1) != 0;
        if (!lanes) return false;
        if (p.pairF64 && lc.kind == LaneCvtKind::I32ToF64) {   // each half's four dwords, as doubles
            widenToPair(in.rd, Op::VCVTDQ2PD_RR, vectorOf(in.rs1));
            return true;
        }
        if (p.pairF64 && lc.kind == LaneCvtKind::F64ToI32) {   // each half truncated to four dwords, joined
            M[in.rd] = narrowPair(Op::VCVTTPD2DQ_RR, in.rs1);
            vec.insert(in.rd);
            return true;
        }
        M[in.rd] = emitLaneConvert(in, lc);
        vec.insert(in.rd);
        if (lc.kind == LaneCvtKind::I64ToF32) halfVec.insert(in.rd);
        return true;
    }
    // A branch's compare of them, or a compare only selects read: the lane flags (and a
    // branch's lanes' masks).
    if ((!targets.empty() && readsAny(in, p.bitLanes)) || p.bitCmps.count(inp)) {
        emitIntLaneForm(inp, chunk, NO_REG, true);
        return true;
    }
    const VReg d = InstrAccess::getDef(in);
    if (d == NO_REG || !p.bitLanes.count(d)) return false;
    // The same lanes, under another name (markBitLanes' copies and identity extensions).
    if (in.op == Op::COPY || in.op == Op::MOV_RR || bitLaneIdentityExt(in, static_cast<uint8_t>(laneBytes))) {
        M[d] = vectorOf(in.rs1);   // an invariant source splat, as the moves above
        if (in.op == Op::MOV_RR && dwordOnQword(p, in)) M[d] = zeroHighDwords(M[d]);   // `mov r32, r32`
        vec.insert(d);
        return true;
    }
    if (in.op == Op::LEA_R) {
        const bool dq = dwordOnQword(p, in);
        const VReg r = laneLea(in, dq ? 4 : static_cast<uint8_t>(laneBytes));
        M[d] = dq ? zeroHighDwords(r) : r;
        vec.insert(d);
        return true;
    }
    if (in.op == Op::MOVX_RR && laneBytes == 8 && in.extendSourceBytes() == 4) {   // markBitLanes' extension
        const VReg x = vectorOf(in.rs1);
        if (in.hasFlag(FLAG_SIGNED)) {
            Instruction up = vop(Op::VPSLLQ_RRI, exp.mintVector(W), x, NO_REG, W);
            up.imm = kDwordBits;
            VB->instructions.push_back(up);
            M[d] = sraQwords(up.rd, kDwordBits);
        } else {
            M[d] = zeroHighDwords(x);
        }
        vec.insert(d);
        return true;
    }
    if (setccAsCmovcc(in.op) != OpRegistry::NOP) {   // a SETcc: 1 where it holds
        M[d] = truthLanes(in);
        vec.insert(d);
        return true;
    }
    if (InstrAccess::flagUses(in, fn) != 0) {   // a select on a bitCmps compare's flags
        const Instruction v = laneSelect(in);
        VB->instructions.push_back(v);
        M[d] = dwordOnQword(p, in) ? zeroHighDwords(v.rd) : v.rd;   // a cmov r32 zero-extends
        vec.insert(d);
        return true;
    }
    emitIntLaneForm(inp, chunk, d, false);
    return true;
}

void WidenRun::emitFlatChunkSum(int chunk) {
    VReg chunkValue = M.at(p.flatRoot);
    if (p.flatGaps) {
        // The members' lanes kept, the gaps' zeroed: an AND with the mask, or at 512 a blend of
        // zero and the value on the k mask.
        const Instruction kept = kMasks() ? kBlend(vectorOfImm(0), chunkValue, flatMask(chunk))
                                          : vop(Op::VPAND_RR, exp.mintVector(W), chunkValue, flatMask(chunk), W);
        VB->instructions.push_back(kept);
        chunkValue = kept.rd;
    }
    const Op addOp = !p.intLanes ? (p.f64 ? Op::VADDPD_RR : Op::VADDPS_RR)
                   : laneBytes == 8 ? Op::VPADDQ_RR : Op::VPADDD_RR;
    Instruction add = vop(addOp, exp.mintVector(W), flatAcc, chunkValue, W);
    add.flags |= p.reductions.front().chain.front()->flags & FLAG_FP_UNFUSED;   // the sum's adds'
    VB->instructions.push_back(add);
    flatAcc = add.rd;
}

bool WidenRun::emitHoistedLoad(const Instruction* inp) {
    // Loaded once in VP, into every lane (VEX: VP follows ymm work): a hoisted load is
    // then its readers' vector as is, a sum's start the lane-0 operand of VM's add.
    auto loadInVP = [&](const Instruction& ld) {
        Instruction c = cfgCloneRemap(ld, M);
        c.op = broadcastLoadOf(ld.op);
        c.rd = exp.mintVector(W);
        c.size = W;
        ph.push_back(c);
        return c.rd;
    };
    if (std::find(p.hoisted.begin(), p.hoisted.end(), inp) != p.hoisted.end()) {
        const VReg v = loadInVP(*inp);
        if (p.pairF64 && inp->op == Op::MOVSD_RM) {   // one double broadcast: both halves of its pair
            setPair(inp->rd, v, v);
            return true;
        }
        M[inp->rd] = v;
        vec.insert(inp->rd);
        return true;
    }
    if (const int ri = memSumOf(inp); ri >= 0) {
        if (inp == p.reductions[static_cast<size_t>(ri)].load)
            memStart[static_cast<size_t>(ri)] = loadInVP(*inp);
        return true;
    }
    return false;
}

bool WidenRun::emitWidenSum(const Instruction* inp) {
    const Instruction& in = *inp;
    if (const int wi = widenSumOf(p, inp); wi >= 0) {
        const PlanReduction& r = p.reductions[static_cast<size_t>(wi)];
        if (inp == r.widenExt) {                 // each half of the i32 lanes, as i64
            const VReg lanes = vectorOf(in.rs1);
            const Op ext = in.hasFlag(FLAG_SIGNED) ? Op::VPMOVSXDQ_RR : Op::VPMOVZXDQ_RR;
            const Instruction lo = vop(ext, exp.mintVector(W), lanes, NO_REG, W);   // reads the low half
            VB->instructions.push_back(lo);
            const Instruction hi = vop(ext, exp.mintVector(W), halfOf(lanes, 1, VB->instructions), NO_REG, W);
            VB->instructions.push_back(hi);
            wideLo[static_cast<size_t>(wi)] = lo.rd;
            wideHi[static_cast<size_t>(wi)] = hi.rd;
        } else {                                 // the update, on both accumulators
            const Op addq = r.update->op == Op::SUB_RR ? Op::VPSUBQ_RR : Op::VPADDQ_RR;
            const Instruction lo = vop(addq, exp.mintVector(W), vacc[static_cast<size_t>(wi)],
                                       wideLo[static_cast<size_t>(wi)], W);
            const Instruction hi = vop(addq, exp.mintVector(W), vaccHi[static_cast<size_t>(wi)],
                                       wideHi[static_cast<size_t>(wi)], W);
            VB->instructions.push_back(lo);
            VB->instructions.push_back(hi);
            M[r.next] = lo.rd;
            vec.insert(r.next);
            hiNext[static_cast<size_t>(wi)] = hi.rd;
        }
        return true;
    }
    return false;
}

// The lanes where CMOVcc `cc`'s condition holds on the flags `in` reads: all ones there and zero
// elsewhere, or a k mask. At 256 bits, unless `full`, a lane's top bit alone may say so.
VReg WidenRun::truthMask(const Instruction& in, Op cc, bool full) {
    LaneCond c;
    const bool known = flags.kind == LaneFlags::Fp ? flags.fpCmp && laneCondAfter(cc, *flags.fpCmp, c)
                                                   : flags.a != NO_REG && laneCondOf(cc, flags.kind, c);
    if (!known) throw std::logic_error("widenLoop: a truth with no lane mask: " + renderInstr(in));
    if (c.swap)
        if (const VReg s = strictAgainstConst(c.mask); s != NO_REG) return s;
    VReg m = condMask(c);
    if (full && c.mask == LaneMask::Sign && !kMasks() && laneBytes != 2) {   // the sign bit alone is set: through the lane
        const Instruction v = vop(packedCmpGtOf(laneBytes), exp.mintVector(W), vectorOfImm(0), m, W);
        VB->instructions.push_back(v);
        m = v.rd;
    }
    return c.swap ? maskNot(m) : m;
}

// Truth `in` as lanes of 1 and 0.
VReg WidenRun::truthLanes(const Instruction& in) {
    const VReg m = truthMask(in, truthCondition(in, defIns), true);
    Instruction one;
    if (kMasks()) {
        one = kBlend(vectorOfImm(0), vectorOfImm(1), m);
    } else if (laneBytes == 1) {   // no byte shift
        one = vop(Op::VPAND_RR, exp.mintVector(W), m, vectorOfImm(1), W);
    } else {
        one = vop(packedShiftImmOf(Op::SHR_RI, laneBytes), exp.mintVector(W), m, NO_REG, W);
        one.imm = 8 * laneBytes - 1;
    }
    VB->instructions.push_back(one);
    if (!kMasks()) truthOf.emplace(one.rd, m);
    return one.rd;
}

// A lane add or subtract of a truth is the other way round of its mask, whose lanes are 0 or -1:
// `acc + (a == t)` is `acc - mask`, and the truth's own lanes are left to be deleted.
void WidenRun::foldTruthStep(Instruction& v) const {
    const bool add = v.op == Op::VPADDB_RR || v.op == Op::VPADDW_RR || v.op == Op::VPADDD_RR || v.op == Op::VPADDQ_RR;
    const bool sub = v.op == Op::VPSUBB_RR || v.op == Op::VPSUBW_RR || v.op == Op::VPSUBD_RR || v.op == Op::VPSUBQ_RR;
    if (!add && !sub) return;
    if (add && !truthOf.count(v.rs2) && truthOf.count(v.rs1)) std::swap(v.rs1, v.rs2);
    const auto t = truthOf.find(v.rs2);
    if (t == truthOf.end()) return;
    v.rs2 = t->second;
    switch (v.op) {
        case Op::VPADDB_RR: v.op = Op::VPSUBB_RR; break;
        case Op::VPADDW_RR: v.op = Op::VPSUBW_RR; break;
        case Op::VPSUBW_RR: v.op = Op::VPADDW_RR; break;
        case Op::VPADDD_RR: v.op = Op::VPSUBD_RR; break;
        case Op::VPADDQ_RR: v.op = Op::VPSUBQ_RR; break;
        case Op::VPSUBB_RR: v.op = Op::VPADDB_RR; break;
        case Op::VPSUBD_RR: v.op = Op::VPADDD_RR; break;
        case Op::VPSUBQ_RR: v.op = Op::VPADDQ_RR; break;
        default: throw std::logic_error("foldTruthStep: no lane add or subtract: " + renderInstr(v));
    }
}

// Lane mask `mask` in a GPR, a bit a lane; of words two, a bit a byte.
VReg WidenRun::lanesAsBits(VReg mask) {
    Instruction bits = Instr::kmovq_rk(exp.mint(), mask);
    if (!kMasks()) {
        bits.op = laneBytes < 4 ? Op::VPMOVMSKB_YMM_RR : laneBytes == 4 ? Op::VMOVMSKPS_YMM_RR : Op::VMOVMSKPD_YMM_RR;
        bits.size = 4;
    }
    VB->instructions.push_back(bits);
    countBits.insert(bits.rd);
    return bits.rd;
}

VReg WidenRun::bitsSet(VReg bits) {
    Instruction n{Op::POPCNT_RR};
    n.rd = exp.mint();
    n.rs1 = bits;
    n.size = 8;
    VB->instructions.push_back(n);
    return n.rd;
}

// How many lanes `mask` holds in.
VReg WidenRun::lanesHeld(VReg mask) {
    const VReg bits = bitsSet(lanesAsBits(mask));
    if (kMasks() || laneBytes != 2) return bits;
    const VReg lanes = exp.mint();
    VB->instructions.push_back(Instr::shr_ri(lanes, bits, 1));
    return lanes;
}

// A count's condition (VecPlan::countConds): how many lanes it holds in, a scalar its steps add as
// they add the one 1 or 0, at the count's own width; or a path count's, the lanes kept.
bool WidenRun::emitCount(const Instruction* inp) {
    const Instruction& in = *inp;
    if (const auto cond = p.countConds.find(inp); cond != p.countConds.end()) {
        const VReg lanes = truthMask(in, cond->second, false);
        if (p.pathConds.count(inp)) pathLanes[inp] = lanes;
        else M[in.rd] = lanesHeld(lanes);
        return true;
    }
    if (!p.countOps.count(inp)) return false;
    if (in.op != Op::ADD_RR && in.op != Op::SUB_RR) {   // a copy or an extension: at most VF
        M[in.rd] = M.at(in.rs1);
        return true;
    }
    Instruction step = cfgCloneRemap(in, M);
    step.rd = exp.mintLike(in.rd);
    VB->instructions.push_back(step);
    M[in.rd] = step.rd;
    return true;
}

// The lanes of `within` (NO_REG: every lane) in which path count value `v` is a step on from what
// the iteration started with; none where no path to it steps.
std::optional<VReg> WidenRun::steppedLanes(VReg v, VReg within) {
    const Instruction* d = defInstrOf(defIns, resolveCopy(L, v));
    if (!d) return std::nullopt;
    auto inside = [&](VReg lanes) {
        return within == NO_REG ? lanes : lanes == NO_REG ? within : maskAnd(within, lanes);
    };
    if (const auto s = p.pathSteps.find(d); s != p.pathSteps.end())
        return s->second ? inside(pathLanes.at(s->second)) : within;
    const auto m = std::find_if(p.pathMerges.begin(), p.pathMerges.end(),
                                [&](const VecPlan::Blend& b) { return b.phi == d; });
    if (m == p.pathMerges.end()) return std::nullopt;   // the count as the iteration started
    // Its paths, those every lane on them steps on first and each group in blockMask's order: each is
    // taken modulo the lanes before it, so `a || b` is a | b, not a | (~a & b). A path that leaves
    // the count has no mask made.
    struct Path { bool under; int src; size_t arg; };
    const VecPlan::PBlock& b = p.pred.blocks[static_cast<size_t>(m->block)];
    std::vector<Path> paths;
    for (size_t a = 0; a < d->callArgs.size(); ++a) {
        if (m->edgeOf[a] < 0) continue;
        const Instruction* value = defInstrOf(defIns, resolveCopy(L, d->callArgs[a]));
        const auto s = p.pathSteps.find(value);
        const bool merge = value && std::any_of(p.pathMerges.begin(), p.pathMerges.end(),
                                                [&](const VecPlan::Blend& q) { return q.phi == value; });
        if (s == p.pathSteps.end() && !merge) continue;
        paths.push_back({merge || s->second != nullptr, b.in[static_cast<size_t>(m->edgeOf[a])].src, a});
    }
    std::stable_sort(paths.begin(), paths.end(), [](const Path& x, const Path& y) {
        return std::tie(x.under, x.src) < std::tie(y.under, y.src);
    });
    std::vector<VReg> terms;
    std::optional<VReg> all;
    for (const Path& path : paths) {
        const size_t a = path.arg;
        const std::optional<VReg> lanes = steppedLanes(d->callArgs[a], edgeMaskModulo(m->block, m->edgeOf[a], terms));
        if (!lanes) continue;
        if (*lanes == NO_REG) return within;
        terms.push_back(*lanes);
        all = all ? maskOr(*all, *lanes) : *lanes;
    }
    if (!all) return std::nullopt;
    return inside(*all);
}

// Count `r`, merged by its `join`, stepped by `by`.
void WidenRun::growCount(const PlanReduction& r, VReg by) {
    const VReg count = exp.mintLike(r.acc), acc = M.at(r.acc);
    VB->instructions.push_back(withSize(r.down ? Instr::sub_rr(count, acc, by) : Instr::add_rr(count, acc, by), r.bytes));
    M[r.join->rd] = count;
    M[r.next] = count;
}

void WidenRun::emitPathCounts() {
    for (const PlanReduction& r : p.reductions) {
        if (!r.count || !r.join) continue;
        const std::optional<VReg> lanes = steppedLanes(r.join->rd, NO_REG);
        if (!lanes || *lanes == NO_REG)
            throw std::logic_error("widenLoop: a path count that no lane steps, or every one: " + renderInstr(*r.join));
        growCount(r, lanesHeld(*lanes));
    }
}

bool WidenRun::emitOrderedSum(const Instruction* inp) {
    const Instruction& in = *inp;
    // An ordered sum's steps: at the last, each lane's steps applied to the scalar in
    // iteration order (a descending window's lane 0 is its last iteration); the scalar
    // operand of each step keeps its side.
    if (const int oi = orderedSumOf(inp); oi >= 0) {
        const PlanReduction& r = p.reductions[static_cast<size_t>(oi)];
        if (inp != r.chain.back()) {          // a partial sum: no value of its own
            scalarSum.insert(in.rd);
            return true;
        }
        const uint8_t es = r.f64 ? 8 : 4;
        VRegSet carried{r.acc};
        for (const Instruction* s : r.chain) carried.insert(s->rd);
        struct Step {
            Op op;
            bool sumFirst;
            VReg lanes, top;   // the addend's vector, and its high half
        };
        std::vector<Step> steps;
        for (const Instruction* s : r.chain) {
            const bool sumFirst = carried.count(sumRoot(fn, defIns, L, s->rs1)) != 0;
            Instruction top = vop(Op::VEXTRACTF128_RRI, exp.mintVector(kXmmBytes), vectorOf(sumFirst ? s->rs2 : s->rs1),
                                  NO_REG, W);
            top.imm = 1;
            VB->instructions.push_back(top);
            steps.push_back({isSumSubtract(s->op) ? (r.f64 ? Op::VSUBSD_RRR : Op::VSUBSS_RRR)
                                                  : (r.f64 ? Op::VADDSD_RRR : Op::VADDSS_RRR),
                             sumFirst, top.rs1, top.rd});
        }
        // Lane k of a step's addend at the bottom of an XMM.
        auto laneAt = [&](const Step& s, int k) -> VReg {
            const VReg half = k < p.vf / 2 ? s.lanes : s.top;
            const int j = k % (p.vf / 2);
            if (j == 0) return half;
            Instruction x = r.f64 ? vop(Op::VUNPCKHPD_RR, exp.mintVector(kXmmBytes), half, half, kXmmBytes)
                                  : vop(Op::VSHUFPS_RRRI, exp.mintVector(kXmmBytes), half, half, kXmmBytes);
            if (!r.f64) x.imm = j;
            VB->instructions.push_back(x);
            return x.rd;
        };
        VReg sum = M.at(r.acc);
        for (int i = 0; i < p.vf; ++i)
            for (const Step& s : steps) {
                const VReg lane = laneAt(s, p.descending ? p.vf - 1 - i : i);
                const VReg next = exp.mintLike(r.acc);
                VB->instructions.push_back(s.sumFirst ? vop(s.op, next, sum, lane, es) : vop(s.op, next, lane, sum, es));
                sum = next;
            }
        M[in.rd] = sum;
        scalarSum.insert(in.rd);
        return true;
    }
    return false;
}

// A filter's vector iteration (VecPlan::Reduction::filter), after the body: each stored value's
// lanes that ran its block move to the vector's bottom in order and go to its array at the count,
// the first `kept` lanes stored and no byte past them. The count then grows by `kept`. At 256 bits
// the lanes, as bits, pick a row of the pack table (PoolTable), a permutation, and the store's mask
// is the table's; at 512 they are the k mask VPCOMPRESS takes, and the store's is `kept` low bits.
// (VPCOMPRESS to memory is one instruction fewer and microcoded on Zen 4: over 100 cycles.)
void WidenRun::emitFilter() {
    InstrVec& out = VB->instructions;
    const PlanReduction* f = p.filter();
    if (!f) return;
    const VReg lanes = blockMask(f->keepBlock);
    const VReg bits = lanesAsBits(lanes), kept = bitsSet(bits);
    auto cloneAddresses = [&] {
        for (const Instruction* in : f->keepAddr) {
            Instruction c = cfgCloneRemap(*in, M);
            c.rd = exp.mintLike(in->rd);
            out.push_back(c);
            M[in->rd] = c.rd;
        }
    };
    if (kMasks()) {
        const VReg ones = exp.mint(), low = exp.mint(), store = exp.mintMask();
        ph.push_back(Instr::mov_ri(ones, -1));
        out.push_back(Instr::bzhi_rr(low, ones, kept));
        out.push_back(Instr::kmovq_kr(store, low));
        cloneAddresses();
        for (const Instruction* st : f->keepStores) {
            Instruction packed = vop(laneBytes == 8 ? Op::VPCOMPRESSQ_RR : Op::VPCOMPRESSD_RR, exp.mintVector(W),
                                     vectorOf(st->rs1), NO_REG, W);
            packed.mask = lanes;
            packed.evexBits |= kEvexZeroing;
            out.push_back(packed);
            Instruction c = cfgCloneRemap(*st, M);
            c.op = Op::VMOVDQU_MR;
            c.rs1 = packed.rd;
            c.size = W;
            maskAccess(c, store);
            out.push_back(c);
        }
        growCount(*f, kept);
        return;
    }
    auto load = [&](Op op, VReg base, VReg index, int8_t scale, int32_t disp) {
        Instruction ld{op};
        ld.rd = exp.mintVector(W);
        ld.size = W;
        setMemOperand(ld, RegAddr{base, index, scale, disp, 0});
        out.push_back(ld);
        return ld.rd;
    };
    const bool qwords = laneBytes == 8;
    Instruction table{Op::LEA_TABLE_RC};
    table.rd = exp.mint();
    table.imm = static_cast<int64_t>(qwords ? PoolTable::PackQwords : PoolTable::PackDwords);
    table.size = 8;
    ph.push_back(table);
    const VReg keptBytes = exp.mint(), maskAt = exp.mint();
    out.push_back(Instr::shl_ri(keptBytes, kept, qwords ? 3 : 2));
    out.push_back(Instr::sub_rr(maskAt, table.rd, keptBytes));
    const VReg order = load(Op::VPMOVZXBD_RM, table.rd, bits, 8, kPackRows);
    const VReg keep = load(Op::VMOVDQU_RM, maskAt, NO_REG, 0, kPackRows / 2);
    cloneAddresses();
    for (const Instruction* st : f->keepStores) {
        const Instruction packed = vop(Op::VPERMD_RR, exp.mintVector(W), order, vectorOf(st->rs1), W);
        out.push_back(packed);
        Instruction c = cfgCloneRemap(*st, M);
        c.op = qwords ? Op::VPMASKMOVQ_MR : Op::VPMASKMOVD_MR;
        c.rs1 = packed.rd;
        c.rs3 = keep;
        c.size = W;
        out.push_back(c);
    }
    growCount(*f, kept);
}

// The address of permute `g`'s table, made in VP from its global's (a clone of the GLOBAL_ADDR,
// which reads nothing, so it is valid there whether or not the loop computes it). The permute
// reads the table's 32 bytes as its memory operand: no vector register held for it across the
// loop, where a register table can cost a spill and a reload on the back edge.
VReg WidenRun::permTable(const VecPlan::Gather& g) {
    const Instruction* base = defInstrOf(defIns, g.base);
    for (int hops = 0; base && (base->op == Op::COPY || base->op == Op::MOV_RR) && hops < 8; ++hops)
        base = defInstrOf(defIns, base->rs1);
    if (!base || base->op != OpRegistry::GLOBAL_ADDR)
        throw std::runtime_error("loop-vectorize: a table permute whose base is no global address: " +
                                 renderInstr(*g.load));
    const OpndGlobal& at = operandAs<OpndGlobal>(*base, "a global address");
    const std::pair<uint32_t, int64_t> key{at.module.index(), int64_t(at.offset) + g.disp};
    if (auto it = permTables.find(key); it != permTables.end()) return it->second;
    Instruction addr = *base;
    addr.rd = exp.mint();
    ph.push_back(addr);
    permTables.emplace(key, addr.rd);
    return addr.rd;
}

// Permute `g`'s table at 512 bits: its 32 bytes in a register, loaded in VP as a ymm (the upper
// half zero), once a table.
VReg WidenRun::permTableReg(const VecPlan::Gather& g) {
    const VReg addr = permTable(g);
    const std::pair<VReg, int32_t> key{addr, g.disp};
    if (auto it = permTableRegs.find(key); it != permTableRegs.end()) return it->second;
    Instruction ld{Op::VMOVDQU_RM};
    ld.rd = exp.mintVector(W);
    setMemOperand(ld, RegAddr{addr, NO_REG, 1, g.disp, 0});
    ld.size = 32;
    ph.push_back(ld);
    permTableRegs.emplace(key, ld.rd);
    CFG_DEBUG_PRINT("LoopVec", "  %s: %s's table in v%u, loaded as a ymm in VP (a zmm operand reads past it)\n",
                    fn.name.c_str(), renderInstr(*g.load).c_str(), static_cast<unsigned>(ld.rd.num()));
    return ld.rd;
}

bool WidenRun::emitGather(const Instruction* inp) {
    const Instruction& in = *inp;
    if (auto ga = gatherAt.find(inp); ga != gatherAt.end()) {   // one gather, no mask yet
        const VecPlan::Gather& g = *ga->second;
        if (g.perm) {   // each dword lane's element: vpermd by the index's low 3 bits
            Instruction v{Op::VPERMD_RM_MEM};
            if (kMasks()) {
                // A zmm memory operand would read 64 bytes, past the table's 32: the table in a
                // register instead, loaded once as a ymm (its upper half zero, which no index
                // below 8 selects).
                v = vop(Op::VPERMD_RR, exp.mintVector(W), vectorOf(g.index), permTableReg(g), W);
            } else {
                v.rd = exp.mintVector(W);
                v.rs1 = vectorOf(g.index);
                setMemOperand(v, RegAddr{permTable(g), NO_REG, 1, g.disp, 0});
                v.size = W;
            }
            VB->instructions.push_back(v);
            M[in.rd] = v.rd;
            vec.insert(in.rd);
            return true;
        }
        // The arm's lanes where the plan asked (armMasked): a lane the scalar loop does not run
        // reads nothing, so an index computed for it (out of a table, say) cannot fault. Else
        // every lane.
        const VReg armMask = g.armMasked ? maskOfBlock(inp) : NO_REG;
        if (p.pairF64 && g.elem == VecElem::F64) {   // a double pair: each half by its four (eight) dword lanes
            const VReg idx = vectorOf(g.index);
            const VReg halves[2] = {halfOf(idx, 0, VB->instructions), halfOf(idx, 1, VB->instructions)};
            VReg h[2];
            for (int k = 0; k < 2; ++k) {
                Instruction v{kMasks() ? Op::VGATHERDPD_K : Op::VGATHERDPD_RM};
                v.rd = exp.mintVector(W);
                setMemOperand(v, RegAddr{M.count(g.base) ? M.at(g.base) : g.base, halves[k],
                                         static_cast<int8_t>(g.scale), g.disp, 0});
                v.size = W;
                setGatherMask(v, armMask == NO_REG ? NO_REG : pairMaskOf(armMask, k));
                VB->instructions.push_back(v);
                h[k] = v.rd;
            }
            setPair(in.rd, h[0], h[1]);
            return true;
        }
        // Its offsets: VF dwords of the index stream, loaded here when the gather owns the
        // index (a qword gather's four in an xmm), else the i32 lane data.
        VReg offsets = NO_REG;
        if (!g.idxOps.empty()) {
            Instruction ix = cfgCloneRemap(*g.idxLoad, M);
            ix.op = Op::VMOVDQU_RM;
            ix.rd = exp.mintVector(static_cast<uint8_t>(p.vf * 4));
            ix.size = static_cast<uint8_t>(p.vf * 4);
            ix.clearFlag(FLAG_SIGNED);
            VB->instructions.push_back(ix);
            offsets = ix.rd;
        } else {
            offsets = vectorOf(g.index);
        }
        const bool k = kMasks();   // the EVEX forms, a k mask
        Instruction v{g.computed && g.load->size == 8 ? (k ? Op::VGATHERQPD_K : Op::VGATHERQPD_RM)   // the qword lanes are the offsets
                      : g.elem == VecElem::F32 ? (k ? Op::VGATHERDPS_K : Op::VGATHERDPS_RM)
                      : g.load->size == 8    ? (k ? Op::VGATHERDPD_K : Op::VGATHERDPD_RM)
                                             : (k ? Op::VPGATHERDD_K : Op::VPGATHERDD_RM)};
        v.rd = exp.mintVector(W);
        setMemOperand(v, RegAddr{M.count(g.base) ? M.at(g.base) : g.base, offsets,
                                 static_cast<int8_t>(g.scale), g.disp, 0});
        v.size = W;
        setGatherMask(v, armMask);
        VB->instructions.push_back(v);
        M[in.rd] = v.rd;
        vec.insert(in.rd);
        return true;
    }
    return false;
}

// A gather's mask: an arm's lanes, else the preheader's all-ones vector. Either is shared;
// Ssa::TieGatherMasks gives each gather a copy, the gather zeroing its own.
void WidenRun::setGatherMask(Instruction& v, VReg armMask) {
    if (kMasks()) {   // the EVEX form: the k write mask, the arm's lanes or every lane
        v.mask = armMask != NO_REG ? armMask : laneOnes();
        CFG_DEBUG_PRINT("LoopVec", "  %s: %s on k v%u (%s)\n", fn.name.c_str(), opToString(v.op),
                        static_cast<unsigned>(v.mask.num()), armMask != NO_REG ? "the arm's lanes" : "every lane");
        return;
    }
    if (armMask != NO_REG) {
        v.rs1 = armMask;
        return;
    }
    v.rs1 = vectorOfImm(-1);
}

bool WidenRun::emitConvert(const Instruction* inp) {
    const Instruction& in = *inp;
    if (p.cvtLoads.count(inp) && in.size == 1) {   // bytes extended into dwords, then converted
        // Double lanes: four bytes into an xmm's dwords, vcvtdq2pd to a ymm of doubles. Float
        // lanes: eight bytes into a ymm's dwords, vcvtdq2ps (planning admits no other pairing).
        const bool sx = in.hasFlag(FLAG_SIGNED);
        Instruction ld = cfgCloneRemap(in, M);
        ld.op = p.f64 ? (sx ? Op::VPMOVSXBD_X_RM : Op::VPMOVZXBD_X_RM) : (sx ? Op::VPMOVSXBD_RM : Op::VPMOVZXBD_RM);
        ld.size = p.f64 ? HW : W;
        ld.rd = exp.mintVector(ld.size);
        ld.clearFlag(FLAG_SIGNED);
        VB->instructions.push_back(ld);
        const Instruction cv = vop(p.f64 ? Op::VCVTDQ2PD_RR : Op::VCVTDQ2PS_RR, exp.mintVector(W), ld.rd, NO_REG, W);
        VB->instructions.push_back(cv);
        M[in.rd] = cv.rd;
        vec.insert(in.rd);
        return true;
    }
    if (p.cvtLoads.count(inp)) {                 // four i32s loaded as four doubles
        Instruction c = cfgCloneRemap(in, M);
        c.op = Op::VCVTDQ2PD_RM;
        c.rd = exp.mintVector(W);
        c.size = W;
        c.clearFlag(FLAG_SIGNED);
        M[in.rd] = c.rd;
        vec.insert(in.rd);
        VB->instructions.push_back(c);
        return true;
    }
    if (auto it = p.ivConverts.find(inp); it != p.ivConverts.end()) {   // `double(i)`: i32 lanes, converted
        const VReg lanes = movedLanesOf(in.rs1, it->second, 4);
        const bool toF64 = isIntToF64(in.op);
        if (toF64 && p.pairF64) {
            widenToPair(in.rd, Op::VCVTDQ2PD_RR, lanes);
            return true;
        }
        const bool half = !toF64 && p.f64;   // an f64 loop's half-width floats: the low dwords
        const uint8_t bytes = half ? HW : W;
        const Instruction cv = vop(toF64 ? Op::VCVTDQ2PD_RR : Op::VCVTDQ2PS_RR, exp.mintVector(bytes), lanes,
                                   NO_REG, bytes);
        VB->instructions.push_back(cv);
        if (half) halfVec.insert(in.rd);
        M[in.rd] = cv.rd;
        vec.insert(in.rd);
        return true;
    }
    // The convert `vcvtdq2pd` already made (a cvtLoad's); a bit-lane source is still integers,
    // and its conversion emitBitMove's (laneCvtOf). A byte cvtLoad's convert, double or float,
    // the extending load's convert made too.
    const Instruction* byteSrc = isIntToFP(in.op) ? defThroughCopies(defIns, in.rs1) : nullptr;
    const bool byteCvt = byteSrc && byteSrc->size == 1 && p.cvtLoads.count(byteSrc);
    // A copy of a byte cvtLoad's value: the same converted vector, under another name.
    if ((in.op == Op::MOV_RR || in.op == Op::COPY) && vec.count(in.rs1)) {
        const Instruction* src = defThroughCopies(defIns, in.rs1);
        if (src && src->size == 1 && p.cvtLoads.count(src)) {
            M[in.rd] = M.at(in.rs1);
            vec.insert(in.rd);
            return true;
        }
    }
    if ((isIntToF64(in.op) || byteCvt) && vec.count(in.rs1) &&
        !p.bitLanes.count(in.rs1)) {
        M[in.rd] = M.at(in.rs1);
        vec.insert(in.rd);
        return true;
    }
    if (p.pairF64 && in.op == Op::CVTSS2SD_RR && vec.count(in.rs1)) {   // eight floats: each half widened
        widenToPair(in.rd, Op::VCVTPS2PD_RR, M.at(in.rs1));
        return true;
    }
    if (p.pairF64 && in.op == Op::CVTSD2SS_RR && pairVec.count(in.rs1)) {   // each half narrowed, joined
        M[in.rd] = narrowPair(Op::VCVTPD2PS_RR, in.rs1);
        vec.insert(in.rd);
        return true;
    }
    if (in.op == Op::CVTSS2SD_RR && vec.count(in.rs1)) {   // four floats (an xmm) widened to doubles
        const Instruction cv = vop(Op::VCVTPS2PD_RR, exp.mintVector(W), M.at(in.rs1), NO_REG, W);
        VB->instructions.push_back(cv);
        M[in.rd] = cv.rd;
        vec.insert(in.rd);
        return true;
    }
    if (in.op == Op::CVTSD2SS_RR && vec.count(in.rs1)) {   // four doubles narrowed to four floats
        // Its size is the SOURCE's 32 bytes: the encoder takes VEX.L from it, and 16 would read
        // an xmm, two doubles.
        const Instruction cv = vop(Op::VCVTPD2PS_RR, exp.mintVector(HW), M.at(in.rs1), NO_REG, W);
        VB->instructions.push_back(cv);
        M[in.rd] = cv.rd;
        vec.insert(in.rd);
        halfVec.insert(in.rd);
        return true;
    }
    return false;
}

void WidenRun::collectBranchTargets(const Instruction* inp) {
    // A branch of the body or the find-first exit: the lanes its Jcc sends on.
    targets.clear();
    if (inp == p.early.cmp) targets.push_back({p.early.jccToExit, &exitMask, -1});
    for (size_t b = 0; b < p.pred.branches.size(); ++b)
        if (p.pred.branches[b].cmp == inp)
            targets.push_back({p.pred.branches[b].jcc, &branchLanes[b].taken, static_cast<int>(b)});
}

bool WidenRun::emitFpBranch(const Instruction* inp) {
    const Instruction& in = *inp;
    auto mk = p.maskCmpOf.find(inp);
    const Instruction* vcmp = mk == p.maskCmpOf.end() ? nullptr : mk->second;
    // An FP compare only selects or counts' conditions read: the lane flags, each reader's mask
    // made where it reads its predicate.
    if (targets.empty() && (vcmp || p.fpSelCmps.count(inp))) {
        flags = LaneFlagState{LaneFlags::Fp, NO_REG, NO_REG, in.size};
        flags.fpCmp = vcmp ? vcmp : inp;
        fpMasks.clear();
        return true;
    }
    // An FP compare's lanes, VCMPPD / PS (an integer compare of bit lanes is emitBitMove's).
    const bool fpCmp = vcmp || in.op == Op::UCOMISD_RR || in.op == Op::UCOMISS_RR;
    if (!targets.empty() && !p.intLanes && fpCmp) {
        for (const BranchTarget& t : targets) {
            AvxPred pr;
            if (vcmp ? !maskBranchPredicate(*vcmp, t.taken, pr) : !ucomisJccPredicate(t.taken, pr))
                throw std::logic_error("widenLoop: the plan admitted a branch with no AVX predicate: " +
                                       renderInstr(in));
            *t.mask = fpCompareMask(vcmp ? *vcmp : in, pr);   // whose operands the lanes compare
        }
        return true;
    }
    return false;
}

// The lanes where `pr` holds of FP compare `src`'s operands: VCMPPD / PS; for a double pair's
// compare, each half's qword masks, their low dwords the f32 loop's mask.
VReg WidenRun::fpCompareMask(const Instruction& src, AvxPred pr) {
    if (p.pairF64 && (src.op == Op::UCOMISD_RR || src.op == Op::VCMPSD_RRRI)) {
        VReg h[2];
        for (int k = 0; k < 2; ++k) {   // at 512 bits each half into a k of its eight lanes
            Instruction m = kMasks() ? vcmpk(Op::VCMPPD_KRRI, exp.mintMask(), pairOf(src.rs1, k), pairOf(src.rs2, k), W,
                                             static_cast<uint8_t>(pr))
                                     : vop(Op::VCMPPD_RRRI, exp.mintVector(W), pairOf(src.rs1, k), pairOf(src.rs2, k), W);
            m.imm = static_cast<uint8_t>(pr);
            VB->instructions.push_back(m);
            h[k] = m.rd;
        }
        return kMasks() ? joinPairMasks(h[0], h[1]) : packQwordHalves(h[0], h[1]);
    }
    if (p.halfF32 && (src.op == Op::UCOMISS_RR || src.op == Op::VCMPSS_RRRI)) {   // four floats: a dword mask, widened
        if (kMasks()) {   // eight floats into k: bit i float i's, its double's lane
            const Instruction k = vcmpk(Op::VCMPPS_KRRI, exp.mintMask(), vectorOfFor(src.rs1, true),
                                        vectorOfFor(src.rs2, true), HW, static_cast<uint8_t>(pr));
            VB->instructions.push_back(k);
            CFG_DEBUG_PRINT("LoopVec", "  %s: %s of half-width floats into k v%u (VCMPPS ymm)\n", fn.name.c_str(),
                            renderInstr(src).c_str(), static_cast<unsigned>(k.rd.num()));
            return k.rd;
        }
        Instruction m = vop(Op::VCMPPS_RRRI, exp.mintVector(HW), vectorOfFor(src.rs1, true), vectorOfFor(src.rs2, true), HW);
        m.imm = static_cast<uint8_t>(pr);
        VB->instructions.push_back(m);
        const Instruction q = vop(Op::VPMOVSXDQ_RR, exp.mintVector(W), m.rd, NO_REG, W);
        VB->instructions.push_back(q);
        return q.rd;
    }
    Instruction m = kMasks() ? vcmpk(p.f64 ? Op::VCMPPD_KRRI : Op::VCMPPS_KRRI, exp.mintMask(), vectorOf(src.rs1),
                                     vectorOf(src.rs2), W, static_cast<uint8_t>(pr))
                             : vop(p.f64 ? Op::VCMPPD_RRRI : Op::VCMPPS_RRRI, exp.mintVector(W), vectorOf(src.rs1),
                                   vectorOf(src.rs2), W);
    m.imm = static_cast<uint8_t>(pr);
    VB->instructions.push_back(m);
    return m.rd;
}

// A select's or a SETcc's mask: an FP compare's on the condition's predicate (one a predicate),
// else the integer flags' (laneMask).
VReg WidenRun::condMask(const LaneCond& c) {
    if (c.mask != LaneMask::Fp) return laneMask(c.mask);
    if (auto it = fpMasks.find(c.pred); it != fpMasks.end()) return it->second;
    if (!flags.fpCmp) throw std::logic_error("widenLoop: an FP lane mask with no FP compare");
    const VReg m = fpCompareMask(*flags.fpCmp, c.pred);
    fpMasks.emplace(c.pred, m);
    return m;
}

// An interleave group, f64 pairs or 4-byte pairs (f32 / i32): two vectors split into the
// even and the odd elements -- VUNPCKL/HPD for qwords, VSHUFPS 0x88 / 0xDD for dwords,
// both leaving qwords in the order 0,2,1,3 -- and a store group the reverse, VUNPCKL/H
// PD / PS from that order; or three qwords (below). Ahead of the integer path, which
// would take an i32 member.
// The index of a two-table permute at 512 bits, in VP once each: the split's lanes `odd`,
// odd + 2, ... ; the merge's lanes `k >> 1` of the first table and of the second alternating,
// from lane `high ? n/2 : 0` (n the lanes of a vector).
VReg WidenRun::pairPermuteIndex(bool merge, bool second) {
    const int key = (merge ? 2 : 0) + (second ? 1 : 0);
    if (pairIndex[key] != NO_REG) return pairIndex[key];
    const IndexLanes x = indexLanes();
    VReg idx;
    if (!merge) {
        idx = laneOffsetsOf(2, x.kind);
        if (second) idx = x.op(x.add, idx, vectorOfImm(1));
    } else {
        // (k >> 1) + (k & 1) * n, plus n/2 for the upper half.
        const VReg ramp = laneOffsetsOf(1, x.kind);
        const VReg half = x.shift(x.srl, ramp, 1);
        const VReg low = x.op(Op::VPAND_RR, ramp, vectorOfImm(1));
        idx = x.op(x.add, half, x.shift(x.sll, low, x.log2n));
        if (second) idx = x.op(x.add, idx, vectorOfImm(x.n / 2));
    }
    pairIndex[key] = idx;
    return idx;
}

// A group of three at 512 bits: each vector two two-table permutes, `step` 1 over the first two
// tables and `step` 2 over that result and the third. n lanes a vector, lane j.
//   Split, member `which` = m: lane j is element e = 3j + m of (L0, L1, L2). Step 1 takes e from
//   (L0, L1) (an e of 2n or more reads a lane step 2 replaces); step 2 keeps lane j of the first
//   table where e < 2n, else takes e - n -- lane e - 2n of L2.
//   Merge, output vector `which` = o: lane j is element E = o n + j, member m = E mod 3's
//   element k = E div 3 (k = (43 E) >> 7, exact for E < 64: 3n is at most 48). Step 1 takes k
//   + m n from (A0, A1) (m = 2 reads a lane step 2 replaces); step 2 keeps lane j where m < 2,
//   else takes n + k -- A2's lane k.
// Step 2's choice is a mask, 0 - h, h the 0 / 1 of `e >= 2n` (e >> log2 2n) or of `m == 2`
// (m >> 1): lane j + ((other - j) & mask).
VReg WidenRun::triplePermuteIndex(bool merge, int which, int step) {
    const int key = (merge ? 100 : 0) + which * 10 + step;
    if (auto it = tripleIndex.find(key); it != tripleIndex.end()) return it->second;
    const IndexLanes x = indexLanes();
    const VReg j = laneOffsetsOf(1, x.kind);
    auto times = [&](VReg v, std::initializer_list<int> shifts) {   // v times the sum of 2^s
        VReg sum = NO_REG;
        for (int s : shifts) {
            const VReg t = s == 0 ? v : x.shift(x.sll, v, s);
            sum = sum == NO_REG ? t : x.op(x.add, sum, t);
        }
        return sum;
    };
    auto choose = [&](VReg h, VReg other) {   // j where h is 0, `other` where it is 1
        const VReg mask = x.op(x.sub, vectorOfImm(0), h);
        return x.op(x.add, j, x.op(Op::VPAND_RR, x.op(x.sub, other, j), mask));
    };
    VReg idx;
    if (!merge) {
        VReg e = laneOffsetsOf(3, x.kind);
        if (which != 0) e = x.op(x.add, e, vectorOfImm(which));
        idx = step == 1 ? e : choose(x.shift(x.srl, e, x.log2n + 1), x.op(x.sub, e, vectorOfImm(x.n)));
    } else {
        VReg e = j;
        if (which != 0) e = x.op(x.add, e, vectorOfImm(which * x.n));
        const VReg k = x.shift(x.srl, times(e, {5, 3, 1, 0}), 7);
        const VReg m = x.op(x.sub, e, times(k, {1, 0}));
        idx = step == 1 ? x.op(x.add, k, x.shift(x.sll, m, x.log2n))
                        : choose(x.shift(x.srl, m, 1), x.op(x.add, k, vectorOfImm(x.n)));
    }
    tripleIndex.emplace(key, idx);
    return idx;
}

// The lane ops an index vector is built with in VP, at the loop's lane width (dwords or qwords).
WidenRun::IndexLanes WidenRun::indexLanes() {
    const bool q = laneBytes == 8;
    IndexLanes x;
    x.run = this;
    x.kind = q ? 8 : 4;
    x.add = q ? Op::VPADDQ_RR : Op::VPADDD_RR;
    x.sub = q ? Op::VPSUBQ_RR : Op::VPSUBD_RR;
    x.sll = q ? Op::VPSLLQ_RRI : Op::VPSLLD_RRI;
    x.srl = q ? Op::VPSRLQ_RRI : Op::VPSRLD_RRI;
    x.n = W / laneBytes;
    while ((1 << x.log2n) < x.n) ++x.log2n;
    return x;
}

VReg WidenRun::IndexLanes::op(Op o, VReg a, VReg b) const {
    const Instruction v = vop(o, run->exp.mintVector(run->W), a, b, run->W);
    run->ph.push_back(v);
    return v.rd;
}

VReg WidenRun::IndexLanes::shift(Op o, VReg a, int count) const {
    Instruction v = vop(o, run->exp.mintVector(run->W), a, NO_REG, run->W);
    v.imm = count;
    run->ph.push_back(v);
    return v.rd;
}

// An interleave group of two or three at 512 bits (emitInterleave): its loads split, or its store
// merged, by two-table permutes -- one a vector for a pair, two for three (triplePermuteIndex).
// `next` steps an access to the group's next vector.
template <class Next>
bool WidenRun::emitInterleaveZmm(const Instruction* inp, const VecPlan::Interleave& g, Next next) {
    const Instruction& in = *inp;
    const Op permOp = laneBytes == 4 ? Op::PERMT2_PS_RRR : Op::PERMT2_PD_RRR;
    auto permute = [&](VReg idx, VReg t0, VReg t1) {
        Instruction v = vop(permOp, exp.mintVector(W), idx, t0, W);
        v.rs3 = t1;
        VB->instructions.push_back(v);
        return v.rd;
    };
    const size_t N = g.lane.size();
    if (N != 2 && N != 3) throw std::logic_error("widenLoop: an interleave group of " + std::to_string(N));
    // Vector `which` of the split (merge): member which's lanes (the stored vector which's).
    auto shuffled = [&](bool merge, int which, const std::vector<VReg>& t) {
        if (N == 2) return permute(pairPermuteIndex(merge, which == 1), t[0], t[1]);
        const VReg first = permute(triplePermuteIndex(merge, which, 1), t[0], t[1]);
        return permute(triplePermuteIndex(merge, which, 2), first, t[2]);
    };
    if (!g.store) {
        auto at = [&](const Instruction* m) { return std::find(p.body.begin(), p.body.end(), m); };
        const auto firstIt = std::min_element(g.lane.begin(), g.lane.end(),
                                              [&](const Instruction* a, const Instruction* b) { return at(a) < at(b); });
        if (inp != *firstIt || vec.count(g.lane[0]->rd)) return true;
        Instruction l0 = cfgCloneRemap(in, M);
        OpndAddr* a = l0.operandIf<OpndAddr>();
        if (!a) throw std::logic_error("widenLoop: an interleave group's access has no register address");
        a->disp -= static_cast<int32_t>(firstIt - g.lane.begin()) * laneBytes;
        l0.op = Op::VMOVUPD_RM;
        l0.rd = exp.mintVector(W);
        l0.size = W;
        std::vector<Instruction> loads{l0};
        while (loads.size() < N) {
            loads.push_back(next(loads.back()));
            loads.back().rd = exp.mintVector(W);
        }
        std::vector<VReg> t;
        for (const Instruction& l : loads) {
            VB->instructions.push_back(l);
            t.push_back(l.rd);
        }
        for (size_t m = 0; m < N; ++m) M[g.lane[m]->rd] = shuffled(false, static_cast<int>(m), t);
        for (const Instruction* m : g.lane) vec.insert(m->rd);
        CFG_DEBUG_PRINT("LoopVec", "  %s: an interleave group of %zu's loads split by VPERMT2 (zmm)\n", fn.name.c_str(), N);
        return true;
    }
    if (++storeSeen[&g] < g.lane.size()) return true;   // written at the last member
    std::vector<VReg> members;
    for (const Instruction* m : g.lane) members.push_back(vectorOf(m->rs1));
    Instruction s = cfgCloneRemap(*g.lane[0], M);
    s.op = Op::VMOVUPD_MR;
    s.size = W;
    for (size_t o = 0; o < N; ++o) {
        if (o > 0) s = next(s);
        s.rs1 = shuffled(true, static_cast<int>(o), members);
        VB->instructions.push_back(s);
    }
    CFG_DEBUG_PRINT("LoopVec", "  %s: an interleave group of %zu's store merged by VPERMT2 (zmm)\n", fn.name.c_str(), N);
    return true;
}

bool WidenRun::emitInterleave(const Instruction* inp) {
    const Instruction& in = *inp;
    if (const VecPlan::Interleave* g = interleaveOf(p, inp)) {
        const bool dwords = laneBytes == 4;
        // A vector past an access of the group: the next vector of it.
        const uint8_t width = W;
        auto secondHalf = [width](Instruction c) {
            OpndAddr* a = c.operandIf<OpndAddr>();
            if (!a) throw std::logic_error("widenLoop: an interleave group's access has no register address");
            a->disp += width;
            return c;
        };
        // A pair or a group of three at 512 bits: two-table permutes (VPERMT2PD / PS) over the
        // group's vectors. A pair's split: member m is lanes m, m+2, ... of (L0, L1); its merge:
        // the vectors' lanes 0, n, 1, n+1, ... of (even, odd) and their upper half. Three: two
        // permutes a vector (triplePermuteIndex). Each in element order: no VPERMPD.
        if (kMasks() && !(p.halfF32 && g->lane[0]->size == 4)) return emitInterleaveZmm(inp, *g, secondHalf);
        auto perm = [&](VReg x) {                 // qwords 0,2,1,3: the even / odd split's order
            if (!p.interleaveInOrder) return x;
            Instruction v = vop(Op::VPERMPD_RRI, exp.mintVector(W), x, NO_REG, W);
            v.imm = 0xD8;
            VB->instructions.push_back(v);
            return v.rd;
        };
        auto shuffle = [&](Op op, VReg x, VReg y, int imm) {
            Instruction v = vop(op, exp.mintVector(W), x, y, W);
            if (imm >= 0) v.imm = imm;
            VB->instructions.push_back(v);
            return v.rd;
        };
        auto split = [&](bool odd, VReg x, VReg y) {
            return dwords ? shuffle(Op::VSHUFPS_RRRI, x, y, odd ? 0xDD : 0x88)
                          : shuffle(odd ? Op::VUNPCKHPD_RR : Op::VUNPCKLPD_RR, x, y, -1);
        };
        auto merge = [&](bool high, VReg x, VReg y) {
            return shuffle(dwords ? (high ? Op::VUNPCKHPS_RR : Op::VUNPCKLPS_RR)
                                  : (high ? Op::VUNPCKHPD_RR : Op::VUNPCKLPD_RR), x, y, -1);
        };
        // Three qwords (VF 4): A = elements 0,3,6,9 of the three vectors L0..L2, B 1,4,7,10,
        // C 2,5,8,11, through P = 0,1,6,7, Q = 2,3,8,9 and R = 4,5,10,11 -- VPBLENDD
        // (a qword mask, doubled) and VPERMPD only. Lanes come out in element order.
        auto blend = [&](VReg x, VReg y, unsigned qmask) {   // qword i from y where bit i
            unsigned d = 0;
            for (unsigned b = 0; b < 4; ++b)
                if (qmask & (1u << b)) d |= 3u << (2 * b);
            return shuffle(Op::VPBLENDD_RRRI, x, y, static_cast<int>(d));
        };
        auto permq = [&](VReg x, int imm) { return shuffle(Op::VPERMPD_RRI, x, NO_REG, imm); };
        if (g->lane.size() == 3 && W != kYmmBytes)
            throw std::logic_error("widenLoop: a group of three needs 32-byte vectors");
        // Three dwords (VF 8): member m's eight elements sit in L0..L2 at positions 3j + m mod
        // 8, one per position, so two dword blends gather them into T_m -- from L0, L1 and L2
        // over the position sets S0 = {0,3,6}, S1 = {1,4,7}, S2 = {2,5}, rotated by m -- and
        // VPERMD by (3j + m) mod 8 orders them. Its index reads the low 3 bits only, so that
        // is the step-3 dword ramp plus m; a store group permutes back by the ramp minus 3m
        // (3 is its own inverse mod 8) and blends each L from the three.
        const unsigned S1 = 0x92, S2 = 0x24;   // S0 is what neither blend replaces
        auto blend3 = [&](VReg base, VReg at1, VReg at2) {   // base, at1 on S1, at2 on S2
            return shuffle(Op::VPBLENDD_RRRI, shuffle(Op::VPBLENDD_RRRI, base, at1, static_cast<int>(S1)), at2,
                           static_cast<int>(S2));
        };
        auto rampPlus = [&](int64_t add) {   // the step-3 dword ramp plus `add`, in VP
            const VReg ramp = laneOffsetsOf(3, 4);
            if (add % 8 == 0) return ramp;
            const VReg c = exp.mint();
            ph.push_back(Instr::mov_ri(c, ((add % 8) + 8) % 8));
            const Instruction v = vop(Op::VPADDD_RR, exp.mintVector(W), ramp, splatOf(exp, ph, 4, true, c, W), W);
            ph.push_back(v);
            return v.rd;
        };
        auto permd = [&](VReg index, VReg src) { return shuffle(Op::VPERMD_RR, index, src, -1); };
        if (!g->store) {
            // Every lane, made at whichever member the body reads first.
            auto at = [&](const Instruction* m) { return std::find(p.body.begin(), p.body.end(), m); };
            const auto firstIt = std::min_element(g->lane.begin(), g->lane.end(),
                                                  [&](const Instruction* a, const Instruction* b) { return at(a) < at(b); });
            if (inp == *firstIt && !vec.count(g->lane[0]->rd)) {
                Instruction l0 = cfgCloneRemap(in, M);
                // A member read before lane 0: lane 0's address is its k elements back, as the
                // group's one base and step make it on every iteration.
                OpndAddr* a = l0.operandIf<OpndAddr>();
                if (!a) throw std::logic_error("widenLoop: an interleave group's access has no register address");
                a->disp -= static_cast<int32_t>(firstIt - g->lane.begin()) * (dwords ? 4 : 8);
                l0.op = Op::VMOVUPD_RM;
                l0.rd = exp.mintVector(W);
                l0.size = W;
                std::vector<Instruction> loads{l0};
                while (loads.size() < g->lane.size()) {
                    loads.push_back(secondHalf(loads.back()));
                    loads.back().rd = exp.mintVector(W);
                }
                for (const Instruction& l : loads) VB->instructions.push_back(l);
                if (g->lane.size() == 2) {
                    M[g->lane[0]->rd] = perm(split(false, loads[0].rd, loads[1].rd));
                    M[g->lane[1]->rd] = perm(split(true, loads[0].rd, loads[1].rd));
                } else if (dwords) {
                    const VReg L0 = loads[0].rd, L1 = loads[1].rd, L2 = loads[2].rd;
                    M[g->lane[0]->rd] = permd(rampPlus(0), blend3(L0, L1, L2));
                    M[g->lane[1]->rd] = permd(rampPlus(1), blend3(L2, L0, L1));
                    M[g->lane[2]->rd] = permd(rampPlus(2), blend3(L1, L2, L0));
                } else {
                    const VReg L0 = loads[0].rd, L1 = loads[1].rd, L2 = loads[2].rd;
                    const VReg p0167 = blend(L0, L1, 0xC), r451011 = blend(L1, L2, 0xC);
                    const VReg q2389 = blend(permq(L0, 0xEE), permq(L2, 0x44), 0xC);
                    M[g->lane[0]->rd] = blend(p0167, q2389, 0xA);
                    M[g->lane[1]->rd] = blend(permq(p0167, 0xF5), permq(r451011, 0xA0), 0xA);
                    M[g->lane[2]->rd] = blend(q2389, r451011, 0xA);
                }
                for (const Instruction* m : g->lane) vec.insert(m->rd);
            }
            return true;
        }
        if (++storeSeen[g] < g->lane.size()) return true;   // written at the last member
        // An f64 loop's float pair (halfF32): each lane's two floats one qword, from the members'
        // half-width float vectors. VUNPCKL/HPS pairs them. At 256 bits (four floats an xmm), in
        // the split's order (lanes 0,2,1,3) that gives qwords 0,2 and 1,3, which VUNPCKL/HPD puts
        // back in element order; two 16-byte stores. At 512 (eight floats a ymm, in element order:
        // emitInterleaveZmm's groups are) the in-lane unpacks give pairs 0,1 | 4,5 and 2,3 | 6,7:
        // joined, the 128-bit blocks are pairs 01 45 23 67, which VSHUFF64X2 0xD8 orders for one
        // 64-byte store.
        if (p.halfF32 && g->lane[0]->size == 4) {
            if (g->lane.size() != 2) throw std::logic_error("widenLoop: a half-width float group of other than two");
            auto shuffleHalf = [&](Op op, VReg x, VReg y) {
                Instruction v = vop(op, exp.mintVector(HW), x, y, HW);
                VB->instructions.push_back(v);
                return v.rd;
            };
            const VReg a = vectorOfFor(g->lane[0]->rs1, true), b = vectorOfFor(g->lane[1]->rs1, true);
            VReg lo = shuffleHalf(Op::VUNPCKLPS_RR, a, b), hi = shuffleHalf(Op::VUNPCKHPS_RR, a, b);
            if (W == kMaxVecBytes) {
                const VReg joined = joinHalves(lo, hi, VB->instructions);
                Instruction v = vop(Op::VSHUFF64X2_RRRI, exp.mintVector(W), joined, joined, W);
                v.imm = 0xD8;
                VB->instructions.push_back(v);
                Instruction s = cfgCloneRemap(*g->lane[0], M);
                s.op = Op::VMOVUPD_MR;
                s.size = W;
                s.rs1 = v.rd;
                VB->instructions.push_back(s);
                return true;
            }
            if (!p.interleaveInOrder) {
                const VReg l = lo;
                lo = shuffleHalf(Op::VUNPCKLPD_RR, l, hi);
                hi = shuffleHalf(Op::VUNPCKHPD_RR, l, hi);
            }
            Instruction s = cfgCloneRemap(*g->lane[0], M);
            s.op = Op::VMOVUPD_MR;
            s.size = HW;
            s.rs1 = lo;
            VB->instructions.push_back(s);
            OpndAddr* ad = s.operandIf<OpndAddr>();
            if (!ad) throw std::logic_error("widenLoop: an interleave group's access has no register address");
            ad->disp += HW;
            s.rs1 = hi;
            VB->instructions.push_back(s);
            return true;
        }
        Instruction s0 = cfgCloneRemap(*g->lane[0], M);
        s0.op = Op::VMOVUPD_MR;
        s0.size = W;
        std::vector<VReg> parts;
        if (g->lane.size() == 2) {
            const VReg even = perm(vectorOf(g->lane[0]->rs1)), odd = perm(vectorOf(g->lane[1]->rs1));
            parts = {merge(false, even, odd), merge(true, even, odd)};
        } else if (dwords) {
            const VReg T0 = permd(rampPlus(0), vectorOf(g->lane[0]->rs1));
            const VReg T1 = permd(rampPlus(-3), vectorOf(g->lane[1]->rs1));
            const VReg T2 = permd(rampPlus(-6), vectorOf(g->lane[2]->rs1));
            parts = {blend3(T0, T1, T2), blend3(T2, T0, T1), blend3(T1, T2, T0)};
        } else {
            const VReg A = vectorOf(g->lane[0]->rs1), B = vectorOf(g->lane[1]->rs1),
                       C = vectorOf(g->lane[2]->rs1);
            const VReg p0167 = shuffle(Op::VUNPCKLPD_RR, A, B, -1), r451011 = shuffle(Op::VUNPCKHPD_RR, B, C, -1);
            const VReg q2389 = blend(C, A, 0xA);
            parts = {blend(p0167, permq(q2389, 0x44), 0xC), blend(r451011, p0167, 0xC),
                     blend(permq(q2389, 0xEE), r451011, 0xC)};
        }
        for (size_t k = 0; k < parts.size(); ++k) {
            s0.rs1 = parts[k];
            VB->instructions.push_back(s0);
            s0 = secondHalf(s0);
        }
        return true;
    }
    return false;
}

// Integer lane data -- its loads and stores VMOVDQU, its ALU ops packed.
bool WidenRun::emitIntLane(const Instruction* inp, int chunk) {
    const Instruction& in = *inp;
    if (!p.intLanes) return false;
    const VReg d = InstrAccess::getDef(in);
    // Every store of an integer loop is a lane store (planLoop declined the rest): of
    // lane data, an invariant, or a constant.
    const bool laneStore = isMemStore(in.op);
    const bool setsLaneFlags = InstrAccess::flagDefs(in, fn) != 0 && readsAny(in, p.intData);
    if (!(laneStore || setsLaneFlags || (d != NO_REG && p.intData.count(d)))) return false;
    if (in.op == Op::MOV_RM || in.op == Op::MOVX_RM || laneStore) {   // MOVX: an i32's movsxd
        Instruction c = cfgCloneRemap(in, M);
        c.op = laneStore ? Op::VMOVDQU_MR
             : p.extLoads.count(inp) ? extendingLoadOf(in.size, p.intBytes, in.hasFlag(FLAG_SIGNED))
                                     : Op::VMOVDQU_RM;
        c.size = W;
        // As the FP moves': one access's elements stay in its field (an extending load reads
        // fewer bytes than W, and says nothing).
        c.setFieldTag(p.flatLoads.count(inp) || p.extLoads.count(inp) ? 0 : fieldTagOfWidth(c.fieldTag(), W));
        flatChunk(inp, c, chunk, in.size);
        if (laneStore) {
            c.rs1 = in.op == Op::MOV_MI ? vectorOfImm(in.imm) : vectorOf(in.rs1);
            c.imm = 0;
            maskIfInArm(inp, c, w4 ? Op::VPMASKMOVD_MR : Op::VPMASKMOVQ_MR);
        } else {
            c.rd = exp.mintVector(W);
            M[d] = c.rd;
            vec.insert(d);
            maskLoadIfInArm(inp, c, w4 ? Op::VPMASKMOVD_RM : Op::VPMASKMOVQ_RM);
        }
        VB->instructions.push_back(c);
        return true;
    }
    if (in.op == Op::MOV_RR || in.op == Op::COPY || isIdentityExtension(p, in, defIns)) {
        const auto src = M.find(in.rs1);
        if (src == M.end())
            throw std::logic_error("widenLoop: a lane copy of a value with no vector: " + renderInstr(in));
        M[d] = src->second;
        vec.insert(d);
        return true;
    }
    if (setccAsCmovcc(in.op) != OpRegistry::NOP) {
        M[d] = truthLanes(in);
        vec.insert(d);
        return true;
    }
    if (InstrAccess::flagUses(in, fn) != 0) {   // a select on the lane flags
        const Instruction v = laneSelect(in);
        M[d] = v.rd;
        vec.insert(d);
        VB->instructions.push_back(v);
        return true;
    }
    if (in.op == Op::LEA_R) {
        M[d] = laneLea(in, p.intBytes);
        vec.insert(d);
        return true;
    }
    if (in.op == Op::BSWAP_R && in.size == 4 && p.intBytes == 4) {
        const Instruction v = vop(Op::VPSHUFB_RR, exp.mintVector(W), vectorOf(in.rs1), bswapControl(), W);
        VB->instructions.push_back(v);
        M[d] = v.rd;
        vec.insert(d);
        return true;
    }
    if (p.mulHi.count(inp)) return true;        // widened with its shift
    if (emitMulHi(inp, d)) return true;
    if ((in.op == Op::IMUL_RR || in.op == Op::IMUL_RI) && in.size == 8 && p.intBytes == 8) {
        // Of two 32-bit lane values extended the same way: one `vpmuludq` /
        // `vpmuldq`; otherwise VPMULQ_RR (lowerLaneMulQ expands it).
        const bool byImm = in.op == Op::IMUL_RI;
        const int k = ext32Kind(p, in.rs1, defIns);
        const VReg r = exp.mintVector(W);
        const bool halves = !byImm && k != 0 && k == ext32Kind(p, in.rs2, defIns);
        VB->instructions.push_back(vop(halves ? (k == 2 ? Op::VPMULDQ_RR : Op::VPMULUDQ_RR) : Op::VPMULQ_RR,
                                       r, vectorOf(in.rs1), byImm ? vectorOfImm(in.imm) : vectorOf(in.rs2),
                                       W));
        M[d] = r;
        vec.insert(d);
        return true;
    }
    emitIntLaneForm(inp, chunk, d, setsLaneFlags);
    return true;
}

bool WidenRun::emitMulHi(const Instruction* inp, VReg d) {
    const Instruction& in = *inp;
    if (auto mh = std::find_if(p.mulHi.begin(), p.mulHi.end(),
                               [&](const auto& e) { return e.second.shift == inp; });
        mh != p.mulHi.end()) {
        // mulhi: each qword's low dword times C as a 64-bit product (vpmuldq, or
        // vpmuludq zero-extended), the even dwords' then the odd dwords' (shifted
        // down), their high halves blended back into place; then the rest of `k`.
        const bool sx = in.op == Op::SAR_RI;
        const Op mul = sx ? Op::VPMULDQ_RR : Op::VPMULUDQ_RR;
        const VReg v = vectorOf(mh->second.lane), c = vectorOfImm(mh->second.c);
        auto shiftQ = [&](Op op, VReg src) {
            Instruction s = vop(op, exp.mintVector(W), src, NO_REG, W);
            s.imm = kDwordBits;
            VB->instructions.push_back(s);
            return s.rd;
        };
        const Instruction even = vop(mul, exp.mintVector(W), v, c, W);
        VB->instructions.push_back(even);
        const Instruction odd = vop(mul, exp.mintVector(W), shiftQ(Op::VPSRLQ_RRI, v), c, W);
        VB->instructions.push_back(odd);
        // The odd dwords from `odd` (vpblendd 0xAA: one uop, no mask register; at 512 bits, with
        // no VPBLENDD, VPBLENDMD on a k of the odd dwords).
        const VReg evenHi = shiftQ(Op::VPSRLQ_RRI, even.rd);
        Instruction blend = kMasks() ? kBlend(evenHi, odd.rd, constMask(0xAAAA, ph))
                                     : vop(Op::VPBLENDD_RRRI, exp.mintVector(W), evenHi, odd.rd, W);
        if (!kMasks()) blend.imm = 0xAA;
        VB->instructions.push_back(blend);
        VReg r = blend.rd;
        if (in.imm > kDwordBits) {
            Instruction s = vop(sx ? Op::VPSRAD_RRI : Op::VPSRLD_RRI, exp.mintVector(W), r, NO_REG, W);
            s.imm = in.imm - kDwordBits;
            VB->instructions.push_back(s);
            r = s.rd;
        }
        M[d] = r;
        vec.insert(d);
        return true;
    }
    return false;
}

void WidenRun::emitIntLaneForm(const Instruction* inp, int chunk, VReg d, bool setsLaneFlags) {
    const Instruction& in = *inp;
    // A 32-bit op on an f64 loop's qword bit lanes (dwordOnQword): its value the dword op's low
    // half, the high one cleared as the r32 write zero-extends; its flags those of the operands
    // shifted up by 32 and compared as qwords (order, equality, zero and sign are the dwords').
    const bool dq = dwordOnQword(p, in);
    IntLaneForm f;
    if (!intLaneFormOf(in, dq ? 4 : intLaneBytes(), f))
        throw std::logic_error("widenLoop: the plan admitted " + renderInstr(in) + " but it has no lane form");
    const int64_t immMask = dq ? int64_t(0xFFFFFFFF) : int64_t(-1);
    auto operand = [&](IntLaneForm::Src s) {
        using S = VecPlan::MapSlot;
        switch (s) {
            case IntLaneForm::Src::Rs1:
                if (const VReg v = mapOperand(inp, S::Rs1, chunk); v != NO_REG) return v;
                return vectorOf(in.rs1);
            case IntLaneForm::Src::Rs2:
                if (const VReg v = mapOperand(inp, S::Rs2, chunk); v != NO_REG) return v;
                return vectorOf(in.rs2);
            case IntLaneForm::Src::Imm:
                if (const VReg v = mapOperand(inp, S::Imm, chunk); v != NO_REG) return v;
                return vectorOfImm(in.imm & immMask);
            case IntLaneForm::Src::Const: return vectorOfImm(f.k & immMask);
        }
        throw std::logic_error("widenLoop: an IntLaneForm source out of range");
    };
    auto push = [&](const Instruction& i) {
        VB->instructions.push_back(i);
        return i.rd;
    };
    auto shiftedUp = [&](VReg v) {   // dq's flags operand: the low dword moved to the top
        if (v == NO_REG) return v;
        Instruction s = vop(Op::VPSLLQ_RRI, exp.mintVector(W), v, NO_REG, W);
        s.imm = kDwordBits;
        return push(s);
    };
    VReg r = NO_REG;
    if (f.packed != OpRegistry::NOP) {
        const uint8_t shiftLanes = dq ? 4 : intLaneBytes();
        if (f.sraq) {
            r = sraQwords(operand(f.a), in.imm);
        } else if (f.rot) {
            const int64_t left = in.op == Op::ROL_RI ? in.imm : 8 * shiftLanes - in.imm;
            const VReg x = operand(f.a);
            Instruction hi = vop(packedShiftImmOf(Op::SHL_RI, shiftLanes), exp.mintVector(W), x, NO_REG, W);
            hi.imm = left;
            Instruction lo = vop(packedShiftImmOf(Op::SHR_RI, shiftLanes), exp.mintVector(W), x, NO_REG, W);
            lo.imm = 8 * shiftLanes - left;
            r = push(vop(Op::VPOR_RR, exp.mintVector(W), push(hi), push(lo), W));
        } else {
            // A shift's op is the lanes it shifts (shiftLanes: dwords for a dword op on qword lanes).
            const Op sop = f.shift ? packedShiftImmOf(narrowShiftOf(in, shiftLanes, defIns), shiftLanes) : f.packed;
            if (sop == OpRegistry::NOP)
                throw std::logic_error("widenLoop: no packed shift of " + std::to_string(shiftLanes) +
                                       "-byte lanes for " + renderInstr(in));
            Instruction v = f.shift ? vop(sop, exp.mintVector(W), operand(f.a), NO_REG, W)
                                    : vop(sop, exp.mintVector(W), operand(f.a), operand(f.b), W);
            if (f.shift) v.imm = in.imm;
            else foldTruthStep(v);
            r = push(v);
        }
        if (dq) r = zeroHighDwords(r);   // the r32 write's zero extension
        if (d != NO_REG) {
            M[d] = r;
            vec.insert(d);
        }
    }
    if (setsLaneFlags) {
        const LaneFlags k = laneFlagsOf(in.op);
        const uint8_t flagBytes = dq ? 8 : in.size;
        if (k == LaneFlags::Cmp) {
            const VReg a = operand(f.a), b = operand(f.b);
            flags = dq ? LaneFlagState{k, shiftedUp(a), shiftedUp(b), flagBytes} : LaneFlagState{k, a, b, flagBytes};
            if (!dq && (f.b == IntLaneForm::Src::Imm || f.b == IntLaneForm::Src::Const)) {
                flags.bConst = true;
                flags.bImm = f.b == IntLaneForm::Src::Imm ? in.imm : f.k;
            }
            if (auto sx = p.narrowCmpSx.find(inp); sx != p.narrowCmpSx.end()) flags.narrowSx = sx->second;
        } else {
            const VReg nb = in.op == Op::NEG_R ? vectorOf(in.rs1) : NO_REG;
            flags = dq ? LaneFlagState{k, shiftedUp(r), shiftedUp(nb), flagBytes} : LaneFlagState{k, r, nb, flagBytes};
        }
        masks.clear();
    }
    for (const BranchTarget& t : targets) {   // the lanes that go each way
        LaneCond lc;
        if (!laneCondOf(jccToCmovcc(t.taken), flags.kind, lc))
            throw std::logic_error("widenLoop: the plan admitted a branch with no lane mask: " +
                                   renderInstr(in));
        if (t.branch >= 0 && lazyLanes(t.branch)) {   // made where read (sideLanes)
            BranchLanes& l = branchLanes[static_cast<size_t>(t.branch)];
            l.lazy = true;
            l.flags = flags;
            l.mask = lc.mask;
            l.swap = lc.swap;
            l.value = flags.a;
            continue;
        }
        if (lc.swap && (*t.mask = strictAgainstConst(lc.mask)) != NO_REG) continue;
        *t.mask = laneMask(lc.mask);
        if (lc.swap) *t.mask = maskNot(*t.mask);
    }
}

void WidenRun::emitPlain(const Instruction* inp, int chunk) {
    const Instruction& in = *inp;
    const bool fp = in.isFPOp() || (in.rd != NO_REG && fn.typeOf(in.rd).xmm);
    // A merged group's node reads blended leaves even where its scalar inputs are constants.
    const bool groupNode = leafNodes && leafNodes->count(inp);
    if (!groupNode && invariantThroughChain(in, L, defBlk, defIns, fn, 0)) {
        if (in.rd == NO_REG)
            throw std::logic_error("widenLoop: an invariant body instruction defines nothing: " +
                                   renderInstr(in));
        Instruction c = cfgCloneRemap(in, M);
        c.rd = exp.mintLike(in.rd);
        M[in.rd] = c.rd;
        ph.push_back(c);
        return;
    }
    if (!fp) {                                   // lane-0 address arithmetic
        Instruction c = cfgCloneRemap(in, M);
        // A compare defines nothing (the select of two invariant bases reads its flags): given
        // a name, its clone carried a register no one defines into allocation.
        if (in.rd != NO_REG) {
            c.rd = exp.mintLike(in.rd);
            M[in.rd] = c.rd;
        }
        VB->instructions.push_back(c);
        return;
    }
    // A scalar FP compare's mask, and the selects on it. At 512 it is a k register (chooseVectorWidth
    // admitted only blends' and mask logic's reads of it); in an f64 loop with half-width floats
    // (halfF32) it is qword lanes whatever was compared. Either way a bit or a lane for each of the
    // loop's lanes, and a select works at its VALUES' width: a float's in half a vector.
    if (kMasks() || p.halfF32) {
        if (in.op == Op::VCMPSD_RRRI || in.op == Op::VCMPSS_RRRI) {
            M[in.rd] = fpCompareMask(in, static_cast<AvxPred>(in.imm));
            vec.insert(in.rd);
            return;
        }
        // `set` where the mask holds, `unset` elsewhere, as `in`'s lanes.
        auto select = [&](VReg unset, VReg set, VReg mask) {
            if (p.pairF64 && isPairValue(in.rd)) {   // doubles: each half on its eight bits of the lanes' k
                const VReg lo = blendPairHalf(pairOf(unset, 0), pairOf(set, 0), mask, 0);
                setPair(in.rd, lo, blendPairHalf(pairOf(unset, 1), pairOf(set, 1), mask, 1));
                return;
            }
            const bool half = isFloatValue(in.rd, 0);
            M[in.rd] = blendLanes(vectorOfFor(unset, half), vectorOfFor(set, half), mask, half);
            vec.insert(in.rd);
            if (half) halfVec.insert(in.rd);
        };
        if (isFpBlendV(in.op)) {
            select(in.rs1, in.rs2, maskOf(in.rs3));   // rs2 where the mask holds
            return;
        }
        // FP bit logic is mask logic where it combines two masks (else a value's: an abs, a
        // negation, the generic path below), and a select against zero where one operand is a mask.
        const bool m1 = isFpMaskLogic(in.op) && isFpMaskValue(in.rs1, defIns, 0);
        const bool m2 = isFpMaskLogic(in.op) && isFpMaskValue(in.rs2, defIns, 0);
        if (m1 && m2) {
            const VReg a = maskOf(in.rs1), b = maskOf(in.rs2);
            const Instruction k = kMasks() ? Instr::k_rrr(kLogicOf(in.op), exp.mintMask(), a, b)
                                           : vop(packedOf(in.op), exp.mintVector(W), a, b, W);
            VB->instructions.push_back(k);
            M[in.rd] = k.rd;
            vec.insert(in.rd);
            return;
        }
        if (m1 || m2) {
            const int keep = kMaskedZeroSide(in.op, m1, m2);
            if (keep < 0)
                throw std::logic_error("widenLoop: FP mask logic of a mask and a value: " + renderInstr(in));
            const VReg mask = maskOf(m1 ? in.rs1 : in.rs2), value = m1 ? in.rs2 : in.rs1;
            maskedOrZero(in, value, mask, keep != 0);
            return;
        }
    }
    // A select in an f32 loop of double pairs: its values' width and its mask's may differ. Doubles
    // blend a half at a time on that half's qword mask (a float mask's dwords widened); floats on a
    // dword mask (a double mask's qwords' low dwords).
    const bool blend = in.op == Op::VBLENDVPS_RR || in.op == Op::VBLENDVPD_RR;
    if (p.pairF64 && blend) {
        const bool maskPair = isPairValue(in.rs3);
        if (isPairValue(in.rd)) {
            VReg h[2];
            for (int k = 0; k < 2; ++k) {
                const VReg m = maskPair ? pairOf(in.rs3, k) : pairMaskOf(vectorOf(in.rs3), k);
                const Instruction b = Instr::vblendv_rr(Op::VBLENDVPD_RR, exp.mintVector(W), pairOf(in.rs1, k),
                                                        pairOf(in.rs2, k), m, W);
                VB->instructions.push_back(b);
                h[k] = b.rd;
            }
            setPair(in.rd, h[0], h[1]);
            return;
        }
        const VReg m = maskPair ? packQwordHalves(pairOf(in.rs3, 0), pairOf(in.rs3, 1)) : vectorOf(in.rs3);
        const Instruction b = Instr::vblendv_rr(Op::VBLENDVPS_RR, exp.mintVector(W), vectorOf(in.rs1), vectorOf(in.rs2), m, W);
        VB->instructions.push_back(b);
        M[in.rd] = b.rd;
        vec.insert(in.rd);
        return;
    }
    // An f32 loop's double (pairF64) is two vectors of four: its op runs on each.
    if (in.rd != NO_REG && isPairValue(in.rd)) {
        if (isMemLoad(in.op) || isMemStore(in.op))
            throw std::logic_error("widenLoop: a double access in an f32 loop's pairs: " + renderInstr(in));
        if (isFpRegMove(in.op) || in.op == Op::COPY) {
            setPair(in.rd, pairOf(in.rs1, 0), pairOf(in.rs1, 1));
            return;
        }
        VReg h[2];
        for (int k = 0; k < 2; ++k) {
            const Instruction v = packedFpOp(in, exp.mintVector(W), [&](VReg s) { return pairOf(s, k); });
            VB->instructions.push_back(v);
            h[k] = v.rd;
        }
        setPair(in.rd, h[0], h[1]);
        return;
    }
    // An f64 loop's float (halfF32) is four floats in an xmm: its loads, stores and ops are 16
    // bytes, and so is every vector it reads.
    const bool half = p.halfF32 && (in.op == Op::MOVSS_RM || in.op == Op::MOVSS_MR ||
                                    (in.rd != NO_REG && isFloatValue(in.rd, 0)));
    const uint8_t width = half ? HW : W;
    if (in.op == Op::MOVSD_RM || in.op == Op::MOVSS_RM) {
        Instruction c = cfgCloneRemap(in, M);
        c.op = packedMoveOf(in.op);
        c.rd = exp.mintVector(width);
        c.size = width;
        // One access's elements stay in its field; a flat group's vector spans its members'.
        if (!p.flatLoads.count(inp)) c.setFieldTag(fieldTagOfWidth(c.fieldTag(), width));
        flatChunk(inp, c, chunk, in.op == Op::MOVSD_RM ? 8 : 4);
        maskLoadIfInArm(inp, c, p.f64 ? Op::VMASKMOVPD_RM : Op::VMASKMOVPS_RM);
        M[in.rd] = c.rd;
        vec.insert(in.rd);
        if (half) halfVec.insert(in.rd);
        VB->instructions.push_back(c);
        return;
    }
    if (in.op == Op::MOVSD_MR || in.op == Op::MOVSS_MR) {
        Instruction c = cfgCloneRemap(in, M);
        c.op = packedMoveOf(in.op);
        c.rs1 = vectorOfFor(in.rs1, half);
        c.size = width;
        c.setFieldTag(fieldTagOfWidth(c.fieldTag(), width));   // as the load's
        maskIfInArm(inp, c, p.f64 ? Op::VMASKMOVPD_MR : Op::VMASKMOVPS_MR);
        VB->instructions.push_back(c);
        return;
    }
    if (isFpRegMove(in.op) || in.op == Op::COPY) {   // a copy names the same lanes
        M[in.rd] = vectorOfFor(in.rs1, half);
        vec.insert(in.rd);
        if (half) halfVec.insert(in.rd);
        return;
    }
    // (A flat map's mixed operand is in a slot of its own: planFlatMap declined rs1 == rs2.)
    Instruction v = packedFpOp(in, exp.mintVector(width), [&](VReg s) {
        const VReg mixed = s == NO_REG ? NO_REG
                         : s == in.rs1 ? mapOperand(inp, VecPlan::MapSlot::Rs1, chunk)
                         : s == in.rs2 ? mapOperand(inp, VecPlan::MapSlot::Rs2, chunk)
                                       : NO_REG;
        if (mixed != NO_REG) return mixed;
        const bool mask = isFpBlendV(in.op) ? s == in.rs3 : isFpMaskLogic(in.op) && isFpMaskValue(s, defIns, 0);
        return mask ? maskOf(s) : vectorOfFor(s, half);
    });
    v.size = width;
    M[in.rd] = v.rd;
    vec.insert(in.rd);
    if (half) halfVec.insert(in.rd);
    VB->instructions.push_back(v);
}

// Lane `lane` of the vector for scalar `v`, as a scalar of v's class: its 128-bit part (made once
// into `parts`, before the lanes' blocks so it dominates them) and that part's element moved to
// the bottom -- VUNPCKL/HPD of the part with itself for a double, VSHUFPS broadcasting the
// element for a float. A packed op writing a scalar is its low lane, as the reductions' are.
VReg WidenRun::laneOf(VReg v, int lane, const LaneParts& parts, uint8_t elemBytes) {
    const int perPart = kXmmBytes / elemBytes;
    const int h = lane / perPart;
    const int k = lane % perPart;
    if (h >= 4 || parts.xmm[h] == NO_REG)
        throw std::logic_error("widenLoop: a lane's 128-bit part not made before its lanes");
    const VReg part = parts.xmm[h];
    const VReg s = exp.mintLike(v);
    if (elemBytes == 8) {
        VB->instructions.push_back(vop(k == 0 ? Op::VUNPCKLPD_RR : Op::VUNPCKHPD_RR, s, part, part, kXmmBytes));
    } else {
        Instruction sh = vop(Op::VSHUFPS_RRRI, s, part, part, kXmmBytes);
        sh.imm = k * 0x55;
        VB->instructions.push_back(sh);
    }
    return s;
}

// A LEA computing lane data (x * 3 is `lea [x + x*2]`): base + (index << log2 scale) + disp at
// `lane`-byte lanes -- an integer loop's, a bit lane's, or 4 for a 32-bit LEA on qword lanes
// (whose caller clears the high dwords: dwordOnQword).
VReg WidenRun::laneLea(const Instruction& in, uint8_t lane) {
    const Op add = packedIntOf(Op::ADD_RR, lane);
    auto sum = [&](VReg x, VReg y) {
        if (x == NO_REG) return y;
        const Instruction v = vop(add, exp.mintVector(W), x, y, W);
        VB->instructions.push_back(v);
        return v.rd;
    };
    const RegAddr ra = std::get<RegAddr>(memOperand(in));   // the plan admitted a RegAddr
    VReg r = ra.base != NO_REG ? vectorOf(ra.base) : NO_REG;
    if (ra.index != NO_REG) {
        VReg t = vectorOf(ra.index);
        const int sh = ra.scale == 8 ? 3 : ra.scale == 4 ? 2 : ra.scale == 2 ? 1 : 0;
        if (sh != 0) {
            Instruction s = vop(packedShiftImmOf(Op::SHL_RI, lane), exp.mintVector(W), t, NO_REG, W);
            s.imm = sh;
            VB->instructions.push_back(s);
            t = s.rd;
        }
        r = sum(r, t);
    }
    if (ra.disp != 0) r = sum(r, vectorOfImm(ra.disp));
    return r == NO_REG ? vectorOfImm(0) : r;
}

// x >> c (arithmetic) on qword lanes, 1 <= c <= 63: VPSRAQ at v4 (ymm or zmm); AVX2 has none, so
// there the logical shift, and the sign mask (VPCMPGTQ against zero) shifted into the top c bits.
VReg WidenRun::sraQwords(VReg x, int64_t c) {
    if (targetIsa().level >= 4) {
        Instruction s = vop(Op::VPSRAQ_RRI, exp.mintVector(W), x, NO_REG, W);
        s.imm = c;
        VB->instructions.push_back(s);
        CFG_DEBUG_PRINT("LoopVec", "  %s: qword >> %lld arithmetic: VPSRAQ\n", fn.name.c_str(), static_cast<long long>(c));
        return s.rd;
    }
    CFG_DEBUG_PRINT("LoopVec", "  %s: qword >> %lld arithmetic: VPSRLQ with a VPCMPGTQ sign mask (no VPSRAQ below v4)\n",
                    fn.name.c_str(), static_cast<long long>(c));
    Instruction lo = vop(Op::VPSRLQ_RRI, exp.mintVector(W), x, NO_REG, W);
    lo.imm = c;
    VB->instructions.push_back(lo);
    const Instruction neg = vop(Op::VPCMPGTQ_RR, exp.mintVector(W), vectorOfImm(0), x, W);
    VB->instructions.push_back(neg);
    Instruction top = vop(Op::VPSLLQ_RRI, exp.mintVector(W), neg.rd, NO_REG, W);
    top.imm = 64 - c;
    VB->instructions.push_back(top);
    const Instruction r = vop(Op::VPOR_RR, exp.mintVector(W), lo.rd, top.rd, W);
    VB->instructions.push_back(r);
    return r.rd;
}

// `double(x)` of qword lanes `x`, rounded as cvtsi2sd rounds (compiler-rt's __floatundidf,
// LLVM's expandUINT_TO_FP): each lane's low dword in the mantissa of 2^52, its high dword in
// that of 2^84; the second less 2^84 + 2^52 is exact, so the final add is the one rounding. A
// signed lane is the unsigned one of x + 2^63 (its sign bit flipped), less 2^63 more.
// `highZeros` (knownHighZeros): from 1 a lane is non-negative, so unsigned; from 12 it is under
// 2^52 and the low step alone is exact (x in 2^52's mantissa, less 2^52).
VReg WidenRun::emitI64ToF64(VReg x, int highZeros) {
    auto push = [&](const Instruction& i) {
        VB->instructions.push_back(i);
        return i.rd;
    };
    auto op = [&](Op o, VReg a, VReg b) { return push(vop(o, exp.mintVector(W), a, b, W)); };
    auto bits = [](double d) { return std::bit_cast<int64_t>(d); };
    const VReg two52 = vectorOfImm(bits(0x1p52));
    if (highZeros >= 12) return op(Op::VSUBPD_RR, op(Op::VPOR_RR, x, two52), two52);
    const bool sign = highZeros == 0;
    if (sign) x = op(Op::VPXOR_RR, x, vectorOfImm(INT64_MIN));
    const VReg lo = op(Op::VPOR_RR, op(Op::VPAND_RR, x, vectorOfImm(0xFFFFFFFF)), two52);
    Instruction sh = vop(Op::VPSRLQ_RRI, exp.mintVector(W), x, NO_REG, W);
    sh.imm = kDwordBits;
    const VReg hi = op(Op::VPOR_RR, push(sh), vectorOfImm(bits(0x1p84)));
    const double bias = 0x1p84 + 0x1p52 + (sign ? 0x1p63 : 0.0);
    return op(Op::VADDPD_RR, op(Op::VSUBPD_RR, hi, vectorOfImm(bits(bias))), lo);
}

// `v`'s qword lanes with their high dwords zero (VPBLENDD from zero): an r32 write's zero
// extension in an f64 loop's bit lanes (dwordOnQword).
VReg WidenRun::zeroHighDwords(VReg v) {
    if (kMasks()) {   // VPBLENDD has no EVEX form: an AND with each qword's low dword's bits
        const Instruction a = vop(Op::VPAND_RR, exp.mintVector(W), v, vectorOfImm(0xFFFFFFFF), W);
        VB->instructions.push_back(a);
        CFG_DEBUG_PRINT("LoopVec", "  %s: v%u's high dwords cleared by VPANDQ (no EVEX VPBLENDD)\n", fn.name.c_str(),
                        static_cast<unsigned>(v.num()));
        return a.rd;
    }
    Instruction z = vop(Op::VPBLENDD_RRRI, exp.mintVector(W), v, vectorOfImm(0), W);
    z.imm = 0xAA;
    VB->instructions.push_back(z);
    return z.rd;
}

// The 128-bit parts of vector `v`, laneOf's sources: VEXTRACTF128 of a ymm, or of each 256-bit
// half (VEXTRACTF64X4) of a zmm.
WidenRun::LaneParts WidenRun::partsOf(VReg v) {
    LaneParts parts;
    if (W == kYmmBytes) {   // a ymm's halves are its 128-bit parts
        parts.xmm[0] = halfOf(v, 0, VB->instructions);
        parts.xmm[1] = halfOf(v, 1, VB->instructions);
        return parts;
    }
    for (int h = 0; h < 2; ++h) {
        Instruction y = vop(Op::VEXTRACTF64X4_RRI, exp.mintVector(kYmmBytes), v, NO_REG, W);
        y.imm = h;
        VB->instructions.push_back(y);
        for (int q = 0; q < 2; ++q) {
            Instruction x = vop(Op::VEXTRACTF128_RRI, exp.mintVector(kXmmBytes), y.rd, NO_REG, kYmmBytes);
            x.imm = q;
            VB->instructions.push_back(x);
            parts.xmm[2 * h + q] = x.rd;
        }
    }
    return parts;
}

// The 128 bits of lanes `l[0 .. 16 / elemBytes)`, each its element at the bottom of an xmm: pairs
// by VUNPCKLPD (VUNPCKLPS then VUNPCKLPD for floats).
VReg WidenRun::packXmm(const VReg* l, uint8_t elemBytes) {
    auto pairUp = [&](Op op, VReg a, VReg b) {
        const Instruction u = vop(op, exp.mintVector(kXmmBytes), a, b, kXmmBytes);
        VB->instructions.push_back(u);
        return u.rd;
    };
    if (elemBytes == 8) return pairUp(Op::VUNPCKLPD_RR, l[0], l[1]);
    return pairUp(Op::VUNPCKLPD_RR, pairUp(Op::VUNPCKLPS_RR, l[0], l[1]), pairUp(Op::VUNPCKLPS_RR, l[2], l[3]));
}

// The `width`-byte vector of its 128-bit parts (packXmm's), lowest first: one xmm as it is, each
// ymm's upper part by VINSERTF128, and a zmm's upper ymm by VINSERTF64X4.
VReg WidenRun::packParts(const std::vector<VReg>& xmms, uint8_t width) {
    if (xmms.size() * kXmmBytes != width)
        throw std::logic_error("widenLoop: " + std::to_string(xmms.size()) + " 128-bit parts for a vector of " +
                               std::to_string(width) + " bytes");
    if (width == kXmmBytes) return xmms[0];
    VReg ymm[2] = {NO_REG, NO_REG};
    for (size_t h = 0; 2 * h < xmms.size(); ++h) {
        // The low ymm is the vector's own register at 512 (its upper half replaced below).
        Instruction ins = vop(Op::VINSERTF128_RRRI, exp.mintVector(h == 0 ? width : kYmmBytes), xmms[2 * h],
                              xmms[2 * h + 1], kYmmBytes);
        ins.imm = 1;
        VB->instructions.push_back(ins);
        ymm[h] = ins.rd;
    }
    if (width == kYmmBytes) return ymm[0];
    Instruction ins = vop(Op::VINSERTF64X4_RRRI, exp.mintVector(width), ymm[0], ymm[1], width);
    ins.imm = 1;
    VB->instructions.push_back(ins);
    return ins.rd;
}

// Scalars, one a lane, packed into one vector as wide as they are together (packXmm, then
// packParts): the vector's width, or half of it for an f64 loop's floats.
VReg WidenRun::packLanes(const std::vector<VReg>& lanes, uint8_t elemBytes) {
    const size_t perXmm = kXmmBytes / elemBytes;
    std::vector<VReg> xmms;
    for (size_t g = 0; g * perXmm < lanes.size(); ++g) xmms.push_back(packXmm(&lanes[g * perXmm], elemBytes));
    return packParts(xmms, static_cast<uint8_t>(lanes.size() * elemBytes));
}

// Conversion `in` (laneCvtOf `lc`) on its source's lanes: the vector of its result.
VReg WidenRun::emitLaneConvert(const Instruction& in, const LaneCvt& lc) {
    const VReg src = vectorOf(in.rs1);
    auto push = [&](const Instruction& i) {
        VB->instructions.push_back(i);
        return i.rd;
    };
    switch (lc.kind) {
        case LaneCvtKind::Packed:
            return push(vop(lc.op, exp.mintVector(W), src, NO_REG, W));
        case LaneCvtKind::F64ToI32: {   // four int32s in an xmm (size: the source's 32), zero-extended
            const VReg d4 = push(vop(Op::VCVTTPD2DQ_RR, exp.mintVector(HW), src, NO_REG, W));
            return push(vop(Op::VPMOVZXDQ_RR, exp.mintVector(W), d4, NO_REG, W));
        }
        case LaneCvtKind::I32ToF64: {   // each qword lane's low dword, packed into the low 128 bits
            const VReg packed = push(vop(Op::VPERMD_RR, exp.mintVector(W), laneOffsetsOf(2, 4), src, W));
            return push(vop(Op::VCVTDQ2PD_RR, exp.mintVector(W), packed, NO_REG, W));
        }
        case LaneCvtKind::I64ToF64:
            return emitI64ToF64(src, knownHighZeros(in.rs1, defIns, 0));
        case LaneCvtKind::I64ToF32: {   // four floats in an xmm (halfF32)
            // Under 2^53 the double is exact, so narrowing it is the one rounding cvtsi2ss makes;
            // above, that would round twice, and each lane converts alone.
            if (const int z = knownHighZeros(in.rs1, defIns, 0); z >= 11)
                return push(vop(Op::VCVTPD2PS_RR, exp.mintVector(HW), emitI64ToF64(src, z), NO_REG, W));
            const LaneParts parts = partsOf(src);
            std::vector<VReg> lanes;
            for (int l = 0; l < p.vf; ++l) {
                const VReg x = laneOf(in.rd, l, parts, 8);
                const VReg g = exp.mintLike(in.rs1);
                VB->instructions.push_back(Instr::movq_rx(g, x));
                const VReg f = exp.mintLike(in.rd);
                VB->instructions.push_back(Instr::cvtsi2ss(f, g));
                lanes.push_back(f);
            }
            return packLanes(lanes, 4);   // the half-width floats: an xmm at 256, a ymm at 512
        }
        case LaneCvtKind::PerLane: {   // a double lane, its integer, back into an xmm's low qword
            if (!lc.toGpr) throw std::logic_error("widenLoop: a per-lane conversion into FP lanes: " + renderInstr(in));
            const LaneParts parts = partsOf(src);
            std::vector<VReg> lanes;
            for (int l = 0; l < p.vf; ++l) {
                const VReg x = laneOf(in.rs1, l, parts, 8);
                const VReg g = exp.mintLike(in.rd);
                VB->instructions.push_back(Instr::cvttsd2si(g, x));
                const VReg back = exp.mintLike(in.rs1);
                VB->instructions.push_back(Instr::lift_xr(back, g, 8));
                lanes.push_back(back);
            }
            return packLanes(lanes, 8);
        }
        case LaneCvtKind::None:
            break;
    }
    throw std::logic_error("widenLoop: a conversion with no lane form: " + renderInstr(in));
}

// A call made one lane at a time (VecPlan::laneCalls), inside its arm, which only a vector with a
// lane taking the arm enters. The arm's lane mask moved to a GPR (maskBits: VPMOVMSKB, a lane its
// element's bytes, or KMOVQ, a lane a bit); per lane, a test of its bit, a block calling on the
// lane's arguments (laneOf, off the 128-bit parts), and a join whose phi has the result there and
// zero where the lane did not call (the arm's merge blends that lane away). The results packed
// a 128-bit group at a time as each completes (packXmm), then into the vector (packParts). All of
// it behind one test of the mask, so a
// vector no lane of which calls -- the usual case of the rare path a lane call is -- branches past
// the extractions and the eight tests with a zero result: where its block is no region a branch
// skips (one entered from two edges, `a || b`), nothing else would.
void WidenRun::emitLaneCall(const Instruction* inp) {
    const Instruction& in = *inp;
    const uint8_t elemBytes = static_cast<uint8_t>(eb);
    const VReg mask = maskOfBlock(inp);
    if (mask == NO_REG) throw std::logic_error("widenLoop: a lane call in a block every lane runs: " + renderInstr(in));
    // A bit a byte (VPMOVMSKB), or at 512 a bit a lane (the k mask's): lane l's is bit l * step.
    const VReg bits = maskBits(VB->instructions, mask);
    const int bitStep = kMasks() ? 1 : eb;
    const uint8_t bitsSize = kMasks() ? 8 : 4;
    CFG_DEBUG_PRINT("LoopVec", "  %s: lane call %s, %d lanes: mask bits by %s (a bit every %d), each argument in %u "
                    "128-bit parts, the results packed a group of %u lanes as it joins\n",
                    fn.name.c_str(), renderInstr(in).c_str(), p.vf, kMasks() ? "KMOVQ" : "VPMOVMSKB", bitStep,
                    static_cast<unsigned>(W / kXmmBytes), static_cast<unsigned>(kXmmBytes / elemBytes));
    BasicBlock* T0 = VB;
    BasicBlock* S = cfgMakeBlock(cfg, "vec.lane.any").ir;
    BasicBlock* D = cfgMakeBlock(cfg, "vec.lane.done").ir;
    const VReg none = exp.mintVector(W);
    T0->instructions.push_back(Instr::vxorps_zero(none));
    Instruction any{Op::TEST_RR};
    any.rs1 = bits;
    any.rs2 = bits;
    any.size = bitsSize;
    T0->instructions.push_back(any);
    T0->instructions.push_back(Instr::je(D));
    T0->instructions.push_back(Instr::jmp(S));
    VB = S;
    std::vector<LaneParts> argParts;
    for (size_t k = 0; k < in.callArgs.size(); ++k) argParts.push_back(partsOf(vectorOf(in.callArgs[k])));
    const VReg zeroBits = exp.mint();
    const VReg zero = exp.mintLike(in.callResult());
    VB->instructions.push_back(Instr::mov_ri(zeroBits, 0));
    VB->instructions.push_back(Instr::lift_xr(zero, zeroBits, elemBytes));
    std::vector<VReg> results;
    std::vector<VReg> xmms;
    for (int l = 0; l < p.vf; ++l) {
        BasicBlock* T = VB;
        BasicBlock* C = cfgMakeBlock(cfg, "vec.lane.call").ir;
        BasicBlock* N = cfgMakeBlock(cfg, "vec.lane.join").ir;
        Instruction t{Op::TEST_RI};
        t.rs1 = bits;
        t.imm = int64_t(1) << (l * bitStep);
        t.size = bitsSize;
        T->instructions.push_back(t);
        T->instructions.push_back(Instr::je(N));
        T->instructions.push_back(Instr::jmp(C));
        VB = C;
        Instruction call = in;
        for (size_t k = 0; k < in.callArgs.size(); ++k)
            call.callArgs[k] = laneOf(in.callArgs[k], l, argParts[k], elemBytes);
        const VReg r = exp.mintLike(in.callResult());
        call.setCallResult(r);
        C->instructions.push_back(call);
        C->instructions.push_back(Instr::jmp(N));
        Instruction phi = Instr::phi(exp.mintLike(in.callResult()), {});
        phi.size = elemBytes;
        addPhiFixup(fixups, N, static_cast<int>(N->instructions.size()), "loopvec-lane-call", {{C, r}, {T, zero}});
        N->instructions.push_back(phi);
        results.push_back(phi.rd);
        VB = N;
        // A 128-bit group packed as its last lane joins: its scalars, held below 16 (D7), die
        // here rather than all of them living across the calls still to come.
        if ((results.size() * elemBytes) % kXmmBytes == 0)
            xmms.push_back(packXmm(&results[results.size() - kXmmBytes / elemBytes], elemBytes));
    }
    const VReg packed = packParts(xmms, W);
    VB->instructions.push_back(Instr::jmp(D));
    Instruction phi = Instr::phi(exp.mintVector(W), {});
    phi.size = W;
    addPhiFixup(fixups, D, static_cast<int>(D->instructions.size()), "loopvec-lane-any", {{VB, packed}, {T0, none}});
    D->instructions.push_back(phi);
    VB = D;
    M[in.callResult()] = phi.rd;
    vec.insert(in.callResult());
}

void WidenRun::finishBody() {
    if (p.flatU) {
        M[p.reductions.front().next] = flatAcc;
        vec.insert(p.reductions.front().next);
    }
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        addPhiFixup(fixups, VH, static_cast<int>(1 + ri), "loopvec-reduction",
                    {{VP, identity[ri]}, {VT, M.at(p.reductions[ri].next)}});
        if (vaccHiIdx[ri] >= 0)
            addPhiFixup(fixups, VH, vaccHiIdx[ri], "loopvec-reduction-hi", {{VP, identity[ri]}, {VT, hiNext[ri]}});
    }
    // The inductions' next vector iteration, in the block that steps the IV (VT, or VL).
    BasicBlock* stepBlock = e4 ? VL : VT;
    for (size_t k = 0; k < p.inductions.size(); ++k) {
        const VReg next = exp.mintLike(p.inductions[k].phi->rd);
        stepBlock->instructions.push_back(Instr::add_ri(next, vind[k], indStep[k]));
        addPhiFixup(fixups, VH, static_cast<int>(1 + p.reductions.size() + k), "loopvec-induction",
                    {{VP, indStart[k]}, {stepBlock, next}});
        indNext.push_back(next);
    }
    if (ivLanesVec != NO_REG) {
        const Instruction next = vop(laneBytes == 8 ? Op::VPADDQ_RR : Op::VPADDD_RR, exp.mintVector(W), ivLanesVec,
                                     vectorOfImm(p.vf * iv.step), W);
        stepBlock->instructions.push_back(next);
        addPhiFixup(fixups, VH, ivLanesIdx, "loopvec-iv-lanes", {{VP, ivLanesStart}, {stepBlock, next.rd}});
    }
    // The other moved values' counters, their phis after VH's own (whose fixups are by index).
    size_t phis = 0;
    while (phis < VH->instructions.size() && VH->instructions[phis].op == OpRegistry::PHI) ++phis;
    for (const MovedCounter& c : movedCounters) {
        Instruction phi = Instr::phi(c.phi, {});
        phi.size = W;
        VH->instructions.insert(VH->instructions.begin() + static_cast<std::ptrdiff_t>(phis), phi);
        const Instruction next = vop(c.bytes == 8 ? Op::VPADDQ_RR : Op::VPADDD_RR, exp.mintVector(W), c.phi, c.delta, W);
        stepBlock->instructions.push_back(next);
        addPhiFixup(fixups, VH, static_cast<int>(phis++), "loopvec-moved-lanes", {{VP, c.first}, {stepBlock, next.rd}});
    }
}

// The plan's shape takes a masked tail: loop-vectorize-masked-tail, a zmm loop (P3's 512-bit
// shapes, every op with an EVEX form), ascending by one, one-block body, no carried value but
// the IV and sums whose lanes are a vector's (no in-order sum, FP min / max -- its zero fallback
// resumes the scalar loop -- or two-accumulator widening).
bool WidenRun::tailEligible() const {
    static const bool on = kLoopVecMaskedTail.asBool();
    if (!on || W != kMaxVecBytes) return false;
    if (p.descending || iv.step != 1 || e4 || sentinel || p.grouped || !p.laneCalls.empty()) return false;
    if (!p.inductions.empty() || !p.ivLanes.empty()) return false;
    // An interleave group's vectors hold two elements an iteration (lanes of two vectors, split
    // by permutes), a flat sum's or flat map's chunks a group's members (a lane an element, mapG
    // or flatU of them an iteration): a lane mask by iteration describes none of them.
    if (!p.interleaves.empty() || p.flatU != 0 || p.mapG != 0) return false;
    // An f32 loop's double pairs: two vectors an iteration's doubles, each half its own eight
    // bits of the mask (pairMaskOf); the tail's one lane mask by iteration is not split for them.
    if (p.pairF64) return false;
    for (const PlanReduction& r : p.reductions)
        if ((r.ordered && !r.counted()) || r.fpMinMax || r.widenExt) return false;
    return p.filter() == nullptr;
}

// A map of several parts with no masked tail. choosePartCount gave parts only to a straight-line
// body carrying nothing but the IV; the rest is what the masked tail asks for the same reasons.
bool WidenRun::fullTailEligible() const {
    static const bool on = kLoopVecFullTail.asBool();
    if (!on || p.parts <= 1) return false;
    if (p.descending || iv.step != 1 || e4 || sentinel || p.grouped || !p.laneCalls.empty()) return false;
    if (!p.inductions.empty() || !p.ivLanes.empty() || !p.reductions.empty()) return false;
    if (!p.interleaves.empty() || p.flatU != 0 || p.mapG != 0 || p.pairF64) return false;
    return true;
}

// The one-part body (VB past its phis, before the parts are interleaved) for the tail, and the
// emitted shape it needs: every memory access a whole-vector move (VMOVUPD / VMOVUPS / VMOVDQU,
// which mask by lane), each sum's update one maskable op reading its accumulator. Anything else
// gives the tail up (maskedTail false: VP's zero-trip test then enters the scalar loop).
// At 512 an integer add of a select between a zero and y (`acc + (c ? y : 0)`, VPBLENDM then
// VPADD) is one merge-masked add, `acc{k} + y`: the lanes the mask leaves keep acc, as adding the
// zero would. Integer lanes only: for floats, acc + 0.0 makes a -0.0 sum +0.0, which merging does
// not. Where the select is read by nothing else: in the body, a join's phi, or as a sum leaving it.
void WidenRun::foldMaskedAdds() {
    if (!kMasks() || !p.intLanes) return;
    const auto zero = constSplat.find(0);
    if (zero == constSplat.end()) return;
    VRegMap<size_t> reads;
    for (const BasicBlock* b : bodyOrder)
        for (const Instruction& in : b->instructions)
            for (const VReg u : {in.rs1, in.rs2, in.rs3, in.mask})
                if (u != NO_REG) ++reads[u];
    for (const PhiFixup& f : fixups)
        for (const auto& e : f.edges) ++reads[e.second];
    // What the blocks after the body read of it: each sum's value leaving it (emitMiddlePhis).
    VRegSet mapped;
    for (const PlanReduction& r : p.reductions)
        if (M.count(r.next)) mapped.insert(M.at(r.next));
    for (BasicBlock* b : bodyOrder) {
        InstrVec& ins = b->instructions;
        VRegMap<size_t> blendAt;   // a zero-or-y select's index in this block
        std::vector<size_t> dead;
        for (size_t i = 0; i < ins.size(); ++i) {
            Instruction& in = ins[i];
            const bool blend = (in.op == Op::VPBLENDMD_RR || in.op == Op::VPBLENDMQ_RR) && in.rs1 == zero->second;
            if (blend) {
                blendAt[in.rd] = i;
                continue;
            }
            if ((in.op != Op::VPADDD_RR && in.op != Op::VPADDQ_RR) || in.mask != NO_REG) continue;
            for (const bool second : {true, false}) {
                const VReg t = second ? in.rs2 : in.rs1;
                const auto at = blendAt.find(t);
                if (at == blendAt.end() || reads[t] != 1 || mapped.count(t)) continue;
                const Instruction& sel = ins[at->second];
                if ((sel.op == Op::VPBLENDMQ_RR) != (in.op == Op::VPADDQ_RR)) continue;
                CFG_DEBUG_PRINT("LoopVec", "  %s + %s: one merge-masked add\n", renderInstr(sel).c_str(),
                                renderInstr(in).c_str());
                const VReg acc = second ? in.rs1 : in.rs2;
                in.rs1 = acc;
                in.rs2 = sel.rs2;
                in.mask = sel.mask;
                dead.push_back(at->second);
                blendAt.erase(at);
                break;
            }
        }
        std::sort(dead.begin(), dead.end());
        for (auto it = dead.rbegin(); it != dead.rend(); ++it) {
            if (ins[*it].op == OpRegistry::PHI) throw std::logic_error("widenLoop: a folded select is a phi");
            ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(*it));
        }
    }
}

void WidenRun::snapshotTail() {
    if (!tailPlanned) return;
    if (fullTailPlanned) {
        // One block (a map's parts: choosePartCount), its IV phi first and only.
        const InstrVec& body = VH->instructions;
        if (VT != VH || body.empty() || body[0].op != OpRegistry::PHI || !p.reductions.empty())
            throw std::logic_error("widenLoop: a full tail's map is not one block opening with its IV phi");
        for (size_t i = 1; i < body.size(); ++i)
            if (body[i].op == OpRegistry::PHI) throw std::logic_error("widenLoop: a full tail's map has a second phi");
        tailBlocks.assign(1, InstrVec(body.begin() + 1, body.end()));
        fullTail = true;
        tend = exp.mintLike(iv.ivPhiResult);
        TX = cfgMakeBlock(cfg, "vec.exit").ir;
        TC = cfgMakeBlock(cfg, "vec.tail.check").ir;
        for (int j = 0; j + 1 < p.parts; ++j) TBs.push_back(cfgMakeBlock(cfg, "vec.tail").ir);
        if (halfTailFits()) {
            THC = cfgMakeBlock(cfg, "vec.half.check").ir;
            TH = cfgMakeBlock(cfg, "vec.half").ir;
        }
        CFG_DEBUG_PRINT("LoopVec", "  %s: a full-vector tail of %zu instruction(s), up to %d vector(s)%s\n",
                        blockId(iv.header).c_str(), tailBlocks[0].size(), p.parts - 1,
                        TH ? " and a half one" : "");
        return;
    }
    const InstrVec& b = VH->instructions;
    const size_t nPhi = 1 + p.reductions.size();
    auto giveUp = [&](const std::string& why) {
        CFG_DEBUG_PRINT("LoopVec", "  %s: no masked tail: %s\n", blockId(iv.header).c_str(), why.c_str());
        tailBlocks.clear();
    };
    if (b.size() < nPhi) return giveUp("the body's phis are not the IV's and the sums'");
    for (size_t i = 0; i < b.size(); ++i)
        if ((b[i].op == OpRegistry::PHI) != (i < nPhi))
            return giveUp("the body's phis are not the IV's and the sums'");
    if (bodyOrder.empty() || bodyOrder.front() != VH || bodyOrder.back() != VT)
        throw std::logic_error("widenLoop: the body's blocks were not recorded from VH to VT");
    tailBlocks.assign(1, InstrVec(b.begin() + static_cast<std::ptrdiff_t>(nPhi), b.end()));
    for (size_t k = 1; k < bodyOrder.size(); ++k) tailBlocks.push_back(bodyOrder[k]->instructions);
    for (const InstrVec& blk : tailBlocks)
        for (const Instruction& in : blk) {
            if (!accessesMemory(in.op) && !isAggregateMemOp(in.op)) continue;
            const bool move = in.op == Op::VMOVUPD_RM || in.op == Op::VMOVUPS_RM || in.op == Op::VMOVDQU_RM ||
                              in.op == Op::VMOVUPD_MR || in.op == Op::VMOVUPS_MR || in.op == Op::VMOVDQU_MR ||
                              in.op == Op::VMOVDQU8_RM || in.op == Op::VMOVDQU8_MR;
            if (!move || in.size != W) return giveUp("a memory access that is no whole-vector move: " + renderInstr(in));
        }
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        const VReg acc = b[1 + ri].rd;
        const VReg next = M.at(p.reductions[ri].next);
        std::pair<size_t, size_t> at{tailBlocks.size(), 0};
        if (p.reductions[ri].counted()) {   // a scalar add: its lanes are left out of its bits (countBits)
            tailAccPhi.push_back(acc);
            tailUpdate.push_back(at);
            tailSwap.push_back(false);
            continue;
        }
        for (size_t bi = 0; bi < tailBlocks.size(); ++bi)
            for (size_t j = 0; j < tailBlocks[bi].size(); ++j)
                if (InstrAccess::getDef(tailBlocks[bi][j]) == next) at = {bi, j};
        if (at.first == tailBlocks.size()) return giveUp("a sum's update is not in the body");
        const Instruction& u = tailBlocks[at.first][at.second];
        // A sum an arm updates leaves its join as a phi of the two paths: no masked op to merge.
        if (u.op == OpRegistry::PHI) return giveUp("a sum's update is the merge of an arm: " + renderInstr(u));
        if (maskLaneBytes(u.op) != eb) return giveUp("a sum's update has no lane mask of its width: " + renderInstr(u));
        const bool fma = u.op == Op::FMA_PD_RRR || u.op == Op::FMA_PS_RRR;
        const bool commutes = !fma && u.op != Op::VSUBPD_RR && u.op != Op::VSUBPS_RR &&
                              u.op != Op::VPSUBQ_RR && u.op != Op::VPSUBD_RR;
        // Merge masking keeps rs1's lanes, so the sum must be rs1 (an FMA's addend), and read once.
        const int reads = (u.rs1 == acc) + (u.rs2 == acc) + (fma && u.rs3 == acc);
        if (reads != 1) return giveUp("a sum's update does not read it exactly once: " + renderInstr(u));
        bool swap = false;
        if (u.rs1 != acc) {
            if (!(commutes && u.rs2 == acc)) return giveUp("a sum's update does not read it first: " + renderInstr(u));
            swap = true;
        }
        tailAccPhi.push_back(acc);
        tailUpdate.push_back(at);
        tailSwap.push_back(swap);
    }
    maskedTail = true;
    tend = exp.mintLike(iv.ivPhiResult);
    TX = cfgMakeBlock(cfg, "vec.exit").ir;
    TC = cfgMakeBlock(cfg, "vec.tail.check").ir;
    for (int j = 0; j < p.parts; ++j) TBs.push_back(cfgMakeBlock(cfg, "vec.tail").ir);
    size_t n = 0;
    for (const InstrVec& blk : tailBlocks) n += blk.size();
    CFG_DEBUG_PRINT("LoopVec", "  %s: a masked tail of %zu instruction(s) in %zu block(s)\n",
                    blockId(iv.header).c_str(), n, tailBlocks.size());
}

// TC: tiv = phi(VP: init, VB: vnext), each sum's phi likewise; tiv < tend -> TBs[0], else VM.
// TBs[j]: one masked vector iteration at tiv + j*VF, the lanes [tiv + j*VF, tend) of its VF;
// then, while elements are left, the next.
void WidenRun::emitTail() {
    if (fullTail) return emitFullTail();
    if (!maskedTail) return;
    // TX: VB's sums as they leave it, then TC. Not the IV: leaving VB it is `vend` (VP's), and
    // the unroller interleaving VB takes no exit phi of a value it does not carry.
    InstrVec& tx = TX->instructions;
    std::vector<VReg> txAcc;
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        const Instruction phi = carriedPhi(p.reductions[ri]);
        tx.push_back(phi);
        txAcc.push_back(phi.rd);
        addPhiFixup(fixups, TX, static_cast<int>(ri), "loopvec-tail-exit-sum",
                    {{VB, M.at(p.reductions[ri].next)}});
    }
    tx.push_back(Instr::jmp(TC));

    InstrVec& tc = TC->instructions;
    const VReg tcIv = tailCheckIv();
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        const Instruction phi = carriedPhi(p.reductions[ri]);
        tc.push_back(phi);
        tcAcc.push_back(phi.rd);
        addPhiFixup(fixups, TC, static_cast<int>(1 + ri), "loopvec-tail-sum",
                    {{VP, identity[ri]}, {TX, txAcc[ri]}});
    }
    tc.push_back(withSize(Instr::cmp_rr(tcIv, tend), p.latchCmp->size));
    tc.push_back(iv.cmpSigned ? Instr::jl(TBs[0]) : Instr::jb(TBs[0]));
    tc.push_back(Instr::jmp(VM));

    // Each masked iteration reads the sums the one before it left (TC's, into the first).
    VReg base = tcIv;
    std::vector<VReg> acc = tcAcc;
    const VReg ones = exp.mint();
    // Every value the body defines, to catch a clone reading the vector loop's own (a use cloned
    // before its def): the order of bodyOrder makes that impossible, and this says so if not.
    VRegSet bodyDefs;
    for (const InstrVec& blk : tailBlocks)
        for (const Instruction& in : blk)
            if (const VReg d = InstrAccess::getDef(in); d != NO_REG) bodyDefs.insert(d);
    for (size_t j = 0; j < TBs.size(); ++j) {
        // Masked iteration j: a copy of each body block, TBs[j] VH's; branches between them
        // retargeted, the joins' phis given their edges from the copies.
        FlatMap<const BasicBlock*, BasicBlock*> bm;
        bm[VH] = TBs[j];
        for (size_t bi = 1; bi < bodyOrder.size(); ++bi) bm[bodyOrder[bi]] = cfgMakeBlock(cfg, "vec.tail.arm").ir;
        InstrVec& tb = TBs[j]->instructions;
        if (j == 0) tb.push_back(Instr::mov_ri(ones, -1));
        VRegMap<VReg> R;
        R[viv] = base;
        for (size_t ri = 0; ri < p.reductions.size(); ++ri) R[tailAccPhi[ri]] = acc[ri];
        // The lanes left: bzhi(-1, tend - base). Past 63 the index leaves -1 whole (BZHI reads
        // its low byte; a remainder is under VF * parts <= 128): every lane on.
        const VReg left = exp.mint(), bits = exp.mint(), k = exp.mintMask();
        tb.push_back(withSize(Instr::sub_rr(left, tend, base), ivSize));
        tb.push_back(Instr::bzhi_rr(bits, ones, left));
        tb.push_back(Instr::kmovq_kr(k, bits));
        auto readsBodyValue = [&](VReg v) { return v != NO_REG && bodyDefs.count(v) && !R.count(v); };
        // Each copied instruction's index in its block's copy (a phi's fixup is by index).
        std::vector<std::vector<int>> copyIndex(tailBlocks.size());
        for (size_t bi = 0; bi < tailBlocks.size(); ++bi) {
            InstrVec& out = bm.at(bodyOrder[bi])->instructions;
            for (size_t i = 0; i < tailBlocks[bi].size(); ++i) {
                const Instruction& in = tailBlocks[bi][i];
                for (const VReg u : {in.rs1, in.rs2, in.rs3, in.mask})
                    if (readsBodyValue(u))
                        throw std::logic_error("widenLoop: the masked tail copies a read before its def: " +
                                               renderInstr(in));
                Instruction c = cloneForPart(in, R);
                if (c.targetBlock())
                    if (auto t = bm.find(c.targetBlock()); t != bm.end()) c.setTargetBlock(t->second);
                // A lane past `tend` reads (or faults) nothing, writes nothing, and keeps its sum:
                // the tail's k, ANDed with an arm's where the instruction has one.
                auto underTail = [&](Instruction& x) {
                    if (x.mask == NO_REG) return k;
                    const Instruction both = Instr::k_rrr(Op::KANDQ_KKK, exp.mintMask(), x.mask, k);
                    out.push_back(both);
                    return both.rd;
                };
                const auto upd = std::find(tailUpdate.begin(), tailUpdate.end(), std::make_pair(bi, i));
                if (countBits.count(in.rd)) {
                    const Instruction both = Instr::k_rrr(Op::KANDQ_KKK, exp.mintMask(), c.rs1, k);
                    out.push_back(both);
                    c.rs1 = both.rd;
                } else if (isMemLoad(c.op) || isMemStore(c.op)) {
                    const VReg m = underTail(c);
                    c.mask = NO_REG;
                    c.evexBits = 0;
                    maskAccess(c, m);
                } else if (upd != tailUpdate.end()) {
                    // Merge-masked (or, a select already, by both masks).
                    if (tailSwap[static_cast<size_t>(upd - tailUpdate.begin())]) std::swap(c.rs1, c.rs2);
                    c.mask = underTail(c);
                }
                copyIndex[bi].push_back(static_cast<int>(out.size()));
                out.push_back(c);
            }
        }
        // The joins' phis: each fixup recorded for a body block past VH, again for its copy.
        const size_t nFix = fixups.size();
        for (size_t fi = 0; fi < nFix; ++fi) {
            const PhiFixup f = fixups[fi];
            if (f.block == VH) continue;
            const auto bo = std::find(bodyOrder.begin(), bodyOrder.end(), f.block);
            if (bo == bodyOrder.end()) continue;
            const size_t bi = static_cast<size_t>(bo - bodyOrder.begin());
            std::vector<std::pair<BasicBlock*, VReg>> edges;
            for (const auto& [pred, v] : f.edges) {
                const auto pc = bm.find(pred);
                if (pc == bm.end())
                    throw std::logic_error("widenLoop: a join's phi in the body has an edge from outside it");
                if (readsBodyValue(v)) throw std::logic_error("widenLoop: a join's phi reads a value the tail did not copy");
                edges.push_back({pc->second, R.count(v) ? R.at(v) : v});
            }
            addPhiFixup(fixups, bm.at(f.block), copyIndex[bi].at(static_cast<size_t>(f.idx)), "loopvec-tail-join",
                        std::move(edges));
        }
        for (size_t ri = 0; ri < p.reductions.size(); ++ri) acc[ri] = R.at(M.at(p.reductions[ri].next));
        tbAccAfter.push_back(acc);
        BasicBlock* last = bm.at(bodyOrder.back());
        TBEnds.push_back(last);
        InstrVec& end = last->instructions;
        if (j + 1 == TBs.size()) {
            end.push_back(Instr::jmp(VM));
            break;
        }
        const VReg next = exp.mintLike(iv.ivPhiResult);
        end.push_back(withSize(Instr::add_ri(next, base, p.vf), ivSize));
        end.push_back(withSize(Instr::cmp_rr(next, tend), p.latchCmp->size));
        end.push_back(iv.cmpSigned ? Instr::jl(TBs[j + 1]) : Instr::jb(TBs[j + 1]));
        end.push_back(Instr::jmp(VM));
        base = next;
    }
}

// TC's first instruction, for either tail: the IV the tail starts at, `init` when no vector
// iteration ran (VP's zero-trip edge), `vend` after the vector loop (TX).
VReg WidenRun::tailCheckIv() {
    if (!TC->instructions.empty()) throw std::logic_error("widenLoop: TC is not empty before its IV phi");
    Instruction phi = ivPhi;
    phi.rd = exp.mintLike(iv.ivPhiResult);
    phi.callArgs.clear();
    TC->instructions.push_back(phi);
    addPhiFixup(fixups, TC, 0, "loopvec-tail-iv", {{VP, iv.ivInit}, {TX, vend}});
    return phi.rd;
}

// Whether `in`, of the full tail's body, is a whole-vector instruction that runs at half the width.
bool WidenRun::halvesAsVector(const Instruction& in) const {
    const bool move = in.op == Op::VMOVUPD_RM || in.op == Op::VMOVUPS_RM || in.op == Op::VMOVDQU_RM ||
                      in.op == Op::VMOVUPD_MR || in.op == Op::VMOVUPS_MR || in.op == Op::VMOVDQU_MR;
    return in.size == W && in.mask == NO_REG && (move || packedRunsAtHalfWidth(in.op));
}

// The full tail ends in a half vector: a ymm body, every vector instruction of it one that halves
// and the rest scalar address arithmetic. Of eight lanes or more: a half of four leaves two
// elements at most to save, for a test every trip pays. Not for a constant trip that leaves none.
bool WidenRun::halfTailFits() const {
    static const bool on = kLoopVecHalfTail.asBool();
    if (!on || W != kYmmBytes || p.vf < 8) return false;
    if (const int64_t T = constantTrip(iv); T > 0 && T % p.vf < p.vf / 2) return false;
    for (const Instruction& in : tailBlocks[0]) {
        if (halvesAsVector(in)) continue;
        if (accessesMemory(in.op) || in.isRdFP() || opshape::fixedRs1Class(in.op) == opshape::Cls::Xmm) {
            CFG_DEBUG_PRINT("LoopVec", "  %s: no half-vector tail: %s\n", blockId(iv.header).c_str(),
                            renderInstr(in).c_str());
            return false;
        }
    }
    return true;
}

// TX: VB's exit, then TC. TC: tiv = phi(VP: init, TX: vend); a whole vector left -> TBs[0], else
// VM. TBs[j]: the map's one-part body at `base`, then the next while a whole vector is left. VM
// opens with where the tail stopped: TC's tiv, or the IV past each TBs[j]'s vector. With a half
// vector (TH) those ways out go to THC instead: VF / 2 left -> TH, else VM, which opens with
// THC's IV or the one past TH's half.
void WidenRun::emitFullTail() {
    TX->instructions.push_back(Instr::jmp(TC));
    BasicBlock* const under = TH ? THC : VM;   // fewer than VF left
    // `lanes` left at `at`: tend - at >= lanes, unsigned (no counter passes tend).
    auto ifLeft = [&](InstrVec& out, VReg at, int lanes, BasicBlock* yes, BasicBlock* no) {
        const VReg left = exp.mint();
        out.push_back(withSize(Instr::sub_rr(left, tend, at), ivSize));
        out.push_back(withSize(Instr::cmp_ri(left, lanes), ivSize));
        out.push_back(Instr::jae(yes));
        out.push_back(Instr::jmp(no));
    };
    InstrVec& tc = TC->instructions;
    const VReg tcIv = tailCheckIv();
    ifLeft(tc, tcIv, p.vf, TBs[0], under);
    VRegSet bodyDefs;
    for (const Instruction& in : tailBlocks[0])
        if (const VReg d = InstrAccess::getDef(in); d != NO_REG) bodyDefs.insert(d);
    std::vector<std::pair<BasicBlock*, VReg>> resumeEdges{{TC, tcIv}};
    VReg base = tcIv;
    for (size_t j = 0; j < TBs.size(); ++j) {
        VRegMap<VReg> R;
        R[viv] = base;
        InstrVec& tb = TBs[j]->instructions;
        for (const Instruction& in : tailBlocks[0]) {
            for (const VReg u : {in.rs1, in.rs2, in.rs3, in.mask})
                if (u != NO_REG && bodyDefs.count(u) && !R.count(u))
                    throw std::logic_error("widenLoop: the full tail copies a read before its def: " + renderInstr(in));
            tb.push_back(cloneForPart(in, R));
        }
        const VReg next = exp.mintLike(iv.ivPhiResult);
        tb.push_back(withSize(Instr::add_ri(next, base, p.vf), ivSize));
        resumeEdges.push_back({TBs[j], next});
        if (j + 1 == TBs.size()) tb.push_back(Instr::jmp(under));
        else ifLeft(tb, next, p.vf, TBs[j + 1], under);
        base = next;
    }
    if (!VM->instructions.empty()) throw std::logic_error("widenLoop: VM is not empty before the full tail's resume phi");
    // `b` opens with the IV its in-edges bring.
    auto ivPhiIn = [&](BasicBlock* b, const char* what, std::vector<std::pair<BasicBlock*, VReg>> edges) {
        Instruction phi = ivPhi;
        phi.rd = exp.mintLike(iv.ivPhiResult);
        phi.callArgs.clear();
        b->instructions.push_back(phi);
        addPhiFixup(fixups, b, 0, what, std::move(edges));
        return phi.rd;
    };
    if (TH) {
        const VReg at = ivPhiIn(THC, "loopvec-half-tail-iv", std::move(resumeEdges));
        ifLeft(THC->instructions, at, p.vf / 2, TH, VM);
        InstrVec& th = TH->instructions;
        VRegMap<VReg> R;
        R[viv] = at;
        for (const Instruction& in : tailBlocks[0]) {
            if (!halvesAsVector(in)) {
                th.push_back(cloneForPart(in, R));
                continue;
            }
            const uint8_t half = W / 2;
            if (const VReg d = InstrAccess::getDef(in); d != NO_REG) R[d] = exp.mintVector(half);
            th.push_back(withSize(cfgCloneRemap(in, R), half));
        }
        const VReg next = exp.mintLike(iv.ivPhiResult);
        th.push_back(withSize(Instr::add_ri(next, at, p.vf / 2), ivSize));
        th.push_back(Instr::jmp(VM));
        resumeEdges = {{THC, at}, {TH, next}};
    }
    tailResume = ivPhiIn(VM, "loopvec-full-tail-resume", std::move(resumeEdges));
}

VReg WidenRun::partIv(InstrVec& out, VReg base, int k) {
    if (k == 0) return base;
    const VReg v = exp.mintLike(iv.ivPhiResult);
    out.push_back(withSize(Instr::add_ri(v, base, int64_t(k) * p.vf), ivSize));
    return v;
}

Instruction WidenRun::cloneForPart(const Instruction& in, VRegMap<VReg>& R) {
    const VReg d = InstrAccess::getDef(in);
    if (d != NO_REG) R[d] = exp.mintLike(d);
    return cfgCloneRemap(in, R);
}

// Part k's copy of `in` where `in` is the extension of the counter `viv`: a counter value
// that cannot wrap in the latch compare's signedness extends, that way, to part 0's
// extension (`part0`) plus k*VF. One 64-bit add, a displacement off the shared index once
// addresses fold. Left as `ext(viv + k*VF)` the 4-byte add needs a proof no later pass has
// (the unroller's guard leaves (U-1) * VF * parts + 1 of headroom, the last part of the last
// copy needs VF * (U * parts - 1)), so each part kept its own sign extension. An extension
// of the other signedness reads the counter another way and stays as it is. `refuse` is the
// caller's reason its parts have no such range, or null. True when the add went into `out`
// (and `Rk` names it); false leaves the instruction to cloneForPart.
bool WidenRun::widenedIndexOfPart(InstrVec& out, const Instruction& in, VReg part0, int k,
                                  VRegMap<VReg>& Rk, const char* refuse) {
    static const bool widePartIndex = kLoopVecWidePartIndex.asBool();
    if (!widePartIndex) return false;
    if (in.op != Op::MOVX_RR || in.rs1 != viv || in.isRdFP() || in.size != ivSize) return false;
    if (refuse || in.hasFlag(FLAG_SIGNED) != iv.cmpSigned) {
        CFG_DEBUG_PRINT("LoopVec", "  part %d index stays ext(viv + %lld): %s (%s)\n", k, (long long)k * p.vf,
                        refuse ? refuse : "the extension is not of the latch compare's signedness",
                        renderInstr(in).c_str());
        return false;
    }
    const VReg d = exp.mintLike(in.rd);
    out.push_back(withSize(Instr::add_ri(d, part0, int64_t(k) * p.vf), 8));
    Rk[in.rd] = d;
    CFG_DEBUG_PRINT("LoopVec", "  part %d index = v%u + %lld at 64 bits, off part 0's %s\n", k, part0.num(),
                    (long long)k * p.vf, renderInstr(in).c_str());
    return true;
}

// VecPlan::parts: VB's body (after its phi) rebuilt unit by unit, each followed by its copies
// for parts 1 .. parts-1 at `viv + k * VF` -- VPlanUnroll's order, so the parts' stores to one
// stream sit together. A unit is one instruction, or a flag writer through the last
// instruction reading its flags: another part's writer must not land between them.
// choosePartCount admitted only a straight-line body with no carried value but the IV, so a
// part reads nothing another part defines.
void WidenRun::interleaveParts() {
    if (p.parts <= 1) return;
    if (VT != VB || VB->instructions.empty() || VB->instructions[0].op != OpRegistry::PHI)
        throw std::logic_error("widenLoop: a map's parts need a one-block body that starts at its IV phi");
    InstrVec body = std::move(VB->instructions);
    InstrVec& out = VB->instructions;
    out.clear();
    out.push_back(body[0]);
    std::vector<VRegMap<VReg>> R(static_cast<size_t>(p.parts));
    for (int k = 1; k < p.parts; ++k) R[static_cast<size_t>(k)][viv] = partIv(out, viv, k);
    // A part's WIDENED index. Part k's counter is `viv + k*VF`, a value inside the vector
    // loop's own range (emitLatch: every counter value lies between `init` and `vend`), so in
    // the latch compare's signedness it cannot wrap (widenedPartIndex). VB's own parts in a
    // find-first loop have no such range: a window is cut at a hit, not counted.
    const char* const noRange = e4 ? "the windows run to a hit, not to a count" : nullptr;
    auto widenedPartIndex = [&](const Instruction& in, int k, VRegMap<VReg>& Rk) {
        return widenedIndexOfPart(out, in, in.rd, k, Rk, noRange);
    };
    for (size_t i = 1; i < body.size();) {
        size_t end = i + 1;
        if (InstrAccess::flagDefs(body[i], fn) != 0) {
            for (size_t j = i + 1; j < body.size(); ++j) {
                if (InstrAccess::flagUses(body[j], fn) != 0) end = j + 1;
                if (InstrAccess::flagDefs(body[j], fn) != 0) break;
            }
        }
        for (size_t j = i; j < end; ++j)
            if (body[j].op == OpRegistry::PHI)
                throw std::logic_error("widenLoop: a second phi in a map's body: " + renderInstr(body[j]));
        for (size_t j = i; j < end; ++j) out.push_back(body[j]);
        for (int k = 1; k < p.parts; ++k)
            for (size_t j = i; j < end; ++j)
                if (!widenedPartIndex(body[j], k, R[static_cast<size_t>(k)]))
                    out.push_back(cloneForPart(body[j], R[static_cast<size_t>(k)]));
        i = end;
    }
}

// rd = cc ? take : keep (a CMOVcc of `op`).
static Instruction cmovOf(Op op, VReg rd, VReg keep, VReg take) {
    Instruction c{op};
    c.rd = rd;
    c.rs1 = keep;
    c.rs2 = take;
    return c;
}

// Mask bits `m` of the window at `viv`, keeping only the lanes of [init, bound): bits [lo, hi),
// lo the lanes before `init` (the first window only), hi the lanes below `bound` (none for a
// sentinel loop, which has no bound). Into `out`.
VReg WidenRun::inRangeLanes(InstrVec& out, VReg m) {
    const VReg lo = exp.mint(), zero = exp.mint(), lo2 = exp.mint();
    out.push_back(withSize(Instr::sub_rr(lo, iv.ivInit, viv), ivSize));
    out.push_back(Instr::mov_ri(zero, 0));
    out.push_back(withSize(Instr::cmp_ri(lo, 0), ivSize));
    out.push_back(cmovOf(Op::CMOVL_RR, lo2, lo, zero));
    const VReg loB = laneBits(out, lo2, false), one = exp.mint();
    out.push_back(Instr::mov_ri(one, 1));
    const VReg lowBit = exp.mint(), lowM = exp.mint(), notLow = exp.mint();
    out.push_back(Instr::shl_rr(lowBit, one, loB));
    out.push_back(Instr::sub_ri(lowM, lowBit, 1));
    out.push_back(Instr::not_r(notLow, lowM));
    VReg keep = notLow;
    if (!sentinel) {
        const VReg hi = exp.mint(), vfr = exp.mint(), hi2 = exp.mint();
        out.push_back(withSize(Instr::sub_rr(hi, bound, viv), ivSize));
        out.push_back(Instr::mov_ri(vfr, p.vf));
        out.push_back(withSize(Instr::cmp_ri(hi, p.vf), ivSize));
        out.push_back(cmovOf(Op::CMOVG_RR, hi2, hi, vfr));
        const VReg hiB = laneBits(out, hi2, false);
        const VReg highBit = kMasks() ? NO_REG : exp.mint();
        const VReg highM = exp.mint(), both = exp.mint();
        if (kMasks()) {
            // Up to 64 lanes: `1 << 64` is `1 << 0` on x86, so the bits below hi by BZHI.
            const VReg all = exp.mint();
            out.push_back(Instr::mov_ri(all, -1));
            out.push_back(Instr::bzhi_rr(highM, all, hiB));
        } else {
            out.push_back(Instr::shl_rr(highBit, one, hiB));
            out.push_back(Instr::sub_ri(highM, highBit, 1));
        }
        out.push_back(Instr::and_rr(both, highM, notLow));
        keep = both;
    }
    const VReg hit = exp.mint();
    out.push_back(Instr::and_rr(hit, m, keep));
    return hit;
}

void WidenRun::emitLatch() {
    if (!e4) {
        // Descending: the top steps down by VF while it stays above `vend` (every value lies in
        // [vend, init], so none wraps).
        const int64_t vstep = int64_t(p.vf) * p.parts;
        VB->instructions.push_back(withSize(Instr::add_ri(vnext, viv, p.descending ? -vstep : vstep), ivSize));
        VB->instructions.push_back(withSize(Instr::cmp_rr(vnext, vend), p.latchCmp->size));
        if (p.descending) VB->instructions.push_back(iv.cmpSigned ? Instr::jg(VH) : Instr::ja(VH));
        else VB->instructions.push_back(iv.cmpSigned ? Instr::jl(VH) : Instr::jb(VH));
        VB->instructions.push_back(Instr::jmp(anyTail() ? TX : VM));
    } else {
        // VB: the window's exit lanes as mask bits (VPMOVMSKB: an element's every byte; a k
        // mask's KMOVQ: a bit a lane), any set -> EXC. VL: the next window while it starts below
        // `bound`.
        // A window is tested raw, and EXC drops a hit outside [init, bound). Tested raw, a short
        // search's window holds a neighbour's byte (memchr_short's 12-byte record: 55% of
        // searches at 512 bits, 22% at 256), each a trip through EXC for nothing; testing only
        // the range instead (loop-vectorize-range-in-window, a grouped loop's single windows)
        // measured slower at both widths, the range computed on every window.
        static const bool rangeFlag = kLoopVecRangeInWindow.asBool();
        const bool rangeInWindow = windowGroups && rangeFlag;
        const VReg m = maskBits(VB->instructions, exitMask);
        if (rangeInWindow) CFG_DEBUG_PRINT("LoopVec", "  %s: single windows test only the lanes of [init, bound)\n",
                                           fn.name.c_str());
        const VReg windowHit = rangeInWindow ? inRangeLanes(VB->instructions, m) : m;
        VB->instructions.push_back(Instr::cmp_ri(windowHit, 0));
        VB->instructions.push_back(Instr::jne(rangeInWindow ? EX : EXC));
        VB->instructions.push_back(Instr::jmp(VL));
        VL->instructions.push_back(withSize(Instr::add_ri(vnext, viv, p.vf), ivSize));
        if (sentinel && EXW) {             // the next window must end before the IV wraps
            const VReg lim = exp.mint();
            VL->instructions.push_back(Instr::mov_ri(lim, wrapHi - (p.vf - 1)));
            VL->instructions.push_back(withSize(Instr::cmp_rr(vnext, lim), p.early.wrapWidth));
            VL->instructions.push_back(p.early.wrapSigned ? Instr::jg(EXW) : Instr::ja(EXW));
            VL->instructions.push_back(Instr::jmp(VB));
            if (cleanUpper) EXW->instructions.push_back(Instruction{Op::VZEROUPPER});
            EXW->instructions.push_back(Instr::jmp(SP));
        } else if (sentinel) {
            VL->instructions.push_back(Instr::jmp(VB));
        } else {
            VL->instructions.push_back(withSize(Instr::cmp_rr(vnext, bound), p.latchCmp->size));
            VL->instructions.push_back(Instr::jl(VB));
            VL->instructions.push_back(Instr::jmp(VM));
        }
        // EXC (a window tested raw): its lanes of [init, bound), a real hit -> EX, else VL.
        const VReg hit = rangeInWindow ? windowHit : inRangeLanes(EXC->instructions, m);
        if (rangeInWindow) {
            EXC->instructions.push_back(Instr::jmp(VL));   // unreached: VB goes to EX itself
        } else {
            EXC->instructions.push_back(Instr::cmp_ri(hit, 0));
            EXC->instructions.push_back(Instr::jne(EX));
            EXC->instructions.push_back(Instr::jmp(VL));
        }
        // EX: the scalar loop at the hit. `hit` holds only lanes of [init, bound), so its lowest
        // set byte is the first iteration that leaves; the ones before it only read and their
        // exit tests are known false, so the scalar loop enters at that iteration and leaves in
        // it (LLVM's early-exit vectorization: the first active lane). Walking up to it from
        // the window's first element costs a whole string under 32 bytes its scalar loop over.
        static const bool atHit = kLoopVecExitAtHit.asBool();
        e4Resume = exp.mintLike(iv.ivPhiResult);
        if (atHit && iv.step == 1 && !p.descending) {
            Instruction tz{Op::TZCNT_RR};
            tz.rd = exp.mint();
            tz.rs1 = hit;
            tz.size = 8;
            EX->instructions.push_back(tz);
            const VReg lane = laneBits(EX->instructions, tz.rd, true);
            EX->instructions.push_back(withSize(Instr::add_rr(e4Resume, viv, lane), ivSize));
            for (size_t k = 0; k < p.inductions.size(); ++k) {   // each at the same iteration
                indResume[k] = exp.mintLike(p.inductions[k].phi->rd);
                const VReg steps = exp.mint();
                EX->instructions.push_back(Instr::imul_ri(steps, lane, p.inductions[k].step));
                EX->instructions.push_back(Instr::add_rr(indResume[k], vind[k], steps));
            }
        } else {
            // From the window's first element it owns (`init` in the first).
            EX->instructions.push_back(withSize(Instr::cmp_rr(viv, iv.ivInit), ivSize));
            EX->instructions.push_back(cmovOf(Op::CMOVL_RR, e4Resume, viv, iv.ivInit));
            for (size_t k = 0; k < p.inductions.size(); ++k) {   // each at the same iteration
                indResume[k] = exp.mintLike(p.inductions[k].phi->rd);
                EX->instructions.push_back(cmovOf(Op::CMOVL_RR, indResume[k], vind[k], p.inductions[k].init));
            }
        }
        if (cleanUpper) EX->instructions.push_back(Instruction{Op::VZEROUPPER});
        EX->instructions.push_back(Instr::jmp(SP));
    }
}

void WidenRun::emitVectorPreheader() {
    // VP: the invariant code and broadcasts gathered above, then the vector loop's end --
    // for a find-first loop the bound itself, the windows covering every element.
    if (e4 && !sentinel) ph.push_back(withSize(Instr::mov_rr(vend, bound), ivSize));
    else if (!e4)
        ph.push_back(ivAfter(vend, iv, vtrip, vtripConst, p.descending, ivSize));
    // Window groups (gcc's find-first loop): `findGroup` windows a test -- each VB's window
    // body cloned at `g + k * VF`, their masks OR'ed, one VPMOVMSKB -- while every window of
    // the group, and one past it, starts below `bound` (each then lies in a page the scalar
    // loop reads, VB's own argument). A hit, or too few windows left, hands VB the group's
    // position: it finds the window and drops the lanes outside [init, bound) as before.
    VGE = windowGroups ? cfgMakeBlock(cfg, "vec.group.entry").ir : nullptr;
    if (zeroTripAtVP) {
        // No whole vector iteration: straight to the tail, or (no tail after all) the scalar loop.
        if (anyTail()) ph.push_back(ivAfter(tend, iv, trip, tripConst, false, ivSize));
        if (vtripConst <= 0) {
            ph.push_back(Instr::cmp_ri(vtrip, 0));
            ph.push_back(Instr::je(anyTail() ? TC : SP));
        }
    }
    ph.push_back(Instr::jmp(windowGroups ? VGE : VH));
    VP->instructions = std::move(ph);
}

// VB's window body is [1, end): from past its IV phi up to its mask's bits.
size_t WidenRun::windowBodyEnd() const {
    const InstrVec& vb = VB->instructions;
    size_t end = 0;
    for (size_t i = vb.size(); i-- > 1;)
        if (isMaskBitsOf(vb[i], exitMask)) {
            end = i;
            break;
        }
    if (end == 0 || (vb.size() > 1 && vb[1].op == OpRegistry::PHI))
        throw std::logic_error("widenLoop: a find-first window body with no mask test, or a second phi");
    return end;
}

// Find-first at 512 bits, counted and grouped (loop-vectorize-masked-first-window): the first
// window starts at `init` itself, its loads masked to the lanes below `bound` -- an EVEX masked
// load reads nothing in the lanes it skips, nor faults there, so the window may run past a page
// the scalar loop reads. It holds no lane outside [init, bound): a hit is the search's own, with
// no trip through EXC, where an aligned first window holds its neighbours' bytes (memchr_short:
// a false hit in 55% of searches at 512). The aligned windows then start one above init's.
void WidenRun::emitMaskedFirstWindow() {
    static const bool flag = kLoopVecMaskedFirstWindow.asBool();
    static const bool atHit = kLoopVecExitAtHit.asBool();
    if (!flag || !atHit || !kMasks() || !e4 || sentinel || !windowGroups || !p.reductions.empty() ||
        iv.step != 1 || p.descending)
        return;
    if (VP->instructions.empty() || VP->instructions.back().op != Op::X86_JMP)
        throw std::logic_error("widenLoop: the vector preheader does not end in its jump");
    BasicBlock* F = cfgMakeBlock(cfg, "vec.first").ir;
    FX = cfgMakeBlock(cfg, "vec.first.exit").ir;
    BasicBlock* FN = cfgMakeBlock(cfg, "vec.first.next").ir;
    BasicBlock* entry = VP->instructions.back().targetBlock();
    VP->instructions.back() = Instr::jmp(F);
    InstrVec& f = F->instructions;
    // The lanes below `bound`: min(bound - init, VF) bits.
    const VReg rem = exp.mint(), vfr = exp.mint(), lanes = exp.mint(), all = exp.mint(), bits = exp.mint();
    f.push_back(withSize(Instr::sub_rr(rem, bound, iv.ivInit), ivSize));
    f.push_back(Instr::mov_ri(vfr, p.vf));
    f.push_back(withSize(Instr::cmp_ri(rem, p.vf), ivSize));
    f.push_back(cmovOf(Op::CMOVG_RR, lanes, rem, vfr));
    f.push_back(Instr::mov_ri(all, -1));
    f.push_back(Instr::bzhi_rr(bits, all, lanes));
    const VReg kIn = exp.mintMask();
    f.push_back(Instr::kmovq_kr(kIn, bits));
    // VB's window body at `init`, its loads masked; its exit lanes within kIn.
    const InstrVec& vb = VB->instructions;
    const size_t end = windowBodyEnd();
    VRegMap<VReg> R;
    R[viv] = iv.ivInit;
    size_t masked = 0;
    for (size_t i = 1; i < end; ++i) {
        Instruction c = cloneForPart(vb[i], R);
        if (isMemLoad(c.op)) {
            maskAccess(c, kIn);
            ++masked;
        }
        f.push_back(c);
    }
    const Instruction in = Instr::k_rrr(Op::KANDQ_KKK, exp.mintMask(), R.at(exitMask), kIn);
    f.push_back(in);
    const VReg hitBits = maskBits(f, in.rd);
    f.push_back(Instr::cmp_ri(hitBits, 0));
    f.push_back(Instr::jne(FX));
    f.push_back(Instr::jmp(FN));
    // FX: the scalar loop at the hit.
    Instruction tz{Op::TZCNT_RR};
    tz.rd = exp.mint();
    tz.rs1 = hitBits;
    tz.size = 8;
    FX->instructions.push_back(tz);
    const VReg lane = laneBits(FX->instructions, tz.rd, true);
    firstResume = exp.mintLike(iv.ivPhiResult);
    FX->instructions.push_back(withSize(Instr::add_rr(firstResume, iv.ivInit, lane), ivSize));
    if (cleanUpper) FX->instructions.push_back(Instruction{Op::VZEROUPPER});
    FX->instructions.push_back(Instr::jmp(SP));
    // FN: the aligned windows from the one above init's, or none left: the search is over.
    const VReg next = exp.mintLike(iv.ivPhiResult);
    FN->instructions.push_back(Instr::add_ri(next, w0, p.vf));   // at full width, as w0 is
    FN->instructions.push_back(withSize(Instr::cmp_rr(next, bound), p.latchCmp->size));
    FN->instructions.push_back(iv.cmpSigned ? Instr::jge(VM) : Instr::jae(VM));
    FN->instructions.push_back(Instr::jmp(entry));
    w0 = next;
    CFG_DEBUG_PRINT("LoopVec", "  %s: masked first window at init (%zu load(s) under k v%u), aligned windows "
                    "from the next\n", fn.name.c_str(), masked, static_cast<unsigned>(kIn.num()));
}

void WidenRun::emitWindowGroups() {
    if (windowGroups) {
        const int U = findGroup;
        BasicBlock* VG = cfgMakeBlock(cfg, "vec.group").ir;
        BasicBlock* VGL = cfgMakeBlock(cfg, "vec.group.latch").ir;
        BasicBlock* VGH = cfgMakeBlock(cfg, "vec.group.hit").ir;
        BasicBlock* VGD = cfgMakeBlock(cfg, "vec.group.done").ir;
        bodies.insert(VG);
        const InstrVec& vb = VB->instructions;
        const size_t end = windowBodyEnd();
        // `bound - from` (read unsigned at the IV's width: from < bound) above `n` -> yes.
        auto remainAbove = [&](InstrVec& out, VReg from, int64_t n, BasicBlock* yes, BasicBlock* no) {
            const VReg rem = exp.mint();
            out.push_back(withSize(Instr::sub_rr(rem, bound, from), ivSize));
            out.push_back(withSize(Instr::cmp_ri(rem, n), ivSize));
            out.push_back(Instr::ja(yes));
            out.push_back(Instr::jmp(no));
        };
        remainAbove(VGE->instructions, w0, int64_t(U) * p.vf, VG, VBE);
        const VReg g = exp.mintLike(iv.ivPhiResult), gnext = exp.mintLike(iv.ivPhiResult);
        Instruction gphi = vb[0];
        gphi.rd = g;
        gphi.callArgs.clear();
        VG->instructions.push_back(gphi);
        addPhiFixup(fixups, VG, 0, "loopvec-group", {{VGE, w0}, {VGL, gnext}});
        VReg any = NO_REG;
        // Window k's index is window 0's plus k*VF at 64 bits (widenedIndexOfPart): every
        // window of a group starts below `bound`, which the entry checks keep a window
        // under the type's maximum, so `g + k*VF` does not wrap. Left to the 4-byte add,
        // each window re-extended its own start (`lea ; movsxd` three times a group).
        static const bool wideGroupIndex = kLoopVecWideGroupIndex.asBool();
        VRegMap<VReg> R0;
        for (int k = 0; k < U; ++k) {
            VRegMap<VReg> R;
            R[viv] = partIv(VG->instructions, g, k);
            for (size_t i = 1; i < end; ++i) {
                const auto first = R0.find(vb[i].rd);
                if (wideGroupIndex && k > 0 && first != R0.end() &&
                    widenedIndexOfPart(VG->instructions, vb[i], first->second, k, R, nullptr))
                    continue;
                VG->instructions.push_back(cloneForPart(vb[i], R));
            }
            if (k == 0) R0 = R;
            const VReg mk = R.at(exitMask);
            if (any == NO_REG) {
                any = mk;
            } else {
                const Instruction o = kMasks() ? Instr::k_rrr(Op::KORQ_KKK, exp.mintMask(), any, mk)
                                               : vop(Op::VPOR_RR, exp.mintVector(W), any, mk, W);
                VG->instructions.push_back(o);
                any = o.rd;
            }
        }
        const VReg groupBits = maskBits(VG->instructions, any);
        VG->instructions.push_back(Instr::cmp_ri(groupBits, 0));
        VG->instructions.push_back(Instr::jne(VGH));
        VG->instructions.push_back(Instr::jmp(VGL));
        // The next group is whole, with a window past it, while `bound - g` exceeds 2U windows.
        VGL->instructions.push_back(withSize(Instr::add_ri(gnext, g, int64_t(U) * p.vf), ivSize));
        remainAbove(VGL->instructions, g, int64_t(2 * U) * p.vf, VG, VGD);
        VGH->instructions.push_back(Instr::jmp(VBE));
        VGD->instructions.push_back(Instr::jmp(VBE));
        Instruction mphi = vb[0];
        mphi.rd = wm;
        mphi.callArgs.clear();
        VBE->instructions.push_back(mphi);
        addPhiFixup(fixups, VBE, 0, "loopvec-group-exit", {{VGE, w0}, {VGH, g}, {VGD, gnext}});
        VBE->instructions.push_back(Instr::jmp(VB));
    }
}

void WidenRun::emitMiddlePhis() {
    // VM: the whole trip ran vectorized, or the scalar loop finishes it.
    // A VZEROUPPER where the code around the loop is legacy-SSE (exitsCleanUpper): running it with
    // ymm upper halves dirty costs a state transition per instruction group (measured:
    // gemv_col 17.6 us scalar, 449 vectorized without it, 10.2 with it). The allocator
    // keeps any 32-byte value live across it in memory (clobbersYmmUpperHalves).
    // Each sum's lanes added down to one, then into `init`: the total the scalar loop would
    // have reached, up to reassociation. Before the VZEROUPPER, which clears the high half.
    // Each accumulator leaves VB through a phi of VM (loop-closed form): the unroller
    // that interleaves VB takes a carried value read after the loop only so.
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        const Instruction phi = carriedPhi(p.reductions[ri]);
        VM->instructions.push_back(phi);
        // With a tail the sum reaches VM from it: TC with nothing left, a masked iteration after
        // the last it ran.
        if (maskedTail) {
            std::vector<std::pair<BasicBlock*, VReg>> edges{{TC, tcAcc[ri]}};
            for (size_t j = 0; j < TBEnds.size(); ++j) edges.push_back({TBEnds[j], tbAccAfter[j][ri]});
            addPhiFixup(fixups, VM, static_cast<int>(ri), "loopvec-reduction-exit", std::move(edges));
        } else
            addPhiFixup(fixups, VM, static_cast<int>(ri), "loopvec-reduction-exit",
                        {{VB, M.at(p.reductions[ri].next)}});
        leaving.push_back(phi.rd);
    }
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        if (vaccHiIdx[ri] < 0) continue;
        Instruction phi = Instr::phi(exp.mintVector(W), {});
        phi.size = W;
        addPhiFixup(fixups, VM, static_cast<int>(VM->instructions.size()), "loopvec-reduction-hi-exit",
                    {{VB, hiNext[ri]}});
        VM->instructions.push_back(phi);
        leavingHi[ri] = phi.rd;
    }
}

void WidenRun::emitMiddleTotals() {
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        const PlanReduction& r = p.reductions[ri];
        VReg last = leaving[ri];
        auto writeBack = [&](VReg sum) {              // once, after the sums
            if (!r.store) return;
            Instruction st = cfgCloneRemap(*r.store, M);
            st.rs1 = sum;
            vmAfterVz.push_back(st);
        };
        if (r.ordered) {                              // the scalar VB carried is the total
            total.push_back(last);
            writeBack(last);
            continue;
        }
        if (leavingHi[ri] != NO_REG) {               // both halves' accumulators into one
            const Instruction both = vop(Op::VPADDQ_RR, exp.mintVector(W), last, leavingHi[ri], W);
            VM->instructions.push_back(both);
            last = both.rd;
        }
        // The lane adds: FP, or the integer add of the sum's width. The shuffles
        // move bits, so they serve either.
        const bool four = r.isInt ? r.bytes == 4 : !r.f64;   // 4-byte lanes
        const Op addp = r.isInt ? (r.bytes == 4 ? Op::VPADDD_RR : Op::VPADDQ_RR)
                                : (r.f64 ? Op::VADDPD_RR : Op::VADDPS_RR);
        // Two partial results into one, lane by lane, at `size` bytes: their sum, or for a
        // min / max the lanes' own op (packedMinMaxOf) or the one the compare prefers (unsigned
        // order by the sign bits flipped).
        const Op nativeMinMax = r.minmax && !r.fpMinMax ? packedMinMaxOf(r.bytes, r.isMax, r.minmaxUnsigned)
                                                        : OpRegistry::NOP;
        VReg bias = NO_REG;
        if (r.minmax && r.minmaxUnsigned && nativeMinMax == OpRegistry::NOP) {
            const VReg bits = exp.mint();
            VM->instructions.push_back(Instr::mov_ri(bits, r.bytes == 4 ? int64_t(INT32_MIN) : INT64_MIN));
            bias = splatOf(exp, VM->instructions, r.bytes, true, bits, W);
        }
        auto combine = [&](VReg rd, VReg a, VReg b, uint8_t size) {
            if (r.product) {
                VM->instructions.push_back(vop(r.bytes == 4 ? Op::VPMULLD_RR : Op::VPMULQ_RR, rd, a, b, size));
                return;
            }
            if (!r.minmax) {
                VM->instructions.push_back(vop(addp, rd, a, b, size));
                return;
            }
            if (r.fpMinMax) {      // no lane holds a NaN unless all do (a NaN start)
                const Op op = r.isMax ? (r.f64 ? Op::VMAXPD_RR : Op::VMAXPS_RR) : (r.f64 ? Op::VMINPD_RR : Op::VMINPS_RR);
                VM->instructions.push_back(vop(op, rd, a, b, size));
                return;
            }
            if (nativeMinMax != OpRegistry::NOP) {
                VM->instructions.push_back(vop(nativeMinMax, rd, a, b, size));
                return;
            }
            VReg ca = a, cb = b;
            if (bias != NO_REG) {
                ca = exp.mintVector(kXmmBytes);
                cb = exp.mintVector(kXmmBytes);
                VM->instructions.push_back(vop(Op::VPXOR_RR, ca, a, bias, size));
                VM->instructions.push_back(vop(Op::VPXOR_RR, cb, b, bias, size));
            }
            const Op gt = r.bytes == 4 ? Op::VPCMPGTD_RR : Op::VPCMPGTQ_RR;
            const VReg m = exp.mintVector(kXmmBytes);
            VM->instructions.push_back(r.isMax ? vop(gt, m, cb, ca, size) : vop(gt, m, ca, cb, size));
            VM->instructions.push_back(
                Instr::vblendv_rr(r.bytes == 4 ? Op::VBLENDVPS_RR : Op::VBLENDVPD_RR, rd, a, b, m, size));
        };
        const LaneFold fold = emitLaneFold(last, W, r.isInt, four, exp.minter(), VM->instructions, combine);
        const VReg lo = fold.lo, up = fold.up;
        const VReg sum = exp.mintLike(r.acc);
        if (r.fpMinMax) {
            combine(sum, lo, up, kXmmBytes);   // lane 0 (every lane started at `init`)
        } else if (!r.isInt) {
            const Op adds = r.f64 ? Op::VADDSD_RRR : Op::VADDSS_RRR;
            const uint8_t es = r.f64 ? 8 : 4;
            const VReg one = exp.mintLike(r.acc);
            VM->instructions.push_back(vop(adds, one, lo, up, es));
            VM->instructions.push_back(vop(adds, sum, r.load ? memStart[ri] : r.init, one, es));
        } else {
            // Lane 0 to a GPR after the sums, then into the start at its width.
            // (A min / max's lanes started at `init`: lane 0 is the answer.)
            const VReg lane = exp.mintVector(kXmmBytes), g = exp.mintLike(r.acc);
            combine(lane, lo, up, kXmmBytes);
            Instruction mv{r.bytes == 4 ? Op::MOVD_RX : Op::MOVQ_RX};
            mv.rd = r.minmax ? sum : g;
            mv.rs1 = lane;
            mv.size = r.bytes;
            vmAfterVz.push_back(mv);
            if (r.product) vmAfterVz.push_back(withSize(Instr::imul_rr(sum, r.init, g), r.bytes));
            else if (!r.minmax) vmAfterVz.push_back(withSize(Instr::add_rr(sum, r.init, g), r.bytes));
        }
        total.push_back(sum);
        writeBack(sum);
    }
}

void WidenRun::emitMiddleEnd() {
    // A sentinel loop has no middle block: every way out of its vector loop is EX, so the
    // rest of this section (sums, live-outs: the plan declines both there) builds nothing.
    // Where VM's lane sums end and what runs after them begins: the VZEROUPPER, when there
    // is one (exitsCleanUpper).
    vmAfterSums = 0;
    if (VM) {
        if (cleanUpper) VM->instructions.push_back(Instruction{Op::VZEROUPPER});
        vmAfterSums = VM->instructions.size();
        if (groupedWhole() || e4 || maskedTail || constantWhole()) {
            // Every source iteration ran vectorized (the trip was rounded up to them, the
            // find-first windows covered it, the masked tail ran the rest, or a constant trip
            // is whole vectors).
            VM->instructions.push_back(Instr::jmp(E));
        } else if (fullTail) {
            // Done when the tail stopped at the trip's end; else fewer than VF are left, for the
            // scalar loop from there (emitResumeValues: resumeIv is the tail's).
            VM->instructions.push_back(withSize(Instr::cmp_rr(tailResume, tend), ivSize));
            VM->instructions.push_back(Instr::je(E));
            VM->instructions.push_back(Instr::jmp(SP));
        } else {
            // Done when the vector loop reached the trip. A hand-unrolled body's vtrip is rounded
            // up to whole groups and can pass it (two groups a zmm: trip 5, vtrip 8), so `>=`,
            // unsigned: the scalar loop is bottom-tested and would run a group past the end.
            VM->instructions.push_back(Instr::cmp_rr(vtrip, trip));
            VM->instructions.push_back(p.grouped ? Instr::jae(E) : Instr::je(E));
            VM->instructions.push_back(Instr::jmp(SP));
        }
    }
}

void WidenRun::emitExitValues() {
    // The IV on the middle block's edge: `vend` stepped, `vend - step` as the phi -- what
    // the scalar loop would have held had it run the vector loop's iterations itself.
    // Everything else the plan admits on the exit is loop-invariant.
    VReg vlast = NO_REG;
    VRegMap<VReg> onExit;
    auto onVectorExit = [&](VReg v) -> VReg {
        if (auto it = onExit.find(v); it != onExit.end()) return it->second;
        for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
            const PlanReduction& r = p.reductions[ri];
            if (v == r.next || std::find(r.reads.begin(), r.reads.end(), v) != r.reads.end())
                return total[ri];
        }
        for (const PlanLiveOut& lo : p.liveOut) {
            if (lo.v != v) continue;
            // The trip's end: the vector loop's, or with a tail the whole trip's.
            const VReg end = anyTail() ? tend : vend;
            VReg cur = end;
            if (!lo.stepped) {
                if (vlast == NO_REG) {
                    vlast = exp.mintLike(iv.ivPhiResult);
                    vmPre.push_back(withSize(Instr::sub_ri(vlast, end, iv.step), ivSize));
                }
                cur = vlast;
            }
            for (const Instruction* e : lo.exts) {     // as the scalar path extends it
                Instruction c = *e;
                c.rs1 = cur;
                c.rd = exp.mintLike(e->rd);
                vmPre.push_back(c);
                cur = c.rd;
            }
            onExit.emplace(v, cur);
            return cur;
        }
        return v;
    };
    size_t exitPhis = 0;
    for (size_t i = 0; VM && i < E->instructions.size(); ++i) {
        const Instruction& phi = E->instructions[i];
        if (phi.op != OpRegistry::PHI) break;
        ++exitPhis;
        const auto& preds = iv.exit->predecessors;
        for (size_t k = 0; k < preds.size(); ++k)
            if (preds[k] == iv.latch)
                addPhiFixup(fixups, E, static_cast<int>(i), "loopvec-exit",
                            {{VM, onVectorExit(phi.callArgs[k])}});
    }
    // An IV read after the loop directly (no exit phi carries it -- its def dominated the
    // single exit until VM joined it): merge it there, after the existing phis so their
    // fixup indices hold, and read the merge instead.
    std::vector<VReg> outs;
    for (const PlanLiveOut& out : p.liveOut) outs.push_back(out.v);
    for (const PlanReduction& r : p.reductions) outs.insert(outs.end(), r.reads.begin(), r.reads.end());
    // What may read `lo` outside L: the reachable blocks the mention index has naming it,
    // and this widen's own new blocks (noted when it returns). NOT an unreachable one: a
    // dead block left over from an earlier transform still holds its instructions, and its
    // read made a merge nothing needed -- mmj's exit had two more predecessors than the
    // latch, which the merge then gave no value (`PHI ... args=[no_reg v125 no_reg v551]`).
    // Nor a block only the scalar loop reaches (a find-first loop's found path): what it reads
    // is the scalar loop's `lo`, which the merge at the counted exit does not dominate, and a
    // read there is no reason for a merge (a counter read on both paths: the plan admits it
    // for the counted exit's phi, and the found path's direct read asked for a merge the
    // zero-trip edge could not feed).
    const FlatSet<const CFGBlock*> inL(L->blocks.begin(), L->blocks.end());
    auto readersOf = [&](VReg lo) {
        std::vector<CFGBlock*> rs;
        for (CFGBlock* B : wu.mentions.blocksOf(lo))
            if (!inL.count(B) && B->reachable && !scalarLoopReads(p, B)) rs.push_back(B);
        for (size_t b = firstNew; b < cfg.blocks.size(); ++b) rs.push_back(cfg.blocks[b].get());
        return rs;
    };
    for (const VReg lo : outs) {
        // Read only by exit phis (already given their VM edge above), it needs no merge --
        // and that exit may have a zero-trip predecessor no merge could give a value. A
        // DIRECT read means `lo` dominated the exit, whose one predecessor was the latch.
        const std::vector<CFGBlock*> readers = readersOf(lo);
        bool direct = false;
        std::string directAt;   // the first direct reader, for the trace and the throw below
        for (CFGBlock* bp : readers) {
            if (!bp->irBlock || direct) continue;
            for (const Instruction& in : bp->irBlock->instructions) {
                if (in.op == OpRegistry::PHI) continue;
                VRegList us;
                InstrAccess::getUses(in, us);
                if (std::find(us.begin(), us.end(), lo) != us.end()) {
                    direct = true;
                    bool isNew = false;
                    for (size_t b = firstNew; b < cfg.blocks.size(); ++b)
                        isNew = isNew || cfg.blocks[b].get() == bp;
                    directAt = blockId(bp) + (isNew ? " (a block this widen made)" : "") + ": " +
                               renderInstr(in);
                    break;
                }
            }
        }
        if (!direct) continue;
        // The merge has a value on two edges, the latch's and VM's. A direct read means `lo`
        // dominated the exit, so the latch was its only predecessor; any other would get no
        // value, and an undefined phi input is not a value. Fail loudly, naming the reader.
        std::string unvalued;
        for (const CFGBlock* pe : iv.exit->predecessors)
            if (pe != iv.latch) unvalued += " " + blockId(pe);
        if (!unvalued.empty())
            throw std::logic_error("widenLoop: v" + std::to_string(lo.num()) + " is read after " +
                blockId(iv.latch) + "'s loop by " + directAt + ", but its exit " +
                blockId(iv.exit) + " has predecessors besides the latch that the live-out "
                "merge would give no value:" + unvalued);
        CFG_DEBUG_PRINT("LoopVec", "  live-out merge of v%d at %s: read directly by %s\n",
                        static_cast<int>(lo.num()), blockId(iv.exit).c_str(), directAt.c_str());
        const VReg merged = exp.mintLike(lo);
        Instruction phi = Instr::phi(merged, {});
        E->instructions.insert(E->instructions.begin() + static_cast<std::ptrdiff_t>(exitPhis), phi);
        wu.grown.insert(iv.exit);
        addPhiFixup(fixups, E, static_cast<int>(exitPhis), "loopvec-liveout",
                    {{iv.latch->irBlock, lo}, {VM, onVectorExit(lo)}});
        ++exitPhis;
        std::vector<CFGBlock*> rewrite = readers;
        if (std::find(rewrite.begin(), rewrite.end(), iv.exit) == rewrite.end()) rewrite.push_back(iv.exit);
        for (CFGBlock* bp : rewrite) {
            if (!bp->irBlock) continue;
            size_t n = 0;
            for (size_t i = 0; i < bp->irBlock->instructions.size(); ++i) {
                Instruction& in = bp->irBlock->instructions[i];
                if (in.op == OpRegistry::PHI && (bp->irBlock == E || bp->irBlock == SP)) continue;
                if (bp->irBlock == E && i == exitPhis - 1) continue;    // the merge itself
                if (in.op == OpRegistry::PHI) {
                    // Operand by operand: one on an edge only the scalar loop takes stays the
                    // scalar loop's value. (A block a widen made has no edges recorded yet,
                    // and none of its edges is the scalar loop's.)
                    for (size_t k = 0; k < in.callArgs.size(); ++k) {
                        if (in.callArgs[k] != lo) continue;
                        if (k < bp->predecessors.size() && scalarLoopEdge(p, bp, bp->predecessors[k])) continue;
                        in.callArgs[k] = merged;
                        ++n;
                    }
                    continue;
                }
                n += replaceVRegUse(in, lo, merged);
            }
            if (n) {
                wu.mentions.add(bp, merged);
                if (bp->irBlock != E) wu.renamed.insert(bp);
            }
        }
    }
}

void WidenRun::emitResumeValues() {
    // Each induction where VM hands the scalar loop the rest of the trip: `init + step * n`, n the
    // iterations the vector loop ran. vtrip is in the IV's units, so n is vtrip over the IV's
    // step: a grouped body's IV moves a group an iteration (two groups a zmm leave one group to
    // the scalar loop). The step divides VF, a power of two, so it is one too.
    if (VM && !e4 && !groupedWhole() && !p.inductions.empty()) {
        const int64_t per = std::llabs(iv.step);
        if (!std::has_single_bit(static_cast<uint64_t>(per)))
            throw std::logic_error("widenLoop: an induction's resume under an IV step of " + std::to_string(per));
        VReg iters = vtrip;
        if (per > 1) {
            iters = exp.mint();
            vmPre.push_back(Instr::shr_ri(iters, vtrip, static_cast<uint8_t>(std::countr_zero(static_cast<uint64_t>(per)))));
        }
        for (size_t k = 0; k < p.inductions.size(); ++k) {
            const VReg t = exp.mint();
            indResume[k] = exp.mintLike(p.inductions[k].phi->rd);
            vmPre.push_back(Instr::imul_ri(t, iters, p.inductions[k].step));
            vmPre.push_back(Instr::add_rr(indResume[k], p.inductions[k].init, t));
        }
    }
    // An FP min / max whose result is a zero may hold the other zero's sign than the scalar
    // loop would: VM then resumes the scalar loop at the start, every carried value from its
    // start, and does not exit (planLoop admits one only where nothing else carries state).
    resumeIv = fullTail ? tailResume : vend;
    resumeTotal = total;
    if (VM) {
        auto& vm = VM->instructions;
        vmPre.insert(vmPre.end(), vmAfterVz.begin(), vmAfterVz.end());
        VReg anyZero = NO_REG, zero = NO_REG;
        for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
            const PlanReduction& r = p.reductions[ri];
            if (!r.zeroReruns) continue;
            if (e4 || groupedWhole())
                throw std::logic_error("widenLoop: an FP min / max with no scalar resume edge");
            if (zero == NO_REG) {
                const VReg g = exp.mint();
                zero = exp.mintLike(r.acc);
                vmPre.push_back(Instr::mov_ri(g, 0));
                vmPre.push_back(Instr::movq_xr(zero, g));
            }
            const VReg m = exp.mintLike(r.acc);
            vmPre.push_back(Instr::vcmp_rrri(r.f64, m, total[ri], zero, AvxPred::EQ_OQ));
            if (anyZero != NO_REG) {
                const VReg o = exp.mintLike(r.acc);
                vmPre.push_back(vop(Op::VORPD_RR, o, anyZero, m, kXmmBytes));
                anyZero = o;
            } else {
                anyZero = m;
            }
        }
        if (anyZero != NO_REG) {
            Instruction& exitCmp = vm[vmAfterSums];
            if (exitCmp.op != Op::CMP_RR || exitCmp.rs1 != vtrip)
                throw std::logic_error("widenLoop: VM's trip compare is not where the zero fallback expects it");
            const VReg none = exp.mint();
            vmPre.push_back(Instr::mov_ri(none, 0));      // no trip of a vector loop that ran is 0;
                                                          // before the test: it encodes as xor
            const VReg gz = exp.mint();
            vmPre.push_back(Instr::movq_rx(gz, anyZero));
            vmPre.push_back(Instr::test_rr(gz, gz));
            auto unlessZero = [&](VReg keep, VReg start, VReg like, uint8_t size) {   // zero ? start : keep
                Instruction c{Op::CMOVNE_RR};
                c.rd = exp.mintLike(like);
                c.rs1 = keep;
                c.rs2 = start;
                c.size = size;
                vmPre.push_back(c);
                return c.rd;
            };
            exitCmp.rs1 = unlessZero(vtrip, none, vtrip, exitCmp.size);
            resumeIv = unlessZero(vend, iv.ivInit, iv.ivPhiResult, ivSize);
            for (size_t k = 0; k < p.inductions.size(); ++k)
                indResume[k] = unlessZero(indResume[k], p.inductions[k].init, p.inductions[k].phi->rd,
                                          p.inductions[k].phi->size);
            for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
                const PlanReduction& r = p.reductions[ri];
                resumeTotal[ri] = exp.mintLike(r.acc);
                vmPre.push_back(Instr::vblendv_rr(r.f64 ? Op::VBLENDVPD_RR : Op::VBLENDVPS_RR, resumeTotal[ri],
                                                  total[ri], r.init, anyZero, kXmmBytes));
            }
        }
        vm.insert(vm.begin() + static_cast<std::ptrdiff_t>(vmAfterSums), vmPre.begin(), vmPre.end());
    }
}

// `v`, a value entering an epilogue, on the way past it from the zmm loop's failed checks: what the
// preheader's phi of it takes there, or itself where it is made above the preheader.
VReg WidenRun::valueUnproved(VReg v) const {
    const std::vector<CFGBlock*>& preds = iv.preheader->predecessors;
    const auto at = std::find_if(preds.begin(), preds.end(), [&](const CFGBlock* b) { return b->irBlock == p.unproved; });
    if (at == preds.end()) throw std::logic_error("widenLoop: the zmm loop's failed checks are no predecessor of its epilogue");
    for (const Instruction& in : P->instructions) {
        if (in.rd != v) continue;
        if (in.op != OpRegistry::PHI)
            throw std::logic_error("widenLoop: a value entering an epilogue is made in its preheader: " + renderInstr(in));
        return in.callArgs.at(static_cast<size_t>(at - preds.begin()));
    }
    return v;
}

void WidenRun::emitScalarEntry() {
    // SP: where the scalar loop's IV enters.
    const VReg resume = exp.mintLike(iv.ivPhiResult);
    {
        Instruction phi = ivPhi;
        phi.rd = resume;
        phi.callArgs.clear();
        SP->instructions.push_back(phi);
        std::vector<std::pair<BasicBlock*, VReg>> edges;
        for (BasicBlock* vc : startEdges()) edges.push_back({vc, iv.ivInit});
        if (p.unproved) edges.push_back({p.unproved, valueUnproved(iv.ivInit)});
        if (e4) edges.push_back({EX, e4Resume});
        else if (!groupedWhole()) edges.push_back({VM, resumeIv});
        if (FX) edges.push_back({FX, firstResume});
        if (EXW) edges.push_back({EXW, vnext});   // no hit before the window that would wrap
        addPhiFixup(fixups, SP, 0, "loopvec-resume", std::move(edges));
    }
    // A carried value enters the scalar loop through an SP phi of `edges` (VC edges: its
    // start) that the header's phi `hphi` reads on its SP edge.
    auto resumeInto = [&](const Instruction* hphi, VReg like, VReg start,
                          std::vector<std::pair<BasicBlock*, VReg>> edges, const char* what) {
        Instruction phi = *hphi;
        phi.rd = exp.mintLike(like);
        phi.callArgs.clear();
        SP->instructions.push_back(phi);
        for (BasicBlock* vc : startEdges()) edges.push_back({vc, start});
        if (p.unproved) edges.push_back({p.unproved, valueUnproved(start)});
        addPhiFixup(fixups, SP, static_cast<int>(SP->instructions.size() - 1), what, std::move(edges));
        const int hidx = static_cast<int>(hphi - H->instructions.data());
        if (hidx < 0 || static_cast<size_t>(hidx) >= H->instructions.size() || &H->instructions[hidx] != hphi)
            throw std::logic_error("widenLoop: a carried value's phi is not in the header: " + renderInstr(*hphi));
        addPhiFixup(fixups, H, hidx, what, {{SP, phi.rd}});
    };
    // Each sum enters the scalar loop as `init` (the vector loop did not run) or as its
    // total (the scalar loop finishes the trip). One kept in memory needs nothing: VM wrote
    // the total where the scalar loop reads it.
    for (size_t ri = 0; ri < p.reductions.size(); ++ri) {
        const PlanReduction& r = p.reductions[ri];
        if (r.phi) resumeInto(r.phi, r.acc, r.init, {{VM, resumeTotal[ri]}}, "loopvec-reduction-resume");
    }
    // Each other induction as `init`, or at the iteration the scalar loop resumes at.
    for (size_t k = 0; k < p.inductions.size(); ++k) {
        const VecPlan::Induction& ind = p.inductions[k];
        std::vector<std::pair<BasicBlock*, VReg>> edges;
        if (e4) edges.push_back({EX, indResume[k]});
        else if (!groupedWhole()) edges.push_back({VM, indResume[k]});
        if (EXW) edges.push_back({EXW, indNext[k]});
        resumeInto(ind.phi, ind.phi->rd, ind.init, std::move(edges), "loopvec-induction-resume");
    }
    SP->instructions.push_back(Instr::jmp(H));
    if (SF != SP) SF->instructions.push_back(Instr::jmp(SP));
    if (p.unproved && cfgRetargetEdges(*p.unproved, P, SP) == 0)
        throw std::logic_error("widenLoop: the zmm loop's failed checks do not reach its epilogue's preheader");
    addPhiFixup(fixups, H, iv.ivPhiIdx, "loopvec-header", {{SP, resume}});
}

void widenLoop(CFG& cfg, ScevExpander& exp, const VecPlan& p, const VecExpanded& expanded,
               const DefBlockMap& defBlk, const DefInstrMap& defIns, bool cleanUpper,
               std::vector<PhiFixup>& fixups, FlatSet<const BasicBlock*>& bodies,
               WidenUses& wu) {
    WidenRun run(cfg, exp, p, expanded, defBlk, defIns, cleanUpper, fixups, bodies, wu);
    run.run();
    wu.zmmRemainder = run.leavesZmmRemainder();
    wu.unproved = wu.zmmRemainder ? run.unproved() : nullptr;
}

// ============================================================================
// Outer-loop vectorization
// ============================================================================
//
// A loop L whose body is one inner loop K (naive matmul's `j` around `k`) is widened
// across L's IV: each lane is one L iteration, K runs once per vector iteration with
// scalar control and vector data, and every lane keeps its own K-order reduction --
// bit-identical, no reassociation (no `fp-reassociate`). LLVM's VPlan-native outer-loop path (off there
// by default); neither reference vectorizes naive.
//
// The order changes across lanes, not within one: the source finishes lane j's whole
// K loop (and its store) before lane j+1 starts, the vector loop runs the lanes through
// K together. So a store must not meet any other access over the WHOLE nest -- a range
// check over the (L, K) box, each address's extremes at the box's corners (an affine
// address's extremes over a box are at corners), in L's preheader, once per L entry.

// One memory access of the nest: its address and, for the range check, that address
// at the corners of the iteration box.
struct NestAccess {
    const Instruction* in = nullptr;
    bool store = false;
    const Scev* addr = nullptr;
    int bytes = 0;                       // the bytes one access touches
    std::vector<const Scev*> corners;    // (L first, L last) x (K first, K last)
    // Transposed: one element a K iteration and `stepL` (invariant, any value) a lane -- moved as VF
    // whole vectors, one a lane, transposed in registers.
    bool transposed = false;
    const Scev* stepL = nullptr;         // the address's change an L iteration
    const Scev* stepK = nullptr;         // ... a K iteration: a store that moves with K is checked
                                         // to write each address once (OuterPlan::injective)
};

struct OuterPlan {
    LoopInfo* L = nullptr;
    LoopInfo* K = nullptr;
    AffineIV iv;                         // L's
    AffineIV ivK;
    const Instruction* latchCmp = nullptr;      // L's exit test, replaced
    const Instruction* innerCmp = nullptr;      // K's, replaced when K runs in chunks
    const Instruction* guardCmp = nullptr;      // a range-for's: L's header tests K's first trip
    std::vector<std::string> declines, notes;
    bool f64 = true;
    uint8_t vecBytes = kLoopVecBytes;            // the vectors': a ymm, or a zmm at 512 bits
    int vf = 4;                                  // vecBytes / the element
    int ic = 1;                                  // vectors of L's IV per vector iteration
    VRegSet varying;           // values that differ per lane
    std::vector<CFGBlock*> blocks;              // clone order: L's header, K's, L's latch
    std::vector<NestAccess> accesses;
    std::vector<std::pair<size_t, size_t>> checks;   // access pairs whose ranges must not meet
    // An access is transposed (NestAccess::transposed), so K runs in chunks of VF.
    bool transposed = false;
    // Stores that move with K: the vector nest reorders their writes across lanes (and, when
    // transposed, across K), so each is checked at entry to write every address once.
    std::vector<size_t> injective;
    const Scev* tripK = nullptr;                // K's trip, for those checks
};

// Expanded at L's preheader for widenOuterLoop: each access's corners (the range checks) and,
// where planned, its steps in L and K (a transposed access's lane offsets, the injectivity
// checks), K's trip.
struct OuterExpanded {
    std::vector<std::vector<VReg>> corners;
    std::vector<VReg> stepL, stepK;
    VReg tripK = NO_REG;
};

const Scev* ivBoundScev(ScalarEvolution& sev, const AffineIV& iv) {
    return iv.boundIsConst ? sev.getConstant(iv.boundConst) : sev.getSCEV(iv.boundReg);
}
const Scev* ivInitScev(ScalarEvolution& sev, const AffineIV& iv) {
    return iv.initIsConst ? sev.getConstant(iv.initConst) : sev.getSCEV(iv.ivInit);
}

// The last iteration's index, `bound - init - 1` (`bound - init` for `<=`), at 64 bits
// over the compare's operands extended as its jump reads them: the `t` a corner takes.
// Unit step only. The loop is entered (its preheader runs), so the index is >= 0.
static const Scev* lastIteration(ScalarEvolution& sev, const AffineIV& iv) {
    auto wide = [&](const Scev* s) {
        if (iv.cmpWidth >= 8 || ScalarEvolution::isConstant(s)) return s;
        return sev.getExt(iv.cmpSigned ? ScevKind::SExt : ScevKind::ZExt, s, iv.cmpWidth);
    };
    const Scev* t = sev.getAdd({wide(ivBoundScev(sev, iv)),
                                sev.getMul({sev.getConstant(-1), wide(ivInitScev(sev, iv))}, 0, true)},
                               0, true);
    return iv.cmpKind == 1 ? t : sev.getAdd({t, sev.getConstant(-1)}, 0, true);
}

// An address's opaque leaves, all defined outside L: what strideInLoop proves about its
// recurrences then covers every way the address can move with L. A global's address is the same
// value wherever it is made (it stays in the loop that uses it, cheaper to make than to keep).
static bool leavesOutside(const Scev* s, LoopInfo* L, const DefBlockMap& defBlk, const DefInstrMap& defIns, int depth) {
    if (!s || depth > 64) return false;
    if (s->kind == ScevKind::Unknown) {
        auto d = defBlk.find(s->unknownReg);
        if (d == defBlk.end() || !L->contains(d->second)) return true;
        const Instruction* def = kLoopVecGlobalNames.asBool() ? defInstrOf(defIns, s->unknownReg) : nullptr;
        return def && def->op == OpRegistry::GLOBAL_ADDR;
    }
    if (s->kind == ScevKind::AddRec && !leavesOutside(s->step, L, defBlk, defIns, depth + 1)) return false;
    for (const Scev* o : s->operands)
        if (!leavesOutside(o, L, defBlk, defIns, depth + 1)) return false;
    return true;
}

// `remainder`: L is the scalar nest a zmm nest leaves its last iterations to (fewer than VF * IC
// of them), widened at 256 bits, one vector an iteration: up to 7 floats or 3 doubles stay scalar.
static OuterPlan planOuterLoop(CFG& cfg, ScalarEvolution& sev, ScevExpander& exp, LoopInfo* L,
                               const DefBlockMap& defBlk, const DefInstrMap& defIns, const ConstDefIndex& constDefs,
                               const MentionIndex& mentions, bool remainder, const std::function<const MemorySSAResult&()>& memorySsa) {
    const Function& fn = *cfg.function;
    OuterPlan p;
    p.L = L;
    std::vector<std::string>& declines = p.declines;
    if (L->children.size() != 1) { declines.push_back("not one inner loop"); return p; }
    LoopInfo* K = L->children[0];
    p.K = K;
    if (!K->children.empty()) { declines.push_back("the inner loop has loops of its own"); return p; }
    if (!analyzeAffineIV(cfg, L, p.iv, constDefs)) { declines.push_back("no counted affine IV"); return p; }
    if (!analyzeAffineIV(cfg, K, p.ivK, constDefs)) {
        declines.push_back("the inner loop has no counted affine IV");
        return p;
    }
    const AffineIV& iv = p.iv;
    const AffineIV& ik = p.ivK;

    // L: unit-step `<`, the shape widenLoop widens; its body the inner loop and nothing that branches.
    if (iv.step != 1) declines.push_back("IV step " + std::to_string(iv.step) + " (outer-loop vectorization widens step 1)");
    if (iv.cmpKind != 0) declines.push_back("the latch is not an ascending < test");
    if (iv.latchInverted) declines.push_back("an inverted latch (Jcc exit; jmp header)");
    VReg stepped = NO_REG;
    checkSteppedLatch(L, iv, declines, p.latchCmp, stepped);
    if (resolveCopy(L, iv.cmpLhs) != stepped) declines.push_back("the latch does not test the stepped IV");
    if (iv.cmpWidth != 1 && iv.cmpWidth != 2 && iv.cmpWidth != 4 && iv.cmpWidth != 8)
        declines.push_back("the latch compare has no width");
    // K: a unit-step count whose bounds are the same for every lane.
    if (ik.step != 1 || (ik.cmpKind != 0 && ik.cmpKind != 1) || ik.latchInverted)
        declines.push_back("the inner loop is not an ascending unit-step count");
    if (ik.cmpWidth != 1 && ik.cmpWidth != 2 && ik.cmpWidth != 4 && ik.cmpWidth != 8)
        declines.push_back("the inner latch compare has no width");
    auto outsideL = [&](VReg v) {
        auto d = defBlk.find(v);
        return d == defBlk.end() || !L->contains(d->second);
    };
    if (!ik.boundIsConst && !outsideL(ik.boundReg))
        declines.push_back("the inner bound is computed inside the outer loop");
    if (!ik.initIsConst && !outsideL(ik.ivInit))
        declines.push_back("the inner start is computed inside the outer loop");
    // The shape: L's header falls into K, K exits into L's latch -- or, a range-for's, the
    // header guards K's first test (to L's latch when K would not run) through a preheader
    // that only jumps into K. A guard unswitched out of L leaves that header jumping into the
    // preheader alone (`decided`): K runs on every trip of L.
    CFGBlock* H = iv.header;
    CFGBlock* LL = iv.latch;
    CFGBlock* KP = ik.preheader;
    const bool decided = H->successors.size() == 1 && H->successors[0] == KP;
    auto jumpsOnly = [](const CFGBlock* B) {
        for (const Instruction& in : B->irBlock->instructions)
            if (in.op != OpRegistry::NOP && in.op != Op::X86_JMP) return false;
        return true;
    };
    // Each way the shape can fail, named with its blocks: the decline must say which.
    std::string shapeWhy;
    auto why = [&](const std::string& s) {
        if (shapeWhy.empty()) shapeWhy = s;
        return false;
    };
    const std::string blocksL = std::to_string(L->blocks.size()), blocksK = std::to_string(K->blocks.size());
    const bool direct = KP == H && (H->successors.size() == 1 && H->successors[0] == ik.header
                                        ? (L->blocks.size() == K->blocks.size() + 2 ||
                                           why("the header falls into the inner loop, but the outer loop has " +
                                               blocksL + " blocks for the inner loop's " + blocksK + " (+2 wanted)"))
                                        : why("the inner preheader is the header, which does not fall into " +
                                              blockId(ik.header)));
    const bool guarded = !direct && KP && KP != H &&
        (!L->contains(KP) ? why("the inner preheader " + blockId(KP) + " is outside the outer loop")
         : KP->predecessors.size() != 1 || KP->predecessors[0] != H
             ? why("the inner preheader " + blockId(KP) + " is entered from more than the header")
         : KP->successors.size() != 1 || KP->successors[0] != ik.header
             ? why("the inner preheader " + blockId(KP) + " does not go only into " + blockId(ik.header))
         : !jumpsOnly(KP) ? why("the inner preheader " + blockId(KP) + " does more than jump")
         : !decided && (H->successors.size() != 2 || (H->successors[0] != LL && H->successors[1] != LL))
             ? why("the header " + blockId(H) + " does not branch to the inner preheader and the latch " + blockId(LL))
         : L->blocks.size() != K->blocks.size() + 3
             ? why("the guarded outer loop has " + blocksL + " blocks for the inner loop's " + blocksK + " (+3 wanted)")
             : true);
    if (H == LL) declines.push_back("not one header, the inner loop, one latch: the header is the latch");
    else if (ik.exit != LL)
        declines.push_back("not one header, the inner loop, one latch: the inner loop exits to " +
                           (ik.exit ? blockId(ik.exit) : std::string("nowhere")) + ", not the latch " + blockId(LL));
    else if (!direct && !guarded)
        declines.push_back("not one header, the inner loop, one latch: " + shapeWhy);
    if (K->blocks.size() > 2 || (ik.latch != ik.header && ik.header->successors.size() != 1))
        declines.push_back("the inner loop is not one straight-line body");
    if (!declines.empty()) return p;
    if (guarded && !decided) {
        // The guard's compare: the instruction before the header's first terminator.
        const InstrVec& hi = H->irBlock->instructions;
        size_t t = 0;
        while (t < hi.size() && !isBlockTerminator(hi[t].op)) ++t;
        p.guardCmp = t > 0 && t < hi.size() ? &hi[t - 1] : nullptr;
        if (!p.guardCmp || (p.guardCmp->op != Op::CMP_RR && p.guardCmp->op != Op::CMP_RI)) {
            declines.push_back("the guard of the inner loop is not a compare before the header's branch (" +
                               (p.guardCmp ? renderInstr(*p.guardCmp) : std::string("nothing")) + ")");
            return p;
        }
    }
    p.blocks = {H};
    if (guarded) p.blocks.push_back(KP);
    p.blocks.push_back(ik.header);
    if (ik.latch != ik.header) p.blocks.push_back(ik.latch);
    p.blocks.push_back(LL);
    const Instruction* innerCmp = latchIvCompare(K, ik.latch->irBlock, ik.ivStepped);
    if (!innerCmp) { declines.push_back("the inner latch does not compare its stepped IV"); return p; }
    p.innerCmp = innerCmp;

    // Nothing L defines is read after it.
    if (const std::vector<VecReadSite> out = readsOutside(mentions, L, false); !out.empty()) {
        declines.push_back("a value live out of the loop (v" + std::to_string(static_cast<int>(out.front().v.num())) +
                           ", read in " + blockId(out.front().blk) + ")");
        return p;
    }

    // The lanes: everything that depends on L's IV.
    p.varying.insert(iv.ivPhiResult);
    for (bool grew = true; grew;) {
        grew = false;
        for (CFGBlock* B : p.blocks)
            for (const Instruction& in : B->irBlock->instructions) {
                const VReg d = InstrAccess::getDef(in);
                if (d == NO_REG || p.varying.count(d)) continue;
                VRegList uses;
                InstrAccess::getUses(in, uses);
                for (VReg u : uses)
                    if (p.varying.count(u)) { p.varying.insert(d); grew = true; break; }
            }
    }

    // Phis: L's header only its IV; K's header its IV (the same for every lane) and
    // carried FP values (a vector each when they vary: one reduction per lane).
    for (const Instruction& in : H->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) break;
        if (in.rd != iv.ivPhiResult) declines.push_back("a value carried by the outer loop");
    }
    int reductions = 0;     // FP values K carries per lane
    for (const Instruction& in : ik.header->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) break;
        if (in.rd == ik.ivPhiResult) {
            if (p.varying.count(in.rd)) declines.push_back("the inner IV differs per lane");
        } else if (p.varying.count(in.rd)) {
            if (fn.typeOf(in.rd).xmm) ++reductions;
            else declines.push_back("an integer value carried per lane (v" + std::to_string(static_cast<int>(in.rd.num())) + ")");
        }
    }

    // The body.
    bool sawF64 = false, sawF32 = false, sawLaneData = false;
    for (CFGBlock* B : p.blocks) {
        for (const Instruction& in : B->irBlock->instructions) {
            if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP || isBlockTerminator(in.op) ||
                &in == p.latchCmp || &in == innerCmp || &in == p.guardCmp)
                continue;
            if (InstrAccess::entersOtherCode(in.op)) {
                declines.push_back(std::string("a call or other code entry (") + opToString(in.op) + ")");
                continue;
            }
            const bool ld = isMemLoad(in.op), st = isMemStore(in.op);
            if (InstrAccess::hasSideEffects(in.op) && !st) {
                declines.push_back("a side-effecting op (" + renderInstr(in) + ")");
                continue;
            }
            const bool fp = in.isFPOp() || (in.rd != NO_REG && fn.typeOf(in.rd).xmm);
            VRegList uses;
            InstrAccess::getUses(in, uses);
            bool varyingFpUse = false, varyingIntUse = false;
            for (VReg u : uses)
                if (p.varying.count(u)) (fn.typeOf(u).xmm ? varyingFpUse : varyingIntUse) = true;
            if (ld || st) {
                const bool addrVaries = p.varying.count(memBaseReg(in)) || p.varying.count(memIndexReg(in));
                NestAccess a;
                a.in = &in;
                a.store = st;
                a.addr = sev.getAccessAddr(in);
                const VecElem el = elemOf(in.op);
                a.bytes = elemBytes(el, in);
                if (!a.addr || a.bytes <= 0) {
                    declines.push_back("an access with no address (" + renderInstr(in) + ")");
                    continue;
                }
                if (st && !addrVaries) {
                    declines.push_back("a store to one address for every lane (" + renderInstr(in) + ")");
                    continue;
                }
                if (ld && !addrVaries && in.rd != NO_REG && fn.typeOf(in.rd).xmm &&
                    in.op != Op::MOVSD_RM && in.op != Op::MOVSS_RM) {
                    declines.push_back("a uniform FP load with no broadcast form (" + renderInstr(in) + ")");
                    continue;
                }
                if (addrVaries) {
                    if (!isPlainFpMove(in.op)) {
                        declines.push_back("a per-lane access that is not an FP load or store (" + renderInstr(in) + ")");
                        continue;
                    }
                    int64_t stride = 0;
                    if (!leavesOutside(a.addr, L, defBlk, defIns, 0)) {
                        declines.push_back("a per-lane address with a leaf the outer loop computes (" +
                                           renderInstr(in) + ")");
                        continue;
                    }
                    if (sev.strideInLoop(a.addr, L, stride) && stride == a.bytes) {
                        a.stepL = sev.getConstant(stride);
                    } else {
                        // One element a K iteration, an invariant step a lane -- a transpose.
                        static const bool transpose = kLoopVecTranspose.asBool();
                        int64_t strideK = 0;
                        const Scev* stepL = sev.isLinearIn(a.addr, L) ? sev.stepIn(a.addr, L) : nullptr;
                        const bool strideKnown = sev.strideInLoop(a.addr, K, strideK);
                        const char* notTransposed =
                            !transpose ? "loop-vectorize-transpose is off"
                            : !stepL ? "not linear in the outer loop"
                            : ScalarEvolution::mentionsLoop(stepL, L) || ScalarEvolution::mentionsLoop(stepL, K)
                                ? "its outer step varies in the nest"
                            : !exp.canExpand(stepL, iv.preheader) ? "its outer step does not expand at the preheader"
                            : !strideKnown ? "no constant stride in the inner loop"
                            : strideK != a.bytes ? "the inner stride is not one element"
                            : nullptr;
                        if (notTransposed) {
                            declines.push_back("a per-lane address not one element a lane, nor transposed: " +
                                               std::string(notTransposed) + " (" + renderInstr(in) + ": " +
                                               sev.str(a.addr) + (strideKnown ? ", inner stride " +
                                               std::to_string(strideK) : std::string()) + ")");
                            continue;
                        }
                        a.transposed = true;
                        a.stepL = stepL;
                        p.transposed = true;
                        p.notes.push_back("transposed: " + renderInstr(in) + ", a lane " + sev.str(stepL) +
                                          " bytes on, an inner iteration " + std::to_string(strideK));
                    }
                    if (st) {
                        a.stepK = sev.isLinearIn(a.addr, K) ? sev.stepIn(a.addr, K) : nullptr;
                        if (!a.stepK || ScalarEvolution::mentionsLoop(a.stepK, L) ||
                            ScalarEvolution::mentionsLoop(a.stepK, K) || !exp.canExpand(a.stepK, iv.preheader)) {
                            declines.push_back("a per-lane store not linear in the inner loop (" + renderInstr(in) + ")");
                            continue;
                        }
                    }
                    sawLaneData = true;
                }
                // Every FP access sets the lane type, a uniform one too: it is broadcast.
                if (isPlainFpMove(in.op)) {
                    if (el == VecElem::F64) sawF64 = true;
                    if (el == VecElem::F32) sawF32 = true;
                }
                p.accesses.push_back(a);
                continue;
            }
            // EVERY FP value of the nest is a vector there, a uniform one broadcast: one legacy
            // SSE op among the ymm ops costs a state transition per execution -- naive's
            // scalar `movsd` of A[i*n + k] in the inner loop ran it 35x slower than scalar.
            (void)varyingFpUse;
            bool fpUseInL = false;
            for (VReg u : uses)
                if (fn.typeOf(u).xmm && !outsideL(u)) fpUseInL = true;
            if (!fp && fpUseInL) {
                declines.push_back("an FP value leaves the FP registers (" + renderInstr(in) + ")");
                continue;
            }
            if (fp && varyingIntUse) {
                declines.push_back("an FP value made from a lane's integer (" + renderInstr(in) + ")");
                continue;
            }
            // A GPR's bits moved into an XMM (a uniform constant: acc's 0.0) stays scalar,
            // VEX-encoded, broadcast where a vector reads it.
            const bool gprToXmm = in.op == Op::MOVQ_XR || in.op == Op::MOVD_XR;
            if (fp && in.rd != NO_REG && !isFpRegMove(in.op) && in.op != Op::COPY && !gprToXmm &&
                packedOf(in.op) == OpRegistry::NOP)
                declines.push_back("an FP op with no packed form (" + renderInstr(in) + ")");
        }
    }
    if (sawF64 && sawF32) declines.push_back("mixed f32 and f64 data");
    if (!sawLaneData) declines.push_back("no per-lane FP data (nothing to widen)");
    // A transposed nest runs K in chunks of VF copies: a value K carries (other than its IV) would thread
    // through the copies, which this build does not do.
    if (p.transposed) {
        for (const Instruction& in : ik.header->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) break;
            if (in.rd != ik.ivPhiResult)
                declines.push_back("a value the inner loop carries, in a transposing nest (v" +
                                   std::to_string(static_cast<int>(in.rd.num())) + ")");
        }
        for (const Instruction& in : LL->irBlock->instructions)
            if (in.op == OpRegistry::PHI)
                declines.push_back("a phi at the outer latch, in a transposing nest (" + renderInstr(in) + ")");
    }
    // A store that moves with K is written by every lane at every K iteration: checked at
    // entry to touch each address once, since the vector nest reorders those writes.
    for (size_t i = 0; i < p.accesses.size(); ++i) {
        const NestAccess& a = p.accesses[i];
        if (!a.store || !a.stepK) continue;
        if (ScalarEvolution::isConstant(a.stepK) && a.stepK->constVal == 0) continue;
        p.injective.push_back(i);
    }
    if (!p.injective.empty()) {
        p.tripK = sev.getAdd({lastIteration(sev, ik), sev.getConstant(1)}, 0, true);
        if (!exp.canExpand(p.tripK, iv.preheader)) declines.push_back("the inner trip does not expand at the preheader");
    }
    p.f64 = !sawF32;
    for (CFGBlock* B : p.blocks)
        for (const Instruction& in : B->irBlock->instructions) declineOtherWidthFpOp(in, p.f64, declines);
    if (!declines.empty()) return p;

    // The width: a zmm at a 512-bit target where every packed op the clone makes has a 512-bit
    // (EVEX) form; the transposes, lane assembly and extraction have both widths.
    if (remainder) {
        p.notes.push_back("256 bits, one vector an iteration: the remainder of a zmm nest");
    } else if (targetIsa().vectorBits >= 512) {
        std::string narrow;
        for (CFGBlock* B : p.blocks)
            for (const Instruction& in : B->irBlock->instructions) {
                const Op packed = packedOf(in.op);
                if (packed == OpRegistry::NOP || !narrow.empty()) continue;
                if (!hasZmmForm(packed)) narrow = renderInstr(in) + " has no 512-bit packed form";
            }
        // A constant trip under a zmm's lanes runs no zmm iteration: its remainder nest would
        // do all the work (a 4x4 block's rows at eight doubles a vector).
        const int64_t zmmLanes = static_cast<int64_t>(kMaxVecBytes / (p.f64 ? 8 : 4));
        if (const int64_t trip = constantTrip(p.iv); narrow.empty() && trip >= 0 && trip < zmmLanes)
            narrow = "a constant trip of " + std::to_string(trip) + ", under one zmm of " + std::to_string(zmmLanes);
        if (narrow.empty()) p.vecBytes = static_cast<uint8_t>(kMaxVecBytes);
        else p.notes.push_back("256 bits: " + narrow);
    }
    p.vf = p.vecBytes / (p.f64 ? 8 : 4);

    // Interleave: a reduction K carries per lane is one add chain per vector, latency-bound;
    // `ic` vectors of L's IV at once are `ic` independent chains, the uniform loads and the
    // address arithmetic shared. Each chain holds its accumulator and a product across K, in
    // the registers a few uniform values leave: the sixteen a ymm nest's VEX ops can name, or
    // at zmm, every op EVEX, the whole file.
    static const int icFlag = static_cast<int>(kLoopVecInterleave.asInt());
    if (icFlag != 1 && icFlag != 2 && icFlag != 4 && icFlag != 8)
        throw std::invalid_argument("loop-vectorize-interleave must be 1, 2, 4 or 8, not " +
                                    std::to_string(icFlag));
    if (reductions > 0 && !remainder) {
        const int regs = static_cast<int>(p.vecBytes == kMaxVecBytes ? allocatableXmmCount() : xmmPressureBudget());
        p.ic = icFlag;
        while (p.ic > 1 && 2 * reductions * p.ic > regs - 4) p.ic /= 2;
    }

    // The range check: every store against every other access whose address differs.
    const Scev* tL = lastIteration(sev, iv);
    const Scev* tK = lastIteration(sev, ik);
    for (NestAccess& a : p.accesses) {
        for (const Scev* l : {sev.getConstant(0), tL})
            for (const Scev* k : {sev.getConstant(0), tK}) {
                const Scev* atK = sev.atIteration(a.addr, K, k);
                const Scev* c = atK ? sev.atIteration(atK, L, l) : nullptr;
                if (!c || ScalarEvolution::mentionsLoop(c, L) || ScalarEvolution::mentionsLoop(c, K) ||
                    !exp.canExpand(c, iv.preheader)) {
                    declines.push_back("an address with no corner at the preheader (" + renderInstr(*a.in) + ")");
                    return p;
                }
                a.corners.push_back(c);
            }
    }
    for (size_t i = 0; i < p.accesses.size(); ++i)
        for (size_t j = i + 1; j < p.accesses.size(); ++j) {
            const NestAccess& a = p.accesses[i];
            const NestAccess& b = p.accesses[j];
            if (!a.store && !b.store) continue;
            if (accessesDisjoint(*a.in, *b.in, L, memorySsa)) continue;
            if (a.addr == b.addr) continue;    // one element, each lane its own, in order
            p.checks.push_back({i, j});
        }
    size_t transposedN = 0;
    for (const NestAccess& a : p.accesses) transposedN += a.transposed ? 1 : 0;
    p.notes.push_back("outer loop over " + blockId(ik.header) + ", " +
                      std::to_string(p.accesses.size()) + " access(es), " +
                      std::to_string(p.checks.size()) + " range check(s), " +
                      std::to_string(p.injective.size()) + " one-write check(s)" +
                      (transposedN ? ", " + std::to_string(transposedN) + " transposed" : std::string()));
    return p;
}

static void reportOuterPlan(const Function& fn, const OuterPlan& p) {
    LoopVecReport report{fn.name.c_str(), blockId(p.L->header), LoopVecVerdict::Decline, 0, p.declines, {}, p.notes};
    std::string verdict = "DECLINE (outer)";
    if (p.declines.empty()) {
        report.verdict = p.checks.empty() ? LoopVecVerdict::Widen : LoopVecVerdict::WidenWithCheck;
        report.vf = p.vf;
        verdict = std::string(p.checks.empty() ? "WIDEN-OUTER " : "WIDEN-OUTER-WITH-CHECK ") +
                  (p.f64 ? "f64" : "f32") + " VF " + std::to_string(p.vf) + " x IC " + std::to_string(p.ic);
    }
    {
        std::lock_guard<std::mutex> lock(g_loopVecReportsMu);
        g_loopVecReports.push_back(std::move(report));
    }
    std::string out = "[LoopVec] " + std::string(fn.name.c_str()) + " " + blockId(p.L->header) +
                      ": " + verdict + "\n";
    for (const std::string& r : p.declines) out += "[LoopVec]     decline: " + r + "\n";
    for (const std::string& n : p.notes)    out += "[LoopVec]     note: " + n + "\n";
    fputs(out.c_str(), stderr);
}

// The state widenOuterLoop's phases share: the nest's new blocks, the value maps of the
// clone, and the widths its steps use.
struct OuterWidenRun {
    CFG& cfg;
    ScevExpander& exp;
    const OuterPlan& p;
    const OuterExpanded& x;
    const bool cleanUpper;
    std::vector<PhiFixup>& fixups;

    OuterWidenRun(CFG& cfg_, ScevExpander& exp_, const OuterPlan& p_, const OuterExpanded& x_, bool cleanUpper_,
                  std::vector<PhiFixup>& fixups_)
        : cfg(cfg_), exp(exp_), p(p_), x(x_), cleanUpper(cleanUpper_), fixups(fixups_) {}

    const AffineIV& iv = p.iv;
    const Function& fn = *cfg.function;
    BasicBlock* H = iv.header->irBlock;
    BasicBlock* P = iv.preheader->irBlock;
    BasicBlock* E = iv.exit->irBlock;
    std::vector<BasicBlock*> vcs{};
    BasicBlock* VC0 = nullptr;
    BasicBlock* VP = nullptr;
    FlatMap<const BasicBlock*, BasicBlock*> bmap{};
    BasicBlock* VH = nullptr;
    BasicBlock* VLL = nullptr;
    BasicBlock* VM = nullptr;
    BasicBlock* SP = nullptr;
    VReg trip = NO_REG;
    VReg vtrip = NO_REG;
    int64_t vtripConst = -1;   // VectorTrip's
    int step = 0;

    // The clone. `M` maps every value to its counterpart -- a per-lane vector to copy 0's;
    // `MV[c]` holds copy c's (c >= 1) of each per-lane vector, `rep` names those. Copy c
    // covers L's iterations c*VF .. c*VF + VF-1 of the vector iteration: its accesses are
    // copy 0's moved by c vectors (the stride in L is one element, planOuterLoop proved).
    VRegMap<VReg> M{};
    std::vector<VRegMap<VReg>> MV = std::vector<VRegMap<VReg>>(static_cast<size_t>(p.ic));
    VRegSet vec{}, rep{};
    std::map<std::pair<VReg, const BasicBlock*>, VReg> bcast{};   // (uniform value, block) -> broadcast
    InstrVec ph{};
    const uint8_t W = p.vecBytes;
    VReg vj = NO_REG;
    VReg vnext = NO_REG;
    VReg vend = NO_REG;
    uint8_t ivSize = 8;
    const size_t copies = static_cast<size_t>(p.ic);
    struct PendingPhi {
        BasicBlock* nb = nullptr;
        size_t idx = 0;
        const Instruction* orig = nullptr;
        CFGBlock* ob = nullptr;
        bool vector = false;
        size_t copy = 0;
    };
    std::vector<PendingPhi> phis{};

    void makeBlocks();
    void emitEntryCheck();
    std::pair<VReg, VReg> rangeOf(InstrVec& out, size_t a);
    void emitRangeChecks();
    void emitOneWriteChecks();
    void initClone();
    bool outsideL(VReg v);
    VReg vectorOf(VReg u, size_t c, const BasicBlock* at, InstrVec& out);
    void bind(VReg d, size_t c, VReg v, bool perLane);
    Instruction moved(Instruction in, size_t c);
    void cloneOne(const Instruction& in, BasicBlock* nb, InstrVec& out);
    void cloneIvPhi(const Instruction& in, BasicBlock* nb, InstrVec& out);
    void cloneTerminator(const Instruction& in, InstrVec& out);
    void emitLatchTail(InstrVec& out);
    void cloneBlocks();
    // Transposed: L's header, K as a chunk loop of VF copies and a one-at-a-time remainder, L's latch.
    BasicBlock* KCP = nullptr;    // K's trip, the chunk trip; none -> KRP
    BasicBlock* KC = nullptr;     // the chunk loop
    BasicBlock* KRP = nullptr;    // a remainder? -> KR, else L's latch
    BasicBlock* KR = nullptr;     // the remainder loop
    std::vector<std::vector<VReg>> laneOff{};   // per access: lane l's byte offset (l >= 1)
    VReg laneAddr(const Instruction& in, InstrVec& out);
    RegAddr laneAt(VReg ea, size_t a, size_t lane) const;
    void cloneTransposed();
    void closePhis();
    void emitTail();
};

void OuterWidenRun::makeBlocks() {
    recordPhiFixups({iv.header, iv.exit}, "loopvec-outer-snapshot", fixups);

    VC0 = cfgMakeBlock(cfg, "vec.outer.check").ir;
    vcs.push_back(VC0);
    for (size_t k = 0; k < p.checks.size(); ++k) {
        vcs.push_back(cfgMakeBlock(cfg, "vec.outer.range").ir);
        vcs.push_back(cfgMakeBlock(cfg, "vec.outer.range").ir);
    }
    for (size_t k = 0; k < p.injective.size(); ++k) {
        vcs.push_back(cfgMakeBlock(cfg, "vec.outer.once").ir);
        vcs.push_back(cfgMakeBlock(cfg, "vec.outer.once").ir);
    }
    VP = cfgMakeBlock(cfg, "vec.outer.ph").ir;
    if (p.transposed) {
        KCP = cfgMakeBlock(cfg, "vec.outer.kchunk.ph").ir;
        KC = cfgMakeBlock(cfg, "vec.outer.kchunk").ir;
        KRP = cfgMakeBlock(cfg, "vec.outer.krem.ph").ir;
        KR = cfgMakeBlock(cfg, "vec.outer.krem").ir;
    }
    for (CFGBlock* B : p.blocks) {
        // Transposed: K becomes KCP .. KR; what entered K enters KCP -- a guarded nest's jump-only
        // preheader, or (the direct shape, whose preheader IS L's header, which keeps its own
        // clone) K's header.
        const bool direct = p.ivK.preheader == iv.header;
        if (p.transposed && (direct ? B == p.ivK.header : B == p.ivK.preheader)) {
            bmap[B->irBlock] = KCP;
            continue;
        }
        if (p.transposed && p.K->contains(B)) continue;
        bmap[B->irBlock] = cfgMakeBlock(cfg, "vec.outer.body").ir;
    }
    VH = bmap.at(H);
    VLL = bmap.at(iv.latch->irBlock);
    VM = cfgMakeBlock(cfg, "vec.outer.middle").ir;
    SP = cfgMakeBlock(cfg, "vec.outer.scalar.ph").ir;

    for (Instruction& in : P->instructions)
        if (in.targetBlock() == H) in.setTargetBlock(vcs[0]);
}

void OuterWidenRun::emitEntryCheck() {
    // VC0.
    VReg bound = iv.boundReg;
    if (iv.boundIsConst) {
        bound = exp.mint();
        VC0->instructions.push_back(Instr::mov_ri(bound, iv.boundConst));
    }
    step = p.vf * p.ic;
    const VectorTrip vt = emitVectorTrip(exp, iv, bound, step, false, false, VC0->instructions);
    trip = vt.trip;
    vtrip = vt.vtrip;
    vtripConst = vt.vtripConst;
    if (vtripConst <= 0) {   // a constant vector trip runs
        VC0->instructions.push_back(Instr::cmp_ri(vtrip, 0));
        VC0->instructions.push_back(Instr::je(SP));
    }
    VC0->instructions.push_back(Instr::jmp(vcs.size() > 1 ? vcs[1] : VP));
}

// VCk: [lo, hi) of each access over the nest, unsigned; disjoint when one ends at or
// before the other starts.
std::pair<VReg, VReg> OuterWidenRun::rangeOf(InstrVec& out, size_t a) {
    const std::vector<VReg>& c = x.corners[a];
    VReg lo = c[0], hi = c[0];
    for (size_t i = 1; i < c.size(); ++i) {
        const VReg nlo = exp.mint(), nhi = exp.mint();
        out.push_back(Instr::cmp_rr(lo, c[i]));
        Instruction mn{Op::CMOVA_RR};   // lo > c ? c : lo
        mn.rd = nlo; mn.rs1 = lo; mn.rs2 = c[i];
        out.push_back(mn);
        out.push_back(Instr::cmp_rr(hi, c[i]));
        Instruction mx{Op::CMOVB_RR};   // hi < c ? c : hi
        mx.rd = nhi; mx.rs1 = hi; mx.rs2 = c[i];
        out.push_back(mx);
        lo = nlo;
        hi = nhi;
    }
    const VReg end = exp.mint();
    out.push_back(Instr::add_ri(end, hi, p.accesses[a].bytes));
    return {lo, end};
}

void OuterWidenRun::emitRangeChecks() {
    for (size_t k = 0; k < p.checks.size(); ++k) {
        BasicBlock* B1 = vcs[1 + 2 * k];
        BasicBlock* B2 = vcs[2 + 2 * k];
        BasicBlock* next = 3 + 2 * k < vcs.size() ? vcs[3 + 2 * k] : VP;
        const auto [loA, endA] = rangeOf(B1->instructions, p.checks[k].first);
        const auto [loB, endB] = rangeOf(B1->instructions, p.checks[k].second);
        B1->instructions.push_back(Instr::cmp_rr(endA, loB));
        B1->instructions.push_back(Instr::jbe(next));
        B1->instructions.push_back(Instr::jmp(B2));
        B2->instructions.push_back(Instr::cmp_rr(endB, loA));
        B2->instructions.push_back(Instr::jbe(next));
        B2->instructions.push_back(Instr::jmp(SP));
    }
}

// VOk: a store moving with K writes each address once over the nest when its K rows do not
// overlap (|stepK| >= L's trip * |stepL|) or its L columns do not (|stepL| >= K's trip *
// |stepK|); else the scalar nest, whose write order the vector nest would change.
void OuterWidenRun::emitOneWriteChecks() {
    const size_t base = 1 + 2 * p.checks.size();
    for (size_t k = 0; k < p.injective.size(); ++k) {
        const size_t a = p.injective[k];
        BasicBlock* B1 = vcs[base + 2 * k];
        BasicBlock* B2 = vcs[base + 2 * k + 1];
        BasicBlock* next = base + 2 * k + 2 < vcs.size() ? vcs[base + 2 * k + 2] : VP;
        auto absOf = [&](VReg s) {
            const VReg zero = exp.mint(), neg = exp.mint(), r = exp.mint();
            B1->instructions.push_back(Instr::mov_ri(zero, 0));
            B1->instructions.push_back(Instr::sub_rr(neg, zero, s));
            B1->instructions.push_back(Instr::cmp_ri(s, 0));
            Instruction m{Op::CMOVL_RR};   // s < 0 ? -s : s
            m.rd = r; m.rs1 = s; m.rs2 = neg;
            B1->instructions.push_back(m);
            return r;
        };
        const VReg aL = absOf(x.stepL[a]);
        const VReg aK = absOf(x.stepK[a]);
        const VReg rowsL = exp.mint();
        B1->instructions.push_back(Instr::imul_rr(rowsL, trip, aL));
        B1->instructions.push_back(Instr::cmp_rr(aK, rowsL));
        B1->instructions.push_back(Instr::jae(next));
        B1->instructions.push_back(Instr::jmp(B2));
        const VReg rowsK = exp.mint();
        B2->instructions.push_back(Instr::imul_rr(rowsK, x.tripK, aK));
        B2->instructions.push_back(Instr::cmp_rr(aL, rowsK));
        B2->instructions.push_back(Instr::jae(next));
        B2->instructions.push_back(Instr::jmp(SP));
    }
}

void OuterWidenRun::initClone() {
    vj = exp.mintLike(iv.ivPhiResult);
    vnext = exp.mintLike(iv.ivPhiResult);
    vend = exp.mintLike(iv.ivPhiResult);
    M[iv.ivPhiResult] = vj;
    // The IV's arithmetic width: its step's, as widenLoop reads it.
    ivSize = (iv.advance && iv.advanceIdx >= 0)
        ? iv.advance->irBlock->instructions[static_cast<size_t>(iv.advanceIdx)].size : 8;
}

bool OuterWidenRun::outsideL(VReg v) {
    for (CFGBlock* B : p.blocks)
        for (const Instruction& in : B->irBlock->instructions)
            if (InstrAccess::getDef(in) == v) return false;
    return true;
}

// `u` as copy c's vector where block `at` (its instructions `out`) reads it; a uniform
// value is one vector every copy shares.
VReg OuterWidenRun::vectorOf(VReg u, size_t c, const BasicBlock* at, InstrVec& out) {
    if (rep.count(u)) return c == 0 ? M.at(u) : MV[c].at(u);
    if (vec.count(u)) return M.at(u);
    const bool hoist = outsideL(u);
    const BasicBlock* where = hoist ? VP : at;
    auto key = std::make_pair(u, where);
    if (auto it = bcast.find(key); it != bcast.end()) return it->second;
    // A GPR value moved across first (WidenRun::vectorOf's rule: the value's class decides).
    const VReg src = M.count(u) ? M.at(u) : u;
    const VReg b = splatOf(exp, hoist ? ph : out, p.f64 ? 8 : 4, !InstrAccess::isXmmVirtual(src, &fn), src, W);
    bcast.emplace(key, b);
    return b;
}

// Record `d`'s counterpart for copy c, a per-lane vector when `perLane`.
void OuterWidenRun::bind(VReg d, size_t c, VReg v, bool perLane) {
    vec.insert(d);
    if (perLane) rep.insert(d);
    (c == 0 ? M : MV[c])[d] = v;
}

// A per-lane access of copy c: copy 0's address, c vectors on.
Instruction OuterWidenRun::moved(Instruction in, size_t c) {
    OpndAddr* a = in.operandIf<OpndAddr>();   // a per-lane address is in registers
    if (!a) throw std::logic_error("widenOuterLoop: a per-lane access not a register address: " + renderInstr(in));
    const int64_t d = static_cast<int64_t>(a->disp) + static_cast<int64_t>(c) * W;
    if (d > INT32_MAX)
        throw std::logic_error("widenOuterLoop: an interleaved access's displacement overflows: " +
                               renderInstr(in));
    a->disp = static_cast<int32_t>(d);
    return in;
}

// One of the nest's instructions -- not a phi, a terminator or a latch's compare -- into
// block `nb`: a per-lane access as IC packed moves, a uniform FP load as a broadcast, integer
// code once (lane 0's), every FP value a vector.
void OuterWidenRun::cloneOne(const Instruction& in, BasicBlock* nb, InstrVec& out) {
    const bool fp = in.isFPOp() || (in.rd != NO_REG && fn.typeOf(in.rd).xmm);
    const bool st = isMemStore(in.op), ld = isMemLoad(in.op);
    const bool addrVaries = (ld || st) &&
        (p.varying.count(memBaseReg(in)) || p.varying.count(memIndexReg(in)));
    if (addrVaries) {
        for (size_t k = 0; k < copies; ++k) {
            Instruction c = moved(cfgCloneRemap(in, M), k);
            c.op = packedMoveOf(in.op);
            c.size = W;
            c.setFieldTag(fieldTagOfWidth(c.fieldTag(), W));   // one access, W bytes of its iterations
            if (st) {
                c.rs1 = vectorOf(in.rs1, k, nb, out);
            } else {
                c.rd = exp.mintVector(W);
                bind(in.rd, k, c.rd, true);
            }
            out.push_back(c);
        }
        return;
    }
    if (ld && fp && in.rd != NO_REG) {          // a uniform FP load: broadcast from memory
        Instruction c = cfgCloneRemap(in, M);
        c.op = broadcastLoadOf(in.op);
        c.rd = exp.mintVector(W);
        c.size = W;
        M[in.rd] = c.rd;
        vec.insert(in.rd);
        out.push_back(c);
        return;
    }
    if (in.op == Op::MOVQ_XR || in.op == Op::MOVD_XR) {   // uniform bits into an XMM, VEX
        Instruction c = cfgCloneRemap(in, M);
        c.op = in.op == Op::MOVQ_XR ? Op::VMOVQ_XR : Op::VMOVD_XR;
        c.rd = exp.mintLike(in.rd);
        M[in.rd] = c.rd;
        out.push_back(c);
        return;
    }
    if (!fp || in.rd == NO_REG) {               // integer: uniform, or lane-0 arithmetic
        Instruction c = cfgCloneRemap(in, M);
        if (in.rd != NO_REG) {
            c.rd = exp.mintLike(in.rd);
            M[in.rd] = c.rd;
        }
        out.push_back(c);
        return;
    }
    const bool perLane = p.varying.count(in.rd) != 0;
    for (size_t k = 0; k < (perLane ? copies : 1); ++k) {
        if (isFpRegMove(in.op) || in.op == Op::COPY) {
            bind(in.rd, k, vectorOf(in.rs1, k, nb, out), perLane);
            continue;
        }
        const Instruction v = packedFpOp(in, exp.mintVector(W), [&](VReg u) { return vectorOf(u, k, nb, out); });
        bind(in.rd, k, v.rd, perLane);
        out.push_back(v);
    }
}

void OuterWidenRun::cloneBlocks() {
    for (CFGBlock* B : p.blocks) {
        BasicBlock* nb = bmap.at(B->irBlock);
        InstrVec& out = nb->instructions;
        const bool isLatch = B == iv.latch;
        for (const Instruction& in : B->irBlock->instructions) {
            if (in.op == OpRegistry::NOP) continue;
            if (in.op == OpRegistry::PHI) {
                if (in.rd == iv.ivPhiResult) {
                    cloneIvPhi(in, nb, out);
                    continue;
                }
                Instruction phi = in;
                phi.callArgs.clear();
                const bool v = fn.typeOf(in.rd).xmm;     // every FP value a vector here
                const bool perLane = v && p.varying.count(in.rd);
                for (size_t c = 0; c < (perLane ? copies : 1); ++c) {
                    Instruction cp = phi;
                    cp.rd = v ? exp.mintVector(W) : exp.mintLike(in.rd);
                    if (v) {
                        cp.size = W;
                        bind(in.rd, c, cp.rd, perLane);
                    } else {
                        M[in.rd] = cp.rd;
                    }
                    out.push_back(cp);
                    phis.push_back({nb, out.size() - 1, &in, B, v, c});
                }
                continue;
            }
            if (isLatch && (&in == p.latchCmp || isBlockTerminator(in.op))) continue;   // VLL's own
            if (isBlockTerminator(in.op)) {
                cloneTerminator(in, out);
                continue;
            }
            cloneOne(in, nb, out);
        }
        if (isLatch) emitLatchTail(out);
    }
}

// A branch of the nest onto the clone's blocks (bmap); one leaving the nest is a bug in the plan.
void OuterWidenRun::cloneTerminator(const Instruction& in, InstrVec& out) {
    Instruction t = cfgCloneRemap(in, M);
    auto it = bmap.find(t.targetBlock());
    if (t.targetBlock() && it == bmap.end())
        throw std::logic_error("widenOuterLoop: an exit outside the nest's latch: " + renderInstr(in));
    if (t.targetBlock()) t.setTargetBlock(it->second);
    out.push_back(t);
}

// L's IV phi as vj: VP's init, VLL's vnext.
void OuterWidenRun::cloneIvPhi(const Instruction& in, BasicBlock* nb, InstrVec& out) {
    Instruction phi = in;
    phi.callArgs.clear();
    phi.rd = vj;
    out.push_back(phi);
    addPhiFixup(fixups, nb, static_cast<int>(out.size() - 1), "loopvec-outer-vj", {{VP, iv.ivInit}, {VLL, vnext}});
}

// VLL's own step and test: VF * IC lanes on, back to VH while below vend.
void OuterWidenRun::emitLatchTail(InstrVec& out) {
    out.push_back(withSize(Instr::add_ri(vnext, vj, step), ivSize));
    out.push_back(withSize(Instr::cmp_rr(vnext, vend), p.latchCmp->size));
    out.push_back(iv.cmpSigned ? Instr::jl(VH) : Instr::jb(VH));
    out.push_back(Instr::jmp(VM));
}

// `in`'s address (copy remapped) in one register, the base each lane's offset is added to.
VReg OuterWidenRun::laneAddr(const Instruction& in, InstrVec& out) {
    const Instruction c = cfgCloneRemap(in, M);
    const MemOperand mo = memOperand(c);
    const RegAddr* ra = std::get_if<RegAddr>(&mo);
    if (!ra || ra->seg != 0)
        throw std::logic_error("widenOuterLoop: a transposed access not a plain register address: " + renderInstr(in));
    const VReg ea = exp.mint();
    out.push_back(ra->index == NO_REG ? Instr::lea_r(ea, ra->base, ra->disp)
                                      : Instr::lea_r_indexed(ea, ra->base, ra->index, ra->scale, ra->disp));
    return ea;
}

// Lane `lane` of transposed access `a` at base `ea`: lane l's elements start l * stepL on.
RegAddr OuterWidenRun::laneAt(VReg ea, size_t a, size_t lane) const {
    if (lane == 0) return RegAddr{ea, NO_REG, 0, 0, 0};
    return RegAddr{ea, laneOff.at(a).at(lane), 1, 0, 0};
}

// The nest with K as
//   VH  : L's header ; jmp KCP
//   KCP : ktrip, kvt = ktrip & -VF, kvend = init + kvt, kend = init + ktrip ; kvt == 0 -> KRP
//   KC  : vk ; VF copies of K's body at vk + j -- a transposed load VF vectors at copy 0,
//         transposed; a transposed store's VF values transposed and stored after copy VF-1 ;
//         vk + VF < kvend -> KC ; else KRP
//   KRP : kvt == ktrip -> VLL ; else KR
//   KR  : vr ; K's body once -- a transposed load VF scalars assembled, a store VF extracts ;
//         vr + 1 < kend -> KR ; else VLL
//   VLL : L's latch
void OuterWidenRun::cloneTransposed() {
    const AffineIV& ik = p.ivK;
    const size_t vf = static_cast<size_t>(p.vf);
    auto mapped = [&](VReg v) { return M.count(v) ? M.at(v) : v; };
    FlatMap<const Instruction*, size_t> accOf;
    laneOff.assign(p.accesses.size(), {});
    for (size_t a = 0; a < p.accesses.size(); ++a) {
        accOf[p.accesses[a].in] = a;
        if (!p.accesses[a].transposed) continue;
        laneOff[a].assign(vf, NO_REG);
        for (size_t l = 1; l < vf; ++l) {
            laneOff[a][l] = exp.mint();
            ph.push_back(Instr::imul_ri(laneOff[a][l], x.stepL[a], static_cast<int64_t>(l)));
        }
    }
    auto transposedAt = [&](const Instruction& in) -> const NestAccess* {
        auto it = accOf.find(&in);
        return it != accOf.end() && p.accesses[it->second].transposed ? &p.accesses[it->second] : nullptr;
    };
    const uint8_t ivKSize = (ik.advance && ik.advanceIdx >= 0)
        ? ik.advance->irBlock->instructions[static_cast<size_t>(ik.advanceIdx)].size : 8;
    std::vector<const CFGBlock*> kBlocks;
    for (CFGBlock* B : p.blocks)
        if (p.K->contains(B)) kBlocks.push_back(B);
    auto isKControl = [&](const Instruction& in) {
        return in.op == OpRegistry::PHI || in.op == OpRegistry::NOP || isBlockTerminator(in.op) || &in == p.innerCmp;
    };
    const Instruction& kPhi = ik.header->irBlock->instructions[static_cast<size_t>(ik.ivPhiIdx)];
    auto ivPhi = [&](BasicBlock* blk, VReg rd, std::vector<std::pair<BasicBlock*, VReg>> edges) {
        Instruction phi = kPhi;
        phi.callArgs.clear();
        phi.rd = rd;
        blk->instructions.push_back(phi);
        addPhiFixup(fixups, blk, static_cast<int>(blk->instructions.size() - 1), "loopvec-outer-k", std::move(edges));
    };
    auto packedAt = [&](const Instruction& in, const RegAddr& at) {
        Instruction c = cfgCloneRemap(in, M);
        c.op = packedMoveOf(in.op);
        c.size = W;
        setMemOperand(c, at);
        return c;
    };
    auto scalarAt = [&](const Instruction& in, const RegAddr& at) {
        Instruction c = cfgCloneRemap(in, M);
        c.op = in.op == Op::MOVSD_RM ? Op::VMOVSD_RM : in.op == Op::MOVSS_RM ? Op::VMOVSS_RM
             : in.op == Op::MOVSD_MR ? Op::VMOVSD_MR : Op::VMOVSS_MR;
        setMemOperand(c, at);
        return c;
    };

    // VH: L's header, then into K's chunks.
    for (const Instruction& in : H->instructions) {
        if (in.op == OpRegistry::NOP) continue;
        if (in.op == OpRegistry::PHI) {
            cloneIvPhi(in, VH, VH->instructions);   // planOuterLoop: L carries only its IV
            continue;
        }
        if (isBlockTerminator(in.op)) {
            cloneTerminator(in, VH->instructions);   // into KCP, or (a range-for's guard) VLL
            continue;
        }
        cloneOne(in, VH, VH->instructions);
    }

    // KCP: the trips, from K's bounds (defined outside L, or in L's header, cloned above).
    AffineIV kAt = ik;
    kAt.ivInit = mapped(ik.ivInit);
    VReg kbound = ik.boundIsConst ? NO_REG : mapped(ik.boundReg);
    if (ik.boundIsConst) {
        kbound = exp.mint();
        KCP->instructions.push_back(Instr::mov_ri(kbound, ik.boundConst));
    }
    const VectorTrip kt = emitVectorTrip(exp, kAt, kbound, p.vf, false, false, KCP->instructions);
    const VReg ktrip = kt.trip, kvt = kt.vtrip;
    const VReg kvend = exp.mintLike(ik.ivPhiResult), kend = exp.mintLike(ik.ivPhiResult);
    KCP->instructions.push_back(ivAfter(kvend, kAt, kvt, kt.vtripConst, false, ivKSize));
    KCP->instructions.push_back(ivAfter(kend, kAt, ktrip, kt.tripConst, false, ivKSize));
    KCP->instructions.push_back(Instr::cmp_ri(kvt, 0));
    KCP->instructions.push_back(Instr::je(KRP));
    KCP->instructions.push_back(Instr::jmp(KC));

    // KC: VF copies of K's body.
    const VReg vk = exp.mintLike(ik.ivPhiResult), vkNext = exp.mintLike(ik.ivPhiResult);
    ivPhi(KC, vk, {{KCP, kAt.ivInit}, {KC, vkNext}});
    struct Held {
        VReg ea = NO_REG;
        std::vector<VReg> vals;
    };
    FlatMap<const Instruction*, std::vector<VReg>> loaded;   // a transposed load's VF vectors
    FlatMap<const Instruction*, Held> held;                 // a transposed store's
    InstrVec& kc = KC->instructions;
    for (size_t j = 0; j < vf; ++j) {
        VReg kj = vk;
        if (j > 0) {
            kj = exp.mintLike(ik.ivPhiResult);
            kc.push_back(withSize(Instr::add_ri(kj, vk, static_cast<int64_t>(j)), ivKSize));
        }
        M[ik.ivPhiResult] = kj;
        // A broadcast made in an earlier copy may be of a value that moves with K.
        for (auto it = bcast.begin(); it != bcast.end();) it = it->first.second == KC ? bcast.erase(it) : std::next(it);
        for (const CFGBlock* B : kBlocks)
            for (const Instruction& in : B->irBlock->instructions) {
                if (isKControl(in)) continue;
                const NestAccess* t = transposedAt(in);
                if (!t) {
                    cloneOne(in, KC, kc);
                    continue;
                }
                const size_t a = accOf.at(&in);
                if (!t->store) {
                    if (j == 0) {
                        const VReg ea = laneAddr(in, kc);
                        std::vector<VReg> rows;
                        for (size_t l = 0; l < vf; ++l) {
                            Instruction c = packedAt(in, laneAt(ea, a, l));
                            c.rd = exp.mintVector(W);
                            kc.push_back(c);
                            rows.push_back(c.rd);
                        }
                        loaded[&in] = emitTranspose(rows, p.f64, W, exp.minter(), kc);
                    }
                    bind(in.rd, 0, loaded.at(&in)[j], true);
                    continue;
                }
                Held& h = held[&in];
                if (j == 0) h.ea = laneAddr(in, kc);
                h.vals.push_back(vectorOf(in.rs1, 0, KC, kc));
                if (j + 1 < vf) continue;
                const std::vector<VReg> cols = emitTranspose(h.vals, p.f64, W, exp.minter(), kc);
                for (size_t l = 0; l < vf; ++l) {
                    Instruction c = packedAt(in, laneAt(h.ea, a, l));
                    c.rs1 = cols[l];
                    kc.push_back(c);
                }
            }
    }
    kc.push_back(withSize(Instr::add_ri(vkNext, vk, p.vf), ivKSize));
    kc.push_back(withSize(Instr::cmp_rr(vkNext, kvend), p.innerCmp->size));
    kc.push_back(ik.cmpSigned ? Instr::jl(KC) : Instr::jb(KC));
    kc.push_back(Instr::jmp(KRP));

    // KRP, KR: the remainder, one K iteration at a time.
    KRP->instructions.push_back(Instr::cmp_rr(kvt, ktrip));
    KRP->instructions.push_back(Instr::je(VLL));
    KRP->instructions.push_back(Instr::jmp(KR));
    const VReg vr = exp.mintLike(ik.ivPhiResult), vrNext = exp.mintLike(ik.ivPhiResult);
    ivPhi(KR, vr, {{KRP, kvend}, {KR, vrNext}});
    M[ik.ivPhiResult] = vr;
    InstrVec& kr = KR->instructions;
    for (const CFGBlock* B : kBlocks)
        for (const Instruction& in : B->irBlock->instructions) {
            if (isKControl(in)) continue;
            const NestAccess* t = transposedAt(in);
            if (!t) {
                cloneOne(in, KR, kr);
                continue;
            }
            const size_t a = accOf.at(&in);
            const VReg ea = laneAddr(in, kr);
            if (!t->store) {
                std::vector<VReg> lanes;
                for (size_t l = 0; l < vf; ++l) {
                    Instruction c = scalarAt(in, laneAt(ea, a, l));
                    c.rd = exp.mintVector(kXmmBytes);
                    kr.push_back(c);
                    lanes.push_back(c.rd);
                }
                bind(in.rd, 0, emitAssembleLanes(lanes, p.f64, W, exp.minter(), kr), true);
                continue;
            }
            const VReg v = vectorOf(in.rs1, 0, KR, kr);
            for (size_t l = 0; l < vf; ++l) {
                Instruction c = scalarAt(in, laneAt(ea, a, l));
                c.rs1 = emitExtractLane(v, static_cast<int>(l), p.f64, W, exp.minter(), kr);
                kr.push_back(c);
            }
        }
    kr.push_back(withSize(Instr::add_ri(vrNext, vr, 1), ivKSize));
    kr.push_back(withSize(Instr::cmp_rr(vrNext, kend), p.innerCmp->size));
    kr.push_back(ik.cmpSigned ? Instr::jl(KR) : Instr::jb(KR));
    kr.push_back(Instr::jmp(VLL));

    // VLL: L's latch.
    for (const Instruction& in : iv.latch->irBlock->instructions) {
        if (in.op == OpRegistry::NOP || in.op == OpRegistry::PHI || &in == p.latchCmp || isBlockTerminator(in.op))
            continue;
        cloneOne(in, VLL, VLL->instructions);
    }
    emitLatchTail(VLL->instructions);
    CFG_DEBUG_PRINT("LoopVec", "%s transposed: %s -> chunk %s (%zu copies, %zu transposed load(s), %zu store(s)), "
                    "remainder %s, latch %s\n",
                    fn.name.c_str(), VH->label.c_str(), KC->label.c_str(), vf, loaded.size(), held.size(),
                    KR->label.c_str(), VLL->label.c_str());
}

void OuterWidenRun::closePhis() {
    // The cloned phis' edges, now that every value has its counterpart: a per-lane phi
    // takes a uniform incoming value as a broadcast, built at the end of that edge's block.
    for (const PendingPhi& pp : phis) {
        std::vector<std::pair<BasicBlock*, VReg>> edges;
        const auto& preds = pp.ob->predecessors;
        for (size_t k = 0; k < preds.size() && k < pp.orig->callArgs.size(); ++k) {
            auto it = bmap.find(preds[k]->irBlock);
            if (it == bmap.end())
                throw std::logic_error("widenOuterLoop: a cloned phi with an edge from outside the nest: " +
                                       renderInstr(*pp.orig));
            BasicBlock* nb = it->second;
            const VReg a = pp.orig->callArgs[k];
            VReg val = M.count(a) ? M.at(a) : a;
            if (rep.count(a)) {
                val = vectorOf(a, pp.copy, nb, nb->instructions);
            } else if (pp.vector && !vec.count(a)) {
                InstrVec tail;
                val = vectorOf(a, pp.copy, nb, tail);
                auto& ins = nb->instructions;
                ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(ins)),
                           tail.begin(), tail.end());
            }
            edges.push_back({nb, val});
        }
        addPhiFixup(fixups, pp.nb, static_cast<int>(pp.idx), "loopvec-outer-phi", std::move(edges));
    }
}

void OuterWidenRun::emitTail() {
    ph.push_back(ivAfter(vend, iv, vtrip, vtripConst, false, ivSize));
    ph.push_back(Instr::jmp(VH));
    VP->instructions = std::move(ph);

    // VM, the exit's phis, SP: as widenLoop's.
    if (cleanUpper) VM->instructions.push_back(Instruction{Op::VZEROUPPER});
    VM->instructions.push_back(Instr::cmp_rr(vtrip, trip));
    VM->instructions.push_back(Instr::je(E));
    VM->instructions.push_back(Instr::jmp(SP));
    for (size_t i = 0; i < E->instructions.size(); ++i) {
        const Instruction& phi = E->instructions[i];
        if (phi.op != OpRegistry::PHI) break;
        const auto& preds = iv.exit->predecessors;
        for (size_t k = 0; k < preds.size(); ++k)
            if (preds[k] == iv.latch)
                addPhiFixup(fixups, E, static_cast<int>(i), "loopvec-outer-exit", {{VM, phi.callArgs[k]}});
    }
    const VReg resume = exp.mintLike(iv.ivPhiResult);
    Instruction phi = H->instructions[iv.ivPhiIdx];
    phi.rd = resume;
    phi.callArgs.clear();
    SP->instructions.push_back(phi);
    // The blocks that branch here: VC0, the second block of each range check, VM.
    std::vector<std::pair<BasicBlock*, VReg>> edges{{VC0, iv.ivInit}};
    for (size_t k = 0; k < p.checks.size(); ++k) edges.push_back({vcs[2 + 2 * k], iv.ivInit});
    for (size_t k = 0; k < p.injective.size(); ++k)
        edges.push_back({vcs[2 + 2 * p.checks.size() + 2 * k], iv.ivInit});
    edges.push_back({VM, vend});
    addPhiFixup(fixups, SP, 0, "loopvec-outer-resume", std::move(edges));
    SP->instructions.push_back(Instr::jmp(H));
    addPhiFixup(fixups, H, iv.ivPhiIdx, "loopvec-outer-header", {{SP, resume}});
}

// Build the vector nest beside the scalar one (the scalar nest is the remainder and
// the fallback, as widenLoop's):
//   VC0 : trip, vtrip as widenLoop ; vtrip == 0 -> SP
//   VCk : per check, the two ranges (corner min / max) ; overlap -> SP
//   VP  : broadcasts of L-invariant values ; vend = init + vtrip
//   VH .. VLL : L's blocks cloned -- lane-0 integer arithmetic, uniform values scalar,
//               per-lane FP values IC vectors each; K's control unchanged ; VLL steps
//               by VF * IC
//   VM  : vzeroupper ; vtrip == trip -> exit ; else SP
//   SP  : resume phi ; jmp H
void widenOuterLoop(CFG& cfg, ScevExpander& exp, const OuterPlan& p,
                    const OuterExpanded& x, bool cleanUpper, std::vector<PhiFixup>& fixups) {
    OuterWidenRun run(cfg, exp, p, x, cleanUpper, fixups);
    run.makeBlocks();
    run.emitEntryCheck();
    run.emitRangeChecks();
    run.emitOneWriteChecks();
    run.initClone();
    if (p.transposed) run.cloneTransposed();
    else run.cloneBlocks();
    run.closePhis();
    run.emitTail();
}

// Whether a frame access keeps a run-time index once full unrolling has flattened every
// constant-trip loop around it: its address holds a value besides the frame's own and those
// loops' IVs (`crb[parent * 10 + c]`: flattening the loop over c leaves the parent).
static bool staysIndexed(ScalarEvolution& sev, const DefInstrMap& defIns, const Instruction& access) {
    return scevExprContains(sev.getAccessAddr(access), [&](const Scev* s) {
        if (s->kind == ScevKind::Load) return true;
        if (s->kind == ScevKind::AddRec) return sev.getTripCount(s->loop).kind != ScevTripCount::Exact;
        if (s->kind != ScevKind::Unknown) return false;
        const Instruction* def = defInstrOf(defIns, s->unknownReg);
        return !def || !slotAddress(*def);
    });
}

// Whether two addresses are offsets from one pointer or buffer: the same value is a term of both
// sums. SLP's run-time checks separate two bases, never two places in one.
static bool shareBase(const Scev* a, const Scev* b) {
    auto terms = [](const Scev* s) {
        while (s->kind == ScevKind::AddRec) s = s->operands[0];
        return s->kind == ScevKind::Add ? s->operands : std::vector<const Scev*>{s};
    };
    const std::vector<const Scev*> ofB = terms(b);
    for (const Scev* t : terms(a))
        if (t->kind == ScevKind::Unknown && std::find(ofB.begin(), ofB.end(), t) != ofB.end()) return true;
    return false;
}

// One round: plan the innermost loops (all of them, or those headed by `only`), then
// widen the accepted ones. A loop whose IV is read after it rewrites those reads -- code
// outside its own blocks, possibly a later loop's -- and merges them in its exit: a plan
// whose loop, preheader or exit that touched is stale and goes to `deferred`, planned
// again afresh; the rest are widened this round.
// `late`: the slot after full unrolling, which leaves the loops the late unroll flattens
// to it and to SLP (mm4x4's 4-trip row loop, widened, checked its overlaps every row:
// 87.7 us against SLP's 41, which checks once).
// Whether L reads or writes a frame local whose address never escapes: a buffer the late SRA
// promotes once the loop is flattened -- unless an indexed access to it stays in a loop full
// unrolling can never flatten (not `flattens`) or outside every loop, which keeps the object memory
// (rng's lane fork, `L.s0[j]`, beside the draw over the lanes), or one in L or a flattened loop
// keeps an index of its own (staysIndexed). `keptBy`: the access that keeps the last object
// memory, when none is promoted.
static bool touchesPromotableLocal(const CFG& cfg, const LoopInfo* L, const MemorySSAResult& mssa,
                                   ScalarEvolution& sev, const DefInstrMap& defIns,
                                   const std::function<bool(const CFGBlock*)>& flattens, std::string& keptBy) {
    auto localAccess = [&](const CFGBlock* B, int i) -> const MemoryAccess* {
        const MemoryAccess* a = mssa.accessFor(B, i);
        if (!a || (a->kind != MemoryAccessKind::Def && a->kind != MemoryAccessKind::Use)) return nullptr;
        if (a->loc.wildcard || a->loc.frameSlot < 0 || !isLocalSlot(a->loc)) return nullptr;
        return a;
    };
    std::vector<std::pair<int64_t, uint32_t>> objects;   // the spans L touches
    for (CFGBlock* B : L->blocks) {
        const int n = static_cast<int>(B->irBlock->instructions.size());
        for (int i = 0; i < n; ++i) {
            const MemoryAccess* a = localAccess(B, i);
            if (!a || mssa.escapedFrameSlots.count(a->loc.frameSlot)) continue;
            int64_t lo = 0;
            uint32_t sz = 0;
            if (!boundedSpan(a->loc, lo, sz)) return true;   // no extent to check the rest against
            objects.push_back({lo, sz});
        }
    }
    if (objects.empty()) return false;
    std::vector<bool> kept(objects.size(), true);
    for (const auto& Bp : cfg.blocks) {
        const CFGBlock* B = Bp.get();
        if (!B->irBlock) continue;
        const bool unrolled = L->contains(B) || flattens(B);
        const int n = static_cast<int>(B->irBlock->instructions.size());
        for (int i = 0; i < n; ++i) {
            const MemoryAccess* a = localAccess(B, i);
            if (!a || (!a->loc.imprecise && a->loc.index == NO_REG)) continue;
            if (unrolled && !staysIndexed(sev, defIns, B->irBlock->instructions[i])) continue;
            int64_t lo = 0;
            uint32_t sz = 0;
            const bool bounded = boundedSpan(a->loc, lo, sz);
            for (size_t k = 0; k < objects.size(); ++k)
                if (kept[k] && (!bounded || rangesOverlap(lo, sz, objects[k].first, objects[k].second))) {
                    kept[k] = false;
                    keptBy = blockId(B) + "[" + std::to_string(i) + "]: " + renderInstr(B->irBlock->instructions[i]);
                }
        }
    }
    return std::find(kept.begin(), kept.end(), true) != kept.end();
}

// Scalar first: a sentinel search has no trip count to tell a short one from a long one, and
// a short one loses in the windows (strings of 0 to 15 bytes: 2.2x the scalar loop's time,
// since each search pays the alignment, the mask and a second walk for one window). So the
// loop runs up to `trips` iterations as a scalar copy in front (cloneAsBoundedPrefix), and
// the windows start where that stops -- wide_scan's hand-off after its first windows, for
// the same reason. A round holds such a loop back (`pending`); vectorizeLoops copies it and
// has it planned again, `done` keeping that to once a loop. (A counted search asks its count at
// the entry instead, emitEntryCheck's: the copy cost it twice the scalar loop's time
// at 12 to 20 elements, where its windows already win.)
struct ScalarFirst {
    int trips = 0;
    FlatSet<const BasicBlock*> done;
    std::vector<BasicBlock*> pending;
};

// `zmmRemainders`: the headers of the scalar loops and nests zmm loops and outer nests resume
// in, each planned again (deferred) at 256 bits: an outer nest as a remainder (planOuterLoop),
// an innermost loop as an epilogue (planLoop, loop-vectorize-epilogue).
static bool vectorizeRound(CFG& cfg, AnalysisManager& am, bool trace, bool late,
                           const FlatSet<const BasicBlock*>* only,
                           FlatSet<const BasicBlock*>& deferred,
                           FlatSet<const BasicBlock*>& bodies, ScalarFirst& sf,
                           ZmmRemainders& zmmRemainders) {
    am.getResult<LoopAnalysis>(cfg);
    // A function with no loop to plan (an innermost one, or one around a single innermost one)
    // needs none of the round's whole-function setup below.
    bool anyToPlan = false;
    for (auto& Lp : cfg.loops)
        if (Lp->header && Lp->children.size() <= 1) anyToPlan = true;
    if (!anyToPlan) return false;
    auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);
    if (!sev) return false;
    const DefBlockMap defBlk = buildDefBlockMap(cfg);
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    const ConstDefIndex constDefs(cfg);
    MentionIndex mentions(cfg);
    const VRegSet usedAnywhere = readAnywhere(cfg);
    ScevExpander exp(cfg, *sev, am);
    exp.reuseNothingFromPassedLoops();

    // Query: every innermost loop's plan, before any edit.
    std::vector<VecPlan> plans;
    // Built on first request: a loop full unrolling takes, a pair of accesses only the objects
    // they name separate. Every plan of the round is made before its first edit.
    std::shared_ptr<const MemorySSAResult> mssa;
    const std::function<const MemorySSAResult&()> memorySsa = [&]() -> const MemorySSAResult& {
        if (!mssa) mssa = am.getResult<MemorySSAAnalysis>(cfg);
        return *mssa;
    };
    // Whether a block's innermost loop may yet be flattened by full unrolling, asked once a loop.
    FlatMap<const LoopInfo*, bool> flattened;
    auto flattens = [&](const CFGBlock* B) {
        LoopInfo* in = nullptr;
        for (auto& Lp : cfg.loops)
            if (Lp->header && Lp->children.empty() && Lp->contains(B)) in = Lp.get();
        if (!in) return false;
        auto it = flattened.find(in);
        if (it == flattened.end()) it = flattened.emplace(in, !fullUnrollNeverTakes(cfg, in, *sev, constDefs, mentions)).first;
        return it->second;
    };
    {
        CFG_PASS_TIME("LoopVec::Plan");
        for (auto& Lp : cfg.loops) {
            LoopInfo* L = Lp.get();
            if (!L->children.empty() || !L->header) continue;
            if (only && !only->count(L->header->irBlock)) continue;
            CFG_PASS_COUNT("LoopVec::Plan.Loops(1ms=1)", 1);
            const auto left = zmmRemainders.find(L->header->irBlock);
            const ZmmRemainder* epilogue = left == zmmRemainders.end() ? nullptr : &left->second;
            {
                CFG_PASS_TIME("LoopVec::Plan.PlanLoop");
                plans.push_back(planLoop(cfg, *sev, exp, L, defBlk, defIns, constDefs, mentions, usedAnywhere, false,
                                         epilogue, memorySsa));
            }
            // A loop of floats and doubles the f64 loop's half-width floats could not take: an f32
            // loop of double pairs, else the first plan with the second's reasons as notes.
            if (!plans.back().declines.empty() && plans.back().halfF32 && kLoopVecF64Pairs.asBool()) {
                CFG_PASS_TIME("LoopVec::Plan.PlanLoopPairs");
                VecPlan alt = planLoop(cfg, *sev, exp, L, defBlk, defIns, constDefs, mentions, usedAnywhere, true,
                                       epilogue, memorySsa);
                if (alt.pairF64 && alt.declines.empty()) {
                    plans.back() = std::move(alt);
                } else {
                    for (const std::string& d : alt.declines)
                        plans.back().notes.push_back("as an f32 loop of double pairs: " + d);
                }
            }
            // A constant trip under the width runs no vector iteration: widened, the loop only
            // gains a preheader, an overlap check and a body that never runs in front of the
            // scalar loop doing the work (a block operator's one-unknown block, once its
            // `(i + 1) - i` folds).
            if (plans.back().declines.empty() && !plans.back().early.cmp) {
                const int64_t trip = constantTrip(plans.back().iv);
                if (trip >= 0 && trip < static_cast<int64_t>(plans.back().vf))
                    plans.back().declines.push_back("a constant trip of " + std::to_string(trip) + ", under one vector iteration of " +
                                                    std::to_string(plans.back().vf));
            }
            // Under one zmm vector, a row full unrolling flattens is SLP's, which packs its odd
            // lanes too -- unless a check SLP does not make separates its accesses: one inside one
            // buffer, or any at all with no loop around the row, the loop SLP would version.
            if (!late && plans.back().declines.empty() && plans.back().shortTrip) {
                const VecPlan& p = plans.back();
                const int zmmLanes = p.vf * (kMaxVecBytes / kLoopVecBytes);
                const bool ownCheck = std::any_of(p.checks.begin(), p.checks.end(), [&](const OverlapCheck& c) {
                    return !L->parent || shareBase(c.baseA, c.baseB);
                });
                if (constantTrip(p.iv) < zmmLanes && !ownCheck && fullUnrollTakes(cfg, L, *sev, constDefs, mentions))
                    plans.back().declines.push_back("a trip under one 512-bit vector, which full unrolling flattens "
                                                    "(straight-line code is SLP's)");
            }
            if (late) {
                CFG_PASS_TIME("LoopVec::Plan.FullUnrollLate");
                if (fullUnrollTakes(cfg, L, *sev, constDefs, mentions))
                    plans.back().declines.push_back("a trip the late unroll flattens (straight-line code is SLP's)");
            }
            // A loop over a local buffer that full unrolling flattens is left to it, as LLVM
            // fully unrolls before its loop vectorizer: flattened, the buffer's accesses have
            // constant offsets and the late SRA makes it registers; widened here, the alias
            // check takes its address and it stays memory (numerics' lane-max init loop).
            // Read live, so a test's FlagOverride reaches it.
            if (!late && plans.back().declines.empty() && kLoopVecDeferLocal.asBool() &&
                [&] { CFG_PASS_TIME("LoopVec::Plan.FullUnrollEarly"); return fullUnrollTakes(cfg, L, *sev, constDefs, mentions); }()) {
                CFG_PASS_TIME("LoopVec::Plan.PromotableLocal");
                std::string keptBy;
                if (touchesPromotableLocal(cfg, L, memorySsa(), *sev, defIns, flattens, keptBy))
                    plans.back().declines.push_back("a trip full unrolling flattens, over a local buffer it promotes");
                else if (!keptBy.empty())
                    plans.back().notes.push_back("not left to full unrolling: the local stays memory for an indexed "
                                                 "access no unroll flattens (" + keptBy + ")");
            }
            if (kLoopVectorize && sf.trips > 0 && plans.back().declines.empty() && plans.back().early.sentinel &&
                sf.done.insert(L->header->irBlock).second) {
                plans.back().scalarFirstPending = true;
                sf.pending.push_back(L->header->irBlock);
                continue;                                   // reported when it is planned again
            }
            if (trace) reportPlan(*cfg.function, *sev, plans.back());
        }
    }
    // Outer-loop vectorization: a loop around one innermost loop that stayed scalar (an ordered reduction is
    // the case) is planned across its own IV.
    std::vector<OuterPlan> outers;
    {
        CFG_PASS_TIME("LoopVec::PlanOuter");
        // An inner loop's plan that rests on a runtime stride being 1 (VecPlan::unitStrides) is
        // a guess; a transposing outer nest serves every stride, so it is planned too and
        // replaces the guess when it is accepted.
        FlatMap<const LoopInfo*, VecPlan*> innerWidens;
        for (VecPlan& p : plans)
            if (p.declines.empty()) innerWidens[p.L] = &p;
        for (auto& Lp : cfg.loops) {
            LoopInfo* L = Lp.get();
            if (L->children.size() != 1 || !L->header || !L->children[0]->children.empty()) continue;
            if (only && !only->count(L->header->irBlock)) continue;
            auto inner = innerWidens.find(L->children[0]);
            if (inner != innerWidens.end() && inner->second->unitStrides.empty()) continue;
            outers.push_back(planOuterLoop(cfg, *sev, exp, L, defBlk, defIns, constDefs, mentions,
                                           zmmRemainders.count(L->header->irBlock) != 0, memorySsa));
            OuterPlan& op = outers.back();
            if (inner != innerWidens.end() && op.declines.empty()) {
                if (op.transposed)
                    inner->second->declines.push_back("its outer loop transposes the nest rather than "
                                                      "speculate a unit stride");
                else
                    op.declines.push_back("the inner loop widens (under a speculated unit stride)");
            }
            if (trace) reportOuterPlan(*cfg.function, op);
        }
    }
    if (!kLoopVectorize) return false;

    // Expand: each accepted loop's check bases into its preheader. Every expansion lands
    // before any block is built, while dominance still describes the CFG.
    std::vector<const VecPlan*> chosen;
    std::vector<VecExpanded> expanded;
    std::optional<cfg_pass_timer::Scope> expandTimer(std::in_place, "LoopVec::Expand");
    for (const VecPlan& p : plans) {
        if (!p.declines.empty() || p.scalarFirstPending) continue;
        VecExpanded x;
        for (const OverlapCheck& c : p.checks)
            x.bases.push_back({exp.expand(c.baseA, p.iv.preheader), exp.expand(c.baseB, p.iv.preheader)});
        auto refuse = [&](const char* what, const Scev* s) {
            throw std::logic_error(std::string("runLoopVectorizer (") + cfg.function->name.c_str() +
                                   "): " + what + " " + sev->str(s) + " did not expand at " +
                                   blockId(p.iv.preheader) + " though the plan admitted it");
        };
        for (size_t k = 0; k < x.bases.size(); ++k) {
            if (x.bases[k].first == NO_REG) refuse("check base A", p.checks[k].baseA);
            if (x.bases[k].second == NO_REG) refuse("check base B", p.checks[k].baseB);
        }
        // The hoisted checks' bytes, each at its own loop's preheader, ORed at the deepest of
        // them, which the others' preheaders dominate.
        if (p.hoistedChecks > 0) {
            // Written here, not by the expander: a difference already at the preheader
            // expands to nothing, so the expander's written blocks need not name it.
            std::vector<VReg> bits;
            for (size_t k = 0; k < p.hoistedChecks; ++k) {
                bits.push_back(hoistedConflict(exp, p.checks[k], cfg.function->name.c_str()));
                mentions.noteBlock(outsidePreheader(p.checks[k].out));
            }
            InstrVec& ins = outsidePreheader(p.flagOut)->irBlock->instructions;
            size_t at = insertPosBeforeTerminators(ins);
            VReg flag = bits[0];
            for (size_t k = 1; k < bits.size(); ++k) {
                const VReg o = exp.mint();
                ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(at++), withSize(Instr::or_rr(o, flag, bits[k]), 1));
                flag = o;
            }
            mentions.noteBlock(outsidePreheader(p.flagOut));
            x.hoistFlag = flag;
        }
        for (const VecPlan::PointCheck& c : p.pointChecks) {
            x.points.push_back({exp.expand(c.point, p.iv.preheader), exp.expand(c.start, p.iv.preheader)});
            if (x.points.back().first == NO_REG) refuse("invariant address", c.point);
            if (x.points.back().second == NO_REG) refuse("stream start", c.start);
        }
        for (const Scev* s : p.early.streams) {
            x.streams.push_back(exp.expand(s, p.iv.preheader));
            if (x.streams.back() == NO_REG) refuse("find-first stream start", s);
        }
        if (!p.early.sentinel)
            for (const VecPlan::NarrowIndex& nx : p.narrow) {
                x.narrowStarts.push_back(exp.expand(nx.start, p.iv.preheader));
                if (x.narrowStarts.back() == NO_REG) refuse("narrow index start", nx.start);
            }
        for (const VecPlan::Moved& m : p.moved)
            x.movedStarts.push_back(exp.canExpand(m.start, p.iv.preheader) ? exp.expand(m.start, p.iv.preheader)
                                                                           : NO_REG);
        for (const VecPlan::GatherScan& s : p.gatherScans) {
            std::pair<VReg, std::vector<VReg>> e{exp.expand(s.idxStart, p.iv.preheader), {}};
            if (e.first == NO_REG) refuse("gather index stream start", s.idxStart);
            for (const auto& [start, step] : s.stores) {
                e.second.push_back(exp.expand(start, p.iv.preheader));
                if (e.second.back() == NO_REG) refuse("store stream start", start);
            }
            x.gatherScans.push_back(std::move(e));
        }
        chosen.push_back(&p);
        expanded.push_back(std::move(x));
    }
    std::vector<const OuterPlan*> chosenOuter;
    std::vector<OuterExpanded> outerExpanded;
    for (const OuterPlan& p : outers) {
        if (!p.declines.empty()) continue;
        auto expandAt = [&](const char* what, const Scev* s) {
            const VReg v = exp.expand(s, p.iv.preheader);
            if (v == NO_REG)
                throw std::logic_error(std::string("runLoopVectorizer (") + cfg.function->name.c_str() + "): " +
                                       what + " " + sev->str(s) + " did not expand at " +
                                       blockId(p.iv.preheader) + " though the plan admitted it");
            return v;
        };
        OuterExpanded x;
        const bool injective = !p.injective.empty();
        for (const NestAccess& a : p.accesses) {
            std::vector<VReg> c;
            for (const Scev* s : a.corners) c.push_back(expandAt("a corner", s));
            x.corners.push_back(std::move(c));
            const bool checked = injective && a.store && a.stepK;
            x.stepL.push_back(a.transposed || checked ? expandAt("an L step", a.stepL) : NO_REG);
            x.stepK.push_back(checked ? expandAt("a K step", a.stepK) : NO_REG);
        }
        if (injective) x.tripK = expandAt("the K trip", p.tripK);
        chosenOuter.push_back(&p);
        outerExpanded.push_back(std::move(x));
    }
    expandTimer.reset();
    if (chosen.empty() && chosenOuter.empty()) return false;
    CFG_PASS_TIME("LoopVec::Widen");

    // Mutate: the vector loops, then the edges and phis once.
    const bool cleanUpper = exitsCleanUpper(cfg);
    std::vector<PhiFixup> fixups;
    size_t widened = 0;
    // The def map is built after the expansions, not reused from the query: an insert can
    // reallocate a block's instruction vector, leaving every pointer into it dangling (the
    // stale map once handed constantBits freed memory, which read as a `mov r, imm` and
    // splatted a constant in place of a loaded value: matmul.tiled_unroll4, ~1 compile in
    // 60). A widen inserts into no block that existed before it but a live-out's exit (its
    // merge phi, `WidenUses::grown`), whose defs are refreshed after it.
    DefInstrMap liveDefs = buildDefInstrMap(cfg);
    WidenUses wu{mentions, {}, {}};
    // The expansions: every block the expander wrote, a recurrence's header and latch too
    // (an entry a write, so each block is noted once).
    {
        FlatSet<const CFGBlock*> noted;
        for (CFGBlock* b : exp.writtenBlocks())
            if (noted.insert(b).second) mentions.noteBlock(b);
    }
    // A plan is stale where an IV live-out's widen renamed a read or inserted a merge in its
    // loop, preheader or exit: that loop is replanned in another round, the rest go on.
    FlatSet<CFGBlock*> stale;
    auto touchesStale = [&](const LoopInfo* L, const AffineIV& iv) {
        if (stale.empty()) return false;
        if (stale.count(iv.preheader) || stale.count(iv.exit)) return true;
        return std::any_of(L->blocks.begin(), L->blocks.end(), [&](CFGBlock* B) { return stale.count(B) != 0; });
    };
    for (size_t i = 0; i < chosen.size(); ++i) {
        if (touchesStale(chosen[i]->L, chosen[i]->iv)) {
            deferred.insert(chosen[i]->L->header->irBlock);
            continue;
        }
        const size_t before = cfg.blocks.size();
        wu.grown.clear();
        wu.renamed.clear();
        widenLoop(cfg, exp, *chosen[i], expanded[i], defBlk, liveDefs, cleanUpper, fixups, bodies, wu);
        ++widened;
        // A zmm loop leaves up to VF * parts - 1 iterations to the scalar loop, headed by L's own
        // header still (its preheader SP): planned again, as their 256-bit epilogue.
        static const bool epilogues = kLoopVecEpilogue.asBool();
        if (epilogues && wu.zmmRemainder) {
            BasicBlock* h = chosen[i]->L->header->irBlock;
            deferred.insert(h);
            ZmmRemainder& left = zmmRemainders[h];
            left.unproved = wu.unproved;
            for (const OverlapCheck& c : chosen[i]->checks) left.checks.push_back({c.pair, c.stepBytes, c.terms, c.dLo, c.dHi});
        }
        for (size_t b = before; b < cfg.blocks.size(); ++b) mentions.noteBlock(cfg.blocks[b].get());
        for (CFGBlock* B : wu.grown) {
            mentions.noteBlock(B);
            for (const Instruction& in : B->irBlock->instructions)
                if (const VReg d = InstrAccess::getDef(in); d != NO_REG) liveDefs.set(d, &in);
        }
        if (!chosen[i]->liveOut.empty()) {
            stale.insert(wu.grown.begin(), wu.grown.end());
            stale.insert(wu.renamed.begin(), wu.renamed.end());
        }
        if (phorm_verify::enabled()) mentions.checkCovers(cfg, "LoopVectorize");
    }
    for (size_t i = 0; i < chosenOuter.size(); ++i) {
        if (touchesStale(chosenOuter[i]->L, chosenOuter[i]->iv)) {
            deferred.insert(chosenOuter[i]->L->header->irBlock);
            continue;
        }
        widenOuterLoop(cfg, exp, *chosenOuter[i], outerExpanded[i], cleanUpper, fixups);
        ++widened;
        // A zmm nest leaves up to VF * IC - 1 iterations to the scalar nest, headed by L's own
        // header still: planned again, as their remainder.
        if (chosenOuter[i]->vecBytes == kMaxVecBytes) {
            BasicBlock* h = chosenOuter[i]->L->header->irBlock;
            deferred.insert(h);
            zmmRemainders.emplace(h, ZmmRemainder{});
        }
    }
    cfg.rebuildEdges();
    applyPhiFixups(fixups);
    if (cfgDebugActive())
        CFG_DEBUG_PRINT("LoopVec", "%s: widened %zu loop(s)%s\n", cfg.function->name.c_str(),
                        widened, deferred.empty() ? "" : ", the rest replanned");
    return true;
}

size_t lowerLaneMulQ(CFG& cfg) {
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    // A splat of a constant below 2^32 (splatOf's `vmovq` + `vbroadcastsd` of a `mov`):
    // its high halves are 0.
    auto hiZeroSplat = [&](VReg v) {
        const Instruction* b = defInstrOf(defIns, v);
        const Instruction* mv = b && b->op == Op::VBROADCASTSD_RR ? defInstrOf(defIns, b->rs1) : nullptr;
        const Instruction* k = mv && mv->op == Op::VMOVQ_XR ? defInstrOf(defIns, mv->rs1) : nullptr;
        return k && k->op == Op::MOV_RI && k->imm >= 0 && k->imm <= int64_t(UINT32_MAX);
    };
    // Every site is DECIDED before any is rewritten: the rewrite erases and inserts, which
    // moves or reallocates a block's instructions under the def map's pointers. Rewritten
    // last-first, so the recorded indices stay valid.
    struct Site { InstrVec* ins; size_t i; bool swap; bool bHiZero; };
    std::vector<Site> sites;
    for (auto& bp : cfg.blocks) {
        if (!bp->irBlock) continue;
        InstrVec& ins = bp->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (ins[i].op != Op::VPMULQ_RR) continue;
            const bool bz = hiZeroSplat(ins[i].rs2), az = !bz && hiZeroSplat(ins[i].rs1);
            sites.push_back({&ins, i, az, bz || az});
        }
    }
    VRegMinter minter(cfg);
    size_t n = 0;
    for (auto s = sites.rbegin(); s != sites.rend(); ++s) {
        InstrVec& ins = *s->ins;
        const size_t i = s->i;
        {
            const Instruction mul = ins[i];
            VReg a = mul.rs1, b = mul.rs2;
            if (s->swap) std::swap(a, b);
            const bool bHiZero = s->bHiZero;
            InstrVec out;
            const uint8_t shiftBytes = mul.size;   // the shifts at the multiply's width
            auto shift = [&](Op op, VReg src) {
                Instruction v = vop(op, minter.mintVector(shiftBytes), src, NO_REG, shiftBytes);
                v.imm = kDwordBits;
                out.push_back(v);
                return v.rd;
            };
            auto bin = [&](Op op, VReg d, VReg x, VReg y) {
                out.push_back(vop(op, d, x, y, mul.size));
                return d;
            };
            const VReg ahbl = bin(Op::VPMULUDQ_RR, minter.mintVector(mul.size), shift(Op::VPSRLQ_RRI, a), b);
            const VReg mid = bHiZero ? ahbl
                : bin(Op::VPADDQ_RR, minter.mintVector(mul.size), ahbl,
                      bin(Op::VPMULUDQ_RR, minter.mintVector(mul.size), shift(Op::VPSRLQ_RRI, b), a));
            const VReg cross = shift(Op::VPSLLQ_RRI, mid);
            bin(Op::VPADDQ_RR, mul.rd, bin(Op::VPMULUDQ_RR, minter.mintVector(mul.size), a, b), cross);
            ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(i));
            ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(i), out.begin(), out.end());
            ++n;
        }
    }
    return n;
}

// Each gather `wants` names gets a mask of its own right before it: a copy of the mask it
// shares (`copyShared`: the all-ones vector, or an arm's lanes), which renaming makes free,
// else all ones, x == x in every lane, from a register the gather reads anyway -- at the
// gather's width, also for a VGATHERDPD whose four offsets are an xmm (its ymm holds the same
// value in every lane against itself, whatever the upper half is). The count made.
size_t giveGathersMasks(CFG& cfg, bool copyShared,
                        const std::function<bool(const Instruction&, const Instruction*)>& wants) {
    VRegMinter minter(cfg);
    size_t n = 0;
    for (auto& bp : cfg.blocks) {
        if (!bp->irBlock) continue;
        InstrVec& ins = bp->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            Instruction& g = ins[i];
            if (!isVecGather(g.op) || !wants(g, i > 0 ? &ins[i - 1] : nullptr)) continue;
            // An EVEX gather's mask is a k register (made with the gather: the vectorizer gives it
            // the lanes' mask), copied by KMOVQ.
            if (isVecGatherK(g.op)) {
                if (!copyShared || g.mask == NO_REG)
                    throw std::logic_error("giveGathersMasks: an EVEX gather with no k mask to copy: " + renderInstr(g));
                const Instruction mask = Instr::kmovq_kk(minter.mintMask(), g.mask);
                CFG_DEBUG_PRINT("LoopVec", "  %s: %s's k mask v%u copied into v%u (a gather clears its mask)\n",
                                cfg.function ? cfg.function->name.c_str() : "?", opToString(g.op),
                                static_cast<unsigned>(g.mask.num()), static_cast<unsigned>(mask.rd.num()));
                g.mask = mask.rd;
                ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(i), mask);
                ++i;
                ++n;
                continue;
            }
            const Instruction mask = copyShared
                ? vop(Op::VMOVAPS_RR, minter.mintVector(g.size), g.rs1, NO_REG, g.size)
                : vop(Op::VPCMPEQD_RR, minter.mintVector(g.size), g.rs3, g.rs3, g.size);
            g.rs1 = mask.rd;
            ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(i), mask);
            ++i;
            ++n;
        }
    }
    return n;
}

size_t lowerVecGathers(CFG& cfg) {
    return giveGathersMasks(cfg, false, [](const Instruction& g, const Instruction*) {
        return !isVecGatherK(g.op) && g.rs1 == NO_REG;
    });
}

size_t tieGatherMasks(CFG& cfg) {
    VRegMap<int> uses;
    VRegList us;
    for (auto& bp : cfg.blocks) {
        if (!bp->irBlock) continue;
        for (const Instruction& in : bp->irBlock->instructions) {
            us.clear();
            InstrAccess::getUses(in, us);
            for (VReg u : us) ++uses[u];
        }
    }
    // A mask is the gather's own when it is made right before it for it alone; any other (the
    // vectorizer's shared all-ones vector, live around the loop, or an arm's lanes, which the
    // arm's other masked accesses read) would be zeroed under its other readers, the next
    // iteration's gather among them, so the gather gets a copy.
    return giveGathersMasks(cfg, true, [&](const Instruction& g, const Instruction* prev) {
        const VReg m = isVecGatherK(g.op) ? g.mask : g.rs1;   // the k write mask, or the vector one
        if (m == NO_REG || !x64::isVirtualReg(m)) return false;
        if (uses[m] <= 1 && prev && prev->rd == m) return false;
        --uses[m];
        return true;
    });
}

// An innermost loop entered from a block that also branches elsewhere gets an entry block
// of its own (cfgSplitLoopEntry), where its vector loop's checks and expansions go.
static bool splitLoopEntries(CFG& cfg, AnalysisManager& am) {
    am.getResult<LoopAnalysis>(cfg);
    std::vector<PhiFixup> fixups;
    bool split = false;
    for (auto& Lp : cfg.loops)
        if (Lp->header && Lp->children.empty() && cfgSplitLoopEntry(cfg, Lp.get(), "vec.loop.entry", fixups))
            split = true;
    if (!split) return false;
    cfg.rebuildEdges();
    applyPhiFixups(fixups);
    am.invalidate();
    return true;
}

// Each loop a round held back gets its scalar first trips, and is deferred to be planned
// again behind them (also where the copy is refused: `done` then lets the windows have it).
static bool copyScalarFirstTrips(CFG& cfg, AnalysisManager& am, ScalarFirst& sf,
                                 FlatSet<const BasicBlock*>& deferred) {
    bool changed = false;
    VRegMinter minter(cfg);
    for (BasicBlock* h : sf.pending) {
        deferred.insert(h);
        am.invalidate();                         // the round's edits, and the copy before
        am.getResult<LoopAnalysis>(cfg);
        LoopInfo* L = loopWithHeader(cfg, h);
        if (!L) continue;
        LoopCopy lc;
        if (const char* why = cloneAsBoundedPrefix(cfg, L, lc, minter, sf.trips, ".first", "LoopVec")) {
            CFG_DEBUG_PRINT("LoopVec", "%s: loop %s gets no scalar first trips -- %s\n",
                            cfg.function->name.c_str(), blockId(L->header).c_str(), why);
            continue;
        }
        mergeLoopCopyExits(cfg, lc, minter, "LoopVec");
        finishLoopCopy(cfg, am, lc, minter, "LoopVec");
        changed = true;
    }
    sf.pending.clear();
    return changed;
}

// The rounds over the innermost loops (all, or those headed by `only`).
static bool vectorizeLoops(CFG& cfg, AnalysisManager& am, bool late, const FlatSet<const BasicBlock*>* only,
                           FlatSet<const BasicBlock*>& bodies) {
    if (!cfg.function) return false;
    const bool trace = kTraceLoopVec && cfgDebugFnMatches(cfg.function->name.c_str());
    if (!trace && !kLoopVectorize) return false;
    static const int scalarFirstTrips = kLoopVecScalarFirst.asInt();
    ScalarFirst sf;
    sf.trips = late ? 0 : scalarFirstTrips;
    FlatSet<const BasicBlock*> deferred;
    ZmmRemainders zmmRemainders;
    const bool split = kLoopVectorize && splitLoopEntries(cfg, am);
    bool changed = vectorizeRound(cfg, am, trace, late, only, deferred, bodies, sf, zmmRemainders) || split;
    changed = copyScalarFirstTrips(cfg, am, sf, deferred) || changed;
    while (!deferred.empty()) {
        am.invalidate();                         // the last round's edits
        const FlatSet<const BasicBlock*> again = std::move(deferred);
        deferred.clear();
        changed = vectorizeRound(cfg, am, trace, late, &again, deferred, bodies, sf, zmmRemainders) || changed;
        changed = copyScalarFirstTrips(cfg, am, sf, deferred) || changed;
    }
    return changed;
}

bool runLoopVectorizer(CFG& cfg, AnalysisManager& am) {
    FlatSet<const BasicBlock*> bodies;
    return vectorizeLoops(cfg, am, false, nullptr, bodies);
}

bool runLateLoopVectorizer(CFG& cfg, AnalysisManager& am, const FlatSet<const BasicBlock*>& only,
                           FlatSet<const BasicBlock*>& bodies) {
    return vectorizeLoops(cfg, am, true, &only, bodies);
}
