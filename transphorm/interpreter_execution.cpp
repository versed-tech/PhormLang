#include <transphorm/interpreter.h>
#include <transphorm/type_registry.h>
#include <inphorm/ir_ops.h>   // PHORM_CASES_CMOVCC_RR
#include <transphorm/ir_core.h>
#include <transphorm/callable_registry.h>
#include <transphorm/builtin_enums.h>
#include <transphorm/memory_layout.h>
#include <platphorm/runtime_helpers.h>
#include <platphorm/jit_debug.h>
#include <transphorm/jit_compiler.h>
#include <transphorm/op_registry.h>
#include <transphorm/interp_flags.h>   // setCmpFlags / setLogicFlags / evalCond, shared with the fused ops
#include <transphorm/interp_memory.h>  // storeSized, shared with MEM_FILL
#include <transphorm/registry_debug.h>
#include <transphorm/sse_round.h>   // sseRound: the ROUND* imm8, shared with ConstProp
#include <algorithm>  // std::clamp: the saturating packs
#include <limits>     // the packs' ranges
#include <cmath>  // llrint/llrintf (CVT*2SI round-per-MXCSR), nearbyint/floor/ceil/trunc (ROUNDSS/SD), fma/fmaf
#include <stdexcept>  // segmentBase rejects a segment its platform does not serve
#include <string>     // to_string: the packed FMA width diagnostic
#include <atomic>  // atomic_ref / atomic_thread_fence -- the atomic RMW + fence handlers
#include <cstring>      // memcpy: shiftLanesImm reads and writes a register's lanes as bytes
#include <type_traits>  // make_unsigned_t: shiftLanesImm's logical shifts
#include <vector>       // writesVexVectorDest's table
#ifdef _MSC_VER
#include <intrin.h>     // _udiv128
#endif
#include <transphorm/mul_wide.h>   // mulWide64: SMULH_RR / UMULH_RR
#include <transphorm/macro_debug.h>
#include <transphorm/phorm_flags.h>   // kAsmDebug (#asm lowering trace, canonical extern via the flag registry)
#if defined(_MSC_VER)
#  include <intrin.h>  // __popcnt64, _BitScanReverse64 for POPCNT_RR / LZCNT_RR
#endif
#include <inphorm/avx_predicate.h>
#include <inphorm/encode_dispatch.h>   // row_for_fixup / vecLengthBytes: the VLMAX zeroing rule
#include <inphorm/enc_table.h>         // enc / kEncodingPool / rowIsVexOrEvex: writesVexVectorDest
#include <inphorm/instr_format.h>  // formatInstr for asm-debug listings
#include <inphorm/instr_table.h>   // FasmKind / kInstrTable for #asm label jumps
#include <inphorm/mem_access.h>  // memBaseReg / memIndexReg (MemBasePos)
#include <inphorm/vreg.h>
#include <transphorm/execution_context.h>   // StackConfig (check-pun's stack range)
#include <transphorm/ir_operand_shape.h>    // operandShape / fixedRdClass: writesVexVectorDest
#include <transphorm/mem_operand.h>         // slotAddress / writesMemory (check-pun)
#include <transphorm/pool_table.h>          // LEA_TABLE_RC
#include <transphorm/pun_check.h>

#include <platphorm/phorm_asan.h>  // PHORM_NO_SANITIZE_ADDRESS: loadPacked


// The program's PACKED vector load: `n` bytes at `addr`. A vectorized find-first or sentinel
// scan reads whole aligned windows, and some of a window's bytes lie outside the object it
// scans -- page-safe by construction (an aligned window never leaves the page of a byte the
// source reads), and exactly what native code reads, unchecked. ASan has no notion of that, so
// these reads stand aside from it, as libc's own strlen does. Not memcpy: that is ASan's
// interceptor. Masked loads, gathers and scalar loads never over-read and stay checked.
static PHORM_NO_SANITIZE_ADDRESS void loadPacked(void* dst, int64_t addr, size_t n) {
#if defined(_MSC_VER)
    __movsb(static_cast<unsigned char*>(dst), reinterpret_cast<const unsigned char*>(addr), n);
#else
    const volatile unsigned char* s = reinterpret_cast<const volatile unsigned char*>(addr);
    unsigned char* d = static_cast<unsigned char*>(dst);
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
#endif
}

// An FMA's negated operand as VFMSUB / VFNMADD negate it: a NaN passes through unchanged (the
// instruction returns its NaN operand, quieted, never with the sign flipped), where C++'s `-v`
// flips a NaN's sign, so through `fma(-a, b, c)` a NaN the JIT returns as -nan would read
// here as +nan.
static double fmaNeg(double v) { return std::isnan(v) ? v : -v; }
static float fmaNeg(float v) { return std::isnan(v) ? v : -v; }

// `movapd rd, rs1`: the low 128 bits, the upper ones kept (a legacy-SSE move). An FP COPY is
// this too, as the JIT lowers it: a vector phi's copy carries every lane of its xmm.
static void copyXmm(CPUState& cpu, VReg rd, VReg rs1) {
    cpu.vec[hwIndex(rd)].i64[0] = cpu.vec[hwIndex(rs1)].i64[0];
    cpu.vec[hwIndex(rd)].i64[1] = cpu.vec[hwIndex(rs1)].i64[1];
}

// x86's floating-point to integer conversion of `v`, already rounded or truncated to an integer
// value by the caller: the integer in range, the integer indefinite (the type's most negative)
// for a NaN or anything out of range -- what every cvt / cvtt returns, and what a C++ cast
// leaves undefined (MSVC takes a double past i32 through an i64 and keeps its low bits).
int32_t interpX86ToI32(double v) { return v > -2147483649.0 && v < 2147483648.0 ? static_cast<int32_t>(v) : INT32_MIN; }
int64_t interpX86ToI64(double v) {
    return v >= -9223372036854775808.0 && v < 9223372036854775808.0 ? static_cast<int64_t>(v) : INT64_MIN;
}

// The bytes of vector the encoder gives `instr` (vecLengthBytes): 16, 32 or 64. For an op whose
// size is not its vector width -- a scalar VEX twin's 4 or 8, a lane width, a movemask's GPR
// destination width -- this, not `size`, is the hardware's width. Every packed case reads its
// width here, so an instruction the encoder cannot encode (64 on an op with no EVEX form) throws
// in the interpreter too, rather than running at a width the JIT would refuse.
uint32_t encodedVecBytes(const Instruction& instr) {
    const EncoderInstruction opAndWidth = opAndWidthOf(instr.core());
    return vecWidth(vecLengthBytes(row_for_fixup(opAndWidth), opAndWidth));
}

// Whether `op` is a VEX or EVEX instruction writing a vector register: one whose destination's
// bytes from the encoded length up to the zmm's 64 the hardware zeroes (the VLMAX rule; a VEX.128
// op clears 16..63, a VEX.256 op 32..63). A table over every Op, built once: the scalar SSE ops
// executeInstr runs most never reach the encoder's row lookup.
bool writesVexVectorDest(Op op) {
    static const std::vector<bool> table = [] {
        std::vector<bool> t(static_cast<size_t>(Op::NUM_OPS), false);
        for (size_t i = 0; i < t.size(); ++i) {
            const Op o = static_cast<Op>(i);
            const opshape::Slot rd = opshape::operandShape(o).rd;
            if (!rd.isDef() || opshape::fixedRdClass(o) != opshape::Cls::Xmm) continue;
            const EncDesc& d = enc(o);
            if (d.kind == EncDesc::EncKind::NONE) continue;
            // An EVEX-only op (no VEX cell: VINSERTF32X4 at ymm) is an EVEX write all the same.
            if (d.variants_per_cell == 0) t[i] = d.evex_variants_per_cell != 0;
            else t[i] = rowIsVexOrEvex(kEncodingPool[d.pool_index]);
        }
        return t;
    }();
    const size_t i = static_cast<size_t>(op);
    return i < table.size() && table[i];   // a runtime-registered op is no VEX instruction
}

// A packed operation over the instruction's width: rd = f(lanes of the sources) for each T-wide
// lane, the destination's bytes above the width zero. The sources are read whole before rd is
// written, so rd may alias any of them. One copy for every element-wise case.
// rd = v in every T-wide lane of the width (the broadcasts, whose source is a scalar already
// read: a register's low lane, memory, or a pool constant's bits).
template <typename T>
void vecFill(CPUState& cpu, const Instruction& instr, T v) {
    VectorReg r{};
    const int n = static_cast<int>(encodedVecBytes(instr) / sizeof(T));
    for (int i = 0; i < n; ++i) r.setLane<T>(i, v);
    cpu.vec[hwIndex(instr.rd)] = r;
}
template <typename T, typename F>
void vecLanes1(CPUState& cpu, const Instruction& instr, F f) {
    const VectorReg a = cpu.vec[hwIndex(instr.rs1)];
    VectorReg r{};
    const int n = static_cast<int>(encodedVecBytes(instr) / sizeof(T));
    for (int i = 0; i < n; ++i) r.setLane<T>(i, f(a.lane<T>(i)));
    cpu.vec[hwIndex(instr.rd)] = r;
}
// rd = f(rs1, b), `b` the second operand's lanes (a register's, or read from memory).
template <typename T, typename F>
void vecLanes2With(CPUState& cpu, const Instruction& instr, const VectorReg& b, F f) {
    const VectorReg a = cpu.vec[hwIndex(instr.rs1)];
    VectorReg r{};
    const int n = static_cast<int>(encodedVecBytes(instr) / sizeof(T));
    for (int i = 0; i < n; ++i) r.setLane<T>(i, f(a.lane<T>(i), b.lane<T>(i)));
    cpu.vec[hwIndex(instr.rd)] = r;
}
template <typename T, typename F>
void vecLanes2(CPUState& cpu, const Instruction& instr, F f) {
    vecLanes2With<T>(cpu, instr, cpu.vec[hwIndex(instr.rs2)], f);
}
// rd = f(rd, rs1, b): the read-modify-write forms, `b` the third operand's lanes (a register's,
// or read from memory).
template <typename T, typename F>
void vecLanesRmwWith(CPUState& cpu, const Instruction& instr, const VectorReg& b, F f) {
    const VectorReg d = cpu.vec[hwIndex(instr.rd)], a = cpu.vec[hwIndex(instr.rs1)];
    VectorReg r{};
    const int n = static_cast<int>(encodedVecBytes(instr) / sizeof(T));
    for (int i = 0; i < n; ++i) r.setLane<T>(i, f(d.lane<T>(i), a.lane<T>(i), b.lane<T>(i)));
    cpu.vec[hwIndex(instr.rd)] = r;
}
// rd = f(rd, rs1, rs2): the register forms (the FMA3 213 / 231 encodings).
template <typename T, typename F>
void vecLanesRmw(CPUState& cpu, const Instruction& instr, F f) {
    const VectorReg b = cpu.vec[hwIndex(instr.rs2)];   // a copy: rd may be rs2
    vecLanesRmwWith<T>(cpu, instr, b, f);
}

// One dword of VPDPBUSD: `acc` plus the four products of `u`'s bytes, unsigned, by `s`'s,
// signed, wrapping (each product fits 16 bits signed, and their sum an int).
static uint32_t dotBytesU8I8(uint32_t acc, uint32_t u, uint32_t s) {
    int32_t sum = 0;
    for (int k = 0; k < 32; k += 8)
        sum += static_cast<int32_t>(static_cast<uint8_t>(u >> k)) * static_cast<int8_t>(static_cast<uint8_t>(s >> k));
    return acc + static_cast<uint32_t>(sum);
}

// One word of VPMADDUBSW: `u`'s two bytes, unsigned, by `s`'s, signed, their sum saturated.
static uint16_t dotPairU8I8(uint16_t u, uint16_t s) {
    const int32_t sum = static_cast<int32_t>(u & 0xFF) * static_cast<int8_t>(s & 0xFF) +
                        static_cast<int32_t>(u >> 8) * static_cast<int8_t>(s >> 8);
    return static_cast<uint16_t>(sum > INT16_MAX ? INT16_MAX : sum < INT16_MIN ? INT16_MIN : sum);
}

// One dword of VPMADDWD: the two products of signed words, summed. Only four words of -32768 pass
// an int, and wrap.
static uint32_t dotPairI16(uint32_t x, uint32_t y) {
    const int32_t low = static_cast<int32_t>(static_cast<int16_t>(x & 0xFFFF)) * static_cast<int16_t>(y & 0xFFFF);
    const int32_t high = static_cast<int32_t>(static_cast<int16_t>(x >> 16)) * static_cast<int16_t>(y >> 16);
    return static_cast<uint32_t>(low) + static_cast<uint32_t>(high);
}

// The saturating packs: in each 128-bit half of rd, rs1's lanes of that half and then b's, each
// narrowed from `Wide` to `Narrow` and held to Narrow's range.
template <typename Wide, typename Narrow>
static void vecPack(CPUState& cpu, const Instruction& instr, const VectorReg& b) {
    const VectorReg a = cpu.vec[hwIndex(instr.rs1)];
    const Wide low = std::numeric_limits<Narrow>::min(), high = std::numeric_limits<Narrow>::max();
    const int per = static_cast<int>(16 / sizeof(Wide));   // wide lanes in a half
    const int n = static_cast<int>(encodedVecBytes(instr) / sizeof(Wide));
    VectorReg r{};
    for (int i = 0; i < n; ++i) {
        const int at = i / per * 2 * per + i % per;   // the narrow lane rs1's lane i lands in
        r.setLane<Narrow>(at, static_cast<Narrow>(std::clamp(a.lane<Wide>(i), low, high)));
        r.setLane<Narrow>(at + per, static_cast<Narrow>(std::clamp(b.lane<Wide>(i), low, high)));
    }
    cpu.vec[hwIndex(instr.rd)] = r;
}

// The registers an #asm instruction writes in part. x86 keeps the rest of a register written at
// 1 or 2 bytes, and the handlers of the ops that take their width from `size` (the BY_SIZE
// encodings) write all 64 bits, so the block puts the kept bits back.
static bool asmWritesPartOfRd(const EncoderInstruction& instr) {
    if (instr.size != 1 && instr.size != 2) return false;
    if (enc(instr.op).kind != EncDesc::EncKind::BY_SIZE) return false;
    return opshape::operandShape(instr.op).rd.isDef() && opshape::fixedRdClass(instr.op) == opshape::Cls::Gpr;
}

// A half float as the f32 of the same value, exact; a NaN keeps its payload and comes out quiet.
static float halfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16, exponent = (h >> 10) & 31, fraction = h & 0x3FF;
    if (exponent == 0) {
        const float magnitude = std::ldexp(static_cast<float>(fraction), -24);
        return sign ? -magnitude : magnitude;
    }
    uint32_t bits = sign | (exponent + 112) << 23 | fraction << 13;
    if (exponent == 31) bits = sign | 0x7F800000u | fraction << 13 | (fraction ? 0x00400000u : 0u);
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// An f32 as a half float, rounded as VCVTPS2PH's imm8 says: 0 to nearest even, 1 down, 2 up, 3
// toward zero, bit 2 the current mode. Past the largest half it is infinity, or that largest half
// where the rounding is toward it. A NaN keeps the top of its payload and comes out quiet.
static uint16_t floatToHalf(float x, uint8_t imm) {
    const uint16_t sign = std::signbit(x) ? 0x8000 : 0;
    if (std::isnan(x)) {
        uint32_t bits;
        std::memcpy(&bits, &x, sizeof bits);
        return static_cast<uint16_t>(sign | 0x7E00 | ((bits >> 13) & 0x3FF));
    }
    const double magnitude = std::fabs(static_cast<double>(x));
    if (magnitude == 0) return sign;
    if (std::isinf(magnitude)) return static_cast<uint16_t>(sign | 0x7C00);
    const bool nearest = (imm & 4) || (imm & 3) == 0;
    const bool awayFromZero = !nearest && (imm & 3) == (sign ? 1 : 2);
    const int exponent = std::max(std::ilogb(magnitude), -14);   // below 2^-14 the step stays 2^-24
    if (exponent > 15) return static_cast<uint16_t>(sign | (nearest || awayFromZero ? 0x7C00 : 0x7BFF));
    const double steps = std::ldexp(magnitude, 10 - exponent);   // in units of the half's last place
    const double rounded = nearest ? std::nearbyint(steps) : awayFromZero ? std::ceil(steps) : std::floor(steps);
    // A carry out of the fraction goes on into the exponent, and out of the largest half to infinity.
    return static_cast<uint16_t>(sign | (((exponent + 14) << 10) + static_cast<int>(rounded)));
}

// The AVX compare predicate (VCMPSD / VCMPSS imm8, Intel SDM table 3-1). Bit 4 only
// selects signaling vs quiet on a NaN, which changes an exception flag, never the
// result, so the low four bits decide. `ord` is "neither operand is a NaN"; C++'s
// ==, < and <= are already false on a NaN, which is what the ordered forms need.
template <typename T>
static bool avxComparePredicate(T a, T b, uint8_t imm) {
    const bool ord = !std::isnan(a) && !std::isnan(b);
    switch (static_cast<AvxPred>(imm & 0x0F)) {
        case AvxPred::EQ_OQ:    return a == b;
        case AvxPred::LT_OS:    return a < b;
        case AvxPred::LE_OS:    return a <= b;
        case AvxPred::UNORD_Q:  return !ord;
        case AvxPred::NEQ_UQ:   return !(a == b);
        case AvxPred::NLT_US:   return !(a < b);
        case AvxPred::NLE_US:   return !(a <= b);
        case AvxPred::ORD_Q:    return ord;
        case AvxPred::EQ_UQ:    return !ord || a == b;
        case AvxPred::NGE_US:   return !(a >= b);
        case AvxPred::NGT_US:   return !(a > b);
        case AvxPred::FALSE_OQ: return false;
        case AvxPred::NEQ_OQ:   return ord && a != b;
        case AvxPred::GE_OS:    return a >= b;
        case AvxPred::GT_OS:    return a > b;
        case AvxPred::TRUE_UQ:  return true;
        default:   // the mask above folded every bit-4 form onto these sixteen
            throw std::logic_error("avxComparePredicate: unreachable");
    }
}

// An immediate setting a bit its op reserves (InstrDesc::imm_defined_bits) is refused, as the
// encoder refuses it.
static void requireDefinedImm(const Instruction& instr) {
    if (!immWithinDefinedBits(instr.op, instr.imm))
        throw std::runtime_error(std::string("interpreter: ") + desc(instr.op).mnemonic + "'s immediate " +
                                 std::to_string(instr.imm) + " sets a reserved bit");
}

// Lane i (T-sized) of `r`: all ones where the predicate holds on lane i of a and b, else zero.
template <typename T>
static void avxCompareLane(VectorReg& r, const VectorReg& a, const VectorReg& b, size_t i, uint8_t imm) {
    T x, y;
    std::memcpy(&x, reinterpret_cast<const char*>(&a) + i * sizeof(T), sizeof(T));
    std::memcpy(&y, reinterpret_cast<const char*>(&b) + i * sizeof(T), sizeof(T));
    std::memset(reinterpret_cast<char*>(&r) + i * sizeof(T), avxComparePredicate(x, y, imm) ? 0xFF : 0x00,
                sizeof(T));
}

// VCMPSD / VCMPSS with T = double / float: the low lane of the result is the mask; the
// rest of the low 128 bits come from `a` (xs1), the bytes above them zeroed after the switch
// (VEX.128).
template <typename T>
static VectorReg avxScalarCompareMask(const VectorReg& a, const VectorReg& b, uint8_t imm) {
    VectorReg r = a;
    avxCompareLane<T>(r, a, b, 0, imm);
    return r;
}

// VCMPPD / VCMPPS: every lane of the `bytes` a mask, the bytes above them zero.
template <typename T>
static VectorReg avxPackedCompareMask(const VectorReg& a, const VectorReg& b, uint8_t imm, uint32_t bytes) {
    VectorReg r{};
    for (size_t i = 0; i < bytes / sizeof(T); ++i) avxCompareLane<T>(r, a, b, i, imm);
    return r;
}

// VCMPPD / VCMPPS into a k register: bit i where the predicate holds on lane i, the bits above
// the lanes zero.
template <typename T>
static uint64_t avxPackedCompareBits(const VectorReg& a, const VectorReg& b, uint8_t imm, uint32_t bytes) {
    uint64_t k = 0;
    for (size_t i = 0; i < bytes / sizeof(T); ++i)
        if (avxComparePredicate(a.lane<T>(static_cast<int>(i)), b.lane<T>(static_cast<int>(i)), imm)) k |= uint64_t(1) << i;
    return k;
}

// VPCMP[U]Q / VPCMP[U]D into a k register, T the lane's signedness: imm 0 EQ, 1 LT, 2 LE, 3 FALSE,
// 4 NE, 5 NLT, 6 NLE, 7 TRUE.
template <typename T>
static uint64_t intPackedCompareBits(const VectorReg& a, const VectorReg& b, uint8_t imm, uint32_t bytes) {
    uint64_t k = 0;
    for (size_t i = 0; i < bytes / sizeof(T); ++i) {
        const T x = a.lane<T>(static_cast<int>(i)), y = b.lane<T>(static_cast<int>(i));
        bool holds = false;
        switch (imm & 7) {
            case 0: holds = x == y; break;
            case 1: holds = x < y; break;
            case 2: holds = x <= y; break;
            case 3: holds = false; break;
            case 4: holds = x != y; break;
            case 5: holds = !(x < y); break;
            case 6: holds = !(x <= y); break;
            case 7: holds = true; break;
        }
        if (holds) k |= uint64_t(1) << i;
    }
    return k;
}

//==============================================================================
// Sized-Integer Truncation
//==============================================================================
//
// Trim the destination GPR to the operand width recorded on the IR
// instruction. IRGen's `applySizedTrunc` tags every arith / bitwise /
// shift op whose result type is < 8 bytes wide with `instr.size` (1/2/4)
// and the FLAG_SIGNED flag for i8/i16/i32 / int / char. Without this
// trim the ALU op leaves carry / wrap bits in bits 32+ of the underlying
// 64-bit GPR slot, and any subsequent op that reads the slot at full
// width (shift, bitwise, compare, copy) silently consumes them. Mirrors
// x86's auto-zero-extend on 32-bit destinations (Intel SDM Vol 1
// §3.4.1.1) but extended to all narrower widths uniformly so the
// interpreter doesn't have to reproduce x86's per-form rules.
//
// size == 8 (or 0, meaning "no hint") → no-op. Same for FP slots — the
// flag is only set for integer arithmetic, FP ops never set it.
namespace {
// Indexed by Instruction::size — only 1/2/4 are meaningful (8 = native
// width = no truncation; 0/3/5/6/7 are unused but listed so the table
// indexer doesn't need bounds checks).
static constexpr uint64_t kSizeMasks[8] = {
    0,                            // [0] unused
    0xFFULL,                      // [1] u8
    0xFFFFULL,                    // [2] u16
    0,                            // [3] unused
    0xFFFFFFFFULL,                // [4] u32
    0, 0, 0,                      // [5..7] unused
};

} // namespace

// See the interpreter.h declaration.
void Interpreter::canonicalizeNarrowValue(GPReg& reg, const Instruction& instr) {
    canonicalizeNarrowWidth(reg, instr.size, (instr.flags & FLAG_SIGNED) != 0);
}

// See the interpreter.h declaration.
void Interpreter::canonicalizeNarrowWidth(GPReg& reg, uint8_t size, bool isSigned) {
    // `narrowToWidth` (inphorm/encoder_instruction.h) is the one definition of this
    // arithmetic, shared with const_prop's fold paths: a fold that disagrees with
    // this line is a fold-vs-runtime divergence.
    reg.val = narrowToWidth(reg.val, size, isSigned);
}

//==============================================================================
// JIT Dispatch Helper
//==============================================================================

// Call native code: through the marshal stub when the call needs it (FP or stack args, an
// FP or register-pair return, ...), else directly with the four integer register args
// `regs` -- the ABI's own array in mctx.
static int64_t invokeNative(void* marshalStub, MarshalCtx& mctx, bool needsMarshal, const int64_t* regs) {
    if (needsMarshal) {
        auto marshal = reinterpret_cast<int64_t(*)(MarshalCtx*)>(marshalStub);
        return marshal(&mctx);
    }
    auto fn = reinterpret_cast<int64_t(*)(int64_t, int64_t, int64_t, int64_t)>(mctx.fn);
    return fn(regs[0], regs[1], regs[2], regs[3]);
}

void Interpreter::callJitCode(ExecutionContext& ctx, Instruction& instr,
                              void* jitCode, bool managesShadow) {
    JIT_DEBUG_PRINT("CALL fn=%s jitCode=%p managesShadow=%d numArgs=%zu\n",
            instr.funcName().c_str(), jitCode, (int)managesShadow, instr.callArgs.size());
    MarshalCtx mctx = {};
    mctx.fn = jitCode;
    bool fpReturn = instr.isResultFP();
    mctx.fpReturn = fpReturn ? 1 : 0;
    int64_t result;

#ifdef _WIN32
    // Win64: positional 4-slot model. regArgs[i] -> RCX/RDX/R8/R9 (or XMM0-3 per
    // xmmMask); 5th+ args already stored above the shadow area by codegen.
    for (size_t i = 0; i < instr.callArgs.size() && i < x64::NUM_PARAM_REGS; ++i) {
        if (instr.xmmArgMask & (1u << i)) {
            mctx.regArgs[i] = ctx.cpu.vec[hwIndex(instr.callArgs[i])].i64[0];
        } else {
            mctx.regArgs[i] = ctx.cpu.gpr[hwIndex(instr.callArgs[i])];
        }
    }
    mctx.xmmMask = instr.xmmArgMask;
    mctx.overflowArgs = reinterpret_cast<int64_t*>(
        ctx.cpu.gpr[x64::RSP] + x64::SHADOW_SPACE_SIZE);
    mctx.numOverflow = instr.numStackArgs();
    mctx.isVariadic = instr.hasFlag(FLAG_CALL_VARIADIC) ? 1 : 0;

    bool needsMarshal = instr.xmmArgMask || fpReturn || instr.numStackArgs() > 0;
    result = invokeNative(getJitMarshalStub(), mctx, needsMarshal, mctx.regArgs);
#else
    // SysV: CCLowering's COPYs already placed the classified register args in
    // their param registers (int -> PARAM_REG[0..], FP -> XMM_PARAM_REG[0..]) and
    // stored the stack args, so read the param registers DIRECTLY -- interleave-
    // safe. callArgs is the compacted register-arg list and xmmArgMask bit i its
    // i-th entry's class, so the k-th int register arg lives in PARAM_REG[k], the
    // k-th FP register arg in XMM_PARAM_REG[k].
    uint32_t numXmm = 0;
    for (size_t i = 0; i < instr.callArgs.size(); ++i)
        if (instr.xmmArgMask & (1u << i)) ++numXmm;
    const uint32_t numGpr = static_cast<uint32_t>(instr.callArgs.size()) - numXmm;
    if (numGpr > static_cast<uint32_t>(x64::NUM_PARAM_REGS) ||
        numXmm > static_cast<uint32_t>(x64::NUM_XMM_PARAM_REGS))
        throw std::logic_error("callJitCode: a lowered SysV call has more register args than param registers");
    for (uint32_t k = 0; k < numGpr; ++k)
        mctx.gpr[k] = ctx.cpu.gpr[x64::PARAM_REG[k]];
    for (uint32_t k = 0; k < numXmm; ++k)
        mctx.xmm[k] = ctx.cpu.vec[x64::XMM_PARAM_REG[k]].i64[0];
    mctx.numGpr = numGpr;
    mctx.numXmm = numXmm;
    // Overflow args live where codegen stored them: [RSP + SHADOW_SPACE_SIZE]
    // (SHADOW is 0 on SysV), in stackOrd (source) order.
    mctx.numStack = instr.numStackArgs();
    mctx.stackArgs = instr.numStackArgs() > 0
        ? reinterpret_cast<int64_t*>(ctx.cpu.gpr[x64::RSP] + x64::SHADOW_SPACE_SIZE)
        : nullptr;

    // Fast path only for <=4 integer args, no FP, no overflow: a plain 4-arg C
    // call passes gpr[0..3] in RDI/RSI/RDX/RCX. Everything else (FP args, 5-6
    // int args, or stack overflow) needs the stub.
    // A SysV aggregate of 9..16 bytes returns in a register PAIR, and only the
    // stub records the second half (see MarshalCtx::retGpr/retXmm), so such a
    // call must not take the direct fast path.
    //
    // Recognised from the type's SHAPE alone -- an aggregate kind and a size in
    // 9..16 -- with no TypeRegistry needed. Which halves are INTEGER and which
    // are SSE does need the registry, but not here: the stub records all four
    // registers and the IR that follows the call reads whichever ones its own
    // classification chose.
    const bool aggPairReturn =
        instr.callReturnType() && instr.callReturnType()->isPairSizedAggregate();

    bool needsMarshal = numXmm > 0 || fpReturn || instr.numStackArgs() > 0 ||
                        numGpr > 4 || aggPairReturn;
    result = invokeNative(getJitMarshalStub(), mctx, needsMarshal, mctx.gpr);
#endif

    if (managesShadow) {
        ctx.cpu.gpr[x64::RSP] += x64::SHADOW_SPACE_SIZE + instr.overflowBytes();
    }

#ifndef _WIN32
    // Publish the register PAIR a SysV aggregate return came back in, so the
    // moves IRGen emitted after this CALL read the real values rather than
    // whatever the emulated registers happened to hold.
    if (aggPairReturn) {
        ctx.cpu.gpr[x64::RAX] = mctx.retGpr[0];
        ctx.cpu.gpr[x64::RDX] = mctx.retGpr[1];
        ctx.cpu.vec[0].i64[0] = mctx.retXmm[0];
        ctx.cpu.vec[1].i64[0] = mctx.retXmm[1];
        return;   // no single "result" to canonicalize; it is not a scalar
    }
#endif

    if (fpReturn) {
        ctx.cpu.vec[x64::XMM_RET_REG].i64[0] = result;
    } else {
        ctx.cpu.gpr[x64::RAX] = result;
        if (x64::isPhysicalIndex(instr.callResult())) {
            ctx.cpu.gpr[hwIndex(instr.callResult())] = result;
        }
        canonicalizeCallResult(ctx, instr);
    }
}

// See the interpreter.h declaration for why this boundary exists.
void Interpreter::canonicalizeCallResult(ExecutionContext& ctx,
                                         const Instruction& instr) {
    if (instr.isResultFP()) return;
    canonicalizeNarrowValue(ctx.cpu.gpr[x64::RAX], instr);
    // Safe only because every caller of THIS entry point has already copied
    // RAX into callResult; the actor intercept has not, so it canonicalizes
    // RAX alone via canonicalizeNarrowValue.
    if (x64::isPhysicalIndex(instr.callResult()))
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.callResult())], instr);
}

// Effective address [gpr[base] + gpr[index]*scale + disp] shared by
// every scalar mem-form op (the address-mode-folding SIB convention:
// absent index = NO_REG; scale<=1 means *1, matching LEA). Callers
// pick which instruction slots hold base/index -- rs1/rs2 for loads,
// rd/rs2 for stores, rs2/rs3 for load-fused ALU/CMP and VEX scalar
// mem forms. True vector/gather ops keep their own per-lane math.
// Base address of an #asm segment override (0x64 = FS, 0x65 = GS).
//
// Emitted machine code gets this for free -- the CPU applies the segment. The
// interpreter computes a flat linear address and dereferences it as an ordinary
// C++ pointer, so it has to add the base itself or it reads whatever lives at
// the raw displacement.
//
// Each platform serves exactly one segment -- the one its TLS ABI uses, so this
// agrees with what tls_runtime.cpp and the JIT lowering already assume. Asking
// for the other is a compiler bug (nothing should emit it), not user input, so
// it throws rather than guessing a base.
static inline int64_t segmentBase(uint8_t seg) {
#ifdef _WIN32
    // User-mode GS is the TEB, and the TEB's self-pointer at gs:[0x30] IS the
    // segment base -- the same identity tls_runtime.cpp relies on to reach
    // gs:[0x1480 + 8*idx].
    if (seg == 0x65) return static_cast<int64_t>(__readgsqword(0x30));
    throw std::runtime_error("interpreter: FS segment override is not "
                             "addressable on Win64 (GS/TEB is)");
#else
    // x86-64 SysV TLS ABI: fs:[0] holds the thread pointer, which is the FS
    // base (the self-slot).
    if (seg == 0x64) {
        void* tp = nullptr;
        __asm__ __volatile__("mov %%fs:0, %0" : "=r"(tp));
        return reinterpret_cast<int64_t>(tp);
    }
    throw std::runtime_error("interpreter: GS segment override is not used by "
                             "the SysV TLS ABI (FS is)");
#endif
}

// Which slots hold the memory base and index is declared PER OP by the encoder
// (`InstrDesc::mem_base_pos`), so read it from there rather than restating it
// at every call site: Rs1 -> (rs1, rs2) for loads and LEA, Rd -> (rd, rs2) for
// stores, Rs2 -> (rs2, rs3) for the load-fused and VEX 3-operand forms.
//
// Spelling it out per call site would make the interpreter a hand-written mirror
// of that table, free to drift silently, since a wrong slot is a wrong ADDRESS
// rather than a build error. The mapping is mem_access.h's memBaseReg /
// memIndexReg.
static inline int32_t addrDisp(const Instruction& instr) {
    return operandAs<OpndAddr>(instr, "a register address").disp;
}
static inline int8_t addrScale(const Instruction& instr) {
    return operandAs<OpndAddr>(instr, "a register address").scale;
}

// A load from outside user-mode canonical space (null page, kernel half) is about to fault:
// name the function, instruction and base register first, while they are still known.
static void reportBadLoadAddr(const ExecutionContext& ctx, const Instruction& instr, int64_t addr, uint8_t sz) {
    if ((uint64_t)addr >= 0x10000 && (uint64_t)addr <= 0x00007FFFFFFFFFFFULL) return;
    fprintf(stderr, "[BADADDR] %s addr=%llx fn=%s idx=%zu rs1=%d(val=%llx) disp=%d sz=%d\n",
            opToString(instr.op), (unsigned long long)addr,
            ctx.currentFunction ? ctx.currentFunction->name.c_str() : "?",
            ctx.instrIndex,
            (int)instr.rs1.num(), (unsigned long long)(int64_t)ctx.cpu.gpr[hwIndex(instr.rs1)],
            (int)addrDisp(instr), (int)sz);
    fflush(stderr);
}

// UCOMISS / UCOMISD flags, register or memory form: an unordered compare (a NaN on either side)
// sets ZF, PF and CF; otherwise ZF is equality and CF is less-than. SF and OF clear. One copy for
// the four forms.
template <typename T>
static inline void ucomiFlags(RFlags& f, T a, T b) {
    f.PF = std::isnan(a) || std::isnan(b);
    if (f.PF) {
        f.ZF = true;
        f.CF = true;
    } else {
        f.ZF = (a == b);
        f.CF = (a < b);
    }
    f.SF = false;
    f.OF = false;
}

// rd = a OP b for a packed op whose second operand is not a register -- a pool constant in
// every qword (_RC) or a memory operand (_RM_MEM) -- over the instruction's width. The bytes
// above it are zero, as the VEX / EVEX write leaves them.
VectorReg packedBinaryLanes(const Instruction& instr, const VectorReg& a, const VectorReg& b) {
    const int bytes = static_cast<int>(encodedVecBytes(instr));
    VectorReg r{};
    const auto q = [](const VectorReg& v, int i) { return static_cast<uint64_t>(v.i64[i]); };
    // The dword lanes' ops: floats or signed / wrapping dwords.
    switch (instr.op) {
        case Op::VADDPS_RM_MEM: case Op::VADDPS_RC: case Op::VSUBPS_RC: case Op::VMULPS_RC:
        case Op::VSUBPS_RM_MEM: case Op::VMULPS_RM_MEM:
        case Op::VPADDD_RC: case Op::VPSUBD_RC: case Op::VPCMPGTD_RC:
            for (int i = 0; i < bytes / 4; i++) {
                const uint32_t x = static_cast<uint32_t>(a.i32[i]), y = static_cast<uint32_t>(b.i32[i]);
                switch (instr.op) {
                    case Op::VADDPS_RM_MEM: case Op::VADDPS_RC: r.f[i] = a.f[i] + b.f[i]; break;
                    case Op::VSUBPS_RM_MEM: case Op::VSUBPS_RC: r.f[i] = a.f[i] - b.f[i]; break;
                    case Op::VMULPS_RM_MEM: case Op::VMULPS_RC: r.f[i] = a.f[i] * b.f[i]; break;
                    case Op::VPADDD_RC:   r.i32[i] = static_cast<int32_t>(x + y); break;
                    case Op::VPSUBD_RC:   r.i32[i] = static_cast<int32_t>(x - y); break;
                    case Op::VPCMPGTD_RC: r.i32[i] = a.i32[i] > b.i32[i] ? -1 : 0; break;
                    default: throw std::logic_error("packed dword op: " + renderInstr(instr));
                }
            }
            return r;
        default:
            break;
    }
    for (int i = 0; i < bytes / 8; i++) {
        switch (instr.op) {
            case Op::VADDPD_RC: case Op::VADDPD_RM_MEM: r.d[i] = a.d[i] + b.d[i]; break;
            case Op::VSUBPD_RC: case Op::VSUBPD_RM_MEM: r.d[i] = a.d[i] - b.d[i]; break;
            case Op::VMULPD_RC: case Op::VMULPD_RM_MEM: r.d[i] = a.d[i] * b.d[i]; break;
            case Op::VPAND_RC: case Op::VPAND_RM_MEM:   r.i64[i] = static_cast<int64_t>(q(a, i) & q(b, i)); break;
            case Op::VPOR_RC:                           r.i64[i] = static_cast<int64_t>(q(a, i) | q(b, i)); break;
            case Op::VPXOR_RC: case Op::VPXOR_RM_MEM:   r.i64[i] = static_cast<int64_t>(q(a, i) ^ q(b, i)); break;
            case Op::VPADDQ_RC: case Op::VPADDQ_RM_MEM: r.i64[i] = static_cast<int64_t>(q(a, i) + q(b, i)); break;
            case Op::VPSUBQ_RC: case Op::VPSUBQ_RM_MEM: r.i64[i] = static_cast<int64_t>(q(a, i) - q(b, i)); break;
            case Op::VPCMPGTQ_RM_MEM:                   r.i64[i] = a.i64[i] > b.i64[i] ? -1 : 0; break;
            default: throw std::logic_error("packed op without a register second operand: " + renderInstr(instr));
        }
    }
    return r;
}

// A masked VSIB gather (VGATHERDPS / VPGATHERDD / VGATHERDPD with dword indices, VGATHERQPD
// with qwords): lane i of `laneBytes` (4 or 8) loads [rs2 + idx[i]*scale + disp] when its mask
// lane (rs1) has the sign bit set -- VectorReg's signed lane views make that `< 0`; idx[i] is
// the i-th dword or qword of rs3 (`qwordIndex`). The data is copied as bytes, so float and
// integer lanes are one case. Native gather leaves the mask fully zeroed after the
// instruction, so the whole 256-bit mask is cleared.
static void gatherIndexed(ExecutionContext& ctx, const Instruction& instr, size_t laneBytes, bool qwordIndex) {
    const uint8_t  scale = addrScale(instr) ? addrScale(instr) : 1;
    const int32_t  disp  = addrDisp(instr);
    const uint8_t* base  = reinterpret_cast<const uint8_t*>(ctx.cpu.gpr[hwIndex(instr.rs2)].val);
    const int lanes = static_cast<int>(encodedVecBytes(instr) / laneBytes);
    // The lanes it loads: a k write mask's bits (the EVEX forms), else the sign of each lane of
    // the vector mask in rs1 (AVX2). Either mask is cleared: every lane completed.
    const bool kMask = instr.mask != NO_REG;
    uint64_t* k = kMask ? &ctx.cpu.k[hwIndex(instr.mask)] : nullptr;
    VectorReg* mask = kMask ? nullptr : &ctx.cpu.vec[hwIndex(instr.rs1)];
    uint8_t* dst = reinterpret_cast<uint8_t*>(&ctx.cpu.vec[hwIndex(instr.rd)]);
    for (int i = 0; i < lanes; i++) {
        const bool on = kMask ? ((*k >> i) & 1) != 0 : laneBytes == 4 ? mask->i32[i] < 0 : mask->i64[i] < 0;
        if (on) {
            const int64_t idx = qwordIndex ? ctx.cpu.vec[hwIndex(instr.rs3)].i64[i] : int64_t(ctx.cpu.vec[hwIndex(instr.rs3)].i32[i]);
            const uint8_t* p = base + idx * scale + disp;
            std::memcpy(dst + i * laneBytes, p, laneBytes);
        }
    }
    // A VEX or EVEX write zeroes the register above its length, whatever the mask left.
    std::memset(dst + encodedVecBytes(instr), 0, sizeof(VectorReg) - encodedVecBytes(instr));
    if (kMask) *k = 0;
    else *mask = {};
}

// A shift of every `S`-wide lane by an immediate, for PSLL/PSRL/PSRA (SSE) and VPSLL/VPSRL/VPSRA
// (VEX): `bytes` is the width written, 16, 32 or 64; the bytes above it are zeroed (as the
// interpreter's SSE ops do at 16). Per the SDM, a count at or past the lane width gives zeros for
// a logical shift and the sign fill for an arithmetic one (the count clamped to width-1, which
// already produces it). `src` is read whole before `dst` is written: in the 3-address form they
// may be the same register. One copy for the twelve handlers.
enum class LaneShift { Left, RightLogical, RightArith };

template <typename S>
static inline void shiftLanesImm(VectorReg& dst, const VectorReg& src, unsigned imm,
                                 LaneShift kind, int bytes) {
    using U = std::make_unsigned_t<S>;
    constexpr unsigned bits = sizeof(S) * 8;
    S lanes[sizeof(VectorReg) / sizeof(S)] = {};
    std::memcpy(lanes, &src, static_cast<size_t>(bytes));
    const int n = bytes / static_cast<int>(sizeof(S));
    for (int i = 0; i < n; ++i) {
        switch (kind) {
            case LaneShift::Left:
                lanes[i] = imm >= bits ? S(0) : static_cast<S>(static_cast<U>(lanes[i]) << imm);
                break;
            case LaneShift::RightLogical:
                lanes[i] = imm >= bits ? S(0) : static_cast<S>(static_cast<U>(lanes[i]) >> imm);
                break;
            case LaneShift::RightArith:
                lanes[i] = static_cast<S>(lanes[i] >> (imm >= bits ? bits - 1 : imm));
                break;
        }
    }
    std::memcpy(&dst, lanes, sizeof(lanes));
}

// (hi:lo) / d for hi < d -- the caller's overflow check guarantees the quotient fits 64 bits.
static inline uint64_t udiv128(uint64_t hi, uint64_t lo, uint64_t d, uint64_t* rem) {
#if defined(_MSC_VER)
    return _udiv128(hi, lo, d, rem);
#else
    const unsigned __int128 n = (static_cast<unsigned __int128>(hi) << 64) | lo;
    *rem = static_cast<uint64_t>(n % d);
    return static_cast<uint64_t>(n / d);
#endif
}

// Single-operand x86 (i)div as #asm writes it: the dividend is the double-width pair (AX,
// DX:AX, EDX:EAX, RDX:RAX), the quotient goes to its low half (AL / AX / EAX / RAX) and the
// remainder to its high half (AH / DX / EDX / RDX). A zero divisor, or a quotient the width
// cannot hold, is a divide error, as on hardware -- never a truncated answer.
// x86's one-operand multiply, `mul r` / `imul r`: RDX:RAX = RAX * r at 8 bytes, EDX:EAX at 4,
// DX:AX at 2, AX = AL * r at 1, each written as the hardware writes that width (a 4-byte write
// zero-extends, a narrower one keeps the bits above). CF and OF say the high half is significant:
// nonzero for `mul`, other than the low half's sign extension for `imul`.
static void execX86Mul(CPUState& cpu, uint64_t srcRaw, uint8_t size, bool isSigned) {
    const uint64_t rax = static_cast<uint64_t>(cpu.gpr[x64::RAX].val);
    bool significant = false;
    if (size == 8) {
        uint64_t hi = 0, lo = 0;
        mulWide64(rax, srcRaw, isSigned, &hi, &lo);
        significant = isSigned ? hi != static_cast<uint64_t>(static_cast<int64_t>(lo) >> 63) : hi != 0;
        cpu.gpr[x64::RAX].val = static_cast<int64_t>(lo);
        cpu.gpr[x64::RDX].val = static_cast<int64_t>(hi);
    } else {
        // The product of two `bits`-wide operands fits in 2 * bits <= 32 bits, so in a uint64.
        const unsigned bits = size * 8u;
        const uint64_t mask = (uint64_t(1) << bits) - 1;
        uint64_t p = 0;
        if (isSigned) {
            const int64_t a = static_cast<int64_t>(rax << (64 - bits)) >> (64 - bits);
            const int64_t b = static_cast<int64_t>(srcRaw << (64 - bits)) >> (64 - bits);
            const int64_t ps = a * b;
            p = static_cast<uint64_t>(ps);
            significant = ps != (static_cast<int64_t>(p << (64 - bits)) >> (64 - bits));
        } else {
            p = (rax & mask) * (srcRaw & mask);
            significant = (p >> bits) != 0;
        }
        const uint64_t lo = p & mask;
        const uint64_t hi = (p >> bits) & mask;
        if (size == 1) {
            cpu.gpr[x64::RAX].set16(static_cast<int16_t>(p & 0xFFFF));
        } else if (size == 2) {
            cpu.gpr[x64::RAX].set16(static_cast<int16_t>(lo));
            cpu.gpr[x64::RDX].set16(static_cast<int16_t>(hi));
        } else {
            cpu.gpr[x64::RAX].set32(static_cast<int32_t>(lo));
            cpu.gpr[x64::RDX].set32(static_cast<int32_t>(hi));
        }
    }
    cpu.flags.CF = significant;
    cpu.flags.OF = significant;
}

static void execX86Div(CPUState& cpu, uint64_t divisorRaw, uint8_t size, bool isSigned) {
    const uint64_t rax = static_cast<uint64_t>(cpu.gpr[x64::RAX].val);
    const uint64_t rdx = static_cast<uint64_t>(cpu.gpr[x64::RDX].val);
    auto divideError = [&](const char* why) {
        throw std::runtime_error(std::string("#asm: ") + (isSigned ? "idiv" : "div") +
                                 " divide error: " + why);
    };
    if (size == 8) {
        if (divisorRaw == 0) divideError("division by zero");
        if (!isSigned) {
            if (rdx >= divisorRaw) divideError("quotient overflows 64 bits");
            uint64_t r = 0;
            const uint64_t q = udiv128(rdx, rax, divisorRaw, &r);
            cpu.gpr[x64::RAX].val = static_cast<int64_t>(q);
            cpu.gpr[x64::RDX].val = static_cast<int64_t>(r);
            return;
        }
        // Divide the magnitudes; the quotient's sign is the operands' XOR, the remainder's the
        // dividend's.
        const bool negN = static_cast<int64_t>(rdx) < 0;
        const bool negD = static_cast<int64_t>(divisorRaw) < 0;
        uint64_t nlo = rax, nhi = rdx;
        if (negN) { nlo = ~rax + 1; nhi = ~rdx + (nlo == 0 ? 1 : 0); }
        const uint64_t ad = negD ? ~divisorRaw + 1 : divisorRaw;
        if (nhi >= ad) divideError("quotient overflows 64 bits");
        uint64_t ra = 0;
        const uint64_t qa = udiv128(nhi, nlo, ad, &ra);
        const bool negQ = negN != negD;
        const uint64_t qLimit = negQ ? (uint64_t(1) << 63) : (uint64_t(1) << 63) - 1;
        if (qa > qLimit) divideError("quotient overflows 64 bits");
        cpu.gpr[x64::RAX].val = static_cast<int64_t>(negQ ? ~qa + 1 : qa);
        cpu.gpr[x64::RDX].val = static_cast<int64_t>(negN ? ~ra + 1 : ra);
        return;
    }
    const unsigned bits = size * 8u;
    const uint64_t mask = (uint64_t(1) << bits) - 1;
    const uint64_t lo = rax & mask;
    const uint64_t hi = (size == 1 ? rax >> 8 : rdx) & mask;
    const uint64_t d = divisorRaw & mask;
    if (d == 0) divideError("division by zero");
    uint64_t q = 0, r = 0;
    if (isSigned) {
        // The dividend is 2*bits <= 64 wide, so it and the divisor sign-extend into int64,
        // and only 32-bit's INT64_MIN / -1 could overflow the C++ division itself.
        const unsigned w = 2 * bits;
        const uint64_t nU = (hi << bits) | lo;
        const int64_t n = (w == 64) ? static_cast<int64_t>(nU)
                                    : static_cast<int64_t>(nU << (64 - w)) >> (64 - w);
        const int64_t dv = static_cast<int64_t>(d << (64 - bits)) >> (64 - bits);
        if (n == INT64_MIN && dv == -1) divideError("quotient overflows the width");
        const int64_t qs = n / dv;
        const int64_t qMax = (int64_t(1) << (bits - 1)) - 1;
        if (qs > qMax || qs < -qMax - 1) divideError("quotient overflows the width");
        q = static_cast<uint64_t>(qs) & mask;
        r = static_cast<uint64_t>(n % dv) & mask;
    } else {
        const uint64_t n = (hi << bits) | lo;
        q = n / d;
        if (q > mask) divideError("quotient overflows the width");
        r = n % d;
    }
    if (size == 1) {
        cpu.gpr[x64::RAX].set16(static_cast<int16_t>((r << 8) | q));
    } else if (size == 2) {
        cpu.gpr[x64::RAX].set16(static_cast<int16_t>(q));
        cpu.gpr[x64::RDX].set16(static_cast<int16_t>(r));
    } else {
        cpu.gpr[x64::RAX].set32(static_cast<int32_t>(q));
        cpu.gpr[x64::RDX].set32(static_cast<int32_t>(r));
    }
}

static inline int64_t effectiveAddr(const CPUState& cpu, const Instruction& instr) {
    const VReg base  = memBaseReg(instr.core());
    const VReg index = memIndexReg(instr.core());
    const OpndAddr& a = operandAs<OpndAddr>(instr, "a register address");
    int64_t addr = a.disp;
    // An ABSENT base is the ABSOLUTE form (SIB.base=101 + mandatory disp32),
    // which is what #asm produces for `gs:[0x1480 + rcx*8]`. gpr[] must not be
    // indexed with NO_REG: it is 0xFFFF, so that read is far out of bounds --
    // a second, independent fault in the same expression.
    if (base != NO_REG) addr += cpu.gpr[hwIndex(base)];
    if (index != NO_REG) {
        int64_t mult = (a.scale > 1) ? a.scale : 1;
        addr += static_cast<int64_t>(cpu.gpr[hwIndex(index)]) * mult;
    }
    // Ordinary codegen never sets a segment, so this is off the hot path for
    // everything except #asm-authored operands.
    if (a.seg != 0) addr += segmentBase(a.seg);
    return addr;
}

// A widening op (VPMOVZX / VPMOVSX, VCVTDQ2PD, VCVTPS2PD, VCVTPH2PS): the destination's width in D
// lanes, lane i the conversion by f of source element i, an S. The elements are the low bytes of rs1, or
// consecutive ones at the memory operand (the _RM forms, whose rs1 is the base register) --
// exactly as many as the lanes, so nothing past them is read.
template <typename D, typename S, typename F>
void widenLanesBy(ExecutionContext& ctx, const Instruction& instr, F f) {
    const int n = static_cast<int>(encodedVecBytes(instr) / sizeof(D));
    VectorReg src{};
    if (opshape::rs1IsXmm(instr.core())) src = ctx.cpu.vec[hwIndex(instr.rs1)];
    else std::memcpy(&src, reinterpret_cast<const void*>(effectiveAddr(ctx.cpu, instr)), n * sizeof(S));
    VectorReg r{};
    for (int i = 0; i < n; ++i) r.setLane<D>(i, f(src.lane<S>(i)));
    ctx.cpu.vec[hwIndex(instr.rd)] = r;
}
// By C++'s conversion: an integer's extension is S's signedness.
template <typename D, typename S>
void widenLanes(ExecutionContext& ctx, const Instruction& instr) {
    widenLanesBy<D, S>(ctx, instr, [](S x) { return static_cast<D>(x); });
}

// A same-width or narrowing conversion (VCVTPS2DQ, VCVTDQ2PS; VCVTPD2PS, VCVTTPD2DQ), whose
// width is its SOURCE's: each S lane of rs1 converted by f into a D, lane i of the destination
// (packed into its low bytes when D is narrower), the rest zero.
template <typename D, typename S, typename F>
VectorReg convertedLanes(ExecutionContext& ctx, const Instruction& instr, F f) {
    const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
    const int n = static_cast<int>(encodedVecBytes(instr) / sizeof(S));
    VectorReg r{};
    for (int i = 0; i < n; ++i) r.setLane<D>(i, f(a.lane<S>(i)));
    return r;
}
template <typename D, typename S, typename F>
void convertLanes(ExecutionContext& ctx, const Instruction& instr, F f) {
    ctx.cpu.vec[hwIndex(instr.rd)] = convertedLanes<D, S>(ctx, instr, f);
}

// VBLENDVPS / VBLENDVPD: lane i of rs2 where the T-wide lane i of the mask (rs3) has its sign bit
// set, else of rs1, over the width.
template <typename T>
void blendLanes(CPUState& cpu, const Instruction& instr) {
    const VectorReg a = cpu.vec[hwIndex(instr.rs1)], b = cpu.vec[hwIndex(instr.rs2)];
    const VectorReg m = cpu.vec[hwIndex(instr.rs3)];
    const int n = static_cast<int>(encodedVecBytes(instr) / sizeof(T));
    VectorReg r{};
    for (int i = 0; i < n; ++i) r.setLane<T>(i, m.lane<T>(i) < 0 ? b.lane<T>(i) : a.lane<T>(i));
    cpu.vec[hwIndex(instr.rd)] = r;
}

// Width-exact scalar memory access. Loads return the value extended to
// 64 bits per `isSigned`; stores truncate to `size` bytes. size 0 is
// treated as 8 (qword) by the callers before they get here.
static inline int64_t loadSized(int64_t addr, uint8_t size, bool isSigned) {
    switch (size) {
        case 1: return isSigned
            ? static_cast<int64_t>(*reinterpret_cast<int8_t*>(addr))
            : static_cast<int64_t>(*reinterpret_cast<uint8_t*>(addr));
        case 2: return isSigned
            ? static_cast<int64_t>(*reinterpret_cast<int16_t*>(addr))
            : static_cast<int64_t>(*reinterpret_cast<uint16_t*>(addr));
        case 4: return isSigned
            ? static_cast<int64_t>(*reinterpret_cast<int32_t*>(addr))
            : static_cast<int64_t>(*reinterpret_cast<uint32_t*>(addr));
        default: return *reinterpret_cast<int64_t*>(addr);
    }
}

// Genuinely-atomic read-modify-write on an interpreter effective address.
//
// This is the host VM implementing an instruction, exactly as the ADD_RR
// handler is -- it does not compromise self-hosting any more than that one
// does. It has to be atomic rather than load/compute/store because interp-mode
// actors share one address space across worker threads: a non-atomic handler
// would silently lose updates under contention, and would make the interpreter
// disagree with the JIT about the one property these instructions exist for.
//
// std::atomic_ref requires the referent to be suitably aligned; a misaligned
// atomic RMW is UB in C++ and a bus-locked slow path on the hardware. The
// language surface built on these ops guarantees natural alignment (atomic<T>
// stores its value in place), so an unaligned address here means a bug
// upstream, and throwing names it instead of corrupting quietly.
template <typename T>
static inline void atomicRmwTyped(Op op, int64_t addr, int64_t src,
                                  int64_t rax, int64_t& oldOut,
                                  int64_t& newOut, bool& cmpxchgOk) {
    T* p = reinterpret_cast<T*>(addr);
    if ((addr % static_cast<int64_t>(sizeof(T))) != 0) {
        throw std::runtime_error(
            "atomic RMW on a misaligned address (" + std::to_string(addr) +
            ", width " + std::to_string(sizeof(T)) + ")");
    }
    std::atomic_ref<T> ref(*p);
    T s = static_cast<T>(src);
    T old{};
    T nv{};
    switch (op) {
        case Op::ADD_MR:  old = ref.fetch_add(s); nv = static_cast<T>(old + s); break;
        case Op::SUB_MR:  old = ref.fetch_sub(s); nv = static_cast<T>(old - s); break;
        case Op::AND_MR:  old = ref.fetch_and(s); nv = static_cast<T>(old & s); break;
        case Op::OR_MR:   old = ref.fetch_or(s);  nv = static_cast<T>(old | s); break;
        case Op::XOR_MR:  old = ref.fetch_xor(s); nv = static_cast<T>(old ^ s); break;
        case Op::XADD_MR: old = ref.fetch_add(s); nv = static_cast<T>(old + s); break;
        case Op::XCHG_MR: old = ref.exchange(s);  nv = s;                       break;
        case Op::CMPXCHG_MR: {
            T expected = static_cast<T>(rax);
            cmpxchgOk = ref.compare_exchange_strong(expected, s);
            // compare_exchange_strong writes the observed value back into
            // `expected` on failure, which is precisely cmpxchg's RAX result.
            old = expected;
            nv  = cmpxchgOk ? s : expected;
            break;
        }
        default:
            throw std::runtime_error("atomicRmwTyped: not an atomic RMW op");
    }
    oldOut = static_cast<int64_t>(old);
    newOut = static_cast<int64_t>(nv);
}

static inline void atomicMemRmw(Op op, int64_t addr, uint8_t size, int64_t src,
                                int64_t rax, int64_t& oldOut, int64_t& newOut,
                                bool& cmpxchgOk) {
    switch (size) {
        case 1: atomicRmwTyped<int8_t> (op, addr, src, rax, oldOut, newOut, cmpxchgOk); break;
        case 2: atomicRmwTyped<int16_t>(op, addr, src, rax, oldOut, newOut, cmpxchgOk); break;
        case 4: atomicRmwTyped<int32_t>(op, addr, src, rax, oldOut, newOut, cmpxchgOk); break;
        default: atomicRmwTyped<int64_t>(op, addr, src, rax, oldOut, newOut, cmpxchgOk); break;
    }
}


//==============================================================================
// Instruction Execution
//==============================================================================

void Interpreter::doReturn(ExecutionContext& ctx) {
    PROFILE_EXIT(ctx.currentFunction->name);

    // Pop return point pointer from stack
    int64_t rspVal = ctx.cpu.gpr[x64::RSP].val;
    ReturnPoint* rp = *reinterpret_cast<ReturnPoint**>(rspVal);
    ctx.cpu.gpr[x64::RSP] += 8;

    if (kMacroDebug) {
        uintptr_t rpu = reinterpret_cast<uintptr_t>(rp);
        bool bad = rp != nullptr && (rpu < 0x10000 || (rpu >> 47) != 0);  // non-canonical / near-null
        if (bad) {
            const Function* cf = ctx.currentFunction;
            MACRO_LOG("RET-pop BAD rp=%p rsp=%llx fn='%s' instrIdx=%zu stackSize=%lld blocks=%zu fnPtr=%p",
                      (void*)rp, (unsigned long long)rspVal,
                      cf ? cf->name.c_str() : "(null)", ctx.instrIndex,
                      cf ? (long long)cf->stackSize : -1, cf ? cf->blocks.size() : 0, (const void*)cf);
        }
    }

    if (rp == nullptr) {
        // Top-level return (main or callFunctionSync sentinel)
        DEEP_LOG("RET: top-level return");
        // HOST-BOUNDARY canonicalization, the interpreted twin of the JIT-main
        // site in interpreter.cpp. A narrow return leaves only its low bytes
        // defined, and every consumer of ctx.returnValue reads a full int64, so
        // the sign extension has to happen at the boundary: the callee does not
        // widen before its `ret`. Restricted to MAIN, whose `int` return
        // the spec fixes: callFunctionSync shares this sentinel path and calls
        // functions of any return type, so widening blindly here would corrupt an
        // i64 or a pointer.
        int64_t rv = ctx.cpu.gpr[x64::RET_REG];
        // doReturn is STATIC (no `this`, hence no `program`), so main is
        // identified by name rather than by pointer identity.
        if (ctx.currentFunction && ctx.currentFunction->name == ISYM("main"))
            rv = static_cast<int64_t>(static_cast<int32_t>(rv));
        ctx.returnValue = rv;
        ctx.pc = nullptr;
    } else {
        // Return to caller - restore execution context from return point.
        // stackCleanup is the caller-side shadow+overflow cleanup for
        // FLAG_CALL_MANAGES_SHADOW call sites (0 when the caller carries
        // its own ADD_RI or pre-reserves the outgoing area in its frame).
        DEEP_LOG("RET: returnBlock=" << (void*)rp->block
                 << " returnInstrIdx=" << rp->instrIdx
                 << " returnFunc=" << (rp->func ? rp->func->name.c_str() : "(null)"));
        if (ctx.callChain.empty() || ctx.callChain.back() != rp)
            throw std::runtime_error(std::string("RET: the call chain disagrees with the stack: '") +
                                     (ctx.currentFunction ? ctx.currentFunction->name.c_str() : "?") +
                                     "' returns to '" + (rp->func ? rp->func->name.c_str() : "?") +
                                     "', the chain's innermost call is " +
                                     (ctx.callChain.empty() || !ctx.callChain.back()->func
                                          ? std::string("none")
                                          : "from '" + std::string(ctx.callChain.back()->func->name.c_str()) + "'"));
        ctx.callChain.pop_back();

        // THE FOURTH call-completion boundary. The other three -- callJitCode,
        // the INTRINSIC arm, the actor I/O intercept -- canonicalize a narrow
        // return because the interpreter models a GPR as one canonical int64
        // and compares at full width. This one, an INTERPRETED callee returning
        // to an INTERPRETED caller, needs it too, because the callee does not
        // widen its own return in RAX before `ret`: an IN-PLACE `MOVX rd, rd`
        // there would BLOCK the allocator from coalescing the return value into
        // RAX (`add ecx, eax ; movx rax, ecx` where gcc ends `addl %ecx, %eax`),
        // which on a loop carrying its recurrence through a call costs ~5%.
        //
        // The width comes from the CALLER'S CALL, the same stamp callJitCode
        // reads: buildFunctionReturnPoints builds every return point as
        // (func, block, callIndex + 1), so the CALL is the instruction
        // immediately before the resume point.
        //
        // The op is CHECKED rather than assumed. It is a CALL by construction --
        // return points are only ever stamped onto CALLs -- but `size` and
        // FLAG_SIGNED are fields every sized instruction carries, so reading
        // them off the wrong instruction would not fail, it would silently
        // sign-extend RAX to some unrelated width. A wrong VALUE with no
        // diagnostic is the one outcome worth spending a comparison to exclude.
        if (rp->block && rp->instrIdx > 0 &&
            rp->instrIdx <= rp->block->instructions.size()) {
            const Instruction& callInstr =
                rp->block->instructions[rp->instrIdx - 1];
            if (isCallOp(callInstr.op)) {
                canonicalizeNarrowValue(ctx.cpu.gpr[x64::RAX], callInstr);
            }
        }

        ctx.cpu.gpr[x64::RSP] += rp->stackCleanup;
        ctx.currentFunction = rp->func;
        ctx.pc = rp->block;
        ctx.instrIndex = rp->instrIdx;
    }
}

void Interpreter::executeMasked(ExecutionContext& ctx, Instruction& instr) {
    const uint32_t lane = maskLaneBytes(instr.op);
    if (lane == 0 || !inRegFile(RegCls::Mask, instr.mask.num()))
        throw std::runtime_error("interpreter: a write mask the compiler never builds: " + renderInstr(instr));
    const uint64_t k = ctx.cpu.k[hwIndex(instr.mask)];
    const uint32_t lanes = encodedVecBytes(instr) / lane;
    const bool zeroing = (instr.evexBits & kEvexZeroing) != 0;
    auto on = [&](uint32_t i) { return ((k >> i) & 1) != 0; };
    auto bytesOf = [](VectorReg& v) { return reinterpret_cast<uint8_t*>(&v); };
    // Memory: only the selected lanes' bytes, as the hardware suppresses a fault in the others
    // (a remainder's load past an array's end touches nothing there).
    if (isMemLoad(instr.op) || isMemStore(instr.op)) {
        uint8_t* p = reinterpret_cast<uint8_t*>(effectiveAddr(ctx.cpu, instr));
        if (isMemStore(instr.op)) {
            VectorReg v = ctx.cpu.vec[hwIndex(instr.rs1)];
            for (uint32_t i = 0; i < lanes; ++i)
                if (on(i)) std::memcpy(p + i * lane, bytesOf(v) + i * lane, lane);
            return;
        }
        if (!zeroing)
            throw std::runtime_error("interpreter: a merge-masked load (the compiler builds zero-masked ones): " +
                                     renderInstr(instr));
        VectorReg r{};
        for (uint32_t i = 0; i < lanes; ++i)
            if (on(i)) std::memcpy(bytesOf(r) + i * lane, p + i * lane, lane);
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        return;
    }
    // A compress moves the selected lanes to the bottom, in order; those above are zeroed or, as
    // the hardware merges, keep rd's.
    if (instr.op == Op::VPCOMPRESSD_RR || instr.op == Op::VPCOMPRESSQ_RR) {
        VectorReg v = ctx.cpu.vec[hwIndex(instr.rs1)];
        VectorReg r{};
        if (!zeroing) std::memcpy(&r, &ctx.cpu.vec[hwIndex(instr.rd)], encodedVecBytes(instr));
        uint32_t n = 0;
        for (uint32_t i = 0; i < lanes; ++i)
            if (on(i)) std::memcpy(bytesOf(r) + n++ * lane, bytesOf(v) + i * lane, lane);
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        return;
    }
    // A register op runs whole, then its unselected lanes are zeroed or take the pass-through:
    // rs1, or rd itself for an op that reads it (a lowered FMA's 231 form, rd the addend).
    const bool readsRd = opshape::operandShape(instr.op).rd.role == opshape::Role::UseDef;
    VectorReg pass = zeroing ? VectorReg{} : ctx.cpu.vec[hwIndex(readsRd ? instr.rd : instr.rs1)];
    Instruction plain = instr;
    plain.mask = NO_REG;
    plain.evexBits = 0;
    executeInstr(ctx, plain);
    VectorReg& r = ctx.cpu.vec[hwIndex(instr.rd)];
    for (uint32_t i = 0; i < lanes; ++i)
        if (!on(i)) std::memcpy(bytesOf(r) + i * lane, bytesOf(pass) + i * lane, lane);
}

void Interpreter::executeInstr(ExecutionContext& ctx, Instruction& instr) {
    // A gather's k mask is its own operand (gatherIndexed: the lanes it loads, then cleared), not
    // a write mask over a result.
    if (instr.mask != NO_REG && !isVecGather(instr.op)) {
        executeMasked(ctx, instr);
        return;
    }
    PROFILE_START();

    // `check-pun`: a typed (FLAG_TBAA_*) heap access feeds the pun checker. A stack
    // address -- within a stack's length above RSP -- is skipped, as the alias rule
    // skips frame slots: a slot's bytes are retyped from call to call.
    static const bool checkPun = kCheckPun.asBool();
    if (checkPun && (instr.flags & (FLAG_TBAA_INT | FLAG_TBAA_FP)) && !slotAddress(instr)) {
        const uintptr_t addr = static_cast<uintptr_t>(effectiveAddr(ctx.cpu, instr));
        const uintptr_t rsp = static_cast<uintptr_t>(ctx.cpu.gpr[x64::RSP].val);
        if (addr < rsp || addr >= rsp + StackConfig::DEFAULT_STACK_SIZE) {
            punCheckAccess(instr, addr, instr.operandBytes(), instr.hasFlag(FLAG_TBAA_FP),
                           writesMemory(instr.op),
                           ctx.currentFunction ? ctx.currentFunction->name.c_str() : nullptr);
        }
    }

    switch (instr.op) {
        //======================================================================
        // Frame Management : ALLOC_LOCALS / SCOPE_BEGIN / SCOPE_END / NOP /
        // RETURN are runtime-registered SKIP markers ; they dispatch through
        // the default arm's runtime handler table.
        //======================================================================

    // DROP : never executed -- expandDropsToCalls makes each one a CALL of its destructor.

                     //======================================================================
                     // Function Calls (Intrinsics)
                     //======================================================================

    // OpRegistry::CALL / OpRegistry::CALL_INDIRECT : runtime-registered ; dispatched
    // via the default-arm handler table through op_registry handle_call /
    // handle_call_indirect.

    // GLOBAL_ADDR / RODATA_ADDR / FUNC_ADDR : runtime-registered ;
    // handled via the default-arm dispatch through op_registry's
    // handle_global_addr / handle_rodata_addr / handle_func_addr.

    //======================================================================
    // Debug-only Bounds Checking (a fixed buffer T<N>: index against its count)
    //======================================================================

    // DEBUG_BOUNDS_CHECK : runtime-registered SKIP marker ; handled
    // by handle_debug_bounds_check through the default-arm dispatch.

                         //======================================================================
                         // Calling Convention / Register Allocation Support
                         //======================================================================
    case Op::COPY: {
        // COPY bridges virtual registers and physical registers.
        // CC Lowering inserts: v0 = COPY RCX (param to virtual)
        //                      RAX = COPY v2 (virtual to return)
        // Copy elimination removes these when src == dest after allocation.
        if (instr.rd.cls == RegCls::Mask) {
            ctx.cpu.k[hwIndex(instr.rd)] = ctx.cpu.k[hwIndex(instr.rs1)];   // an opmask copy
        } else if (instr.isRdFP()) {
            copyXmm(ctx.cpu, instr.rd, instr.rs1);   // the JIT's movapd (SelfEmitRun's MOV_COALESCE)
        } else {
            // GPR copy (default)
            ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)];
        }
        break;
    }

                         //======================================================================
                         // x86-64 Register Operations (fast-path, direct register access)
                         //======================================================================

    // === GPR Data Movement ===
    // MOVE_OWNERSHIP : runtime-registered SKIP marker ; handled by
    // handle_move_ownership (rd = rs1) through the default-arm dispatch.
    case Op::MOV_RR: {
        // mov rd, rs1  ; rd = rs1
        DEEP_LOG("MOV_RR: gpr[" << (int)instr.rd.num()<< "] = gpr[" << (int)instr.rs1.num()
                  << "] = " << ctx.cpu.gpr[hwIndex(instr.rs1)]);
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)];
        break;
    }
    case Op::MOV_RI: {
        // mov rd, imm64  ; rd = immediate
        ctx.cpu.gpr[hwIndex(instr.rd)] = instr.imm;
        break;
    }
    // Sized memory load, sign/zero-EXTENDED to 64 bits (movzx / movsx /
    // movsxd) -- the memory-source sibling of MOVX_RR. FLAG_SIGNED picks
    // the direction.
    case Op::MOVX_RM: {
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        uint8_t sz = instr.operandBytes();
        bool isSigned = instr.hasFlag(FLAG_SIGNED);
        if (sz != 1 && sz != 2 && sz != 4) {
            // A qword load is plain MOV_RM; the encoder has no 8-byte MOVX_RM cell
            // either. Loud, never a silent plain load.
            throw std::runtime_error("interpreter: MOVX_RM from a " +
                                     std::to_string(static_cast<unsigned>(sz)) +
                                     "-byte source -- extends are from 1, 2 or 4 bytes");
        }
        reportBadLoadAddr(ctx, instr, addr, sz);
        ctx.cpu.gpr[hwIndex(instr.rd)] = loadSized(addr, sz, isSigned);
        DEEP_LOG("MOVX_RM: rd=" << (int)instr.rd.num()<< " rs1=" << (int)instr.rs1.num()
                  << " disp=" << addrDisp(instr) << " size=" << (int)sz
                  << (isSigned ? " signed" : " unsigned")
                  << " addr=" << std::hex << addr << " val="
                  << (int64_t)ctx.cpu.gpr[hwIndex(instr.rd)] << std::dec);
        break;
    }

    // Plain sized load (x86 `mov`). Natural x86 by width: byte/word is a
    // PARTIAL-register write preserving the destination's upper bits;
    // dword zero-extends (mov r32); qword is a full load. NO sign/zero
    // extend beyond x86's own -- that is MOVX_RM. (Byte/word MOV_RM only
    // arises from a raw `#asm MOV al,[mem]`; normal codegen's sub-quad
    // sized loads emit MOVX_RM.)
    case Op::MOV_RM: {
        // [base + index*scale + disp] when rs2 is an index (set by the
        // address-mode folding pass); else [base + disp].
        // scale<=1 means *1 (matches the LEA SIB convention).
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        uint8_t sz = instr.operandBytes();
        reportBadLoadAddr(ctx, instr, addr, sz);
        uint64_t raw =(uint64_t)loadSized(addr, sz, /*isSigned=*/false);
        switch (sz) {
            case 1: ctx.cpu.gpr[hwIndex(instr.rd)].set8(static_cast<int8_t>(raw)); break;
            case 2: ctx.cpu.gpr[hwIndex(instr.rd)].set16(static_cast<int16_t>(raw)); break;
            case 4: ctx.cpu.gpr[hwIndex(instr.rd)].set32(static_cast<int32_t>(raw)); break;
            default: ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(raw); break;
        }
        DEEP_LOG("MOV_RM: rd=" << (int)instr.rd.num()<< " rs1=" << (int)instr.rs1.num()
                  << " disp=" << addrDisp(instr) << " size=" << (int)sz
                  << " addr=" << std::hex << addr << " val="
                  << (int64_t)ctx.cpu.gpr[hwIndex(instr.rd)] << std::dec);
        break;
    }

    // ---- Memory-destination ALU + atomic RMW --------------------------------
    //
    // These are GENUINELY ATOMIC here, not merely "read, compute, write".
    // Interp-mode actors share one address space across worker threads, so a
    // non-atomic handler would make the interpreter disagree with the JIT about
    // the single property these instructions exist for -- and disagree
    // silently, as lost updates under contention rather than a diagnostic.
    //
    // std::atomic_ref gives a lock-free RMW on the effective address at the
    // instruction's width. FLAG_LOCK is not consulted: performing the op
    // atomically when the program did not ask for it is always safe (the
    // unlocked forms permit, but do not require, atomicity), whereas the
    // reverse is not.
    case Op::ADD_MR: case Op::SUB_MR: case Op::AND_MR:
    case Op::OR_MR:  case Op::XOR_MR:
    case Op::XADD_MR: case Op::CMPXCHG_MR: case Op::XCHG_MR: {
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        uint8_t sz = instr.operandBytes();
        int64_t src = ctx.cpu.gpr[hwIndex(instr.rs1)];
        int64_t oldVal = 0;
        int64_t newVal = 0;
        bool cmpxchgOk = false;
        // gpr[0] is RAX -- cmpxchg's implicit comparand and failure destination.
        atomicMemRmw(instr.op, addr, sz, src, ctx.cpu.gpr[0],
                     oldVal, newVal, cmpxchgOk);
        switch (instr.op) {
            case Op::XADD_MR:
            case Op::XCHG_MR:
                // Both return the PRE-operation memory value in the register
                // operand; that IS the exchange.
                ctx.cpu.gpr[hwIndex(instr.rs1)] = oldVal;
                break;
            case Op::CMPXCHG_MR:
                // On failure the current memory value lands in RAX. ZF carries
                // the outcome -- what a compare-exchange loop branches on.
                if (!cmpxchgOk) ctx.cpu.gpr[0] = oldVal;
                ctx.cpu.flags.ZF = cmpxchgOk;
                break;
            default:
                // The plain ALU rows write only memory + flags.
                break;
        }
        // Flags come from the RESULT written to memory, at the operand width.
        // XCHG touches no flags; CMPXCHG's ZF is set above and must not be
        // overwritten by a result-derived one.
        if (instr.op != Op::XCHG_MR && instr.op != Op::CMPXCHG_MR) {
            setLogicFlags(ctx.cpu, newVal, sz);
        }
        break;
    }

    // ---- Memory-destination IMMEDIATE ---------------------------------------
    //
    // `mov <size> [rd + rs2*scale + disp], imm` and its compare sibling.
    // There is no register source: rs1 is NO_REG and the value is the
    // immediate. Unlike the _MR family above these are NOT atomic RMWs --
    // MOV_MI is a plain store and CMP_MI is a plain load-and-compare, and
    // x86 gives neither any atomicity beyond what a naturally-aligned
    // access already has.
    case Op::MOV_MI: {
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        uint8_t sz = instr.operandBytes();
        storeSized(addr, instr.imm, sz);
        break;
    }
    case Op::CMP_MI: {
        // Reads memory at the operand width and compares against the
        // immediate; writes flags only, never memory.
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        uint8_t sz = instr.operandBytes();
        bool isSigned = (instr.flags & FLAG_SIGNED) != 0;
        setCmpFlags(ctx.cpu, loadSized(addr, sz, isSigned), instr.imm, sz);
        break;
    }
    case Op::ADD_MI: case Op::SUB_MI: {
        // A PLAIN read-modify-write, NOT the atomic one the _MR arm performs.
        //
        // Two reasons, and the first is a correctness bug this arm originally
        // had. (1) atomicMemRmw goes through std::atomic_ref, which REQUIRES a
        // naturally-aligned address and throws otherwise. The _MR family only
        // ever addresses spill slots, which are 8-byte aligned by construction;
        // these fire on ARBITRARY memory, and a struct field at an odd address
        // threw "atomic RMW on a misaligned address" out of the ui kit's key
        // handler. (2) An UNLOCKED `add [mem], imm` is not atomic on x86 in the
        // first place, so plain load-modify-store is what the instruction means.
        // A LOCK-prefixed one is honoured atomically below, where the program
        // has asked for it and alignment is its responsibility.
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        uint8_t sz = instr.operandBytes();
        int64_t newVal = 0;
        if (instr.flags & FLAG_LOCK) {
            int64_t oldVal = 0;
            bool unusedOk = false;
            atomicMemRmw(instr.op == Op::ADD_MI ? Op::ADD_MR : Op::SUB_MR,
                         addr, sz, instr.imm, ctx.cpu.gpr[0],
                         oldVal, newVal, unusedOk);
        } else {
            const int64_t cur = loadSized(addr, sz, /*isSigned=*/true);
            newVal = (instr.op == Op::ADD_MI) ? cur + instr.imm : cur - instr.imm;
            storeSized(addr, newVal, sz);
        }
        // Flags from the RESULT written to memory, at the operand width --
        // the same rule the _MR arm applies.
        setLogicFlags(ctx.cpu, newVal, sz);
        break;
    }
    case Op::CMP_MR: {
        // `cmp [rd + rs2*scale + disp], rs1`. MEMORY is the left operand:
        // flags come from mem - reg, NOT reg - mem. That asymmetry is the
        // entire reason this op exists separately from CMP_RM.
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        uint8_t sz = instr.operandBytes();
        bool isSigned = (instr.flags & FLAG_SIGNED) != 0;
        setCmpFlags(ctx.cpu, loadSized(addr, sz, isSigned),
                    ctx.cpu.gpr[hwIndex(instr.rs1)], sz);
        break;
    }

    // Fences. The interpreter executes one instruction at a time on the thread
    // that owns the actor, so the ordering these impose on the ABSTRACT machine
    // is already given -- but the HOST compiler and CPU may reorder the
    // surrounding accesses, so a real fence is still required for the
    // interpreter to honour what the program asked for.
    case Op::MFENCE:
        std::atomic_thread_fence(std::memory_order_seq_cst);
        break;
    case Op::LFENCE:
        std::atomic_thread_fence(std::memory_order_acquire);
        break;
    case Op::SFENCE:
        std::atomic_thread_fence(std::memory_order_release);
        break;
    // Hints to the CPU's pipeline and caches: nothing to interpret.
    case Op::PAUSE:
    case Op::PREFETCHT0_M: case Op::PREFETCHT1_M: case Op::PREFETCHT2_M: case Op::PREFETCHNTA_M:
        break;

    // Sized memory store: [rd + disp] = rs1, truncated to `size` bytes.
    // size 0 is treated as 8 (qword).
    case Op::MOV_MR: {
        // [base + index*scale + disp] when rs2 is an index (address-mode
        // folding); base is rd, source value is rs1. scale<=1 means *1.
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        int64_t val = ctx.cpu.gpr[hwIndex(instr.rs1)];
        uint8_t sz = instr.operandBytes();
        DEEP_LOG("MOV_MR: [gpr[" << (int)instr.rd.num()<< "](" << std::hex << ctx.cpu.gpr[hwIndex(instr.rd)] << std::dec
                  << ") + " << addrDisp(instr) << "] = gpr[" << (int)instr.rs1.num()<< "] = "
                  << std::hex << val << std::dec
                  << " addr=" << std::hex << addr << std::dec
                  << " size=" << (int)sz);
        storeSized(addr, val, sz);
        // Provenance barrier: a pointer-width store during the bounded
        // freeze-capture run. phorm_freeze_active() short-circuits ~all
        // other stores cheaply (one thread_local load, predicted not
        // taken). The single MOV_MR hook covers field/deref/index stores --
        // all three reach here.
        if (sz == 8 && phorm_freeze_active())
            phorm_freeze_note_store(reinterpret_cast<void*>(addr),
                                    reinterpret_cast<void*>(val));
        break;
    }

    // A full-width GPR swap (reachable from #asm; codegen does not emit it).
    case Op::XCHG_RR: {
        if (instr.size != 8)
            throw std::runtime_error("XCHG_RR: only the 64-bit swap is encoded, got size " +
                                     std::to_string(instr.size));
        const int64_t t = ctx.cpu.gpr[hwIndex(instr.rd)].val;
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)].val;
        ctx.cpu.gpr[hwIndex(instr.rs1)] = t;
        break;
    }

    // === GPR Arithmetic (two-operand: rd = rd op src) ===
    case Op::ADD_RR: {
        DEEP_LOG("ADD_RR: gpr[" << (int)instr.rd.num()<< "] = gpr[" << (int)instr.rs1.num()
                  << "] = " << ctx.cpu.gpr[hwIndex(instr.rs1)] << " + gpr[" << (int)instr.rs2.num()
                  << "] = " << ctx.cpu.gpr[hwIndex(instr.rs2)]
                  << " => " << (ctx.cpu.gpr[hwIndex(instr.rs1)] + ctx.cpu.gpr[hwIndex(instr.rs2)]));
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] + ctx.cpu.gpr[hwIndex(instr.rs2)];
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }
    case Op::ADD_RI: {
        if (instr.imm == 0 && instr.rd == instr.rs1) break;  // functional NOP
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] + instr.imm;
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }
    // ADC. Reads rd + imm + CF (from prior flag-setting
    // op, typically SHR/SUB) and writes rd. Sets CF from the addition's
    // overflow at the operand width. Needed by CRT-style mantissa
    // rounding : `SHR eax, N ; ADC eax, 0` adds 1 iff the shifted-off
    // top bit was set.
    case Op::ADC_RI: {
        const int64_t a = ctx.cpu.gpr[hwIndex(instr.rs1)];
        const int64_t b = instr.imm;
        const int64_t cin = ctx.cpu.flags.CF ? 1 : 0;
        const int64_t r = a + b + cin;
        ctx.cpu.gpr[hwIndex(instr.rd)] = r;
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        // CF at operand width : detect unsigned overflow. For a sized
        // op we compare against the mask ; for size=0 (any) fall
        // through to 64-bit overflow check.
        const uint8_t sz = instr.operandBytes();
        const uint64_t mask = (sz == 8) ? ~0ULL : kSizeMasks[sz];
        const uint64_t ua = static_cast<uint64_t>(a) & mask;
        const uint64_t ub = (static_cast<uint64_t>(b) + static_cast<uint64_t>(cin)) & mask;
        const uint64_t sum = (ua + ub) & mask;
        // Overflow iff sum < either input (unsigned wrap) OR (cin=1 and
        // ub = mask so the carry cascades on wrap at low+cin).
        ctx.cpu.flags.CF = (sum < ua) || (cin && ub == 0 && ua != 0)
                        || ((ua + static_cast<uint64_t>(b)) & mask) < ua;
        const int64_t rTrunc = static_cast<int64_t>(ctx.cpu.gpr[hwIndex(instr.rd)]);
        ctx.cpu.flags.ZF = (rTrunc == 0);
        ctx.cpu.flags.SF = (rTrunc < 0);
        break;
    }
    case Op::SUB_RR: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] - ctx.cpu.gpr[hwIndex(instr.rs2)];
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }
    case Op::SUB_RI: {
        if (instr.imm == 0 && instr.rd == instr.rs1) break;  // functional NOP
        const int64_t a = ctx.cpu.gpr[hwIndex(instr.rs1)];
        const int64_t b = instr.imm;
        const int64_t r = a - b;
        ctx.cpu.gpr[hwIndex(instr.rd)] = r;
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        // x86 SUB sets ZF/SF/CF/OF from the subtraction at the OPERAND WIDTH.
        // The JIT inherits this from hardware; the interpreter must match --
        // without it, a count-down loop (reverseLoops's `sub iv, 1 ; jne
        // body`) sees stale flags and spins forever. setCmpFlags computes all
        // four at instr.size (CF/OF at full 64-bit would be wrong for sub-64
        // widths whose operands carry non-sign-extended high bits).
        setCmpFlags(ctx.cpu, a, b, instr.size);
        // Catch stack overflow on prologue allocation: the prologue emits a
        // raw SUB_RI RSP, so the check is here.
        if (instr.rd == physGpr(x64::RSP)) ctx.callStack.requireInBounds(ctx.cpu.gpr[x64::RSP], "SUB RSP");
        break;
    }
    case Op::IMUL_RR: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] * ctx.cpu.gpr[hwIndex(instr.rs2)];
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }
    case Op::IMUL_RI: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] * instr.imm;
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }
    // x86 IDIV/DIV: divides RDX:RAX by rs1.
    // Quotient -> RAX (=rd), remainder -> RDX (implicit clobber).
    // The virtual CPU faithfully replicates this behavior so that the
    // register allocator's crossesDiv mechanism correctly prevents RDX
    // from being assigned to intervals live across div/mod sites.
    case Op::IDIV_RR: {
        int64_t dividend = ctx.cpu.gpr[hwIndex(instr.rs1)];
        int64_t divisor = ctx.cpu.gpr[hwIndex(instr.rs2)];
        if (divisor == 0) throw std::runtime_error("Division by zero");
        // The emitter lowers to `mov rax,rs1; cdq; idiv rs2; mov rd, rax`.
        // `idiv` writes BOTH RAX (quotient) and RDX (remainder); the final
        // `mov rd, rax` runs LAST. When the colourer lands rd in RDX (the
        // soft RAX hint rejected under register pressure — a legal choice the
        // JIT handles via that trailing move), the quotient must still win.
        // So model the RDX remainder-clobber FIRST, then write rd LAST —
        // otherwise rd==RDX reads back the remainder instead of the quotient.
        ctx.cpu.gpr[x64::RDX] = dividend % divisor;
        ctx.cpu.gpr[hwIndex(instr.rd)] = dividend / divisor;
        break;
    }
    // The high half of the 128-bit product. Lowered to `mov rax,rs1; (i)mul rs2; mov rd,rdx`,
    // so RAX ends holding the low half and RDX the high, and rd is written last (it may be
    // coloured either).
    case Op::SMULH_RR:
    case Op::UMULH_RR: {
        if (instr.operandBytes() != 8)
            throw std::runtime_error("SMULH_RR / UMULH_RR: 8-byte operands only");
        uint64_t hi = 0, lo = 0;
        mulWide64(static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val),
                  static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs2)].val), instr.op == Op::SMULH_RR, &hi, &lo);
        ctx.cpu.gpr[x64::RAX] = static_cast<int64_t>(lo);
        ctx.cpu.gpr[x64::RDX] = static_cast<int64_t>(hi);
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(hi);
        break;
    }
    // The x86 primitives themselves, reachable only from #asm (isAsmSurfaced): `idiv r` /
    // `div r` and `imul r` / `mul r` (rd = the divisor or the multiplier) and the sign
    // extensions that set up a dividend.
    case Op::IDIV_R:
    case Op::DIV_R:
        execX86Div(ctx.cpu, static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rd)].val),
                   instr.operandBytes(), instr.op == Op::IDIV_R);
        break;
    case Op::IMUL_R:
    case Op::MUL_R:
        execX86Mul(ctx.cpu, static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rd)].val),
                   instr.operandBytes(), instr.op == Op::IMUL_R);
        break;
    case Op::CBW:
        ctx.cpu.gpr[x64::RAX].set16(static_cast<int16_t>(static_cast<int8_t>(ctx.cpu.gpr[x64::RAX].val)));
        break;
    case Op::CWD:
        ctx.cpu.gpr[x64::RDX].set16(static_cast<int16_t>(ctx.cpu.gpr[x64::RAX].val) < 0 ? -1 : 0);
        break;
    case Op::CDQ:
        ctx.cpu.gpr[x64::RDX].set32(static_cast<int32_t>(ctx.cpu.gpr[x64::RAX].val) < 0 ? -1 : 0);
        break;
    case Op::CQO:
        ctx.cpu.gpr[x64::RDX].val = ctx.cpu.gpr[x64::RAX].val < 0 ? -1 : 0;
        break;
    case Op::IMOD_RR: {
        int64_t dividend = ctx.cpu.gpr[hwIndex(instr.rs1)];
        int64_t divisor = ctx.cpu.gpr[hwIndex(instr.rs2)];
        if (divisor == 0) throw std::runtime_error("Modulo by zero");
        ctx.cpu.gpr[hwIndex(instr.rd)] = dividend % divisor;
        ctx.cpu.gpr[x64::RDX] = dividend % divisor;
        break;
    }
    case Op::UDIV_RR: {
        uint64_t dividend = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)]);
        uint64_t divisor = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs2)]);
        if (divisor == 0) throw std::runtime_error("Division by zero");
        // RDX remainder-clobber first, quotient (rd) last — see IDIV_RR: rd
        // may legally be coloured RDX, and the JIT's trailing `mov rd, rax`
        // makes the quotient win; the interpreter must match that ordering.
        ctx.cpu.gpr[x64::RDX] = static_cast<int64_t>(dividend % divisor);
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(dividend / divisor);
        break;
    }
    case Op::UMOD_RR: {
        uint64_t dividend = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)]);
        uint64_t divisor = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs2)]);
        if (divisor == 0) throw std::runtime_error("Modulo by zero");
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(dividend % divisor);
        ctx.cpu.gpr[x64::RDX] = static_cast<int64_t>(dividend % divisor);
        break;
    }
    case Op::NEG_R: {
        // x86 NEG rd is equivalent to SUB rd, 0, rd : it sets ZF/SF/CF/OF
        // from the 0 - src subtraction. The JIT inherits this from hardware ;
        // the interpreter must match, or CMOVcc consumers (e.g. the abs(int)
        // NEG + CMOVS branchless sequence in genIntrinsic) read stale flags
        // and produce wrong results.
        //
        // Flags MUST be computed from the OPERAND-WIDTH result, not from the
        // 64-bit value. For a 32-bit `neg eax` with eax=42, the 32-bit
        // result is 0xFFFFFFD6 (MSB set -> SF=1) but canonicalizeNarrowValue zero-
        // extends that to 0x00000000_FFFFFFD6 in the 64-bit GPR slot when
        // FLAG_SIGNED is not on the op -- so a plain `rTrunc < 0` check
        // would see a positive int64 and clear SF, disagreeing with hardware.
        // Compute SF/ZF/OF against the size-N MSB / mask explicitly.
        const int64_t src = ctx.cpu.gpr[hwIndex(instr.rs1)];
        const int64_t r   = -src;
        ctx.cpu.gpr[hwIndex(instr.rd)] = r;
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        const uint8_t size = instr.operandBytes();
        const uint64_t mask = (size >= 8) ? ~uint64_t(0) : ((uint64_t(1) << (size * 8)) - 1);
        const uint64_t msb  = (uint64_t(1) << (size * 8 - 1));
        const uint64_t srcW = static_cast<uint64_t>(src) & mask;
        const uint64_t rW   = static_cast<uint64_t>(r)   & mask;
        ctx.cpu.flags.ZF = (rW == 0);
        ctx.cpu.flags.SF = ((rW & msb) != 0);
        // CF: NEG sets CF = 0 iff the operand-width source was zero.
        ctx.cpu.flags.CF = (srcW != 0);
        // OF: fires exactly when the operand-width source was INT_MIN of
        // that width (whose two's-complement negation stays INT_MIN, i.e.
        // srcW == rW == msb).
        ctx.cpu.flags.OF = (srcW == msb) && (srcW != 0);
        break;
    }
    case Op::INC_R: {
        const int64_t src = ctx.cpu.gpr[hwIndex(instr.rs1)];
        ctx.cpu.gpr[hwIndex(instr.rd)] = src + 1;
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        setIncDecFlags(ctx.cpu, src, 1, instr.operandBytes());
        break;
    }
    case Op::DEC_R: {
        const int64_t src = ctx.cpu.gpr[hwIndex(instr.rs1)];
        ctx.cpu.gpr[hwIndex(instr.rd)] = src - 1;
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        setIncDecFlags(ctx.cpu, src, -1, instr.operandBytes());
        break;
    }

    // === GPR Bitwise ===
    // Bitwise ops on sized types still need truncation: `~u8(0)` must be
    // 0xFF, not 0xFFFFFFFFFFFFFFFF, because that 64-bit value would fail
    // a subsequent `== u8(0xFF)` comparison and would shift differently.
    // x86 AND/OR/XOR set ZF/SF/PF and clear CF/OF -- the interp must set them
    // (via setLogicFlags) or a following flag consumer reads stale flags: an
    // `#asm` `AND rd, rs ; JNZ` (the bit-walk idiom used by the SIMD scanners)
    // would read the PRECEDING `cmp`'s ZF instead of the AND's and loop forever.
    // Normal codegen never reads flags off these ops (it uses TEST); #asm does.
    case Op::AND_RR: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] & ctx.cpu.gpr[hwIndex(instr.rs2)];
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        setLogicFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rd)].val, instr.size);
        break;
    }
    case Op::AND_RI: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] & instr.imm;
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        setLogicFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rd)].val, instr.size);
        break;
    }
    case Op::OR_RR: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] | ctx.cpu.gpr[hwIndex(instr.rs2)];
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        setLogicFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rd)].val, instr.size);
        break;
    }
    case Op::OR_RI: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] | instr.imm;
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        setLogicFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rd)].val, instr.size);
        break;
    }
    case Op::XOR_RR: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] ^ ctx.cpu.gpr[hwIndex(instr.rs2)];
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        setLogicFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rd)].val, instr.size);
        break;
    }
    case Op::XOR_RI: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] ^ instr.imm;
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        setLogicFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rd)].val, instr.size);
        break;
    }
    case Op::NOT_R: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = ~ctx.cpu.gpr[hwIndex(instr.rs1)];
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }
    // Shifts: the source register may itself hold pre-truncated bits
    // (e.g. a `u32` value with stale bits 32+ -- defense in depth). Truncate
    // the source on read for SHR (logical shift) so we don't pull leaked
    // bits down. SHL doesn't need source-side truncation: shifting left
    // pushes bits AWAY from the low width, then we trim the result.
    //
    // Count masking is WIDTH-AWARE, matching x86: the 8/16/32-bit operand
    // forms mask the count to 5 bits (& 31), only the 64-bit forms mask to
    // 6 (& 63). A blanket & 63 would make a 32-bit `one << 40` shift by 40
    // (then truncate to 0) where hardware -- and thus the JIT -- shifts by 8.
    // (Constant oversized counts are a compile error; only runtime counts
    // reach the mask.) ROL/ROR below use the same width-aware cmask.
    // The BMI2 forms (SHLX / SHRX / SARX) compute what the legacy ones do at the same width
    // and differ only in writing no flags, which the register forms here do not model either.
    case Op::SHLX_RR:
    case Op::SHL_RR: {
        const int64_t cmask = (instr.size && instr.size < 8) ? 31 : 63;
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] << (ctx.cpu.gpr[hwIndex(instr.rs2)] & cmask);
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }
    case Op::SHL_RI: {
        const int64_t cmask = (instr.size && instr.size < 8) ? 31 : 63;
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.gpr[hwIndex(instr.rs1)] << (instr.imm & cmask);
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }
    case Op::SHRX_RR:
    case Op::SHR_RR: {
        // Logical shift right (zero-extend). Mask the source to operand
        // width first so any leaked bits in the source's high half don't
        // get shifted into the low half.
        uint64_t src = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)]);
        if (instr.size && instr.size < 8) src &= kSizeMasks[instr.size];
        const uint64_t cmask = (instr.size && instr.size < 8) ? 31 : 63;
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(
            src >> (ctx.cpu.gpr[hwIndex(instr.rs2)] & cmask));
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }
    case Op::SHR_RI: {
        uint64_t src = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)]);
        if (instr.size && instr.size < 8) src &= kSizeMasks[instr.size];
        const uint64_t cmask = (instr.size && instr.size < 8) ? 31 : 63;
        const uint64_t count = static_cast<uint64_t>(instr.imm) & cmask;
        // x86 SHR sets CF to the last bit shifted OUT (i.e., bit
        // (count-1) of src). Needed by the ADC-after-SHR mantissa
        // rounding idiom used in CRT logf/expf.
        // Only update flags when count > 0 (x86 leaves flags unchanged
        // on count=0, matching hardware).
        if (count > 0) {
            ctx.cpu.flags.CF = ((src >> (count - 1)) & 1ULL) != 0;
        }
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(src >> count);
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }
    case Op::SARX_RR:
    case Op::SAR_RR:
    case Op::SAR_RI: {
        // Arithmetic shift right of the operand-width source, as `sar r32` reads only the
        // low 32 bits: a narrow source is sign-extended from its width first. The slot need
        // not be canonical -- a 32-bit `mov` load zero-extends, and a pass may narrow a
        // `movsxd` feeding a 32-bit shift to one.
        const int64_t count = instr.op == Op::SAR_RI ? instr.imm : ctx.cpu.gpr[hwIndex(instr.rs2)].val;
        int64_t src = ctx.cpu.gpr[hwIndex(instr.rs1)].val;
        if (instr.size && instr.size < 8) {
            const int drop = 64 - 8 * instr.size;
            src = static_cast<int64_t>(static_cast<uint64_t>(src) << drop) >> drop;
        }
        const int64_t cmask = (instr.size && instr.size < 8) ? 31 : 63;
        ctx.cpu.gpr[hwIndex(instr.rd)] = src >> (count & cmask);
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }

    // x86 ROL / ROR — bit rotation with operand-width-masked count. The
    // mask matches what the hardware does (count & 31 for 32-bit ops,
    // count & 63 for 64-bit). For sized ops we trim the source to the
    // operand width first so high garbage doesn't rotate into low bits;
    // canonicalizeNarrowValue at the end pins the slot back to canonical form.
    case Op::ROL_RR:
    case Op::ROL_RI:
    case Op::ROR_RR:
    case Op::ROR_RI: {
        const bool left = instr.op == Op::ROL_RR || instr.op == Op::ROL_RI;
        uint64_t count = (instr.op == Op::ROL_RR || instr.op == Op::ROR_RR)
            ? static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs2)].val)
            : static_cast<uint64_t>(instr.imm);
        uint8_t size = instr.operandBytes();
        uint64_t width = static_cast<uint64_t>(size) * 8;
        uint64_t cmask = (size == 8) ? 63 : 31;
        count &= cmask;
        uint64_t mask = (size == 8) ? ~0ULL : ((1ULL << width) - 1);
        uint64_t v = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val) & mask;
        if (count != 0) {
            v = left ? ((v << count) | (v >> (width - count))) & mask
                     : ((v >> count) | (v << (width - count))) & mask;
        }
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(v);
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }

    // === RMW with memory source: rd op= [rs1 + disp] ===
    // Mirrors the FASM-emitted x86 forms (`add eax, dword [rcx+8]` etc.).
    // size=4: load 32 bits, apply op to low 32 of rd, zero-extend to 64.
    // size=8 (or 0): load 64 bits, apply op to full rd.
    // canonicalizeNarrowValue applies the same final width as the RR variant.
    case Op::ADD_RM:
    case Op::SUB_RM:
    case Op::IMUL_RM:
    case Op::AND_RM:
    case Op::OR_RM:
    case Op::XOR_RM: {
        // 3-address indexed RMW-with-memory: rd = rs1 OP [rs2(base) +
        // rs3(index)*scale + disp]. rs1 is the accumulator (first source);
        // rs2 is the memory base; rs3 (if present) is the index, scale<=1
        // means *1. Produced by foldLoadIntoAlu fusing a MOV_RM load into the
        // using ALU op.
        uint8_t size = instr.operandBytes();
        uintptr_t addr = static_cast<uintptr_t>(
            effectiveAddr(ctx.cpu, instr));
        // Load exactly `size` bytes (loadSized) — an over-wide read for a
        // fused byte/word load is a heap-buffer-overflow when the operand
        // sits at the tail of its allocation (e.g. the last char of a
        // string). The JIT emits a width-matched load; mirror it here.
        uint64_t loaded = static_cast<uint64_t>(
            loadSized(static_cast<int64_t>(addr), size, false));
        uint64_t mask = (size >= 8) ? ~0ULL : ((1ULL << (size * 8)) - 1);
        uint64_t cur = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val) & mask;
        loaded &= mask;
        uint64_t result;
        switch (instr.op) {
            case Op::ADD_RM:  result = (cur + loaded) & mask; break;
            case Op::SUB_RM:  result = (cur - loaded) & mask; break;
            case Op::IMUL_RM: result = (cur * loaded) & mask; break;
            case Op::AND_RM:  result = (cur & loaded);        break;
            case Op::OR_RM:   result = (cur | loaded);        break;
            case Op::XOR_RM:  result = (cur ^ loaded);        break;
            default: result = 0; break;
        }
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(result);
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }

    // === GPR Comparison (sets RFLAGS) ===
    case Op::CMP_RR: {
        setCmpFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rs1)], ctx.cpu.gpr[hwIndex(instr.rs2)], instr.size);
        break;
    }
    case Op::CMP_RI: {
        setCmpFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rs1)], instr.imm, instr.size);
        break;
    }
    case Op::TEST_RR: {
        setLogicFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rs1)] & ctx.cpu.gpr[hwIndex(instr.rs2)], instr.size);
        break;
    }
    case Op::TEST_RI: {
        setLogicFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rs1)] & instr.imm, instr.size);
        break;
    }
    case Op::BT_RR: {
        // bt rs1, rs2 ; CF = bit (rs2 mod width) of rs1. A REGISTER bit base masks the
        // offset to the operand width (unlike BT_MR's memory base). Other flags are
        // undefined per the ISA; left as they are.
        const unsigned bits = instr.operandBytes() * 8u;
        const uint64_t base = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val);
        const unsigned bit = static_cast<unsigned>(ctx.cpu.gpr[hwIndex(instr.rs2)].val) & (bits - 1);
        ctx.cpu.flags.CF = ((base >> bit) & 1u) != 0;
        break;
    }
    // Load-fused CMP / TEST. rs1 = surviving register operand ; rs2 =
    // memory base ; rs3 = optional index. Width-matched load (1/2/4/8).
    // Produced by foldLoadIntoAlu fusing MOV_RM into CMP_RR / TEST_RR.
    case Op::BT_MR: {
        // bt [rd + rs2*scale + disp], rs1  ; CF = bit rs1 of the bit string
        // based at [mem]. Store-shaped (MemBasePos::Rd) : rd = base, rs2 =
        // mem index, rs1 = the bit-index register. For a MEMORY bit base the
        // offset is NOT masked to the operand width : byte accessed = base +
        // (index >> 3), bit = index & 7 -- so a 256-bit class bitmap is
        // tested directly.
        int64_t index = ctx.cpu.gpr[hwIndex(instr.rs1)].val;
        uintptr_t base = static_cast<uintptr_t>(
            effectiveAddr(ctx.cpu, instr));
        uintptr_t byteAddr = base + static_cast<uintptr_t>(index >> 3);
        uint8_t byte = *reinterpret_cast<uint8_t*>(byteAddr);
        ctx.cpu.flags.CF = ((byte >> (index & 7)) & 1u) != 0;
        // BT leaves ZF/SF/OF/PF undefined per the ISA ; we don't touch them.
        break;
    }

    case Op::CMP_RM: case Op::TEST_RM: {
        uint8_t size = instr.operandBytes();
        uintptr_t addr = static_cast<uintptr_t>(
            effectiveAddr(ctx.cpu, instr));
        uint64_t loaded = static_cast<uint64_t>(
            loadSized(static_cast<int64_t>(addr), size, false));
        // Flags at the operand width via the shared helpers -- SF/OF taken
        // from the 64-bit sign of a width-masked (hence always non-negative)
        // diff would be wrong for e.g. `cmp dword [m], 0x80000000` where the
        // 32-bit result's MSB is set.
        if (instr.op == Op::CMP_RM) {
            setCmpFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rs1)].val, static_cast<int64_t>(loaded), size);
        } else {  // TEST_RM
            setLogicFlags(ctx.cpu, ctx.cpu.gpr[hwIndex(instr.rs1)].val & static_cast<int64_t>(loaded), size);
        }
        break;
    }

    // === Conditional Jumps (test RFLAGS) ===
    case Op::X86_JE:  case Op::X86_JNE:
    case Op::X86_JL:  case Op::X86_JLE:
    case Op::X86_JG:  case Op::X86_JGE:
    case Op::X86_JB:  case Op::X86_JBE:
    case Op::X86_JA:  case Op::X86_JAE:
    case Op::X86_JS:  case Op::X86_JNS: {
        if (evalCond(ctx.cpu.flags, instr.op)) {
            ctx.pc = instr.targetBlock();
            ctx.instrIndex = 0;
            return;  // Don't increment instrIndex
        }
        break;
    }

    // === Conditional Set (SETcc) ===
    case Op::SETE_R:  case Op::SETNE_R:
    case Op::SETL_R:  case Op::SETLE_R:
    case Op::SETG_R:  case Op::SETGE_R:
    case Op::SETB_R:  case Op::SETBE_R:
    case Op::SETA_R:  case Op::SETAE_R:
    case Op::SETS_R:  case Op::SETNS_R: {
        // A FULL 64-BIT WRITE, WHICH IS NOT WHAT THE HARDWARE DOES, and deliberately so until the
        // IR model changes. `setb dl` sets one byte and preserves the upper 56; this writes all 64.
        //
        // The divergence MASKS BUGS: a JIT miscompile of a narrow register write (an `#asm
        // out(dl, r)`, say) passes cleanly here, so an interp-vs-JIT comparison points away from it.
        //
        // IT CANNOT SIMPLY BE NARROWED TO set8: that corrupts comptime string interpolation at
        // -O2. IRGen lowers EVERY comparison operator to a bare SETcc with no preceding zeroing and
        // no following zero-extend, and ir_operand_shape gives SETcc a full-register def carrying
        // NO size -- so coalescing, liveness and regalloc all treat the whole register as defined,
        // and at -O2 the bool's register is coalesced with a live value whose upper bytes then
        // survive. The interpreter's wide write is what keeps that model true.
        //
        // Fixing it properly means making the model true on hardware too: either zero the
        // destination before the SETcc or zero-extend after it, at every one of those IRGen sites,
        // and then narrow this.
        ctx.cpu.gpr[hwIndex(instr.rd)] = evalCond(ctx.cpu.flags, instr.op) ? 1 : 0;
        break;
    }

    // === GPR Address Calculation ===
    case Op::LEA_R: {
        // lea rd, [rs1+disp]  ; rd = rs1 + disp (address calculation, no memory access)
        // `lea rd, [rd + 0]` (no index, no displacement) is a functional NOP.
        if (instr.rs2 == NO_REG && instr.rs1 == instr.rd && addrDisp(instr) == 0) break;
        DEEP_LOG("LEA_R: gpr[" << (int)instr.rd.num()<< "] = gpr[" << (int)instr.rs1.num()
                  << "] (" << std::hex << ctx.cpu.gpr[hwIndex(instr.rs1)] << std::dec
                  << ") + " << addrDisp(instr));
        // Full x86 EA : base(rs1) + index(rs2)*scale + disp.
        ctx.cpu.gpr[hwIndex(instr.rd)] = effectiveAddr(ctx.cpu, instr);
        // `lea eax, [...]` computes the EA at 64 bits and writes the LOW 32,
        // zero-extended. Keeping all 64 leaves the carry out of bit 31 in the upper
        // half, which a full-width GPR compare then reads -- correct under JIT, wrong
        // under interp. Same width application as ROL/ROR and the RMW forms below.
        canonicalizeNarrowValue(ctx.cpu.gpr[hwIndex(instr.rd)], instr);
        break;
    }

    // === GPR Control Flow ===
    case Op::X86_JMP: {
        // Unconditional jump
        ctx.pc = instr.targetBlock();
        ctx.instrIndex = 0;
        return;  // Don't increment instrIndex
    }

    case Op::X86_RET: {
        // x86-style return: return value already in RAX (GPR) or XMM0
        // (float/double). Any epilogue ops (MOV RSP,RBP / POP RBP for
        // framed, ADD RSP,n for frameless) already ran before this, so
        // [RSP + 0] is the return-point pointer.
        doReturn(ctx);
        break;
    }

    case Op::PUSH_R: {
        // push rs1: RSP -= 8, [RSP] = rs1
        ctx.cpu.gpr[x64::RSP] -= 8;
        ctx.callStack.requireInBounds(ctx.cpu.gpr[x64::RSP], "PUSH_R");
        *reinterpret_cast<int64_t*>(ctx.cpu.gpr[x64::RSP].val) = ctx.cpu.gpr[hwIndex(instr.rs1)];
        break;
    }

    case Op::POP_R: {
        // pop rd: rd = [RSP], RSP += 8
        ctx.cpu.gpr[hwIndex(instr.rd)] = *reinterpret_cast<int64_t*>(ctx.cpu.gpr[x64::RSP].val);
        ctx.cpu.gpr[x64::RSP] += 8;
        break;
    }

                         //======================================================================
                         // Super-Instructions (peephole-fused sequences) — runtime-registered
                         // via OpRegistry. Dispatched from the default arm below
                         // through the runtime handler table.
                         //======================================================================

                         //======================================================================
                         // SSE Scalar Operations (XMM registers)
                         //======================================================================

    case Op::MOVSD_RR: {
        // movsd xd, xs1  ; xd.low = xs1.low (scalar double)
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        break;
    }
    case Op::MOVSD_RM:
    case Op::VMOVSD_RM: {   // VEX also zeroes 255:128, which this clears with the rest
        // movsd xd, [rs1 + index*scale + disp]  ; xd.low64 = mem64, xd[127:64]=0
        // (x86 MOVSD m64->xmm zeros the upper bits of the destination). The
        // index/scale are GP and set by address-mode folding; scale<=1
        // means *1.
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        double v = *reinterpret_cast<double*>(addr);
        ctx.cpu.vec[hwIndex(instr.rd)] = {};
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = v;
        break;
    }
    case Op::MOVSD_MR:
    case Op::VMOVSD_MR: {
        // movsd [rd + index*scale + disp], xs1  ; mem64 = xs1.low (base is rd).
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        *reinterpret_cast<double*>(addr) = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        break;
    }
    case Op::ADDSD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = ctx.cpu.vec[hwIndex(instr.rs1)].d[0] + ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        break;
    }
    case Op::SUBSD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = ctx.cpu.vec[hwIndex(instr.rs1)].d[0] - ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        break;
    }
    case Op::MULSD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = ctx.cpu.vec[hwIndex(instr.rs1)].d[0] * ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        break;
    }
    // FP division never traps: with exceptions masked (as JIT code runs) x/0 is +-inf
    // and 0/0 a NaN, IEEE 754. Only the INTEGER divisions fault.
    case Op::DIVSD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = ctx.cpu.vec[hwIndex(instr.rs1)].d[0] / ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        break;
    }
    // SSE scalar min/max + packed bit-mask AND. The
    // shape is identical to ADDSD/MULSD : rd = OP(rs1, rs2). For ANDPD
    // both lanes of the packed double are masked.
    case Op::MAXSD_RR: {
        double a = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        double b = ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        // x86 MAXSD : if either operand is NaN, the destination = rs2.
        // Otherwise, if rs1 > rs2, dst = rs1 ; else dst = rs2.
        // (This is the "wrong way around" semantics x86 has historically.)
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = (a > b) ? a : b;
        break;
    }
    case Op::MINSD_RR: {
        double a = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        double b = ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = (a < b) ? a : b;
        break;
    }
    // ANDPD_RR is in the uniform AND case below -- ANDPD/ANDPS/PAND are
    // bit-identical 128-bit AND, x86 distinguishes them only in the encoding.
    // Scalar single-precision min/max.
    case Op::MAXSS_RR: {
        float a = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        float b = ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = (a > b) ? a : b;
        break;
    }
    case Op::MINSS_RR: {
        float a = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        float b = ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = (a < b) ? a : b;
        break;
    }
    // Packed-XMM bitwise (full 128-bit AND/OR/XOR/ANDN).
    // All semantically identical at the bit level whether packed-double
    // (ANDPD/ORPD/...), packed-single (ANDPS/...) or packed-integer
    // (PXOR/PAND/...) -- x86 distinguishes them only in the encoding.
    // Single handler per semantic ; 4 semantics x 4 spellings.
    // The unified XMM-bitwise handlers read both rs1 and rs2 (3-addr Phorm
    // IR `rd = rs1 OP rs2`). Legacy compiler emissions (the XORPS zero
    // idiom `xorps xd, xd` and similar) carry the operand only in rs1,
    // leaving rs2 = NO_REG. Reading vec[NO_REG (=65535)] segfaults --
    // collapse rs2 to rs1 when unset so the 2-addr legacy emission's
    // semantics are preserved (`xd = rs1 OP rs1` = 0 for XOR-self, idem
    // for AND-self, etc).
    case Op::ORPD_RR:
    case Op::ORPS_RR:
    case Op::POR_RR: {
        VReg src2 = (instr.rs2 != NO_REG) ? instr.rs2 : instr.rs1;
        ctx.cpu.vec[hwIndex(instr.rd)].i64[0] =
            ctx.cpu.vec[hwIndex(instr.rs1)].i64[0] | ctx.cpu.vec[hwIndex(src2)].i64[0];
        ctx.cpu.vec[hwIndex(instr.rd)].i64[1] =
            ctx.cpu.vec[hwIndex(instr.rs1)].i64[1] | ctx.cpu.vec[hwIndex(src2)].i64[1];
        break;
    }
    case Op::XORPD_RR:
    case Op::XORPS_RR:
    case Op::PXOR_RR: {
        VReg src2 = (instr.rs2 != NO_REG) ? instr.rs2 : instr.rs1;
        ctx.cpu.vec[hwIndex(instr.rd)].i64[0] =
            ctx.cpu.vec[hwIndex(instr.rs1)].i64[0] ^ ctx.cpu.vec[hwIndex(src2)].i64[0];
        ctx.cpu.vec[hwIndex(instr.rd)].i64[1] =
            ctx.cpu.vec[hwIndex(instr.rs1)].i64[1] ^ ctx.cpu.vec[hwIndex(src2)].i64[1];
        break;
    }
    case Op::ANDPD_RR:
    case Op::ANDPS_RR:
    case Op::PAND_RR: {
        VReg src2 = (instr.rs2 != NO_REG) ? instr.rs2 : instr.rs1;
        ctx.cpu.vec[hwIndex(instr.rd)].i64[0] =
            ctx.cpu.vec[hwIndex(instr.rs1)].i64[0] & ctx.cpu.vec[hwIndex(src2)].i64[0];
        ctx.cpu.vec[hwIndex(instr.rd)].i64[1] =
            ctx.cpu.vec[hwIndex(instr.rs1)].i64[1] & ctx.cpu.vec[hwIndex(src2)].i64[1];
        break;
    }
    case Op::ANDNPD_RR:
    case Op::ANDNPS_RR:
    case Op::PANDN_RR: {
        // x = (~rs1) & rs2 (Intel naming : dest = NOT(dest) AND src).
        VReg src2 = (instr.rs2 != NO_REG) ? instr.rs2 : instr.rs1;
        ctx.cpu.vec[hwIndex(instr.rd)].i64[0] =
            (~ctx.cpu.vec[hwIndex(instr.rs1)].i64[0]) & ctx.cpu.vec[hwIndex(src2)].i64[0];
        ctx.cpu.vec[hwIndex(instr.rd)].i64[1] =
            (~ctx.cpu.vec[hwIndex(instr.rs1)].i64[1]) & ctx.cpu.vec[hwIndex(src2)].i64[1];
        break;
    }
    // BMI1 single-source GPR bit-count.
    case Op::POPCNT_RR: {
        // `popcnt64` is shared with const_prop's fold -- see lzcnt64's note.
        ctx.cpu.gpr[hwIndex(instr.rd)] =
            popcnt64(static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val));
        break;
    }
    case Op::BSWAP_R: {
        // Byte-swap rs1 -> rd, honoring the operand width like x86 `bswap`.
        // A 32-bit `bswap eax` reverses only the low 4 bytes and zero-extends
        // into the full 64-bit register (every 32-bit write clears the upper
        // half); a 64-bit `bswap rax` reverses all 8. The JIT picks eax vs rax
        // from instr.size (FK::BSWAP_R64 renders `sz ? sz : 4`), so a size-4
        // BSWAP_R (the SHA big-endian word-load peephole) MUST swap 32 bits
        // here too -- else a zero-extended 4-byte load byte-swaps into the
        // upper half and the following size-4 store writes zero.
        uint64_t src = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val);
        if (instr.size == 8) {
        #if defined(_MSC_VER)
            ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(_byteswap_uint64(src));
        #else
            ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(__builtin_bswap64(src));
        #endif
        } else {
        #if defined(_MSC_VER)
            uint32_t sw = _byteswap_ulong(static_cast<uint32_t>(src));
        #else
            uint32_t sw = __builtin_bswap32(static_cast<uint32_t>(src));
        #endif
            ctx.cpu.gpr[hwIndex(instr.rd)].set32(sw);   // 32-bit write zero-extends upper half
        }
        break;
    }
    // CMOVcc family. 3-addr Phorm IR :
    //   `rd = cond ? rs2 : rs1`
    // where rs1 mirrors rd (the old value) and rs2 is the Intel src
    // operand. Conditions are derived from the standard x86 RFLAGS
    // bits ZF/SF/OF/CF/PF. Single switch -- one handler per condition,
    // sharing the rd-write epilogue.
    PHORM_CASES_CMOVCC_RR: {
        bool cond = evalCond(ctx.cpu.flags, instr.op);
        int64_t src1 = ctx.cpu.gpr[hwIndex(instr.rs1)].val;   // old rd value
        int64_t src2 = (instr.rs2 != NO_REG) ? ctx.cpu.gpr[hwIndex(instr.rs2)].val
                                              : ctx.cpu.gpr[hwIndex(instr.rs1)].val;
        ctx.cpu.gpr[hwIndex(instr.rd)] = cond ? src2 : src1;
        break;
    }
    // SSE2 packed integer compare. 3-addr
    // IR `rd = (rs1 OP rs2) ? -1 : 0` per lane. Lane width varies per
    // suffix but the shape is uniform : iterate lanes, write all-1s
    // (FF / FFFF / FFFFFFFF / FFFFFFFFFFFFFFFF) on match, all-0s on miss.
    case Op::PCMPEQB_RR: {
        for (int i = 0; i < 16; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i8[i] =
                (ctx.cpu.vec[hwIndex(instr.rs1)].i8[i] == ctx.cpu.vec[hwIndex(instr.rs2)].i8[i])
                ? static_cast<int8_t>(-1) : 0;
        }
        break;
    }
    case Op::PCMPEQW_RR: {
        for (int i = 0; i < 8; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i16[i] =
                (ctx.cpu.vec[hwIndex(instr.rs1)].i16[i] == ctx.cpu.vec[hwIndex(instr.rs2)].i16[i])
                ? static_cast<int16_t>(-1) : 0;
        }
        break;
    }
    case Op::PCMPEQD_RR: {
        for (int i = 0; i < 4; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i32[i] =
                (ctx.cpu.vec[hwIndex(instr.rs1)].i32[i] == ctx.cpu.vec[hwIndex(instr.rs2)].i32[i])
                ? -1 : 0;
        }
        break;
    }
    case Op::PCMPEQQ_RR: {
        for (int i = 0; i < 2; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i64[i] =
                (ctx.cpu.vec[hwIndex(instr.rs1)].i64[i] == ctx.cpu.vec[hwIndex(instr.rs2)].i64[i])
                ? -1LL : 0;
        }
        break;
    }
    case Op::PCMPGTB_RR: {
        for (int i = 0; i < 16; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i8[i] =
                (ctx.cpu.vec[hwIndex(instr.rs1)].i8[i] > ctx.cpu.vec[hwIndex(instr.rs2)].i8[i])
                ? static_cast<int8_t>(-1) : 0;
        }
        break;
    }
    case Op::PCMPGTW_RR: {
        for (int i = 0; i < 8; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i16[i] =
                (ctx.cpu.vec[hwIndex(instr.rs1)].i16[i] > ctx.cpu.vec[hwIndex(instr.rs2)].i16[i])
                ? static_cast<int16_t>(-1) : 0;
        }
        break;
    }
    case Op::PCMPGTD_RR: {
        for (int i = 0; i < 4; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i32[i] =
                (ctx.cpu.vec[hwIndex(instr.rs1)].i32[i] > ctx.cpu.vec[hwIndex(instr.rs2)].i32[i])
                ? -1 : 0;
        }
        break;
    }
    case Op::PCMPGTQ_RR: {
        for (int i = 0; i < 2; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i64[i] =
                (ctx.cpu.vec[hwIndex(instr.rs1)].i64[i] > ctx.cpu.vec[hwIndex(instr.rs2)].i64[i])
                ? -1LL : 0;
        }
        break;
    }
    // SSE2 imm8 shift family. 10 ops sharing the
    // SSE_SHIFT_IMM_RI FasmKind. All RMW : rd is read (the operand
    // register, with rs1 = rd after the asm RMW mirror) and written.
    // The interpreter snapshots rs1's lanes before the write loop
    // since rd may alias rs1 in the 3-addr form. Out-of-range
    // immediate produces all-zeros for SLL/SRL (per Intel SDM) and
    // sign-replication for SRA (achieved by clamping the shift to
    // lane_width-1, which already produces the sign bit). The full
    // 128-bit byte shifts (PSLLDQ/PSRLDQ) similarly produce 0 when
    // imm >= 16.
    case Op::PSLLDQ_RI:
    case Op::PSRLDQ_RI: {
        // Byte i of the result is source byte i - imm (left) or i + imm (right).
        uint8_t imm = static_cast<uint8_t>(instr.imm);
        if (imm >= 16) {
            ctx.cpu.vec[hwIndex(instr.rd)].i64[0] = 0;
            ctx.cpu.vec[hwIndex(instr.rd)].i64[1] = 0;
        } else {
            const int step = instr.op == Op::PSLLDQ_RI ? -static_cast<int>(imm) : static_cast<int>(imm);
            int8_t b[16];
            for (int i = 0; i < 16; ++i) b[i] = ctx.cpu.vec[hwIndex(instr.rs1)].i8[i];
            for (int i = 0; i < 16; ++i) {
                int src = i + step;
                ctx.cpu.vec[hwIndex(instr.rd)].i8[i] = (src >= 0 && src < 16) ? b[src] : 0;
            }
        }
        for (int i = 2; i < 4; ++i) ctx.cpu.vec[hwIndex(instr.rd)].i64[i] = 0;
        break;
    }
    case Op::PSLLW_RI:
        shiftLanesImm<int16_t>(ctx.cpu.vec[hwIndex(instr.rd)], ctx.cpu.vec[hwIndex(instr.rs1)],
                               static_cast<uint8_t>(instr.imm), LaneShift::Left, 16);
        break;
    case Op::PSRLW_RI:
        shiftLanesImm<int16_t>(ctx.cpu.vec[hwIndex(instr.rd)], ctx.cpu.vec[hwIndex(instr.rs1)],
                               static_cast<uint8_t>(instr.imm), LaneShift::RightLogical, 16);
        break;
    case Op::PSRAW_RI:
        shiftLanesImm<int16_t>(ctx.cpu.vec[hwIndex(instr.rd)], ctx.cpu.vec[hwIndex(instr.rs1)],
                               static_cast<uint8_t>(instr.imm), LaneShift::RightArith, 16);
        break;
    case Op::PSLLD_RI:
        shiftLanesImm<int32_t>(ctx.cpu.vec[hwIndex(instr.rd)], ctx.cpu.vec[hwIndex(instr.rs1)],
                               static_cast<uint8_t>(instr.imm), LaneShift::Left, 16);
        break;
    case Op::PSRLD_RI:
        shiftLanesImm<int32_t>(ctx.cpu.vec[hwIndex(instr.rd)], ctx.cpu.vec[hwIndex(instr.rs1)],
                               static_cast<uint8_t>(instr.imm), LaneShift::RightLogical, 16);
        break;
    case Op::PSRAD_RI:
        shiftLanesImm<int32_t>(ctx.cpu.vec[hwIndex(instr.rd)], ctx.cpu.vec[hwIndex(instr.rs1)],
                               static_cast<uint8_t>(instr.imm), LaneShift::RightArith, 16);
        break;
    case Op::PSLLQ_RI:
        shiftLanesImm<int64_t>(ctx.cpu.vec[hwIndex(instr.rd)], ctx.cpu.vec[hwIndex(instr.rs1)],
                               static_cast<uint8_t>(instr.imm), LaneShift::Left, 16);
        break;
    case Op::PSRLQ_RI:
        shiftLanesImm<int64_t>(ctx.cpu.vec[hwIndex(instr.rd)], ctx.cpu.vec[hwIndex(instr.rs1)],
                               static_cast<uint8_t>(instr.imm), LaneShift::RightLogical, 16);
        break;
    // PALIGNR : concatenate-and-shift. Phorm 3-addr RMW form :
    //   rd_new[i] = byte i of ((rs1_old << 128) | rs2_old) >> (imm * 8) bytes,
    //   for output byte i in 0..15.
    // Concretely : for each output byte i, the source byte index is
    // (i + imm). If src_idx < 16 -> read rs2[src_idx] (low half of the
    // concatenation -- Intel "src"). If 16 <= src_idx < 32 -> read
    // rs1[src_idx - 16] (high half -- Intel "dst", which after the asm
    // RMW mirror is rs1). If src_idx >= 32 -> 0. Snapshot both rs1 and
    // rs2 bytes first because rd may alias either (`palignr xmm0, xmm0,
    // imm` is legal -- the mirror sets rs1=rd, and the user may also
    // name rd as rs2).
    case Op::PALIGNR_RI: {
        int8_t hi[16], lo[16];
        for (int i = 0; i < 16; ++i) hi[i] = ctx.cpu.vec[hwIndex(instr.rs1)].i8[i];
        for (int i = 0; i < 16; ++i) lo[i] = ctx.cpu.vec[hwIndex(instr.rs2)].i8[i];
        int imm = static_cast<int>(static_cast<uint8_t>(instr.imm));
        for (int i = 0; i < 16; ++i) {
            int src_idx = i + imm;
            int8_t b;
            if (src_idx < 16)      b = lo[src_idx];
            else if (src_idx < 32) b = hi[src_idx - 16];
            else                   b = 0;
            ctx.cpu.vec[hwIndex(instr.rd)].i8[i] = b;
        }
        // Zero the YMM-view upper bits for deterministic readback (PALIGNR
        // writes only the low 128).
        for (int i = 2; i < 4; ++i) ctx.cpu.vec[hwIndex(instr.rd)].i64[i] = 0;
        break;
    }
    // AVX2 / AVX-512 packed integer 3-op family: lane-wise add / sub / bitwise / compare over the
    // instruction's width (vecLanes2). NON-RMW: `rd = rs1 OP rs2`. Adds, subtracts and products
    // wrap, so they run unsigned (defined in C++). A compare writes all ones on a hit.
    case Op::VPADDB_RR: vecLanes2<uint8_t>(ctx.cpu, instr, [](uint8_t x, uint8_t y) { return uint8_t(x + y); }); break;
    case Op::VPADDW_RR: vecLanes2<uint16_t>(ctx.cpu, instr, [](uint16_t x, uint16_t y) { return uint16_t(x + y); }); break;
    case Op::VPADDD_RR: vecLanes2<uint32_t>(ctx.cpu, instr, [](uint32_t x, uint32_t y) { return x + y; }); break;
    case Op::VPADDQ_RR: vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x + y; }); break;
    case Op::VPSUBB_RR: vecLanes2<uint8_t>(ctx.cpu, instr, [](uint8_t x, uint8_t y) { return uint8_t(x - y); }); break;
    case Op::VPSUBW_RR: vecLanes2<uint16_t>(ctx.cpu, instr, [](uint16_t x, uint16_t y) { return uint16_t(x - y); }); break;
    case Op::VPSUBD_RR: vecLanes2<uint32_t>(ctx.cpu, instr, [](uint32_t x, uint32_t y) { return x - y; }); break;
    case Op::VPSUBQ_RR: vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x - y; }); break;
    case Op::VPMULLW_RR: vecLanes2<uint16_t>(ctx.cpu, instr, [](uint16_t x, uint16_t y) { return uint16_t(uint32_t(x) * y); }); break;
    case Op::VPMULLD_RR: vecLanes2<uint32_t>(ctx.cpu, instr, [](uint32_t x, uint32_t y) { return x * y; }); break;
    case Op::VPAND_RR:  vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x & y; }); break;
    case Op::VPANDN_RR: vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return ~x & y; }); break;
    case Op::VPOR_RR:   vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x | y; }); break;
    case Op::VPXOR_RR:  vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x ^ y; }); break;
    case Op::VPCMPEQB_RR: vecLanes2<int8_t>(ctx.cpu, instr, [](int8_t x, int8_t y) { return int8_t(x == y ? -1 : 0); }); break;
    case Op::VPCMPEQW_RR: vecLanes2<int16_t>(ctx.cpu, instr, [](int16_t x, int16_t y) { return int16_t(x == y ? -1 : 0); }); break;
    case Op::VPCMPEQD_RR: vecLanes2<int32_t>(ctx.cpu, instr, [](int32_t x, int32_t y) { return int32_t(x == y ? -1 : 0); }); break;
    case Op::VPCMPEQQ_RR: vecLanes2<int64_t>(ctx.cpu, instr, [](int64_t x, int64_t y) { return int64_t(x == y ? -1 : 0); }); break;
    case Op::VPCMPGTB_RR: vecLanes2<int8_t>(ctx.cpu, instr, [](int8_t x, int8_t y) { return int8_t(x > y ? -1 : 0); }); break;
    case Op::VPCMPGTW_RR: vecLanes2<int16_t>(ctx.cpu, instr, [](int16_t x, int16_t y) { return int16_t(x > y ? -1 : 0); }); break;
    case Op::VPCMPGTD_RR: vecLanes2<int32_t>(ctx.cpu, instr, [](int32_t x, int32_t y) { return int32_t(x > y ? -1 : 0); }); break;
    case Op::VPCMPGTQ_RR: vecLanes2<int64_t>(ctx.cpu, instr, [](int64_t x, int64_t y) { return int64_t(x > y ? -1 : 0); }); break;
    // Load-fused packed compare / or: src2 is the instruction's width of bytes from memory
    // ([rs2 + rs3*scale + disp], MemBasePos::Rs2), rs1 = the other register (VEX.vvvv),
    // rd = dest. Byte loop (unaligned-safe); mirrors the _RR forms above.
    case Op::VPCMPEQB_RM_MEM:
    case Op::VPOR_RM_MEM: {
        const int n = static_cast<int>(encodedVecBytes(instr));
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        VectorReg m{}, r{};
        loadPacked(&m, effectiveAddr(ctx.cpu, instr), static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            r.i8[i] = instr.op == Op::VPOR_RM_MEM ? static_cast<int8_t>(a.i8[i] | m.i8[i])
                                                  : static_cast<int8_t>(a.i8[i] == m.i8[i] ? -1 : 0);
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // The per-lane bit shifts by imm8 (3-op VEX form). NON-RMW: `rd = rs1 OP imm8` over the
    // encoder's width, the lane in the op; an oversize count zeroes (SRL / SLL) or sign-fills
    // (SRA).
    case Op::VPSLLW_RRI: case Op::VPSLLD_RRI: case Op::VPSLLQ_RRI:
    case Op::VPSRLW_RRI: case Op::VPSRLD_RRI: case Op::VPSRLQ_RRI:
    case Op::VPSRAW_RRI: case Op::VPSRAD_RRI: case Op::VPSRAQ_RRI: {
        const unsigned imm = static_cast<uint8_t>(instr.imm);
        const Op o = instr.op;
        const LaneShift kind = o == Op::VPSLLW_RRI || o == Op::VPSLLD_RRI || o == Op::VPSLLQ_RRI ? LaneShift::Left
                             : o == Op::VPSRAW_RRI || o == Op::VPSRAD_RRI || o == Op::VPSRAQ_RRI ? LaneShift::RightArith
                                                                                                  : LaneShift::RightLogical;
        VectorReg& dst = ctx.cpu.vec[hwIndex(instr.rd)];
        const VectorReg& src = ctx.cpu.vec[hwIndex(instr.rs1)];
        const int bytes = static_cast<int>(encodedVecBytes(instr));
        if (o == Op::VPSLLW_RRI || o == Op::VPSRLW_RRI || o == Op::VPSRAW_RRI)
            shiftLanesImm<int16_t>(dst, src, imm, kind, bytes);
        else if (o == Op::VPSLLD_RRI || o == Op::VPSRLD_RRI || o == Op::VPSRAD_RRI)
            shiftLanesImm<int32_t>(dst, src, imm, kind, bytes);
        else
            shiftLanesImm<int64_t>(dst, src, imm, kind, bytes);
        break;
    }
    // BMI1/2 VEX-encoded 3-operand GPR family. All non-RMW :
    // `rd = rs1 OP rs2`. 64-bit semantics (W=1 in the VEX encoding).
    case Op::ANDN_RR: {
        // rd = ~rs1 & rs2.
        uint64_t a = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val);
        uint64_t b = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs2)].val);
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>((~a) & b);
        break;
    }
    case Op::PEXT_RR:
    case Op::PDEP_RR: {
        // PEXT, parallel bit extract: walks rs1 LSB-first ; for each set bit
        // in rs2 (the mask), collects the corresponding bit of rs1
        // into the next position of the result. Cleared mask bits skip.
        // PDEP, parallel bit deposit (PEXT's inverse): takes rs1's LSBs and
        // spreads them across the set bits of rs2 (the mask) in order.
        // Both pair mask bit `i` with packed bit `k`; they differ in which side
        // is read and which written.
        const bool extract = instr.op == Op::PEXT_RR;
        uint64_t src  = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val);
        uint64_t mask = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs2)].val);
        uint64_t out  = 0;
        int       k   = 0;
        for (int i = 0; i < 64; ++i) {
            if (mask & (1ULL << i)) {
                const int from = extract ? i : k;
                const int to   = extract ? k : i;
                if (src & (1ULL << from)) out |= (1ULL << to);
                ++k;
            }
        }
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(out);
        break;
    }
    case Op::BLSR_RR: {
        // rd = rs1 & (rs1 - 1) : reset the lowest set bit. Unlike the
        // shift-x ops, BLSR DOES write flags : CF = (src == 0),
        // ZF = (result == 0), SF = result MSB (OF/PF/AF cleared/undefined).
        // Operand width from instr.size ; a 32-bit blsr zero-extends the
        // 64-bit dest like every VEX GPR op.
        uint8_t size = instr.operandBytes();
        uint64_t mask = (size >= 8) ? ~0ULL : ((1ULL << (size * 8)) - 1);
        uint64_t src = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val) & mask;
        uint64_t res = (src & (src - 1)) & mask;
        if (size == 4) ctx.cpu.gpr[hwIndex(instr.rd)].set32(static_cast<int32_t>(res));
        else           ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(res);
        ctx.cpu.flags.CF = (src == 0);
        ctx.cpu.flags.ZF = (res == 0);
        ctx.cpu.flags.SF = ((res >> (size * 8 - 1)) & 1ULL) != 0;
        break;
    }
    case Op::BZHI_RR: {
        // rd = rs1 with bits [n, width) cleared, n = rs2's low byte; rs1 whole when n >= width.
        // CF = (n >= width), ZF / SF from the result, OF cleared.
        const uint8_t size = instr.operandBytes();
        const unsigned bits = size * 8u;
        const uint64_t mask = (size >= 8) ? ~0ULL : ((1ULL << bits) - 1);
        const uint64_t src = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val) & mask;
        const unsigned n = static_cast<unsigned>(ctx.cpu.gpr[hwIndex(instr.rs2)].val & 0xFF);
        const uint64_t res = n >= bits ? src : (src & ((1ULL << n) - 1));
        if (size == 4) ctx.cpu.gpr[hwIndex(instr.rd)].set32(static_cast<int32_t>(res));
        else           ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(res);
        ctx.cpu.flags.CF = n >= bits;
        ctx.cpu.flags.ZF = (res == 0);
        ctx.cpu.flags.SF = ((res >> (bits - 1)) & 1ULL) != 0;
        ctx.cpu.flags.OF = false;
        break;
    }
    // PSHUFLW : shuffle low 4 words via imm8 ; the high 4 words are
    // copied unchanged. PSHUFHW : same for the high 4 words, low 4
    // copied unchanged. Both NON-RMW ; snapshot rs1's words to support
    // rd aliasing rs1 (the user can name the same XMM in both slots).
    case Op::PSHUFLW_RI: {
        int16_t w[8];
        for (int i = 0; i < 8; ++i) w[i] = ctx.cpu.vec[hwIndex(instr.rs1)].i16[i];
        uint8_t imm = static_cast<uint8_t>(instr.imm);
        for (int i = 0; i < 4; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i16[i] = w[(imm >> (i * 2)) & 0x3];
        }
        for (int i = 4; i < 8; ++i) ctx.cpu.vec[hwIndex(instr.rd)].i16[i] = w[i];
        for (int i = 2; i < 4; ++i) ctx.cpu.vec[hwIndex(instr.rd)].i64[i] = 0;
        break;
    }
    case Op::PSHUFHW_RI: {
        int16_t w[8];
        for (int i = 0; i < 8; ++i) w[i] = ctx.cpu.vec[hwIndex(instr.rs1)].i16[i];
        uint8_t imm = static_cast<uint8_t>(instr.imm);
        for (int i = 0; i < 4; ++i) ctx.cpu.vec[hwIndex(instr.rd)].i16[i] = w[i];
        for (int i = 0; i < 4; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i16[i + 4] = w[((imm >> (i * 2)) & 0x3) + 4];
        }
        for (int i = 2; i < 4; ++i) ctx.cpu.vec[hwIndex(instr.rd)].i64[i] = 0;
        break;
    }
    // PSHUFD : packed dword shuffle, NON-RMW with imm8 selector. For
    // each output dword i in 0..3 : rd.dword[i] = rs1.dword[(imm >> (i*2)) & 3].
    // Snapshot rs1 because the asm payload may have rd == rs1 (no
    // 3-addr mirror needed since PSHUFD doesn't read rd ; the user
    // can name the same XMM reg in both positions).
    case Op::PSHUFD_RI: {
        int32_t lut[4];
        for (int i = 0; i < 4; ++i) lut[i] = ctx.cpu.vec[hwIndex(instr.rs1)].i32[i];
        uint8_t imm = static_cast<uint8_t>(instr.imm);
        for (int i = 0; i < 4; ++i) {
            ctx.cpu.vec[hwIndex(instr.rd)].i32[i] = lut[(imm >> (i * 2)) & 0x3];
        }
        // Zero the upper 4 dwords of the YMM view (PSHUFD writes only
        // the low 128 bits ; the upper bits stay defined by whatever
        // was there. For the SSE-128 register view this is moot since
        // Phorm treats vec[r] as 16 bytes ; explicit zero keeps the
        // YMM-view interpretation deterministic).
        for (int i = 4; i < 8; ++i) ctx.cpu.vec[hwIndex(instr.rd)].i32[i] = 0;
        break;
    }
    // PSHUFB : packed byte shuffle. Phorm 3-addr IR for an asm RMW :
    // `pshufb dst, idx` -> rd = dst-as-LUT, rs1 = dst-snapshot (mirror),
    // rs2 = idx. For each byte i in rd : if idx.byte[i].MSB set then
    // rd.byte[i] = 0, else rd.byte[i] = LUT[idx.byte[i] & 0x0F]. Must
    // snapshot rs1's bytes before the loop because rd may alias rs1
    // (compiler/asm convention sets rs1 = mirror of original dst).
    case Op::PSHUFB_RR: {
        int8_t lut[16];
        for (int i = 0; i < 16; ++i) lut[i] = ctx.cpu.vec[hwIndex(instr.rs1)].i8[i];
        for (int i = 0; i < 16; ++i) {
            uint8_t idx = static_cast<uint8_t>(ctx.cpu.vec[hwIndex(instr.rs2)].i8[i]);
            ctx.cpu.vec[hwIndex(instr.rd)].i8[i] =
                (idx & 0x80) ? int8_t(0) : lut[idx & 0x0F];
        }
        break;
    }
    // VPSHUFB (VEX / EVEX): per-128-lane byte shuffle. rd = shuffle of the
    // rs1 table by the rs2 control, INDEPENDENTLY within each 16-byte lane :
    // for byte i, control c = rs2[i] ; if c.MSB set -> 0, else rd[i] =
    // rs1[lane_base + (c & 0x0F)] with lane_base = i & ~15.
    case Op::VPSHUFB_RR: {
        const VectorReg lut = ctx.cpu.vec[hwIndex(instr.rs1)], ctl = ctx.cpu.vec[hwIndex(instr.rs2)];
        const int n = static_cast<int>(encodedVecBytes(instr));
        VectorReg r{};
        for (int i = 0; i < n; ++i) {
            const uint8_t c = static_cast<uint8_t>(ctl.i8[i]);
            r.i8[i] = (c & 0x80) ? int8_t(0) : lut.i8[(i & ~15) + (c & 0x0F)];
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // PMOVMSKB : extract the MSB of each of the 16 bytes in xs1 into bits
    // 0..15 of rd ; bits 16..63 of rd are zero (x86 zero-extends a 32-bit
    // result to 64 in the architecturally-correct register write).
    case Op::PMOVMSKB_RR: {
        uint32_t mask = 0;
        for (int i = 0; i < 16; ++i) {
            uint8_t b = static_cast<uint8_t>(ctx.cpu.vec[hwIndex(instr.rs1)].i8[i]);
            mask |= (uint32_t)(b >> 7) << i;
        }
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(mask);
        break;
    }
    // AVX2 VPMOVMSKB : YMM-source form. Same shape as PMOVMSKB_RR but
    // extracts MSBs from 32 bytes, producing a 32-bit mask.
    case Op::VPMOVMSKB_YMM_RR: {
        // At VEX.128 this IS `vpmovmskb r32, xmm`: 16 lanes. Its size may be the GPR
        // destination's width, so the lanes are the encoder's VEX.L.
        uint32_t mask = 0;
        const int lanes = static_cast<int>(encodedVecBytes(instr));
        for (int i = 0; i < lanes; ++i) {
            uint8_t b = static_cast<uint8_t>(ctx.cpu.vec[hwIndex(instr.rs1)].i8[i]);
            mask |= (uint32_t)(b >> 7) << i;
        }
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(mask);
        break;
    }
    // VMOVMSKPS / PD: each lane's sign, a bit a lane.
    case Op::VMOVMSKPS_YMM_RR: case Op::VMOVMSKPD_YMM_RR: {
        const VectorReg& v = ctx.cpu.vec[hwIndex(instr.rs1)];
        const bool pd = instr.op == Op::VMOVMSKPD_YMM_RR;
        const int lanes = static_cast<int>(encodedVecBytes(instr)) / (pd ? 8 : 4);
        uint32_t mask = 0;
        for (int i = 0; i < lanes; ++i) mask |= (pd ? v.i64[i] < 0 : v.i32[i] < 0) ? uint32_t{1} << i : 0u;
        ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(mask);
        break;
    }
    // A pool table's address: the compiler's own copy of its bytes.
    case Op::LEA_TABLE_RC:
        ctx.cpu.gpr[hwIndex(instr.rd)] = reinterpret_cast<int64_t>(poolTableBytes(instr.imm).data());
        break;
    // VPBROADCASTB / W / D: the low byte / word / dword of xs1 into every lane of the width.
    case Op::VPBROADCASTB_RR: vecFill(ctx.cpu, instr, ctx.cpu.vec[hwIndex(instr.rs1)].i8[0]); break;
    case Op::VPBROADCASTW_RR: vecFill(ctx.cpu, instr, ctx.cpu.vec[hwIndex(instr.rs1)].i16[0]); break;
    case Op::VPBROADCASTD_RR: vecFill(ctx.cpu, instr, ctx.cpu.vec[hwIndex(instr.rs1)].i32[0]); break;
    // VPSHUFD: in each 128-bit lane, dword i of the result is dword imm[2i+1:2i] of that lane.
    case Op::VPSHUFD_RI: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const uint8_t imm = static_cast<uint8_t>(instr.imm);
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 16);
        VectorReg r{};
        for (int lane = 0; lane < lanes; ++lane)
            for (int i = 0; i < 4; ++i) r.i32[4 * lane + i] = a.i32[4 * lane + ((imm >> (2 * i)) & 3)];
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // VZEROUPPER: zero bits 128..511 of zmm0..zmm15 (zmm16..31 are left alone, as the SDM has
    // it). In hw this retires the AVX-dirty state.
    case Op::VZEROUPPER: {
        for (int r = 0; r < 16; ++r)
            std::memset(ctx.cpu.vec[r].i8 + 16, 0, sizeof(VectorReg) - 16);
        break;
    }
    case Op::LZCNT_RR: {
        // x86 LZCNT semantics : count leading zeros, returns 64 for src==0
        // (distinct from BSR which is undefined for zero input). `lzcnt64` is the
        // ONE definition, shared with const_prop's fold so a constant-argument
        // call cannot disagree with what this executes.
        ctx.cpu.gpr[hwIndex(instr.rd)] =
            lzcnt64(static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val));
        break;
    }
    // SSE scalar-double with an immediate FP constant (rd = rs1 OP (double)imm).
    // The constant has no register; its 64-bit pattern rides in imm. Matches
    // the JIT's RIP-relative `op xd, [Lc]` against in-image constant data.
    case Op::ADDSD_RM:
    case Op::SUBSD_RM:
    case Op::MULSD_RM:
    case Op::DIVSD_RM: {
        double c;
        std::memcpy(&c, &instr.imm, sizeof(double));
        double a = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        double r;
        switch (instr.op) {
            case Op::ADDSD_RM: r = a + c; break;
            case Op::SUBSD_RM: r = a - c; break;
            case Op::MULSD_RM: r = a * c; break;
            case Op::DIVSD_RM: r = a / c; break;   // never traps, see DIVSD_RR
            default: throw std::logic_error("SD_RM: unexpected op");
        }
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = r;
        break;
    }
    // The single-precision siblings: the constant is imm's low 32 bits.
    case Op::ADDSS_RM:
    case Op::SUBSS_RM:
    case Op::MULSS_RM:
    case Op::DIVSS_RM: {
        float c;
        std::memcpy(&c, &instr.imm, sizeof(float));
        float a = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        float r;
        switch (instr.op) {
            case Op::ADDSS_RM: r = a + c; break;
            case Op::SUBSS_RM: r = a - c; break;
            case Op::MULSS_RM: r = a * c; break;
            case Op::DIVSS_RM: r = a / c; break;   // never traps, see DIVSD_RR
            default: throw std::logic_error("SS_RM: unexpected op");
        }
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = r;
        break;
    }
    // SSE scalar-double with a GENERAL memory source operand (load-fused):
    //   rd = rs1 OP [base(rs2) + index(rs3)*scale + disp]
    // Mirrors MOVSD_RM's address computation; rs1 is the XMM accumulator.
    case Op::ADDSD_RM_MEM:
    case Op::SUBSD_RM_MEM:
    case Op::MULSD_RM_MEM:
    case Op::DIVSD_RM_MEM:
    // VEX 3-op scalar SSE with memory source. At the IR level -- and
    // therefore at interpret time -- these are byte-identical to the
    // legacy _RM_MEM ops : `rd.low = rs1.low <op> mem`. The distinction
    // is byte-emit only : the legacy forms lower to 2-op `<op>sd xd, [mem]`
    // (rd must alias rs1 post-2addr-convert), the V-forms stay as 3-op
    // `v<op>sd xd, xs1, [mem]` and preserve rs1.
    case Op::VADDSD_RM_MEM:
    case Op::VSUBSD_RM_MEM:
    case Op::VMULSD_RM_MEM:
    case Op::VDIVSD_RM_MEM: {
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        double c = *reinterpret_cast<double*>(addr);
        double a = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        // The upper lane comes from rs1, read before rd is written (a legacy form has rd == rs1).
        const double u1 = ctx.cpu.vec[hwIndex(instr.rs1)].d[1];
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = u1;
        double r;
        switch (instr.op) {
            case Op::ADDSD_RM_MEM: case Op::VADDSD_RM_MEM: r = a + c; break;
            case Op::SUBSD_RM_MEM: case Op::VSUBSD_RM_MEM: r = a - c; break;
            case Op::MULSD_RM_MEM: case Op::VMULSD_RM_MEM: r = a * c; break;
            default: /* [V]DIVSD_RM_MEM -- never traps, see DIVSD_RR */
                r = a / c; break;
        }
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = r;
        break;
    }
    // Single-precision siblings. Same address computation as SD ;
    // read a 4-byte float from memory instead of an 8-byte double.
    case Op::ADDSS_RM_MEM:
    case Op::SUBSS_RM_MEM:
    case Op::MULSS_RM_MEM:
    case Op::DIVSS_RM_MEM:
    // VEX 3-op single-precision siblings (same story as VMULSD_RM_MEM).
    case Op::VADDSS_RM_MEM:
    case Op::VSUBSS_RM_MEM:
    case Op::VMULSS_RM_MEM:
    case Op::VDIVSS_RM_MEM: {
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        float c = *reinterpret_cast<float*>(addr);
        float a = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        // The upper lanes come from rs1, read before rd is written (a legacy form has rd == rs1).
        const float u1 = ctx.cpu.vec[hwIndex(instr.rs1)].f[1];
        const float u2 = ctx.cpu.vec[hwIndex(instr.rs1)].f[2];
        const float u3 = ctx.cpu.vec[hwIndex(instr.rs1)].f[3];
        ctx.cpu.vec[hwIndex(instr.rd)].f[1] = u1;
        ctx.cpu.vec[hwIndex(instr.rd)].f[2] = u2;
        ctx.cpu.vec[hwIndex(instr.rd)].f[3] = u3;
        float r;
        switch (instr.op) {
            case Op::ADDSS_RM_MEM: case Op::VADDSS_RM_MEM: r = a + c; break;
            case Op::SUBSS_RM_MEM: case Op::VSUBSS_RM_MEM: r = a - c; break;
            case Op::MULSS_RM_MEM: case Op::VMULSS_RM_MEM: r = a * c; break;
            default: /* [V]DIVSS_RM_MEM -- never traps, see DIVSD_RR */
                r = a / c; break;
        }
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = r;
        break;
    }
    // UCOMISS/UCOMISD with memory operand : ordered scalar compare that
    // sets ZF/PF/CF from `rs1_low <=> *(rs2 + rs3*scale + disp)`. No
    // register writeback. Ordered (NaN in either operand => PF=1 and
    // ZF=CF=1). Same flag semantics as the _RR forms above ; only src2
    // read changed to a memory load.
    case Op::UCOMISS_RM_MEM: {
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        ucomiFlags(ctx.cpu.flags, ctx.cpu.vec[hwIndex(instr.rs1)].f[0], *reinterpret_cast<float*>(addr));
        break;
    }
    case Op::UCOMISD_RM_MEM: {
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        ucomiFlags(ctx.cpu.flags, ctx.cpu.vec[hwIndex(instr.rs1)].d[0], *reinterpret_cast<double*>(addr));
        break;
    }
    case Op::SQRTSD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::sqrt(ctx.cpu.vec[hwIndex(instr.rs1)].d[0]);
        break;
    }
    case Op::SQRTSS_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = std::sqrt(ctx.cpu.vec[hwIndex(instr.rs1)].f[0]);
        break;
    }
    case Op::UCOMISD_RR:
    case Op::VUCOMISD_RR: {
        // Compare doubles, set flags (unordered comparison)
        if (!x64::isPhysicalIndex(instr.rs1) || !x64::isPhysicalIndex(instr.rs2)) {
            fprintf(stderr, "[BUG] UCOMISD_RR: rs1=%d rs2=%d func=%s\n",
                    static_cast<int>(instr.rs1.num()), static_cast<int>(instr.rs2.num()),
                    ctx.currentFunction ? ctx.currentFunction->name.c_str() : "?");
        }
        ucomiFlags(ctx.cpu.flags, ctx.cpu.vec[hwIndex(instr.rs1)].d[0], ctx.cpu.vec[hwIndex(instr.rs2)].d[0]);
        break;
    }

    // === SSE Scalar Single (float) ===
    // Use .f[0] directly for proper float precision (no double casting)
    case Op::MOVSS_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        // Note: upper bits (f[1-7]) unchanged per x86 semantics
        break;
    }
    case Op::MOVSS_RM:
    case Op::VMOVSS_RM: {   // VEX also zeroes 255:128, which this clears with the rest
        // movss xd, [rs1+disp]  ; xd.low32 = mem32[rs1+disp], xd[127:32]=0
        // (x86 MOVSS m32->xmm zeros the upper bits of the destination —
        //  the interpreter must too, or a later UCOMISD reading xd.d[0]
        //  picks up stale upper bits as part of the "double". See the
        //  test_floating_point comparison-permutations regression.)
        // index/scale (if any) ride the same SIB form as the integer loads.
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        float v = *reinterpret_cast<float*>(addr);
        ctx.cpu.vec[hwIndex(instr.rd)] = {};
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = v;
        break;
    }
    case Op::MOVSS_MR:
    case Op::VMOVSS_MR: {
        // movss [rd + index*scale + disp], xs1  (base is rd).
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        *reinterpret_cast<float*>(addr) = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        break;
    }
    case Op::ADDSS_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = ctx.cpu.vec[hwIndex(instr.rs1)].f[0] + ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        break;
    }
    case Op::SUBSS_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = ctx.cpu.vec[hwIndex(instr.rs1)].f[0] - ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        break;
    }
    case Op::MULSS_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = ctx.cpu.vec[hwIndex(instr.rs1)].f[0] * ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        break;
    }
    case Op::DIVSS_RR: {   // never traps, see DIVSD_RR
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = ctx.cpu.vec[hwIndex(instr.rs1)].f[0] / ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        break;
    }
    case Op::UCOMISS_RR:
    case Op::VUCOMISS_RR: {
        ucomiFlags(ctx.cpu.flags, ctx.cpu.vec[hwIndex(instr.rs1)].f[0], ctx.cpu.vec[hwIndex(instr.rs2)].f[0]);
        break;
    }

    // === SSE Packed Double (2 x 64-bit) ===
    // MOVAPD_RR / MOVAPS_RR are both 128-bit aligned reg-reg moves --
    // bit-identical, distinguished only by the encoding's "type" hint.
    // Merged into a uniform 128-bit copy via the i64 view. Same below
    // for the RM / MR memory-form variants.
    case Op::MOVAPD_RR:
    case Op::MOVAPS_RR: {
        copyXmm(ctx.cpu, instr.rd, instr.rs1);
        break;
    }
    case Op::MOVAPD_RM:
    case Op::MOVAPS_RM: {
        loadPacked(&ctx.cpu.vec[hwIndex(instr.rd)], effectiveAddr(ctx.cpu, instr), 16);
        break;
    }
    case Op::MOVAPD_MR:
    case Op::MOVAPS_MR: {
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        int64_t* dst = reinterpret_cast<int64_t*>(addr);
        dst[0] = ctx.cpu.vec[hwIndex(instr.rs1)].i64[0];
        dst[1] = ctx.cpu.vec[hwIndex(instr.rs1)].i64[1];
        break;
    }
    case Op::ADDPD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = ctx.cpu.vec[hwIndex(instr.rs1)].d[0] + ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = ctx.cpu.vec[hwIndex(instr.rs1)].d[1] + ctx.cpu.vec[hwIndex(instr.rs2)].d[1];
        break;
    }
    case Op::SUBPD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = ctx.cpu.vec[hwIndex(instr.rs1)].d[0] - ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = ctx.cpu.vec[hwIndex(instr.rs1)].d[1] - ctx.cpu.vec[hwIndex(instr.rs2)].d[1];
        break;
    }
    case Op::MULPD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = ctx.cpu.vec[hwIndex(instr.rs1)].d[0] * ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = ctx.cpu.vec[hwIndex(instr.rs1)].d[1] * ctx.cpu.vec[hwIndex(instr.rs2)].d[1];
        break;
    }
    case Op::DIVPD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = ctx.cpu.vec[hwIndex(instr.rs1)].d[0] / ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = ctx.cpu.vec[hwIndex(instr.rs1)].d[1] / ctx.cpu.vec[hwIndex(instr.rs2)].d[1];
        break;
    }

    // === SSE Packed Single (4 x 32-bit) ===
    // MOVAPS_RR / RM / MR + XORPS_RR all moved upstream into uniform
    // handlers (MOVAPS shares with MOVAPD as 128-bit copy ; XORPS shares
    // with XORPD/PXOR). The x86 ISA distinguishes them only in the
    // encoding ; the bit-level semantics are identical.
    case Op::ADDPS_RR: {
        for (int i = 0; i < 4; i++)
            ctx.cpu.vec[hwIndex(instr.rd)].f[i] = ctx.cpu.vec[hwIndex(instr.rs1)].f[i] + ctx.cpu.vec[hwIndex(instr.rs2)].f[i];
        break;
    }
    case Op::SUBPS_RR: {
        for (int i = 0; i < 4; i++)
            ctx.cpu.vec[hwIndex(instr.rd)].f[i] = ctx.cpu.vec[hwIndex(instr.rs1)].f[i] - ctx.cpu.vec[hwIndex(instr.rs2)].f[i];
        break;
    }
    case Op::MULPS_RR: {
        for (int i = 0; i < 4; i++)
            ctx.cpu.vec[hwIndex(instr.rd)].f[i] = ctx.cpu.vec[hwIndex(instr.rs1)].f[i] * ctx.cpu.vec[hwIndex(instr.rs2)].f[i];
        break;
    }
    case Op::DIVPS_RR: {
        for (int i = 0; i < 4; i++)
            ctx.cpu.vec[hwIndex(instr.rd)].f[i] = ctx.cpu.vec[hwIndex(instr.rs1)].f[i] / ctx.cpu.vec[hwIndex(instr.rs2)].f[i];
        break;
    }

                         //======================================================================
                         // AVX 256-bit Operations (YMM registers)
                         //======================================================================

    // Full 256-bit YMM moves: a bit copy whatever the lane type. The unaligned VMOVUP* forms
    // have the same software semantics (no alignment check; the machine code
    // differs, 0F 10/11 vs 0F 28/29 -- see the "vmovupd" / "vmovups" kInstrTable rows).
    case Op::VMOVAPD_RR: case Op::VMOVAPS_RR: case Op::VMOVUPD_RR: case Op::VMOVUPS_RR:
        ctx.cpu.vec[hwIndex(instr.rd)] = ctx.cpu.vec[hwIndex(instr.rs1)];
        break;
    // vmovddup: each 128-bit lane's even double in both its doubles, the bytes above the width
    // zero.
    case Op::VMOVDDUP_RR: {
        const VectorReg s = ctx.cpu.vec[hwIndex(instr.rs1)];
        VectorReg r{};
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 16);
        for (int i = 0; i < lanes; ++i) r.d[2 * i] = r.d[2 * i + 1] = s.d[2 * i];
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // Size 16 is VEX.128 (the callee-saved XMM save / restore of a ymm function): 16 bytes
    // move, and a load's bytes above the width are zeroed by the shared rule after the switch.
    // A wider store there would write past the 16-byte save slot.
    case Op::VMOVAPD_RM: case Op::VMOVAPS_RM: case Op::VMOVUPD_RM: case Op::VMOVUPS_RM:
        loadPacked(&ctx.cpu.vec[hwIndex(instr.rd)], effectiveAddr(ctx.cpu, instr), encodedVecBytes(instr));
        break;
    case Op::VMOVAPD_MR: case Op::VMOVAPS_MR: case Op::VMOVUPD_MR: case Op::VMOVUPS_MR:
        std::memcpy(reinterpret_cast<void*>(effectiveAddr(ctx.cpu, instr)), &ctx.cpu.vec[hwIndex(instr.rs1)],
                    encodedVecBytes(instr));
        break;
    // Masked store: only the lanes whose mask lane has its sign bit set are written (or
    // touched at all -- a masked-off lane may sit on an unmapped page).
    case Op::VMASKMOVPD_MR: case Op::VMASKMOVPS_MR: case Op::VPMASKMOVD_MR: case Op::VPMASKMOVQ_MR: {
        const size_t lane = (instr.op == Op::VMASKMOVPD_MR || instr.op == Op::VPMASKMOVQ_MR) ? 8 : 4;
        const size_t lanes = encodedVecBytes(instr) / lane;
        char* dst = reinterpret_cast<char*>(effectiveAddr(ctx.cpu, instr));
        const char* src = reinterpret_cast<const char*>(&ctx.cpu.vec[hwIndex(instr.rs1)]);
        const char* mask = reinterpret_cast<const char*>(&ctx.cpu.vec[hwIndex(instr.rs3)]);
        for (size_t i = 0; i < lanes; ++i)
            if (mask[i * lane + lane - 1] & 0x80) std::memcpy(dst + i * lane, src + i * lane, lane);
        break;
    }
    // Masked load: a selected lane reads its element, the others read nothing and are zero.
    case Op::VMASKMOVPD_RM: case Op::VMASKMOVPS_RM: case Op::VPMASKMOVD_RM: case Op::VPMASKMOVQ_RM: {
        const size_t lane = (instr.op == Op::VMASKMOVPD_RM || instr.op == Op::VPMASKMOVQ_RM) ? 8 : 4;
        const size_t lanes = encodedVecBytes(instr) / lane;
        const char* src = reinterpret_cast<const char*>(effectiveAddr(ctx.cpu, instr));
        const char* mask = reinterpret_cast<const char*>(&ctx.cpu.vec[hwIndex(instr.rs1)]);
        VectorReg r{};
        for (size_t i = 0; i < lanes; ++i)
            if (mask[i * lane + lane - 1] & 0x80) std::memcpy(reinterpret_cast<char*>(&r) + i * lane, src + i * lane, lane);
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // AVX 3-operand packed FP: rd = rs1 OP rs2 over the instruction's width.
    case Op::VADDPD_RR: vecLanes2<double>(ctx.cpu, instr, [](double x, double y) { return x + y; }); break;
    case Op::VSUBPD_RR: vecLanes2<double>(ctx.cpu, instr, [](double x, double y) { return x - y; }); break;
    case Op::VMULPD_RR: vecLanes2<double>(ctx.cpu, instr, [](double x, double y) { return x * y; }); break;
    case Op::VDIVPD_RR: vecLanes2<double>(ctx.cpu, instr, [](double x, double y) { return x / y; }); break;
    case Op::VADDPS_RR: vecLanes2<float>(ctx.cpu, instr, [](float x, float y) { return x + y; }); break;
    case Op::VSUBPS_RR: vecLanes2<float>(ctx.cpu, instr, [](float x, float y) { return x - y; }); break;
    case Op::VMULPS_RR: vecLanes2<float>(ctx.cpu, instr, [](float x, float y) { return x * y; }); break;
    case Op::VDIVPS_RR: vecLanes2<float>(ctx.cpu, instr, [](float x, float y) { return x / y; }); break;

    // ---- AVX packed FP bitwise + MAX/MIN -----------------
    // Bitwise ops operate on the raw lane bits. MAX / MIN are the SDM's `src1 > src2 ? src1 :
    // src2` (and `<`): the SECOND operand on a NaN in either and on equal values (+0 / -0).
    case Op::VANDPD_RR: vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x & y; }); break;
    case Op::VORPD_RR:  vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x | y; }); break;
    case Op::VXORPD_RR: vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x ^ y; }); break;
    case Op::VANDPS_RR: vecLanes2<uint32_t>(ctx.cpu, instr, [](uint32_t x, uint32_t y) { return x & y; }); break;
    case Op::VANDNPS_RR: vecLanes2<uint32_t>(ctx.cpu, instr, [](uint32_t x, uint32_t y) { return ~x & y; }); break;
    case Op::VANDNPS_RM_MEM: {
        VectorReg m{};
        loadPacked(&m, effectiveAddr(ctx.cpu, instr), encodedVecBytes(instr));
        vecLanes2With<uint32_t>(ctx.cpu, instr, m, [](uint32_t x, uint32_t y) { return ~x & y; });
        break;
    }
    case Op::VORPS_RR:  vecLanes2<uint32_t>(ctx.cpu, instr, [](uint32_t x, uint32_t y) { return x | y; }); break;
    case Op::VXORPS_RR: vecLanes2<uint32_t>(ctx.cpu, instr, [](uint32_t x, uint32_t y) { return x ^ y; }); break;
    case Op::VXORPS_ZERO_RR: {   // the whole register: the write zeroes every byte above it as well
        ctx.cpu.vec[hwIndex(instr.rd)] = {};
        break;
    }
    case Op::VMAXPD_RR: vecLanes2<double>(ctx.cpu, instr, [](double x, double y) { return x > y ? x : y; }); break;
    case Op::VMINPD_RR: vecLanes2<double>(ctx.cpu, instr, [](double x, double y) { return x < y ? x : y; }); break;
    case Op::VMAXPS_RR: vecLanes2<float>(ctx.cpu, instr, [](float x, float y) { return x > y ? x : y; }); break;
    case Op::VMINPS_RR: vecLanes2<float>(ctx.cpu, instr, [](float x, float y) { return x < y ? x : y; }); break;

    // ---- Sum of Absolute Differences of packed bytes -----
    // PSADBW xmm : 16 bytes split into two 8-byte halves ; each half emits
    //              one u16 sum-of-abs-diffs at word offset 0 / 4 (bytes
    //              0-1 and 8-9 of the XMM). Other bytes of the result are
    //              zero. Used with rs2 = 0 to horizontally sum bytes into
    //              two u16 accumulators.
    // VPSADBW ymm : two independent 128-bit halves, same layout in each.
    case Op::PSADBW_RR: {
        // 2-op RMW : rd = SAD(rd, rs1). Bytes are UNSIGNED per PSADBW
        // spec (the union field is int8_t signed, so casts must go
        // through uint8_t before the subtract to avoid signed
        // sign-extension flipping 0xFF -> -1 and giving |{-1} - 0| = 1
        // per byte instead of 255).
        VReg src2 = instr.rs2 != NO_REG ? instr.rs2 : instr.rd;
        VReg src1 = instr.rs1;
        uint16_t sum_lo = 0, sum_hi = 0;
        for (int i = 0; i < 8; i++) {
            int a_lo = static_cast<uint8_t>(ctx.cpu.vec[hwIndex(src2)].i8[i]);
            int b_lo = static_cast<uint8_t>(ctx.cpu.vec[hwIndex(src1)].i8[i]);
            int a_hi = static_cast<uint8_t>(ctx.cpu.vec[hwIndex(src2)].i8[i + 8]);
            int b_hi = static_cast<uint8_t>(ctx.cpu.vec[hwIndex(src1)].i8[i + 8]);
            int d_lo = a_lo - b_lo;
            int d_hi = a_hi - b_hi;
            sum_lo += static_cast<uint16_t>(d_lo < 0 ? -d_lo : d_lo);
            sum_hi += static_cast<uint16_t>(d_hi < 0 ? -d_hi : d_hi);
        }
        for (int i = 0; i < 8; i++) ctx.cpu.vec[hwIndex(instr.rd)].i16[i] = 0;
        ctx.cpu.vec[hwIndex(instr.rd)].i16[0] = static_cast<int16_t>(sum_lo);
        ctx.cpu.vec[hwIndex(instr.rd)].i16[4] = static_cast<int16_t>(sum_hi);
        break;
    }
    case Op::VPSADBW_RR: {   // each 8-byte group's unsigned sum of differences, in its qword
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)], b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const int groups = static_cast<int>(encodedVecBytes(instr) / 8);
        VectorReg r{};
        for (int g = 0; g < groups; g++) {
            int sum = 0;
            for (int i = 0; i < 8; i++) {
                const int d = static_cast<uint8_t>(a.i8[g * 8 + i]) - static_cast<uint8_t>(b.i8[g * 8 + i]);
                sum += d < 0 ? -d : d;
            }
            r.i64[g] = sum;
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }

    // ---- Packed move families (SSE + AVX, aligned & unaligned, FP + int) ---
    // All are bit-copies at the operand width. Non-VEX SSE ops touch only
    // the low 128 bits ; VEX AVX ops touch 256 bits (matching VMOVUPS
    // behaviour above -- interpreter doesn't distinguish xmm vs ymm at
    // this layer, and VEX.L=0 hardware would zero the top 128 anyway).
    case Op::MOVUPS_RR: case Op::MOVUPD_RR: case Op::MOVDQA_RR: case Op::MOVDQU_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].i64[0] = ctx.cpu.vec[hwIndex(instr.rs1)].i64[0];
        ctx.cpu.vec[hwIndex(instr.rd)].i64[1] = ctx.cpu.vec[hwIndex(instr.rs1)].i64[1];
        break;
    }
    case Op::MOVUPS_RM: case Op::MOVUPD_RM: case Op::MOVDQA_RM: case Op::MOVDQU_RM: {
        loadPacked(&ctx.cpu.vec[hwIndex(instr.rd)], effectiveAddr(ctx.cpu, instr), 16);
        break;
    }
    case Op::MOVUPS_MR: case Op::MOVUPD_MR: case Op::MOVDQA_MR: case Op::MOVDQU_MR: {
        int64_t addr = effectiveAddr(ctx.cpu, instr);
        int64_t* dst = reinterpret_cast<int64_t*>(addr);
        dst[0] = ctx.cpu.vec[hwIndex(instr.rs1)].i64[0];
        dst[1] = ctx.cpu.vec[hwIndex(instr.rs1)].i64[1];
        break;
    }
    case Op::VMOVDQA_RR: case Op::VMOVDQU_RR:   // the bytes above the width zeroed after the switch
        ctx.cpu.vec[hwIndex(instr.rd)] = ctx.cpu.vec[hwIndex(instr.rs1)];
        break;
    case Op::VMOVDQA_RM: case Op::VMOVDQU_RM: case Op::VMOVDQU8_RM: {
        // The width is the encoder's: 16 bytes at VEX.128 (the bytes above then zeroed after
        // the switch), 32, or 64. Reading more than the width could run past the end of a
        // buffer the program owns.
        loadPacked(&ctx.cpu.vec[hwIndex(instr.rd)], effectiveAddr(ctx.cpu, instr), encodedVecBytes(instr));
        break;
    }
    case Op::VMOVDQA_MR: case Op::VMOVDQU_MR: case Op::VMOVDQU8_MR:
        // A 16-byte store writes 16 bytes; more would overwrite the next ones.
        std::memcpy(reinterpret_cast<void*>(effectiveAddr(ctx.cpu, instr)), &ctx.cpu.vec[hwIndex(instr.rs1)],
                    encodedVecBytes(instr));
        break;
    // ---- VPGATHER family ----------------------------------------
    //
    // rd = dst, rs1 = mask (VEX.vvvv), rs2 = base GPR, rs3 = VSIB index
    // XMM/YMM (packed 32-bit signed indices), scale = 1/2/4/8,
    // disp = signed disp32, instr.size = 16 (xmm dst) or 32
    // (ymm dst). For each lane i : if mask[i] MSB is 1, load
    // 4 or 8 bytes from base + idx[i] * scale + disp into dst[i] and
    // clear mask[i]. Otherwise leave dst[i] and mask[i] unchanged.
    // Native gather leaves the mask FULLY zeroed after the whole
    // instruction ; the per-lane clear is equivalent (any lane whose
    // MSB was 1 is now zero ; any lane whose MSB was 0 stays as-is).
    // Intel spec zeroes the ENTIRE mask post-gather even for unmasked
    // lanes ; we match with a full zero after the loop.
    case Op::VGATHERDPS_RM: case Op::VGATHERDPS_K:
    case Op::VPGATHERDD_RM: case Op::VPGATHERDD_K:
        // VPGATHERDD is VGATHERDPS's lanes, as integers: the lane is copied as bytes.
        gatherIndexed(ctx, instr, 4, false);
        break;
    case Op::VGATHERDPD_RM: case Op::VGATHERDPD_K:
        // Index is always half the width (i32s) : only the low `lanes` dwords
        // participate. Data is 8 bytes per lane.
        gatherIndexed(ctx, instr, 8, false);
        break;
    case Op::VGATHERQPD_RM: case Op::VGATHERQPD_K:
        // One qword index a lane, as wide as the destination.
        gatherIndexed(ctx, instr, 8, true);
        break;

    // ---- Broadcast ---------------------------------------
    // Splat a scalar float (32-bit) or double (64-bit) across every lane of the width.
    // Memory-source variants load from [rs1 + disp]; register-source variants read the low lane
    // of the xmm source; a pool constant's bits are in imm (a float's the low 32).
    case Op::VBROADCASTSS_RM: vecFill(ctx.cpu, instr, *reinterpret_cast<float*>(effectiveAddr(ctx.cpu, instr))); break;
    case Op::VBROADCASTSD_RM: vecFill(ctx.cpu, instr, *reinterpret_cast<double*>(effectiveAddr(ctx.cpu, instr))); break;
    case Op::VBROADCASTSD_RC: vecFill(ctx.cpu, instr, instr.imm); break;
    case Op::VBROADCASTSS_RC: vecFill(ctx.cpu, instr, static_cast<uint32_t>(instr.imm)); break;
    case Op::VBROADCASTSS_RR: vecFill(ctx.cpu, instr, ctx.cpu.vec[hwIndex(instr.rs1)].f[0]); break;
    case Op::VBROADCASTSD_RR: vecFill(ctx.cpu, instr, ctx.cpu.vec[hwIndex(instr.rs1)].d[0]); break;
    // A scalar pool constant: the low lane, the rest zero (a VEX scalar load).
    case Op::VMOVSD_RC: {
        VectorReg v{};
        v.i64[0] = instr.imm;
        ctx.cpu.vec[hwIndex(instr.rd)] = v;
        break;
    }
    case Op::VMOVSS_RC: {
        VectorReg v{};
        v.i32[0] = static_cast<int32_t>(static_cast<uint32_t>(instr.imm));
        ctx.cpu.vec[hwIndex(instr.rd)] = v;
        break;
    }
    // VBROADCASTI128: the 16 bytes at memory in every 128-bit lane of the width (a 16-byte LUT
    // splat for per-lane VPSHUFB).
    case Op::VBROADCASTI128_RM: {
        uint8_t lut[16];
        std::memcpy(lut, reinterpret_cast<const void*>(effectiveAddr(ctx.cpu, instr)), sizeof(lut));
        const int n = static_cast<int>(encodedVecBytes(instr));
        VectorReg r{};
        for (int i = 0; i < n; i++) r.i8[i] = static_cast<int8_t>(lut[i & 15]);
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // Extending loads and widening conversions: the width's lanes of the destination type, from
    // as many consecutive source elements at memory or in the source register's low bytes.
    // `D` is the destination lane, `S` the source element (its signedness the extension).
    case Op::VPMOVZXBD_RM: case Op::VPMOVZXBD_X_RM: widenLanes<int32_t, uint8_t>(ctx, instr); break;
    case Op::VPMOVSXBD_RM: case Op::VPMOVSXBD_X_RM: widenLanes<int32_t, int8_t>(ctx, instr); break;
    case Op::VPMOVZXBQ_RM: widenLanes<int64_t, uint8_t>(ctx, instr); break;
    case Op::VPMOVSXBQ_RM: widenLanes<int64_t, int8_t>(ctx, instr); break;
    case Op::VPMOVZXWD_RM: widenLanes<int32_t, uint16_t>(ctx, instr); break;
    case Op::VPMOVSXWD_RM: widenLanes<int32_t, int16_t>(ctx, instr); break;
    case Op::VPMOVZXWQ_RM: widenLanes<int64_t, uint16_t>(ctx, instr); break;
    case Op::VPMOVSXWQ_RM: widenLanes<int64_t, int16_t>(ctx, instr); break;
    case Op::VPMOVZXDQ_RM: case Op::VPMOVZXDQ_RR: widenLanes<int64_t, uint32_t>(ctx, instr); break;
    case Op::VPMOVSXDQ_RM: case Op::VPMOVSXDQ_RR: widenLanes<int64_t, int32_t>(ctx, instr); break;
    case Op::VCVTDQ2PD_RM: case Op::VCVTDQ2PD_RR: widenLanes<double, int32_t>(ctx, instr); break;
    // VCVTPS2PD's size is the encoder's VEX.L, the destination's, as on the hardware: 16
    // widens two floats into an xmm.
    case Op::VCVTPS2PD_RR: widenLanes<double, float>(ctx, instr); break;
    case Op::VCVTPH2PS_RR: case Op::VCVTPH2PS_RM: widenLanesBy<float, uint16_t>(ctx, instr, halfToFloat); break;
    // Dword min / max (signed / unsigned) and abs, lane by lane.
    case Op::VPMAXSD_RR: vecLanes2<int32_t>(ctx.cpu, instr, [](int32_t x, int32_t y) { return x > y ? x : y; }); break;
    case Op::VPMINSD_RR: vecLanes2<int32_t>(ctx.cpu, instr, [](int32_t x, int32_t y) { return x < y ? x : y; }); break;
    case Op::VPMAXUD_RR: vecLanes2<uint32_t>(ctx.cpu, instr, [](uint32_t x, uint32_t y) { return x > y ? x : y; }); break;
    case Op::VPMINUD_RR: vecLanes2<uint32_t>(ctx.cpu, instr, [](uint32_t x, uint32_t y) { return x < y ? x : y; }); break;
    // Their qword forms (EVEX only).
    case Op::VPMAXSQ_RR: vecLanes2<int64_t>(ctx.cpu, instr, [](int64_t x, int64_t y) { return x > y ? x : y; }); break;
    case Op::VPMINSQ_RR: vecLanes2<int64_t>(ctx.cpu, instr, [](int64_t x, int64_t y) { return x < y ? x : y; }); break;
    case Op::VPMAXUQ_RR: vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x > y ? x : y; }); break;
    case Op::VPMINUQ_RR: vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x < y ? x : y; }); break;
    // The two-table permutes: lane i of rd is lane (index[i] mod 2n) of the tables (T0, T1), n
    // lanes each, the bytes above the width zero (an EVEX write). Where index and tables are:
    // vpermt2 (I rs1, T0 rd, T1 rs2), vpermi2 (I rd, T0 rs1, T1 rs2), the pseudo (I rs1, T0 rs2,
    // T1 rs3; its width is `size`, as the lowering's).
    case Op::VPERMT2PD_RR: case Op::VPERMT2PS_RR: case Op::VPERMI2PD_RR: case Op::VPERMI2PS_RR:
    case Op::PERMT2_PD_RRR: case Op::PERMT2_PS_RRR: {
        const Op o = instr.op;
        const size_t lane = o == Op::VPERMT2PD_RR || o == Op::VPERMI2PD_RR || o == Op::PERMT2_PD_RRR ? 8 : 4;
        const bool pseudo = o == Op::PERMT2_PD_RRR || o == Op::PERMT2_PS_RRR;
        const bool i2 = o == Op::VPERMI2PD_RR || o == Op::VPERMI2PS_RR;
        const size_t bytes = pseudo ? instr.size : encodedVecBytes(instr), n = bytes / lane;
        const VReg ri = pseudo || !i2 ? instr.rs1 : instr.rd;
        const VReg r0 = pseudo ? instr.rs2 : i2 ? instr.rs1 : instr.rd;
        const VReg r1 = pseudo ? instr.rs3 : instr.rs2;
        const VectorReg t0 = ctx.cpu.vec[hwIndex(r0)], idx = ctx.cpu.vec[hwIndex(ri)], t1 = ctx.cpu.vec[hwIndex(r1)];
        VectorReg r{};
        const uint8_t* a = reinterpret_cast<const uint8_t*>(&t0);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&t1);
        uint8_t* out = reinterpret_cast<uint8_t*>(&r);
        for (size_t i = 0; i < n; ++i) {
            const size_t j = static_cast<size_t>(lane == 8 ? idx.i64[i] : idx.i32[i]) & (2 * n - 1);
            std::memcpy(out + i * lane, j < n ? a + j * lane : b + (j - n) * lane, lane);
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    case Op::VPABSD_RR:
        vecLanes1<int32_t>(ctx.cpu, instr, [](int32_t x) {
            return x < 0 ? static_cast<int32_t>(0u - static_cast<uint32_t>(x)) : x;
        });
        break;
    case Op::VPMULQ_RR: vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return x * y; }); break;
    // VCVTPD2PS: its size is the SOURCE's width (the encoder's VEX.L), as on the hardware: 16
    // reads an xmm, two doubles; the floats fill the low half of that width, the rest zero.
    case Op::VCVTPD2PS_RR: convertLanes<float, double>(ctx, instr, [](double x) { return static_cast<float>(x); }); break;
    // VCVTPS2PH: the same, to a register or to memory, where only the halves are written.
    case Op::VCVTPS2PH_RRI: case Op::VCVTPS2PH_MRI: {
        const uint8_t rounding = static_cast<uint8_t>(instr.imm);
        const VectorReg r =
            convertedLanes<uint16_t, float>(ctx, instr, [rounding](float x) { return floatToHalf(x, rounding); });
        if (instr.op == Op::VCVTPS2PH_RRI) ctx.cpu.vec[hwIndex(instr.rd)] = r;
        else std::memcpy(reinterpret_cast<void*>(effectiveAddr(ctx.cpu, instr)), &r, encodedVecBytes(instr) / 2);
        break;
    }

    // ---- FMA3 fused multiply-add --------------------------
    // 213 : rd = rd * rs1 + rs2  (dst is multiplicand ; 3rd op is addend)
    // 231 : rd = rs1 * rs2 + rd  (dst is addend ; 2nd/3rd form the product)
    // Both are RMW -- rd is read as one input BEFORE the multiply-add
    // completes, then written with the result. FUSED: one rounding, as the
    // hardware does (std::fma) -- `a * b + c` in C++ rounds twice under
    // MSVC /fp:precise and would disagree with the JIT in the last bit
    // (1+2^-30, 1-2^-30, -1 gives 0 against -2^-60).
    case Op::VFMADD213PS_RR: vecLanesRmw<float>(ctx.cpu, instr, [](float d, float a, float b) { return std::fmaf(d, a, b); }); break;
    case Op::VFMADD213PD_RR: vecLanesRmw<double>(ctx.cpu, instr, [](double d, double a, double b) { return std::fma(d, a, b); }); break;
    case Op::VFMADD231PS_RR: vecLanesRmw<float>(ctx.cpu, instr, [](float d, float a, float b) { return std::fmaf(a, b, d); }); break;
    case Op::VFMADD231PD_RR: vecLanesRmw<double>(ctx.cpu, instr, [](double d, double a, double b) { return std::fma(a, b, d); }); break;

    // The byte dot product, added to rd's dwords.
    case Op::VPDPBUSD_RR: vecLanesRmw<uint32_t>(ctx.cpu, instr, dotBytesU8I8); break;
    case Op::VPDPBUSD_RM_MEM: {
        VectorReg m{};
        loadPacked(&m, effectiveAddr(ctx.cpu, instr), encodedVecBytes(instr));
        vecLanesRmwWith<uint32_t>(ctx.cpu, instr, m, dotBytesU8I8);
        break;
    }
    // The neighbours' dot products.
    case Op::VPMADDUBSW_RR: vecLanes2<uint16_t>(ctx.cpu, instr, dotPairU8I8); break;
    case Op::VPMADDWD_RR: vecLanes2<uint32_t>(ctx.cpu, instr, dotPairI16); break;
    case Op::VPMADDUBSW_RM_MEM: case Op::VPMADDWD_RM_MEM: {
        VectorReg m{};
        loadPacked(&m, effectiveAddr(ctx.cpu, instr), encodedVecBytes(instr));
        if (instr.op == Op::VPMADDUBSW_RM_MEM) vecLanes2With<uint16_t>(ctx.cpu, instr, m, dotPairU8I8);
        else vecLanes2With<uint32_t>(ctx.cpu, instr, m, dotPairI16);
        break;
    }
    // The saturating packs.
    case Op::VPACKSSWB_RR: vecPack<int16_t, int8_t>(ctx.cpu, instr, ctx.cpu.vec[hwIndex(instr.rs2)]); break;
    case Op::VPACKSSDW_RR: vecPack<int32_t, int16_t>(ctx.cpu, instr, ctx.cpu.vec[hwIndex(instr.rs2)]); break;
    case Op::VPACKUSWB_RR: vecPack<int16_t, uint8_t>(ctx.cpu, instr, ctx.cpu.vec[hwIndex(instr.rs2)]); break;
    case Op::VPACKUSDW_RR: vecPack<int32_t, uint16_t>(ctx.cpu, instr, ctx.cpu.vec[hwIndex(instr.rs2)]); break;
    case Op::VPACKSSWB_RM_MEM: case Op::VPACKSSDW_RM_MEM:
    case Op::VPACKUSWB_RM_MEM: case Op::VPACKUSDW_RM_MEM: {
        VectorReg m{};
        loadPacked(&m, effectiveAddr(ctx.cpu, instr), encodedVecBytes(instr));
        if (instr.op == Op::VPACKSSWB_RM_MEM) vecPack<int16_t, int8_t>(ctx.cpu, instr, m);
        else if (instr.op == Op::VPACKSSDW_RM_MEM) vecPack<int32_t, int16_t>(ctx.cpu, instr, m);
        else if (instr.op == Op::VPACKUSWB_RM_MEM) vecPack<int16_t, uint8_t>(ctx.cpu, instr, m);
        else vecPack<int32_t, uint16_t>(ctx.cpu, instr, m);
        break;
    }

    // Packed FMSUB and the packed pseudos (rd = rs2 * rs3 +/- rs1 per lane), over the
    // instruction's width, the bytes above it zero.
    case Op::VFMSUB213PD_RR: case Op::VFMSUB231PD_RR: case Op::VFNMADD231PD_RR: case Op::VFNMADD213PD_RR:
    case Op::FMA_PD_RRR: case Op::FMS_PD_RRR: case Op::FNMA_PD_RRR: {
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 8);
        auto& v = ctx.cpu.vec;
        VectorReg r{};
        for (int i = 0; i < lanes; i++) {
            switch (instr.op) {
                case Op::VFMSUB213PD_RR: r.d[i] = std::fma(v[hwIndex(instr.rd)].d[i], v[hwIndex(instr.rs1)].d[i], fmaNeg(v[hwIndex(instr.rs2)].d[i])); break;
                case Op::VFMSUB231PD_RR: r.d[i] = std::fma(v[hwIndex(instr.rs1)].d[i], v[hwIndex(instr.rs2)].d[i], fmaNeg(v[hwIndex(instr.rd)].d[i])); break;
                case Op::VFNMADD231PD_RR: r.d[i] = std::fma(fmaNeg(v[hwIndex(instr.rs1)].d[i]), v[hwIndex(instr.rs2)].d[i], v[hwIndex(instr.rd)].d[i]); break;
                case Op::VFNMADD213PD_RR: r.d[i] = std::fma(fmaNeg(v[hwIndex(instr.rd)].d[i]), v[hwIndex(instr.rs1)].d[i], v[hwIndex(instr.rs2)].d[i]); break;
                case Op::FMA_PD_RRR:     r.d[i] = std::fma(v[hwIndex(instr.rs2)].d[i], v[hwIndex(instr.rs3)].d[i], v[hwIndex(instr.rs1)].d[i]); break;
                case Op::FMS_PD_RRR:     r.d[i] = std::fma(v[hwIndex(instr.rs2)].d[i], v[hwIndex(instr.rs3)].d[i], fmaNeg(v[hwIndex(instr.rs1)].d[i])); break;
                case Op::FNMA_PD_RRR:    r.d[i] = std::fma(fmaNeg(v[hwIndex(instr.rs2)].d[i]), v[hwIndex(instr.rs3)].d[i], v[hwIndex(instr.rs1)].d[i]); break;
                default: throw std::logic_error("packed FMA (double): " + renderInstr(instr));
            }
        }
        v[hwIndex(instr.rd)] = r;
        break;
    }
    // A packed op on a pool vector (readsVectorPoolConst) and the packed FMA pseudos with a
    // pool constant: the 64 bits in imm in every qword lane, FP ops over the doubles and
    // integer ones over the qwords, over the instruction's width.
    case Op::VADDPD_RC: case Op::VSUBPD_RC: case Op::VMULPD_RC:
    case Op::VPAND_RC: case Op::VPOR_RC: case Op::VPXOR_RC: case Op::VPADDQ_RC: case Op::VPSUBQ_RC:
    case Op::VADDPS_RC: case Op::VSUBPS_RC: case Op::VMULPS_RC:
    case Op::VPADDD_RC: case Op::VPSUBD_RC: case Op::VPCMPGTD_RC: {
        VectorReg c{};
        for (int64_t& q : c.i64) q = instr.imm;
        ctx.cpu.vec[hwIndex(instr.rd)] = packedBinaryLanes(instr, ctx.cpu.vec[hwIndex(instr.rs1)], c);
        break;
    }
    // Dword i's sign bit flipped where imm bit i is set, over the width; zeroes above it.
    case Op::VXORPS_SIGNS_RC: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        VectorReg r{};
        for (size_t i = 0; i < encodedVecBytes(instr) / 4; ++i) {
            const uint32_t sign = static_cast<uint32_t>(instr.imm >> i & 1) << 31;
            r.i32[i] = static_cast<int32_t>(static_cast<uint32_t>(a.i32[i]) ^ sign);
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    case Op::VADDPD_RM_MEM: case Op::VSUBPD_RM_MEM: case Op::VMULPD_RM_MEM: case Op::VADDPS_RM_MEM:
    case Op::VSUBPS_RM_MEM: case Op::VMULPS_RM_MEM:
    case Op::VPAND_RM_MEM: case Op::VPXOR_RM_MEM: case Op::VPADDQ_RM_MEM: case Op::VPSUBQ_RM_MEM:
    case Op::VPCMPGTQ_RM_MEM: {
        VectorReg m{};
        loadPacked(&m, effectiveAddr(ctx.cpu, instr), encodedVecBytes(instr));
        ctx.cpu.vec[hwIndex(instr.rd)] = packedBinaryLanes(instr, ctx.cpu.vec[hwIndex(instr.rs1)], m);
        break;
    }
    // ZF: no bit set in both; CF: no bit of rs2 outside rs1, over the width. The other flags clear.
    case Op::VPTEST_RR: {
        const VectorReg& a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const VectorReg& b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const int q = static_cast<int>(encodedVecBytes(instr) / 8);
        uint64_t both = 0, outside = 0;
        for (int i = 0; i < q; i++) {
            both |= static_cast<uint64_t>(a.i64[i]) & static_cast<uint64_t>(b.i64[i]);
            outside |= ~static_cast<uint64_t>(a.i64[i]) & static_cast<uint64_t>(b.i64[i]);
        }
        ctx.cpu.flags.clear();
        ctx.cpu.flags.ZF = both == 0;
        ctx.cpu.flags.CF = outside == 0;
        break;
    }
    case Op::FMA_PD_RCA: case Op::FMA_PD_RCM: case Op::VFMADD213PD_RC: case Op::VFMADD231PD_RC: {
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 8);
        double c;
        std::memcpy(&c, &instr.imm, sizeof(double));
        auto& v = ctx.cpu.vec;
        VectorReg r{};
        for (int i = 0; i < lanes; i++) {
            switch (instr.op) {
                case Op::FMA_PD_RCA:     r.d[i] = std::fma(v[hwIndex(instr.rs2)].d[i], v[hwIndex(instr.rs3)].d[i], c); break;
                case Op::FMA_PD_RCM:     r.d[i] = std::fma(v[hwIndex(instr.rs2)].d[i], c, v[hwIndex(instr.rs1)].d[i]); break;
                case Op::VFMADD213PD_RC: r.d[i] = std::fma(v[hwIndex(instr.rd)].d[i], v[hwIndex(instr.rs1)].d[i], c); break;
                case Op::VFMADD231PD_RC: r.d[i] = std::fma(v[hwIndex(instr.rs1)].d[i], c, v[hwIndex(instr.rd)].d[i]); break;
                default: throw std::logic_error("packed pool-constant op: " + renderInstr(instr));
            }
        }
        v[hwIndex(instr.rd)] = r;
        break;
    }
    // The float siblings: the constant is imm's low 32 bits (doubled into each qword of the entry).
    case Op::FMA_PS_RCA: case Op::FMA_PS_RCM: case Op::VFMADD213PS_RC: case Op::VFMADD231PS_RC: {
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 4);
        const uint32_t cb = static_cast<uint32_t>(instr.imm);
        float c;
        std::memcpy(&c, &cb, sizeof(float));
        auto& v = ctx.cpu.vec;
        VectorReg r{};
        for (int i = 0; i < lanes; i++) {
            switch (instr.op) {
                case Op::FMA_PS_RCA:     r.f[i] = std::fma(v[hwIndex(instr.rs2)].f[i], v[hwIndex(instr.rs3)].f[i], c); break;
                case Op::FMA_PS_RCM:     r.f[i] = std::fma(v[hwIndex(instr.rs2)].f[i], c, v[hwIndex(instr.rs1)].f[i]); break;
                case Op::VFMADD213PS_RC: r.f[i] = std::fma(v[hwIndex(instr.rd)].f[i], v[hwIndex(instr.rs1)].f[i], c); break;
                case Op::VFMADD231PS_RC: r.f[i] = std::fma(v[hwIndex(instr.rs1)].f[i], c, v[hwIndex(instr.rd)].f[i]); break;
                default: throw std::logic_error("packed pool-constant op: " + renderInstr(instr));
            }
        }
        v[hwIndex(instr.rd)] = r;
        break;
    }
    case Op::VFMSUB213PS_RR: case Op::VFMSUB231PS_RR: case Op::VFNMADD231PS_RR: case Op::VFNMADD213PS_RR:
    case Op::FMA_PS_RRR: case Op::FMS_PS_RRR: case Op::FNMA_PS_RRR: {
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 4);
        auto& v = ctx.cpu.vec;
        VectorReg r{};
        for (int i = 0; i < lanes; i++) {
            switch (instr.op) {
                case Op::VFMSUB213PS_RR: r.f[i] = std::fmaf(v[hwIndex(instr.rd)].f[i], v[hwIndex(instr.rs1)].f[i], fmaNeg(v[hwIndex(instr.rs2)].f[i])); break;
                case Op::VFMSUB231PS_RR: r.f[i] = std::fmaf(v[hwIndex(instr.rs1)].f[i], v[hwIndex(instr.rs2)].f[i], fmaNeg(v[hwIndex(instr.rd)].f[i])); break;
                case Op::VFNMADD231PS_RR: r.f[i] = std::fmaf(fmaNeg(v[hwIndex(instr.rs1)].f[i]), v[hwIndex(instr.rs2)].f[i], v[hwIndex(instr.rd)].f[i]); break;
                case Op::VFNMADD213PS_RR: r.f[i] = std::fmaf(fmaNeg(v[hwIndex(instr.rd)].f[i]), v[hwIndex(instr.rs1)].f[i], v[hwIndex(instr.rs2)].f[i]); break;
                case Op::FMA_PS_RRR:     r.f[i] = std::fmaf(v[hwIndex(instr.rs2)].f[i], v[hwIndex(instr.rs3)].f[i], v[hwIndex(instr.rs1)].f[i]); break;
                case Op::FMS_PS_RRR:     r.f[i] = std::fmaf(v[hwIndex(instr.rs2)].f[i], v[hwIndex(instr.rs3)].f[i], fmaNeg(v[hwIndex(instr.rs1)].f[i])); break;
                case Op::FNMA_PS_RRR:    r.f[i] = std::fmaf(fmaNeg(v[hwIndex(instr.rs2)].f[i]), v[hwIndex(instr.rs3)].f[i], v[hwIndex(instr.rs1)].f[i]); break;
                default: throw std::logic_error("packed FMA (float): " + renderInstr(instr));
            }
        }
        v[hwIndex(instr.rd)] = r;
        break;
    }

    // Packed FMA with a memory operand (src2 from [rs2 + rs3*scale + disp], the width's bytes).
    case Op::VFMADD213PD_RM_MEM: case Op::VFMADD231PD_RM_MEM: case Op::VFMADD132PD_RM_MEM:
    case Op::VFMSUB213PD_RM_MEM: case Op::VFMSUB231PD_RM_MEM: case Op::VFNMADD231PD_RM_MEM:
    case Op::VFNMADD213PD_RM_MEM: {
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 8);
        VectorReg m{};
        loadPacked(&m, effectiveAddr(ctx.cpu, instr), encodedVecBytes(instr));
        const VectorReg s = ctx.cpu.vec[hwIndex(instr.rs1)];
        VectorReg r = ctx.cpu.vec[hwIndex(instr.rd)];
        for (int i = lanes; i < 8; i++) r.d[i] = 0.0;
        for (int i = 0; i < lanes; i++) {
            double& d = r.d[i];
            switch (instr.op) {
                case Op::VFMADD213PD_RM_MEM: d = std::fma(d, s.d[i], m.d[i]); break;
                case Op::VFMADD231PD_RM_MEM: d = std::fma(s.d[i], m.d[i], d); break;
                case Op::VFMADD132PD_RM_MEM: d = std::fma(d, m.d[i], s.d[i]); break;
                case Op::VFMSUB213PD_RM_MEM: d = std::fma(d, s.d[i], fmaNeg(m.d[i])); break;
                case Op::VFMSUB231PD_RM_MEM: d = std::fma(s.d[i], m.d[i], fmaNeg(d)); break;
                case Op::VFNMADD231PD_RM_MEM: d = std::fma(fmaNeg(s.d[i]), m.d[i], d); break;
                case Op::VFNMADD213PD_RM_MEM: d = std::fma(fmaNeg(d), s.d[i], m.d[i]); break;
                default: throw std::logic_error("packed memory FMA (double): " + renderInstr(instr));
            }
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    case Op::VFMADD213PS_RM_MEM: case Op::VFMADD231PS_RM_MEM:
    case Op::VFMSUB213PS_RM_MEM: case Op::VFMSUB231PS_RM_MEM: case Op::VFNMADD231PS_RM_MEM:
    case Op::VFNMADD213PS_RM_MEM: {
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 4);
        VectorReg mv{};
        loadPacked(&mv, effectiveAddr(ctx.cpu, instr), encodedVecBytes(instr));
        const float* m = mv.f;
        const VectorReg sv = ctx.cpu.vec[hwIndex(instr.rs1)];
        VectorReg r = ctx.cpu.vec[hwIndex(instr.rd)];
        for (int i = lanes; i < 16; i++) r.f[i] = 0.0f;
        for (int i = 0; i < lanes; i++) {
            float& d = r.f[i];
            const float s = sv.f[i];
            switch (instr.op) {
                case Op::VFMADD213PS_RM_MEM: d = std::fmaf(d, s, m[i]); break;
                case Op::VFMADD231PS_RM_MEM: d = std::fmaf(s, m[i], d); break;
                case Op::VFMSUB213PS_RM_MEM: d = std::fmaf(d, s, fmaNeg(m[i])); break;
                case Op::VFMSUB231PS_RM_MEM: d = std::fmaf(s, m[i], fmaNeg(d)); break;
                case Op::VFNMADD231PS_RM_MEM: d = std::fmaf(fmaNeg(s), m[i], d); break;
                case Op::VFNMADD213PS_RM_MEM: d = std::fmaf(fmaNeg(d), s, m[i]); break;
                default: throw std::logic_error("packed memory FMA (float): " + renderInstr(instr));
            }
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }

    // ---- Scalar FMA --------------------------------------
    // Only the low lane fuses ; upper lanes pass through untouched
    // (VEX.LIG semantic). Contrast with the packed forms above which
    // fuse over all 4/8 lanes.
    case Op::VFMADD213SS_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = std::fmaf(ctx.cpu.vec[hwIndex(instr.rd)].f[0],
            ctx.cpu.vec[hwIndex(instr.rs1)].f[0], ctx.cpu.vec[hwIndex(instr.rs2)].f[0]);
        break;
    }
    case Op::VFMADD213SD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::fma(ctx.cpu.vec[hwIndex(instr.rd)].d[0],
            ctx.cpu.vec[hwIndex(instr.rs1)].d[0], ctx.cpu.vec[hwIndex(instr.rs2)].d[0]);
        break;
    }
    case Op::VFMADD231SS_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = std::fmaf(ctx.cpu.vec[hwIndex(instr.rs1)].f[0],
            ctx.cpu.vec[hwIndex(instr.rs2)].f[0], ctx.cpu.vec[hwIndex(instr.rd)].f[0]);
        break;
    }
    case Op::VFMADD231SD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::fma(ctx.cpu.vec[hwIndex(instr.rs1)].d[0],
            ctx.cpu.vec[hwIndex(instr.rs2)].d[0], ctx.cpu.vec[hwIndex(instr.rd)].d[0]);
        break;
    }

    // ---- Scalar FMA memory operand --------------
    // Same digit-permutation as the _RR forms above ; src2 loaded from
    // [rs2 + rs3*scale + disp] instead of from rs2's XMM slot. Only
    // the low lane fuses (VEX.LIG semantic).
    case Op::VFMSUB213SD_RM_MEM: case Op::VFMSUB231SD_RM_MEM: {
        const double mem = *reinterpret_cast<double*>(
            static_cast<uintptr_t>(effectiveAddr(ctx.cpu, instr)));
        double& d = ctx.cpu.vec[hwIndex(instr.rd)].d[0];
        const double s = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        d = instr.op == Op::VFMSUB213SD_RM_MEM ? std::fma(d, s, fmaNeg(mem)) : std::fma(s, mem, fmaNeg(d));
        break;
    }
    case Op::VFMSUB213SS_RM_MEM: case Op::VFMSUB231SS_RM_MEM: {
        const float mem = *reinterpret_cast<float*>(
            static_cast<uintptr_t>(effectiveAddr(ctx.cpu, instr)));
        float& d = ctx.cpu.vec[hwIndex(instr.rd)].f[0];
        const float s = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        d = instr.op == Op::VFMSUB213SS_RM_MEM ? std::fmaf(d, s, fmaNeg(mem)) : std::fmaf(s, mem, fmaNeg(d));
        break;
    }
    case Op::VFMADD213SS_RM_MEM: {
        uintptr_t addr = static_cast<uintptr_t>(
            effectiveAddr(ctx.cpu, instr));
        float mem = *reinterpret_cast<float*>(addr);
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = std::fmaf(ctx.cpu.vec[hwIndex(instr.rd)].f[0],
            ctx.cpu.vec[hwIndex(instr.rs1)].f[0], mem);
        break;
    }
    case Op::VFMADD213SD_RM_MEM: {
        uintptr_t addr = static_cast<uintptr_t>(
            effectiveAddr(ctx.cpu, instr));
        double mem = *reinterpret_cast<double*>(addr);
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::fma(ctx.cpu.vec[hwIndex(instr.rd)].d[0],
            ctx.cpu.vec[hwIndex(instr.rs1)].d[0], mem);
        break;
    }
    case Op::VFMADD132SD_RM_MEM: {
        const double mem = *reinterpret_cast<double*>(static_cast<uintptr_t>(effectiveAddr(ctx.cpu, instr)));
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::fma(ctx.cpu.vec[hwIndex(instr.rd)].d[0], mem,
            ctx.cpu.vec[hwIndex(instr.rs1)].d[0]);
        break;
    }
    case Op::VFMADD231SS_RM_MEM: {
        uintptr_t addr = static_cast<uintptr_t>(
            effectiveAddr(ctx.cpu, instr));
        float mem = *reinterpret_cast<float*>(addr);
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = std::fmaf(ctx.cpu.vec[hwIndex(instr.rs1)].f[0], mem,
            ctx.cpu.vec[hwIndex(instr.rd)].f[0]);
        break;
    }
    case Op::VFMADD231SD_RM_MEM: {
        uintptr_t addr = static_cast<uintptr_t>(
            effectiveAddr(ctx.cpu, instr));
        double mem = *reinterpret_cast<double*>(addr);
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::fma(ctx.cpu.vec[hwIndex(instr.rs1)].d[0], mem,
            ctx.cpu.vec[hwIndex(instr.rd)].d[0]);
        break;
    }

    // ---- Scalar FMSUB ------------------------------------
    // Same digit-permutation convention as FMA but the polynomial
    // combine is `- rs2` (or `- rd` for the 231 form) rather than
    // `+`. Upper lanes pass through per VEX.LIG.
    case Op::VFMSUB213SS_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = std::fmaf(ctx.cpu.vec[hwIndex(instr.rd)].f[0],
            ctx.cpu.vec[hwIndex(instr.rs1)].f[0], fmaNeg(ctx.cpu.vec[hwIndex(instr.rs2)].f[0]));
        break;
    }
    case Op::VFMSUB213SD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::fma(ctx.cpu.vec[hwIndex(instr.rd)].d[0],
            ctx.cpu.vec[hwIndex(instr.rs1)].d[0], fmaNeg(ctx.cpu.vec[hwIndex(instr.rs2)].d[0]));
        break;
    }
    case Op::VFMSUB231SS_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = std::fmaf(ctx.cpu.vec[hwIndex(instr.rs1)].f[0],
            ctx.cpu.vec[hwIndex(instr.rs2)].f[0], fmaNeg(ctx.cpu.vec[hwIndex(instr.rd)].f[0]));
        break;
    }
    case Op::VFMSUB231SD_RR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::fma(ctx.cpu.vec[hwIndex(instr.rs1)].d[0],
            ctx.cpu.vec[hwIndex(instr.rs2)].d[0], fmaNeg(ctx.cpu.vec[hwIndex(instr.rd)].d[0]));
        break;
    }

    // ---- The fused multiply-add pseudos (Ssa::FpContract) -----------------
    // Three-address: rd = rs2 * rs3 +/- rs1, one rounding. The JIT lowers them to
    // the 231 / 213 forms above; the interpreter runs the three-address meaning, as
    // it does ADDSD_RR's. Scalar: only the low lane, upper lanes of rd untouched.
    case Op::FMA_SD_RRR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::fma(ctx.cpu.vec[hwIndex(instr.rs2)].d[0],
            ctx.cpu.vec[hwIndex(instr.rs3)].d[0], ctx.cpu.vec[hwIndex(instr.rs1)].d[0]);
        break;
    }
    case Op::FMA_SS_RRR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = std::fmaf(ctx.cpu.vec[hwIndex(instr.rs2)].f[0],
            ctx.cpu.vec[hwIndex(instr.rs3)].f[0], ctx.cpu.vec[hwIndex(instr.rs1)].f[0]);
        break;
    }
    case Op::FMS_SD_RRR: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::fma(ctx.cpu.vec[hwIndex(instr.rs2)].d[0],
            ctx.cpu.vec[hwIndex(instr.rs3)].d[0], fmaNeg(ctx.cpu.vec[hwIndex(instr.rs1)].d[0]));
        break;
    }
    case Op::FMS_SS_RRR: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = std::fmaf(ctx.cpu.vec[hwIndex(instr.rs2)].f[0],
            ctx.cpu.vec[hwIndex(instr.rs3)].f[0], fmaNeg(ctx.cpu.vec[hwIndex(instr.rs1)].f[0]));
        break;
    }
    // Fused negated multiply-add, scalar: the pseudos (rd = -(rs2 * rs3) + rs1) and the VFNMADD
    // forms they lower to, register and memory (src2 from [rs2 + rs3*scale + disp]). The low
    // lane only.
    case Op::FNMA_SD_RRR: case Op::VFNMADD213SD_RR: case Op::VFNMADD231SD_RR:
    case Op::VFNMADD213SD_RM_MEM: case Op::VFNMADD231SD_RM_MEM: {
        auto x = [&](VReg r) { return ctx.cpu.vec[hwIndex(r)].d[0]; };
        double& d = ctx.cpu.vec[hwIndex(instr.rd)].d[0];
        switch (instr.op) {
            case Op::FNMA_SD_RRR:     d = std::fma(fmaNeg(x(instr.rs2)), x(instr.rs3), x(instr.rs1)); break;
            case Op::VFNMADD213SD_RR: d = std::fma(fmaNeg(d), x(instr.rs1), x(instr.rs2)); break;
            case Op::VFNMADD231SD_RR: d = std::fma(fmaNeg(x(instr.rs1)), x(instr.rs2), d); break;
            case Op::VFNMADD213SD_RM_MEM:
            case Op::VFNMADD231SD_RM_MEM: {
                const double mem = *reinterpret_cast<double*>(static_cast<uintptr_t>(effectiveAddr(ctx.cpu, instr)));
                d = instr.op == Op::VFNMADD213SD_RM_MEM ? std::fma(fmaNeg(d), x(instr.rs1), mem)
                                                        : std::fma(fmaNeg(x(instr.rs1)), mem, d);
                break;
            }
            default: throw std::logic_error("FNMA SD: " + renderInstr(instr));
        }
        break;
    }
    case Op::FNMA_SS_RRR: case Op::VFNMADD213SS_RR: case Op::VFNMADD231SS_RR:
    case Op::VFNMADD213SS_RM_MEM: case Op::VFNMADD231SS_RM_MEM: {
        auto x = [&](VReg r) { return ctx.cpu.vec[hwIndex(r)].f[0]; };
        float& d = ctx.cpu.vec[hwIndex(instr.rd)].f[0];
        switch (instr.op) {
            case Op::FNMA_SS_RRR:     d = std::fmaf(fmaNeg(x(instr.rs2)), x(instr.rs3), x(instr.rs1)); break;
            case Op::VFNMADD213SS_RR: d = std::fmaf(fmaNeg(d), x(instr.rs1), x(instr.rs2)); break;
            case Op::VFNMADD231SS_RR: d = std::fmaf(fmaNeg(x(instr.rs1)), x(instr.rs2), d); break;
            case Op::VFNMADD213SS_RM_MEM:
            case Op::VFNMADD231SS_RM_MEM: {
                const float mem = *reinterpret_cast<float*>(static_cast<uintptr_t>(effectiveAddr(ctx.cpu, instr)));
                d = instr.op == Op::VFNMADD213SS_RM_MEM ? std::fmaf(fmaNeg(d), x(instr.rs1), mem)
                                                        : std::fmaf(fmaNeg(x(instr.rs1)), mem, d);
                break;
            }
            default: throw std::logic_error("FNMA SS: " + renderInstr(instr));
        }
        break;
    }
    // ... with a pool constant (its bits in imm; a float's in the low 32): the
    // pseudos, then the VFMADD forms they lower to.
    case Op::FMA_SD_RCA: case Op::FMA_SD_RCM:
    case Op::VFMADD213SD_RC: case Op::VFMADD231SD_RC: {
        double c;
        std::memcpy(&c, &instr.imm, sizeof(double));
        double& d = ctx.cpu.vec[hwIndex(instr.rd)].d[0];
        auto x = [&](VReg r) { return ctx.cpu.vec[hwIndex(r)].d[0]; };   // RCA has no rs1
        switch (instr.op) {
            case Op::FMA_SD_RCA:     d = std::fma(x(instr.rs2), x(instr.rs3), c); break;
            case Op::FMA_SD_RCM:     d = std::fma(x(instr.rs2), c, x(instr.rs1)); break;
            case Op::VFMADD213SD_RC: d = std::fma(d, x(instr.rs1), c); break;
            case Op::VFMADD231SD_RC: d = std::fma(x(instr.rs1), c, d); break;
            default: throw std::logic_error("FMA SD const: unexpected op");
        }
        break;
    }
    case Op::FMA_SS_RCA: case Op::FMA_SS_RCM:
    case Op::VFMADD213SS_RC: case Op::VFMADD231SS_RC: {
        float c;
        const uint32_t bits = static_cast<uint32_t>(instr.imm);
        std::memcpy(&c, &bits, sizeof(float));
        float& d = ctx.cpu.vec[hwIndex(instr.rd)].f[0];
        auto x = [&](VReg r) { return ctx.cpu.vec[hwIndex(r)].f[0]; };   // RCA has no rs1
        switch (instr.op) {
            case Op::FMA_SS_RCA:     d = std::fmaf(x(instr.rs2), x(instr.rs3), c); break;
            case Op::FMA_SS_RCM:     d = std::fmaf(x(instr.rs2), c, x(instr.rs1)); break;
            case Op::VFMADD213SS_RC: d = std::fmaf(d, x(instr.rs1), c); break;
            case Op::VFMADD231SS_RC: d = std::fmaf(x(instr.rs1), c, d); break;
            default: throw std::logic_error("FMA SS const: unexpected op");
        }
        break;
    }

    // ---- AVX square root ----------------------------------
    // Packed forms : lane-wise sqrt over the whole YMM.
    // Scalar forms : dst low = sqrt(rs2 low), dst upper = rs1 upper
    // (per VEX scalar convention -- upper YMM lanes are zeroed by the
    // implicit VEX zero-upper, but we track only the XMM portion the
    // instruction touches).
    case Op::VSQRTPS_RR: vecLanes1<float>(ctx.cpu, instr, [](float x) { return std::sqrt(x); }); break;
    case Op::VSQRTPD_RR: vecLanes1<double>(ctx.cpu, instr, [](double x) { return std::sqrt(x); }); break;
    case Op::VSQRTSS_RR: {
        // Low lane : sqrt(rs2 low). Upper 3 f32 lanes : rs1's upper.
        // Read source values into locals before writing dest, so
        // aliased rd==rs1 / rd==rs2 stay correct.
        float srcLow  = ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        float u1 = ctx.cpu.vec[hwIndex(instr.rs1)].f[1];
        float u2 = ctx.cpu.vec[hwIndex(instr.rs1)].f[2];
        float u3 = ctx.cpu.vec[hwIndex(instr.rs1)].f[3];
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = std::sqrt(srcLow);
        ctx.cpu.vec[hwIndex(instr.rd)].f[1] = u1;
        ctx.cpu.vec[hwIndex(instr.rd)].f[2] = u2;
        ctx.cpu.vec[hwIndex(instr.rd)].f[3] = u3;
        break;
    }
    case Op::VSQRTSD_RR: {
        double srcLow = ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        double u1 = ctx.cpu.vec[hwIndex(instr.rs1)].d[1];
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = std::sqrt(srcLow);
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = u1;
        break;
    }

    // ---- 3-op VEX scalar SSE mul/add/sub/div ---------------------
    // Same shape as VSQRTSS/VSQRTSD : rd is pure-write, low lane is the
    // computed result, upper lanes pass through from rs1 (the VEX.vvvv-
    // carried src1). Read source values into locals before writing dest
    // so aliased rd==rs1 / rd==rs2 stay correct.
    case Op::VMULSS_RRR: {
        float a = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        float b = ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        float u1 = ctx.cpu.vec[hwIndex(instr.rs1)].f[1];
        float u2 = ctx.cpu.vec[hwIndex(instr.rs1)].f[2];
        float u3 = ctx.cpu.vec[hwIndex(instr.rs1)].f[3];
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = a * b;
        ctx.cpu.vec[hwIndex(instr.rd)].f[1] = u1;
        ctx.cpu.vec[hwIndex(instr.rd)].f[2] = u2;
        ctx.cpu.vec[hwIndex(instr.rd)].f[3] = u3;
        break;
    }
    case Op::VMULSD_RRR: {
        double a = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        double b = ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        double u1 = ctx.cpu.vec[hwIndex(instr.rs1)].d[1];
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = a * b;
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = u1;
        break;
    }
    case Op::VADDSS_RRR: {
        float a = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        float b = ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        float u1 = ctx.cpu.vec[hwIndex(instr.rs1)].f[1];
        float u2 = ctx.cpu.vec[hwIndex(instr.rs1)].f[2];
        float u3 = ctx.cpu.vec[hwIndex(instr.rs1)].f[3];
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = a + b;
        ctx.cpu.vec[hwIndex(instr.rd)].f[1] = u1;
        ctx.cpu.vec[hwIndex(instr.rd)].f[2] = u2;
        ctx.cpu.vec[hwIndex(instr.rd)].f[3] = u3;
        break;
    }
    case Op::VADDSD_RRR: {
        double a = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        double b = ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        double u1 = ctx.cpu.vec[hwIndex(instr.rs1)].d[1];
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = a + b;
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = u1;
        break;
    }
    case Op::VSUBSS_RRR: {
        float a = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        float b = ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        float u1 = ctx.cpu.vec[hwIndex(instr.rs1)].f[1];
        float u2 = ctx.cpu.vec[hwIndex(instr.rs1)].f[2];
        float u3 = ctx.cpu.vec[hwIndex(instr.rs1)].f[3];
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = a - b;
        ctx.cpu.vec[hwIndex(instr.rd)].f[1] = u1;
        ctx.cpu.vec[hwIndex(instr.rd)].f[2] = u2;
        ctx.cpu.vec[hwIndex(instr.rd)].f[3] = u3;
        break;
    }
    case Op::VSUBSD_RRR: {
        double a = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        double b = ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        double u1 = ctx.cpu.vec[hwIndex(instr.rs1)].d[1];
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = a - b;
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = u1;
        break;
    }
    // MAXSD's semantics, as its legacy handler: rs2 wins on a NaN and on equal values.
    // The upper lanes come from rs1, read before rd is written (rd may be rs1).
    case Op::VMAXSD_RRR: case Op::VMINSD_RRR: {
        const double a = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        const double b = ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        const double u1 = ctx.cpu.vec[hwIndex(instr.rs1)].d[1];
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = instr.op == Op::VMAXSD_RRR ? (a > b ? a : b) : (a < b ? a : b);
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = u1;
        break;
    }
    case Op::VMAXSS_RRR: case Op::VMINSS_RRR: {
        const float a = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        const float b = ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        const float u1 = ctx.cpu.vec[hwIndex(instr.rs1)].f[1];
        const float u2 = ctx.cpu.vec[hwIndex(instr.rs1)].f[2];
        const float u3 = ctx.cpu.vec[hwIndex(instr.rs1)].f[3];
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = instr.op == Op::VMAXSS_RRR ? (a > b ? a : b) : (a < b ? a : b);
        ctx.cpu.vec[hwIndex(instr.rd)].f[1] = u1;
        ctx.cpu.vec[hwIndex(instr.rd)].f[2] = u2;
        ctx.cpu.vec[hwIndex(instr.rd)].f[3] = u3;
        break;
    }
    case Op::VDIVSS_RRR: {
        float a = ctx.cpu.vec[hwIndex(instr.rs1)].f[0];
        float b = ctx.cpu.vec[hwIndex(instr.rs2)].f[0];
        float u1 = ctx.cpu.vec[hwIndex(instr.rs1)].f[1];
        float u2 = ctx.cpu.vec[hwIndex(instr.rs1)].f[2];
        float u3 = ctx.cpu.vec[hwIndex(instr.rs1)].f[3];
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = a / b;
        ctx.cpu.vec[hwIndex(instr.rd)].f[1] = u1;
        ctx.cpu.vec[hwIndex(instr.rd)].f[2] = u2;
        ctx.cpu.vec[hwIndex(instr.rd)].f[3] = u3;
        break;
    }
    case Op::VDIVSD_RRR: {
        double a = ctx.cpu.vec[hwIndex(instr.rs1)].d[0];
        double b = ctx.cpu.vec[hwIndex(instr.rs2)].d[0];
        double u1 = ctx.cpu.vec[hwIndex(instr.rs1)].d[1];
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = a / b;
        ctx.cpu.vec[hwIndex(instr.rd)].d[1] = u1;
        break;
    }

    // ---- AVX float <-> int32 conversions ------------------
    // Rounding mode : VCVTPS2DQ uses the current MXCSR rounding
    // control (default = banker's / round-to-nearest-even). VCVTTPS2DQ
    // truncates toward zero regardless of MXCSR.
    case Op::VCVTPS2DQ_RR:
        convertLanes<int32_t, float>(ctx, instr, [](float x) { return interpX86ToI32(std::nearbyint(x)); });
        break;
    case Op::VCVTTPS2DQ_RR:
        convertLanes<int32_t, float>(ctx, instr, [](float x) { return interpX86ToI32(std::trunc(x)); });
        break;
    case Op::VCVTDQ2PS_RR: case Op::VCVTDQ2PS_XMM_RR:   // the XMM form's row is VEX.128
        convertLanes<float, int32_t>(ctx, instr, [](int32_t x) { return static_cast<float>(x); });
        break;
    // VCVTTPD2DQ: its size is the SOURCE's width (the encoder's VEX.L), as VCVTPD2PS: 16 reads two
    // doubles, 32 four; the int32s land in the low half of that width, the rest zeroed.
    case Op::VCVTTPD2DQ_RR:
        convertLanes<int32_t, double>(ctx, instr, [](double x) { return interpX86ToI32(std::trunc(x)); });
        break;

    // ---- AVX rounding -------------------------------------
    // imm8 mode selector (VROUNDPS/PD semantics) :
    //   0 = round to nearest even, 1 = floor, 2 = ceil, 3 = truncate.
    //   bit 2 set : use MXCSR RC (interpreter doesn't model MXCSR ; treat
    //               as round-to-nearest).
    //   bits 7:4 are reserved (VRNDSCALE's scale in the EVEX form): refused, as the encoder does.
    case Op::VROUNDPS_RI: {
        const int64_t imm = instr.imm;
        requireDefinedImm(instr);
        vecLanes1<float>(ctx.cpu, instr, [imm](float x) { return sseRound(x, imm); });
        break;
    }
    case Op::VROUNDPD_RI: {
        const int64_t imm = instr.imm;
        requireDefinedImm(instr);
        vecLanes1<double>(ctx.cpu, instr, [imm](double x) { return sseRound(x, imm); });
        break;
    }

    // ---- AVX variable blend -------------------------------
    // Per-lane select : if the mask lane's SIGN BIT is set, take from
    // rs2, else from rs1. Encoding at the machine level passes the
    // mask register in the Is4 byte ; at IR level we route it through
    // rs3 (kMaskInImm4 tells the emitter to synthesize the imm8).
    case Op::VBLENDVPS_RR: blendLanes<int32_t>(ctx.cpu, instr); break;
    case Op::VBLENDVPD_RR: blendLanes<int64_t>(ctx.cpu, instr); break;
    case Op::VPBLENDVB_RR: blendLanes<int8_t>(ctx.cpu, instr); break;

                         //======================================================================
                         // Type Conversions
                         //======================================================================

    case Op::MOVD_XR: {
        // movd xd, rs1  ; xmm[xd] = zero_extend(gpr[rs1][31:0])
        ctx.cpu.vec[hwIndex(instr.rd)].i64[0] = 0;
        ctx.cpu.vec[hwIndex(instr.rd)].i64[1] = 0;
        std::memcpy(&ctx.cpu.vec[hwIndex(instr.rd)].i32[0], &ctx.cpu.gpr[hwIndex(instr.rs1)], 4);
        break;
    }
    case Op::MOVD_RX: case Op::VMOVD_RX: {
        // movd rd, xs1  ; gpr[rd] = zero_extend(xmm[xs1][31:0])
        ctx.cpu.gpr[hwIndex(instr.rd)].set32(ctx.cpu.vec[hwIndex(instr.rs1)].i32[0]);
        break;
    }
    case Op::MOVQ_XR: {
        // movq xd, rs1  ; vec[rd].i64[0] = gpr[rs1] (bit copy)
        std::memcpy(&ctx.cpu.vec[hwIndex(instr.rd)].i64[0], &ctx.cpu.gpr[hwIndex(instr.rs1)], 8);
        break;
    }
    case Op::MOVQ_RX: case Op::VMOVQ_RX: {
        // movq rd, xs1  ; gpr[rd] = vec[rs1].i64[0] (bit copy)
        std::memcpy(&ctx.cpu.gpr[hwIndex(instr.rd)].val, &ctx.cpu.vec[hwIndex(instr.rs1)].i64[0], 8);
        break;
    }
    // kmovq: all 64 bits of an opmask register, from or to a GPR, or between two.
    case Op::KMOVQ_KR: ctx.cpu.k[hwIndex(instr.rd)] = static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val); break;
    case Op::KMOVQ_RK: ctx.cpu.gpr[hwIndex(instr.rd)].val = static_cast<int64_t>(ctx.cpu.k[hwIndex(instr.rs1)]); break;
    case Op::KMOVQ_KK: ctx.cpu.k[hwIndex(instr.rd)] = ctx.cpu.k[hwIndex(instr.rs1)]; break;
    case Op::KMOVQ_KM:
        std::memcpy(&ctx.cpu.k[hwIndex(instr.rd)], reinterpret_cast<const void*>(effectiveAddr(ctx.cpu, instr)), 8);
        break;
    case Op::KMOVQ_MK:
        std::memcpy(reinterpret_cast<void*>(effectiveAddr(ctx.cpu, instr)), &ctx.cpu.k[hwIndex(instr.rs1)], 8);
        break;
    // Mask logic over all 64 bits.
    case Op::KANDQ_KKK: ctx.cpu.k[hwIndex(instr.rd)] = ctx.cpu.k[hwIndex(instr.rs1)] & ctx.cpu.k[hwIndex(instr.rs2)]; break;
    case Op::KANDNQ_KKK: ctx.cpu.k[hwIndex(instr.rd)] = ~ctx.cpu.k[hwIndex(instr.rs1)] & ctx.cpu.k[hwIndex(instr.rs2)]; break;
    case Op::KORQ_KKK: ctx.cpu.k[hwIndex(instr.rd)] = ctx.cpu.k[hwIndex(instr.rs1)] | ctx.cpu.k[hwIndex(instr.rs2)]; break;
    case Op::KXORQ_KKK: ctx.cpu.k[hwIndex(instr.rd)] = ctx.cpu.k[hwIndex(instr.rs1)] ^ ctx.cpu.k[hwIndex(instr.rs2)]; break;
    case Op::KNOTQ_KK: ctx.cpu.k[hwIndex(instr.rd)] = ~ctx.cpu.k[hwIndex(instr.rs1)]; break;
    // A count above 63 clears the mask (the hardware's rule; a C++ shift that far is undefined).
    case Op::KSHIFTRQ_KKI: {
        const uint64_t c = static_cast<uint8_t>(instr.imm);
        ctx.cpu.k[hwIndex(instr.rd)] = c > 63 ? 0 : ctx.cpu.k[hwIndex(instr.rs1)] >> c;
        break;
    }
    case Op::KSHIFTLQ_KKI: {
        const uint64_t c = static_cast<uint8_t>(instr.imm);
        ctx.cpu.k[hwIndex(instr.rd)] = c > 63 ? 0 : ctx.cpu.k[hwIndex(instr.rs1)] << c;
        break;
    }
    // ZF: the OR of the low 8 / 16 bits is zero; CF: it is all ones. The other flags clear.
    case Op::KORTESTB_KK:
    case Op::KORTESTW_KK: {
        const uint64_t width = instr.op == Op::KORTESTB_KK ? 0xFF : 0xFFFF;
        const uint64_t any = (ctx.cpu.k[hwIndex(instr.rs1)] | ctx.cpu.k[hwIndex(instr.rs2)]) & width;
        ctx.cpu.flags.clear();
        ctx.cpu.flags.ZF = any == 0;
        ctx.cpu.flags.CF = any == width;
        break;
    }
    // Compares into k, the second operand a register or (the _KRMI forms) memory at
    // [rs2 + rs3*sc + disp], the instruction's width of bytes.
    case Op::VPCMPQ_KRRI: case Op::VPCMPUQ_KRRI: case Op::VPCMPD_KRRI: case Op::VPCMPUD_KRRI:
    case Op::VPCMPB_KRRI: case Op::VPCMPUB_KRRI: case Op::VCMPPD_KRRI: case Op::VCMPPS_KRRI:
    case Op::VPCMPQ_KRMI: case Op::VPCMPUQ_KRMI: case Op::VPCMPD_KRMI: case Op::VPCMPUD_KRMI:
    case Op::VPCMPB_KRMI: case Op::VPCMPUB_KRMI: case Op::VCMPPD_KRMI: case Op::VCMPPS_KRMI: {
        const VectorReg& a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const uint32_t bytes = encodedVecBytes(instr);
        VectorReg b{};
        if (memBasePos(instr.op) == MemBasePos::Rs2) loadPacked(&b, effectiveAddr(ctx.cpu, instr), bytes);
        else b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const uint8_t imm = static_cast<uint8_t>(instr.imm);
        uint64_t& k = ctx.cpu.k[hwIndex(instr.rd)];
        switch (instr.op) {
            case Op::VPCMPQ_KRRI:  case Op::VPCMPQ_KRMI:  k = intPackedCompareBits<int64_t>(a, b, imm, bytes); break;
            case Op::VPCMPUQ_KRRI: case Op::VPCMPUQ_KRMI: k = intPackedCompareBits<uint64_t>(a, b, imm, bytes); break;
            case Op::VPCMPD_KRRI:  case Op::VPCMPD_KRMI:  k = intPackedCompareBits<int32_t>(a, b, imm, bytes); break;
            case Op::VPCMPUD_KRRI: case Op::VPCMPUD_KRMI: k = intPackedCompareBits<uint32_t>(a, b, imm, bytes); break;
            case Op::VPCMPB_KRRI:  case Op::VPCMPB_KRMI:  k = intPackedCompareBits<int8_t>(a, b, imm, bytes); break;
            case Op::VPCMPUB_KRRI: case Op::VPCMPUB_KRMI: k = intPackedCompareBits<uint8_t>(a, b, imm, bytes); break;
            case Op::VCMPPD_KRRI:  case Op::VCMPPD_KRMI:  k = avxPackedCompareBits<double>(a, b, imm, bytes); break;
            case Op::VCMPPS_KRRI:  case Op::VCMPPS_KRMI:  k = avxPackedCompareBits<float>(a, b, imm, bytes); break;
            default: throw std::logic_error("interpreter: no compare into k for " + std::string(opToString(instr.op)));
        }
        break;
    }
    // The selects by a k register run masked (executeMasked): unmasked they are `rd = rs2`, and
    // merge masking keeps rs1's lanes where the mask is clear.
    case Op::VBLENDMPD_RR: case Op::VBLENDMPS_RR: case Op::VPBLENDMQ_RR: case Op::VPBLENDMD_RR:
    case Op::VPBLENDMB_RR: {
        VectorReg r{};
        std::memcpy(&r, &ctx.cpu.vec[hwIndex(instr.rs2)], encodedVecBytes(instr));
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // With no mask every lane is selected: a move (executeMasked compresses).
    case Op::VPCOMPRESSD_RR: case Op::VPCOMPRESSQ_RR: {
        VectorReg r{};
        std::memcpy(&r, &ctx.cpu.vec[hwIndex(instr.rs1)], encodedVecBytes(instr));
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vpmovm2q / vpmovm2d: lane i all ones where bit i of the mask is set.
    case Op::VPMOVM2Q_RK: case Op::VPMOVM2D_RK: {
        const uint64_t k = ctx.cpu.k[hwIndex(instr.rs1)];
        const uint32_t lane = instr.op == Op::VPMOVM2Q_RK ? 8 : 4;
        VectorReg r{};
        for (uint32_t i = 0; i < encodedVecBytes(instr) / lane; ++i)
            if ((k >> i) & 1) std::memset(reinterpret_cast<char*>(&r) + i * lane, 0xFF, lane);
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // VEX GPR->XMM: zero-extends through ALL 256 bits (a VEX.128 write), unlike
    // the legacy forms above, which leave bits 128-255 alone.
    case Op::VMOVD_XR: {
        VectorReg v{};
        std::memcpy(&v.i32[0], &ctx.cpu.gpr[hwIndex(instr.rs1)], 4);
        ctx.cpu.vec[hwIndex(instr.rd)] = v;
        break;
    }
    case Op::VMOVQ_XR: {
        VectorReg v{};
        std::memcpy(&v.i64[0], &ctx.cpu.gpr[hwIndex(instr.rs1)], 8);
        ctx.cpu.vec[hwIndex(instr.rd)] = v;
        break;
    }
    // Unsigned byte min / max / saturating subtract, lane by lane over the width.
    case Op::VPMINUB_RR: vecLanes2<uint8_t>(ctx.cpu, instr, [](uint8_t x, uint8_t y) { return x < y ? x : y; }); break;
    case Op::VPMAXUB_RR: vecLanes2<uint8_t>(ctx.cpu, instr, [](uint8_t x, uint8_t y) { return x > y ? x : y; }); break;
    case Op::VPSUBUSB_RR:
        vecLanes2<uint8_t>(ctx.cpu, instr, [](uint8_t x, uint8_t y) { return static_cast<uint8_t>(x > y ? x - y : 0); });
        break;
    // vpmuludq / vpmuldq: each qword the product of the two qwords' low dwords, unsigned
    // or signed, at full 64 bits.
    case Op::VPMULUDQ_RR:
        vecLanes2<uint64_t>(ctx.cpu, instr, [](uint64_t x, uint64_t y) { return (x & 0xFFFFFFFFu) * (y & 0xFFFFFFFFu); });
        break;
    case Op::VPMULDQ_RR:
        vecLanes2<int64_t>(ctx.cpu, instr, [](int64_t x, int64_t y) {
            return static_cast<int64_t>(static_cast<int32_t>(x)) * static_cast<int64_t>(static_cast<int32_t>(y));
        });
        break;
    // vunpcklpd / vunpckhpd: per 128-bit lane, (rs1's low double, rs2's low double), or the high
    // ones.
    case Op::VUNPCKLPD_RR:
    case Op::VUNPCKHPD_RR: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const VectorReg b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const int from = instr.op == Op::VUNPCKHPD_RR ? 1 : 0;
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 16);
        VectorReg r{};
        for (int lane = 0; lane < lanes; ++lane) {
            r.d[2 * lane]     = a.d[2 * lane + from];
            r.d[2 * lane + 1] = b.d[2 * lane + from];
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vpermpd: in each 256-bit half, qword i of the result is qword imm[2i+1:2i] of that half.
    case Op::VPERMPD_RRI: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const uint8_t imm = static_cast<uint8_t>(instr.imm);
        const int q = static_cast<int>(encodedVecBytes(instr) / 8);
        VectorReg r{};
        for (int i = 0; i < q; ++i) r.i64[i] = a.i64[(i & ~3) + ((imm >> (2 * (i & 3))) & 3)];
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vunpcklps / vunpckhps: in each 128-bit lane, floats 0 1 (low) or 2 3 (high) of rs1
    // and rs2 interleaved, rs1's first.
    case Op::VUNPCKLPS_RR:
    case Op::VUNPCKHPS_RR: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const VectorReg b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const int from = instr.op == Op::VUNPCKHPS_RR ? 2 : 0;
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 16);
        VectorReg r{};
        for (int lane = 0; lane < lanes; ++lane)
            for (int k = 0; k < 2; ++k) {
                r.i32[4 * lane + 2 * k]     = a.i32[4 * lane + from + k];
                r.i32[4 * lane + 2 * k + 1] = b.i32[4 * lane + from + k];
            }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vinsertf128: rs1, with the 128-bit lane imm names (among the width's) replaced by rs2's
    // low 128 bits.
    case Op::VINSERTF128_RRRI:
    case Op::VINSERTF32X4_RRRI: {
        VectorReg r = ctx.cpu.vec[hwIndex(instr.rs1)];
        const VectorReg b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const int h = static_cast<int>(instr.imm & (encodedVecBytes(instr) / 16 - 1));
        r.i64[2 * h] = b.i64[0];
        r.i64[2 * h + 1] = b.i64[1];
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vpermd: dword i of rd is the dword of rs2 (or of the width's bytes at the memory operand)
    // that rs1's dword i names (its low bits, as many as index the width), across the register.
    case Op::VPERMD_RR: case Op::VPERMD_RM_MEM: {
        const int n = static_cast<int>(encodedVecBytes(instr) / 4);
        const VectorReg idx = ctx.cpu.vec[hwIndex(instr.rs1)];
        VectorReg src{};
        if (instr.op == Op::VPERMD_RR) src = ctx.cpu.vec[hwIndex(instr.rs2)];
        else loadPacked(&src, effectiveAddr(ctx.cpu, instr), encodedVecBytes(instr));
        VectorReg r{};
        for (int i = 0; i < n; ++i) r.i32[i] = src.i32[idx.i32[i] & (n - 1)];
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vshufps: per 128-bit lane, two floats of rs1 then two of rs2, each picked by
    // a 2-bit field of imm8.
    case Op::VSHUFPS_RRRI: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const VectorReg b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const uint8_t imm = static_cast<uint8_t>(instr.imm);
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 16);
        VectorReg r{};
        for (int lane = 0; lane < lanes; ++lane) {
            const int o = 4 * lane;
            r.f[o + 0] = a.f[o + (imm & 3)];
            r.f[o + 1] = a.f[o + ((imm >> 2) & 3)];
            r.f[o + 2] = b.f[o + ((imm >> 4) & 3)];
            r.f[o + 3] = b.f[o + ((imm >> 6) & 3)];
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vpblendd: dword i of rs2 where imm8 bit i is set, else of rs1 (an xmm reads bits 0-3).
    case Op::VPBLENDD_RRRI: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const VectorReg b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const uint8_t imm = static_cast<uint8_t>(instr.imm);
        const int n = static_cast<int>(encodedVecBytes(instr) / 4);
        VectorReg r{};
        for (int k = 0; k < n; ++k) r.i32[k] = ((imm >> (k & 7)) & 1) ? b.i32[k] : a.i32[k];
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vpalignr: in each 128-bit lane, the 32 bytes rs1:rs2 (rs1 high) shifted right by imm8
    // bytes, the low 16 kept; a shift past both zeroes them (an xmm is lane 0 alone).
    case Op::VPALIGNR_RRRI: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const VectorReg b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const int imm = static_cast<uint8_t>(instr.imm);
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 16);
        VectorReg r{};
        for (int lane = 0; lane < lanes; ++lane) {
            for (int i = 0; i < 16; ++i) {
                const int k = i + imm;
                if (k < 16) r.i8[lane * 16 + i] = b.i8[lane * 16 + k];
                else if (k < 32) r.i8[lane * 16 + i] = a.i8[lane * 16 + k - 16];
            }
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vperm2i128: each 128-bit half of rd is the half imm8's nibble selects (0 rs1 low,
    // 1 rs1 high, 2 rs2 low, 3 rs2 high), or zero when the nibble's bit 3 is set.
    case Op::VPERM2I128_RRRI:
    case Op::VPERM2F128_RRRI: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const VectorReg b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const uint8_t imm = static_cast<uint8_t>(instr.imm);
        VectorReg r{};
        for (int half = 0; half < 2; ++half) {
            const uint8_t sel = static_cast<uint8_t>(imm >> (4 * half)) & 0x0F;
            if (sel & 0x08) continue;
            const VectorReg& src = (sel & 2) ? b : a;
            const int from = (sel & 1) * 2;
            r.i64[half * 2] = src.i64[from];
            r.i64[half * 2 + 1] = src.i64[from + 1];
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vshuff64x2 zd, zs1, zs2, imm8: the low half of rd's 128-bit lanes from rs1, the high half
    // from rs2, each lane the one its imm8 field names -- two bits a lane at zmm, one at ymm.
    case Op::VSHUFF64X2_RRRI: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const VectorReg b = ctx.cpu.vec[hwIndex(instr.rs2)];
        const uint8_t imm = static_cast<uint8_t>(instr.imm);
        const int lanes = static_cast<int>(encodedVecBytes(instr) / 16);
        const int bits = lanes == 4 ? 2 : 1;
        VectorReg r{};
        for (int lane = 0; lane < lanes; ++lane) {
            const VectorReg& src = lane < lanes / 2 ? a : b;
            const int from = (imm >> (bits * lane)) & (lanes - 1);
            r.i64[lane * 2] = src.i64[from * 2];
            r.i64[lane * 2 + 1] = src.i64[from * 2 + 1];
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vcmpsd / vcmpss xd, xs1, xs2, imm8 (avxScalarCompareMask).
    case Op::VCMPSD_RRRI:
        ctx.cpu.vec[hwIndex(instr.rd)] = avxScalarCompareMask<double>(ctx.cpu.vec[hwIndex(instr.rs1)],
                                                             ctx.cpu.vec[hwIndex(instr.rs2)],
                                                             static_cast<uint8_t>(instr.imm));
        break;
    case Op::VCMPSS_RRRI:
        ctx.cpu.vec[hwIndex(instr.rd)] = avxScalarCompareMask<float>(ctx.cpu.vec[hwIndex(instr.rs1)],
                                                            ctx.cpu.vec[hwIndex(instr.rs2)],
                                                            static_cast<uint8_t>(instr.imm));
        break;
    case Op::VCMPPD_RRRI:
        ctx.cpu.vec[hwIndex(instr.rd)] = avxPackedCompareMask<double>(ctx.cpu.vec[hwIndex(instr.rs1)],
                                                             ctx.cpu.vec[hwIndex(instr.rs2)],
                                                             static_cast<uint8_t>(instr.imm),
                                                             encodedVecBytes(instr));
        break;
    case Op::VCMPPS_RRRI:
        ctx.cpu.vec[hwIndex(instr.rd)] = avxPackedCompareMask<float>(ctx.cpu.vec[hwIndex(instr.rs1)],
                                                            ctx.cpu.vec[hwIndex(instr.rs2)],
                                                            static_cast<uint8_t>(instr.imm),
                                                            encodedVecBytes(instr));
        break;
    // vextractf128 xd, ys1, imm8: the 128-bit lane imm names (among the source width's) of rs1,
    // into an xmm whose bytes above 16 are zeroed.
    case Op::VEXTRACTF128_RRI:
    case Op::VEXTRACTI128_RRI:
    case Op::VEXTRACTF32X4_RRI: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        const int h = static_cast<int>(instr.imm & (encodedVecBytes(instr) / 16 - 1));
        VectorReg r{};
        r.i64[0] = a.i64[2 * h];
        r.i64[1] = a.i64[2 * h + 1];
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vinsertf64x4 zd, zs1, ys2, imm8: zs1 with its 256-bit half imm&1 replaced by ys2's low 256 bits.
    case Op::VINSERTF64X4_RRRI: {
        VectorReg r = ctx.cpu.vec[hwIndex(instr.rs1)];
        const VectorReg b = ctx.cpu.vec[hwIndex(instr.rs2)];
        // The destination's width as the encoder takes it (a zmm; any other size is refused there and here).
        const int h = static_cast<int>(instr.imm & (encodedVecBytes(instr) / 32 - 1));
        for (int q = 0; q < 4; ++q) r.i64[4 * h + q] = b.i64[q];
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vextracti64x4 / vextractf64x4 yd, zs1, imm8: the 256-bit half imm&1 of zs1, the rest zero.
    case Op::VEXTRACTI64X4_RRI:
    case Op::VEXTRACTF64X4_RRI: {
        const VectorReg a = ctx.cpu.vec[hwIndex(instr.rs1)];
        // The source's width as the encoder takes it (a zmm; any other size is refused there and here).
        const int h = static_cast<int>(instr.imm & (encodedVecBytes(instr) / 32 - 1));
        VectorReg r{};
        for (int q = 0; q < 4; ++q) r.i64[q] = a.i64[4 * h + q];
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vpextrq rd, xs1, imm8: qword imm&1 of rs1.
    case Op::VPEXTRQ_RRI:
        ctx.cpu.gpr[hwIndex(instr.rd)] = ctx.cpu.vec[hwIndex(instr.rs1)].i64[instr.imm & 1];
        break;
    // vinsertf128 yd, ys1, [mem], imm8: rs1 with its 128-bit lane imm names the 16 bytes at mem.
    case Op::VINSERTF128_RM_MEM: {
        VectorReg r = ctx.cpu.vec[hwIndex(instr.rs1)];
        loadPacked(&r.i64[2 * (instr.imm & (encodedVecBytes(instr) / 16 - 1))], effectiveAddr(ctx.cpu, instr), 16);
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    // vmovhpd xd, xs1, [mem]: rs1's low double, the double at mem above it, bits 128-255 zero.
    case Op::VMOVHPD_RM_MEM: {
        VectorReg r{};
        r.i64[0] = ctx.cpu.vec[hwIndex(instr.rs1)].i64[0];
        r.i64[1] = *reinterpret_cast<const int64_t*>(effectiveAddr(ctx.cpu, instr));
        ctx.cpu.vec[hwIndex(instr.rd)] = r;
        break;
    }
    case Op::CVTSI2SD_RR: {
        // cvtsi2sd rd, rs1  ; vec[rd].d[0] = (double)gpr[rs1]
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = static_cast<double>(ctx.cpu.gpr[hwIndex(instr.rs1)]);
        break;
    }
    case Op::CVTTSD2SI_RR: case Op::VCVTTSD2SI_RR: {
        // cvttsd2si rd, rs1  ; gpr[rd] = (int64)vec[rs1].d[0]
        ctx.cpu.gpr[hwIndex(instr.rd)] = interpX86ToI64(std::trunc(ctx.cpu.vec[hwIndex(instr.rs1)].d[0]));
        break;
    }
    case Op::VCVTTSD2SI_RM: {   // the same from [rs1 + rs2*scale + disp]
        const int64_t addr = effectiveAddr(ctx.cpu, instr);
        ctx.cpu.gpr[hwIndex(instr.rd)] = interpX86ToI64(std::trunc(*reinterpret_cast<const double*>(addr)));
        break;
    }
    case Op::CVTSI2SS_RR: {
        // cvtsi2ss rd, rs1  ; vec[rd].f[0] = (float)gpr[rs1]
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = static_cast<float>(ctx.cpu.gpr[hwIndex(instr.rs1)]);
        break;
    }
    case Op::CVTTSS2SI_RR: case Op::VCVTTSS2SI_RR: {
        // cvttss2si rd, rs1  ; gpr[rd] = (int64)vec[rs1].f[0]
        ctx.cpu.gpr[hwIndex(instr.rd)] = interpX86ToI64(std::trunc(ctx.cpu.vec[hwIndex(instr.rs1)].f[0]));
        break;
    }
    case Op::CVTSD2SI_RR: case Op::VCVTSD2SI_RR: {
        // cvtsd2si rd, rs1  ; round-per-MXCSR (assume round-to-nearest-even
        // since we don't model MXCSR here): nearbyint rounds to even.
        ctx.cpu.gpr[hwIndex(instr.rd)] = interpX86ToI64(std::nearbyint(ctx.cpu.vec[hwIndex(instr.rs1)].d[0]));
        break;
    }
    case Op::CVTSS2SI_RR: case Op::VCVTSS2SI_RR: {
        ctx.cpu.gpr[hwIndex(instr.rd)] = interpX86ToI64(std::nearbyint(ctx.cpu.vec[hwIndex(instr.rs1)].f[0]));
        break;
    }
    // ---- CVT r32 variants --------------------------------
    // int32 <-> FP conversion. Source-side (CVTSI2*_R32_RR) sign-
    // extends the low 32 of gpr[rs1] before the FP cast so negative
    // int32 sources produce the expected negative float / double
    // (the r64 forms above cast the FULL int64 -- if the caller
    // zero-extended into rax, the sign is lost).
    case Op::CVTSI2SD_R32_RR: {
        int32_t src32 = static_cast<int32_t>(ctx.cpu.gpr[hwIndex(instr.rs1)] & 0xFFFFFFFF);
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = static_cast<double>(src32);
        break;
    }
    case Op::CVTSI2SS_R32_RR: {
        int32_t src32 = static_cast<int32_t>(ctx.cpu.gpr[hwIndex(instr.rs1)] & 0xFFFFFFFF);
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = static_cast<float>(src32);
        break;
    }
    case Op::CVTTSD2SI_R32_RR: case Op::VCVTTSD2SI_R32_RR: {
        // Result narrows to int32 then zero-extends into the full
        // gpr (32-bit x86 writes clear the upper 32 -- matches the
        // `set32` helper used by other 32-bit ops).
        const int32_t r = interpX86ToI32(std::trunc(ctx.cpu.vec[hwIndex(instr.rs1)].d[0]));
        ctx.cpu.gpr[hwIndex(instr.rd)].set32(static_cast<uint32_t>(r));
        break;
    }
    case Op::CVTTSS2SI_R32_RR: case Op::VCVTTSS2SI_R32_RR: {
        const int32_t r = interpX86ToI32(std::trunc(ctx.cpu.vec[hwIndex(instr.rs1)].f[0]));
        ctx.cpu.gpr[hwIndex(instr.rd)].set32(static_cast<uint32_t>(r));
        break;
    }
    case Op::CVTSD2SI_R32_RR: case Op::VCVTSD2SI_R32_RR: {
        const int32_t r = interpX86ToI32(std::nearbyint(ctx.cpu.vec[hwIndex(instr.rs1)].d[0]));
        ctx.cpu.gpr[hwIndex(instr.rd)].set32(static_cast<uint32_t>(r));
        break;
    }
    case Op::CVTSS2SI_R32_RR: case Op::VCVTSS2SI_R32_RR: {
        const int32_t r = interpX86ToI32(std::nearbyint(ctx.cpu.vec[hwIndex(instr.rs1)].f[0]));
        ctx.cpu.gpr[hwIndex(instr.rd)].set32(static_cast<uint32_t>(r));
        break;
    }
    // The 3-operand VEX twins: the result in lane 0, the rest of the low 128 bits from
    // rs1 (VEX.vvvv), bits 255:128 zero. The source (rs2) is read before rd is written,
    // so an aliased rd stays correct.
    case Op::VCVTSI2SD_RR: case Op::VCVTSI2SS_RR:
    case Op::VCVTSI2SD_R32_RR: case Op::VCVTSI2SS_R32_RR:
    case Op::VCVTSD2SS_RR: case Op::VCVTSS2SD_RR:
    // ... and the pool-constant arithmetic (the constant's bits in imm, a float's in the low 32).
    case Op::VADDSD_RC: case Op::VSUBSD_RC: case Op::VMULSD_RC: case Op::VDIVSD_RC:
    case Op::VADDSS_RC: case Op::VSUBSS_RC: case Op::VMULSS_RC: case Op::VDIVSS_RC: {
        VectorReg v{};
        v.i64[0] = ctx.cpu.vec[hwIndex(instr.rs1)].i64[0];
        v.i64[1] = ctx.cpu.vec[hwIndex(instr.rs1)].i64[1];
        double cd;
        std::memcpy(&cd, &instr.imm, sizeof(double));
        float cf;
        const uint32_t cbits = static_cast<uint32_t>(instr.imm);
        std::memcpy(&cf, &cbits, sizeof(float));
        switch (instr.op) {
            case Op::VADDSD_RC: v.d[0] += cd; break;
            case Op::VSUBSD_RC: v.d[0] -= cd; break;
            case Op::VMULSD_RC: v.d[0] *= cd; break;
            case Op::VDIVSD_RC: v.d[0] /= cd; break;   // never traps, see DIVSD_RR
            case Op::VADDSS_RC: v.f[0] += cf; break;
            case Op::VSUBSS_RC: v.f[0] -= cf; break;
            case Op::VMULSS_RC: v.f[0] *= cf; break;
            case Op::VDIVSS_RC: v.f[0] /= cf; break;
            case Op::VCVTSI2SD_RR:
                v.d[0] = static_cast<double>(ctx.cpu.gpr[hwIndex(instr.rs2)]);
                break;
            case Op::VCVTSI2SS_RR:
                v.f[0] = static_cast<float>(ctx.cpu.gpr[hwIndex(instr.rs2)]);
                break;
            case Op::VCVTSI2SD_R32_RR:
                v.d[0] = static_cast<double>(static_cast<int32_t>(ctx.cpu.gpr[hwIndex(instr.rs2)] & 0xFFFFFFFF));
                break;
            case Op::VCVTSI2SS_R32_RR:
                v.f[0] = static_cast<float>(static_cast<int32_t>(ctx.cpu.gpr[hwIndex(instr.rs2)] & 0xFFFFFFFF));
                break;
            case Op::VCVTSD2SS_RR:
                v.f[0] = static_cast<float>(ctx.cpu.vec[hwIndex(instr.rs2)].d[0]);
                break;
            case Op::VCVTSS2SD_RR:
                v.d[0] = static_cast<double>(ctx.cpu.vec[hwIndex(instr.rs2)].f[0]);
                break;
            default:
                throw std::logic_error("VEX convert: unhandled op");
        }
        ctx.cpu.vec[hwIndex(instr.rd)] = v;
        break;
    }
    // ---- ROUNDSS / ROUNDSD (SSE4.1) : imm8-mode float-to-float round.
    case Op::ROUNDSS_RRI: {
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = sseRound(ctx.cpu.vec[hwIndex(instr.rs1)].f[0], instr.imm);
        break;
    }
    case Op::ROUNDSD_RRI: {
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = sseRound(ctx.cpu.vec[hwIndex(instr.rs1)].d[0], instr.imm);
        break;
    }
    // The VEX scalar rounds: the low lane from rs2, the rest of the low 128 bits from rs1 (a
    // copy of rs1 first, then the lane, so rd aliasing either source stays right).
    case Op::VROUNDSS_RRRI: {
        const float r = sseRound(ctx.cpu.vec[hwIndex(instr.rs2)].f[0], instr.imm);
        ctx.cpu.vec[hwIndex(instr.rd)] = ctx.cpu.vec[hwIndex(instr.rs1)];
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = r;
        break;
    }
    case Op::VROUNDSD_RRRI: {
        const double r = sseRound(ctx.cpu.vec[hwIndex(instr.rs2)].d[0], instr.imm);
        ctx.cpu.vec[hwIndex(instr.rd)] = ctx.cpu.vec[hwIndex(instr.rs1)];
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = r;
        break;
    }
    case Op::CVTSD2SS_RR: {
        // cvtsd2ss rd, rs1  ; vec[rd].f[0] = (float)vec[rs1].d[0]
        ctx.cpu.vec[hwIndex(instr.rd)].f[0] = static_cast<float>(ctx.cpu.vec[hwIndex(instr.rs1)].d[0]);
        break;
    }
    case Op::CVTSS2SD_RR: {
        // cvtss2sd rd, rs1  ; vec[rd].d[0] = (double)vec[rs1].f[0]
        ctx.cpu.vec[hwIndex(instr.rd)].d[0] = static_cast<double>(ctx.cpu.vec[hwIndex(instr.rs1)].f[0]);
        break;
    }

    // === Sized GPR extension: rd64 = extend(rs1) ===
    // size selects source width (1/2/4); FLAG_SIGNED switches between
    // sign- and zero-extension. size=4 unsigned uses GPReg::set32 to
    // mirror x86's `mov r32, r32` zero-extension.
    case Op::MOVX_RR: {
        bool isSigned = instr.hasFlag(FLAG_SIGNED);
        uint8_t sz = instr.extendSourceBytes();
        int64_t src = ctx.cpu.gpr[hwIndex(instr.rs1)];
        switch (sz) {
            case 1:
                ctx.cpu.gpr[hwIndex(instr.rd)] = isSigned
                    ? static_cast<int64_t>(static_cast<int8_t>(src))
                    : static_cast<int64_t>(static_cast<uint8_t>(src));
                break;
            case 2:
                ctx.cpu.gpr[hwIndex(instr.rd)] = isSigned
                    ? static_cast<int64_t>(static_cast<int16_t>(src))
                    : static_cast<int64_t>(static_cast<uint16_t>(src));
                break;
            case 4:
                if (isSigned) {
                    ctx.cpu.gpr[hwIndex(instr.rd)] = static_cast<int64_t>(static_cast<int32_t>(src));
                } else {
                    ctx.cpu.gpr[hwIndex(instr.rd)].set32(static_cast<uint32_t>(src));
                }
                break;
            default:
                // An extend from an 8-byte (or any other) source is not an extend; the
                // encoder has no row for it either. Loud, never a silent identity.
                throw std::runtime_error("interpreter: MOVX_RR from a " +
                                         std::to_string(static_cast<unsigned>(sz)) +
                                         "-byte source -- extends are from 1, 2 or 4 bytes");
        }
        break;
    }

    // BMI1 count-trailing-zeros : rd = TZCNT(rs1) ; rs1==0 -> 64 per BMI's
    // defined-behavior contract (BSF on 0 is undefined ; TZCNT on 0 returns
    // the operand width).
    case Op::TZCNT_RR: {
        // `tzcnt64` is shared with const_prop's fold -- see lzcnt64's note.
        ctx.cpu.gpr[hwIndex(instr.rd)] =
            tzcnt64(static_cast<uint64_t>(ctx.cpu.gpr[hwIndex(instr.rs1)].val));
        break;
    }

    // #asm interpreter parity. Walk the payload's
    // pre-decoded EncoderInstruction list and dispatch each through
    // `executeInstr`. Mirrors what the JIT byte emitter does
    // (jit_emitter_self.cpp), but via the interpreter's per-op
    // handlers instead of `emit_instr`. Since transphorm::Instruction
    // inherits from EncoderInstruction, we copy the inner's base-class
    // fields into a temporary Instruction (compiler-only fields stay
    // default -- the asm body's MULSD / ADDSD / MOV-class ops don't
    // touch callArgs / callTarget / etc.).
    //
    // Marshal-MOV COPYs around the block execute on the
    // surrounding instructions ; this case only handles the body. Same
    // semantic shape as JIT : input vregs land in the user's named
    // physregs before the block, the asm body operates on them, output
    // physregs round-trip back to the lvalue vregs after.
    case Op::ASM_BLOCK: {
        if (!ctx.currentFunction) break;
        const AsmBlockPayload* plp = ctx.currentFunction->asmPayloadOf(instr);
        if (!plp)
            throw std::runtime_error("interpreter: ASM_BLOCK without a payload in " +
                                     std::string(ctx.currentFunction->name.c_str()));
        const AsmBlockPayload& pl = *plp;
        if (kAsmDebug) {
            std::fprintf(stderr, "[asm-debug] interp ASM_BLOCK fn=%s n=%zu xmm0pre=%.6f\n",
                         ctx.currentFunction->name.c_str(),
                         pl.instructions.size(),
                         ctx.cpu.vec[0].d[0]);
        }
        // Block-local labels. Pre-index label defs so jumps
        // can resolve `imm` -> instruction index in O(1) inside the
        // walk loop. Zero LABEL_DEFs means the whole block is
        // straight-line and the label lookup vector stays empty.
        std::vector<size_t> labelIdxToInstr;
        for (size_t i = 0; i < pl.instructions.size(); ++i) {
            if (pl.instructions[i].op == Op::ASM_LABEL_DEF) {
                size_t li = static_cast<size_t>(pl.instructions[i].imm);
                if (li >= labelIdxToInstr.size()) {
                    labelIdxToInstr.resize(li + 1, ~size_t(0));
                }
                labelIdxToInstr[li] = i;
            }
        }

        for (size_t pc = 0; pc < pl.instructions.size(); ++pc) {
            const auto& inner = pl.instructions[pc];
            // ASM_LABEL_DEF is a marker only, no dispatch; ASM_ALIGN
            // is layout, which an interpreter does not have.
            if (inner.op == Op::ASM_LABEL_DEF || inner.op == Op::ASM_ALIGN) continue;

            // #asm `local` frame-slot rebase, same as the JIT emitter. A
            // frameless (O1+) function -- interp executes the same
            // FrameFinalize-rewritten frameless IR the JIT does, so RBP is a
            // repurposed register, not a frame pointer -- resolves the baked
            // [rbp+off] slot to [rsp + stackSize + off], and clears the payload's
            // FLAG_FRAME_SLOT, which fromEncoder refuses. A no-op (keeps
            // [rbp+off]) for framed functions.
            EncoderInstruction rebased = inner;
            rebaseAsmFrameLocal(rebased, *ctx.currentFunction);
            if (kAsmDebug) {
                std::fprintf(stderr, "[asm-debug]   inner %s\n",
                             inphorm::formatInstr(rebased, inphorm::InstrView::Machine).c_str());
            }
            Instruction tmp = fromEncoder(rebased);

            // Jump to a same-block label. `imm` holds the
            // block-local label index ; consult labelIdxToInstr for
            // the target instruction index. Unconditional jumps
            // always take ; conditional jumps consult the flag
            // predicate the enclosing CMP/TEST set. Reuse the flag
            // helpers the interpreter's normal Jcc handlers use so
            // this stays a single source of truth.
            using FK = InstrDesc::FasmKind;
            const auto& row = kInstrTable[static_cast<size_t>(inner.op)];
            if (row.fasm_kind == FK::JMP_REL32 ||
                row.fasm_kind == FK::JCC_REL32) {
                bool taken = (row.fasm_kind == FK::JMP_REL32)
                    || evalCond(ctx.cpu.flags, inner.op);
                if (taken) {
                    size_t li = static_cast<size_t>(inner.imm);
                    if (li < labelIdxToInstr.size() &&
                        labelIdxToInstr[li] != ~size_t(0)) {
                        pc = labelIdxToInstr[li];  // ++pc at loop head skips the label def itself
                    }
                }
                continue;
            }

            // `CALL name` / `JMP name`. IRGen resolved the name against the
            // callable registry and built CALL_R + FLAG_CALL_DIRECT_REL32 with
            // the callee funcId in `imm` -- the same shape lower_call_direct
            // builds for every ordinary direct call, which the JIT turns into
            // `E8 <rel32>`.
            //
            // It cannot go through OpRegistry::CALL: that marshals
            // instr.callArgs into the ABI registers, and an asm block has no
            // callArgs -- it placed the arguments in registers itself. It
            // cannot transfer control either, because this
            // walk is a C++ loop with no ReturnPoint inside it to resume at.
            // Run the callee to completion on the shared CPUState instead: from
            // the block's point of view that is exactly what `call` does, and
            // the callee's register effects land where hardware would leave
            // them.
            if (inner.op == Op::CALL_R || inner.op == Op::JMP_R) {
                if (!inner.hasFlag(FLAG_CALL_DIRECT_REL32)) {
                    throw std::runtime_error(
                        "#asm: CALL/JMP through a register is not supported in "
                        "the interpreter (only `CALL <function name>`, which "
                        "carries a resolved funcId)");
                }
                if (inner.op == Op::JMP_R) {
                    // A named JMP is a TAIL jump: it abandons the host's frame
                    // and returns to the host's caller. The interpreter models
                    // the host frame explicitly, so honouring that means
                    // unwinding it here -- a different operation from the
                    // nested run below, and getting it subtly wrong would be a
                    // silent wrong answer rather than a failure. Refuse loudly
                    // until it is implemented deliberately.
                    throw std::runtime_error(
                        "#asm: `JMP <function name>` (tail jump out of the "
                        "block) is not implemented in the interpreter");
                }
                const uint32_t funcId = static_cast<uint32_t>(inner.imm);
                const CallableInfo* ci = program.callables.getByFuncId(funcId);
                if (!ci) {
                    throw std::runtime_error(
                        "#asm: CALL names funcId " + std::to_string(funcId)
                        + ", which the callable registry does not hold");
                }
                // adoptForDispatch gives a body whose OWN internal CALLs carry
                // return points stamped for this program -- the same guard the
                // ordinary CALL path uses for a foreign/imported callee.
                Function* callee =
                    adoptForDispatch(const_cast<CallableInfo*>(ci), ctx);
                if (!callee) {
                    throw std::runtime_error(
                        std::string("#asm: CALL target '")
                        + ci->mangledName.c_str() + "' has no linked body");
                }
                callFunctionRegisterArgs(ctx, callee);
                continue;
            }

            if (asmWritesPartOfRd(inner)) {
                const int rd = hwIndex(tmp.rd);
                const int64_t kept = inner.size == 1 ? ~int64_t(0xFF) : ~int64_t(0xFFFF);
                const int64_t before = ctx.cpu.gpr[rd].val;
                executeInstr(ctx, tmp);
                ctx.cpu.gpr[rd].val = (before & kept) | (ctx.cpu.gpr[rd].val & ~kept);
                continue;
            }
            executeInstr(ctx, tmp);
        }
        if (kAsmDebug) {
            std::fprintf(stderr, "[asm-debug] interp ASM_BLOCK end xmm0post=%.6f\n",
                         ctx.cpu.vec[0].d[0]);
            std::fflush(stderr);
        }
        break;
    }

                         //======================================================================
                         // Unimplemented operations
                         //======================================================================

    default:
        // Runtime-registered Op dispatch. The
        // 10 fused super-instructions and any future consumer-registered
        // Op land here; the per-Op handler was stashed in the runtime
        // handler table at OpRegistry init. Falls through to the
        // unimplemented-Op throw on `nullptr` -- either a builtin Op with
        // no case arm, or an unregistered runtime Op.
        if (auto h = getRuntimeInterpreterHandler(instr.op)) {
            h(ctx, instr, *this);
            break;
        }
        throw std::runtime_error("Unimplemented instruction: " +
            std::string(opToString(instr.op)));
    }

    // The VLMAX rule. A VEX or EVEX op writes its destination's low bytes, as many as its
    // encoded length, and ZEROES the rest of the zmm -- 16..63 at VEX.128 (a scalar's VEX twin
    // included: it carries the scalar's 4 or 8 in `size` and encodes at the row's VEX.128),
    // 32..63 at VEX.256. Without this the register file would differ from the JIT's above the
    // width; the stores and the movemask honour the width in their own cases, since there the
    // extra lanes reach memory or a GPR.
    if (writesVexVectorDest(instr.op)) {
        const uint32_t vl = encodedVecBytes(instr);
        std::memset(ctx.cpu.vec[hwIndex(instr.rd)].i8 + vl, 0, sizeof(VectorReg) - vl);
    }

    PROFILE_END(instr.op);
}
