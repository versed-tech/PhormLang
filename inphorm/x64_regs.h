#pragma once

// ============================================================================
// inphorm/x64_regs.h -- x86-64 register file description
// ============================================================================
//
// Single header covering everything an x86-64 ISA + ABI consumer needs to
// reason about the register file : the high-level class categorization
// (RegClass), the per-class physreg identity constants, the platform-
// conditional ABI tables (PARAM_REG, CALLER_SAVED, CALLEE_SAVED, ...),
// and the predicate helpers built on top.
//
// Lives in inphorm because everything in this file is x86-64 ISA + ABI
// knowledge -- the same constants and tables would be needed by any
// JIT, disassembler-validator, or external encoder consumer targeting
// x86-64. The class enum is the high-level categorization of the same
// register file the constants describe ; keeping it adjacent is the
// natural unifying scope.

#include <inphorm/abi_arg.h>          // AbiArgPlacement / AbiArgClass
#include <inphorm/color_set.h>
#include <inphorm/encoder_instruction.h>   // VReg / NO_REG (no cycle: it pulls only ir_ops.h)
#include <inphorm/phys_reg_set.h>

#include <cstdint>
#include <cstddef>
#include <cstdio>

namespace x64 {

// =========================================================================
// RegClass : high-level register categorization
// =========================================================================
//
// Class-aware accessors throughout the implicit-operand surface are
// indexed by this enum. Each class has its own bitmask layout (16
// physregs for GPR / XMM / YMM, 1 bit for FLAGS) ; consumers iterate
// `for (auto c : { GPR, XMM, YMM, FLAGS })` and pull per-class data
// uniformly.
//
// `YMM` is reserved as its own class even though today it shares
// physreg index space with `XMM` (`ymm0` is the same physical register
// as `xmm0`'s low half). When consumers care about WIDTH (the marshal-
// shim regalloc in #asm, peephole's MOVAPS-vs-VMOVAPS rewrite),
// the class lets them distinguish without re-deriving from the opcode.
//
// `FLAGS` uses bit 0 only ; the bitmask shape is uniform across
// classes so consumers don't special-case "for FLAGS, just check if
// the value is nonzero." A future MASK-register class (AVX-512
// k0..k7) would share the same shape.
//
// `Count` is the sentinel for array-sized iteration ; do NOT use it
// as a real RegClass value.
enum class RegClass : uint8_t {
    GPR   = 0,    // RAX..R15 (8/16/32/64-bit aliases share index 0..15)
    XMM   = 1,    // xmm0..xmm15 (and YMM low-128 sharing same index)
    YMM   = 2,    // ymm0..ymm15 (full 256-bit ; bitmask shares space with XMM)
    FLAGS = 3,    // RFLAGS as a 1-bit "register" at bit 0
    Count = 4,
};

constexpr const char* regClassName(RegClass c) {
    switch (c) {
        case RegClass::GPR:   return "GPR";
        case RegClass::XMM:   return "XMM";
        case RegClass::YMM:   return "YMM";
        case RegClass::FLAGS: return "FLAGS";
        case RegClass::Count: return "(Count)";
    }
    return "?";
}

// Number of physregs in the class. GPR / XMM / YMM each have 16
// (the bitmask is u16 so they fit) ; FLAGS has 1.
constexpr uint8_t regClassWidth(RegClass c) {
    switch (c) {
        case RegClass::GPR:   return 16;
        case RegClass::XMM:   return 16;
        case RegClass::YMM:   return 16;
        case RegClass::FLAGS: return 1;
        case RegClass::Count: return 0;
    }
    return 0;
}

// =========================================================================
// GPR identity (matches x86-64 ModRM encoding)
// =========================================================================

constexpr int8_t RAX = 0;
constexpr int8_t RCX = 1;
constexpr int8_t RDX = 2;
constexpr int8_t RBX = 3;
constexpr int8_t RSP = 4;
constexpr int8_t RBP = 5;
constexpr int8_t RSI = 6;
constexpr int8_t RDI = 7;
constexpr int8_t R8  = 8;
constexpr int8_t R9  = 9;
constexpr int8_t R10 = 10;
constexpr int8_t R11 = 11;
constexpr int8_t R12 = 12;
constexpr int8_t R13 = 13;
constexpr int8_t R14 = 14;
constexpr int8_t R15 = 15;

constexpr size_t NUM_GPRS = 16;

// ---------------------------------------------------------------------------
// Virtual vs physical register numbering
// ---------------------------------------------------------------------------
// Each register file has its own numbers (vreg.h): GPRs
// 0..31, vector registers 32..63, masks 64..71, virtual registers from 128. These
// predicates live HERE, next to the file sizes, because the split is a fact about the
// register numbering itself -- no Instruction and no Function involved.
//
// kFirstVirtualReg is the same boundary as a value, for the places that need
// the number rather than the question -- allocating the next fresh vreg, or
// sizing a dense vreg-indexed table. Prefer the predicates; reach for the
// constant only when a bound is genuinely what you want.
// A register NUMBER (VReg::num()), not a VReg: a bound to compare numbers
// against or size a table by.
constexpr uint32_t kFirstVirtualReg = kFirstVirtualNum;

inline bool isVirtualReg(VReg reg) {
    return reg != NO_REG && reg.num() >= kFirstVirtualReg;
}

// A real machine GPR: a number in the GPR file's range (not the NO_REG sentinel). NOT the
// negation of isVirtualReg -- NO_REG is neither.
inline bool isPhysicalReg(VReg reg) {
    return reg != NO_REG && reg.num() - kGprBase < static_cast<uint32_t>(NUM_GPRS);
}

// The vector-file counterpart: a physical XMM/YMM register. Declared here, defined
// below where NUM_XMM_REGS exists.
inline bool isPhysicalXmm(VReg reg);

// Special registers
constexpr int8_t RET_REG = RAX;     // Return value register (integer)
constexpr int8_t SP_REG  = RSP;     // Stack pointer (reserved, never allocate)
constexpr int8_t FP_REG  = RBP;     // Frame pointer
constexpr int8_t XMM_RET_REG = 0;   // Return value register (float/double) = XMM0

// =========================================================================
// XMM identity
// =========================================================================

constexpr int8_t XMM0  = 0;
constexpr int8_t XMM1  = 1;
constexpr int8_t XMM2  = 2;
constexpr int8_t XMM3  = 3;
constexpr int8_t XMM4  = 4;
constexpr int8_t XMM5  = 5;
constexpr int8_t XMM6  = 6;
constexpr int8_t XMM7  = 7;
constexpr int8_t XMM8  = 8;
constexpr int8_t XMM9  = 9;
constexpr int8_t XMM10 = 10;
constexpr int8_t XMM11 = 11;
constexpr int8_t XMM12 = 12;
constexpr int8_t XMM13 = 13;
constexpr int8_t XMM14 = 14;
constexpr int8_t XMM15 = 15;

// The vector registers a VEX (or legacy SSE) encoding can name, 0..15: the whole file below
// x86-64-v4, the file of the legacy -O0 allocator, and what an op with no EVEX form at its
// width is held to.
constexpr size_t NUM_XMM_REGS = 16;
// The hardware vector file: 32 registers with AVX-512 (16..31 EVEX only, caller-saved in both
// ABIs). A physical vector register is one of these; how many the allocator may use is the
// target's (allocatableXmmCount).
constexpr size_t NUM_VEC_REGS = 32;
static_assert(NUM_VEC_REGS == kFileSpan, "the vector file is its numbers");

// Declared above next to isPhysicalReg; defined here, where NUM_VEC_REGS exists.
inline bool isPhysicalXmm(VReg reg) {
    return reg != NO_REG && reg.num() >= kVecBase &&
           reg.num() - kVecBase < static_cast<uint32_t>(NUM_VEC_REGS);
}

// A physical opmask register, k0..k7 (k0 is "no mask" and never allocated).
inline bool isPhysicalMask(VReg reg) {
    return reg != NO_REG && inRegFile(RegCls::Mask, reg.num());
}

// The allocator's mask colours: colour c is k(c + 1), k0 never being one. All seven are
// caller-saved in both ABIs.
constexpr uint32_t kNumMaskColors = 7;

// A physical register of ANY file: a number below the first virtual one.
inline bool isPhysicalIndex(VReg reg) {
    return reg != NO_REG && reg.num() < kFirstVirtualReg;
}

// =========================================================================
// Platform-specific ABI tables (Win64 vs SysV)
// =========================================================================

#ifdef _WIN32
// Windows x64 : RCX, RDX, R8, R9 (4 GPR params)
constexpr int8_t PARAM_REG[] = {RCX, RDX, R8, R9};
constexpr size_t NUM_PARAM_REGS = 4;

// Shadow space : 32 bytes reserved by caller for callee to spill register params
constexpr size_t SHADOW_SPACE_SIZE = 32;

// Caller-saved (volatile) : RAX, RCX, RDX, R8-R11
constexpr int8_t CALLER_SAVED[] = {RAX, RCX, RDX, R8, R9, R10, R11};
constexpr size_t NUM_CALLER_SAVED = 7;

// Callee-saved (non-volatile) : RBX, RBP, RDI, RSI, R12-R15
constexpr int8_t CALLEE_SAVED[] = {RBX, RBP, RDI, RSI, R12, R13, R14, R15};
constexpr size_t NUM_CALLEE_SAVED = 8;

// XMM params : XMM0-XMM3 (same arg slot as integer params)
constexpr int8_t XMM_PARAM_REG[] = {XMM0, XMM1, XMM2, XMM3};
constexpr size_t NUM_XMM_PARAM_REGS = 4;

// XMM caller-saved (volatile) : XMM0-XMM5
constexpr int8_t XMM_CALLER_SAVED[] = {XMM0, XMM1, XMM2, XMM3, XMM4, XMM5};
constexpr size_t NUM_XMM_CALLER_SAVED = 6;

// XMM callee-saved : XMM6-XMM15 (Win64-specific)
constexpr int8_t XMM_CALLEE_SAVED[] = {XMM6, XMM7, XMM8, XMM9, XMM10,
                                       XMM11, XMM12, XMM13, XMM14, XMM15};
constexpr size_t NUM_XMM_CALLEE_SAVED = 10;

// XMM registers a `ret` hands back: XMM0 (a float, or an all-float struct of 8 bytes or less).
inline constexpr PhysRegSet kXmmRetRegs{physVec(XMM0)};

// An XMM register free at function entry: volatile (so writing it destroys
// nothing the caller kept) and no argument (so it holds nothing of ours yet).
// The XMM counterpart of R11 for the entry-time stack-parameter bounce.
constexpr int8_t XMM_ENTRY_SCRATCH = XMM5;
#else
// System V (Linux/macOS) : RDI, RSI, RDX, RCX, R8, R9 (6 GPR params)
constexpr int8_t PARAM_REG[] = {RDI, RSI, RDX, RCX, R8, R9};
constexpr size_t NUM_PARAM_REGS = 6;

// No shadow space on SysV
constexpr size_t SHADOW_SPACE_SIZE = 0;

// Caller-saved : RAX, RCX, RDX, RSI, RDI, R8-R11
constexpr int8_t CALLER_SAVED[] = {RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11};
constexpr size_t NUM_CALLER_SAVED = 9;

// Callee-saved : RBX, RBP, R12-R15
constexpr int8_t CALLEE_SAVED[] = {RBX, RBP, R12, R13, R14, R15};
constexpr size_t NUM_CALLEE_SAVED = 6;

// XMM params : XMM0-XMM7
constexpr int8_t XMM_PARAM_REG[] = {XMM0, XMM1, XMM2, XMM3,
                                    XMM4, XMM5, XMM6, XMM7};
constexpr size_t NUM_XMM_PARAM_REGS = 8;

// XMM caller-saved (volatile) : ALL sixteen. SysV has no callee-saved XMM,
// so every XMM register is volatile across a call. Note this set must stay
// strictly wider than NUM_XMM_PARAM_REGS: a scratch-register search at a
// call marshal excludes the param registers, and with 8 of them a Win64-
// sized (6-wide) list would come up empty on a 6-plus-FP-argument call.
constexpr int8_t XMM_CALLER_SAVED[] = {XMM0,  XMM1,  XMM2,  XMM3,
                                       XMM4,  XMM5,  XMM6,  XMM7,
                                       XMM8,  XMM9,  XMM10, XMM11,
                                       XMM12, XMM13, XMM14, XMM15};
constexpr size_t NUM_XMM_CALLER_SAVED = 16;

// XMM callee-saved : none on SysV
constexpr int8_t XMM_CALLEE_SAVED[] = {};
constexpr size_t NUM_XMM_CALLEE_SAVED = 0;

// XMM registers a `ret` hands back: XMM0, and XMM1 for a struct of two SSE eightbytes.
inline constexpr PhysRegSet kXmmRetRegs{physVec(XMM0), physVec(XMM1)};

// An XMM register free at function entry: volatile (every XMM is, on SysV)
// and no argument (xmm0-7 are). The XMM counterpart of R11 for the
// entry-time stack-parameter bounce.
constexpr int8_t XMM_ENTRY_SCRATCH = XMM15;
#endif

// Offset from RBP to first stack-passed argument.
// = SHADOW_SPACE_SIZE + 16 (saved RBP + return address).
constexpr int32_t STACK_PARAM_BASE = static_cast<int32_t>(SHADOW_SPACE_SIZE) + 16;

// =========================================================================
// Allocator colour order
// =========================================================================
//
// The GPR colour index the register allocator assigns is an index into the
// caller-saved block followed by the callee-saved block (RBP excluded unless
// frame-pointer omission makes it allocatable, in which case it goes LAST so
// greedy colouring takes it only under real pressure). That ordering is a
// property of the ABI tables above, so it lives here with them rather than
// being restated by each consumer -- `buildGprPhysregMap` builds its vector
// from this, and a debug trace can name a colour with
// `gprName(gprColorToPhys(c, useRsp))` instead of carrying its own table.
// Returns -1 for an out-of-range colour.

constexpr int gprColorCount(bool useRsp) {
    // -1 for RBP, which is excluded from the callee-saved block above.
    return static_cast<int>(NUM_CALLER_SAVED + NUM_CALLEE_SAVED) - 1
         + (useRsp ? 1 : 0);
}

// Inverse: physreg -> colour index, or -1 if that physreg is not allocatable
// (RSP always; RBP unless frame-pointer omission). A pure function of the
// tables above.
constexpr int gprPhysToColor(int8_t phys, bool useRsp) {
    for (size_t i = 0; i < NUM_CALLER_SAVED; ++i)
        if (CALLER_SAVED[i] == phys) return static_cast<int>(i);
    int c = static_cast<int>(NUM_CALLER_SAVED);
    for (size_t i = 0; i < NUM_CALLEE_SAVED; ++i) {
        if (CALLEE_SAVED[i] == RBP) continue;
        if (CALLEE_SAVED[i] == phys) return c;
        ++c;
    }
    if (useRsp && phys == RBP) return c;
    return -1;
}

constexpr int8_t gprColorToPhys(int color, bool useRsp) {
    if (color < 0) return -1;
    if (color < static_cast<int>(NUM_CALLER_SAVED))
        return CALLER_SAVED[color];
    int idx = color - static_cast<int>(NUM_CALLER_SAVED);
    for (size_t i = 0; i < NUM_CALLEE_SAVED; ++i) {
        if (CALLEE_SAVED[i] == RBP) continue;   // FP, or appended last below
        if (idx == 0) return CALLEE_SAVED[i];
        --idx;
    }
    if (useRsp && idx == 0) return RBP;
    return -1;
}

// =========================================================================
// Predicate helpers
// =========================================================================

inline const char* gprName(int8_t reg) {
    static const char* names[] = {
        "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI",
        "R8",  "R9",  "R10", "R11", "R12", "R13", "R14", "R15"
    };
    if (reg >= 0 && reg < 16) return names[reg];
    static thread_local char buf[16];
    std::snprintf(buf, sizeof(buf), "v%d", reg);
    return buf;
}

inline const char* xmmName(int8_t reg) {
    static const char* names[] = {
        "XMM0",  "XMM1",  "XMM2",  "XMM3",  "XMM4",  "XMM5",  "XMM6",  "XMM7",
        "XMM8",  "XMM9",  "XMM10", "XMM11", "XMM12", "XMM13", "XMM14", "XMM15",
        "XMM16", "XMM17", "XMM18", "XMM19", "XMM20", "XMM21", "XMM22", "XMM23",
        "XMM24", "XMM25", "XMM26", "XMM27", "XMM28", "XMM29", "XMM30", "XMM31"
    };
    if (reg >= 0 && reg < static_cast<int8_t>(NUM_VEC_REGS)) return names[reg];
    return "XMM?";
}

// A physical register's name, whatever its file. A virtual register throws.
inline const char* physRegName(VReg reg) {
    static const char* maskNames[] = {"K0", "K1", "K2", "K3", "K4", "K5", "K6", "K7"};
    const uint32_t n = PhysRegSet::physNumber(reg);
    if (inRegFile(RegCls::Gpr, n)) return gprName(static_cast<int8_t>(n - kGprBase));
    if (inRegFile(RegCls::Vec, n)) return xmmName(static_cast<int8_t>(n - kVecBase));
    if (inRegFile(RegCls::Mask, n)) return maskNames[n - kMaskBase];
    vregNotPhysical(n);
}

constexpr bool isCallerSaved(int8_t reg) {
    for (size_t i = 0; i < NUM_CALLER_SAVED; ++i) {
        if (CALLER_SAVED[i] == reg) return true;
    }
    return false;
}

// Whether vector register `reg` (a hardware index) is caller-saved: in the ABI's
// XMM_CALLER_SAVED table (Win64 XMM0-XMM5; SysV every XMM), or one of AVX-512's 16..31, which
// both ABIs leave volatile. XMM_CALLER_SAVED itself lists only 0..15: the scratch searches that
// walk it must find a register every target can encode.
constexpr bool isXmmCallerSaved(int8_t reg) {
    if (reg >= static_cast<int8_t>(NUM_XMM_REGS)) return reg < static_cast<int8_t>(NUM_VEC_REGS);
    for (size_t i = 0; i < NUM_XMM_CALLER_SAVED; ++i) {
        if (XMM_CALLER_SAVED[i] == reg) return true;
    }
    return false;
}

// Every caller-saved register of the ABI, all three files: what a call may destroy (vector
// registers 16..31 included, on any target: a callee built for v4 may use them; and every
// opmask register, k0..k7, volatile in both ABIs).
constexpr PhysRegSet callerSavedRegs() {
    PhysRegSet s;
    for (size_t i = 0; i < NUM_CALLER_SAVED; ++i) s.add(physGpr(CALLER_SAVED[i]));
    for (size_t i = 0; i < NUM_XMM_CALLER_SAVED; ++i) s.add(physVec(XMM_CALLER_SAVED[i]));
    for (size_t hw = NUM_XMM_REGS; hw < NUM_VEC_REGS; ++hw) s.add(physVec(static_cast<int>(hw)));
    for (uint32_t hw = 0; hw < regFileSize(RegCls::Mask); ++hw) s.add(physMask(static_cast<int>(hw)));
    return s;
}
inline constexpr PhysRegSet kCallerSavedRegs = callerSavedRegs();
inline constexpr PhysRegSet kCallerSavedGprs = kCallerSavedRegs.onlyFile(RegCls::Gpr);

// Every callee-saved register of the ABI, both files: the CALLEE_SAVED and XMM_CALLEE_SAVED
// tables (RBP included, preserved whether or not it is the frame pointer).
constexpr PhysRegSet calleeSavedRegs() {
    PhysRegSet s;
    for (size_t i = 0; i < NUM_CALLEE_SAVED; ++i) s.add(physGpr(CALLEE_SAVED[i]));
    for (size_t i = 0; i < NUM_XMM_CALLEE_SAVED; ++i) s.add(physVec(XMM_CALLEE_SAVED[i]));
    return s;
}
inline constexpr PhysRegSet kCalleeSavedRegs = calleeSavedRegs();

// The allocator's boundary between PHYSICAL registers and COLOURS.
//
// The two numberings are not the same and are easy to confuse: GPR colours run
// caller-saved-first, so colour 3 is R8 on Win64 and colour 6 is R9 on SysV. Testing a
// physical register with a colour therefore asks about an unrelated register (a value seated
// in R9 reported clobbered because RSI was). Hence two types (ColorSet, PhysRegSet) and one
// conversion each way, shared so the refinement that BUILDS a forbid and the verifier that
// CHECKS it cannot disagree about the units.
//
// The colours of `regs`' GPRs. A register with no colour (RSP; RBP unless the frame pointer
// is omitted) cannot collide with an assignment and has none.
constexpr ColorSet gprColorsOf(PhysRegSet regs, bool useRsp) {
    ColorSet s;
    for (int hw = 0; hw < static_cast<int>(regFileSize(RegCls::Gpr)); ++hw) {
        if (!regs.contains(physGpr(hw))) continue;
        const int c = gprPhysToColor(static_cast<int8_t>(hw), useRsp);
        if (c >= 0) s.add(c);
    }
    return s;
}

// The colours of `regs`' vector registers: a vector register's colour is its hardware index,
// and one past the allocatable file has none.
constexpr ColorSet vecColorsOf(PhysRegSet regs) {
    ColorSet s;
    for (int hw = 0; hw < static_cast<int>(NUM_VEC_REGS); ++hw)
        if (regs.contains(physVec(hw))) s.add(hw);
    return s;
}

// The caller-saved registers in COLOUR space, which is what the allocator compares against.
constexpr ColorSet gprCallerSavedColors(bool useRsp) { return gprColorsOf(kCallerSavedRegs, useRsp); }
constexpr ColorSet vecCallerSavedColors() { return vecColorsOf(kCallerSavedRegs); }

inline bool isCalleeSaved(int8_t reg) {
    for (size_t i = 0; i < NUM_CALLEE_SAVED; ++i) {
        if (CALLEE_SAVED[i] == reg) return true;
    }
    return false;
}

inline bool isXmmCalleeSaved(int8_t reg) {
    for (size_t i = 0; i < NUM_XMM_CALLEE_SAVED; ++i) {
        if (XMM_CALLEE_SAVED[i] == reg) return true;
    }
    return false;
}

inline bool isParamReg(int8_t reg) {
    for (size_t i = 0; i < NUM_PARAM_REGS; ++i) {
        if (PARAM_REG[i] == reg) return true;
    }
    return false;
}

inline bool isXmmParamReg(int8_t reg) {
    for (size_t i = 0; i < NUM_XMM_PARAM_REGS; ++i) {
        if (XMM_PARAM_REG[i] == reg) return true;
    }
    return false;
}

inline bool isReserved(int8_t reg) {
    return reg == RSP || reg == RBP;
}

// =========================================================================
// ABI argument classification (Win64 positional vs SysV classified)
// =========================================================================
//
// The ONE place that decides which physical register (or the stack) each
// argument/parameter of a call occupies. Every codegen + marshal site
// (cc_lowering caller COPYs + callee param loads, the SSA pre-coloring
// arrival sets, the interpreter->JIT marshal populator + stub) routes
// through this so the two sides of every call agree.
//
//   Win64 : POSITIONAL. Arg i occupies slot (i + hasSret); the slot's
//           register is PARAM_REG[slot] (int) or XMM_PARAM_REG[slot] (FP) --
//           the OTHER class's register at that slot index is skipped. Once
//           slot >= NUM_PARAM_REGS / NUM_XMM_PARAM_REGS the arg is on the
//           stack. (Win64's GPR and XMM param arrays are the same length, so
//           one slot boundary governs both.)
//   SysV  : CLASSIFIED. Integer and FP args fill two INDEPENDENT sequences
//           (PARAM_REG[gpr++] / XMM_PARAM_REG[xmm++]); an arg is on the stack
//           only once ITS sequence is exhausted (>6 int OR >8 FP). A hidden
//           struct-return pointer consumes the first INTEGER register (RDI,
//           == PARAM_REG[0]) -- the FP sequence is unaffected.
//
// `reg` is the physreg (GPR or XMM index) or -1 for a stack-passed arg;
// `stackOrd` (valid when reg<0) is the 0-based position among stack args in
// source order. `hasSret` = a hidden sret pointer precedes the explicit args
// (Win64 shifts every slot by one; SysV consumes only the first integer reg).
// AbiArgPlacement / AbiArgClass, the types this describes, are in abi_arg.h.

// Classify `count` args (isFP[i] = arg i is float/double) into `out[0..count)`.
//
// Scalar-only overload, kept because the overwhelming majority of call sites
// have nothing but scalars and building a descriptor array for them would be
// noise. Forwards to the general form.
inline void abiClassifyArgs(const AbiArgClass* cls, size_t count, bool hasSret,
                            AbiArgPlacement* out);

inline void abiClassifyArgs(const bool* isFP, size_t count, bool hasSret,
                            AbiArgPlacement* out) {
    if (count > 64) return;  // callers already reject; keeps the buffer fixed
    AbiArgClass cls[64];
    for (size_t i = 0; i < count; ++i) cls[i].isFP = isFP[i];
    abiClassifyArgs(cls, count, hasSret, out);
}

inline void abiClassifyArgs(const AbiArgClass* cls, size_t count, bool hasSret,
                            AbiArgPlacement* out) {
#ifdef _WIN32
    // Positional: slot = i + hasSret; register by the arg's own class. An
    // aggregate is a single integer slot here -- Win64 passes anything over 8
    // bytes by address -- so eightbyte/memSlots never apply.
    for (size_t i = 0; i < count; ++i) {
        size_t slot = i + (hasSret ? 1u : 0u);
        out[i].isFP = cls[i].isFP;
        out[i].stackOrd = 0;
        out[i].reg2 = -1;
        out[i].isFP2 = false;
        out[i].stackSlots = 0;
        if (cls[i].isFP)
            out[i].reg = (slot < NUM_XMM_PARAM_REGS) ? XMM_PARAM_REG[slot] : int8_t(-1);
        else
            out[i].reg = (slot < NUM_PARAM_REGS) ? PARAM_REG[slot] : int8_t(-1);
    }
#else
    // Classified: independent int / FP sequences; sret consumes int slot 0.
    size_t gi = hasSret ? 1u : 0u, xi = 0;
    for (size_t i = 0; i < count; ++i) {
        out[i].stackOrd = 0;
        out[i].reg2 = -1;
        out[i].isFP2 = false;
        out[i].stackSlots = 0;

        // MEMORY class: by value on the stack, however many eightbytes it takes.
        if (cls[i].memSlots > 0) {
            out[i].isFP = false;
            out[i].reg = -1;
            out[i].stackSlots = cls[i].memSlots;
            continue;
        }

        // Aggregate in registers. ALL-OR-NOTHING (psABI 3.2.3 step 5): if the
        // registers its eightbytes need are not ALL available, the whole
        // argument goes on the stack -- it is never split between a register
        // and memory. Counting the two classes separately and checking both
        // before consuming either is the only way to get that right; taking
        // them one at a time can consume a register for eightbyte 0 and then
        // discover eightbyte 1 has nowhere to go.
        if (cls[i].eightbytes > 0) {
            size_t needInt = 0, needSse = 0;
            for (uint8_t e = 0; e < cls[i].eightbytes; ++e)
                (cls[i].ebIsFP[e] ? needSse : needInt)++;
            if (gi + needInt > NUM_PARAM_REGS || xi + needSse > NUM_XMM_PARAM_REGS) {
                out[i].isFP = false;
                out[i].reg = -1;
                out[i].stackSlots = cls[i].eightbytes;
                continue;
            }
            for (uint8_t e = 0; e < cls[i].eightbytes; ++e) {
                const bool fp = cls[i].ebIsFP[e];
                const int8_t r = fp ? XMM_PARAM_REG[xi++] : PARAM_REG[gi++];
                if (e == 0) { out[i].reg = r; out[i].isFP = fp; }
                else        { out[i].reg2 = r; out[i].isFP2 = fp; }
            }
            continue;
        }

        // Scalar.
        out[i].isFP = cls[i].isFP;
        if (cls[i].isFP)
            out[i].reg = (xi < NUM_XMM_PARAM_REGS) ? XMM_PARAM_REG[xi++] : int8_t(-1);
        else
            out[i].reg = (gi < NUM_PARAM_REGS) ? PARAM_REG[gi++] : int8_t(-1);
    }
#endif
    // Stack ordinals: the arg's 8-BYTE SLOT OFFSET among the stack-passed args,
    // in source order. Identical to a running count while every stack arg is
    // one slot, which is every Win64 arg and every SysV scalar -- but a SysV
    // MEMORY-class aggregate occupies `stackSlots` of them, and the arg after
    // it starts past the whole object rather than 8 bytes in.
    uint32_t s = 0;
    for (size_t i = 0; i < count; ++i) {
        if (out[i].reg >= 0) continue;
        out[i].stackOrd = s;
        s += out[i].stackSlots > 1 ? out[i].stackSlots : 1u;
    }
}

// =========================================================================
// LEGACY : compiler-side bits of the linear-scan allocator
// =========================================================================
//
// XMM_SCRATCH1 / XMM_SCRATCH2 / isXmmScratch describe Phorm's LEGACY
// linear-scan register allocator's choice of reserved scratch registers
// for SSE lowering (`transphorm/cfg/transforms/reg_alloc.cpp`). The SSA
// pipeline does not reserve XMM_SCRATCH2. Do NOT build new dependencies
// on them.
//
// Both must be VOLATILE and carry no argument, as R10 / R11 do on the GPR
// side: nothing saves a scratch register, so one the ABI makes callee-saved
// is a register this function destroys for its caller. On Win64 that rules
// out xmm6-15 (callee-saved) and xmm0-3 (arguments), leaving xmm4 / xmm5;
// SysV has no callee-saved XMM and passes arguments in xmm0-7.
#ifdef _WIN32
constexpr int8_t XMM_SCRATCH1 = XMM5;
constexpr int8_t XMM_SCRATCH2 = XMM4;
#else
constexpr int8_t XMM_SCRATCH1 = XMM15;
constexpr int8_t XMM_SCRATCH2 = XMM14;
#endif

constexpr bool isXmmScratch(int8_t r) {
    return r == XMM_SCRATCH1 || r == XMM_SCRATCH2;
}

#ifdef _WIN32
// Caller-saved scratch : R10, R11 (RAX is return value, RCX/RDX/R8/R9 are params)
constexpr int8_t CALLER_SAVED_SCRATCH[] = {R10, R11};
constexpr size_t NUM_CALLER_SAVED_SCRATCH = 2;
// Callee-saved scratch : RBX, RDI, RSI, R12-R15 (excluding RBP=FP)
constexpr int8_t CALLEE_SAVED_SCRATCH[] = {RBX, RDI, RSI, R12, R13, R14, R15};
constexpr size_t NUM_CALLEE_SAVED_SCRATCH = 7;
#else
constexpr int8_t CALLER_SAVED_SCRATCH[] = {R10, R11};
constexpr size_t NUM_CALLER_SAVED_SCRATCH = 2;
constexpr int8_t CALLEE_SAVED_SCRATCH[] = {RBX, R12, R13, R14, R15};
constexpr size_t NUM_CALLEE_SAVED_SCRATCH = 5;
#endif

} // namespace x64
