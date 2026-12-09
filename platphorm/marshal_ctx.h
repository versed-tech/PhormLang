#pragma once

// ============================================================================
// MarshalCtx — the interpreter->JIT call block
// ============================================================================
//
// FIELD ORDER IS THE ABI. The marshal stub loads and stores these by LITERAL
// DISPLACEMENT, so a reorder, an insertion, or a change of width is a miscompile that
// no type error catches. The offsets in the comments are the contract.
//
// `generateMarshalStub` emits the code that consumes it; `Interpreter::callJitCode` and
// `phorm_actor_entry` fill it.

#include <cstdint>

#ifdef _WIN32
// Win64: one positional 4-slot arg model. regArgs[i] -> RCX/RDX/R8/R9[i]
// (GPR) or XMM0-3[i] (FP, per xmmMask bit i); 5th+ args on the stack.
struct MarshalCtx {
    void* fn;                   // JIT function pointer to call        (+0)
    int64_t regArgs[4];         // Register args (GPR or XMM bit-cast) (+8)
    uint32_t xmmMask;           // Bit i set = regArgs[i] is XMM       (+40)
    uint32_t fpReturn;          // Non-zero = return value in XMM0      (+44)
    int64_t* overflowArgs;      // Pointer to overflow args (5th+)      (+48)
    uint32_t numOverflow;       // Number of overflow args              (+56)
    uint32_t isVariadic;        // Non-zero = variadic call (mirror XMM to GPR) (+60)
};
#else
// SysV: int and FP args occupy INDEPENDENT classified sequences (see
// x64::abiClassifyArgs). gpr[0..numGpr) -> RDI,RSI,RDX,RCX,R8,R9;
// xmm[0..numXmm) -> XMM0..7. Populated by Interpreter::callJitCode, consumed
// by generateMarshalStub's SysV distributor. Offsets are load-bearing: the
// stub reads them by literal displacement. Overflow (numStack>0) is not
// populated (cc_lowering rejects >6-arg SysV calls), so stackArgs stays null.
struct MarshalCtx {
    void*    fn;          // +0    target function pointer
    int64_t  gpr[6];      // +8    classified integer args -> RDI,RSI,RDX,RCX,R8,R9
    int64_t  xmm[8];      // +56   classified FP args (bit-cast) -> XMM0..7
    int64_t* stackArgs;   // +120  overflow args (source order), or null
    uint32_t numStack;    // +128  count of overflow args (always 0)
    uint32_t numGpr;      // +132  integer regs used (0..6)
    uint32_t numXmm;      // +136  FP regs used (0..8); also AL for a variadic call
    uint32_t fpReturn;    // +140  non-zero = return value in XMM0

    // The full return-register set, written by the stub straight after the
    // call. OUTPUTS, not inputs.
    //
    // A C caller of the stub sees one int64_t, which is RAX alone; a SysV
    // aggregate of 9..16 bytes returns in a PAIR, so the second half would
    // otherwise be unobservable and the interpreter would read a stale
    // emulated register for it. Offsets are load-bearing -- the stub stores
    // by literal displacement.
    int64_t  retGpr[2];   // +144  RAX, RDX
    int64_t  retXmm[2];   // +160  XMM0, XMM1 (low 64 bits)
};
#endif
