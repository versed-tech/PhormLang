#pragma once

#include <platphorm/small_vector.h>

#include <transphorm/ir_instruction.h>   // ReturnPoint (static IR metadata; ctx.returnPoints holds it by value)

#include <vector>
#include <deque>
#include <cstdint>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <random>
#include <cmath>
#include <stdexcept>
#include <string>
#include <algorithm>  // for std::swap
#include <iostream>
#include <cstdlib>

#ifdef _MSC_VER
#include <intrin.h>  // for _umul128
#pragma warning(push)
#pragma warning(disable: 4996)  // getenv deprecation warning
#endif

#ifdef _MSC_VER
#pragma warning(pop)
#endif

// Deep debug output for call stack / instruction tracing. Compiled out by
// default — enable by building with -DPHORM_DEEP_DEBUG so there's zero
// runtime cost when disabled (and no dead branch in the dispatch loop).
#ifdef PHORM_DEEP_DEBUG
#define DEEP_LOG(x) \
    do { \
        std::cerr << "[DEEP] " << x << std::endl << std::flush; \
    } while(0)
#else
#define DEEP_LOG(x) ((void)0)
#endif

// Forward declarations
struct BasicBlock;
struct Function;

// ReturnPoint is in ir_instruction.h (it is static IR metadata, stored program-lifetime
// in Function::returnPoints -- see the comment there).

// x64 register definitions and calling conventions
#include <inphorm/x64_regs.h>

/**
 * StackConfig - Configuration constants for stack layout
 */
namespace StackConfig {
    // Default stack size (like OS thread stack)
    static constexpr size_t DEFAULT_STACK_SIZE = 1024 * 1024;  // 1MB default stack

    // Stack alignment requirement (x64 ABI)
    static constexpr size_t STACK_ALIGNMENT = 16;
}


/**
 * GPReg - General purpose register with x86-64 size semantics.
 *
 * Mirrors real x86-64 behavior:
 *   - 64-bit write (operator=): sets all 64 bits
 *   - 32-bit write (set32):     sets lower 32, zeros upper 32 (zero-extend)
 *   - 16-bit write (set16):     sets lower 16, preserves upper 48
 *   -  8-bit write (set8):      sets lower 8,  preserves upper 56
 *
 * Implicit conversion to int64_t allows most existing code to compile unchanged.
 * Use set32/set16/set8 at sites where the operand size matters (e.g., CALL
 * return values for sub-64-bit types) so the interpreter faithfully reproduces
 * real CPU behavior and catches sign/zero-extension bugs that affect JIT.
 */
struct GPReg {
    int64_t val = 0;

    // Implicit read as int64_t (most existing code unchanged)
    operator int64_t() const { return val; }

    // Default write is 64-bit (most existing code unchanged)
    GPReg& operator=(int64_t v) { val = v; return *this; }

    // Compound assignment operators (64-bit, matching default behavior)
    GPReg& operator+=(int64_t v) { val += v; return *this; }
    GPReg& operator-=(int64_t v) { val -= v; return *this; }
    GPReg& operator*=(int64_t v) { val *= v; return *this; }
    GPReg& operator/=(int64_t v) { val /= v; return *this; }
    GPReg& operator%=(int64_t v) { val %= v; return *this; }
    GPReg& operator&=(int64_t v) { val &= v; return *this; }
    GPReg& operator|=(int64_t v) { val |= v; return *this; }
    GPReg& operator^=(int64_t v) { val ^= v; return *this; }
    GPReg& operator<<=(int64_t v) { val <<= v; return *this; }
    GPReg& operator>>=(int64_t v) { val >>= v; return *this; }
    GPReg& operator++() { ++val; return *this; }
    GPReg  operator++(int) { GPReg old{val}; ++val; return old; }
    GPReg& operator--() { --val; return *this; }
    GPReg  operator--(int) { GPReg old{val}; --val; return old; }

    // Size-aware writes mirroring x86-64 behavior
    void set32(int32_t v) { val = static_cast<uint32_t>(v); }  // zero-extend to 64
    void set16(int16_t v) { val = (val & ~0xFFFF) | (v & 0xFFFF); }  // preserve upper
    void set8(int8_t v) { val = (val & ~0xFF) | (v & 0xFF); }      // preserve upper

    // Explicit sized reads
    int32_t i32() const { return static_cast<int32_t>(val); }
    int16_t i16() const { return static_cast<int16_t>(val); }
    int8_t  i8()  const { return static_cast<int8_t>(val); }
};

/**
 * VectorReg - one vector register, the whole zmm
 *
 * Models x86-64 register aliasing: an xmm is the low 128 bits, a ymm the low 256, of a
 * 512-bit zmm. An operation of width 16, 32 or 64 reads and writes the low bytes of it.
 *
 * Access patterns:
 *   vec[r].d[0], vec[r].d[1]     - XMM as 2 doubles (ADDSD, MOVAPD)
 *   vec[r].d[0..3]               - YMM as 4 doubles (VADDPD)
 *   vec[r].f[0..15]              - ZMM as 16 floats
 *   vec[r].lane<T>(i)            - lane i of any element type (the width-generic cases)
 */
union VectorReg {
    double d[8];
    float f[16];
    int64_t i64[8];
    int32_t i32[16];
    int16_t i16[32];
    int8_t  i8 [64];

    // Lane i as a T (i * sizeof(T) bytes in), read or written as bytes.
    template <typename T> T lane(int i) const {
        T x;
        std::memcpy(&x, i8 + i * static_cast<int>(sizeof(T)), sizeof(T));
        return x;
    }
    template <typename T> void setLane(int i, T x) {
        std::memcpy(i8 + i * static_cast<int>(sizeof(T)), &x, sizeof(T));
    }
};

/**
 * x86-64 RFLAGS - Condition flags for CMP/Jcc instructions
 *
 * Mirrors x86-64 flags register semantics for direct JIT translation:
 * - ZF (Zero Flag): Result was zero
 * - SF (Sign Flag): Result was negative (high bit set)
 * - OF (Overflow Flag): Signed overflow occurred
 * - CF (Carry Flag): Unsigned overflow/borrow occurred
 * - PF (Parity Flag): For floating-point unordered comparisons
 */
struct RFlags {
    ~RFlags() = default;  // Explicit for proper exception unwinding

    bool ZF = false;  // Zero flag
    bool SF = false;  // Sign flag
    bool OF = false;  // Overflow flag
    bool CF = false;  // Carry flag
    bool PF = false;  // Parity flag (for FP unordered)

    void clear() {
        ZF = SF = OF = CF = PF = false;
    }
};

/**
 * CPUState - Register file for a virtual CPU
 *
 * Models a physical CPU's register file: one set of GPR + XMM + FLAGS.
 * Lives in ExecutionContext (one per virtual thread of execution).
 * In JIT/AOT, maps directly to the physical register file.
 *
 * Context switching (coroutine yield/resume, actor scheduling) saves/restores
 * this state via CONTEXT_SAVE/CONTEXT_RESTORE/CONTEXT_SWITCH instructions.
 */
struct CPUState {
    GPReg gpr[16] = {};                    // General-purpose registers (RAX..R15)
    alignas(64) VectorReg vec[32] = {};      // Vector registers (ZMM0..ZMM31; xmm / ymm their low bytes)
    uint64_t k[8] = {};                      // Opmask registers (K0..K7)
    RFlags flags;                             // Condition flags (ZF, SF, OF, CF, PF)

    void clear() {
        for (GPReg& r : gpr) r.val = 0;
        std::memset(vec, 0, sizeof(vec));
        std::memset(k, 0, sizeof(k));
        flags.clear();
    }
};

/**
 * CallStack - Contiguous stack buffer (like OS thread stack)
 *
 * This is just a memory buffer for RSP to use. Stack grows downward from
 * high addresses to low addresses. RSP points into this buffer.
 *
 * Real x86-64 semantics:
 * - CALL pushes return info, jumps to callee
 * - Function prologue: PUSH RBP; MOV RBP, RSP; SUB RSP, N
 * - Function epilogue: MOV RSP, RBP; POP RBP
 * - RET pops return info, jumps back
 *
 * No StackFrame objects - everything lives on the stack via RSP/RBP.
 */
// The interpreter's stack overflow, its own type so an actor that dies of it is classified
// ExitReason::StackOverflow rather than as a generic exception.
struct InterpStackOverflow : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CallStack {
    ~CallStack() = default;
    CallStack(const CallStack&) = delete;
    CallStack& operator=(const CallStack&) = delete;
    CallStack(CallStack&&) = default;
    CallStack& operator=(CallStack&&) = default;

    std::unique_ptr<char[]> buffer_;
    char* stackTop_;      // High address (RSP starts here)
    char* stackEnd_;      // Low address (overflow limit)

    explicit CallStack(size_t size) {
        buffer_ = std::make_unique<char[]>(size);
        stackEnd_ = buffer_.get();
        stackTop_ = stackEnd_ + size;
        // Poison with non-zero so latent "uninitialized stack slot" IR bugs
        // surface in interpreter mode instead of being masked by heap's
        // first-touch zeroing. Matches JIT/OS-stack garbage behavior.
        // TODO: remove once all drop-elab uninitialized-slot bugs are fixed.
        std::memset(buffer_.get(), 0xCC, size);
    }

    // Get initial RSP value (top of stack, aligned)
    int64_t initialRSP() const {
        // Align down to 16 bytes
        uintptr_t top = reinterpret_cast<uintptr_t>(stackTop_);
        return static_cast<int64_t>(top & ~uintptr_t(15));
    }

    // Check if RSP is still within bounds
    bool checkOverflow(int64_t rsp) const {
        char* ptr = reinterpret_cast<char*>(rsp);
        return ptr >= stackEnd_ && ptr <= stackTop_;
    }

    // Throws InterpStackOverflow, naming the instruction `where`, when RSP has left this stack.
    void requireInBounds(int64_t rsp, const char* where) const {
        if (!checkOverflow(rsp)) throw InterpStackOverflow(std::string("Stack overflow in ") + where);
    }

    // Check with specific amount to be subtracted
    bool checkOverflow(int64_t rsp, size_t bytesNeeded) const {
        char* ptr = reinterpret_cast<char*>(rsp - static_cast<int64_t>(bytesNeeded));
        return ptr >= stackEnd_;
    }
};

/**
 * ExecutionContext - Per-thread execution state
 *
 * Contains all state needed to execute instructions:
 * - CPU state (registers + flags) - one register file per virtual CPU
 * - Stack buffer for RSP to use
 * - Program counter and instruction index
 *
 * Main thread uses Interpreter::mainCtx_
 * Each coroutine has its own context (cpu + stack saved on yield)
 * Each actor has its own context
 *
 * Stack layout (managed by RSP/RBP, not by interpreter):
 *   [return info]     <- pushed by CALL (returnBlock, returnInstrIdx, returnFunc)
 *   [saved RBP]       <- pushed by prologue
 *   [callee-saved]    <- pushed by prologue if needed
 *   [locals]          <- allocated by SUB RSP, N
 *   RSP ->
 */
struct ExecutionContext {
    ~ExecutionContext() = default;
    ExecutionContext(const ExecutionContext&) = delete;
    ExecutionContext& operator=(const ExecutionContext&) = delete;
    ExecutionContext(ExecutionContext&&) = default;
    ExecutionContext& operator=(ExecutionContext&&) = default;

    CPUState cpu;           // Register file (GPR + VEC + FLAGS)
    // The size is stated HERE rather than defaulted inside CallStack: this is
    // the one place an interpreter stack gets sized, so the member initializer
    // is where a reader should find the number.
    CallStack callStack{StackConfig::DEFAULT_STACK_SIZE};  // Stack buffer for RSP
    BasicBlock* pc = nullptr;
    size_t instrIndex = 0;
    Function* currentFunction = nullptr;
    int64_t returnValue = 0;  // Main function's return value (RAX at final RET)
    // The interpreted CALLs this context is inside, outermost first: each one's return point,
    // which names the caller and where it resumes (program-lifetime, so always readable).
    // Pushed by CALL, popped by a non-sentinel RETURN. The Phorm call stack a crash dump or a
    // live diagnostic prints, exact at any opt level: walking the stack instead needs the
    // frame's geometry, which a frameless (-O1/-O2) frame does not record.
    std::vector<const ReturnPoint*> callChain;

    // NO per-context return-point table. Return points live on the Function
    // (`Function::returnPoints`, built by buildFunctionReturnPoints) and are
    // shared read-only by every context. A per-context table cannot survive
    // threads: every spawned thread gets a fresh context, so each would re-stamp
    // the SHARED `instr.returnPoint` into its own table, and another thread's
    // in-flight CALL would resume through a pointer that died with that context.

    ExecutionContext() = default;

    // Initialize RSP to top of stack (call before running any code)
    void initializeStack() {
        cpu.gpr[x64::RSP] = callStack.initialRSP();
    }

};
