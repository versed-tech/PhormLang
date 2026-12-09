#pragma once

#include <inphorm/ir_ops.h>

#include <transphorm/ISymbol.h>

#include <cstdint>
#include <array>
#include <vector>
#include <chrono>
#include <unordered_map>
#include <iostream>
#include <cstdlib>

// High-resolution timing
#ifdef _WIN32
#include <intrin.h>
inline uint64_t rdtsc() { return __rdtsc(); }
#else
inline uint64_t rdtsc() {
    uint32_t lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}
#endif

// Global profiling flag. Set from kProfile in main() after FlagRegistry::init()
// (a flag can't be read at static-init time). A PLAIN global -- not a per-call
// flag read -- because it's checked per-instruction in the interpreter hot loop
// (PROFILE_INSTR_* below), where a bare load is the documented near-zero gate.
inline bool g_profiling_enabled = false;

/**
 * ExecutionStats - Lightweight profiling for the Phorm interpreter
 *
 * Enable via environment variable:
 *   PHORM_PROFILE=1           Enable profiling
 *   PHORM_PROFILE_OUTPUT=file Output to file (default: stdout)
 */
class ExecutionStats {
public:
    struct OpStats {
        uint64_t count = 0;
        uint64_t cycles = 0;
    };

    struct FunctionStats {
        uint64_t callCount = 0;
        uint64_t totalCycles = 0;
        uint64_t selfCycles = 0;
    };

    struct CallEdge {
        uint64_t count = 0;
        uint64_t totalCycles = 0;
    };

private:
    static const char* s_outputPath;

    // Per-opcode statistics, indexed by Op: runtime-registered ops included
    std::array<OpStats, MAX_OPS> opStats_{};

    // Per-function statistics (indexed by mangled name)
    std::unordered_map<ISymbol, FunctionStats> functionStats_;

    // Call edges: packed (caller_index << 32 | callee_index) -> CallEdge
    std::unordered_map<uint64_t, CallEdge> callEdges_;

    // Allocation tracking
    uint64_t heapAllocCount_ = 0;
    uint64_t heapAllocBytes_ = 0;
    uint64_t stackAllocCount_ = 0;
    uint64_t stackAllocBytes_ = 0;

    // Timing
    uint64_t totalCycles_ = 0;
    std::chrono::high_resolution_clock::time_point startTime_;

    // Current function call tracking (for nested timing)
    struct CallFrame {
        ISymbol name;
        uint64_t startCycles;
        uint64_t childCycles = 0;  // cycles spent in child calls
    };
    std::vector<CallFrame> callStack_;

    static std::string formatBytes(uint64_t bytes);
    static uint64_t packEdgeKey(ISymbol caller, ISymbol callee) {
        return (static_cast<uint64_t>(caller.index()) << 32) | callee.index();
    }

    void reportCallTree(std::ostream& out);

public:
    static void initialize();

    void start();
    void stop();

    // Record instruction execution (just count)
    void recordInstruction(Op op) {
        opStats_[static_cast<size_t>(op)].count++;
    }

    // Record instruction with explicit cycle count
    void recordInstructionCycles(Op op, uint64_t cycles);

    // Record function entry (by mangled name)
    void enterFunction(ISymbol name);

    // Record function exit (by mangled name)
    void exitFunction(ISymbol name);

    // Record heap allocation
    void recordHeapAlloc(size_t bytes);

    // Record stack allocation
    void recordStackAlloc(size_t bytes);

    // Generate profiling report
    void report();
};

// Global stats instance
inline ExecutionStats g_stats;

// Compile-time profiling control:
//   PHORM_DISABLE_PROFILE  - define to compile out all profiling (zero overhead)
//   Otherwise, profiling code is present but only active when PHORM_PROFILE=1 at runtime
#ifdef PHORM_DISABLE_PROFILE

#define PROFILE_START()       ((void)0)
#define PROFILE_END(op)       ((void)0)
#define PROFILE_ENTER(name)   ((void)0)
#define PROFILE_EXIT(name)    ((void)0)

#else

#define PROFILE_START() \
    uint64_t _profile_start = g_profiling_enabled ? rdtsc() : 0

#define PROFILE_END(op) \
    if (g_profiling_enabled) g_stats.recordInstructionCycles(op, rdtsc() - _profile_start)

#define PROFILE_ENTER(name) \
    if (g_profiling_enabled) g_stats.enterFunction(name)

#define PROFILE_EXIT(name) \
    if (g_profiling_enabled) g_stats.exitFunction(name)

#endif
