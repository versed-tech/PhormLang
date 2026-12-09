#pragma once

#include <inphorm/encoder_instruction.h>  // VReg

#include <cstddef>
#include <cstdio>
#include <string>

// Per-function filter for CFG debug output. The CFG pipeline calls
// setCfgDebugFn() at each per-function entry; cfgDebugActive() is the single
// gate every CFG debug print must consult -- the CFG_DEBUG_* macros AND each
// raw `if (kCfgDebug)` site -- so PHORM_CFG_DEBUG_FN=<substr> (kCfgDebugFn) and
// PHORM_CFG_DEBUG_FN_EXACT=<name,...> (exact names) narrow the whole stream to the
// functions they select. No filter => every function. Thread-local: each worker
// tracks the function it is currently lowering.
void setCfgDebugFn(const char* name);
bool cfgDebugActive();

// Whether either function filter is set (a whole-compile summary prints only without one).
bool cfgDebugFnFiltered();

// cfgDebugActive() and the tag selected by PHORM_CFG_DEBUG_TAG=<tag,...> (no list => every
// tag): the gate of the tagged CFG_DEBUG_* family below, so one pass's trace can be read
// without every other pass's.
bool cfgDebugTagActive(const char* tag);

// Function-filter match that does NOT require kCfgDebug -- for diagnostics with
// their own enable flag (e.g. PHORM_UNROLL_RECOGNIZE) that still want to be
// narrowed to one function via PHORM_CFG_DEBUG_FN. Pass the function name
// directly (the thread-local current-fn is only set while kCfgDebug is on).
bool cfgDebugFnMatches(const char* fnName);

struct CFG;
struct CFGBlock;
struct Instruction;

// The inputs an instruction keeps in callArgs, as a dump shows them: "  args=[v1,v2]", and for a
// PHI " preds=[b3,b4]" aligned with them (arg[p] is the value on the edge from predecessors[p]).
// Empty when there are none. One rendering for the pass dump and the allocator-input dump.
std::string callArgsText(const Instruction& in, const CFGBlock& blk);

// Every reachable instruction's RAW fields (op rd rs1 rs2 imm operand) to stderr, each line
// prefixed `[tag]`, when the function's name contains `fnFilter` (a dump flag's value; empty
// = off). Raw rather than rendered, because these dumps diagnose operand-slot bugs.
void dumpRawIrIfNamed(const CFG& cfg, const char* tag, const std::string& fnFilter);

// ============================================================================
// CFG Debug Output
// ============================================================================
//
// Runtime-configurable debug output for CFG analyses and transforms.
// Enable with PHORM_CFG_DEBUG=1 (or --flag cfg-debug). The gate reads the
// kCfgDebug flag directly -- no wrapper, no local cache (the flag IS the cache).
//
// Usage in analyses/transforms:
//   CFG_DEBUG_PRINT("MyAnalysis", "Processing block %s\n", block->label());
//   CFG_DEBUG_BITVEC("MyAnalysis", "liveIn", bitvec, numVars);
//   CFG_DEBUG_REG("RegAlloc", "Allocated v%d -> r%d\n", virtReg, physReg);

// All CFG debug output goes to stderr (unbuffered) so per-line writes stay
// atomic and never interleave with buffered stdout under `2>&1`. Gate on
// cfgDebugActive() (kCfgDebug + the optional per-function filter), NOT raw
// kCfgDebug, so the function filters narrow every print; the tagged helpers below gate
// on cfgDebugTagActive(name), so PHORM_CFG_DEBUG_TAG narrows them by their tag too.

// Print debug message with analysis/transform name prefix
#define CFG_DEBUG_PRINT(name, fmt, ...) \
    do { \
        if (cfgDebugTagActive(name)) { \
            fprintf(stderr, "[%s] " fmt, name, ##__VA_ARGS__); \
        } \
    } while(0)

// A bounded convergence loop that RAN OUT OF ROUNDS rather than converging.
//
// Gated on its own flag, NOT on cfgDebugActive(), and that is deliberate: the
// question "does any capped loop in the build hit its cap?" has to be askable across
// a whole corpus, and routing it through PHORM_CFG_DEBUG would bury one line per
// function inside a firehose measured in hundreds of megabytes.
//
// A shared helper rather than an fprintf per site because the audit is only
// meaningful if every site reports IDENTICALLY -- a grep for `[CAP]` has to be able
// to speak for the whole class.
//
// Call it AFTER the loop with the counter the loop left behind: `used == cap` is the
// exhaustion test, because every one of these loops `break`s on convergence.
void cfgReportCapExhausted(const char* pass, const char* fnName, int used, int cap);

// Convergence statistics for an UNCAPPED fixpoint: how many sweeps it needed, and how
// many steps its meet operator walked. Same flag as the cap report above because it is
// the same question from the other side -- a capped loop is asked whether it ran out,
// an uncapped one is asked what convergence actually cost -- and one flag means one grep
// covers both.
//
// It exists because "the fixpoint is 85% of the pass" does not say WHICH FACTOR: sweeps
// or meet depth. Those have different fixes. `blocks` is printed alongside so a reader
// can see which of the two is tracking it.
void cfgReportFixpoint(const char* pass, const char* fnName,
                       int sweeps, long long meetSteps, size_t blocks);

// Print a BitVector's set bits
template<typename BitVectorT>
// AN EMPTY SET PRINTS NOTHING. Read an absent label as "empty".
//
// These run per block, per analysis, per pipeline round, and the empty case
// dominates. A line that says a set is empty carries no information the reader
// could act on, while its volume is what makes the surrounding trace unreadable.
//
// The CONTRACT rather than a per-call-site guard: every caller wants the same
// rule, and a guard repeated at each is one someone eventually forgets.
inline void cfg_debug_print_bitvec(const char* name, const char* label,
                                    const BitVectorT& bv, size_t numVars) {
    if (!cfgDebugTagActive(name)) return;
    // Build the whole line, then one write -- a set spanning many bits must
    // never be split by another print landing mid-sequence.
    std::string line = "[";
    line += name; line += "] "; line += label; line += "={";
    bool first = true;
    for (size_t i = 0; i < numVars; ++i) {
        if (bv.test(i)) {
            if (!first) line += ",";
            line += std::to_string(i);
            first = false;
        }
    }
    if (first) return;   // empty set: say nothing
    line += "}\n";
    fputs(line.c_str(), stderr);
}

#define CFG_DEBUG_BITVEC(name, label, bv, numVars) \
    cfg_debug_print_bitvec(name, label, bv, numVars)

// Print register allocation info
#define CFG_DEBUG_REG(name, fmt, ...) \
    do { \
        if (cfgDebugTagActive(name)) { \
            fprintf(stderr, "[%s] " fmt, name, ##__VA_ARGS__); \
        } \
    } while(0)

// Print live interval information
inline void cfg_debug_print_interval(const char* name, VReg virtReg,
                                     size_t start, size_t end, bool crossesCall) {
    if (!cfgDebugTagActive(name)) return;
    fprintf(stderr, "[%s] v%d: [%zu, %zu]%s\n", name, static_cast<int>(virtReg.num()), start, end,
           crossesCall ? " (crosses call)" : "");
}

#define CFG_DEBUG_INTERVAL(name, virtReg, start, end, crossesCall) \
    cfg_debug_print_interval(name, virtReg, start, end, crossesCall)

// Print instruction with register info
inline void cfg_debug_print_instr(const char* name, size_t idx, const char* op,
                                  int8_t rd, int8_t rs1, int8_t rs2) {
    if (!cfgDebugTagActive(name)) return;
    // One line, one write (the rd/rs1/rs2 fragments must stay together).
    std::string line = "[";
    line += name; line += "] ";
    { char buf[32]; std::snprintf(buf, sizeof(buf), "%3zu: ", idx); line += buf; }
    line += op;
    { char buf[64];
      if (rd  >= 0) { std::snprintf(buf, sizeof(buf), " rd=%d",  rd);  line += buf; }
      if (rs1 >= 0) { std::snprintf(buf, sizeof(buf), " rs1=%d", rs1); line += buf; }
      if (rs2 >= 0) { std::snprintf(buf, sizeof(buf), " rs2=%d", rs2); line += buf; } }
    line += "\n";
    fputs(line.c_str(), stderr);
}

#define CFG_DEBUG_INSTR(name, idx, op, rd, rs1, rs2) \
    cfg_debug_print_instr(name, idx, op, rd, rs1, rs2)

// Print spill location
inline void cfg_debug_print_spill(const char* name, VReg virtReg,
                                  int32_t stackOffset, bool isHomespace) {
    if (!cfgDebugTagActive(name)) return;
    fprintf(stderr, "[%s] v%d spilled to [%s%+d]\n", name, static_cast<int>(virtReg.num()),
           isHomespace ? "RBP" : "RSP", stackOffset);
}

#define CFG_DEBUG_SPILL(name, virtReg, stackOffset, isHomespace) \
    cfg_debug_print_spill(name, virtReg, stackOffset, isHomespace)

// Print block header
#define CFG_DEBUG_BLOCK(name, blockLabel) \
    do { \
        if (cfgDebugTagActive(name)) { \
            fprintf(stderr, "[%s] === Block: %s ===\n", name, blockLabel); \
        } \
    } while(0)

// Print function header. Every pass calls this at its per-function entry, so
// it doubles as the filter hook: register the current function name (whenever
// CFG debug is enabled, regardless of the filter, so cfgDebugActive() can then
// decide whether THIS function matches) before printing the header.
#define CFG_DEBUG_FUNC(name, funcName) \
    do { \
        if (kCfgDebug) { \
            setCfgDebugFn(funcName); \
            if (cfgDebugTagActive(name)) \
                fprintf(stderr, "[%s] ======== Function: %s ========\n", name, funcName); \
        } \
    } while(0)
