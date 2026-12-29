#pragma once

// ============================================================================
// conphorm Test Tools - IRGen Specific
// ============================================================================
//
// Simplified tools for IRGen tests. Uses phorm::Runtime from phorm_runtime.h.

#include <inphorm/vreg.h>   // VReg (mintGprs)

#include <transphorm/ISymbol.h>
#include <transphorm/opt_level.h>
#include <transphorm/Strng.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>   // testTempDir
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>

enum class Op : uint16_t;        // inphorm/ir_ops.h
struct IR;            // ir_core.h -- every helper takes it by pointer / reference
struct Function;      // ir_core.h
struct Instruction;   // ir_instruction.h
struct TypeInfo;      // type_info.h -- returned by pointer
struct Runtime;   // phorm_runtime.h -- taken by reference only
struct Program;   // ast.h -- returned by unique_ptr, destroyed in tools.cpp
struct CFG;       // cfg/cfg.h -- returned by unique_ptr; a test that holds one includes cfg.h
struct CFGBlock;  // cfg/cfg.h -- returned by pointer
class AnalysisManager;   // cfg/analysis.h -- taken by reference
struct BasicBlock;   // basic_block.h -- handed over by unique_ptr*
struct CpuidWords;   // platphorm/cpu_features.h -- returned by value; a caller includes it

// Synthetic CPUs for the CPU-detection and target-ISA tests ([cpu_features], [target_isa]),
// their bits written from the Intel SDM's CPUID table and the AMD APM, not read from the
// detection table, so a wrong row fails a test.
constexpr uint32_t cpuTestBit(int n) { return 1u << n; }
// leaf 1 EAX from its fields.
constexpr uint32_t cpuTestLeaf1Eax(uint32_t extFamily, uint32_t extModel, uint32_t baseFamily,
                                   uint32_t baseModel, uint32_t stepping) {
    return (extFamily << 20) | (extModel << 16) | (baseFamily << 8) | (baseModel << 4) | stepping;
}
// A CPU with every v3 feature, the OS saving SSE and YMM state.
CpuidWords cpuTestV3Words(const char* vendor, uint32_t l1Eax);
// The same plus AVX512F/DQ/CD/BW/VL, the OS saving opmask and ZMM state.
CpuidWords cpuTestV4Words(const char* vendor, uint32_t l1Eax);

// Test optimization level for IRGen tests
// Set via -O0, -O1, -O2 command line flags
extern OptLevel g_testOptLevel;

// Whether a compile at g_testOptLevel uses the SSA allocator: always at -O1 and up, at -O0 only
// with ssa-regalloc=1 (legacy linear-scan is the -O0 default). The flag alone is not the answer:
// it reads false at -O2, where SSA runs regardless.
bool testUsesSsaRegalloc();

// Whether a compile at g_testOptLevel auto-inlines: not at -O0, never under no-inline.
bool testAutoInlines();

// The `string` module's string type, by ordinary unqualified lookup.
//
// There is no builtin slot for it: `string` is a module-defined struct like any
// other, and the compiler holds no pointer to it. Tests that need to NAME the
// type (a DROP's type id, an enum payload, a global) resolve it the same way
// user code does. Returns nullptr when the string module was never loaded,
// which is a real state and not an error.
[[nodiscard]] const TypeInfo* stringTypeOf(Runtime& rt);

// `source`'s code exactly as `phorm --flag dump-code=<kind>` prints it (kind "ir", "asm" or
// "bytes"): Runtime::run's own compile at this process's level, main not run. A failed
// compile returns "ERROR:\n" followed by the error diagnostics.
[[nodiscard]] std::string codeDumpOf(const std::string& source, const char* kind);
// The same with `searchPath` added to the module search path, for a source that imports a
// module the test compiled (compileModuleFromSource into testTempDir()). Empty adds none.
[[nodiscard]] std::string codeDumpOf(const std::string& source, const char* kind,
                                     const std::string& searchPath);
// The same dump with the imported modules' functions too (`blas.dasum@...`).
[[nodiscard]] std::string codeDumpWithImportsOf(const std::string& source, const char* kind);

// The asm dump of `src`, after REQUIRING a run of it to return 0. Two compiles: a dump
// request returns once the code is placed, without running main, so a `0` from the dumping
// run says nothing about what the program computes.
[[nodiscard]] std::string asmOfZeroExit(const std::string& src);

// One function's listing out of such a dump: from its `===== <prefix>` banner up to the
// next banner. Empty when the dump has no such function.
[[nodiscard]] std::string functionAsm(const std::string& dump, const char* prefix);

// How many times `needle` occurs in `text` (overlapping occurrences count).
[[nodiscard]] size_t countOf(const std::string& text, const char* needle);

// The calls in a listing that go through a pointer: a `call <register>` line that names no
// callee. A call to a known function names it (`name=...`) whether it is a direct rel32 or goes
// through the function's dispatch table slot (no-direct-call).
[[nodiscard]] size_t pointerCallsIn(const std::string& listing);

// A listing test written per target: its body runs only in a process
// whose target is x86-64-v`level` (targetIsa, fixed at startup); in any other the case passes
// with a note naming the level that runs it. A test with a v3 and a v4 case calls this first.
[[nodiscard]] bool runsAtLevel(int level);

// The same for the vector width: a test whose listing or VF depends on
// the vectorizers' width runs its body only where targetIsa().vectorBits is `bits` (256 at v3 and
// v4/256, 512 at v4/512), with a `(512)` case beside the 256 one.
[[nodiscard]] bool runsAtVectorBits(int bits);

// The lanes of `elemBytes`-byte elements in the vectorizers' vector on this target: the VF a
// widened element-wise map has (4 doubles at 256 bits, 8 at 512).
[[nodiscard]] int targetLanes(int elemBytes);

// The register name of the vectorizers' vector on this target, "ymm" or "zmm": for a check that a
// loop was widened at all, not for one about the width (that one is a 256 / 512 pair of cases).
[[nodiscard]] const char* targetVecReg();

// The packed products in a listing at the vectorizers' width, fused or not: `vfmadd231<sfx>` plus
// `vmul<sfx>` on a ymm, or a zmm at 512 bits (`sfx` "ps" or "pd"). Whether a product fuses with its
// accumulation is fp-contract's call (a loop needs enough independent chains), so a test about the
// lanes being vectorized counts both.
[[nodiscard]] size_t vectorProductsIn(const std::string& listing, const char* sfx);

// How many times an operation occurs in a listing at x86-64-v`level`: `vexForm` (a mnemonic
// with its operand prefix, "vpor ymm"), and at v4 its EVEX spelling `evexForm` ("vporq ymm")
// too. At v4 one operation prints either way, by the registers the allocator gave it (EVEX
// when one is 16..31), so a test of the code's structure counts both.
[[nodiscard]] size_t countOpAt(int level, const std::string& text, const char* vexForm, const char* evexForm);

// The lines of a function listing inside an INNERMOST loop, in order: each span from a label
// through the backward jump to it (the laid-out listing), holding no other such span.
[[nodiscard]] std::string innermostLoopLines(const std::string& fnAsm);

// ============================================================================
// IR Inspection Utilities
// ============================================================================

// Check if IR contains a CALL to the specified function
[[nodiscard]] bool hasCall(const IR& ir, ISymbol funcName);

// Check if IR contains a specific opcode
[[nodiscard]] bool hasOp(const IR& ir, Op op);

// Check if main function's IR contains a CALL to the specified function
[[nodiscard]] bool mainHasCall(const IR& ir, ISymbol funcName);

// Check if main function's IR contains a specific opcode
[[nodiscard]] bool mainHasOp(const IR& ir, Op op);

// Count occurrences of a CALL to the specified function
[[nodiscard]] size_t countCalls(const IR& ir, ISymbol funcName);

// Count occurrences of a specific opcode
[[nodiscard]] size_t countOps(const IR& ir, Op op);

// Find first instruction matching predicate, returns nullptr if not found
[[nodiscard]] const Instruction* findInstr(const IR& ir, std::function<bool(const Instruction&)> predicate);

// Iterate over all instructions in IR
void forEachInstr(const IR& ir, std::function<void(const Instruction&)> callback);

// ============================================================================
// Per-Function IR Inspection
// ============================================================================

// Find a function by base name prefix (e.g., "wrapper" matches "wrapper@void")
[[nodiscard]] Function* findFunctionByName(IR* ir, const char* baseName);

// Check if a specific function contains a CALL to the named callee
[[nodiscard]] bool functionHasCall(Function* func, const char* callee);

// ============================================================================
// Trace Capture Helpers - Count EXECUTED instructions (not just IR sites)
// ============================================================================

// Execute IR with tracing and capture the trace output
[[nodiscard]] std::string executeWithTrace(IR& ir);

// Count executed instructions matching a pattern in trace output using regex
[[nodiscard]] int countExecutedPattern(const std::string& trace, const std::string& pattern);

// Execute `ir` with tracing and count the heap buffers it freed: how many owners were dropped,
// when each holds one. Every form of a drop runs the free -- a DROP, its destructor call, or the
// destructor's body expanded in place, which executes no drop instruction.
[[nodiscard]] int executedFreeCount(IR& ir);

// The type a drop site destroys, or null when `in` is not a drop site. A drop has two forms:
// a DROP instruction before expandDropsToCalls, and the CALL of the type's destructor that
// replaces it (FLAG_DROP_CALL) after. Tests ask this rather than the op, so each asserts the
// drop at whichever point it inspects the IR.
[[nodiscard]] const TypeInfo* droppedType(const Instruction& in);
// Whether `in` is a drop site, in either form.
[[nodiscard]] bool isDropSite(const Instruction& in);
// Count executed drops of the type spelled `typeName` (e.g. "umap<int,int>"), in either form.
[[nodiscard]] int countExecutedDropsOf(const std::string& trace, const std::string& typeName);

// Count executed SCOPE_BEGIN instructions in trace output
[[nodiscard]] int countExecutedScopeBegin(const std::string& trace);

// Count executed SCOPE_END instructions in trace output
[[nodiscard]] int countExecutedScopeEnd(const std::string& trace);

// ============================================================================
// CFG Test Helpers
// ============================================================================

// Parse `source` on `rt` the way run() front-ends it: the program's imports are compiled and
// loaded into `rt` first (Runtime::parse alone loads no modules).
// Defined in tools.cpp: destroying the returned Program needs ast.h, which this header
// (included by every test) does not pull in.
[[nodiscard]] std::unique_ptr<Program> parseProgram(Runtime& rt, const Strng& source,
                                                    const std::string& sourceName,
                                                    ISymbol moduleName);

// Every diagnostic `rt` holds, any severity, one message per line.
[[nodiscard]] std::string allDiagnostics(Runtime& rt);

// Whether `all` (diagnostics text) contains `text`; on a miss the next assertion shows `all`.
[[nodiscard]] bool diagnosticsHave(const std::string& all, const char* text);

// Parse `source` on `rt` (parseProgram, REQUIREd to parse) and type-check it; the verdict is in
// rt.diag.
void typeCheckProgram(Runtime& rt, const Strng& source);

// Each of `bodies` type-checked (typeCheckProgram, each on its own Runtime) after `prelude` and
// before an empty `main`: REQUIREd to have errors when `refused`, none otherwise; INFO names the
// body that fails.
void requireTypeChecks(std::initializer_list<const char*> bodies, const char* prelude, bool refused);

// Compile `source` to un-pipelined IR on `rt` at the suite's opt level. The IR is owned by `rt`.
[[nodiscard]] IR* generateTestIR(Runtime& rt, const char* source);

// `source` runs (on its own Runtime) and returns 0 -- REQUIREd -- then its IR, generated on `irRt`,
// which owns it: a decision a test reads from the IR, on a program shown to compute the right answer.
[[nodiscard]] IR* runZeroThenIR(Runtime& irRt, const char* source);

// REQUIREs `ir` (from generateTestIR), runs the optimization pipeline on it at the suite's
// opt level, and REQUIREs its main function.
void runTestPipeline(Runtime& rt, IR* ir);

// Build CFG for main function from source (no pipeline — raw IR for analysis testing)
[[nodiscard]] std::unique_ptr<CFG> buildCFGForMain(Runtime& rt, const char* source);

// Build CFG for a named function. `funcName` may be either the full mangled
// name (e.g. "factorial@int@int->int") or just the unmangled name (e.g.
// "factorial") — in the latter case the first function whose mangle starts
// with "<funcName>@" is returned. The unmangled form is the recommended
// shape for tests so they don't have to track changes to the mangle format.
[[nodiscard]] std::unique_ptr<CFG> buildCFGForFunction(Runtime& rt, const char* source, const char* funcName);

// The CFG of `funcName` (in `source`) after the O2 pipeline, its loops found again on the code
// the pipeline left.
[[nodiscard]] std::unique_ptr<CFG> cfgAfterO2(Runtime& rt, const char* source, const char* funcName);

// How many instructions `counts` admits in the blocks of `funcName` (in `source`) that lie in
// a loop, after the O2 pipeline: what still runs every iteration, not what was hoisted out.
[[nodiscard]] int instructionsInLoopsAfterO2(const char* source, const char* funcName,
                                             const std::function<bool(const Instruction&)>& counts);

// The repository root, with a trailing '/': derived from this file's build-time path, so it
// holds whatever the working directory and on both toolchains.
[[nodiscard]] std::string repoRoot();

// The contents of the repository file at `relPath` (relative to repoRoot), REQUIREd readable.
[[nodiscard]] std::string readRepoFile(const char* relPath);

// A main summing 0..9 in a counted loop: the smallest program with a loop-carried phi.
extern const char* const kSumLoopMain;

// A main adding two locals: straight-line, no phi, two values live at once.
extern const char* const kStraightLineMain;

// A main summing 0..9 in a `while` loop over two locals: two loop-carried values.
extern const char* const kWhileSumMain;

// A main counting i to 10 in a `while` loop: the smallest loop, one carried value.
extern const char* const kCountToTenMain;

// A main summing 0..9 in a `while` loop that also computes a temp nobody reads: dead code
// in a loop body. Returns 45.
extern const char* const kDeadTempLoopMain;

// A main returning a local initialized to 10: the smallest program with a value.
extern const char* const kReturnLocalMain;

// A main running two nested 5 x 5 `while` loops over i and j, the inner one setting
// `sum = <innerSum>`, and returning sum. "sum + 1" is the smallest loop nest (returns 25).
[[nodiscard]] std::string nestedLoopMain(const char* innerSum);

// A main summing `n` locals a, b, c, ... -- each `argc + i` when `fromArgc` (a parameter,
// so NOT rematerializable: a tight register budget must spill them), else the constant `i`.
[[nodiscard]] std::string sumOfLocalsMain(int n, bool fromArgc);

// A main declaring the constant locals a = 1, b = 2, ... (`n` of them), then running `rest`.
[[nodiscard]] std::string constLocalsMain(int n, const char* rest);

// `cdot4(x, y, n)`: a dot product over four loop-carried FP accumulators, one per lane of a
// 4-wide step, summed pairwise at the end. A function declaration, not a program.
extern const char* const kCdot4Fn;

// A program spawning, `iterations` times, an actor that reads the first of a clone() of a
// two-string array it was handed, then running `waitForIt` on the handle `a`. Returns 0.
[[nodiscard]] std::string spawnClonedStringsProgram(int iterations, const char* waitForIt);

// A main with a two-armed if over a local x (x = 1 or x = 2), returning x: the smallest
// diamond. Returns 2.
extern const char* const kDiamondMain;

// A main totalling `i` for i > 2 and 1 otherwise over `for 0..int(5)`: an if inside a
// loop. Returns 10.
extern const char* const kForIfTotalMain;

// A main mixing an int local and a float one: i = 1, f = 2.5, returning i + int(f).
extern const char* const kIntAndFloatMain;

// `struct Point { int x; int y; }` with a lexicographic `operator <` -- ORDERED, but not
// EQUATABLE without kPointEqualsDecl.
extern const char* const kOrderedPointDecls;

// The memberwise `operator ==` on that Point (and on kHashedPointDecls' Point).
extern const char* const kPointEqualsDecl;

// `struct Point { int x; int y; }` with a `hash` -- HASHABLE once it has kPointEqualsDecl.
extern const char* const kHashedPointDecls;

// A main returning x + 1 for a local x = 5: one value, no copy, one exit. Returns 6.
extern const char* const kXPlusOneMain;

// A main computing x + 5 from a local x: straight-line, one value feeding the next.
extern const char* const kAddFiveMain;

// A main assigning `result` on both arms of an if/else: a diamond with a join.
extern const char* const kIfElseResultMain;

// A main with an if/else inside a while loop: a diamond nested in a loop.
extern const char* const kLoopWithBranchMain;

// SSA construction on `cfg` (Reachability, Dominance first), REQUIREd to validate; null
// passes through.
[[nodiscard]] std::unique_ptr<CFG> constructSsa(Runtime& rt, std::unique_ptr<CFG> cfg);
// The same in place, over `am`, which keeps the analyses for the caller's next step.
void constructSsa(CFG& cfg, AnalysisManager& am);

// REQUIREs that `cfg` is valid SSA, the validator's finding as the failure message.
void requireValidSsa(const CFG& cfg);

// buildCFGForMain, then constructSsa. The input every SSA-level test starts from.
[[nodiscard]] std::unique_ptr<CFG> buildSsaCfg(Runtime& rt, const char* source);

// The CFG of a hand-built Function, with its edges built. REQUIREs that the build succeeds.
[[nodiscard]] std::unique_ptr<CFG> handBuiltCfg(Function& fn);

// A hand-built `int name(int params...)`, its parameters minted first (fn->paramVirtRegs[i]);
// a test mints every other register it names through fn->mintGpr / mintXmm / mintVector.
[[nodiscard]] std::unique_ptr<Function> intFunction(Runtime& rt, const char* name,
                                                    std::initializer_list<const char*> params);

// Mints one 8-byte integer register of `fn` into each of `outs`, in order, so the first
// gets the lowest number (a hand-built test's registers, named as the test's diagram names them).
void mintGprs(Function& fn, std::initializer_list<VReg*> outs);

// Hands `blocks` to `fn` in order, the first as its entry block, and returns handBuiltCfg.
[[nodiscard]] std::unique_ptr<CFG> attachAndBuild(
    Function& fn, std::initializer_list<std::unique_ptr<BasicBlock>*> blocks);

// The CFG block labelled `label`, or nullptr.
[[nodiscard]] CFGBlock* blockNamed(CFG& cfg, const char* label);

// The first reachable block that opens with a PHI (a merge, in SSA), or nullptr.
[[nodiscard]] CFGBlock* firstPhiBlock(CFG& cfg);

// Runs `level`'s pipeline over `cfg` with the verifier collecting, and CHECKs that it found
// nothing; the report is the failure message. Any violation fails, not just one named
// invariant: the checks are sound (cfg/verify.h), so a non-empty report is a miscompile.
void requirePipelineVerifies(Runtime& rt, CFG& cfg, OptLevel level);

// Phi instructions across the CFG's reachable blocks.
[[nodiscard]] size_t countPhis(const CFG& cfg);

// The register-pressure microkernel: `pressure(int n) -> double` holding `nAcc` independent
// double accumulators live across a 0..n loop and summed at return, plus a `main` that calls
// it once. Each is updated as `a_i = a_i + x * (i+1).0`: the per-accumulator multiplier keeps
// copy-prop / CSE from coalescing the live ranges, and the final sum keeps them all live to
// the exit. `pressure` is #noinline so the body a test inspects is the one that runs: called
// once, it would otherwise expand into main and lose its own body.
[[nodiscard]] std::string pressureKernelSource(int nAcc);

// A test that asserts against ONE value of a once-per-process flag runs in its own gate leg
// (tools/run_conphorm.phorm), with the flag in the environment, selected by a hidden tag that
// is its ONLY tag: a family tag such as `[scev]` would pull it into an ordinary run, where it
// cannot pass. Its name ends `(needs PHORM_X=v)`, and its first line is this, which fails at
// once naming the flag and the leg when the process has the other value -- the failure of the
// configuration, never of the code.
void requireLegFlag(const char* flag, int want, const char* leg);

// How laneDotSource sums its lanes after the loop: blas's VERTICAL tree (lane k with lane
// k + lanes/2, then k + lanes/4, ...), or one running sum from lane 0 up.
enum class LaneExit { Tree, InOrder };

// A #noinline dot product of `elem` (double / float) in blas `reduce`'s shape: `lanes`
// (a power of two) partial sums in a `T<lanes>` buffer, the lane loop, the exit sum over
// them, then the tail in order.
// `halfStep`: "" for none; else the keyword -- "while" (a loop that runs zero times or once) or
// "if" -- of one more half-width block into lanes 0..lanes/2-1 between the two, taken when that
// many remain, so the tail is under lanes/2.
// For the SLP and SRA tests that need its accumulator buffer promoted.
[[nodiscard]] std::string laneDotSource(const char* name, const char* elem, int lanes, const char* halfStep,
                                        LaneExit exit);

// A `main` calling the dot product `name` over 200 `elem`s, x[i] = i % 7 and y[i] = 2: 0 when
// it returns their exact sum, 1188.
[[nodiscard]] std::string laneDotMain(const char* name, const char* elem);

// ============================================================================
// Output Capture Helpers - Capture print() output from program execution
// ============================================================================

// Run a program on `rt` and capture stdout (print() output).
// Returns {result, captured_output}. Use for lifecycle tests that verify
// ctor/dtor behavior via print statements instead of global counters.
struct RunResult {
    std::optional<int64_t> value;
    std::string output;
};
[[nodiscard]] RunResult runCaptured(Runtime& rt, const char* source, OptLevel level);

// A program's whole lifetime, measured by the allocation tracker. The Runtime is destroyed --
// and the ProgramImage it retains with it -- and the JIT fiber-stack pools drained before the
// "after" reading, so the delta is what the PROGRAM leaked, not what a live Runtime still holds.
// `error` is the message of an exception run() threw (a panic), empty otherwise. The deltas are
// 0 when the tracker is not compiled in; a non-zero delta dumps the live sites.
struct LeakMeasuredRun {
    std::optional<int64_t> value;
    std::string error;
    int64_t deltaCount = 0;
    int64_t deltaBytes = 0;
};
[[nodiscard]] LeakMeasuredRun runMeasuringLeaks(const Strng& source, OptLevel level);

// Run `source` at the suite's opt level and REQUIRE it returns `expectedReturn` and leaks
// nothing. Always runs the program (so ASan sees it where the tracker is off).
void requireRunsCleanNoLeak(const Strng& source, int64_t expectedReturn);

// The same without the leak check, for race tests whose losing interleaving can
// leak a little: they want crash, leak and pass to stay distinct
// signals, and the leak is reported by the tracker rather than failed here.
void requireRunsClean(const Strng& source, int64_t expectedReturn);

// ============================================================================
// Test scratch directory
// ============================================================================
//
// The same host-global problem the ports below have, in the filesystem. A fixture
// directory named by a FIXED leaf under the system temp directory -- say
// `temp_directory_path() / "phorm_modhas_test"` -- is shared by every process on the
// machine, so two conphorm runs fight over it. Concurrent conphorm configurations
// are independent processes: one's `remove_all` deletes a directory another is
// mid-test in, and a "recompiling a module with changed content" test sees a
// DIFFERENT process's recompile.
//
// testTempDir() answers `<system temp>/phorm_test_<pid>/`, created on first call --
// the same PID-derived isolation allocTestPort uses below, for the same reason. USE
// IT INSTEAD OF `std::filesystem::temp_directory_path()` anywhere in the harness: a
// fixed leaf name underneath it is still unique to this process, so a new fixture is
// isolated without its author having to remember to scope it.
//
// Deliberately NOT a runtime intrinsic and NOT the `fs` module's `temp_dir()`: that
// one is user-facing and must keep answering with the real system temp directory,
// since a Phorm program writing a temp file expects the normal location. This is a
// harness concern only.
[[nodiscard]] const std::filesystem::path& testTempDir();

// `rt` searches `dir` for modules, with the module cache cleared so nothing compiled from
// another test's directory answers an import.
void searchModuleDir(Runtime& rt, const std::filesystem::path& dir);

// Actor preemption counts in tests are calibrated at a budget of 2000 reductions
// (actor-reduction-budget defaults higher). A count scales
// inversely with the budget, so a test sizes its work -- or, where the work cannot grow
// linearly, its threshold -- by this factor, and asserts the same thing whatever the budget is.
int budgetScale();

// Best-effort recursive removal of testTempDir(). Safe to skip entirely -- a crash
// skips it by construction, which is also the case where the contents are worth
// keeping for inspection.
void removeTestTempDir();

// ============================================================================
// Test TCP ports
// ============================================================================
//
// TCP ports are HOST-global, not per-checkout. Fixed port literals therefore
// make the suite unsafe to run twice on one machine: a second conphorm (another
// worktree, another branch, a CI shard) binds the same port, and one process's
// client can connect to the other's listener. The symptom is not a clean bind
// failure but a test whose socket behaves subtly wrong -- a select returning
// Bytes where the test expected a Timeout, say -- which reads as a rare flake in
// whichever suite happens to lose the race.
//
// allocTestPort hands out a port that is free RIGHT NOW and unique within this
// process, from a block of the band this process LEASES by holding the block's
// first port bound for its lifetime. Two conphorm processes therefore never probe
// the same port, which closes the probe-then-listen window between them. A process
// that does not follow the protocol can still take a port, so it is collision-proof
// only among conphorm processes -- which are the ones a gate runs concurrently.
[[nodiscard]] int allocTestPort();

// Substitute the __PORT__ token in a Phorm test source with a real port.
// Tests keep a readable literal-free source and get a fresh port per run.
[[nodiscard]] std::string withPort(const char* source, int port);

// Convenience: allocate a port and substitute it in one step.
[[nodiscard]] std::string withFreshPort(const char* source);

// Same, returning the Strng the test harnesses take, so a socket test reads
// `Strng source = freshPortSource(R"( ... listen(__PORT__) ... )");`.
//
// Use this ONLY when the whole conversation lives in one source. If a C++ peer
// (a client thread dialling TEST_PORT) or a SECOND Phorm source has to reach the
// same port, allocate once with allocTestPort() and pass it to portedSource for
// every participant -- calling freshPortSource twice hands out two DIFFERENT
// ports and the two halves never meet, which presents as the server blocking in
// accept() forever rather than as a clean failure.
[[nodiscard]] Strng freshPortSource(const char* source);

// Substitute a caller-chosen port, for the multi-participant case above.
[[nodiscard]] Strng portedSource(const char* source, int port);

// RAII: the ComptimeDefineRegistry (+ FlagRegistry raw defines) is PROCESS-GLOBAL. Any conphorm test that
// mutates it (clear/defineOne, --define) MUST restore the canonical state on any exit -- normal,
// per-SECTION, or assertion failure -- or a later test that consumes a define (e.g. scanSourceImports'
// `#if (PLATFORM == "Windows")` gate, or the LSP nested compile) sees a polluted registry and
// mis-evaluates. The dtor rebuilds exactly the canonical (host PLATFORM + config/CLI) state. Impl in
// tools.cpp so this header needn't pull in the registry headers.
struct RestoreDefinesOnExit {
    ~RestoreDefinesOnExit();
};

// ============================================================================
// Output capture
// ============================================================================

// RAII capture of stdout / stderr. The harness's single capture type -- but it
// must be told WHICH LAYER to intercept, because the two layers see different
// output and neither subsumes the other:
//
//   Layer::Stream     swaps std::cout / std::cerr's streambuf. Captures writes
//                     through the C++ stream objects: Phorm `print()`, the
//                     interpreter trace, DiagnosticEngine warnings.
//   Layer::Descriptor freopen/dup2 on the underlying file descriptor. Captures
//                     C-level writes -- MACRO_LOG ends in fwrite(stderr),
//                     CFG_DEBUG_PRINT in fprintf -- which bypass the C++ stream
//                     objects entirely and so are invisible to a streambuf swap.
//
// Do NOT "simplify" the C++-stream cases to Descriptor: under `-r xml` Catch2
// has ALREADY redirected std::cout/std::cerr away from the real descriptors
// (that is how it fills <StdOut> in the report), so a descriptor redirect
// captures nothing and the text lands in Catch2's XML instead. That failure is
// invisible in a single-test run (no reporter redirection) and only appears in
// the full gate.
//
// Restores on scope exit including during an exception, so a throwing or
// failing test can never leave the suite's own output diverted.
//
// CAUTION: while a capture is live it also swallows Catch2's own failure
// output. Stop it (call out()/err(), or close the scope) BEFORE asserting, so
// a failure is reported to the console rather than into the captured text.
//
// Not thread-safe and not nestable per layer: one live instance at a time.
class OutputCapture {
public:
    enum Streams { Out = 1, Err = 2, Both = Out | Err };
    enum class Layer { Stream, Descriptor };

    OutputCapture(int streams, Layer layer);
    ~OutputCapture();
    OutputCapture(const OutputCapture&) = delete;
    OutputCapture& operator=(const OutputCapture&) = delete;

    // Stop capturing (idempotent) and return the text written to that stream.
    // Returns empty for a stream this capture was not constructed to cover.
    [[nodiscard]] std::string out();
    [[nodiscard]] std::string err();

private:
    // One captured stream. Stream layer uses buffer/oldBuf; Descriptor layer
    // uses savedFd/path. `text` holds the result once stopped, either way.
    struct Redirect {
        std::ostringstream buffer;
        std::streambuf*    oldBuf = nullptr;
        int                savedFd = -1;
        std::string        path;
        std::string        text;
    };
    void stop();

    Redirect out_;
    Redirect err_;
    int      streams_ = 0;
    Layer    layer_ = Layer::Stream;
};

// ============================================================================
// Module fixtures
// ============================================================================

// Compile a module from a source string via the production path, leaving it
// importable by a subsequent `rt.addModuleSearchPath(testTempDir())` +
// run/typecheck. Returns false if the module failed to compile.
//
// `outputPath` is vestigial (the loader derives the pmod path from the module
// source + opt level); callers still pass it because it is the path their TempFile
// cleanup targets. Pass the SAME opt level the test will run at, so the pmod's
// filename prefix matches what the loader looks up.
//
// The written .phorm is kept alive until process exit: a module is imported as
// a SOURCE-backed unit, so deleting the source inline leaves an orphan pmod the
// store-driven resolve cannot satisfy ("Cannot find module").
[[nodiscard]] bool compileModuleFromSource(const char* source, const char* moduleName,
                                           const std::string& outputPath, OptLevel optLevel);
