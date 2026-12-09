#pragma once

#include <string>
#include <vector>

struct CFG;
struct CFGBlock;
struct MemoryLocation;
struct EscapeInfo;
class AnalysisManager;

// ============================================================================
// PHORM_VERIFY — compiler self-verification
// ============================================================================
//
// A battery of IR invariant checks run after pipeline passes. Unlike
// CFG_DEBUG tracing (which prints), verification COLLECTS structured
// violations so a caller — the `_compile_verify` intrinsic that the
// Phorm-hosted lab drives — can return them as data.
//
// Enable in two ways:
//   * env `PHORM_VERIFY=1`  — checks run for every compilation, printing a
//     `[VERIFY]` line per violation (handy under conphorm / the suite).
//   * `phorm_verify::begin()` / `end()` around a compile — activates the
//     collector programmatically; `results()` / `formatReport()` read it.
//     This is what the intrinsic uses so the report is returned, not printed.
//
// A violation is a (stage, function, location, invariant, detail) tuple:
// "which pass/stage, in which function, at which instruction, broke which
// invariant, and how". Checks should be SOUND (no false positives) so a
// non-empty report always means a real miscompile.

struct VerifyViolation {
    std::string stage;       // e.g. "post-cc_lowering"
    std::string function;    // mangled function name
    std::string location;    // e.g. "while.body[18]"
    std::string invariant;   // e.g. "no-clobbered-use"
    std::string detail;      // human-readable specifics
};

namespace phorm_verify {

// True if checks should run (env PHORM_VERIFY set, OR a begin()/end() scope
// is active).
bool enabled();

// Programmatic activation: clears the collector and turns checks on until
// end(). Used by the _compile_verify intrinsic.
void begin();
void end();

// Name whoever is running, so a finding can be traced back to it. A finding names
// the FUNCTION, which in a suite run locates nothing: `main` is the entry point of
// hundreds of conphorm snippets, so attributing one meant bisecting by tag.
// conphorm sets this per test case; leave it unset and the output is unchanged.
void setContext(const std::string& ctx);

// Record a violation (no-op when !enabled()). Also emits a `[VERIFY]` line
// when the env flag is set, so suite runs surface it without the intrinsic.
void record(const std::string& stage, const std::string& function,
            const std::string& location, const std::string& invariant,
            const std::string& detail);

const std::vector<VerifyViolation>& results();

// True once any violation has been recorded in this process (not reset by begin()).
// A process with a finding publishes no pmod to disk, so a later process of a
// shared-epoch sweep cannot load a module that had one and report clean.
bool anyFindings();

// "VERIFY OK\n" when clean, else one line per violation.
std::string formatReport();

// Run the final-IR soundness checks (clobbered-register-use + uninitialised
// frame-slot read) on a fully-lowered CFG. Called at the end of the
// optimization pipeline AND on functions deserialized from a .pmod — pmods
// store the final post-cc_lowering IR, so this lets cached module code be
// verified too (otherwise a miscompile in a std/library function is
// invisible to PHORM_VERIFY until that module is recompiled from source).
// No-op when !enabled() OR !ssaAllocator (the checks encode SSA-allocator
// invariants; the legacy allocator is verified by RegisterAllocator::
// verifyLegacyAllocation instead). Definition lives in cfg/pipeline.cpp alongside
// the check bodies (which carry the InstrAccess / x64 dependencies).
void checkFinalIr(CFG& cfg, bool ssaAllocator);

// Record, on each #asm block's payload, the input-pin pairs whose marshalled values have ONE
// SSA origin (`f(x, x)`, one constant's copies): the pairs checkFinalIr's marshal check
// exempts, since one value in two pins is a miscompile only when they held two before
// allocation. Called on the SSA the allocator receives (SsaPipeline, before colouring; the
// legacy arm at allocateRegisters). Serialized with the payload, so a .pmod's verify agrees.
void captureAsmEqualInputs(CFG& cfg);

// Strict-SSA soundness check, callable after ANY IR-mutating pass (recomputes
// dominance via `am`, which the pass just invalidated). A single-def virtual
// whose def-block does not dominate a non-phi use-block is invalid SSA -- a pass
// that produces this fed the next stage garbage. `stage` identifies the pass so
// the FIRST failing pass is pinned (the whole point: run it after each pass that
// invalidates the AnalysisManager cache and the culprit names itself). No-op
// when !enabled(). Records via `record(stage, ...)`.
void checkStrictSsa(CFG& cfg, AnalysisManager& am, const char* stage);

// Register types: every virtual operand was minted and carries
// the type its mint recorded, and every slot that fixes a file (the op's shape, the FP
// flags, xmmArgMask, FLAG_RESULT_FP) holds a register of that file. Run after every pass
// that changed the IR, so the first pass to break it names itself. No-op when !enabled().
void checkOperandTypes(const CFG& cfg, const char* stage);

// CROSS-MODEL CHECK: a pass has proved two memory accesses name the SAME
// location and is about to act on that -- forward one to the other, collapse the
// pair, fuse them. Assert the INDEPENDENT location model does not contradict it.
//
// The two models are genuinely independent, which is the only reason this check is
// worth anything (a verifier fed the same data as the thing it checks proves
// nothing). The passes prove identity SYNTACTICALLY, via
// InstrAccess::traceAddrOrigin -- same base value, same index value, same scale,
// same byte offset. `alias()` answers SEMANTICALLY, over locations resolved by
// resolveAccessAddr to an object (frame slot or root vreg) plus an offset and
// extent. A NoAlias answer means the two provably CANNOT overlap, so a pass
// claiming they are one location is wrong -- or the model is, and either way it is
// a finding rather than a judgement call. MayAlias and MustAlias are both
// consistent with the claim and report nothing: the semantic model is allowed to
// be less precise than the syntactic one, just not to contradict it.
//
// THE GAP THIS CLOSES. A slot-form address whose byte offset traceAddrOrigin reads
// out of the wrong field keys `[slot +0]`, `[slot +8]` and `[slot +336]` alike, and
// LoadCSE collapses three promotion preloads into one with no other PHORM_VERIFY
// finding. alias() answers it correctly -- disjoint ranges in one frame slot are
// NoAlias -- so this check names the pass and both instructions at the point of
// the decision.
//
// SOUNDNESS IS MEASURED, not argued. The concern is that AddrOrigin normalizes a
// constant out of the index while MemoryLocation does not, so a genuinely-equal
// pair might resolve to offsets that disjointByIndexIdentity calls NoAlias. It does
// not arise, and the structure says why: for two loads to SHARE an AddrOrigin either
// their base, index and disp are identical -- whereupon resolveAddr yields identical
// locations and the answer is MustAlias -- or a constant was normalized out of the
// index, which leaves the two sides naming DIFFERENT index vregs, and both
// disjointByIndexIdentity and the MustAlias-by-index arm require the SAME one. A base
// crossing a widen makes resolveAddr imprecise, which is MayAlias. No path yields
// NoAlias for an equal pair. Confirmed on the full gate: 0 findings across 14 conphorm
// configs and 1072 self-test runs, warm and cold.
//
// COVERAGE IS LoadCSE ONLY, and that is a limit rather than an oversight. Three
// passes act on AddrOrigin equality -- LoadCSE, LoopCarriedLoad, MemRmwFuse -- but
// only LoadCSE already holds a MemorySSAResult, so only there are the resolved
// locations free. The other two would have to request an analysis they do not
// currently need, which changes what runs and when in exactly the pipeline the
// check is meant to audit. LoadCSE also makes the broadest claim (an arbitrary
// number of loads across blocks grouped as one address); MemRmwFuse compares a
// load/store pair inside one block with no intervening write, and LoopCarriedLoad
// a pair indexed by the loop's own IV.
//
// `stage` names the pass so the finding points at whoever made the claim. No-op
// when !enabled(). Defined in memory_location.cpp, beside the model it consults.
void checkSameLocationClaim(const char* stage, const CFG& cfg,
                            const CFGBlock* aBlk, int aIdx,
                            const CFGBlock* bBlk, int bIdx,
                            const MemoryLocation& a, const MemoryLocation& b,
                            const EscapeInfo* esc);

}  // namespace phorm_verify

// Dump a function's per-block IR after a pipeline pass, gated on the
// `dump-pass-fn` flag (PHORM_DUMP_PASS_FN=<substring of the function name>).
// Called from the runSsaPass funnel right after the strict-SSA verifier, so the
// IR evolution is visible pass by pass (which pass first introduced a dangling
// use / dropped a def). No-op when the flag is empty or the name does not match.
// Definition in cfg/pipeline.cpp (renderInstr / flag deps live there).
void dumpPassIr(const CFG& cfg, const char* passName);
