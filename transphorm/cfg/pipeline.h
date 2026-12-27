#pragma once

// ============================================================================
// Optimization Pipeline for IRGen
// ============================================================================
//
// Mandatory passes (always run, required for correct execution):
//   1. Reachability Analysis - Mark reachable blocks
//   2. Escape Analysis - Determine what must be on stack
//   3. Drop Elaboration - Insert RAII cleanup (SKIP_DE=1 to disable for debugging)
//   4. CC Lowering - Insert COPY to/from physical registers
//   5. Edge Rebuilding - Reconstruct CFG edges from actual jumps
//   6. Register Allocation - Linear scan with spilling
//   7. Copy Elimination - Remove redundant copies, resolve parallel moves
//
// Optional passes (controlled by PipelineConfig, set via OptLevel):
//   O1: ConstProp, CopyProp, DCE, StrengthReduce, TCO (1 iteration)
//   O2: + CSE, LICM, Peephole (up to 3 iterations)

#include <platphorm/codegen_flags.h>   // CodegenFlags (per-compile opt-aware codegen policy)

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/escape.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/cc_lowering.h>
#include <transphorm/cfg/transforms/const_prop.h>
#include <transphorm/cfg/transforms/copy_elim_ssa.h>
#include <transphorm/cfg/transforms/copy_prop.h>
#include <transphorm/cfg/transforms/cse.h>
#include <transphorm/cfg/transforms/dce.h>
#include <transphorm/cfg/transforms/drop_elaboration.h>
#include <transphorm/cfg/transforms/licm.h>
#include <transphorm/cfg/transforms/peephole.h>
#include <transphorm/cfg/transforms/reg_alloc.h>
#include <transphorm/cfg/transforms/strength_reduce.h>
#include <transphorm/cfg/transforms/tail_call.h>
#include <transphorm/cfg/transforms/tail_call_lower.h>

#include <functional>
#include <vector>
#include <string>

struct CallableInfo;    // callable_registry.h
struct RodataSegment;   // ir_core.h
struct CompileContext;  // compile_context.h


// ============================================================================
// Pipeline Configuration — optional optimization passes only
// ============================================================================

struct PipelineConfig {
    // O1+ optimizations (fast, single-pass)
    bool runConstProp = false;
    bool runCopyProp = false;
    bool runDCE = false;
    bool runStrengthReduce = false;
    bool runTCO = false;

    // O2 optimizations (expensive analyses, iterative)
    bool runCSE = false;
    bool runLICM = false;
    bool runLoadCSE = false;   // MemorySSA redundant-load elimination
    bool runStoreToLoad = false; // MemorySSA store-to-load forwarding
    bool runNarrowIv = false;  // narrow-IV recurrence repair (pre-unroll)
    bool runDSE = false;       // MemorySSA dead-store elimination
    bool runPeepholeOptimization = false;
    // SSA-level loop unrolling. O2-only; off-switch PHORM_NO_UNROLL.
    // Derived from the OptLevel in optLevelToConfig (NOT inferred from other
    // pass flags) so the unroll gate reads the level explicitly. The per-loop
    // unroll factor is then chosen by the pressure cost model in loop_unroll.
    bool runLoopUnroll = false;
    // The loop vectorizer (both its runs) and the SLP vectorizer. O2-only, read from
    // the level like runLoopUnroll; `loop-vectorize`, `late-loop-vectorize` and
    // `slp-vectorize` remain the off-switches within it.
    bool runVectorize = false;
    // Loop idiom: a strided-store loop becomes one MEM_FILL (loop_idiom.h). O2-only,
    // off-switch `loop-idiom-fill`.
    bool runLoopIdiom = false;
    // SSA loop rotation (loop_rotate_ssa.h). O2 by default, as IRGen's rotation is;
    // `ssa-loop-rotate` overrides the level either way.
    bool runLoopRotate = false;
    // FP load-op fusion: fuse a single-use MOVSD_RM load into the
    // consuming SSE op (`mulsd xd, [mem]`). O2-only; off-switch
    // PHORM_NO_FP_LOAD_FOLD.
    bool runFpLoadFold = false;
    // Reassociation of straight-line integer add chains. O2-only, like every
    // other optimization here: it is an
    // OPTIMIZATION, not a canonicalization anything downstream depends on, so
    // running it in the -O0 baseline only costs compile time and moves the
    // debugging reference off the source shape. Its main producer (full unroll)
    // is O2-only anyway; the site that was reaching -O0/-O1 was the
    // post-CfgSimplify one, which is not unroll-gated.
    bool runReassoc = false;

    // Iteration control
    int maxOptIterations = 0;

    // Allocator selection.
    // The SSA-based allocator (Belady spill + chordal color + biased coloring
    // + coalesce) is the default: the runtime sets this field from the
    // `ssa-regalloc` flag, whose default is TRUE (PHORM_SSA_REGALLOC=0 opts
    // back into the linear-scan allocator).
    // This struct default is only the value before the flag is applied.
    bool useSsaRegalloc = false;

    // Per-compile opt-aware CODEGEN policy (frame-pointer omission, tail-call
    // reuse), sampled from THIS compile's opt level in optLevelToConfig (NOT read
    // live from the process-global registry). Carried into the pipeline so the
    // frame-mode decision (autoSelectFrameless) and tail-call lowering read a value
    // immune to a concurrent compile at a different opt level. One struct (not
    // twin bools) so a future opt-aware flag can't be added and miss a stamp site.
    CodegenFlags codegen;

    // The opt level this config was minted from (optLevelToConfig). Carried so a
    // consumer that needs the LEVEL -- not a pass flag -- can read it instead of
    // reconstructing one by sniffing which passes are enabled. That inference is
    // lossy: an -O2 build with SKIP_CSE + SKIP_LICM has neither runCSE nor
    // runLICM and would reconstruct as O1. Same rule as runLoopUnroll above:
    // derive from the level, never from other pass flags.
    //
    // Plain int, not OptLevel: that enum lives in phorm_runtime.h, which includes
    // THIS header (optLevelToConfig returns a PipelineConfig), so naming the type
    // here would be circular. `static_cast<OptLevel>` at the use sites is the
    // established idiom -- IRGen::optLevel_ is an int for the same reason.
    int optLevel = 0;

    // The rodata segment of the IR the function belongs to, read-only, so a pass can read a
    // string literal's bytes (libcall simplification: strlen of a literal). Stamped by
    // pipelineOneFunction and IRGen's own pipeline loops from the IR they compile; null for
    // a CFG with no IR behind it (a hand-built test), where such a fold declines.
    const RodataSegment* rodata = nullptr;
    // The IR's compile context, read-only, so a pass can name the global a GLOBAL_ADDR lies in
    // and its extent (globalAt). Stamped where `rodata` is; null as it is.
    const CompileContext* context = nullptr;

    // Check if any iterative optimization pass is enabled
    bool hasOptimizationPasses() const {
        return runConstProp || runCopyProp || runCSE ||
               runStrengthReduce || runDCE || runLICM;
    }
};

// Frame-mode selection stage, run FIRST in OptimizationPipeline::run before any
// frame-mode-keyed pass. When omitFpPolicy is true (frameless: -O1/-O2 on Win64,
// or PHORM_OMIT_FP=1), sets fn->useRspAddressing and strips the framed RBP
// prologue/epilogue genFrameEnter/genFrameExit always emit down to the frameless
// shape. When false, a no-op (keeps the framed prologue). Exposed so tests that
// drive SsaPipeline directly (bypassing the full pipeline) can reproduce the
// exact production frame mode instead of coupling to genFrameEnter internals.
void autoSelectFrameless(CFG& cfg, bool omitFpPolicy);

// ============================================================================
// Pipeline Result
// ============================================================================

struct PipelineResult {
    // Statistics
    int passesRun = 0;
    bool hadChanges = false;

    // Escape analysis results
    EscapeInfo escapeInfo;

    // Diagnostics
    std::vector<std::string> warnings;
    std::vector<std::string> errors;

    bool hasErrors() const { return !errors.empty(); }
    bool hasWarnings() const { return !warnings.empty(); }
};

// ============================================================================
// Optimization Pipeline
// ============================================================================

class OptimizationPipeline {
public:
    explicit OptimizationPipeline(CallableRegistry& callables)
        : am_(callables) {}

    OptimizationPipeline(CallableRegistry& callables, const PipelineConfig& config)
        : config_(config), am_(callables) {}

    // Run the full pipeline on a CFG
    PipelineResult run(CFG& cfg);
    // Its stages, in order.
    void iterateHighLevelOpts(CFG& cfg, PipelineResult& result);
    void lowerHighLevel(CFG& cfg, PipelineResult& result);
    void allocateRegisters(CFG& cfg, PipelineResult& result);
    void machinePasses(CFG& cfg, PipelineResult& result);
    void finishFinalIr(CFG& cfg, PipelineResult& result);

    // Access analysis manager for manual queries
    AnalysisManager& getAnalysisManager() { return am_; }

    // Configuration
    const PipelineConfig& getConfig() const { return config_; }
    void setConfig(const PipelineConfig& config) { config_ = config; }

    PipelineConfig config_;
    AnalysisManager am_;
};

// ============================================================================
// Convenience Functions
// ============================================================================

// Run pipeline with default configuration (no optimizations)
PipelineResult runPipeline(CallableRegistry& callables, CFG& cfg);

// Run pipeline with specified configuration
PipelineResult runPipeline(CallableRegistry& callables, CFG& cfg, const PipelineConfig& config);

// Build CFG and run pipeline on a function
PipelineResult runPipelineOnFunction(CallableRegistry& callables, Function& func);

// Fill Function::clobberMask{GPR,XMM} -- the physical registers this function clobbers as
// seen by its caller (see ir_core.h). Requires a post-regalloc body. Idempotent: returns
// immediately once `clobberMaskComputed` is set. `depth` bounds the transitive walk over
// callees and breaks recursive cycles conservatively.
void computeClobberMasks(Function& fn, CallableRegistry& callables, int depth);

// The Phorm functions `fn` calls directly, now or once its pipeline has run: CALL and TAIL_JMP
// targets, then, if it makes an indirect call, the functions whose address it takes. Deduplicated,
// in first-appearance order. The one callgraph-edge definition: the SCC pass that orders the
// backend flood and the mask summary must agree on what an edge is.
std::vector<Function*> directCallees(const Function& fn);

class TypeRegistry;

// The legacy-SSE ops the ymm finalize left running against dirty upper halves, each
// paying the AVX/SSE transition (one copy cost mm4x4's vector loop 100x), counted over
// every compile since the last call, which resets it. The vectorizer's tests expect none.
size_t takeYmmLegacySites();

// The memory-destination sibling of a register-register ALU op, and whether it
// commutes (which decides whether the loaded value may sit on either side).
//
// Shared rather than duplicated: `fuseSlotRmw` consults it to decide what it can
// fold, and the memory-pin candidate test has to ask the SAME question, because
// a value can only live memory-only if every update to it has a
// memory-destination form. Two copies of this table would drift into a pass that
// pins values the folder then declines to fold -- silently worse than not
// pinning them at all.
struct MemDestAlu { Op memOp; bool commutative; };
bool memDestAluFor(Op rrOp, MemDestAlu& out);

// The post-coloring slot peepholes, each returning how many rewrites it made. Declared
// here so conphorm [slot_peephole] can run each one on a hand-built block: the shapes
// they must refuse (a slot access at another offset or width) do not arise on demand
// from source.
size_t forwardSpillSlotValues(CFG& cfg);     // a slot a register still holds: no reload, no store-back
size_t dropRedundantSlotReloads(CFG& cfg);   // store; reload of the same bytes
size_t foldSlotLoadIntoAlu(CFG& cfg);        // slot load feeding an ALU op -> RM form
size_t fuseSlotRmw(CFG& cfg);                // load / ALU / store of one slot -> MR form

// Run only escape analysis
EscapeInfo runEscapeAnalysis(CallableRegistry& callables, CFG& cfg);

