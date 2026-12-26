#pragma once

// ============================================================================
// phorm_flags.h -- the single home for EVERY compiler Flag.
//
// Flags are not declared next to each pass: a scattered declaration surface is
// not auditable, a flag read from >1 TU can't be a file-local static (duplicate
// registration throws), and there would be no single place to see the
// CacheImpact classification (the pmod-cache-trap surface). So every Flag is
// declared `extern` here and defined once in phorm_flags.cpp. Use sites just
// `#include "phorm_flags.h"` and read the flag (`if (!kSkipCse)`,
// `kWorkers.asInt()`, ...). NO std::getenv anywhere in the compiler/runtime
// except the registry's own env read (flag_registry.cpp).
//
// The flags the RUNTIME reads are declared in platphorm/runtime_flags.h, included below,
// so this header still names every flag; an AOT image links only those.
//
// CacheImpact (how a flag participates in the pmod cache key):
//   ModuleOutput    -- changes emitted bytes -> folded into the key (its own pmod)
//   ForcesRecompile -- output identical but the pipeline must RUN when set (verify)
//   RuntimeOnly     -- neither -> ignored for caching (trace/dump/debug/tuning)
// Rule: RuntimeOnly ONLY when the flag is provably output-neutral (pure
// observation / runtime tuning); anything that might change codegen is
// ModuleOutput (over-keying is harmless; under-keying is the trap).
// ============================================================================

#include <platphorm/codegen_flags.h>   // CodegenFlags (used by snapshotCodegenFlags)
#include <platphorm/flag_registry.h>
#include <platphorm/runtime_flags.h>   // the runtime's flags

#include <cstddef>   // size_t (classifyCopyTier)
#include <cstdint>   // uint8_t (copyTierScratchBytes)

// ---- Build mode / codegen (ModuleOutput) -----------------------------------
extern Flag kSsaRegalloc;   // SSA register allocator (=0 legacy linear-scan)
// Aggregate-copy (emitInlineCopy) tier boundaries, in bytes. Small/medium
// copies inline (no call, no register-preservation tax) ; large copies go to a
// memcpy CALL, which as a leaf owns the whole register file and is far better
// tuned than anything we can inline without paying a per-copy save/restore of
// its scratch regs. Default ladder:
//   <= scalar-max (32)  : scalar GPR mov-pairs (8/4/2/1)
//   <= vec128-max (256) : VEX.128 VMOVDQU chunks + overlapping tail (128-bit
//                         zeroes the upper lanes -> no AVX-dirty state ; uses
//                         only the one XMM scratch, so NO push/pop)
//   above               : memcpy CALL
//
// The Ymm (aligned-store YMM loop) and Rep (rep movsb) tiers are OPT-IN: their
// max defaults EQUAL vec128-max, making their bands empty. Raise ymm-max /
// rep-max above vec128-max to route large copies through them instead of the
// memcpy call -- they're kept as reference lowerings (a runtime alignment
// prologue + aligned loop ; rep movsb) but lose to a memcpy call at every size
// measured (the inline aligned loop must save/restore ~6 GPR scratch regs per
// copy, a tax a leaf memcpy never pays). All ModuleOutput ; tunable without a
// rebuild.
extern Flag kInlineCopyScalarMax; // <= this -> scalar GPR unroll; above -> VEX.128
extern Flag kInlineCopyVec128Max; // <= this -> VEX.128; above -> memcpy call (default)
extern Flag kVec128NoOverlap;     // VEX.128 tiers: no overlapping final chunk (vec128Pieces)
extern Flag kInlineCopyYmmMax;    // opt-in: > vec128-max enables the aligned YMM loop up to here
extern Flag kInlineCopyRepMax;    // opt-in: > ymm-max enables rep movsb up to here
extern Flag kOmitFp;        // frame-pointer omission (opt-aware: framed O0 / frameless O1+)
extern Flag kTco;           // tail-call frame reuse (opt-aware: off O0 / on O1+)
extern Flag kNoCoalesce;    // disable register coalescing
extern Flag kLegacyReqRegEvict;  // legacy: hard REQUIRED_REG + eviction (=0: soft specificReg, A/B)

// Mint a per-compile snapshot of the opt-aware CODEGEN flags from `optLevel`,
// honoring env/CLI overrides, WITHOUT mutating the process-global registry.
// IRGen::setOptLevel builds it; optLevelToConfig stamps it onto PipelineConfig.
// Binds codegen policy to the WORK UNIT so a concurrent compile at a different
// level cannot change it mid-flight. (CodegenFlags itself lives in the
// dependency-free codegen_flags.h.)
CodegenFlags snapshotCodegenFlags(int optLevel);

// Does a compile at `optLevel` use the SSA register allocator? The legacy
// linear-scan allocator is an -O0-only compile-speed fast path, and a
// build-level guard forces SSA from -O1 up regardless of the flag.
bool ssaRegallocAtOptLevel(int optLevel);

// Does a compile at `optLevel` auto-inline? Not at -O0, which runs what correctness needs
// (an explicit #inline still expands); never under no-inline.
bool autoInlineAtOptLevel(int optLevel);

// Does a compile at `optLevel` address frame slots off RSP (FRAMELESS)
// rather than through an RBP frame pointer? Frameless at -O1/-O2 by default.
//
// This is the SAME conjunction OptimizationPipeline hands to
// autoSelectFrameless (`codegen.omitFp && useSsaRegalloc`). It lives here so
// front-end checks that must agree with the frame mode cannot drift from the
// back end that picks it -- notably `#asm`'s RBP-write rule, since RBP is
// unwind-relevant ONLY when framed; when frameless it is an ordinary
// callee-saved GPR that the allocator colours and the prologue pushes.
bool framelessAtOptLevel(int optLevel);

// ---- Optimizer pass gates (ModuleOutput) -----------------------------------
extern Flag kSkipConstProp;
extern Flag kSkipCopyProp;
extern Flag kSkipDce;
extern Flag kSkipStrengthReduce;
extern Flag kSkipTco;
extern Flag kSkipPeephole;
extern Flag kPeepholeCrossBlockCmp;
extern Flag kSdivPow2SingleShift;
extern Flag kSdivMagic;
extern Flag kUdivMagic;
extern Flag kLoopIdiomFill, kFillIdiomMinElems, kLoopIdiomCopy, kCopyIdiomScalarMinBytes, kLoopIdiomMask, kLoopIdiomMaskOnly, kLoopIdiomMaskHoist,
            kLoopIdiomMaskHoistOnly;
extern Flag kFoldSetccBranch, kFoldEqCompareOffset;
extern Flag kFoldFpIdentity;   // x - (+0), x * 1, x / 1 as a move (A/B)
extern Flag kFoldIntIdentity;  // x - 0, x + 0, x | 0, x ^ 0, x & -1 as a move (A/B)
extern Flag kFoldIntAbsorb;    // x * 0, x & 0 as the constant 0 (A/B)
extern Flag kFoldKnownSetcc;   // a SETcc of a compare of two constants as a constant (A/B)
extern Flag kFoldDominatedBranches;   // CFG simplify: fold a branch a dominating guard on the same condition decided
extern Flag kFoldDominatedLimit;      // bisect: stop dominated-branch folding after N folds
extern Flag kCopyPropZeroLea;         // copy prop: treat `lea r, [b + 0]` as the copy it is
extern Flag kJumpThreadPrefix;        // path threading: fall back to the longest sound prefix of a walk
extern Flag kLoadCseFixpoint;         // load CSE: repeat while a round's renames expose new pairs
extern Flag kDeadReloadElim;          // regalloc: drop every unread RELOAD right after spilling
extern Flag kLateSimplifyCfg;         // SSA CFG simplify again after the late load-CSE / CSE
extern Flag kFoldTrivialPhis;         // SSA CFG simplify: a phi whose inputs are all one value is a copy
extern Flag kHoistCommonCode;         // SSA CFG simplify: hoist a computation both arms of a branch start with
extern Flag kHoistCommonUnordered;    // ... and one both arms compute at different positions (A/B)
extern Flag kMergeDuplicatePhis;      // SSA CFG simplify: a phi with another's inputs on every edge is a copy of it
extern Flag kLateConstProp;           // SSA: constant propagation again after jump threading
extern Flag kLateRematHoist;          // SSA: remat-chain hoist again after the late CFG simplify
extern Flag kCombineBytePermutations; // SSA: byte permutations -> bswap / wide load
extern Flag kMergeByteStores;         // SSA: narrow stores of one value's bytes -> one wide store
extern Flag kLicmUpdateMssa;          // LICM: update MemorySSA across a hoist instead of rebuilding it
extern Flag kVerifyLicmUpdates;       // check what LICM keeps across a hoist against a rebuild
extern Flag kCallArgColorHint;        // SSA colouring: prefer a call argument's ABI register for its value
extern Flag kInlineLargeFunctionInsns;   // inliner: size past which a function is large (gcc large-function-insns)
extern Flag kInlineLargeFunctionGrowth;  // inliner: % a large function may grow by inlining (gcc large-function-growth)
extern Flag kInlineGrowthNoCost;   // inliner: an expansion no bigger than its call is not growth
extern Flag kInlineGrowthLoopLeaf; // inliner: how many times the growth limit a leaf body in a loop may use
extern Flag kSkipCse;
extern Flag kSkipLicm;
extern Flag kSkipLoadCse;
extern Flag kLoadCsePressureGate;
extern Flag kRematHoistReserve;
extern Flag kAddrFoldMultiUse;      // fold an address tree into EVERY memory user, consuming it only when sole-use
extern Flag kAddrFoldSharedAdd;     // decompose a shared address-only `add base, idx` into each memory user
extern Flag kAddrFoldSharedConstAdd; // a shared address-only `add base, imm` into each user's displacement
extern Flag kReassocRootPlacement;  // reassoc: emit at the chain root when its slots cannot hold the rewrite
extern Flag kReassocTwoLinkLea;     // reassoc: collapse a two-link chain that fits one lea
extern Flag kDceDeadCompares;       // DCE: drop a compare whose flags are dead
extern Flag kDceDeadPureAsm;        // DCE: drop a pure-register #asm block whose outputs are dead
extern Flag kDceDeadAsmInputs;      // ...and the COPYs that marshal its inputs in
extern Flag kDceDeadPhiWebs;        // DCE: drop values that feed only each other
extern Flag kAddrHoistInvIndex;     // hoist an invariant index addend into the base, in the preheader
extern Flag kFoldMultiUseSrc1;      // decompose a shared shl whose source is single-use (source replaces it, no new live value)
extern Flag kFoldMultiUseCopy;      // decompose THROUGH a shared copy, so a shl behind it is still reachable
extern Flag kSkipStoreToLoad;
extern Flag kSkipNarrowIv;
extern Flag kSkipLateCse;
extern Flag kIvWidenSub;
extern Flag kIvWidenNarrowUse;
extern Flag kSkipCarriedLoad;
extern Flag kSkipLatchIvSink, kLatchIvSinkThroughCopy, kVecLoadFold, kVecFpLoadFold, kAddrFoldShallow, kXmmTransitByXmmPressure, kCoerceWidenValue;
extern Flag kFsmThread;
extern Flag kFsmThreadFn;
extern Flag kFsmThreadMax;
extern Flag kFsmThreadEntry;
extern Flag kFsmThreadDeadWrites;
extern Flag kSkipLoadOpFuse;
extern Flag kSkipMemRmw;
extern Flag kSkipDse;
extern Flag kSkipCseDom;
extern Flag kSkipLicmRematGate;
extern Flag kSkipSinkTransit;
extern Flag kSkipSlotReload;
extern Flag kSlotValueForward;
extern Flag kSkipSlotRmw;
extern Flag kSkipPhiSlotClass;
extern Flag kIpaClobber;   // PHORM_IPA_CLOBBER : per-callee register clobber masks
extern Flag kIfConvTriangle;   // PHORM_IFCONV_TRIANGLE : if-convert one-armed `if (c) {...}`
extern Flag kSkipDe;
extern Flag kSkipBiasRepair;
extern Flag kBiasRepairNetGain;
extern Flag kValueInterference;
extern Flag kValuePartnerColor;
extern Flag kValuePartnerColorFn;
extern Flag kPressureCopyValues;
extern Flag kPhiAlignByDepth;
extern Flag kPhiAlignStopAtIsolation;
extern Flag kBiasOccupancy;       // bias repair: per-colour occupancy vs holder scan
extern Flag kBiasOccupancyVerify; // cross-check the two against each other
extern Flag kSkipAmOffset;
extern Flag kSkipIdxBase;
extern Flag kSkipRedundantExt;   // Ssa::ElimRedundantExt off-switch (A/B)
extern Flag kZextNonNeg;         // sign extension of a guard-proven non-negative value -> zero
extern Flag kNarrowZextMask;     // AND of a zero-extended u32 with a u32 constant, at 32 bits
extern Flag kLeafNoFrame;        // emit pass 1b: no prologue for a call-free zero-frame leaf (A/B)
extern Flag kNarrowRetCanon;     // IRGen: the callee's own narrow-return widen (A/B)
extern Flag kSynthMul;           // StrengthReduce: constant multiply -> synthesized chain (A/B)
extern Flag kFoldMulChain;       // StrengthReduce: (x*c1)*c2 -> x*(c1*c2) where it shortens the path (A/B)
extern Flag kIdxWidenValue;      // IRGen: widen an array index into a FRESH vreg (A/B)
extern Flag kNarrowSkipExt;      // SSA: a narrow use reads the pre-extension value (A/B)
extern Flag kNarrowWideLoads;    // SSA: a 4-byte widening load read only at 4 bytes loads plain
extern Flag kNarrowSkipExtCarried;
extern Flag kScevRangeRefine;    // SCEV: extending-load / entry-live widths + AddRec bound range (A/B)
extern Flag kExtRangeIdentity;   // Ssa::ElimRedundantExt: drop a widen whose range already fits (A/B)
extern Flag kFoldMultiUse;       // foldAddressModes: decompose a multi-use node, don't consume it (A/B)
extern Flag kScevExtAddRec;      // SCEV: sub-word ext of an AddRec is an AddRec at that width (A/B)
extern Flag kScevLikeTerms;      // SCEV: a sum collects like terms, c1*X + c2*X -> (c1+c2)*X (A/B)
extern Flag kSkipMemCmpFold;     // CMP_MI / CMP_MR load-fold off-switch (A/B)
extern Flag kAddrModeFoldShallow;   // shallow-fallback for oversized ADD_RR address trees
extern Flag kFuncBaseAlignFlag;     // JIT function-base alignment (default 32; can bump for BPU/DSB A/Bs)
extern Flag kFuncBaseSalt;          // per-function layout salt seed (-1 = off)
extern Flag kMaxOptIter;    // int; -1 = opt-level default
// The build opt level (int; -1 = unset -> CLI -O / entry-point default decides).
// INVARIANT: one level per process -- see the definition in phorm_flags.cpp.
// SEED ONLY: entry points read this once to pick the run's OptLevel. No codegen
// site may read it; those take the level off PipelineConfig (config.optLevel /
// config.codegen), which is what keeps the decision owned by the work unit.
extern Flag kOptLevel;
extern Flag kPassWorklist;  // dependency-driven pass scheduling (default on)

// ---- Verify (ForcesRecompile) ----------------------------------------------
extern Flag kRegionalVerify;

// ---- Debug / runtime (RuntimeOnly) -----------------------------------------
extern Flag kValidateDtors;
extern Flag kNoUnwind;      // skip JIT SEH unwind-table registration (bisect hatch)

// Debug-output gates. All read once into a function-local static at the gate.
extern Flag kDumpIr;        // PHORM_DUMP_IR
extern Flag kDumpTrace;      // PHORM_DUMP_TRACE
extern Flag kCfgDebug;       // PHORM_CFG_DEBUG
// setCfgDebugFn / cfgDebugActive / cfgDebugFnMatches, the gates over kCfgDebug and
// kCfgDebugFn, are cfg/cfg_debug.h's.

extern Flag kPmodDebug;     // PHORM_PMOD_DEBUG
extern Flag kMacroDebug;     // PHORM_MACRO_DEBUG : trace macro/comptime machinery top-to-bottom
extern Flag kLazyIrVerify;   // PHORM_LAZY_IR_VERIFY : re-decode each fn via loadIRFunction, compare to loadIR
extern Flag kLazyIr;         // PHORM_LAZY_IR : final-program demand-driven import
extern Flag kLazyIrDebug;    // PHORM_LAZY_IR_DEBUG : trace lazy-IR materialize + closure
extern Flag kTypesDebug;     // PHORM_TYPES_DEBUG
extern Flag kCallablesDebug; // PHORM_CALLABLES_DEBUG
extern Flag kOverloadDebug;  // PHORM_OVERLOAD_DEBUG : every overload resolution, incl. the ones that SUCCEED
extern Flag kCtordtorDebug;  // PHORM_CTORDTOR_DEBUG
extern Flag kDropDebug;      // PHORM_DROP_DEBUG
extern Flag kStoreDebug;     // PHORM_STORE_DEBUG: which storeToLValue chain + arm ran
extern Flag kLifecycleDebug; // PHORM_LIFECYCLE_DEBUG: lifecycle glue synthesis (__dtor_/__copy_/__move_)
extern Flag kActorDebug;     // PHORM_ACTOR_DEBUG
extern Flag kVarscopeDebug;  // PHORM_VARSCOPE_DEBUG
extern Flag kProfile;       // PHORM_PROFILE: runtime profiler (wired into g_profiling_enabled)
extern Flag kProfileOutput;  // PHORM_PROFILE_OUTPUT: profiler output path (string)
extern Flag kAsmDebug;       // PHORM_ASM_DEBUG: trace inline-asm (#asm) lowering (IRGen, marshal-MOV synth, interp exec) -- RuntimeOnly, defined once in ssa_pipeline.cpp

// ---- Codegen / pass toggles (ModuleOutput) ---------------------------------
extern Flag kOldPeo, kNoArithBias, kRegionalBuildOnly, kDomWalkColor;
extern Flag kBiasFreqRank;
extern Flag kCopyCostColor;   // colourer: copy affinity as a summed cost, not a first match
extern Flag kIntegratedSkipDeadReload, kNoPhifix;
extern Flag kUnrollNoDeadexit, kUnrollNoTransitDiscount, kFullUnroll;
extern Flag kPromoteNoTransitDiscount;
extern Flag kFullUnrollCap, kFullUnrollMaxtrip, kNoLoopReverse, kUnroll;
extern Flag kUnrollChainMerge, kUnrollLiveOutPhi, kUnrollCloseLiveOuts, kUnrollSumPastCap;
extern Flag kUnrollOffsetLatch;  // a latch testing iv_next + c gets that value's own IV phi
extern Flag kFullUnrollDepthBonus, kFullUnrollMaxBranches, kFullUnrollRounds, kFullUnrollMaxUpperbound;
extern Flag kUnrollCostBudget;
extern Flag kUnrollSerialCarry;
extern Flag kUnrollSingleChain;
extern Flag kUnrollSingleChainTemps;
extern Flag kUnrollEarlyExit;
extern Flag kUnrollEeKeepExits;  // inclusive counted exit: every copy keeps its exits
extern Flag kUnrollRejoin, kUnrollArmsMergeTest, kUnrollVaryingTrip, kUnrollVaryingStartCap;
extern Flag kLateUnroll;
extern Flag kLoopPeel, kLoopPeelMaxCount, kLoopPeelThreshold;
extern Flag kLoopVersion, kLoopVersionMaxBody;
extern Flag kEqExitUnroll, kEqExitUnrollFactor;
extern Flag kScanLoopSplit;   // give a filter loop's no-candidate cycle its own innermost loop
extern Flag kWideScan, kWideScanWindows;   // run a scan loop U windows at a time, one exit test
extern Flag kWideScanEntryBound;           // L hands off to W through a per-entry bound, not a counter
extern Flag kWideScanCandLoop;   // wide scan handles its windows' candidates inside the wide loop
extern Flag kAffineIvUnsigned; // the affine-IV recognizer accepts an unsigned latch compare (JB/JBE/JA/JAE)
extern Flag kSsaLoopRotate, kSsaLoopRotateMaxHeader;
extern Flag kExtNoWrapAdd;
extern Flag kExtNoWrapSub;
extern Flag kLivenessEdgeRule;
extern Flag kEarlyLoopDelete;
extern Flag kTre, kTreTrace, kTreRotate, kTreFoldReturn;   // tail-recursion elimination (self tail call -> loop)
extern Flag kInvhoist, kInvhoistNogate, kIdxbaseNogate, kIdxbaseThreadExt, kIndvars, kPhiColorReserve, kFpLoadFold, kRunCoalescer;
extern Flag kJumpThread;
extern Flag kJumpThreadPaths;
extern Flag kJumpThreadGuardFacts;
extern Flag kJumpThreadDupMax;
extern Flag kJumpThreadDupMaxSplit;
extern Flag kJumpThreadSameCompare;
extern Flag kJumpThreadDupFreeCopies;
extern Flag kJumpThreadDupLimit;      // bisect: at most N jump-thread copies/folds per function
extern Flag kJumpThreadDupFn;         // bisect: jump-thread copies/folds only in matching functions
extern Flag kLsrScaledBase;
extern Flag kScev;          // SCEV-driven loop transforms (guard elim; later LSR)
extern Flag kLsrIndexUnify; // LSR constant-offset index-unify (dormant default-off)
extern Flag kLsrOsrTrace;   // trace operator-strength-reduction candidates
extern Flag kLsrScalarReduce; // operator strength reduction transform (default-ON)
extern Flag kLsrOsrNarrowSum; // OSR's second trigger: a wrapping narrow sum under an extension
extern Flag kLoopDelete;    // exit-value replacement + dead-loop deletion
extern Flag kStorePromote, kPromoteGprBudget, kPromoteXmmBudget;
extern Flag kLicmPressureGate, kLicmHoistGprBudget, kLicmHoistXmmBudget;
extern Flag kColdByFreq, kColdFreqPct, kColdFreqTrace;
extern Flag kCseLoopDepthGate;
extern Flag kSlotColor, kNoArgCoalesce;
extern Flag kBbLayout, kBpLoop, kLoopAlign, kLoopAlignStrategy, kBbBackedgeFallthrough, kLayoutFaithfulHblp, kLayoutMbpComputedEdges,
    kLayoutCopyOnConnect, kLayoutTakeDeferred, kLayoutCopyJmpTail;
extern Flag kReassocOrder, kReassocInvHoist, kReassocInvHoistBase, kReassocLatency, kUnrollFoldCost;
extern Flag kUnrollCalls, kDeadExtLeaRet, kNarrowArgCopy, kReassocParallel;
extern Flag kReassocLeaLinks;
extern Flag kInlineRecursiveAddrArg, kInlineRecursiveLeaveTail, kInlineSelfCallBySig, kInlineCostAddrBinding, kInlineCostThreading,
    kInlineCostIndirectCall, kInlineCostFieldAddr, kMssaSlotModRef, kStlCrossBlock, kStlMemoryPhi;
extern Flag kLoopAlignHot, kLoopAlignHotFrac, kLoopAlignRatio, kLoopAlignRatioMin;
extern Flag kAlignJumpTargets, kAlignAllDepths, kAlignJumpTargetOnly, kAlignJumpTargetMax, kAlignJumpTargetBoundary;
extern Flag kLoopAlignSkipCalls, kLoopAlignLarge, kLoopAlignMid, kLoopAlignFallThrough;
extern Flag kRematHoistLoopPhi;
extern Flag kAlignSearchPadMax;  // loop align: max pad bytes worth paying for a search loop (A/B)
extern Flag kBbHotExitRotate;   // MBP findBestLoopExit + rotateLoop on BFI
extern Flag kBbLikelyJcc;       // Jcc+JMP with neither target next: the likelier one on the Jcc
extern Flag kBbFreqChain, kBbSpineRotate;   // BFI-driven DEFER order; continuation-hoisting rotation
extern Flag kBbLatchBeforeHeader;   // give the header's fall-through slot to a latch, multi-latch loops only
extern Flag kLoopMergeLatches;      // LoopAnalysis: one loop per HEADER with all its latches, as LLVM/Muchnick do
extern Flag kBpLoopEntry;       // BFI: bias a branch toward the edge entering a deeper (nested) loop
extern Flag kBpLoopGuardCold;   // BFI: a guard of a conditionally-run inner loop predicts it NOT entered (gcc PRED_LOOP_GUARD)
extern Flag kBpTypeExtreme;     // BFI: a compare against a constant at its type's edge predicts the edge side cold
extern Flag kLoopLeanGuard;     // loop-rotation: peel only the counted && head into the guard
extern Flag kLoopRotateOrShape; // loop-rotation: rotate a non-&& multi-block condition too
extern Flag kBbLoopTop;         // block-layout MBP: findBestLoopTop (non-header loop top)
extern Flag kNoCfgSimplify;     // disable the machine-level CFGSimplify fixpoint
extern Flag kCfgSimplifySsa;    // enable the SSA-level CFGSimplify
extern Flag kMultiexitExitvals; // rewrite a multi-exit counted loop's completion-edge phi arg to the exit value
extern Flag kReapInlineDead;    // EXPERIMENTAL: reap unreachable inline.dead pads at IRGen (breaks pre-SSA value flow; investigation)
// BFI Layer 1 (BranchProbabilityAnalysis) per-heuristic gates.
extern Flag kBpScanExit, kBpReturn, kBpCall, kBpOpcode;
extern Flag kBpDump;   // debug: run + dump BranchProbability/BlockFrequency per block
extern Flag kCapAudit; // debug: report each bounded convergence loop that exhausts its round cap
extern Flag kBfiLoopScale;  // BFI: closed-form loop scaling instead of the iterative fixpoint
extern Flag kCssaIsolate;
extern Flag kCssaMinIsolate, kCssaMinIsolateVn, kFpConstFold, kFpConstFoldPressure, kFpPoolOperands, kFpPoolOperandsLimit,
    kFpZeroIdiom, kFpPoolLoads, kNoSpilledPhiLower;
extern Flag kFpConstFoldAtUse;  // the pressure fold counts the over-budget blocks that read a constant
extern Flag kConstLowLift;  // a float reader of a movq-lifted constant reads its low 32 bits
extern Flag kSelectSinkTrees;   // SelectSink: two arms of one tree made once in the merge (A/B)
extern Flag kFpContract;   // Ssa::FpContract: a*b + c into one FMA
extern Flag kFpFmaNegFold; // fma(a, b, -c) as an FMS, in the same step
extern Flag kFpFmaNegMulFold; // fma(-a, b, c) as an FNMA, in the same step
extern Flag kFpContractFnma; // c - a*b as one FNMA
extern Flag kFpReassociate;   // loop vectorizer: FP reductions reassociated per lane (opt-in)
extern Flag kFpContractMinChains;   // ... and on loop-carried chains only when this many hide its latency
extern Flag kNoFwdRel8, kNoMovXor, kNoDecInc, kNoVexScalar3op;
extern Flag kJccRelax;      // iterated branch relaxation (real-encoder re-emit to fixpoint)
extern Flag kJmpRelax;      // ... applied to unconditional block jmps too
extern Flag kDumpPlacement; // dump every JIT-placed function's addr/offset/size
extern Flag kDumpCode, kDumpCodeImports, kDumpPhase;   // the run's own code, printed instead of run
extern Flag kDumpPmod;   // a .pmod file printed as text (ModuleReader::dumpText), then exit
extern Flag kListPmods;  // the settings each .pmod was built under (listBuildSettings), then exit
extern Flag kDumpCodeOffsets;   // dump-code=asm: each instruction's offset and address mod 64
extern Flag kLinker;        // AOT: the host linker --aot invokes
extern Flag kLinkerArgs;    // AOT: extra link-line arguments
extern Flag kAotStaticCxxRuntime;   // AOT (Linux): static libstdc++ / libgcc / libatomic
extern Flag kAotTrackAllocs;        // AOT: link the allocation tracker into the image
extern Flag kAotDebug;              // AOT (Windows): a PDB naming the image's functions
extern Flag kDumpFuncIds;           // the dispatch ids after the link barrier, to stderr
extern Flag kDumpLoopAlign; // dump the per-loop-header alignment decision + reason
extern Flag kJccErratum;    // Intel JCC-erratum NOP padding (default on; clang/msvc default off)
extern Flag kSparseIfg, kRegionalNoInterferes, kRegionalNoConsumer, kRegionalFlatBuild, kRegionalAlloc;
extern Flag kAliasNoprove, kKeepInvariantTransit, kPermuteCaptures, kReconInject;
extern Flag kColdVictim;
extern Flag kSpillCrossingFit;  // Belady: resident GPRs must fit the colours their hard forbids leave
extern Flag kForceReloadFreqAware;  // connect: don't charge a back edge for join consistency
extern Flag kJoinInitUsual;  // join entry set: values only some preds hold, reloaded on the others
extern Flag kJoinUsualHeldByHot;  // ... only where the holding in-edges run more often
extern Flag kBeladySeats;    // the spill sweep counts copies of one value as one register
extern Flag kBeladyRematVictim;  // the spill sweep evicts a rematerializable value first
extern Flag kHeaderEntryResidentUsual;  // connect: don't charge a loop entry edge that holds the value
extern Flag kSpillPreferReadonly;  // across-call victim rank: read-only evicted first
extern Flag kMemPinMax;            // cap on mem-pin-vars' memory-only classes (-1 = none)
extern Flag kSpillResidency; // connect: dominating-reload residency
extern Flag kMidlevelSsa;   // relocate the Mid* scalar block onto SSA
extern Flag kLsrFormula;
extern Flag kLsrPointerIv;
extern Flag kLsrExitReplace;extern Flag kPostLsrCse;
extern Flag kCopyPropLimit;   // bisect handle: stop copy propagation after N rewrites
extern Flag kCopyPropSkip;    // bisect handle: skip rewrite N, perform all others
extern Flag kCopyPropLiveSource;
extern Flag kCopyPropLiveInBlock;
extern Flag kRematHoistAcrossCalls;
extern Flag kFreqVictim;
extern Flag kSpareEnclHotTransit;
extern Flag kSpareEnclHotAny;  // spare enclosing-hot transit even when not across-call
extern Flag kSkipSlotLoadFold; // off-switch: fold a spill-slot read into its consumer
extern Flag kRegionRestore;    // region-scoped residency + border restore (IRA-shaped)
extern Flag kBeladyEntryEdgeReload; // reload a loop-entry phi operand on the edge, phi stays resident
extern Flag kBeladyFullSweep;  // sweep a low-pressure function too (A/B the fast path)
extern Flag kWidenTransitCallee;
extern Flag kQuantizedTransitDrop;  // drop only (peakG-k) transit, not all
extern Flag kTransitDropFreq;       // ...and pick them coldest-first, not farthest-first
extern Flag kTransitDropRestoreCost;  // ...ranked first by how often the drop forces a restore
extern Flag kTransitDropStoreCost;    // ...that cost includes the store after the def
extern Flag kSpillStoreAtDrop;        // a spill store goes where the value leaves its register
extern Flag kPhiSpillEagerInput;      // a loop phi goes to memory when its back-edge input is spilled anywhere
extern Flag kTransitPressureResident;  // ...counting only values some entering edge holds
extern Flag kSpillDropDeadHeaderResidency;  // drop header residency the body evicts before use
extern Flag kDeadHeaderResidencyRematExit;  // ...even when a recomputable value leaves the loop resident
extern Flag kSpillHoistFreeConstants;  // post-spill: hoist in-loop constants into free seats
extern Flag kSpillReloadsOnEdge;  // connect: multi-successor-pred coupling code on its edge
extern Flag kAsmPartialPinsNotCallee;  // asm crossers callee-confined only if all volatiles pinned
extern Flag kColdUseDrop;
extern Flag kUnrollOnly;   // bisection: unroll only in functions whose name contains this text
extern Flag kNoUnroll, kNoFpLoadFold, kNoFuse, kNoLoopTailDup, kNoDirectCall, kNoInline, kInlineSingleCall, kInlineHotCallsite, kInlineHotCallsiteZero, kInlineHotStmtCeiling, kInlineThreshold, kInlineStraightLine, kInlineAutoMaxInsns, kInlineLifecycle, kInlineLifecycleFn, kLibcallSimplify, kInlineDrops, kInlineCalledOnce, kInlineHotFn, kInlineHotMax, kUnswitchDeadPredFix, kUnswitchFoldSameGuards, kUnswitchParamGuards, kUnswitchSkipDecided, kUnswitchSkipLoopSelect, kPostLoadCse, kCollapsePhiThroughCopies, kNoReturnEdges, kLoopUnswitch, kBoundsCheckElim;
extern Flag kInlineRecursive;
extern Flag kInlineRecursiveDepth, kInlineRecursiveSize;
extern Flag kActorCalleeChecks;
extern Flag kActorCycleChecks;
extern Flag kActorModuleCharging;
extern Flag kReductionCheckCost;
extern Flag kActorInlineCharge;
extern Flag kActorKillUnwindOnly;
extern Flag kActorStackCheck;
extern Flag kPurityReport;
extern Flag kCsePureCalls;
extern Flag kDcePureCalls;
extern Flag kPrePureCalls;
extern Flag kLicmPureCalls;
extern Flag kLicmFpLoads;
extern Flag kLicmSpeculatePureCalls;
extern Flag kMssaPureCallUse;
extern Flag kMssaCyclePhi;
extern Flag kMssaSretDest;
extern Flag kMssaAddRrDerive;
extern Flag kAliasPtrVsLocal;
extern Flag kLicmPromoteSlots;
extern Flag kLicmSkipUncarriedLocals;
extern Flag kSra, kSraTrace, kSraLate, kSraSplitCopies, kSraFn;
extern Flag kEarlyFoldChain;
extern Flag kLicmPromoteRematOperands;
extern Flag kLicmRematChain;
extern Flag kFoldConstBranch;
extern Flag kFoldConstAsm;
extern Flag kFoldConstGlobal;
extern Flag kFoldConstGlobalImport;
extern Flag kIfConvSkipNops;
extern Flag kIfConvGlobalLoads;   // an arm's in-bounds global read is speculable (A/B)
extern Flag kStaticInitFp;        // a const FP global's constant initializer folded (A/B)
extern Flag kScevRematRoots;    // SCEV expansion re-emits a global's or frame slot's address (A/B)
extern Flag kIfConvArmCountsWork;
extern Flag kIfConvMultiPredMerge, kIfConvMultiPhi, kIfConvDiscountTransit, kIfConvKeepIvBranch,
    kSdivSignBranch, kSsaLowerSwitch, kSpeculateArms, kSpeculateArmMaxOps;
extern Flag kFoldRangeCheck;
extern Flag kFoldZeroTest;
extern Flag kFoldCompareChain;
extern Flag kIfConvKeepStateBranch;
extern Flag kIfConvKeepDivArm;
extern Flag kIfConvKeepLoadChain;
extern Flag kIfConvUmaxOneAdc;
extern Flag kIfConvAbsNeg;
extern Flag kIfConvFpBlend;
extern Flag kIfConvFpInt;       // an FP compare's integer select as a CMOVcc
extern Flag kParallelAccumulators;
extern Flag kFpParallelAccumulators;   // ParallelAcc: accumulators for an FP sum (fp-reassociate) or a vector product
extern Flag kStrictAliasing;
extern Flag kConstGlobalsUnwritten;
extern Flag kCheckPun;          // interpreter pun checker
extern Flag kTraceTbaa;         // IRGen: each scalar access and its alias tag
extern Flag kTraceConvertSource;   // IRGen: each converting ctor source, data or built, and why
extern Flag kTraceDestSlot;        // IRGen: each advertised result destination, and who takes it
extern Flag kTraceLoopVec;      // per innermost loop, the vectorizer's verdict
extern Flag kTraceSlp;          // per function, the scalar ops left reading SLP's extracted lanes
extern Flag kLoopVectorize;     // widen map loops
extern Flag kLoopVecDeferLocal;
extern Flag kLoopVecLicm;       // LICM after the vectorizer: its preheader setup out of an outer loop
extern Flag kInductionRebase;   // post-unroll: an induction's copies read the phi, not each other
extern Flag kSlpVectorize;      // SLP on straight-line FP stores
extern Flag kSlpIfConvert;      // selects formed after a full unroll, ahead of SLP
extern Flag kSlpLoopBody;       // a one-block loop's carried lanes and stores as one SLP graph
extern Flag kSlpGather;         // SLP packs lane values no other node vectorizes
extern Flag kSlpCarried;        // SLP packs a loop's accumulator phis into a vector phi
extern Flag kSlpLaneRepack;     // SLP turns scalar ops over whole vectors' lanes into vector ops
extern Flag kSlpHoistSplats;    // SLP's splats of a value from outside a loop move to its entry
extern Flag kSlpLoopBodyStores;   // a loop body of store runs alone is one SLP graph
extern Flag kSlpUnroll;           // the loops SLP vectorized go to the unroller again
extern Flag kSlpLoopBodyCse;      // a loop-body graph's vector loads of one address merge
extern Flag kLoopVecInterleave;  // vectors per outer iteration over a reduction
extern Flag kLoopVecTranspose;   // transposed accesses in an outer-loop nest
extern Flag kEnumBuildInPlace;   // IRGen: a payload-enum local built in place by its init call (A/B)
extern Flag kEnumNaturalAlign;   // TypeRegistry: payload-enum layout, natural alignment vs packed (A/B)
extern Flag kLoopVecParts;       // vector parts per iteration of a widened map loop, emitted instruction by instruction
extern Flag kLoopVecHoistChecks; // overlap checks decided outside the loops they do not change in
extern Flag kLoopVecHoistLoads;  // invariant FP loads loaded once before the vector loop (A/B)
extern Flag kLoopVecInt;         // all-integer loops and integer sums (A/B)
extern Flag kLoopVecFlatMap;     // whole-struct groups computed in place (A/B)
extern Flag kLoopVecFlatMapLoadsFirst;   // a flat map's loads ahead of its stores (A/B)
extern Flag kLoopVecOrderedFp;   // FP sums without fp-reassociate, widened in order (A/B)
extern Flag kLateLoopVectorize;  // the vectorizer over loops full unrolling made innermost (A/B)
extern Flag kLoopVecGather;      // `a[idx[i]]` in i32 lanes as VPGATHERDD (A/B)
extern Flag kLoopVecBitLanes;    // an FP loop's integer ops on its lanes' bits, as integer lanes
extern Flag kLoopVecMaskedArmGathers;   // a gather under an arm, masked by the arm's lanes
extern Flag kLoopVecIndexExt;    // a table index widened after its mask
extern Flag kLoopVecClampIndex;  // a table index from a float clamped into [0, C] (A/B)
extern Flag kLoopVecIntMerge;    // an integer loop's merge of lane values as a blend (A/B)
extern Flag kLoopVecJoinZeroBefore; // a region join's zero made before its branch
extern Flag kPhiCollapseCheck;   // PhiDestruct folds isolation copies only where no def intervenes
extern Flag kLoopVecCvtIndex;    // a table index from an FP lane's converted value
extern Flag kLoopVecF64Pairs;    // an f32 loop's doubles as two vectors of four (A/B)
extern Flag kLoopVecOrChain;     // `a || b || c`'s block mask as a | b | c (A/B)
extern Flag kLoopVecPhiGroup;    // one blend per distinct merged value (A/B)
extern Flag kLoopVecStrictConst; // a branch's `x >= C` lanes as `x > C - 1`, no complement (A/B)
extern Flag kLoopVecUnitStride;  // `p[i * s]` widened under a runtime `s == 1` check
extern Flag kLoopVecArmSkip;     // a big arm branched over when no lane takes it (A/B; 0 = off)
extern Flag kLoopVecMergeArms;   // sibling arms of one tree emitted as one tree on blended leaves (A/B)
extern Flag kLoopVecFindGroup;   // find-first windows tested a group at a time (A/B; 1 = off)
extern Flag kYmmRegionVex;       // finalizeYmmFunction: width-aware copies + VEX spill moves (A/B)
extern Flag kVexScalarEverywhere;   // those VEX forms in every function, dirty halves or not (A/B)
extern Flag kYmmVexScalarOps;    // ... + VEX scalar converts / sqrt / arithmetic / zero idiom (A/B)
extern Flag kYmmCleanBeforeLegacy; // pre-RA VZEROUPPER before a staying-legacy op met dirty (A/B)
extern Flag kIfConvBeforeUnroll;
extern Flag kIfConvBeforeThread;
extern Flag kSelectSink;        // c ? a OP b : a OP d -> a OP (c ? b : d), ahead of if-conversion
extern Flag kCseRenameSsa;
extern Flag kCseCopyLookThrough;
extern Flag kSpillRematFromLive;
extern Flag kLicmSpeculateStackLoads;
extern Flag kLicmHoistCopies;
extern Flag kLicmIgnoreSelfWiden, kLicmHoistInplaceChains, kLicmChainReuse, kLicmHoistIndexedLea;
extern Flag kLicmHoistSelfWiden;
extern Flag kLicmGateChain;
extern Flag kActorReachDebug;
extern Flag kNoTailMerge;
extern Flag kNoIfConvert;   // A/B toggle for SSA if-conversion
extern Flag kLoopRotate, kMaxCarriedRotate, kAutoProfile;
extern Flag kRotateCapPerClass;   // max-carried-rotate holds for each register file, not their sum
extern Flag kRotateColumnLoops;   // a column loop rotates past max-carried-rotate

// ---- Verify (ForcesRecompile) ----------------------------------------------
extern Flag kVerify, kFrameslotVerify, kReconStages, kHygieneVerify;
// PHORM_FORCE_RECOMPILE: treat every cached pmod older than the recompile epoch as
// stale so the program recompiles from source. For cold-compile repro / A-B (a warm
// pmod hides compile-time/layout bugs); the honest replacement for purging pmods.
// PHORM_RECOMPILE_SINCE names the stamp file whose mtime is that epoch (default: the
// process start), so a sweep of many processes compiles each module once.
extern Flag kForceRecompile, kRecompileSince;

// Crash/hang diagnostics (RuntimeOnly -- observation, no codegen effect).
// PHORM_WATCHDOG_MS: >0 arms the hang watchdog -- if no forward progress is
// signalled within this many ms, it dumps the run thread's (JIT-named) stack and
// aborts. 0 = off. "Signalled" means crash_diag::watchdogPet(), which is called
// from conphorm's per-test-case hook and NOWHERE ELSE -- so in phorm.exe nothing
// ever signals and this is a hard kill at N ms, not a hang detector.
// PHORM_MINIDUMP: crash .dmp mode -- off | light (default) | full.
extern Flag kWatchdogMs;
extern Flag kMinidump;
extern Flag kCrashInject;   // fault on purpose in N backend jobs (the crash reporter's multi-thread path)

// ---- Trace / debug / tuning (RuntimeOnly) ----------------------------------
extern Flag kPressureTrace, kWtrace, kDumpPostBelady, kPipelineTrace, kDumpPhase25;
extern Flag kBreakOnRegallocFail, kEmitPadBefore, kDumpFinal, kDumpAllocIn, kColorTrace, kDumpRegrewriteFail, kCfgDebugFn;
extern Flag kAllocPressureAudit;
extern Flag kDumpPassFn;
extern Flag kSpillTrace;
extern Flag kSpillPolicyFns;   // bisection: the newer spill policies only in these functions
extern Flag kLoopStableResidency;
extern Flag kSplitAtCall;
extern Flag kSinkSpillToDef;
extern Flag kMemPinVars;
extern Flag kMemCostModel;
extern Flag kAllocDecisions;
extern Flag kPreferCalleeCrossers, kPreferCalleeByReason;
extern Flag kMemPinOnEvict;
extern Flag kUnrollRecognize, kUnrollReport, kUnrollMetrics, kLoopReverseTrace;
extern Flag kLowerTrace, kLoopTailDupTrace, kPromoteTrace, kLicmChainCensus;
extern Flag kTraceRewrite, kEmitRewriteTrace, kTraceBlocks, kTraceInstrSize;
extern Flag kSelfEmitStats, kSelfEmitTrace, kRematObserve, kInplaceSpillNet, kDbgOverlap;
extern Flag kMssaTrace, kNudTrace, kReconTrace, kRegionalProbeProp, kDumpPostPhilower;
extern Flag kLivenessTrace;
extern Flag kNudStorage;   // next-use storage: dense | sparse | uselist (see the .cpp)
extern Flag kNudCrossCheck;   // compare the next-use build against a dense one
extern Flag kCseKillGlobal;   // CSE kill drops cross-block records unconditionally (see the .cpp)
extern Flag kTcoTrace, kDtorValidateVerbose, kEmitTimings, kTimingsDetail;
extern Flag kDumpAllocs;        // PHORM_DUMP_ALLOCS : dump live phorm-heap allocs (leaks) at end of a phorm.exe run
extern Flag kCompileTimings;
extern Flag kTimingsDump;       // PHORM_TIMINGS_DUMP : dump raw job records as JSON (Gantt/timeline)
extern Flag kGraftTimings;
extern Flag kCallTrace;         // PHORM_CALL_TRACE : duration-gated who-calls-whom cascade tracer
extern Flag kCallTraceUs;       // PHORM_CALL_TRACE_US : call-trace threshold (microseconds, default 500)
extern Flag kInlineDebug, kInlineStats, kInlineSizeProbe;
extern Flag kParallelThreads, kModulesPath, kMemReport, kMemReportAfter, kAllocSites, kAllocSitesAt, kImportUse, kGenericBodyEager, kDerivedOpEager, kOperatorSelectionTrace, kCallableLiveness, kImageQuarantine, kRecompileReason, kIfaceDump, kPayloadTypeVerify, kSharedTypeTrace, kPayloadSharedTables, kDropMaskTrace, kPayloadDumpDir, kInlineTraceFn, kBorrowCheck, kDumpBorrowFacts, kBorrowTraceFn;
extern Flag kSpecHoldFill, kSpecHoldServe, kSpecHoldJob, kSpecHoldMs;   // spec-store rendezvous test hooks
extern Flag kSpecHoldTail;   // spec-hold-tail : a module's backend tail waits for a dependent's front end (test-only)
extern Flag kPoolPerturb;      // PHORM_POOL_PERTURB : work-stealing pool race torture mode (test-only)
extern Flag kPoolStallAbortMs; // PHORM_POOL_STALL_ABORT_MS : end the process when a pool wait makes no progress this long
extern Flag kFePriority;        // PHORM_FE_PRIORITY : route critical-path FE/Load/may-suspend jobs to a high-priority queue (default off; scheduler experiment)
extern Flag kDumpDag;           // PHORM_DUMP_DAG : print the module dependency DAG + parallelism ceiling
extern Flag kCritPathSched;     // PHORM_CRITPATH_SCHED : critical-path (b-level) module dispatch order
extern Flag kCompileTrace;      // phorm_trace.h TraceCategory gate (the runtime's are in runtime_flags.h)

// ---- Aggregate-copy tier classification ------------------------------------
// Which MEM_COPY lowering an N-byte compile-time-sized copy takes. Derived
// from kInlineCopyScalarMax / kInlineCopyVectorMax so emitInlineCopy (picks
// the scratch reg class) and lower_mem_copy (picks the expansion) agree on
// the tier from a single source of truth. Defined in phorm_flags.cpp.
enum class CopyTier { Scalar, Vec128, Ymm, Rep, Memcpy };
CopyTier classifyCopyTier(size_t bytes);
// The fewest bytes classifyCopyTier gives CopyTier::Memcpy: the ladder is monotone, so every
// size from here up is a memcpy call and every smaller one an inline tier. The boundary a
// copy whose size only the run time knows (MEM_COPY_N, loop_idiom.h) is tested against.
size_t copyTierMemcpyMin();
// The scratch register an INLINE tier's MEM_COPY carries in rd: its width in bytes (0 =
// none, the Rep tier's fixed registers) and whether it is XMM-class. Shared by every
// producer of MEM_COPY so the tier -> scratch mapping has one definition. Throws for
// CopyTier::Memcpy, whose MEM_COPY carries no scratch and becomes a call after the
// optimizations (largeCopiesToCalls).
uint8_t copyTierScratchBytes(CopyTier tier, bool& isXmm);

// ---- Inline zero-fill tier classification ----------------------------------
// The memset analog of the copy tiers : which MEM_ZERO lowering an N-byte
// zero-fill takes. emitInlineZero (picks the scratch reg class) and
// lower_mem_zero (picks the expansion) agree via a single classifyZeroTier.
// Zero-specialized (xor/vpxor zero-idiom, no fill-byte broadcast); the Memzero
// tier is a memset(,0,) call. No Rep tier (would need REP_STOSB). Ymm is a
// straight-line VEX.256 reference band, empty by default. Defined in
// phorm_flags.cpp.
enum class ZeroTier { Scalar, Vec128, Ymm, Memzero };
ZeroTier classifyZeroTier(size_t bytes);
// The scratch register a tier's MEM_ZERO carries in rd, as copyTierScratchBytes: 0 = none,
// the Memzero tier, which becomes a call after the optimizations (largeCopiesToCalls).
uint8_t zeroTierScratchBytes(ZeroTier tier, bool& isXmm);
extern Flag kInlineZeroScalarMax, kInlineZeroVec128Max, kInlineZeroYmmMax;
