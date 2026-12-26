#pragma once

#include <transphorm/cfg/change_kind.h>   // ChangeKind::Cfg / Instrs / Values / All (leaf header)

#include <cstddef>
#include <cstdint>

// ============================================================================
// Pass registry -- the compiler's IR passes as an enum + descriptor table, both
// generated from ONE list (PASS_LIST below) so they can never drift.
//
// Consumers get: a stable PassId per pass, the trace string, the IR-form PHASE
// (which invariant holds after the pass), and whether the pass currently runs
// via runTransform<T> (the migration audit). The runSsaPass() funnel in
// pass_runner.h keys timing + phase-gated strict-SSA verification off this table
// so a pass declares its identity ONCE here instead of scattering string
// literals and hand-placed checks across the orchestrator.
// ============================================================================

// Which IR-form invariant holds AFTER a pass. Ordered by pipeline progression.
// Strict-SSA is valid from Build (mem2reg) through SsaRegalloc (spill
// reconstruction maintains it); PhiDestruct (OutOfSsa) ends it. MidOpt is the
// pre-SSA flat-vreg optimizer and Lowering is post-SSA codegen prep -- neither
// carries the strict-SSA invariant.
enum class PassPhase : uint8_t {
    MidOpt,        // pipeline.cpp classic opts on pre-SSA flat vreg IR
    Build,         // SSA construction (mem2reg)
    SsaOpt,        // SSA-form optimizations
    SsaRegalloc,   // SSA-based spill / colour / coalesce (SSA still valid)
    OutOfSsa,      // phi destruction and later (SSA no longer valid)
    Lowering,      // drop-elab / cc-lowering / peephole (non-SSA codegen prep)
};

// The lowest opt level a pass runs at. O0 is what
// correctness needs: valid output, and the contracts (ABI, drops, actor preemption,
// AVX state, FP results independent of -O). O1 adds cheap local cleanups, O2 the
// loop, memory and code-growing passes, O3 what is moved up out of O2 on evidence.
// ByConfig: a PipelineConfig bit already decides the pass from the level, and
// carries an override that forces it at any level (`ssa-loop-rotate`,
// `PHORM_UNROLL`, the FP load-fold switch), so the bit stays authoritative.
enum class PassLevel : uint8_t {
    O0,
    O1,
    O2,
    O3,
    ByConfig,
};

// The single source of truth. X(id, traceName, phase, viaTransform, changeKind, level):
//   id           -- PassId enum value (also the descriptor-table index).
//   traceName    -- string handed to CFG_PASS_TIME / checkStrictSsa. For the
//                   SSA-pipeline passes this MUST equal the existing
//                   CFG_PASS_TIME("Ssa::...") literal so timing keys stay stable.
//   phase        -- bare PassPhase enumerator (the macros prepend PassPhase::).
//   viaTransform -- true if the pass currently runs via runTransform<T>.
//   changeKind   -- bare ChangeKind enumerator (the macros prepend ChangeKind::).
//                   What the pass invalidates when it reports `modified`; the
//                   runSsaPass funnel invalidates + re-warms from this. AUTHORITATIVE
//                   for funnel-wired passes (the SsaOpt block); for the not-yet-
//                   wired passes (Construct / SsaRegalloc / OutOfSsa / Mid / Lower)
//                   it documents the pass's invalidation, refine when wiring.
//   level        -- bare PassLevel enumerator: the lowest level the pass runs at,
//                   checked by passRunsAt in runSsaPass and at the pipeline.cpp
//                   sites.
// Order follows execution order within each stage (documentation value).
#define PASS_LIST(X)                                                                              \
    /* pipeline.cpp mid-level optimizer: PRE-SSA flat vreg IR (no phis). */                       \
    X(MidConstProp,         "Mid::ConstProp",        MidOpt,      true , Instrs, ByConfig)         \
    X(MidCopyProp,          "Mid::CopyProp",         MidOpt,      true , Instrs, ByConfig)         \
    X(MidCSE,               "Mid::CSE",              MidOpt,      true , Instrs, ByConfig)         \
    X(MidStrengthReduce,    "Mid::StrengthReduce",   MidOpt,      true , Instrs, ByConfig)         \
    X(MidDCE,               "Mid::DCE",              MidOpt,      true , Instrs, ByConfig)         \
    X(MidLICM,              "Mid::LICM",             MidOpt,      true , Cfg   , ByConfig)         \
    /* SsaPipeline: mem2reg then SSA-form optimizations. */                                       \
    X(SsaConstruct,         "Ssa::Construct",        Build,       false, All   , O0)               \
    /* Phis that choose nothing, folded before any pass compares values by name. */               \
    X(SsaTrivialPhis,       "Ssa::TrivialPhis",      SsaOpt,      false, Instrs, O1)               \
    /* A call through a pointer to one known function, made a call to it: ahead of tail   */        \
    /* recursion, which then sees a self call made through a pointer.                    */        \
    X(SsaDirectCalls,       "Ssa::DirectCalls",      SsaOpt,      false, Instrs, O1)               \
    /* At every level: a deep self tail call runs in constant stack at -O0 too, which    */        \
    /* "TRE Exec: deep self tail recursion is a loop in framed mode too" specifies.      */        \
    X(SsaTailRecursion,     "Ssa::TailRecursion",    SsaOpt,      false, Cfg   , O0)               \
    X(SsaSra,               "Ssa::Sra",              SsaOpt,      true , Instrs, ByConfig)         \
    X(SsaLoadCSE,           "Ssa::LoadCSE",          SsaOpt,      true , Instrs, ByConfig)         \
    /* Expression CSE over what LoadCSE merged: GVN numbers loads and pure ops in ONE  */          \
    /* pass, so a merged load makes its users equal; ours are two passes.             */          \
    X(SsaPostLoadCSE,       "Ssa::PostLoadCSE",      SsaOpt,      true , Instrs, ByConfig)         \
    X(SsaStoreToLoad,       "Ssa::StoreToLoad",      SsaOpt,      true , Instrs, ByConfig)         \
    /* A local written and then copied whole, written in place: ahead of DSE, which    */          \
    /* removes the temporary's own writes once nothing reads them.                    */          \
    X(SsaCopyForward,       "Ssa::CopyForward",      SsaOpt,      true , Instrs, ByConfig)         \
    X(SsaDSE,               "Ssa::DSE",              SsaOpt,      true , Instrs, ByConfig)         \
    X(SsaNarrowIv,          "Ssa::NarrowIv",         SsaOpt,      true , Instrs, ByConfig)         \
    X(SsaCarriedLoad,       "Ssa::CarriedLoad",      SsaOpt,      true , Instrs, ByConfig)         \
    X(SsaMemRmw,            "Ssa::MemRmw",           SsaOpt,      true , Instrs, ByConfig)         \
    /* The Mid* scalar block RELOCATED onto strict-SSA IR (PHORM_MIDLEVEL_SSA).       */          \
    /* Same pass CLASSES as Mid* above -- only the placement differs.                 */          \
    /* Before the loop passes, so a loop bound a chain difference folds to a constant   */        \
    /* is one when they decide on it.                                                   */        \
    X(SsaMidCancelAdd,      "SsaMid::CancelAdd",     SsaOpt,      false, Instrs, ByConfig)         \
    X(SsaMidConstProp,      "SsaMid::ConstProp",     SsaOpt,      true , Instrs, O1)               \
    X(SsaMidCopyProp,       "SsaMid::CopyProp",      SsaOpt,      true , Instrs, O1)               \
    X(SsaMidCSE,            "SsaMid::CSE",           SsaOpt,      true , Instrs, O1)               \
    X(SsaMidStrengthReduce, "SsaMid::StrengthReduce",SsaOpt,      true , Instrs, O1)               \
    X(SsaMidDCE,            "SsaMid::DCE",           SsaOpt,      true , Instrs, O1)               \
    X(SsaMidLICM,           "SsaMid::LICM",          SsaOpt,      true , Cfg   , O2)               \
    X(SsaLoopPeel,          "Ssa::LoopPeel",         SsaOpt,      false, Cfg   , O2)               \
    X(SsaLoopVersion,       "Ssa::LoopVersion",      SsaOpt,      false, Cfg   , O2)               \
    /* A signed /2^n or %2^n of a value proven non-negative, without its rounding bias: */        \
    /* ahead of the loop transforms, whose costs count the body's instructions.         */        \
    X(SsaNonNegDivRem,      "Ssa::NonNegDivRem",     SsaOpt,      false, Instrs, O1)               \
    X(SsaLoopIdiom,         "Ssa::LoopIdiom",        SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaScanLoopSplit,     "Ssa::ScanLoopSplit",    SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaWideScan,          "Ssa::WideScan",         SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaEqExitUnroll,      "Ssa::EqExitUnroll",     SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaPreVecBytePerm,    "Ssa::PreVecBytePerm",   SsaOpt,      false, Instrs, ByConfig)         \
    X(SsaLoopVectorize,     "Ssa::LoopVectorize",    SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaUnroll,            "Ssa::Unroll",           SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaParallelAcc,       "Ssa::ParallelAcc",      SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaInductionRebase,   "Ssa::InductionRebase",  SsaOpt,      false, Instrs, ByConfig)         \
    X(SsaLateLoopVectorize, "Ssa::LateLoopVectorize", SsaOpt,     false, Cfg   , ByConfig)         \
    X(SsaVectorLoopExits,   "Ssa::VectorLoopExits",  SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaLateUnroll,        "Ssa::LateUnroll",       SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaLoopReverse,       "Ssa::LoopReverse",      SsaOpt,      false, Instrs, O2)               \
    X(SsaCseNullaryImmDefs, "Ssa::CseNullaryImmDefs",SsaOpt,      false, Instrs, O1)               \
    X(SsaCsePureCalls,      "Ssa::CsePureCalls",     SsaOpt,      false, Instrs, O2)               \
    X(SsaElimRedundantExt,  "Ssa::ElimRedundantExt", SsaOpt,      false, Instrs, O1)               \
    X(SsaFoldAddrModes,     "Ssa::FoldAddrModes",    SsaOpt,      false, Instrs, O1)               \
    X(SsaFpZeroIdiom,       "Ssa::FpZeroIdiom",      SsaOpt,      false, Instrs, O1)               \
    X(SsaFpPoolLoads,       "Ssa::FpPoolLoads",      SsaOpt,      false, Instrs, O1)               \
    /* The branches on two constants (unrolled loops' guards), so late SRA sees no dead path. */   \
    X(SsaPreSraConstProp,   "Ssa::PreSraConstProp",  SsaOpt,      true , Instrs, ByConfig)         \
    /* SRA again once full unrolling has made a local buffer's indices constants.     */          \
    X(SsaLateSra,           "Ssa::LateSra",          SsaOpt,      true , Instrs, ByConfig)         \
    X(SsaHoistIndexAddend,  "Ssa::HoistIndexAddend", SsaOpt,      false, Instrs, O2)               \
    X(SsaFoldLoadIntoAlu,   "Ssa::FoldLoadIntoAlu",  SsaOpt,      false, Instrs, O1)               \
    X(SsaBSwapRecognize,    "Ssa::BSwapRecognize",   SsaOpt,      false, Instrs, O2)               \
    /* Loop-invariant rematerializable chains to the preheader, before the FP-constant  */        \
    /* fold reads which constants are inside a loop: a loop optimization, as LICM is.   */        \
    X(SsaRematHoist,        "Ssa::RematHoist",       SsaOpt,      false, Instrs, O2)               \
    X(SsaIndVarWiden,       "Ssa::IndVarWiden",      SsaOpt,      false, Instrs, O2)               \
    X(SsaLoopGuardElim,     "Ssa::LoopGuardElim",    SsaOpt,      false, Cfg   , O2)               \
    X(SsaJumpThread,        "Ssa::JumpThread",       SsaOpt,      false, Cfg   , O2)               \
    X(SsaLowerVecMulQ,      "Ssa::LowerVecMulQ",     SsaOpt,      false, Instrs, ByConfig)         \
    /* DSE once full unrolling has written a zeroed buffer's every lane, before SLP.  */          \
    X(SsaPreSlpDSE,         "Ssa::PreSlpDSE",        SsaOpt,      true , Instrs, ByConfig)         \
    X(SsaSlpVectorize,      "Ssa::SlpVectorize",     SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaPostSlpUnroll,     "Ssa::PostSlpUnroll",    SsaOpt,      false, Cfg   , ByConfig)         \
    X(SsaLoopStrengthReduce,"Ssa::LoopStrengthReduce",SsaOpt,     false, Instrs, O2)               \
    X(SsaLoopExitValues,    "Ssa::LoopExitValues",   SsaOpt,      false, Instrs, O2)               \
    X(SsaDeadLoopDelete,    "Ssa::DeadLoopDelete",   SsaOpt,      false, Cfg   , O1)               \
    /* A loop whose latch leaves on the first iteration is straight-line code.         */          \
    X(SsaBreakBackEdge,     "Ssa::BreakBackEdge",    SsaOpt,      false, Cfg   , O2)               \
    /* Branch straight on a compare whose result was materialized as a bool and       */          \
    /* re-tested; ahead of unswitching, whose invariance test reads the guard's def.   */          \
    X(SsaFoldSetccBranch,   "Ssa::FoldSetccBranch",  SsaOpt,      false, Instrs, O1)               \
    /* Loop unswitching: clones the loop and branches on the invariant guard in a new  */          \
    /* dispatch block, so this is structural -- Cfg. It transforms at most ONE guard   */          \
    /* per invocation and the loop-close rounds re-run it, so a second candidate is    */          \
    /* taken against fresh analyses rather than stale ones.                            */          \
    X(SsaLoopUnswitch,      "Ssa::LoopUnswitch",     SsaOpt,      false, Cfg   , O2)               \
    X(SsaLoopRotate,        "Ssa::LoopRotate",       SsaOpt,      false, Cfg   , ByConfig)         \
    /* At every level: a program's floating-point results must not depend on -O. */               \
    /* FpRecurrenceMark only sets FLAG_FP_UNFUSED, which no analysis reads.          */               \
    X(SsaFpRecurrenceMark,  "Ssa::FpRecurrenceMark", SsaOpt,      false, Instrs, O0)               \
    X(SsaFpContract,        "Ssa::FpContract",       SsaOpt,      false, Instrs, O0)               \
    X(SsaFoldFpLoadIntoSse, "Ssa::FoldFpLoadIntoSse",SsaOpt,      false, Instrs, ByConfig)         \
    X(SsaFoldVecLoad,       "Ssa::FoldVecLoad",      SsaOpt,      false, Instrs, O1)               \
    X(SsaPostUnrollCSE,     "Ssa::PostUnrollCSE",    SsaOpt,      true , Instrs, O1)               \
    X(SsaPostUnrollDCE,     "Ssa::PostUnrollDCE",    SsaOpt,      true , Instrs, O1)               \
    X(SsaPostUnrollSimplify,"Ssa::PostUnrollSimplify",SsaOpt,     true , Cfg   , ByConfig)         \
    X(SsaLowerVecGather,    "Ssa::LowerVecGather",   SsaOpt,      false, Instrs, ByConfig)         \
    X(SsaWideBlockMoves,    "Ssa::WideBlockMoves",   SsaOpt,      false, Instrs, O1)               \
    X(SsaAlignLocals,       "Ssa::AlignLocals",      SsaOpt,      false, Instrs, O1)               \
    X(SsaConstraintSplits,  "Ssa::ConstraintSplits", SsaOpt,      false, Instrs, O0)               \
    X(SsaSelectSink,        "Ssa::SelectSink",       SsaOpt,      false, Instrs, O2)               \
    X(SsaIfConvertSsa,      "Ssa::IfConvertSsa",     SsaOpt,      false, Cfg   , O2)               \
    /* A select of 1 / 0, or of x and x +- 1, as the compare's bit and an add.         */          \
    X(SsaSelectSetcc,       "Ssa::SelectSetcc",      SsaOpt,      false, Instrs, O2)               \
    X(SsaSimplifyCfg,       "Ssa::SimplifyCfg",      SsaOpt,      false, Cfg   , O1)               \
    X(SsaLateSimplifyCfg,   "Ssa::LateSimplifyCfg",  SsaOpt,      false, Cfg   , O1)               \
    /* Constant propagation after jump threading, which copies blocks where an input   */          \
    /* is a known constant: LLVM runs InstCombine/SCCP after JumpThreading likewise.  */          \
    X(SsaLateConstProp,     "Ssa::LateConstProp",    SsaOpt,      true , Instrs, O1)               \
    /* The remat-chain hoist again: the CFG simplify above mints loop-invariant        */          \
    /* constants (a bit-test mask) after the early hoist ran. MachineLICM is late too. */          \
    X(SsaLateRematHoist,    "Ssa::LateRematHoist",   SsaOpt,      false, Instrs, O2)               \
    X(SsaSdivSignBranch,    "Ssa::SdivSignBranch",   SsaOpt,      false, Cfg   , O2)               \
    X(SsaLowerSwitch,       "Ssa::LowerSwitch",      SsaOpt,      false, Cfg   , O2)               \
    X(SsaSpeculateArms,     "Ssa::SpeculateArms",    SsaOpt,      false, Cfg   , O2)               \
    /* Inserts the preemption checks of the functions an actor can reach: required.   */          \
    X(SsaReductionCost,     "Ssa::ReductionCost",    SsaOpt,      false, Instrs, O0)               \
    /* At every level under actor-inline-charge: the PREEMPT_CHECK op form is specified   */        \
    /* wherever the SSA allocator runs ("a check with an owned local alive across it ...").*/        \
    X(SsaInlineCharge,      "Ssa::InlineCharge",     SsaOpt,      false, Instrs, O0)               \
    X(SsaLatchIvSink,       "Ssa::LatchIvSink",      SsaOpt,      true , Instrs, O2)               \
    X(SsaZextNonNeg,        "Ssa::ZextNonNeg",       SsaOpt,      false, Instrs, O1)               \
    X(SsaNarrowZextMask,    "Ssa::NarrowZextMask",   SsaOpt,      false, Instrs, O1)               \
    /* After every optimization, before CallSplits: a large constant MEM_COPY as the      */        \
    /* memcpy call it is emitted as (libcall_simplify.h). Mandatory: lower_mem_copy has   */        \
    /* no expansion for that tier.                                                        */        \
    X(SsaLargeCopyCalls,    "Ssa::LargeCopyCalls",   SsaOpt,      false, Instrs, O0)               \
    X(SsaNarrowWideLoads,   "Ssa::NarrowWideLoads",  SsaOpt,      false, Instrs, O1)               \
    /* A constant whose only uses are stores, stored as an immediate: after every pass     */        \
    /* that matches a store by its value register or reads a constant from its MOV_RI.     */        \
    X(SsaFoldStoreImm,      "Ssa::FoldStoreImm",     SsaOpt,      false, Instrs, O1)               \
    /* A movq / movd of an XMM value whose only uses are stores, stored from the XMM: the  */        \
    /* same placement, the same driver (store_imm.h).                                     */        \
    X(SsaFoldStoreBits,     "Ssa::FoldStoreBits",    SsaOpt,      false, Instrs, O1)               \
    /* A variable shift as shlx / shrx / sarx: after every pass that reads a shift by its */        \
    /* legacy opcode, before allocation would seat the count in rcx.                      */        \
    X(SsaFlaglessShifts,    "Ssa::FlaglessShifts",   SsaOpt,      false, Instrs, O1)               \
    /* VZEROUPPER before an op that stays legacy-SSE where the ymm uppers may be dirty: */         \
    /* before allocation, which spills a 32-byte value live across it, as at a call.   */          \
    X(SsaYmmCleanBeforeLegacy,"Ssa::YmmCleanBeforeLegacy",SsaOpt, false, Instrs, O0)               \
    /* SSA-based regalloc: SSA maintained until PhiDestruct. */                                   \
    X(SsaCallSplits,        "Ssa::CallSplits",       SsaRegalloc, false, Instrs, O0)               \
    X(SsaFmaLoadOperand,    "Ssa::FmaLoadOperand",   SsaRegalloc, false, Instrs, ByConfig)         \
    X(SsaTieGatherMasks,    "Ssa::TieGatherMasks",   SsaRegalloc, false, Instrs, ByConfig)         \
    /* A stack-passed aggregate parameter addressed in slot form, and its unwritten bytes */      \
    /* as remat roots: last before allocation, after every pass that reads an address.    */      \
    X(SsaArgSlotForm,       "Ssa::ArgSlotForm",      SsaRegalloc, false, Instrs, O1)               \
    X(SsaLiveAcrossCall,    "Ssa::LiveAcrossCall",   SsaRegalloc, false, Instrs, O0)               \
    X(SsaSpillColor,        "Ssa::SpillColor",       SsaRegalloc, false, All   , O0)               \
    X(SsaPhiAlignColor,     "Ssa::PhiAlignColor",    SsaRegalloc, false, Instrs, O0)               \
    X(SsaCoalesce,          "Ssa::Coalesce",         SsaRegalloc, false, Instrs, O0)               \
    /* Out of SSA: phi destruction and later. Strict-SSA no longer holds. */                      \
    X(SsaPhiDestruct,       "Ssa::PhiDestruct",      OutOfSsa,    false, Cfg   , O0)               \
    X(SsaIfConvertDiamond,  "Ssa::IfConvertDiamond", OutOfSsa,    false, Cfg   , O1)               \
    X(SsaRegRewrite,        "Ssa::RegRewrite",       OutOfSsa,    false, Instrs, O0)               \
    /* pipeline.cpp lowering / codegen prep (non-SSA). */                                         \
    X(DropElaboration,      "Lower::DropElaboration",Lowering,    true , Instrs, O0)               \
    X(TailCallOpt,          "Lower::TailCallOpt",    Lowering,    true , Cfg   , ByConfig)         \
    X(CCLowering,           "Lower::CCLowering",     Lowering,    true , Instrs, O0)               \
    X(LegacyRegAlloc,       "Lower::LegacyRegAlloc", Lowering,    true , All   , O0)               \
    X(CopyEliminationSsa,   "Lower::CopyElimSsa",    Lowering,    true , Instrs, O0)               \
    X(Peephole,             "Lower::Peephole",       Lowering,    true , Instrs, ByConfig)         \
    /* pipeline.cpp machine passes after allocation, gated by passRunsAt at their site. */        \
    /* Required: an unreachable block keeps its virtual registers (the allocator rewrites */        \
    /* reachable blocks only), and the spec publisher and pmod writer read every block.    */        \
    X(RemoveUnreachable,    "RemoveUnreachable",     Lowering,    false, Cfg   , O0)               \
    X(CfgSimplifyMachine,   "CfgSimplify",           Lowering,    false, All   , O1)               \
    X(SlotReloadFold,       "SlotReloadFold",        Lowering,    false, Instrs, O1)               \
    X(SlotBitCastFold,      "SlotBitCastFold",       Lowering,    false, Instrs, O1)               \
    X(SlotRmwFuse,          "SlotRmwFuse",           Lowering,    false, Instrs, O1)               \
    X(LeaBaseFold,          "LeaBaseFold",           Lowering,    false, Instrs, O1)               \
    X(LoopTailDup,          "LoopTailDup",           Lowering,    false, Cfg   , O2)               \
    X(FsmThread,            "FsmThread",             Lowering,    false, Cfg   , O2)               \
    X(BlockLayout,          "BlockLayout",           Lowering,    false, Instrs, O1)               \
    /* Every function's scalar FP ops in their VEX forms (fewer register copies): codegen   */        \
    /* quality, so O1. A ymm region's twins (YmmFinalize, the AVX state contract) are O0.   */        \
    X(VexScalarEverywhere,  "VexScalarEverywhere",   Lowering,    false, Instrs, O1)               \
    X(BreakFpCopyDeps,      "BreakFpCopyDeps",       Lowering,    false, Instrs, O1)               \
    X(BreakConvertDeps,     "BreakConvertDeps",      Lowering,    false, Instrs, O1)

enum class PassId : uint16_t {
#define PASS_ENUM_(id, name, phase, viaXform, ck, level) id,
    PASS_LIST(PASS_ENUM_)
#undef PASS_ENUM_
    Count
};

struct PassDesc {
    PassId      id;
    const char* traceName;
    PassPhase   phase;
    bool        viaTransform;
    uint32_t    changeKind;    // ChangeKind mask the pass invalidates when modified
    PassLevel   minLevel;      // the lowest opt level the pass runs at
};

// O(1) descriptor lookup, indexed by PassId ordinal. Table and enum are the same
// list in the same order (both from PASS_LIST), so they cannot drift.
const PassDesc& passDesc(PassId id);

// True iff strict-SSA is a valid post-condition of this pass -- i.e. the
// per-pass strict-SSA verifier should run after it. Holds for the SSA-form
// phases (Build / SsaOpt / SsaRegalloc) and NOT for pre-SSA (MidOpt) or
// post-SSA (OutOfSsa / Lowering) passes, whose IR legitimately violates
// single-def-dominates-use. This is the phase marker the AnalysisManager lacks,
// which is why an automatic check keyed on invalidate() alone is unsound.
bool passPreservesSsa(PassId id);

// True iff the pass runs at `optLevel`, the compile's level as CFG::optLevel
// carries it: at or above the pass's minLevel, or always for a ByConfig pass (its
// PipelineConfig bit decides). A negative level is a CFG no pipeline stamped (a
// harness driving SsaPipeline directly), where every pass runs.
bool passRunsAt(PassId id, int optLevel);
