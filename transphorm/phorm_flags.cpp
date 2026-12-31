// ============================================================================
// phorm_flags.cpp -- definitions for every compiler Flag (see phorm_flags.h).
// The one auditable table of the flag surface + its CacheImpact classification.
// ============================================================================

#include <transphorm/phorm_flags.h>

#include <platphorm/phorm_asan.h>   // PHORM_ASAN_BUILD: kPoolStallAbortMs's default

#include <algorithm>   // std::max: copyTierMemcpyMin
#include <stdexcept>
#include <string>

// Opt-aware defaults, evaluated ON DEMAND per compile by Flag::valueAtOptLevel.
// There is no process-global rebake.
static bool framelessByOptLevel(int optLevel) { return optLevel >= 1; }
static bool tcoByOptLevel(int optLevel)        { return optLevel >= 1; }

// ---- Build mode / codegen (ModuleOutput) -----------------------------------
Flag kSsaRegalloc{"ssa-regalloc", FlagTier::Internal, CacheImpact::ModuleOutput,
                  false, "SSA register allocator at -O0 (=1; the default there is legacy linear-scan; -O1 and up always SSA)"};
// emitInlineCopy tier boundaries. Every compile-time-sized aggregate copy
// becomes a MEM_COPY ; lower_mem_copy picks the JIT expansion by size. Both
// ModuleOutput (they change emitted bytes -> recompile pmods) and tunable
// without a rebuild for sweeps (PHORM_INLINE_COPY_SCALAR_MAX / _VECTOR_MAX).
Flag kInlineCopyScalarMax{"inline-copy-scalar-max", FlagTier::Internal, CacheImpact::ModuleOutput,
                          32,   "max bytes for the scalar (GPR mov-pair) copy tier; above -> VEX.128"};
Flag kInlineCopyVec128Max{"inline-copy-vec128-max", FlagTier::Internal, CacheImpact::ModuleOutput,
                          256,  "max bytes for the inline VEX.128 copy tier; above -> memcpy call (default)"};
// The VEX.128 copy and fill tiers write 16-byte chunks then an 8 and a 4, no byte twice
// (vec128Pieces); off, the final 16-byte chunk overlaps at n - 16 as before 2026-12-20.
Flag kVec128NoOverlap{"vec128-no-overlap", FlagTier::Internal, CacheImpact::ModuleOutput,
                      true, "VEX.128 copy/fill: 16-byte chunks then 8 and 4 bytes, no overlapping final chunk"};
// Opt-in reference tiers. Their max defaults EQUAL vec128-max so the Ymm/Rep
// bands are empty and large copies take the memcpy call. Raise above vec128-max
// (and, for rep, above ymm-max) to route large copies through the aligned YMM
// loop / rep movsb instead -- kept for reference/experimentation ; both lose to
// a memcpy call at every measured size.
Flag kInlineCopyYmmMax   {"inline-copy-ymm-max",    FlagTier::Internal, CacheImpact::ModuleOutput,
                          256,  "opt-in: > vec128-max enables the aligned YMM loop up to here"};
Flag kInlineCopyRepMax   {"inline-copy-rep-max",    FlagTier::Internal, CacheImpact::ModuleOutput,
                          256,  "opt-in: > ymm-max enables rep movsb up to here"};

// Classify an N-byte copy into its lowering tier. Single source of truth for
// emitInlineCopy (which emits MEM_COPY for the inline tiers and a plain memcpy
// call for Memcpy) and lower_mem_copy (the MEM_COPY expansion). Reads the flags
// once each (cached statics ; fixed per process). The `< 16` / `< 32` floors
// keep a vector tier from being chosen below its chunk width if a sweep lowers a
// boundary (VEX.128 needs n>=16; VEX.256, whose final chunk overlaps at offset
// n - 32, needs n>=32). Ymm/Rep are skipped when their max
// <= the previous tier's max (the default), so the ladder collapses to
// scalar -> VEX.128 -> memcpy.
CopyTier classifyCopyTier(size_t bytes) {
    static const size_t scalarMax = static_cast<size_t>(kInlineCopyScalarMax.asInt());
    static const size_t vec128Max = static_cast<size_t>(kInlineCopyVec128Max.asInt());
    static const size_t ymmMax    = static_cast<size_t>(kInlineCopyYmmMax.asInt());
    static const size_t repMax    = static_cast<size_t>(kInlineCopyRepMax.asInt());
    if (bytes <= scalarMax || bytes < 16) return CopyTier::Scalar;
    // VEX.128 writes 16-byte chunks then an 8 and a 4 (vec128Pieces): a size that leaves
    // 1-3 bytes has no XMM move to finish it without overlapping, and goes to the GPR tier.
    static const bool noOverlap = kVec128NoOverlap.asBool();
    if (bytes <= vec128Max || bytes < 32)
        return bytes % 4 == 0 || !noOverlap ? CopyTier::Vec128 : CopyTier::Scalar;
    if (bytes <= ymmMax)                  return CopyTier::Ymm;   // empty by default
    if (bytes <= repMax)                  return CopyTier::Rep;   // empty by default
    return CopyTier::Memcpy;
}

size_t copyTierMemcpyMin() {
    // classifyCopyTier's inline tiers, each a bound below which it answers that tier: the
    // largest of them, plus one.
    static const size_t memcpyMin =
        std::max({static_cast<size_t>(kInlineCopyScalarMax.asInt()), size_t(15),
                  static_cast<size_t>(kInlineCopyVec128Max.asInt()), size_t(31),
                  static_cast<size_t>(kInlineCopyYmmMax.asInt()),
                  static_cast<size_t>(kInlineCopyRepMax.asInt())}) + 1;
    return memcpyMin;
}

uint8_t copyTierScratchBytes(CopyTier tier, bool& isXmm) {
    switch (tier) {
        case CopyTier::Scalar: isXmm = false; return 8;    // 8-byte chunk temp
        case CopyTier::Vec128: isXmm = true;  return 16;
        case CopyTier::Ymm:    isXmm = true;  return 32;
        case CopyTier::Rep:    isXmm = false; return 0;    // rep movsb: fixed registers
        case CopyTier::Memcpy: break;
    }
    throw std::runtime_error("copyTierScratchBytes: the Memcpy tier is a call and has no MEM_COPY scratch");
}

// emitInlineZero tier boundaries -- the memset analog of the copy boundaries.
// Same ModuleOutput + sweepable-without-rebuild treatment. Defaults mirror the
// copy ladder (scalar <= 32, vec128 <= 256) ; ymm-max defaults EQUAL vec128-max
// so the straight-line VEX.256 reference band is empty and large fills take the
// memset call.
Flag kInlineZeroScalarMax{"inline-zero-scalar-max", FlagTier::Internal, CacheImpact::ModuleOutput,
                          32,  "max bytes for the scalar (zeroed-GPR store) zero tier; above -> VEX.128"};
// Zero's inline/call crossover sits FAR above copy's 256: a zero-fill has no
// loads and half the memory traffic, so a sweep of struct sizes (2x-repeated, JIT) shows inline VEX.128 beating the memset call +45% at 512B
// and +14% at 1024B, then losing -21% at 2048B and -49% at 4096B. 1024 is the
// measured boundary.
Flag kInlineZeroVec128Max{"inline-zero-vec128-max", FlagTier::Internal, CacheImpact::ModuleOutput,
                          1024, "max bytes for the inline VEX.128 zero tier; above -> memset call (default)"};
Flag kInlineZeroYmmMax   {"inline-zero-ymm-max",    FlagTier::Internal, CacheImpact::ModuleOutput,
                          1024, "opt-in: > vec128-max enables the straight-line VEX.256 zero band up to here"};

uint8_t zeroTierScratchBytes(ZeroTier tier, bool& isXmm) {
    switch (tier) {
        case ZeroTier::Scalar:  isXmm = false; return 8;    // 8-byte chunk temp
        case ZeroTier::Vec128:  isXmm = true;  return 16;
        case ZeroTier::Ymm:     isXmm = true;  return 32;
        case ZeroTier::Memzero: isXmm = false; return 0;    // no scratch: a call later
    }
    throw std::runtime_error("zeroTierScratchBytes: unknown zero tier");
}

// Classify an N-byte zero-fill into its lowering tier. Single source of truth
// for emitInlineZero (scratch reg class in rd) and lower_mem_zero (expansion).
// The `< 16` / `< 32` floors keep a vector tier from being chosen below its chunk
// width if a sweep lowers a boundary (VEX.256's final chunk overlaps at n - 32).
// Ymm is skipped when its max <= vec128-max (the default), collapsing the ladder
// to scalar -> VEX.128 -> memset.
ZeroTier classifyZeroTier(size_t bytes) {
    static const size_t scalarMax = static_cast<size_t>(kInlineZeroScalarMax.asInt());
    static const size_t vec128Max = static_cast<size_t>(kInlineZeroVec128Max.asInt());
    static const size_t ymmMax    = static_cast<size_t>(kInlineZeroYmmMax.asInt());
    if (bytes <= scalarMax || bytes < 16) return ZeroTier::Scalar;
    // As classifyCopyTier: the VEX.128 tier stores without overlap, so 1-3 leftover bytes
    // send the fill to the GPR tier.
    static const bool noOverlap = kVec128NoOverlap.asBool();
    if (bytes <= vec128Max || bytes < 32)
        return bytes % 4 == 0 || !noOverlap ? ZeroTier::Vec128 : ZeroTier::Scalar;
    if (bytes <= ymmMax)                  return ZeroTier::Ymm;   // empty by default
    return ZeroTier::Memzero;
}
Flag kOmitFp     {"omit-fp", FlagTier::Internal, CacheImpact::ModuleOutput,
                  framelessByOptLevel,
                  "frame-pointer omission: framed at -O0, frameless at -O1/-O2"};
Flag kTco        {"tco", FlagTier::Internal, CacheImpact::ModuleOutput,
                  tcoByOptLevel,
                  "tail-call frame reuse: off at -O0, on at -O1/-O2"};
Flag kNoCoalesce {"no-coalesce", FlagTier::Internal, CacheImpact::ModuleOutput,
                  false, "disable register coalescing"};
// A/B / rollback toggle (legacy -O0 allocator only). DEFAULT OFF: div/indirect-call
// results get SOFT specificReg hints (the emitters already move the result / read
// rs1's reg), so the O(intervals) REQUIRED_REG eviction scan + its coalesce guard
// are dead. =1 restores the hard REQUIRED_REG + eviction path. The default path
// leaves the eviction out for SIMPLICITY -- its compile-time effect is net-zero
// (the eviction rarely fires). ModuleOutput so a toggle re-keys pmods.
Flag kLegacyReqRegEvict {"legacy-reqreg-evict", FlagTier::Internal, CacheImpact::ModuleOutput,
                  false, "legacy alloc: =1 restores hard REQUIRED_REG + eviction for div/indirect-call results (default: soft specificReg, no eviction)"};

CodegenFlags snapshotCodegenFlags(int optLevel) {
    // Sample the opt-aware codegen flags for THIS compile's opt level without
    // touching the global baked value (valueAtOptLevel honors env/CLI overrides).
    return { kOmitFp.valueAtOptLevel(optLevel), kTco.valueAtOptLevel(optLevel) };
}

bool ssaRegallocAtOptLevel(int optLevel) {
    // -O1 and above force SSA regardless of the flag, so a build is never a
    // mix of allocators. Mirrors what optLevelToConfig stamps onto the config.
    return kSsaRegalloc.asBool() || optLevel >= 1;
}

bool autoInlineAtOptLevel(int optLevel) {
    return !kNoInline.asBool() && optLevel >= 1;
}

bool framelessAtOptLevel(int optLevel) {
    return snapshotCodegenFlags(optLevel).omitFp && ssaRegallocAtOptLevel(optLevel);
}

// ---- Optimizer pass gates (ModuleOutput) -----------------------------------
Flag kSkipConstProp     {"skip-const-prop",      FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable constant propagation"};
Flag kSkipCopyProp      {"skip-copy-prop",       FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable copy propagation"};
Flag kSkipDce           {"skip-dce",             FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable dead-code elimination"};
Flag kSkipStrengthReduce{"skip-strength-reduce", FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable strength reduction"};
Flag kSkipTco           {"skip-tco",             FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable tail-call optimization"};
Flag kSkipPeephole      {"skip-peephole",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable peephole optimization"};
Flag kFoldDominatedLimit {"fold-dominated-limit", FlagTier::Internal, CacheImpact::ModuleOutput, -1, "stop dominated-branch folding after this many folds, process-wide (-1 = unlimited); a bisect handle"};
Flag kFoldDominatedBranches {"fold-dominated-branches", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CFG simplify: replace a conditional branch with a jump when a dominating branch on the same condition already decided it. Default ON"};
Flag kJumpThreadPrefix {"jump-thread-prefix", FlagTier::Internal, CacheImpact::ModuleOutput, true, "path jump threading: when the whole walk cannot be threaded, thread the longest prefix of it that decides a branch and bypasses soundly. Default ON"};
Flag kFoldTrivialPhis {"fold-trivial-phis", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CFG simplify: rewrite a phi whose inputs all trace to one value (itself aside) as a copy of that value. Default ON"};
Flag kInlineLargeFunctionInsns {"inline-large-function-insns", FlagTier::Internal, CacheImpact::ModuleOutput, 13500, "inliner: a function whose size (inline cost units) passes this is large, and may grow by inlining only by inline-large-function-growth percent"};
Flag kInlineLargeFunctionGrowth {"inline-large-function-growth", FlagTier::Internal, CacheImpact::ModuleOutput, 100, "inliner: the percent a large function may grow by inlining, over the biggest body involved"};
Flag kInlineGrowthNoCost {"inline-growth-no-cost", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "inliner: an expansion no bigger than the call it replaces is not growth, so the large-function growth limit does not refuse it"};
Flag kInlineGrowthLoopLeaf {"inline-growth-loop-leaf", FlagTier::Tuning, CacheImpact::ModuleOutput, 4, "inliner: how many times the large-function growth limit a body no call survives in may use at a site inside a loop (1 = the limit itself)"};
Flag kInlineLoopExit {"inline-loop-exit", FlagTier::Internal, CacheImpact::ModuleOutput, true, "inliner: a statement in a loop that always leaves it (return, break, a call that cannot return) is priced at the loop depth it leaves to, not as per-iteration code"};
Flag kCallArgColorHint {"call-arg-color-hint", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA colouring: prefer, for a value passed as a register argument, the register the call passes it in. Default ON"};
Flag kLateConstProp {"late-const-prop", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA: run constant propagation again after jump threading, which copies blocks where an input is a known constant. Default ON"};
Flag kCombineBytePermutations {"combine-byte-permutations", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA: rewrite an or/xor/add of byte slices of one register or memory word as a bswap, a wide load, or a wide load + bswap. Default ON"};
Flag kMergeByteStores {"merge-byte-stores", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA: merge consecutive narrow stores of the byte slices of one value into one wide store (bswapped when the bytes are reversed). Default ON"};
Flag kLateRematHoist {"late-remat-hoist", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA: hoist loop-invariant constants out of loops again after the late CFG simplify, which mints new ones (a bit-test mask). Default ON"};
Flag kLicmUpdateMssa {"licm-update-mssa", FlagTier::Internal, CacheImpact::ModuleOutput, true, "LICM: keep MemorySSA valid across a hoist by renumbering it (LLVM MemorySSAUpdater) instead of rebuilding it for the next loop. Default ON"};
Flag kVerifyLicmUpdates {"verify-licm-updates", FlagTier::Internal, CacheImpact::RuntimeOnly, false, "check every analysis LICM keeps across a hoist (MemorySSA, the pressure gate's liveness) against a rebuild, and throw if they differ"};
Flag kMergeDuplicatePhis {"merge-duplicate-phis", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CFG simplify: rewrite a phi that receives the same value as an earlier phi in its block on every edge as a copy of it. Default ON"};
Flag kHoistCommonCode {"hoist-common-code", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CFG simplify: when both arms of a branch compute the same pure value, compute it once above the branch. Default ON"};
Flag kHoistCommonUnordered {"hoist-common-unordered", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CFG simplify: hoist a value both arms compute at different positions, not only in lockstep"};
Flag kLateSimplifyCfg {"late-simplify-cfg", FlagTier::Internal, CacheImpact::ModuleOutput, true, "run the SSA CFG simplifier again after the late load-CSE and CSE, to fold branches their merges decided. Default ON"};
Flag kDeadReloadElim {"dead-reload-elim", FlagTier::Internal, CacheImpact::ModuleOutput, true, "register allocation: remove every RELOAD whose result nothing reads, right after spilling, before coloring. Default ON"};
Flag kLoadCseFixpoint {"load-cse-fixpoint", FlagTier::Internal, CacheImpact::ModuleOutput, true, "load CSE: run rounds until none merges a load, since one round's renames can make two addresses identical. Default ON"};
Flag kCopyPropZeroLea {"copyprop-zero-lea", FlagTier::Internal, CacheImpact::ModuleOutput, true, "copy propagation: rewrite an unindexed zero-displacement lea between virtual registers as the register copy it is, then propagate it. Default ON"};
Flag kFoldFpIdentity {"fold-fp-identity", FlagTier::Internal, CacheImpact::ModuleOutput, true, "constant propagation: x - (+0), x + (-0), x * 1 and x / 1 become a move of x"};
Flag kFoldIntIdentity {"fold-int-identity", FlagTier::Internal, CacheImpact::ModuleOutput, true, "constant propagation: x - 0, x + 0, x | 0, x ^ 0 and x & -1 become a move of x, or a narrow unsigned x's zero-extension"};
Flag kFoldIntAbsorb {"fold-int-absorb", FlagTier::Internal, CacheImpact::ModuleOutput, true, "constant propagation: x * 0 and x & 0 become the constant 0"};
Flag kFoldKnownSetcc {"fold-known-setcc", FlagTier::Internal, CacheImpact::ModuleOutput, true, "constant propagation: a SETcc reading the flags of a compare of two constants becomes its 0 or 1"};
Flag kFoldSetccBranch {"fold-setcc-branch", FlagTier::Internal, CacheImpact::ModuleOutput, true, "branch on a compare directly when its result was materialized as a bool only to be re-tested"};
Flag kFoldEqCompareOffset {"fold-eq-compare-offset", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CFG simplify: when every reader of x + c is a ZF-only compare or a constant add, rewrite them all to read x (x == K - c, x + (c + c2)). Default ON"};
Flag kSdivPow2SingleShift {"sdiv-pow2-single-shift", FlagTier::Internal, CacheImpact::ModuleOutput, true, "signed x/2 and x%2: take the rounding bias as one logical shift of x instead of an arithmetic then a logical shift"};
Flag kSdivMagic           {"sdiv-magic",             FlagTier::Internal, CacheImpact::ModuleOutput, true, "signed 32-bit x/d and x%d by a constant d that is not a power of two: multiply by d's magic reciprocal instead of idiv"};
Flag kUdivMagic           {"udiv-magic",             FlagTier::Internal, CacheImpact::ModuleOutput, true, "unsigned 32-bit x/d and x%d by a constant d that is not a power of two: the high half of a multiply by d's magic reciprocal instead of div"};
Flag kLoopIdiomFill       {"loop-idiom-fill",        FlagTier::Internal, CacheImpact::ModuleOutput, true, "turn a counted loop whose only effect is a strided store of one value into a rep-stos fill"};
Flag kLoopIdiomCopy       {"loop-idiom-copy",        FlagTier::Internal, CacheImpact::ModuleOutput, true, "turn a counted loop whose only effect is copying elements into one memcpy past its size threshold"};
Flag kFillIdiomMinElems   {"fill-idiom-min-elems",   FlagTier::Tuning,   CacheImpact::ModuleOutput, 80,   "smallest fill, in elements, loop-idiom-fill hands to rep stos; shorter runs keep the loop"};
Flag kCopyIdiomScalarMinBytes {"copy-idiom-scalar-min-bytes", FlagTier::Tuning, CacheImpact::ModuleOutput, 768, "smallest copy, in bytes, loop-idiom-copy hands to memcpy from a loop of scalar elements (one the vectorizer widens); a struct element uses the copy tiers"};
Flag kLoopIdiomMask       {"loop-idiom-mask",        FlagTier::Internal, CacheImpact::ModuleOutput, true, "turn a 16-, 32- or 64-trip loop building a bitmask of byte equalities into vector compares and a movemask"};
Flag kLoopIdiomMaskHoist  {"loop-idiom-mask-hoist",  FlagTier::Internal, CacheImpact::ModuleOutput, true, "loop-idiom-mask places each broadcast out of every enclosing loop that runs the mask loop each iteration and keeps its byte invariant; off = the mask loop's preheader"};
Flag kLoopIdiomMaskHoistOnly {"loop-idiom-mask-hoist-only", FlagTier::Debug, CacheImpact::ModuleOutput, "", "loop-idiom-mask-hoist applies only in functions whose name contains this text (bisection); empty = all"};
Flag kActorKillUnwindOnly {"actor-kill-unwind-only", FlagTier::Debug, CacheImpact::ModuleOutput, "", "a kill's unwind edges go only in functions whose name contains this text (bisection); empty = all"};
Flag kLoopIdiomMaskOnly   {"loop-idiom-mask-only",   FlagTier::Debug,    CacheImpact::ModuleOutput, "",   "loop-idiom-mask replaces only in functions whose name contains this text (bisection); empty = all"};
Flag kPeepholeCrossBlockCmp {"peephole-cross-block-cmp", FlagTier::Internal, CacheImpact::ModuleOutput, true, "drop a compare that repeats its single predecessor's last flag-setting instruction with its inputs unchanged. Default ON"};
Flag kSkipCse           {"skip-cse",             FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable common-subexpression elimination"};
Flag kSkipLicm          {"skip-licm",            FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable loop-invariant code motion"};
Flag kSkipLoadCse       {"skip-load-cse",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable load CSE"};
Flag kLoadCsePressureGate {"load-cse-pressure-gate", FlagTier::Internal, CacheImpact::ModuleOutput, true, "load CSE: pair a cross-block imprecise load when the region has register headroom, instead of refusing every such pair. Default ON; =0 refuses every such pair."};
Flag kRematHoistReserve {"remat-hoist-reserve",   FlagTier::Tuning,   CacheImpact::ModuleOutput, 0,     "registers per class the remat-chain hoist leaves unspent for later passes"};
Flag kAddrHoistInvIndex {"addr-hoist-invariant-index", FlagTier::Internal, CacheImpact::ModuleOutput, true, "address folding: rewrite [B + (v + w)*s] with B and w loop-invariant as [(B + w*s) + v*s], computing B + w*s once in the preheader. Default ON"};
Flag kDceDeadPureAsm {"dce-dead-pure-asm", FlagTier::Internal, CacheImpact::ModuleOutput, true, "DCE: remove an #asm block of pure register arithmetic (no memory, no pin mode) whose outputs are all dead. Default ON"};
Flag kDceDeadAsmInputs {"dce-dead-asm-inputs", FlagTier::Internal, CacheImpact::ModuleOutput, true, "DCE: with a dead pure #asm block, also remove the COPYs that load its input registers. Default ON"};
Flag kDceDeadCompares {"dce-dead-compares", FlagTier::Internal, CacheImpact::ModuleOutput, true, "DCE: remove a register or immediate compare whose flags are redefined in its block before anything reads them. Default ON"};
Flag kDceDeadPhiWebs {"dce-dead-phi-webs", FlagTier::Internal, CacheImpact::ModuleOutput, true, "DCE: remove values that feed only each other (a loop-carried cycle nothing else reads: phis, and the instructions stepping them). Default ON"};
Flag kReassocTwoLinkLea {"reassoc-two-link-lea", FlagTier::Internal, CacheImpact::ModuleOutput, true, "reassociation: rewrite a two-link add chain when it collapses to one lea (base + t*s + c). Default ON"};
Flag kReassocRootPlacement {"reassoc-root-placement", FlagTier::Internal, CacheImpact::ModuleOutput, true, "reassociation: when a chain's own slots cannot hold the rewrite (an addend defined too late), emit it at the chain's root instead of declining. Default ON"};
Flag kAddrFoldSharedAdd {"addr-fold-shared-add",  FlagTier::Internal, CacheImpact::ModuleOutput, true,  "address-mode fold: decompose a shared `add base, idx` into each memory user when every use is a memory base. Default ON"};
Flag kAddrFoldSharedConstAdd {"addr-fold-shared-const-add", FlagTier::Internal, CacheImpact::ModuleOutput, true, "address-mode fold: put a shared `add base, imm` into each memory user's displacement when every use is a memory base. Default ON"};
Flag kAddrFoldMultiUse  {"addr-fold-multi-use",   FlagTier::Internal, CacheImpact::ModuleOutput, false, "address-mode fold: absorb a shared address tree into every memory user, consuming the tree only when this op is its sole use. Default OFF; =1 enables."};
// There the source REPLACES the shift as the live value rather than joining it.
// Default ON (matmul_tiled -2.8%); =0 disables.
Flag kFoldMultiUseSrc1  {"fold-multi-use-src1",   FlagTier::Internal, CacheImpact::ModuleOutput, true,  "address-mode fold: also decompose a shared shl whose source has a single use"};
Flag kFoldMultiUseCopy  {"fold-multi-use-copy",   FlagTier::Internal, CacheImpact::ModuleOutput, true,  "address-mode fold: decompose THROUGH a shared reg-to-reg copy, so a scaling shift behind it stays reachable instead of the address becoming a scale-1 leaf. Default ON; =0 disables."};
Flag kSkipStoreToLoad   {"skip-store-to-load",   FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable store-to-load forwarding"};
Flag kSkipNarrowIv      {"skip-narrow-iv",       FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable narrow-IV recurrence repair"};
Flag kSkipLateCse       {"skip-late-cse",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable the post-fold CSE re-run"};
Flag kIvWidenSub        {"iv-widen-sub",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "IV widening accepts a SUB_RI use of the induction variable"};
Flag kIvWidenNarrowUse  {"iv-widen-narrow-use",  FlagTier::Internal, CacheImpact::ModuleOutput, true,  "IV widening keeps a use that reads only the IV's narrow width as it is, instead of declining the IV"};
Flag kSkipCarriedLoad   {"skip-carried-load",    FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable loop-carried load promotion"};
Flag kCoerceWidenValue {"coerce-widen-value", FlagTier::Internal, CacheImpact::ModuleOutput, true, "an implicit integer widening (u8 -> int, ...) writes a fresh register instead of re-widening the source in place, so a variable is not redefined at the use"};
Flag kXmmTransitByXmmPressure {"xmm-transit-by-xmm-pressure", FlagTier::Internal, CacheImpact::ModuleOutput, true, "Belady transit drop: an XMM value live through a loop that does not read it is dropped only when the loop is over the XMM budget, not whenever GPR pressure opens the drop"};
Flag kSkipLatchIvSink   {"skip-latch-iv-sink",   FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable sinking a loop's IV update below the last read of its phi"};
Flag kLatchIvSinkThroughCopy {"latch-iv-sink-through-copy", FlagTier::Internal, CacheImpact::ModuleOutput, true, "latch IV sink also takes an update carried through a pure copy, moving the copy with it, and stops above the branch's compare"};
Flag kAddrFoldShallow   {"addr-fold-shallow",    FlagTier::Internal, CacheImpact::ModuleOutput, true,  "address-mode fold: when the whole address tree has more registers than a SIB holds, still fold a sole-use 64-bit add base to [a + b]"};
Flag kVecLoadFold       {"vec-load-fold",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "fuse a single-use vector load into the VPCMPEQB / VPOR that reads it (memory-source form)"};
Flag kVecFpLoadFold     {"vec-fp-load-fold",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "with vec-load-fold, also fuse a single-use packed load into the packed add / multiply / subtract (pd, ps) that reads it"};
Flag kFsmThread         {"fsm-thread",           FlagTier::Internal, CacheImpact::ModuleOutput, true,  "thread a state machine's dispatch to the block its state constant already selects (default on; =0 to disable)"};
Flag kFsmThreadFn       {"fsm-thread-fn",        FlagTier::Internal, CacheImpact::ModuleOutput, "",    "restrict fsm-thread to functions whose name contains this substring"};
Flag kFsmThreadMax      {"fsm-thread-max",       FlagTier::Internal, CacheImpact::ModuleOutput, -1,    "apply at most N fsm-thread rewrites per function (-1 = no limit); bisects a miscompile to one thread"};
Flag kFsmThreadEntry    {"fsm-thread-entry",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "fsm-thread: every register a block sets to a constant is a candidate, from each successor of a branching block (=0: only the last one, single-successor blocks only)"};
Flag kFsmThreadDeadWrites {"fsm-thread-dead-writes", FlagTier::Internal, CacheImpact::ModuleOutput, true, "fsm-thread: delete the state register's constant writes that threading left with no reader"};
Flag kSkipLoadOpFuse    {"skip-load-op-fuse",    FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable fusing a load into its ALU consumer; a differential probe for passes blind to the rs2-base ARITH_RM family"};
Flag kSkipMemRmw        {"skip-mem-rmw",         FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable general-memory read-modify-write fusion"};
Flag kSkipDse           {"skip-dse",             FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable dead-store elimination"};
Flag kSkipCseDom        {"skip-cse-dom",         FlagTier::Internal, CacheImpact::ModuleOutput, false, "bypass the CSE dominance gate (bisection)"};
Flag kSkipLicmRematGate {"skip-licm-remat-gate", FlagTier::Internal, CacheImpact::ModuleOutput, false, "hoist trivially-rematerializable constants out of loops (pre-gate behaviour)"};
Flag kSkipSinkTransit   {"skip-sink-transit",    FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable transit-block spill sinking (bisection)"};
Flag kSkipSlotReload    {"skip-slot-reload",     FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable redundant slot-reload elimination (bisection)"};
Flag kSlotValueForward  {"slot-value-forward",   FlagTier::Internal, CacheImpact::ModuleOutput, true, "within a block, drop a spill-slot store of the register the slot already holds and turn a reload of a held slot into a register copy"};
Flag kSkipSlotRmw       {"skip-slot-rmw",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable spill-slot read-modify-write fusion into memory-destination ALU (bisection)"};
Flag kSkipPhiSlotClass  {"skip-phi-slot-class",  FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable phi-congruence spill-slot classes -- go back to one slot per vreg, so a spilled phi and its sources get different slots and SpilledPhiLower emits a slot-to-slot copy per edge (bisection)"};
Flag kIpaClobber        {"ipa-clobber",          FlagTier::Internal, CacheImpact::ModuleOutput, true, "give each direct CALL its callee's actual clobber mask instead of the ABI caller-saved set (gcc -fipa-ra analogue)"};
Flag kIfConvTriangle    {"ifconv-triangle",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "if-convert the one-armed `if (c) { x = ...; }` shape, not just the `c ? a : b` diamond. Default ON (callpress -15.4%); =0 restores diamond-only (bisection)"};
Flag kSkipDe            {"skip-de",              FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable drop elaboration (bisection)"};
Flag kSkipBiasRepair    {"skip-bias-repair",     FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable colorer bias repair (bisection)"};
Flag kBiasRepairNetGain {"bias-repair-net-gain", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "bias repair re-seats a value only if its broken copy weight over all partners does not rise"};
Flag kValueInterference {"value-interference",   FlagTier::Internal, CacheImpact::ModuleOutput, true,  "the colorer lets a copy share its source's register while both stay live (they hold one value)"};
Flag kValuePartnerColor {"value-partner-color",  FlagTier::Internal, CacheImpact::ModuleOutput, true,  "the colorer picks a value's register so its uncoloured copies can share it (their forbid masks and callee-saved needs) when one is free"};
Flag kValuePartnerColorFn {"value-partner-color-fn", FlagTier::Internal, CacheImpact::ModuleOutput, "", "restrict value-partner-color to functions whose name contains this substring (bisection)"};
Flag kPressureCopyValues {"pressure-copy-values", FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "register pressure counts copies of one value, live together, as the one register the colorer seats them in"};
Flag kPhiAlignStopAtIsolation {"phi-align-stop-at-isolation", FlagTier::Internal, CacheImpact::ModuleOutput, true, "phi-alignment hints do not cross a CSSA isolation copy to the value it isolates"};
Flag kPhiAlignSkipInterfering {"phi-align-skip-interfering", FlagTier::Internal, CacheImpact::ModuleOutput, true, "phi-alignment hints skip a chain member that interferes with the phi, which can never take its colour, so its own hint (an ISA register) stands"};
Flag kPhiAlignByDepth   {"phi-align-by-depth",   FlagTier::Internal, CacheImpact::ModuleOutput, true,  "phi-alignment hints give a value feeding two phis the colour of the phi whose edge is in the deeper loop"};
Flag kBiasOccupancy     {"bias-occupancy",       FlagTier::Internal, CacheImpact::ModuleOutput, true,  "bias repair answers 'can v take colour c' from a per-colour live-point occupancy map instead of scanning that colour's holders. Default ON; =0 restores the holder scan (bisection + A/B)"};
Flag kBiasOccupancyVerify{"bias-occupancy-verify", FlagTier::Internal, CacheImpact::RuntimeOnly, false, "compute BOTH the occupancy answer and the holder-scan answer in bias repair and report every disagreement. Equivalence harness, not a shipping mode"};
Flag kSkipAmOffset      {"skip-amoffset",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable amMatchIndex offset folding (bisection)"};
Flag kAddrModeFoldShallow{"addrmode-fold-shallow", FlagTier::Internal, CacheImpact::ModuleOutput, false, "greedy ADD_RR decomposition falls back to shallow (rs1/rs2 as leaves) when >2 register leaves would result. Default OFF: costs a callee-saved reg or a spill on pressure-tight computed-base shapes"};
Flag kFuncBaseAlignFlag  {"func-base-align",       FlagTier::Internal, CacheImpact::RuntimeOnly,  32,   "JIT function-base alignment in bytes (default 32; override with a larger power of two for BPU/DSB alignment-sensitivity A/Bs)."};
Flag kFuncBaseSalt       {"func-base-salt",        FlagTier::Internal, CacheImpact::RuntimeOnly,  -1,   "seed for a per-function code layout: each JIT function starts on a fresh 4 KB boundary plus a seeded gap of 0-4 KB in func-base-align units, so its in-page offset depends on the seed alone (-1 = off)"};
Flag kSkipIdxBase       {"skip-idxbase",         FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable invariant index-base hoisting (bisection)"};
// Exists because the sibling transforms that also remove per-use 32->64 index extensions measured
// WALL-CLOCK NEUTRAL (indvars) and a wash (idxbase-thread-ext, ~0.7%), so this one has to be
// measurable on the clock rather than only in static counts.
Flag kSkipRedundantExt  {"skip-redundant-ext",   FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable Ssa::ElimRedundantExt, the identity-widen downgrade (bisection + A/B)"};
Flag kZextNonNeg        {"zext-nonneg",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "a sign extension of a value a dominating guard proves non-negative becomes a zero extension"};
Flag kNarrowZextMask    {"narrow-zext-mask",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "a 64-bit AND of a zero-extended 32-bit value with a constant below 2^32 is done at 32 bits, so the constant is an imm32"};
Flag kSkipMemCmpFold    {"skip-memcmp-fold",     FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable folding a single-use load into a memory-operand COMPARE (CMP_MI / CMP_MR) in Ssa::FoldLoadIntoAlu (bisection + A/B). The register-register RM folds stay on"};
// Wrapping, with no-wrap facts dropped, so an UNSIGNED IV's arithmetic reaches affine form and
// operator strength reduction can carry it.
//
// Default ON: hmap_u -1.58%, outer loop 14 -> 11 instrs (ties gcc). =0 disables.
Flag kScevExtAddRec     {"scev-ext-addrec",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "SCEV: treat a sub-word zext/sext of an AddRec as an AddRec at that width"};
Flag kScevLikeTerms      {"scev-like-terms",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "SCEV: a sum collects like terms, `c1*X + c2*X` -> `(c1+c2)*X` (LLVM getAddExpr)"};
// Only when idx is live anyway, so both users get `[base + idx*4]`.
//
// Default ON: hmap_u -1.7%, no regressions. =0 disables.
Flag kFoldMultiUse      {"fold-multi-use",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "foldAddressModes: decompose a shared `shl idx, 1..3` into the SIB scale without consuming it"};
// Reaches gcc's shape exactly but measured NEUTRAL. Default OFF.
Flag kNarrowSkipExt     {"narrow-skip-ext",    FlagTier::Internal, CacheImpact::ModuleOutput, false, "SSA: let a narrow ALU use read the value from BEFORE a widening extension, taking the extension off a loop recurrence"};
Flag kNarrowWideLoads   {"narrow-wide-loads",  FlagTier::Internal, CacheImpact::ModuleOutput, true,  "SSA: load a sign-extended 4-byte value with a plain 32-bit load when every use reads at most its low 4 bytes. Default ON; =0 keeps the sign-extending load"};
Flag kNarrowSkipExtCarried {"narrow-skip-ext-carried", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA: a narrow ALU op on a loop-carried cycle reads the value from before a widening extension, so the extension leaves the cycle"};
Flag kLeafNoFrame       {"leaf-no-frame",      FlagTier::Internal, CacheImpact::ModuleOutput, true, "Emit no prologue SUB / epilogue ADD for a call-free leaf whose frame is empty"};
Flag kNarrowRetCanon    {"narrow-ret-canon",   FlagTier::Internal, CacheImpact::ModuleOutput, false, "IRGen: the callee widens its own narrow return in RAX. Default OFF -- the interpreter canonicalizes at its call boundaries instead. =1 restores the callee-side widen"};
Flag kScevRangeRefine   {"scev-range-refine",  FlagTier::Internal, CacheImpact::ModuleOutput, true,  "SCEV: give an extending load and an entry-live value their declared width, and bound an AddRec by its loop's backedge count. Default ON. =0 disables"};
Flag kExtRangeIdentity  {"ext-range-identity", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "Ssa::ElimRedundantExt: drop a widen whose value range already fits the source width, reaching the loop-PHI case the structural ext-of-ext rule cannot see. Default ON. =0 disables"};
// Default OFF: measured a REGRESSION unconditionally (hmap +1.42%, qsort_int +12.76%).
Flag kIdxWidenValue     {"idx-widen-value",    FlagTier::Internal, CacheImpact::ModuleOutput, false, "IRGen: widen a signed array index into a FRESH vreg, so the extension stays out of the indexed variable's own dependency chain"};
// Budgeted by instruction count and register pressure, following gcc synth_mult's shape.
//
// Default ON: hmap_mixed -1.59%, no regressions. =0 disables.
Flag kSynthMul          {"synth-mul",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "StrengthReduce: replace a constant multiply with the cheapest synthesized shift/lea/add/sub chain"};
Flag kFoldMulChain      {"fold-mul-chain",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "StrengthReduce: fold (x*c1)*c2 into x*(c1*c2) where that shortens the dependence path from x"};
Flag kMaxOptIter        {"max-opt-iter",         FlagTier::Internal, CacheImpact::ModuleOutput, -1, "override the optimizer iteration cap (-1 = use the opt level's default)"};
// The build's opt level, and the ONE level the whole process compiles at.
// -1 = unset, so a CLI -O0/-O1/-O2 (or the entry point's own default) decides.
//
// INVARIANT: one opt level per process. Compiling two things at two levels is a
// BUG (comptime at -O0 against an -O2 backend flips a pmod's frame mode); the
// answer is one level, never making the mixing safe.
//
// ModuleOutput by nature, but DELIBERATELY EXCLUDED from moduleOutputOverrides:
// the pmod filename already keys the level via getModuleFilename's O1./O2. prefix,
// so folding it in as well would double-key and rename every cached pmod.
Flag kOptLevel          {"opt-level",            FlagTier::Stable,   CacheImpact::ModuleOutput, -1, "build optimization level 0/1/2, the single level the whole process compiles at (-1 = let the CLI -O flag or the entry point default decide)"};
// The x86-64 level and vector width code is built for (target_isa.h): resolved once per
// process into TargetIsa, which freezes both.
Flag kIsa               {"isa",                  FlagTier::Stable,   CacheImpact::ModuleOutput, "auto", "x86-64 level code is built for: v3, v4, or auto (the host's best); resolved once per process"};
Flag kVectorWidth       {"vector-width",         FlagTier::Stable,   CacheImpact::ModuleOutput, "auto", "widest vector the vectorizers build: 256, 512 (isa=v4 only), or auto (by core at v4, 256 at v3); resolved once per process"};
Flag kPassWorklist      {"pass-worklist",        FlagTier::Internal, CacheImpact::ModuleOutput, true, "dependency-driven opt-pass scheduling (default-on; =0 re-runs all passes every fixpoint iteration)"};

// ---- Verify (ForcesRecompile) ----------------------------------------------
Flag kRegionalVerify{"regional-verify", FlagTier::Internal, CacheImpact::ForcesRecompile, false, "run regional-liveness self-checks"};

// ---- Debug / runtime (RuntimeOnly) -----------------------------------------
Flag kValidateDtors{"validate-dtors", FlagTier::Debug, CacheImpact::RuntimeOnly, false, "run destructor zero-safety validation probes (serially pre-pipelines the module, so opt-in)"};
Flag kNoUnwind          {"no-unwind", FlagTier::Internal, CacheImpact::RuntimeOnly, false, "skip JIT SEH unwind-table registration (bisect hatch, default off)"};

// Debug-output gates.
Flag kFrontendBuildDebug{"frontend-build-debug", FlagTier::Debug, CacheImpact::RuntimeOnly, false, "at each front-end build (comptime, on-demand, lifecycle), print every unpipelined callee outside the functions it pipelines and their call cycles, and whether a keyed backend job exists for it"};
Flag kSpecDivergeDebug{"spec-diverge-debug", FlagTier::Debug, CacheImpact::RuntimeOnly, false, "on every spec-store publish that loses to an entry another build filled, compare the two bodies (serialized bytes and each instruction) and print where they differ"};
Flag kActorReachDebug{"actor-reach-debug", FlagTier::Debug, CacheImpact::RuntimeOnly, false, "trace every actor-charging decision: reachability and its source, call cycles, may-suspend causes, charge predictions, ReductionCost's insertions, suspend guards, splits, retargets and charging versions"};
Flag kDumpIr       {"dump-ir",        FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "dump generated IR"};
Flag kDumpTrace     {"dump-trace",     FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace every executed instruction; disables JIT"};
Flag kCfgDebug      {"cfg-debug",      FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "verbose CFG pipeline output"};
Flag kPmodDebug     {"pmod-debug",     FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace module serialization"};
Flag kMacroDebug    {"macro-debug",    FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace macro/comptime machinery: quote/graft/sigil instantiation, comptime-eval, interp CALL/RET"};
Flag kLazyIrVerify  {"lazy-ir-verify", FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "verify the per-function IR index: re-decode each fn via loadIRFunction and compare to the sequential loadIR"};
// Default ON; =0 forces eager.
Flag kLazyIr        {"lazy-ir",        FlagTier::Stable, CacheImpact::RuntimeOnly, true,  "demand-driven import: materialize only the module functions reachable from main/init"};
Flag kLazyIrDebug   {"lazy-ir-debug",  FlagTier::Debug,    CacheImpact::RuntimeOnly, false, "trace lazy-IR materialize + reachability closure (per-function decode, owner-map, CALL/DROP hooks)"};
Flag kTypesDebug    {"types-debug",    FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace type registrations"};
Flag kCallablesDebug{"callables-debug",FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace callable registrations/lookups"};
// Otherwise a resolution that SUCCEEDS emits nothing, so two call sites with
// identical source text and different outcomes cannot be compared. The route
// matters as much as the types: two such sites can differ by WHICH of exact /
// generic / scored won, which no error message can report.
Flag kOverloadDebug {"overload-debug", FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace every overload resolution: argument types, winning route (exact/generic/scored), chosen signature"};
Flag kCtordtorDebug {"ctordtor-debug", FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace constructor/destructor resolution"};
Flag kDropDebug     {"drop-debug",     FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace RAII drop elaboration"};
// Those chains can disagree -- a 16-byte struct dropped as an 8-byte handle, `*p = buf` storing the
// source address -- and nothing else shows which arm fired.
Flag kStoreDebug    {"store-debug",    FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace storeToLValue: which of the four lvalue chains ran, which arm it took, and whether the value was an address"};
Flag kLifecycleDebug{"lifecycle-debug",FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace enum lifecycle (__dtor_/__copy_/__move_) glue synthesis: registration -> body build"};
Flag kActorDebug    {"actor-debug",    FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace actor lowering"};
Flag kVarscopeDebug {"varscope-debug", FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace variable scope resolution"};
Flag kProfile       {"profile",        FlagTier::Stable, CacheImpact::RuntimeOnly, false, "enable the interpreter profiler (no effect under JIT)"};
Flag kProfileOutput {"profile-output", FlagTier::Stable, CacheImpact::RuntimeOnly, "",    "profiler output file path (empty = stdout)"};

// ---- Codegen / pass toggles (ModuleOutput) ---------------------------------
// Diagnostic/bisection knobs that change emitted bytes (or MIGHT -- classified
// ModuleOutput when output-neutrality isn't provable, so a toggle keys its own pmod).
Flag kOldPeo               {"old-peo",                FlagTier::Internal, CacheImpact::ModuleOutput, false, "legacy PEO order (regression probe)"};
Flag kNoArithBias          {"no-arith-bias",          FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable arithmetic coalescing bias"};
Flag kRegionalBuildOnly    {"regional-build-only",    FlagTier::Internal, CacheImpact::ModuleOutput, false, "build regional liveness but don't consume it"};
Flag kDomWalkColor         {"domwalk-color",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "the dom-tree-walk register colourer, with no explicit interference graph (default on; =0 disables)"};
Flag kIntegratedSkipDeadReload{"integrated-skip-deadreload", FlagTier::Internal, CacheImpact::ModuleOutput, false, "skip dead-reload removal (test the live-victim path)"};
Flag kNoPhifix             {"no-phifix",              FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable phi-fixup"};
Flag kUnrollNoDeadexit     {"unroll-no-deadexit",     FlagTier::Internal, CacheImpact::ModuleOutput, false, "unroll: keep dead exits"};
Flag kPromoteNoTransitDiscount{"promote-no-transit-discount", FlagTier::Internal, CacheImpact::ModuleOutput, false, "store promotion: count values live across the loop but unused in it against the pressure gate"};
Flag kUnrollNoTransitDiscount{"unroll-no-transit-discount", FlagTier::Internal, CacheImpact::ModuleOutput, false, "unroll: no transit-block cost discount"};
Flag kFullUnroll           {"full-unroll",            FlagTier::Internal, CacheImpact::ModuleOutput, true,  "fully unroll constant-trip loops within the size budget (full-unroll-cap / -maxtrip / -depth-bonus / -max-branches). Default ON; =0 disables"};
Flag kFullUnrollCap        {"full-unroll-cap",        FlagTier::Tuning,   CacheImpact::ModuleOutput, -1,    "full-unroll body-size cap (-1 = default 256; raise for aggressive full-unroll, e.g. SHA-1)"};
Flag kFullUnrollMaxtrip    {"full-unroll-maxtrip",    FlagTier::Tuning,   CacheImpact::ModuleOutput, -1,    "full-unroll max trip count (-1 = default 1024)"};
Flag kFullUnrollDepthBonus {"full-unroll-depth-bonus",FlagTier::Tuning,   CacheImpact::ModuleOutput, -1,    "full-unroll budget % bonus per loop-nest level above 1 (hotness proxy; -1 = default 100)"};
Flag kFullUnrollMaxBranches{"full-unroll-max-branches",FlagTier::Tuning,  CacheImpact::ModuleOutput, -1,    "full-unroll cap on surviving-branches x trip (-1 = default 4096)"};
Flag kFullUnrollMaxUpperbound{"full-unroll-max-upperbound", FlagTier::Tuning, CacheImpact::ModuleOutput, -1, "fully unroll an early-exit loop whose counted exit bounds its trip at most this (-1 = default 8, 0 = off)"};
Flag kFullUnrollRounds     {"full-unroll-rounds",     FlagTier::Tuning,   CacheImpact::ModuleOutput, -1,    "full-unroll fixed-point rounds for nested loops (-1 = default 8)"};
Flag kNoLoopReverse        {"no-loop-reverse",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable loop reversal"};
Flag kUnroll               {"unroll",                 FlagTier::Internal, CacheImpact::ModuleOutput, -1,    "forced unroll factor override (-1 = auto)"};
Flag kUnrollChainMerge     {"unroll-chain-merge",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "before unroll, collapse a loop's straight-line pass-through body-block chain into the header so the flat partial-unroll path accepts it. Default ON; =0 disables"};
Flag kUnrollOffsetLatch    {"unroll-offset-latch",    FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "before unroll, a loop whose latch tests the stepped IV plus a constant (`while (i + 4 <= n)`) gets that compared value's own IV phi, so it is recognized as a counted loop"};
Flag kUnrollCloseLiveOuts  {"unroll-close-live-outs", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "before unroll, give a loop value read past a loop with a dedicated exit its exit phi, so the partial unroll threads it"};
Flag kUnrollSumPastCap     {"unroll-sum-past-cap", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "partial unroll: an integer sum whose addends do not read the sum may unroll past 4 (reassociation shortens its carried chain), as a collapsing reduction may"};
Flag kUnrollLiveOutPhi     {"unroll-liveout-phi",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "before unroll, give a body-defined live-out value its missing header phi so the loop is not rejected on an unmatched loop-closed exit phi. Default ON; =0 disables"};
Flag kConstGlobalsUnwritten {"const-globals-unwritten", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "assume nothing outside the static initializer writes a const global (every pointer to it is a pointer to const), so a load of one aliases no store or call (=0 disables)"};
Flag kStrictAliasing       {"strict-aliasing",       FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "assume a typed float/double access and a typed integer/pointer access never touch the same bytes (punning between them through memory is undefined; use bit_cast), so alias analysis may separate them (=0 disables)"};
Flag kLoopVecDeferLocal   {"loop-vec-defer-local",   FlagTier::Internal, CacheImpact::ModuleOutput, true, "the loop vectorizer leaves a loop full unrolling flattens to it when the loop touches a local buffer whose address never escapes, so the buffer can become registers"};
Flag kLoopVectorize       {"loop-vectorize",         FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "widen an innermost f32/f64 map loop into a 256-bit vector loop plus the scalar loop as remainder, entered when a runtime check finds its arrays far enough apart"};
Flag kInductionRebase     {"induction-rebase",       FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "after unrolling, make each copy of an induction other than the loop's own IV add its multiple of the step to the phi (built in the preheader) instead of chaining on the copy before it"};
Flag kLoopVecLicm         {"loop-vectorize-licm",    FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "after the loop vectorizer changes a function, hoist its vector loops' invariant setup (splats, lane offsets, zeroed accumulators) out of an enclosing loop; =0 rebuilds it in the vector loop's preheader on every outer iteration"};
Flag kLoopVecInterleave   {"loop-vectorize-interleave", FlagTier::Tuning, CacheImpact::ModuleOutput, 4,  "how many vectors of the outer IV a widened loop nest runs at once when its inner loop carries a per-lane reduction (1, 2, 4 or 8): that many independent chains hide the add latency"};
Flag kEnumNaturalAlign    {"enum-natural-align",    FlagTier::Internal, CacheImpact::ModuleOutput, false, "a payload enum's payload sits at its own alignment after the tag and the enum takes the wider alignment; 0 (the default) packs the payload straight after the tag"};
Flag kEnumBuildInPlace    {"enum-build-in-place",   FlagTier::Internal, CacheImpact::ModuleOutput, true, "a payload-enum local initialized by a call returning it is built in the local's own slot, not in a temporary copied in"};
Flag kLoopVecTranspose    {"loop-vectorize-transpose", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "a loop nest whose access is contiguous along the inner loop and strided along the outer one widens the outer loop, moving that access as whole vectors transposed in registers"};
Flag kLoopVecHoistChecks  {"loop-vectorize-hoist-checks", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "decide an inner vector loop's overlap checks once, outside the enclosing loops in which they do not change, so each entry tests one flag; =0 runs every check on every entry"};
Flag kLoopVecParts        {"loop-vectorize-parts",  FlagTier::Tuning,   CacheImpact::ModuleOutput, 2,  "how many vectors a widened map loop runs per iteration (1, 2, 4 or 8), each instruction emitted for every part before the next, so a stream's stores are adjacent; its overlap checks then cover that many vectors"};
Flag kYmmRegionVex       {"ymm-region-vex",          FlagTier::Internal, CacheImpact::ModuleOutput, true, "in a function holding a 256-bit value, copy an XMM register at 256 bits only where it may hold one (VEX.128 elsewhere, keeping the upper halves clean), and give a spill reload / GPR-to-XMM move that runs with dirty upper halves its VEX form; =0 copies every XMM register at 256 bits and leaves those moves legacy SSE"};
Flag kVexScalarEverywhere {"vex-scalar-everywhere", FlagTier::Internal, CacheImpact::ModuleOutput, true, "every function's scalar FP arithmetic, converts and sign masks take their 3-operand VEX forms, so no register copy ties a destination to its first source"};
Flag kYmmVexScalarOps    {"ymm-vex-scalar-ops",      FlagTier::Internal, CacheImpact::ModuleOutput, true, "under ymm-region-vex, also give a scalar convert, sqrt or arithmetic op and the zero idiom that run with dirty upper halves their VEX form, so a vector loop's exits need no VZEROUPPER for them"};
Flag kYmmCleanBeforeLegacy {"ymm-clean-before-legacy", FlagTier::Internal, CacheImpact::ModuleOutput, true, "put a VZEROUPPER before an op that stays legacy-SSE (an #asm block, an op with no VEX form) where the ymm upper halves may be dirty, before register allocation"};
Flag kLoopVecInt         {"loop-vectorize-int",     FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "let the loop vectorizer widen an all-integer loop (4- or 8-byte elements: add, subtract, and, or, xor, a 4-byte multiply, invariant and constant operands and stores, and integer sums, which are exact in any order)"};
Flag kLoopVecHoistLoads  {"loop-vectorize-hoist-loads", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "let the loop vectorizer load a floating-point value whose address the loop does not move once before the vector loop and broadcast it, under a runtime check that no store of the loop meets that address"};
Flag kLoopVecOrderedFp   {"loop-vectorize-ordered-fp", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "let the loop vectorizer widen a floating-point sum without fp-reassociate, adding the lanes into one scalar sum in iteration order, so every total is the scalar loop's bit for bit"};
Flag kLateLoopVectorize  {"late-loop-vectorize",    FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "run the loop vectorizer again over the loops full unrolling made innermost, before the late unroll"};
Flag kLoopVecFlatMap     {"loop-vectorize-flat-map", FlagTier::Tuning,  CacheImpact::ModuleOutput, true, "let the loop vectorizer widen a loop over whole structs, each field's result stored from that field alone, in place: VF structs as plain vectors, a field's operands per lane, no deinterleaving shuffles"};
Flag kLoopVecFlatMapLoadsFirst {"loop-vectorize-flat-map-loads-first", FlagTier::Internal, CacheImpact::ModuleOutput, true, "in a flat map, read every chunk's load vectors before the first chunk's stores where they fit in 8 registers; =0 reads each chunk's just before its code"};
Flag kLoopVecGather      {"loop-vectorize-gather",FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "let the loop vectorizer read a[idx[i]] (4-byte elements, sign-extended 4-byte indices) with one vpgatherdd a vector"};
Flag kPhiCollapseCheck   {"phi-collapse-check", FlagTier::Internal, CacheImpact::ModuleOutput, true, "phi destruction folds a predecessor's isolation copies into its edge copies only when nothing between them and the block's end defines a register; =0 always folds, which reads a source whose colour the block may have reused"};
Flag kLoopVecJoinZeroBefore {"loop-vectorize-join-zero-before", FlagTier::Internal, CacheImpact::ModuleOutput, true, "a branched-over region's join takes its zero from before the region's branch; =0 makes it at the region's end, which inside an enclosing region the edge around does not reach"};
Flag kLoopVecIntMerge    {"loop-vectorize-int-merge", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "an integer loop's merge of two lane values (an if / else's sunk store) is a blend on the lanes' masks"};
Flag kLoopVecClampIndex  {"loop-vectorize-clamp-index", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "a table read's index may be a truncation of a float clamped into [0, C] (`int(x < 7 ? x : 7)` of an x >= 0) and still read as a permute or a gather proved inside its table"};
Flag kLoopVecIndexExt    {"loop-vectorize-index-ext", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "a table read's index may be widened after its mask (`i64(x & 7)`, a zero or a sign extension) and still read as a permute or a gather proved inside its table"};
Flag kLoopVecCvtIndex    {"loop-vectorize-cvt-index", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "a table read's index may come from an FP lane's value converted to an integer (`int(v * 2) & 7`), not only from its bits"};
Flag kLoopVecF64Pairs    {"loop-vectorize-f64-pairs", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "let the loop vectorizer widen an f32 loop that computes in double between its float data (float in, double arithmetic, float tables or float out) at eight lanes, each double value two vectors of four"};
Flag kLoopVecOrChain     {"loop-vectorize-or-chain", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "a block entered from a chain of branches (`a || b || c`, `a || (b && c)`) runs on the OR of their lanes, a branch's AND dropped wherever its other side's lanes are already in the OR"};
Flag kLoopVecPhiGroup    {"loop-vectorize-phi-group", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "a vector loop's merge of one value on several in-edges is one blend on their lanes' OR, the value on the most edges the base"};
Flag kLoopVecStrictConst {"loop-vectorize-strict-const", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "a branch's lanes for `x >= C` / `x <= C` against a constant are one compare `x > C - 1` / `x < C + 1` (signed or unsigned), not the opposite compare and its complement"};
Flag kLoopVecMaskedArmGathers {"loop-vectorize-masked-arm-gathers", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "let the loop vectorizer widen a gather under an arm's condition by masking it with the arm's lanes; off, such a gather must be proven inside its global"};
Flag kLoopVecBitLanes    {"loop-vectorize-bit-lanes", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "let the loop vectorizer widen an FP loop that moves its values' bits into integer registers and computes on them (an exp's 2^n), the moves becoming nothing and the integer ops packed at the element's width"};
Flag kLoopVecUnitStride  {"loop-vectorize-unit-stride", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "let the loop vectorizer widen an access p[i * s] whose stride s is a runtime value, behind a check that s is 1; any other stride runs the scalar loop"};
Flag kLoopVecMergeArms   {"loop-vectorize-merge-arms", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "sibling arms whose values are one instruction tree on different leaves run as one tree in a vector loop, each leaf blended under the arms' lanes"};
Flag kLoopVecArmSkip     {"loop-vectorize-arm-skip", FlagTier::Tuning, CacheImpact::ModuleOutput, 8, "a vector loop's conditional arm of at least this many instructions is branched over when no lane takes it; 0 runs every arm in every iteration"};
Flag kLoopVecFindGroup   {"loop-vectorize-find-group", FlagTier::Tuning, CacheImpact::ModuleOutput, 4, "how many windows a find-first vector loop tests at once (their masks OR'ed, one branch) while a whole group and one window past it lie below the bound; 1 tests every window alone"};
Flag kSlpGather          {"slp-gather",             FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "an SLP tree may pack lane values no other node makes one vector of (scattered loads, values of different ops) where its cost still pays"};
Flag kSlpLoopBodyCse     {"slp-loop-body-cse",      FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "after slp-loop-body emits a graph, its vector loads of one address with no write between are one load"};
Flag kSlpUnroll          {"slp-unroll",             FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "after SLP, the innermost loops it vectorized are offered to the partial unroller again"};
Flag kSlpLoopBodyStores  {"slp-loop-body-stores",   FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "slp-loop-body takes a one-block loop with no phi bundle as one graph of its store runs (two or more), shared scalars one node"};
Flag kSlpHoistSplats     {"slp-hoist-splats",       FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "after SLP, a broadcast it made inside a loop of a value from outside the loop (and the lift under it) moves to the loop's entry"};
Flag kSlpLaneRepack      {"slp-lane-repack",        FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "SLP turns scalar ops that read lane k of one vector, for every lane, into one vector op on it with a tree of their other operands (a carried reduction's exit tree, a half-width block over its accumulators)"};
Flag kSlpCarried         {"slp-carried",            FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "SLP may pack a loop's accumulators -- header phis whose latch values compute the same ops lane by lane -- into one vector phi, each lane still its own sum"};
Flag kSlpLoopBody         {"slp-loop-body",         FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "vectorize a one-block loop's body as one SLP graph: its 4-lane bundles of carried 8-byte phis and runs of its store streams, shared scalars one node, a vector phi a bundle, versioned on a check when bases may meet"};
Flag kSlpIfConvert        {"slp-if-convert",        FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "after a full unroll, turn the select diamonds it left into selects before the SLP vectorizer, so a fixed-width body's lanes are one block it can widen"};
Flag kSlpVectorize        {"slp-vectorize",         FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "vectorize straight-line FP code: stores to consecutive addresses whose values compute the same ops lane by lane become one 256-bit computation and store, the loop versioned on a range check when other bases may meet"};
Flag kTraceLoopVec        {"trace-loopvec",          FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "print, for every innermost loop reaching the unroller, whether the loop vectorizer would widen it, widen it given a runtime overlap check, or decline it, with every reason (narrowed by cfg-debug-fn)"};
Flag kTraceSlp            {"trace-slp",              FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "print, for every function whose SLP pass extracted vector lanes, the scalar ops still reading those lanes when it ends, grouped into the bundles lane-for-lane ops over one vector would make (narrowed by cfg-debug-fn)"};
Flag kTraceTbaa            {"trace-tbaa",             FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "IRGen: print every scalar load/store it emits (function, source line, the expression kinds that produced it) and the type-based alias tag it got, if any"};
Flag kTraceConvertSource   {"trace-convert-source",   FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "IRGen: for each converting constructor's source, print whether it bound read-only data or was built, and the first condition that refused the data path"};
Flag kTraceDestSlot       {"trace-dest-slot",        FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "IRGen: print each destination advertised for a result (a return slot, a variable's home) and the producer that takes it, with the function and source line"};
Flag kCheckPun             {"check-pun",              FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "interpreter: report a typed heap load that reads bytes last stored as the other class (float vs integer/pointer), the punning strict-aliasing assumes away"};
Flag kParallelAccumulators {"parallel-accumulators",  FlagTier::Tuning,   CacheImpact::ModuleOutput, 2,    "how many independent accumulators an unrolled integer reduction (+ ^ | & *) is split across, combined at the loop exit; 1 keeps one serial chain"};
Flag kFpParallelAccumulators {"fp-parallel-accumulators", FlagTier::Tuning, CacheImpact::ModuleOutput, 8,  "how many independent accumulators an unrolled floating-point sum (under fp-reassociate) or vector integer product is split across (their latency wants more chains than an integer add's); 1 keeps one serial chain"};
Flag kUnrollCostBudget     {"unroll-cost-budget",     FlagTier::Tuning,   CacheImpact::ModuleOutput, 200,  "unrolled-body size budget (LLVM's PartialThreshold): the largest U <= 8, a power of two, with (cost - 2) * U + 2 <= budget"};
// One register reused across copies, which is what unrollOne actually emits. A replicating model
// vetoes rotation loops whose post-unroll pressure does not actually grow.
//
// Default ON. =0 disables.
Flag kUnrollSerialCarry    {"unroll-serial-carry",    FlagTier::Internal, CacheImpact::ModuleOutput, true,  "unroll pressure model: treat a RENAME-CYCLE loop's carried phis as threaded SERIALLY, not replicated per copy"};
// Duplicates the body region so each copy keeps its own exit test, following gcc's model.
//
// Default ON: early_exit_scan -30.2%, memchr_scalar -28.6%, no corpus regression. =0 disables.
Flag kUnrollEarlyExit      {"unroll-early-exit",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "partially unroll a counted loop that also has a data-dependent early exit"};
Flag kUnrollEeKeepExits    {"unroll-ee-keep-exits",   FlagTier::Internal, CacheImpact::ModuleOutput, true,  "unroll an early-exit loop whose counted exit is inclusive (i <= n up, j >= b down) by copies that each keep both exits, with no guard and no remainder. Default ON; =0 gives it the guard-and-remainder shape"};
Flag kUnrollRejoin         {"unroll-rejoin",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "partially unroll a counted loop whose body branches and rejoins (an if inside the loop), cloning the whole body per copy"};
Flag kUnrollVaryingTrip    {"unroll-varying-trip",    FlagTier::Internal, CacheImpact::ModuleOutput, false, "unroll an inner loop whose trip count its parent recomputes per entry as for any loop: no skip when the bound varies, no cap when the start does"};
Flag kUnrollVaryingStartCap {"unroll-varying-start-cap", FlagTier::Tuning, CacheImpact::ModuleOutput, 4,     "largest unroll factor for an inner loop whose start its parent recomputes on every entry"};
Flag kLateUnroll           {"late-unroll",            FlagTier::Internal, CacheImpact::ModuleOutput, true,  "offer a loop that full unrolling made innermost to the partial unroller again, after the post-unroll simplify has shrunk it. Default ON"};
Flag kLoopPeel             {"loop-peel",              FlagTier::Internal, CacheImpact::ModuleOutput, true,  "peel a loop's first iterations when that fixes the outcome of a compare of its IV against a constant, and fold the compare in the loop that remains. Default ON"};
Flag kAffineIvUnsigned     {"affine-iv-unsigned",     FlagTier::Internal, CacheImpact::ModuleOutput, true, "the affine-IV recognizer accepts a latch whose ordered compare is unsigned (JB/JBE/JA/JAE), so a size_t-counted loop can be unrolled, peeled or reduced like an int one"};
Flag kScanLoopSplit        {"scan-loop-split",        FlagTier::Internal, CacheImpact::ModuleOutput, true, "give a loop whose `m == 0` test goes straight to its latch, past a side-effect-free scan path, a copy of the latch for its other path, so the scan cycle is its own innermost loop exiting on `m != 0`"};
Flag kWideScan             {"wide-scan",              FlagTier::Internal, CacheImpact::ModuleOutput, true, "run a scan loop (side-effect-free path, exit on `m != 0`) wide-scan-windows windows per iteration with their masks ORed into one test, while every window is in bounds and every load stays in a page it already reads"};
Flag kWideScanWindows      {"wide-scan-windows",      FlagTier::Tuning,   CacheImpact::ModuleOutput, 8,     "windows a wide-scan iteration tests at once (2..16)"};
Flag kWideScanEntryBound   {"wide-scan-entry-bound",  FlagTier::Internal, CacheImpact::ModuleOutput, true,  "wide scan: the plain loop hands off to the wide loop after U windows by comparing with min(bound, entry + K), set once per entry, instead of counting windows on its latch"};
Flag kWideScanCandLoop     {"wide-scan-cand",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "wide scan: run the candidate path for each of an iteration's windows with a candidate inside the wide loop, threading the values the outer loop carries, when that path stores nothing and calls nothing (else the scan loop takes the iteration from its first window)"};
Flag kEqExitUnroll         {"eq-exit-unroll",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "unroll a loop whose latch leaves on an IV == constant (power-of-two step) U ways, that test kept only in the last copy and the copies entered after (N mod U) prologue iterations. Default ON"};
Flag kEqExitUnrollFactor   {"eq-exit-unroll-factor",  FlagTier::Tuning,   CacheImpact::ModuleOutput, 8,     "eq-exit-unroll's largest factor (a power of two); the size budget is unroll-cost-budget"};
Flag kLoopPeelMaxCount     {"loop-peel-max-count",    FlagTier::Tuning,   CacheImpact::ModuleOutput, 7,     "most iterations loop-peel takes off one loop (LLVM unroll-peel-max-count)"};
Flag kLoopVersion          {"loop-version",           FlagTier::Internal, CacheImpact::ModuleOutput, true,  "clone a loop whose `int` index sums may wrap -- or the parent of such loops -- behind one preheader check that they do not, and compute them at 64 bits in the copy that check selects. Default ON"};
Flag kLoopVersionMaxBody   {"loop-version-max-body",  FlagTier::Tuning,   CacheImpact::ModuleOutput, 100,   "loop-version's size budget: the most instructions a loop it copies may hold"};
Flag kLoopPeelThreshold    {"loop-peel-threshold",    FlagTier::Tuning,   CacheImpact::ModuleOutput, 150,   "loop-peel size budget in instructions: no peel when twice the loop exceeds it, at most budget/size - 1 iterations (LLVM's -O2 unroll threshold)"};
Flag kSsaLoopRotate        {"ssa-loop-rotate",        FlagTier::Internal, CacheImpact::ModuleOutput, -1,    "rotate a loop whose header holds its exit test, copying the header into the preheader as the entry guard (-1 = opt default, on at O2; 0 = off; 1 = on)"};
Flag kSsaLoopRotateMaxHeader {"ssa-loop-rotate-max-header", FlagTier::Tuning, CacheImpact::ModuleOutput, 16, "largest header ssa-loop-rotate copies, in instructions (LLVM rotation-max-header-size)"};
Flag kLivenessEdgeRule     {"liveness-edge-rule",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "liveness ends a value at the conditional jump whose target alone needs it, rather than at the block's end. Default ON"};
Flag kExtNoWrapAdd         {"ext-nowrap-add",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "rewrite sext(x + c) as sext(x) + c when a dominating compare proves x + c cannot wrap, so the add folds into an address displacement. Default ON"};
Flag kExtNoWrapSub         {"ext-nowrap-sub",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "let ext-nowrap-add take a negative constant (x - c), proven not to wrap by a floor on x. Default ON"};
Flag kUnrollArmsMergeTest  {"unroll-arms-merge-test", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "rejoin unroll: leave a loop to if-conversion only when every arm's merge is one if-conversion can select at"};
Flag kEarlyLoopDelete      {"early-loop-delete",    FlagTier::Internal, CacheImpact::ModuleOutput, true,  "run SCEV exit-value replacement + dead-loop deletion BEFORE the unroller, so a loop with a closed form is deleted instead of unrolled. Default ON. =0 leaves only the post-LSR slot"};
// A single chain means the IV plus at most one accumulator; treating it like a rename cycle avoids
// replicating its carried phis per copy. Default ON. =0 restores the replicating model.
Flag kUnrollSingleChainTemps {"unroll-single-chain-temps", FlagTier::Internal, CacheImpact::ModuleOutput, true, "unroll pressure model: a single-chain loop's per-copy temporaries replicate per copy (they do not read the chain, so copies overlap); off allows 8 whenever one copy fits"};
Flag kUnrollTempsSkipAffine {"unroll-temps-skip-affine", FlagTier::Internal, CacheImpact::ModuleOutput, true, "unroll pressure model: a loop value affine in the loop's IV holds one register however many copies there are (each copy is it plus a constant), so it is not a per-copy temporary"};
Flag kUnrollSingleChain    {"unroll-single-chain",  FlagTier::Internal, CacheImpact::ModuleOutput, true,  "unroll pressure model: treat a loop carrying a SINGLE dependence chain as threaded serially"};// The guard is duplicated into the entry so the loop is bottom-tested, instead of the entry jumping
// into a top-tested header. rotateLoops cannot do this -- it runs pre-SSA at pipeline.cpp:2321, TRE
// is an SSA pass, and loop_rotation.cpp has no phi handling -- so the TRE loop is otherwise never
// rotated.
//
// Default ON: fib_rec -27.41%, and tre_sum KEEPS its closed form (1.53 vs 1.52 us) because SCEV's
// howFarToZero recognizes the bottom-tested equality exit. Costs tre_fact +5.4% (the duplicated
// guard); every other kernel is noise and all 29 checksums are identical either way. =0 restores
// the top-tested loop.
Flag kTreRotate            {"tre-rotate",           FlagTier::Internal, CacheImpact::ModuleOutput, true, "rotate the loop TRE builds so it is bottom-tested rather than top-tested"};
// Distinct from `tco`, which makes the same call a sibcall but still tears down and rebuilds the
// frame.
//
// Default ON: the loop it manufactures is what SCEV then collapses to a closed form (tre_sum
// 294.7 -> 1.5 us), and the loop alone also wins where no closed form exists (tre_walk -33.5%,
// tre_gcd -14.3%). =0 restores the sibcall-only path.
Flag kTre                  {"tre",                  FlagTier::Internal, CacheImpact::ModuleOutput, true, "tail-recursion elimination: rewrite a self tail call into a loop, so recursion stops costing a frame per level"};
Flag kTreFoldReturn        {"tre-fold-return",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "tail-recursion elimination: fold a return block reached by `jmp` from a self call's block into that block, so the call is a tail call (the shape inlining leaves)"};
Flag kTreTrace             {"tre-trace",              FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "trace tail-recursion elimination: per-function verdict (ELIGIBLE with the call sites, or the guard that rejected it)"};
Flag kInvhoist             {"invhoist",               FlagTier::Internal, CacheImpact::ModuleOutput, false, "enable invariant index-base hoisting"};
// Requires PHORM_SCEV. Default ON; =0 disables.
Flag kJumpThread           {"jump-thread",            FlagTier::Internal, CacheImpact::ModuleOutput, true,  "SCEV correlated-branch jump threading: thread a merge whose CMP-on-phi outcome is SCEV-known per incoming edge"};
Flag kJumpThreadPaths      {"jump-thread-paths",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "jump threading: route an edge past a chain of branches its constants and dereferenced (non-null) pointers decide"};
Flag kJumpThreadGuardFacts {"jump-thread-guard-facts", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "path jump threading: a dominating `cmp v, C ; je/jne` pins v == C on its equal side and v != 0 on the other side of a test against 0"};
Flag kJumpThreadDupLimit {"jump-thread-dup-limit", FlagTier::Internal, CacheImpact::ModuleOutput, -1, "apply at most N jump-thread block copies and folds per function (-1 = no limit); bisects a miscompile to one edit"};
Flag kJumpThreadDupFn    {"jump-thread-dup-fn",    FlagTier::Internal, CacheImpact::ModuleOutput, "", "restrict jump-thread block copies and folds to functions whose name contains this substring; bisects a miscompile to one function"};
Flag kJumpThreadSameCompare {"jump-thread-same-compare", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "path jump threading: a compare of the same registers as a dominating guard's sets the flags that guard's branch read, so its condition is known"};
Flag kJumpThreadDupMaxSplit {"jump-thread-dup-max-split", FlagTier::Tuning, CacheImpact::ModuleOutput, 48, "path jump threading: the copy bound where EVERY predecessor decides the block's branch (the copy splits its paths, no dynamic cost); at most jump-thread-dup-max disables it"};
Flag kJumpThreadDupMax {"jump-thread-dup-max", FlagTier::Internal, CacheImpact::ModuleOutput, 6, "path jump threading: where no sound bypass exists, copy a block of at most N instructions for a predecessor whose values decide its branch (or one past it), and fold a branch its only predecessor decides; 0 disables"};
Flag kJumpThreadDupFreeCopies {"jump-thread-dup-free-copies", FlagTier::Internal, CacheImpact::ModuleOutput, false, "price a jump-thread block copy without its register copies and constant materializations, as LLVM's duplication cost skips free instructions"};
Flag kInvhoistNogate      {"invhoist-nogate",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "invhoist without the profit gate"};
Flag kIdxbaseNogate        {"idxbase-nogate",         FlagTier::Internal, CacheImpact::ModuleOutput, false, "index-base fold without the profit gate"};
Flag kIdxbaseThreadExt     {"idxbase-thread-ext",     FlagTier::Internal, CacheImpact::ModuleOutput, false, "index-base fold threads a 32->64 MOVX index extension (strfind h[i+j] shape)"};
// Only for a single-exit loop: an early exit means few iterations, and the seed costs per ENTRY what
// it saves per ITERATION. Default ON; =0 disables.
Flag kIndvars              {"indvars",                FlagTier::Internal, CacheImpact::ModuleOutput, true,  "IndVarSimplify: widen affine IVs to native width, seeding one extension in the preheader so the per-iteration 32->64 extensions become redundant"};Flag kScev                 {"scev",                   FlagTier::Internal, CacheImpact::ModuleOutput, true,  "SCEV-driven loop transforms (guard elimination + LSR). Default ON; =0 selects the legacy pre-SCEV base-hoist path"};
Flag kLsrIndexUnify        {"lsr-index-unify",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "LSR: also canonicalize constant-offset index splits onto the phi, for groups of at least four distinct indices"};
Flag kLsrScaledBase        {"lsr-scaled-base",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "LSR base-hoist: also hoist a const-scaled-IV invariant (`i*8` in buf[i*8+j]), not only a variable-mul (`i*n`). Default off pending measurement"};
// Fires only when the def-tree holds a genuine multiply/shift, never a pointer walk.
// Default ON.
Flag kLsrScalarReduce      {"lsr-scalar-reduce",      FlagTier::Internal, CacheImpact::ModuleOutput, true, "operator strength reduction: materialize a body-affine value (`2i+7`) as one additive IV, not a per-iteration mul/shl"};
Flag kLsrOsrNarrowSum      {"lsr-osr-narrow-sum",     FlagTier::Internal, CacheImpact::ModuleOutput, true, "operator strength reduction: also carry a wrapping narrow sum consumed by an extension (`movsxd(i*n + j)`) as its own narrow IV"};
Flag kLsrOsrTrace          {"lsr-osr-trace",          FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "trace operator-strength-reduction candidates: body-defined affine AddRecs with step != +/-1"};
// Requires PHORM_SCEV. Default ON; =0 disables.
Flag kLoopDelete           {"loop-delete",            FlagTier::Internal, CacheImpact::ModuleOutput, true,  "SCEV exit-value replacement + dead-loop deletion: replace a post-loop use of a counted IV with its closed form, then delete a provably-terminating side-effect-free loop whose outputs are all dead"};
// Only when a co-live phi affiliate still needs it and an alternate colour is free.
Flag kPhiColorReserve      {"phi-color-reserve",      FlagTier::Internal, CacheImpact::ModuleOutput, false, "phi-align colour reservation: in the recolour pass, forbid a non-member from stealing a loop-carried phi's colour"};
Flag kFpLoadFold           {"fp-load-fold",           FlagTier::Internal, CacheImpact::ModuleOutput, false, "enable FP load folding into SSE ops"};
Flag kRunCoalescer         {"run-coalescer",          FlagTier::Internal, CacheImpact::ModuleOutput, false, "force the standalone coalescer pass"};
Flag kStorePromote         {"store-promote",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "store promotion (default on; =0 disables)"};
Flag kPromoteGprBudget     {"promote-gpr-budget",     FlagTier::Tuning,   CacheImpact::ModuleOutput, -1,    "LICM GPR promotion budget (-1 = default)"};
Flag kPromoteXmmBudget     {"promote-xmm-budget",     FlagTier::Tuning,   CacheImpact::ModuleOutput, -1,    "LICM XMM promotion budget (-1 = default)"};
// CSE seeding a cross-block expression into a deeper loop saves a recompute but holds the value
// across the whole inner loop, and that is the expensive half when the inner loop is the hot one.
//
// THREE CONDITIONS, all necessary, each added because the version without it measured WORSE:
//   (1) the reuse is at a deeper loop depth than the def;
//   (2) the receiving loop is over its GPR budget by EXACTLY ONE -- recompute frees exactly one
//       register, so it rescues a loop one short and merely adds an instruction to one hopelessly
//       over. matmul's two kernels decline the same IMUL_RR at the same depths with the same
//       operands live and differ only in loop pressure: 15/14 declining WINS -4.94%, 18/14
//       declining LOSES +16.92%;
//   (3) ONE decision per expression, applied to all its reuse sites. Per-site is the worst outcome
//       available: the register stays pinned for the sites that still reuse it while the declined
//       site pays a recompute for nothing (tiled_unroll4 seeds one expr into blocks at pressure
//       18, 18 and 15; declining only the third cost +17.9%).
//
// Pressure comes from the shared computePressure over the loop's blocks -- the same query LICM's
// gates use, memoized per loop. Intra-block reuse is untouched.
//
// Default ON: matmul_tiled -5.06%, tre_sub -7.90%, strfind_deep -0.48%, no regressions anywhere.
Flag kCseLoopDepthGate     {"cse-loop-depth-gate",    FlagTier::Internal, CacheImpact::ModuleOutput, true,  "CSE: don't seed a cross-block expression into a deeper loop that cannot spare the register"};
// The dominance test is BINARY (a block either runs every trip or does not). With closed-form loop
// scaling BFI has a real dynamic range, and it also separates blocks WITHIN a nesting level, so a
// guarded cold tail inside a hot loop stops scoring as hot as the loop body. Feeds
// usedOnlyInColdBlocks -> kColdUseDrop (default ON) + kColdVictim. Requires bfi-loop-scale.
//
// The evidence is decision-level, not wall-clock: the consumer also requires acrossCallGpr and
// every bench kernel's hot loop is call-free, so no kernel can time this. With cold-freq-trace over
// module code, json 4 of 8 loops classify differently, ast 5 of 13. The direction is one-sided
// (freqHot > domHot everywhere it differs): the binary proxy over-declares coldness on likely-taken
// arms, and over-declared coldness means over-dropping.
//
// Default ON.
Flag kColdByFreq           {"cold-by-freq",           FlagTier::Internal, CacheImpact::ModuleOutput, true,  "Belady coldness: classify an in-loop block hot/cold by BLOCK FREQUENCY relative to the loop header (cold-freq-pct), not by whether it dominates every back-edge source"};
// Answers "would cold-by-freq change any decision here" without needing the drop to fire.
Flag kColdFreqTrace        {"cold-freq-trace",        FlagTier::Debug,    CacheImpact::ForcesRecompile, false, "trace the coldness predicate: per loop, how the frequency-ratio classification differs from the back-edge-dominance one, plus every cold-use drop"};
Flag kColdFreqPct          {"cold-freq-pct",          FlagTier::Tuning,   CacheImpact::ModuleOutput, 50,    "cold-by-freq threshold: a block is HOT when its frequency is at least this percent of its loop header's (50 = runs at least half the trips)"};
// Hoisting pins the value across the whole loop, so an unbounded hoist manufactures a pressure cliff
// at the loop head that the spiller then has to undo. Without this gate the hoist path has NO
// pressure model: the remat gate declines one CATEGORY (constant-rooted chains), not a quantity.
//
// Per-candidate delta follows LLVM MachineLICM's shape rather than a flat +1: inc=1 if the def still
// has an in-loop use after the set is hoisted, dec = invariant operands used exactly once in the
// loop. dec is load-bearing -- `t = a + b` on invariant a,b is inc=1 dec=2, a net RELIEF of one
// register, which a flat +1 model would wrongly decline. Declines feed the existing willHoist
// closure, so a declined producer drops its dependent consumers too.
//
// Default ON: matmul_tiled -1.69% (CoV 0.07/0.10), matmul_tiled_probe -0.15%, nothing worse than
// +0.13% across the bench.
Flag kLicmPressureGate     {"licm-pressure-gate",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "LICM: stop hoisting once the loop's register pressure would exceed licm-hoist-{gpr,xmm}-budget"};
Flag kLicmHoistGprBudget   {"licm-hoist-gpr-budget",  FlagTier::Tuning,   CacheImpact::ModuleOutput, -1,    "LICM hoist GPR pressure budget (-1 = default 14, matching store promotion: 16 - RSP - 1 margin)"};
Flag kLicmHoistXmmBudget   {"licm-hoist-xmm-budget",  FlagTier::Tuning,   CacheImpact::ModuleOutput, -1,    "LICM hoist XMM pressure budget (-1 = default 15, matching store promotion: 16 - 1 margin)"};
Flag kSlotColor            {"slot-color",             FlagTier::Internal, CacheImpact::ModuleOutput, true,  "slot coloring (default on; =0 disables)"};
Flag kNoArgCoalesce        {"no-arg-coalesce",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable arg->param-reg coalesce peephole"};
Flag kBbLayout             {"bb-layout",              FlagTier::Internal, CacheImpact::ModuleOutput, "mbpchain", "block-layout strategy: mbpchain | loopchain | greedy | exttsp | reverse | off"};
// A/B only: OFF keeps the port's two departures from LLVM.
Flag kLayoutFaithfulHblp   {"layout-faithful-hblp",   FlagTier::Internal, CacheImpact::ModuleOutput, false, "mbpchain: a successor waits for a better layout predecessor by LLVM's frequency test, hot or not"};
// Separate from the test above for the A/B; no effect with it OFF.
Flag kLayoutMbpComputedEdges {"layout-mbp-computed-edges", FlagTier::Internal, CacheImpact::ModuleOutput, true, "with layout-faithful-hblp: honor edges decided ahead (loop tops, trellis other side) and place trellises as a whole"};
Flag kLayoutCopyJmpTail    {"layout-copy-jmp-tail",   FlagTier::Internal, CacheImpact::ModuleOutput, true, "mbpchain/loopchain: a taken jmp inside an innermost loop gets its own copy of the short run up to the loop's next in-loop branch, and jumps to that branch"};
Flag kLayoutTakeDeferred   {"layout-take-deferred",   FlagTier::Internal, CacheImpact::ModuleOutput, true, "mbpchain: when every successor waits for a better predecessor and nothing else is ready, take the likeliest waiting one rather than an unrelated block"};
// A/B only: gcc connect_traces' block copy, a departure from the LLVM port.
Flag kLayoutCopyOnConnect  {"layout-copy-on-connect", FlagTier::Internal, CacheImpact::ModuleOutput, false, "mbpchain/loopchain: a taken jmp to a small multi-predecessor block becomes a copy of that block when the copy returns or falls into the next block"};
Flag kBpLoop               {"bp-loop",              FlagTier::Internal, CacheImpact::ModuleOutput, false, "block-placement loop heuristic"};
Flag kLoopAlign            {"loop-align",             FlagTier::Internal, CacheImpact::ModuleOutput, true,  "align loop headers (default on; =0 disables)"};
// The three below use LLVM's alignBlocks fall-through test in place of RyuJIT's call exclusion
// and 96B size cap. Default ON together: callpress -3.8%, sha1 -2.8%, callpress_norec -0.8%,
// strfind neutral. Lifting the size cap alone costs strfind +16% (a pad on its per-position
// search loop's hot fall-in edge), which the fall-through test removes.
Flag kLoopAlignSkipCalls   {"loop-align-skip-calls",  FlagTier::Internal, CacheImpact::ModuleOutput, false, "do not align a loop that contains a call"};
Flag kLoopAlignFallThrough {"loop-align-fallthrough", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "align a loop header only if its layout predecessor does not fall in, or falls in on an edge colder than 1/5 of the header (LLVM alignBlocks)"};
Flag kLoopAlignLarge       {"loop-align-large",       FlagTier::Internal, CacheImpact::ModuleOutput, true,  "align a loop body over 96 bytes with the full pad budget instead of skipping it"};
Flag kRematHoistLoopPhi   {"remat-hoist-loop-phi",   FlagTier::Internal, CacheImpact::ModuleOutput, true,  "remat hoist leaves a constant in its loop when a phi in that loop reads it (the edge moves it either way)"};
Flag kLoopAlignMid         {"loop-align-mid",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "boundary32: give a 65..96-byte loop body the full pad budget instead of 7 bytes"};
// So cold loops do not spend I-cache on padding. Both LLVM and GCC gate alignment on frequency; we
// currently do not. Default OFF pending measurement.
Flag kLoopAlignHot         {"loop-align-hot",         FlagTier::Internal, CacheImpact::ModuleOutput, false, "only align a loop header whose block frequency is at least loop-align-hot-frac of the function entry"};
Flag kLoopAlignHotFrac     {"loop-align-hot-frac",    FlagTier::Tuning,   CacheImpact::ModuleOutput, 20,    "loop-align-hot threshold as a percent of entry frequency (default 20, matching LLVM's ColdProb of 1/5)"};
// So a loop entered about as often as it iterates does not pay its padding on the hot entry path.
// GCC's align_loop_iterations test. Default OFF pending measurement.
Flag kLoopAlignRatio       {"loop-align-ratio",       FlagTier::Internal, CacheImpact::ModuleOutput, false, "only align a loop header whose average trip count reaches loop-align-ratio-min"};
Flag kLoopAlignRatioMin    {"loop-align-ratio-min",   FlagTier::Tuning,   CacheImpact::ModuleOutput, 4,     "loop-align-ratio minimum average trip count (default 4, matching GCC's param_align_loop_iterations)"};
Flag kAlignSearchPadMax    {"align-search-pad-max",   FlagTier::Tuning,   CacheImpact::ModuleOutput, -1,    "largest alignment pad, in bytes, worth paying for a multi-exit (search-shaped) loop header; -1 pads it like any other loop"};
//   boundary32  32B, 31/31/7 budget, pad-to-boundary (the default)
//   minchunk    32B boundary, 15/7/3/1 budget by loop size; pads only when it drops a spanned 32B
//               DSB window
//   ryujit      minchunk's budget, pad-to-boundary
//   orig        32B, 31/15/7
//   gcc16       16B, pad <= 8
//   line64all   every header to a 64B line start, pad <= 63 (needs func-base-align >= 64)
//   none        no padding
Flag kLoopAlignStrategy    {"loop-align-strategy",    FlagTier::Internal, CacheImpact::ModuleOutput, "",    "innermost-loop-header padding strategy: boundary32 (empty = the default), line64 / line64min / line64all (need func-base-align >= 64), minchunk, ryujit, orig, gcc16 or none"};
Flag kAlignJumpTargets     {"align-jump-targets",     FlagTier::Internal, CacheImpact::ModuleOutput, false, "also align hot in-loop blocks entered mainly by jumps, not just loop headers (LLVM alignBlocks / gcc jump alignment)"};
Flag kAlignAllDepths       {"align-all-depths",       FlagTier::Internal, CacheImpact::ModuleOutput, false, "align-jump-targets, extended to the headers of non-innermost loops, which no other rule aligns (LLVM and gcc align at every loop depth)"};
Flag kAlignJumpTargetOnly  {"align-jump-target-only", FlagTier::Internal, CacheImpact::ModuleOutput, "", "keep only the listed jump-target alignment marks, a +-separated list of function-prefix:block (empty = all)"};
Flag kAlignJumpTargetMax   {"align-jump-target-max",  FlagTier::Tuning,   CacheImpact::ModuleOutput, 15,    "most padding bytes align-jump-targets spends on one block (15 = LLVM, 10 = gcc's 16:11)"};
Flag kAlignJumpTargetBoundary {"align-jump-target-boundary", FlagTier::Tuning, CacheImpact::ModuleOutput, 16, "boundary align-jump-targets pads to, in bytes (16 = LLVM and gcc)"};
Flag kReassocOrder         {"reassoc-order",         FlagTier::Internal, CacheImpact::ModuleOutput, "",    "where the post-unroll simplify+reassociate block runs relative to LSR. Empty/early (DEFAULT) = before LSR; late = after it; both = both slots."};
// Default ON: triangular_nest 10291 -> 4585 us (CoV 0.015), from 1.98x behind gcc to 12% ahead of
// it; everything else on the 50-kernel corpus inside noise, checksum parity held. =0 disables.
Flag kReassocInvHoist      {"reassoc-inv-hoist",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "reassociation: sum a chain's LOOP-INVARIANT addends in the preheader, so the loop stops re-adding what does not change"};
Flag kReassocInvHoistBase  {"reassoc-inv-hoist-base", FlagTier::Internal, CacheImpact::ModuleOutput, true, "reassoc-inv-hoist: count a chain's invariant BASE as an invariant term too, so `inv + base + iv` hoists `inv + base`"};
Flag kReassocLatency       {"reassoc-latency",       FlagTier::Internal, CacheImpact::ModuleOutput, true,  "reassociation: order a loop add chain so the tightest loop-carried operand is added last. Default ON; =0 disables."};
Flag kUnrollFoldCost       {"unroll-fold-cost",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "unroll cost model: charge a body for the instructions surviving address-mode folding. Default ON; =0 restores the raw count."};
Flag kUnrollCalls          {"unroll-calls",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "unroll: allow a loop whose body contains a call. Default ON; =0 refuses every call-bearing loop."};
Flag kDeadExtLeaRet        {"dead-ext-lea-ret",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "peephole: when deleting a dead self-extension, count a 32-bit LEA as a narrow read and a RET as end-of-life for a volatile register. Default ON; =0 disables."};
Flag kNarrowArgCopy        {"narrow-arg-copy",       FlagTier::Internal, CacheImpact::ModuleOutput, false, "cc-lowering: marshal a 32-bit integral call argument with a 32-bit register move instead of a 64-bit one. Default OFF."};
Flag kReassocParallel      {"reassoc-parallel",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "reassociation: emit a wide loop add chain as two partial sums joined at the end instead of one serial spine. Default ON; =0 restores the serial spine."};
Flag kReassocLeaLinks      {"reassoc-lea-links",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "reassociation: read an `lea rd, [base + idx*scale + disp]` back as a chain link. Default ON; =0 stops the walk at every LEA."};
Flag kInlineRecursiveAddrArg{"inline-recursive-addr-arg", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "auto-inline a self-recursive body with ONE self-call when that call passes an address. Default ON; =0 restores the two-self-call minimum."};
Flag kInlineRecursiveLeaveTail{"inline-recursive-leave-tail", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "self-inlining leaves a function's accumulator tail self-call as a call for tail recursion elimination, unless its self-calls overlap (one parameter offset by constants). Default ON; =0 expands every self-call."};
Flag kInlineCostThreading {"inline-cost-threading", FlagTier::Internal, CacheImpact::ModuleOutput, true, "inline cost estimate: model the callee's own JumpThreading/GVN -- decided conditions, guard-exit threading, constant pointer offsets, fresh-allocation noalias. Default ON; =0 restores the unthreaded walk."};
Flag kInlineCostIndirectCall {"inline-cost-indirect-call", FlagTier::Internal, CacheImpact::ModuleOutput, true, "inline cost estimate: an indirect call to an unknown target costs its argument setup and the call, with no call penalty (LLVM visitCallBase). Default ON."};
Flag kInlineCostAddrBinding {"inline-cost-addr-binding", FlagTier::Internal, CacheImpact::ModuleOutput, true, "inline cost estimate: a by-address parameter is bound to its argument's ADDRESS -- forwarded unchanged, accessed as memory, SROA-credited to its root parameter. Default ON; =0 restores the load-of-member binding."};
Flag kInlineCostTempAddr {"inline-cost-temp-addr", FlagTier::Internal, CacheImpact::ModuleOutput, true, "inline cost estimate: an aggregate temporary passed to a by-address parameter is bound to its storage's address, so reads of its just-stored fields are no loads"};
Flag kInlineCallsiteAbi {"inline-callsite-abi", FlagTier::Internal, CacheImpact::ModuleOutput, true, "inline price: credit a call site with its call protocol as the ABI emits it (a by-value aggregate in memory and a hidden-pointer result copied word by word, as LLVM prices byval)"};
Flag kInlineCostFieldAddr {"inline-cost-field-addr", FlagTier::Internal, CacheImpact::ModuleOutput, true, "inline cost estimate: `&param.field` stays SROA-credited to the parameter until the address escapes (stored, combined, compared to non-null, passed)"};
Flag kInlineSelfCallBySig  {"inline-self-call-by-sig", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "auto-inline analysis: a same-name, same-arity call is a SELF-call only when its resolved callee has this function's parameter types. Default ON; =0 restores name + arity."};
Flag kMssaSlotModRef       {"mssa-slot-modref",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "memory-ssa: a call cannot read or write a frame slot whose address never left the function. Default ON; =0 restores the wildcard call clobber."};
Flag kMssaCyclePhi         {"mssa-cycle-phi",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "memory-ssa clobber walk: treat any access already on the walk stack as a cycle reference carrying no clobber, not only the phi being resolved. Default ON; =0 restores the self-only test."};
Flag kMssaSretDest         {"mssa-sret-dest",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "memory-ssa: a frame slot whose address leaves only as a hidden return destination is written by that call alone, not reachable by every call. Default ON; =0 escapes the slot."};
Flag kMssaAddRrDerive      {"mssa-addrr-derive",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "frame-slot tracking: an ADD_RR with one tracked operand derives an address of that slot instead of escaping it. Default ON; =0 escapes the slot at every indexed access."};
Flag kAliasPtrVsLocal      {"alias-ptr-vs-local",    FlagTier::Internal, CacheImpact::ModuleOutput, true,  "a pointer dereference cannot alias a frame slot whose address never escaped. Default ON; =0 restores MayAlias for every pointer-vs-slot pair."};
Flag kLicmPromoteSlots     {"licm-promote-slots",    FlagTier::Internal, CacheImpact::ModuleOutput, true, "LICM store promotion: promote a frame-slot location using the base-register-free slot forms."};
Flag kLicmSkipUncarriedLocals {"licm-skip-uncarried-locals", FlagTier::Internal, CacheImpact::ModuleOutput, true, "LICM store promotion leaves to SRA a non-escaping local whose every in-loop load reads a store earlier in its own iteration."};
Flag kSra                  {"sra",                   FlagTier::Internal, CacheImpact::ModuleOutput, true, "scalar replacement: turn a non-escaping frame local whose every access is an exact load or store into SSA values, before the early load-CSE."};
Flag kSraSplitCopies       {"sra-split-copies",      FlagTier::Internal, CacheImpact::ModuleOutput, true, "scalar replacement splits a copy between two locals of one partition shape into a load and store a partition, so both sides promote."};
Flag kSraLate              {"sra-late",              FlagTier::Internal, CacheImpact::ModuleOutput, true, "scalar replacement again after full unrolling, in a function it unrolled: a local buffer indexed by the unrolled loop's counter becomes SSA values."};
Flag kEarlyFoldChain      {"early-fold-chain",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "run DCE, jump threading, the SSA CFG simplifier and load-CSE once more right after the early load-CSE, so inlined re-tests fold before FoldLoadIntoAlu and if-conversion. Default ON"};
Flag kSraTrace             {"sra-trace",             FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace scalar replacement: each candidate, decline and rewrite."};
Flag kSraFn                {"sra-fn",                FlagTier::Debug,  CacheImpact::ModuleOutput, "", "run scalar replacement only in functions whose name contains this text (empty: every function)."};
// Cross-block ONLY along a single-predecessor chain, never a general dominating
// block: with one predecessor per step no MemoryPhi can sit between store and
// load, so the nearest clobber is the last writer for the same reason it is
// inside one block. The general dominating-block form is unsound: it can forward
// past a back edge. Peeled self-recursion produces exactly this chain shape.
Flag kStlCrossBlock        {"stl-cross-block",       FlagTier::Internal, CacheImpact::ModuleOutput, true,  "store-to-load: forward a dominating store to a load in a later block when no block a path between them can cross writes the location. Default ON; =0 restores block-local forwarding."};
Flag kStlMemoryPhi         {"stl-memory-phi",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "store-to-load: when every predecessor of a load's block stores the location, replace the load with a phi of the stored values (a loop-carried sum stays in a register). Default ON"};
// NOT the structural top->bottom rotation -- that is `loop-rotate`. Default ON; =0 disables.
Flag kBbBackedgeFallthrough{"bb-backedge-fallthrough", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "block-layout: place a loop's unconditional back-edge JMP tail before the header, so the JMP elides as a fall-through"};
// Rotate each loop's contiguous range so the exiting block maximizing freq*P(exit) is last, letting
// the hot exit fall through to the post-loop code.
//
// Needs BlockFrequencyAnalysis. Default OFF pending measurement.
Flag kBbHotExitRotate      {"bb-hot-exit-rotate",     FlagTier::Internal, CacheImpact::ModuleOutput, false, "block-layout: frequency-driven loop rotation"};
Flag kBbLikelyJcc          {"bb-likely-jcc",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "block-layout: when neither target of a Jcc+JMP pair is the next block, put the likelier target on the Jcc. Default ON; =0 keeps the layout's polarity"};
// So the hot spine lands contiguously. Default OFF pending measurement.
Flag kBbFreqChain          {"bb-freq-chain",          FlagTier::Internal, CacheImpact::ModuleOutput, false, "block-layout: release loopAwareChainOrder's deferred exit-continuations hottest-first, not reverse-insertion"};
// For a loop containing an inner loop, rotate the outer range so the inner loop's continuation
// becomes the layout top, letting the handler->advance->guard path fall through into the loop.
//
// Pure reorder. Default OFF pending measurement.
Flag kBbSpineRotate        {"bb-spine-rotate",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "block-layout: continuation-hoisting loop rotation"};
// Scored on hot-weighted taken-branch cost, applied only on a strict improvement.
// Default OFF; =1 enables.
Flag kBbLatchBeforeHeader  {"bb-latch-before-header", FlagTier::Internal, CacheImpact::ModuleOutput, false, "block-layout: for a multi-latch loop, move the run ending at one latch to sit immediately before the header, so that path re-enters by fall-through"};
Flag kLoopMergeLatches     {"loop-merge-latches",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "loop analysis: build one natural loop per HEADER carrying every back edge into it, instead of one loop per back edge (=0 restores the per-edge loops)"};
// BranchProbabilityAnalysis (cfg/analyses/branch_probability.cpp)
// per-heuristic gates. bp-loop (above) is the Ball-Larus Loop Branch Heuristic;
// these are the remaining ones. bp-scan-exit is the load-bearing rule: at a
// NON-header block of a loop with a data-dependent early exit (strfind's inner
// `while (j<nlen && h[i+j]==n[j])` mismatch from `and.rhs`), INVERT the loop
// heuristic -- the early exit is hot, the back-edge cold -- so the analysis does
// NOT reproduce the textbook TC=31 misprediction. Only
// takes effect when bp-loop is on (it modifies that heuristic).
// Default OFF because it is not generally sound: static analysis cannot tell a dominant early exit (a
// mismatch scan) from a rare one (a success return), and guessing wrong marks the hot loop-advance
// cold. Opt-in.
Flag kBpScanExit           {"bp-scan-exit",           FlagTier::Internal, CacheImpact::ModuleOutput, false, "BFI: invert the loop branch heuristic at a data-dependent non-header exit"};
Flag kBpReturn             {"bp-return",              FlagTier::Internal, CacheImpact::ModuleOutput, true,  "BFI: return heuristic (a successor that returns is not-taken)"};
Flag kBpCall               {"bp-call",                FlagTier::Internal, CacheImpact::ModuleOutput, true,  "BFI: call heuristic (a successor containing a CALL is not-taken)"};
// `if (x == K)` / `if ((x & M) == 0)` therefore read as guards. Fires LAST, only where every other
// heuristic declined and the edges are still 50/50, so it cannot override them.
//
// WORKS (callpress's 1-in-1024 guard goes 0.500 -> 0.250) but measured INERT: the layout is
// byte-identical with it on, and the whole bench is noise.
Flag kBpOpcode             {"bp-opcode",              FlagTier::Internal, CacheImpact::ModuleOutput, false, "BFI opcode heuristic (Ball-Larus): predict an integer equality test against a constant to FAIL"};
Flag kBpDump               {"bp-dump",                FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "BFI: run + dump per-block BranchProbability/BlockFrequency (validation trigger for the otherwise-inert analyses)"};
// A bounded convergence loop that EXHAUSTS its cap is a defect, not a slow case, and
// nothing else can see it: the size sweep measures a non-convergent pass as LINEAR
// (the cap turns non-convergence into a constant factor, which is exactly what an
// exponent fit discards), and the flat profile only says the pass is expensive.
Flag kCapAudit             {"cap-audit",              FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "report each bounded convergence loop that runs out of rounds instead of converging, as `[CAP] <pass> <fn> exhausted <n>/<cap>`"};
// Closed form = delete back edges, exact acyclic sweep, per-loop scale 1/(1-backedge mass); the
// GCC/LLVM trip-count model.
//
// An iterative fixpoint cannot solve nested loops: it propagates ~one trip per cycle per sweep, so
// matmul's 6-deep nest reads 121 at a 256-sweep cap and 22740 at 50000, still climbing toward ~10^6.
Flag kBfiLoopScale         {"bfi-loop-scale",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "BlockFrequency: compute nested-loop frequency in CLOSED FORM instead of by iterative fixpoint"};
Flag kCssaIsolate         {"cssa-isolate",           FlagTier::Internal, CacheImpact::ModuleOutput, false, "before colouring, give each phi input that interferes with the phi or a sibling input a copy of its own (0: colour with the phis and leave every edge's moves to phi destruction)"};
Flag kCssaMinIsolate       {"cssa-min-isolate",       FlagTier::Internal, CacheImpact::ModuleOutput, true,  "cSSA minimal phi-copy isolation (default on; =0 disables)"};
Flag kCssaMinIsolateVn     {"cssa-min-isolate-vn",    FlagTier::Internal, CacheImpact::ModuleOutput, false, "cSSA minimal phi-copy isolation: value numbering of the copies"};
Flag kFpReassociate      {"fp-reassociate",         FlagTier::Tuning,   CacheImpact::ModuleOutput, false, "let the loop vectorizer reassociate a floating-point sum or difference carried by a loop (one partial sum per lane, added together at the loop's end), so the result may differ from the source order in its last bits; nothing else is relaxed"};
Flag kFpContract          {"fp-contract",            FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "fuse a multiply whose only reader is an add or subtract in the same block into one fused multiply-add, rounded once (gcc's -ffp-contract=fast; =0 keeps them separate)"};
Flag kFpFmaNegFold       {"fp-fma-neg-fold",        FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "a fused multiply-add whose addend is a negation reads the negated value and becomes a fused multiply-subtract (and the reverse): fma(a, b, -c) as one vfmsub"};
Flag kFpFmaNegMulFold    {"fp-fma-neg-mul-fold",    FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "a fused multiply-add whose multiplicand is a negation reads the negated value and becomes a fused negated multiply-add (and the reverse): fma(-a, b, c) as one vfnmadd"};
Flag kFpContractFnma     {"fp-contract-fnma",       FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "c - a*b contracts into one fused negated multiply-add (vfnmadd) instead of a multiply and a subtract"};
Flag kFpContractMinChains {"fp-contract-min-chains", FlagTier::Tuning,   CacheImpact::ModuleOutput, 8,     "fewest independent loop-carried FP chains a loop needs before fp-contract fuses the adds on them; with fewer, FMA latency on the chain outweighs the saved multiply"};
Flag kFpContractMemoryChains {"fp-contract-memory-chains", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "fp-contract also counts accumulators carried through memory (a load of an invariant address, the add, a store back to it) as loop-carried FP chains"};
Flag kFpConstFold          {"fp-const-fold",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "FP constant folding (default on; =0 disables)"};
Flag kFpConstFoldAtUse     {"fp-const-fold-at-use",   FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "fp-const-fold-pressure: a constant folds only into its readers in blocks over the registers, as many as each block is over, not wherever its loop's peak is"};
Flag kFpConstFoldPressure  {"fp-const-fold-pressure", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "FP constant folding: a constant from outside a loop folds into its use inside one whose XMM pressure exceeds the registers, instead of being rebuilt on the back edge"};
Flag kFpPoolOperands       {"fp-pool-operands",       FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "a vector constant the spiller rebuilds for one use becomes that use's 32-byte pool memory operand, instead of a broadcast into a register before it"};
Flag kFpPoolOperandsLimit  {"fp-pool-operands-limit", FlagTier::Internal, CacheImpact::ModuleOutput, -1,    "stop fp-pool-operands after this many folds in the cfg-debug-fn function (-1 = unlimited)"};
Flag kFpZeroIdiom          {"fp-zero-idiom",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "an FP or vector zero is the xorps zero idiom, not a GPR zero moved across"};
Flag kConstLowLift         {"const-low-lift",         FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "a float reading a constant lifted into an xmm by an 8-byte move reads its low 32 bits as that float, as it would through a 4-byte one (its splat one pool broadcast)"};
Flag kFpPoolLoads          {"fp-pool-loads",          FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "a scalar FP constant held in a register is one load from the constant pool, not an immediate moved across from a GPR"};
Flag kSelectSinkTrees     {"select-sink-trees",      FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "two arms of a diamond whose values are one tree of scalar FP ops on different leaves become that tree once in the merge, each differing leaf a phi"};
Flag kNoSpilledPhiLower    {"no-spilled-phi-lower",   FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable the spilled-phi lowering pass (spilled phis then go through the maximal CssaIsolate)"};
Flag kNoFwdRel8            {"no-fwd-rel8",            FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable forward Rel8 jcc shortening"};
// [LOOPALIGN] gives body size, offset, spanned/minimum 32B window counts, pad needed vs budget, and
// PAD <n> or SKIP <reason>. [LOOPALIGN-CAND] gives why a header was never a candidate.
Flag kDumpLoopAlign       {"dump-loop-align",        FlagTier::Debug,    CacheImpact::RuntimeOnly, false, "dump each innermost-loop-header alignment decision to stderr"};
// The offset strips ASLR but is NOT stable run-to-run: the parallel pool places functions in
// completion order. Pin PHORM_PARALLEL_THREADS=1 for deterministic placement before diffing two runs.
Flag kDumpPlacement       {"dump-placement",       FlagTier::Debug,    CacheImpact::RuntimeOnly, false, "dump every JIT-placed function's CodeCache address, region offset and size as [PLACEMENT] lines"};
// The run's own compile, not a replica of it, so a dump cannot disagree with what runs.
Flag kDumpCode            {"dump-code",            FlagTier::Stable,   CacheImpact::RuntimeOnly, "", "compile the script exactly as a run does, then print its code to stdout instead of running main: ir (post-pipeline), asm (the placed listing) or bytes (hex + reloc lines)"};
Flag kDumpPmod            {"dump-pmod",            FlagTier::Stable,   CacheImpact::RuntimeOnly, "", "print the named .pmod file as text and exit: header, sections (size, hash), string tables, IR functions and their decoded bodies -- what tools/pmoddiff.phorm compares"};
Flag kListPmods           {"list-pmods",           FlagTier::Stable,   CacheImpact::RuntimeOnly, "", "print what the named .pmod file, or each one in the named folder, was compiled for (level, vector width, extras) and with which overrides, and exit"};
Flag kDumpCpu             {"dump-cpu",            FlagTier::Stable,   CacheImpact::RuntimeOnly, false, "print what this CPU and its OS support and exit: vendor, family, model, the x86-64 level, each level's missing features, the AVX-512 extras, XCR0"};
Flag kDumpCodeImports     {"dump-code-imports",    FlagTier::Stable,   CacheImpact::RuntimeOnly, false, "dump-code also prints imported (module) functions"};
Flag kDumpCodeOffsets     {"dump-code-offsets",    FlagTier::Stable,   CacheImpact::RuntimeOnly, false, "dump-code=asm also prints each function's base address and each instruction's offset and address mod 64"};
// Which linker runs does not change the object, so it keys no cache.
Flag kLinker              {"linker",               FlagTier::Stable,   CacheImpact::RuntimeOnly, "", "the linker --aot runs: an absolute path, or a bare name searched on PATH (default: Windows, MSVC link.exe on PATH, else the Visual Studio install vswhere reports; Linux, the C compiler driver cc)"};
Flag kLinkerArgs          {"linker-args",          FlagTier::Stable,   CacheImpact::RuntimeOnly, "", "extra arguments --aot appends to the link line, whitespace-separated (e.g. -fuse-ld=mold)"};
Flag kAotStaticCxxRuntime {"aot-static-cxx-runtime", FlagTier::Stable, CacheImpact::RuntimeOnly, true, "Linux --aot: link libstdc++, libgcc and libatomic statically, so the exe needs only glibc where it runs"};
Flag kAotTrackAllocs      {"aot-track-allocs",     FlagTier::Stable,   CacheImpact::RuntimeOnly, false, "--aot / --aot-shared: link the allocation tracker into the image, so track-allocs, fill-freed and the leak report work in it"};
Flag kDumpFuncIds         {"dump-func-ids",        FlagTier::Debug,    CacheImpact::RuntimeOnly, false, "print the program's dispatch ids after the link barrier's renumbering, one line each: id, module, mangled name, and whether the program has a body for it (stderr)"};
Flag kAotDebug            {"aot-debug",            FlagTier::Stable,   CacheImpact::RuntimeOnly, false, "--aot / --aot-shared (Windows): write a PDB beside the image that names its functions, for a profiler or debugger; the code is the same"};
Flag kDumpPhase           {"dump-phase",          FlagTier::Stable,   CacheImpact::RuntimeOnly, -1, "dump-code with the script's pipeline replaced by pass-ladder phase 0..8 (-1 = the run's own pipeline)"};
// Default OFF, like clang's -mbranches-within-32B-boundaries and MSVC's /QIntel-jcc-erratum: the
// erratum is fixed in hardware from Ice Lake on, and the pads relocate on any branch-size change.
// =1 for Skylake..Comet Lake targets.
Flag kJccErratum          {"jcc-erratum",            FlagTier::Internal, CacheImpact::ModuleOutput, false, "pad a Jcc/JMP that crosses or ends on a 32B boundary out to the boundary (Intel JCC erratum)"};
// Re-emits the function with the real encoder each round -- all-short, demote int8 misfits, to a
// fixpoint -- so the converged layout equals the emitted bytes.
//
// Default ON; =0 makes every Jcc rel32.
Flag kJccRelax            {"jcc-relax",              FlagTier::Internal, CacheImpact::ModuleOutput, true,  "iterated branch relaxation: decide rel8/rel32 per Jcc"};
Flag kJmpRelax            {"jmp-relax",              FlagTier::Internal, CacheImpact::ModuleOutput, true,  "branch relaxation also shortens an unconditional block jmp to rel8 when in range"};
Flag kNoMovXor            {"no-mov-xor",             FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable mov->xor zeroing rewrite"};
Flag kNoDecInc            {"no-dec-inc",             FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable add/sub 1 -> inc/dec rewrite"};
Flag kNoVexScalar3op      {"no-vex-scalar-3op",      FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable MOVAPD+<op>SD_RM_MEM -> V<op>SD_RM_MEM rewrite"};
Flag kSparseIfg            {"sparse-ifg",             FlagTier::Internal, CacheImpact::ModuleOutput, true,  "sparse interference graph (default on)"};
Flag kRegionalNoInterferes {"regional-no-interferes", FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable regional InterferenceQuery"};
Flag kRegionalNoConsumer   {"regional-no-consumer",   FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable the regional-liveness consumer"};
Flag kRegionalFlatBuild    {"regional-flat-build",    FlagTier::Internal, CacheImpact::ModuleOutput, false, "flat (non-regional) liveness build"};
Flag kRegionalAlloc        {"regional-alloc",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "regional register allocation (default on)"};
Flag kAliasNoprove         {"alias-noprove",          FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable alias proving"};
Flag kKeepInvariantTransit {"keep-invariant-transit", FlagTier::Internal, CacheImpact::ModuleOutput, false, "keep invariant transit blocks"};
// Callee-saved sub-budget spill-victim metric: prefer evicting across-call
// values used ONLY in cold (non-latch-dominating) loop blocks over hot
// every-iteration invariants. Default OFF -- the wrong lever for minidfa2 (only
// 2/15 spills sub-budget); kept as an A/B.
Flag kColdVictim {"cold-victim", FlagTier::Internal, CacheImpact::ModuleOutput, false, "prefer cold-block-only across-call spill victims (sub-budget)"};
Flag kSpillCrossingFit {"spill-crossing-fit", FlagTier::Internal, CacheImpact::ModuleOutput, true, "spill until resident GPRs fit the registers their crossed clobbers leave them"};
// The reload is placed for the edge that actually needs it, so a consumer outside the loop stops
// charging the loop for it.
//
// Default ON: forcing it onto the back edge puts TWO redundant `movsxd rN, dword [rsp+32]` in
// matmul_tiled_unroll4's inner loop; removing them is matmul_tiled_unroll4 -5.28% (CoV 0.13/0.07)
// with NO regression on any of the other 52 kernels. =0 restores the forced back-edge reload.
Flag kForceReloadFreqAware {"force-reload-freq-aware", FlagTier::Internal, CacheImpact::ModuleOutput, true, "connect: don't force a reload onto a loop's back edge when the value is resident there and the consumer is outside the loop"};
Flag kBeladySeats          {"belady-seats",           FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "the spill sweep counts resident copies of one value as the one register the colourer seats them in, and evicts a value only where that frees a seat"};
Flag kBeladyRematVictim   {"belady-remat-victim",    FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "the spill sweep evicts a rematerializable value (recomputed at its uses, no store) before one it would store and reload"};
Flag kJoinInitUsual        {"join-init-usual",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "a join's entry set also keeps values only some predecessors hold (nearest next use, up to k), reloaded on the edges that dropped them"};
Flag kJoinUsualHeldByHot   {"join-usual-held-by-hot", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "join-init-usual keeps a value only where the in-edges holding it run more often than those dropping it, which pay its reload"};
Flag kHeaderEntryResidentUsual {"header-entry-resident-usual", FlagTier::Internal, CacheImpact::ModuleOutput, true, "connect: a loop entry edge that holds a value is not forced to reload it because another entry edge must"};
Flag kSpillPreferReadonly {"spill-prefer-readonly", FlagTier::Internal, CacheImpact::ModuleOutput, false, "rank across-call spill victims by whether the loop WRITES the value: evict read-only ones first, ahead of coldness and farthest-next-use"};
Flag kMemPinMax {"mem-pin-max", FlagTier::Internal, CacheImpact::ModuleOutput, -1, "cap how many accumulator classes mem-pin-vars keeps memory-only per function (-1 = no cap). Each pinned class beyond what pressure requires costs a memory read-modify-write in the hot loop"};
// LSR's address rewrite RETARGETS whatever form IRGen and the address-mode
// folder left behind, so every result is hostage to that shape -- matmul's
// read-modify-write keeps a materialized `lea/shl/add` because the folder
// refuses a base with two uses (`skip MOVSD_RM : base v174 has 2 uses (need
// 1)`), while its unrolled siblings fold. This selects the LLVM/GCC model
// instead: re-derive each use's address from its SCEV, generate candidate
// formulae (BaseOffset + sum(BaseRegs) + Scale*ScaledReg), price them against
// the registers already in play -- a register already there is FREE, LLVM's
// `if (Regs.insert(Reg).second)` -- and expand the winner. Sharing becomes a
// cost input rather than a veto, and no use count is consulted.
// The dominating reload runs on every path here, so the value is still in a register and the second
// read of the same slot is redundant.
//
// Suppresses the once-per-nest-level reload of the same slot (matmul_tiled_unroll4: 6x v17, 5x v18,
// 4x v16) at the cost of a longer live range.
Flag kSpillResidency {"spill-residency", FlagTier::Internal, CacheImpact::ModuleOutput, false, "connect: skip a per-edge reload when the vreg was already reloaded into a block that DOMINATES this pred"};
// The block is ConstProp/CopyProp/CSE/StrengthReduce/DCE/LICM. Same pass classes either way -- this
// is a placement A/B, not a rewrite.
//
// Deleting the pre-SSA block WITHOUT this is catastrophic (nested_rt +9271%), because the existing
// SSA-region re-invocations are conditional on unroll/LSR having fired.
Flag kMidlevelSsa {"midlevel-ssa", FlagTier::Internal, CacheImpact::ModuleOutput, false, "run the mid-level scalar block on strict-SSA IR inside SsaPipeline, instead of before SSA construction"};
// Default OFF: on matmul it folds tiled_unroll4's group 0 (hot body 22 -> 19 instr per 4
// elements, beating clang's 21) but is wall-clock NEUTRAL (tiled_unroll4 -0.06%, tiled +0.68%,
// both inside CoV). The inner body is not front-end bound.
Flag kLsrFormula {"lsr-formula", FlagTier::Internal, CacheImpact::ModuleOutput, true, "LSR: re-derive addresses from SCEV and choose by cost, instead of retargeting the existing address shape"};
Flag kLsrPointerIv {"lsr-pointer-iv", FlagTier::Internal, CacheImpact::ModuleOutput, true, "LSR formula path: also offer each address as a pointer induction variable addressed [ptr + disp]"};
Flag kLsrExitReplace {"lsr-exit-replace", FlagTier::Internal, CacheImpact::ModuleOutput, true, "LSR formula path: rewrite a loop's exit test onto another of its recurrences and delete the counter"};
// The slot LLVM runs MachineCSE in. Those rewrites leave REDUNDANT computations DCE cannot touch --
// LSR expands one address term once per loop in a nest.
//
// Default ON. =0 to isolate a suspected redundancy-elimination bug.
Flag kPostLsrCse {"post-lsr-cse", FlagTier::Internal, CacheImpact::ModuleOutput, true, "run CSE after the LSR/unroll/OSR rewrites"};
// A PREFIX cap, so it also suppresses every later rewrite -- which can break a parallel-copy bundle
// that is only correct applied whole. Use copyprop-skip to blame ONE rewrite.
Flag kCopyPropLimit {"copyprop-limit", FlagTier::Internal, CacheImpact::ModuleOutput, -1, "stop copy propagation after this many rewrites in the cfg-debug-fn function (-1 = unlimited)"};
// This is the handle that ISOLATES one rewrite: a prefix cap changes everything after the cut too, so
// a failure under it can be a partial-bundle artefact rather than the rewrite it names.
Flag kCopyPropSkip {"copyprop-skip", FlagTier::Internal, CacheImpact::ModuleOutput, -1, "skip rewrite number N in the cfg-debug-fn function and perform all the others (-1 = skip none)"};
Flag kRematHoistAcrossCalls {"remat-hoist-across-calls", FlagTier::Internal, CacheImpact::ModuleOutput, true, "the remat-chain hoist also takes a loop with calls, while the values live across its worst call and the hoists fit the callee-saved registers; =0 hoists out of call-free loops only"};
Flag kCopyPropLiveInBlock {"copyprop-live-in-block", FlagTier::Internal, CacheImpact::ModuleOutput, true, "copy propagation rewrites a use whose source is defined earlier in the use's block when that source is still live at the use, so no live range grows; =0 declines every such use"};
Flag kCopyPropLiveSource {"copyprop-live-source", FlagTier::Internal, CacheImpact::ModuleOutput, true, "copy propagation rewrites a use past a call when the copy's source is already live there, and rewrites call arguments. Default ON; =0 declines every use past a call and leaves call arguments."};
// Belady-MIN ranks victims by raw next-use DISTANCE, which carries no execution
// frequency: a value read twice per innermost iteration can rank as the BETTER
// victim than one read once in a cold block, purely because its next use sits
// further away in instruction steps -- and for a loop-carried value the distance
// WRAPS the back edge and reads as maximal. Both production allocators rank by a
// frequency-weighted reference count instead: LLVM sums
// (isDef+isUse)*blockFreqRelativeToEntryBlock over the interval and spills the
// lowest (CalcSpillWeights.cpp); GCC divides a frequency-weighted
// memory-vs-register cost differential by pressure contribution
// (allocno_spill_priority, ira-color.cc). This selects that model, with
// frequency approximated as 10^loop-depth since we have no BlockFrequencyInfo.
//
// LLVM ranks whole live INTERVALS for spilling, while this evaluates a whole-function weight at a
// single program point; the model may only pay off alongside region splitting (LLVM's
// SpillPlacement + SplitKit), not instead of it.
// Distance breaks exact ties.
//
// Default OFF: it measures MIXED, and badly so -- callpress -1.89% but callpress_norec +21.12%
// (10 rounds), because dropping
// the distance term evicts values about to be used: cp_run_nr's innermost loop goes 69 -> 93 instrs
// and 15 -> 33 stack refs, trading 4 fewer spills for 7 more reloads, all inside the hot loop.
Flag kFreqVictim {"freq-victim", FlagTier::Internal, CacheImpact::ModuleOutput, false, "Belady eviction: rank victims by frequency-weighted reference count (spill the LOWEST), not by farthest next-use"};
// Transit-drop guard: spare an invariant from an inner loop's transit-drop when it
// is hot-used in an ENCLOSING loop (used every outer iteration). Distinguishes
// minidfa2's start_row (used in the outer header) from matmul's deepest bases
// (used deeper, not enclosing) -- narrower than KEEP_INVARIANT_TRANSIT (which
// regresses tiled ~15%). Gated on acrossCallGpr(vr): sparing a NON-across-call
// value in a total-k over-pressure loop over-subscribes the file (a phi-input-
// unmaterialized miscompile), so it spares only ACROSS-CALL invariants (its
// idle-callee-saved mechanism) and calls-free over-pressure kernels are
// untouched. Default ON (wins on minidfa/minidfa2 + some matmul kernels); =0 for A/B.
Flag kSpareEnclHotTransit {"spare-encl-hot-transit", FlagTier::Internal, CacheImpact::ModuleOutput, true, "don't transit-drop invariants hot in an enclosing loop"};
// The read-only counterpart of the slot RMW fuse: without it, once spilled, a
// value's READS can never become memory operands. It is also the prerequisite
// for pricing memory residency the way gcc does.
Flag kSkipSlotLoadFold     {"skip-slot-load-fold",   FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable folding a spill-slot read into its ALU/compare consumer"};
// IRA's (value, region) allocno + border move, minimally: keep a transit-dropped
// value in memory only inside the loop that dropped it so enclosing back edges
// stop re-fetching it. Measured over 52 kernels, 12 rounds, it LOSES:
// matmul_tiled_unroll4 +16.6%, matmul_tiled +7.1%, callpress_norec +1.3%,
// callpress itself unmoved, so it stays OFF.
Flag kBeladyEntryEdgeReload {"belady-entry-edge-reload", FlagTier::Internal, CacheImpact::ModuleOutput, true, "keep a loop-header phi in a register when its loop-entry operand is in memory, reloading the operand on the entry edge, instead of putting the phi in memory"};
Flag kBeladyFullSweep      {"belady-full-sweep",      FlagTier::Debug,  CacheImpact::ModuleOutput, false, "run the spiller's full sweep on a low-pressure function too, where the fast path would skip it"};
Flag kRegionRestore {"region-restore", FlagTier::Internal, CacheImpact::ModuleOutput, false, "region-scoped spill residency: a transit-dropped value stays in memory only inside the loop that dropped it and is restored to a register at that loop's exit. Default OFF."};
// That AND makes the spare unreachable in a calls-free function, which is where it is most needed: on
// matmul_tiled_unroll4, 52 of 64 transit drops are used in an ENCLOSING loop (enclHot=1) with
// acrossCall=0, so each drop forces a restore on every enclosing back edge -- the inverse of the
// transit-drop's own rationale.
//
// Narrower than keep-invariant-transit, which spares ALL invariants.
Flag kSpareEnclHotAny {"spare-encl-hot-any", FlagTier::Internal, CacheImpact::ModuleOutput, false, "spare-encl-hot-transit without its across-call requirement"};
// Open transit-drop when the callee-saved sub-budget peak in the loop exceeds
// calleeBudget, not only when total GPR pressure exceeds k_gpr_. Lets a
// live-through-but-unused invariant (e.g. a pointer used only on a loop-exit block)
// drop out of Wentry[header] instead of forcing a dead connect job-B back-edge
// reload. Default ON.
Flag kWidenTransitCallee {"widen-transit-callee", FlagTier::Internal, CacheImpact::ModuleOutput, true, "open transit-drop on callee sub-budget peak, not just total-k. Default ON"};
// Cause-side fix for Belady overshoot: when transitDropOK, the all-or-nothing path drops ALL
// transit in the header, so matmul_tiled_unroll4, which needs to shed ~9 registers of pressure,
// sheds ~15 and lands 6 UNDER budget with 6 GPRs idle while the nest reloads. With this flag,
// drop only excess = max(0, peakG - k_gpr_) transit GPRs; the rest stay in Wentry for trimToK.
// `transit-drop-freq` ranks the victims.
// Default ON; =0 restores the all-drop behaviour.
Flag kQuantizedTransitDrop {"quantized-transit-drop", FlagTier::Internal, CacheImpact::ModuleOutput, true, "when over budget, transit-drop only (peakG-k) GPRs rather than every transit"};
// Distance breaks exact ties. A reload costs the frequency of the block that reloads, so a value used
// once in a cold tail is a cheaper victim than one used on a hot enclosing back edge however far away
// it is.
//
// Requires quantized-transit-drop. Default ON: matmul_tiled_unroll4 -13.3%, matmul_tiled
// -5.0%, no regressions across the bench.
Flag kTransitDropFreq {"transit-drop-freq", FlagTier::Internal, CacheImpact::ModuleOutput, true, "quantized transit-drop: rank victims by LOWEST frequency-weighted reference count, not by farthest next-use"};
Flag kTransitDropRestoreCost {"transit-drop-restore-cost", FlagTier::Internal, CacheImpact::ModuleOutput, true, "quantized transit-drop: rank victims first by the frequency of the restore the drop forces"};
Flag kTransitDropStoreCost {"transit-drop-store-cost", FlagTier::Internal, CacheImpact::ModuleOutput, true, "quantized transit-drop: add the frequency of the store after the victim's def to its cost"};
Flag kSpillStoreAtDrop {"spill-store-at-drop", FlagTier::Internal, CacheImpact::ModuleOutput, true, "Belady: write a spilled value's slot where it leaves its register (an eviction, or an edge into a block that does not hold it) instead of after its def, when that runs less often and every reload still reads a current slot"};
Flag kPhiSpillEagerInput {"phi-spill-eager-input", FlagTier::Internal, CacheImpact::ModuleOutput, false, "Belady: put a loop phi in memory whenever its back-edge input is spilled anywhere, not only when that input is out of a register at the latch"};
Flag kTransitPressureResident {"transit-pressure-resident", FlagTier::Internal, CacheImpact::ModuleOutput, true, "transit-drop: a value no entering edge holds in a register neither counts toward a loop's GPR peak nor is a drop candidate. Default ON"};
Flag kAsmPartialPinsNotCallee {"asm-partial-pins-not-callee", FlagTier::Internal, CacheImpact::ModuleOutput, true, "a value live across an #asm block that leaves a caller-saved GPR free is not confined to callee-saved seats (the per-block seat check still applies). Default ON"};
Flag kSpillDropDeadHeaderResidency {"spill-drop-dead-header-residency", FlagTier::Internal, CacheImpact::ModuleOutput, true, "Belady: drop a loop-header resident value that the body evicts before its first use on every path, so no edge restores it. Default ON"};
Flag kDeadHeaderResidencyRematExit {"dead-header-residency-remat-exit", FlagTier::Internal, CacheImpact::ModuleOutput, true, "Belady: dead header residency of a recomputable value is dropped even when a path leaves the loop with it resident; connect recomputes it on the exit edge"};
Flag kSpillHoistFreeConstants {"spill-hoist-free-constants", FlagTier::Internal, CacheImpact::ModuleOutput, true, "Belady: move an in-loop constant (one def, never spilled) to the preheader while the loop's post-spill peak leaves a free register. Default ON"};
Flag kSpillReloadsOnEdge {"spill-reloads-on-edge", FlagTier::Internal, CacheImpact::ModuleOutput, true, "Belady connect: a reload/remat on an edge out of a multi-successor block goes ON that edge (successor's head, or a split block) instead of the predecessor's tail, where it runs on every out-edge. Default ON"};
// At the loop header, drop a value used ONLY in cold (non-latch-dominating) in-body
// blocks -- like transit-drop but relaxing its `!usedHere` guard to
// `usedOnlyInColdBlocks`. Keeping such a value resident forces a dead connect job-B
// back-edge reload while the cold consumer reloads fresh; dropping it =
// reload-at-(cold-)use.
Flag kColdUseDrop {"cold-use-drop", FlagTier::Internal, CacheImpact::ModuleOutput, true, "header-drop a value used only on cold in-body blocks. Default ON"};
Flag kPermuteCaptures      {"permute-captures",       FlagTier::Internal, CacheImpact::ModuleOutput, -1,    "closure-capture permutation seed (-1 = off)"};
Flag kReconInject          {"recon-inject",           FlagTier::Internal, CacheImpact::ModuleOutput, "",    "inject a reconstruction fault for spill-path testing (swap/phi)"};
Flag kNoUnroll             {"no-unroll",              FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable loop unrolling"};
Flag kUnrollOnly           {"unroll-only",            FlagTier::Debug,    CacheImpact::ModuleOutput, "",    "unroll only in functions whose name contains this text (bisection); empty = all"};
Flag kNoIfConvert          {"no-if-convert",          FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable SSA if-conversion (cond ? a : b diamond -> CMOV). No predictability gate yet, so it also flattens predictable branches"};
Flag kNoFpLoadFold         {"no-fp-load-fold",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable FP load folding"};
Flag kNoFuse               {"no-fuse",                FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable super-instruction fusion"};
Flag kNoLoopTailDup        {"no-loop-tail-dup",       FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable loop tail duplication"};
Flag kNoTailMerge          {"no-tail-merge",          FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable machine-level identical-block tail merging"};
// "Entering a deeper loop" means a header, or a preheader whose sole successor is one. Keeps a loop
// guard off 50/50 so layout can keep the loop contiguous with it. Default ON.
Flag kBpLoopEntry          {"bp-loop-entry",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "BFI loop-entry heuristic: a 2-way branch with exactly one edge entering a deeper loop biases toward entering it"};
Flag kBpLoopGuardCold      {"bp-loop-guard-cold",     FlagTier::Internal, CacheImpact::ModuleOutput, false, "BFI: inside an outer loop, a guard of an inner loop that does not run on every outer iteration predicts the inner loop NOT entered (gcc's PRED_LOOP_GUARD); other loop-entry branches keep bp-loop-entry"};
Flag kBpTypeExtreme        {"bp-type-extreme",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "BFI type-extreme heuristic: a signed compare against a constant within 64 of its type's edge predicts the edge side cold"};
// Default ON; off = full-region clone.
Flag kLoopLeanGuard        {"loop-lean-guard",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "loop rotation: for a pure && condition, peel only the counted head into the guard and leave the data-dependent members in the loop"};
Flag kLoopRotateOrShape    {"loop-rotate-or-shape",   FlagTier::Internal, CacheImpact::ModuleOutput, true,  "loop rotation: also rotate a multi-block condition that is not a pure && chain, duplicating the whole region into the guard. Default ON; =0 rotates only && chains"};
Flag kBbLoopTop            {"bb-loop-top",            FlagTier::Internal, CacheImpact::ModuleOutput, true,  "block-layout: run findBestLoopTop, which may pick a loop-block predecessor of the header as the chain top when that removes taken branches. Default ON; off = the header is always the loop top"};
Flag kNoCfgSimplify        {"no-cfg-simplify",        FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable the machine-level CFGSimplify fixpoint (mergeBlockIntoPredecessor + tail-merge + empty-fold to convergence)"};
// Phi-maintaining structural simplification run pre-phi_destruct: merge-into-pred,
// fold-branch-to-common-dest and remove-unreachable, iterated to a fixpoint.
//
// Default ON; =0 disables.
Flag kCfgSimplifySsa       {"cfg-simplify-ssa",       FlagTier::Internal, CacheImpact::ModuleOutput, true,  "enable the SSA-level CFGSimplify pass, simplifyCfgSSA"};
// Value-preserving; makes the completion edge carry a known value the downstream compare can fold per
// edge. Default OFF.
Flag kMultiexitExitvals    {"multiexit-exitvals",     FlagTier::Internal, CacheImpact::ModuleOutput, false, "on a multi-exit counted loop's counted exit edge, rewrite the merge phi's incoming value from the loop-carried IV to its closed form"};
// Default ON; =0 keeps them. removeUnreachable cleans them later either way, so codegen is identical
// -- this only keeps them out of the SSA pipeline and regalloc.
Flag kReapInlineDead       {"reap-inline-dead",       FlagTier::Internal, CacheImpact::ModuleOutput, true,  "reap unreachable inline.dead landing pads at IRGen finalize"};
Flag kNoDirectCall         {"no-direct-call",         FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable emit-time direct calls"};
Flag kNoInline             {"no-inline",              FlagTier::Internal, CacheImpact::ModuleOutput, false, "disable auto-inlining"};
// Admitted only for a body with TWO OR MORE self-calls. One self-call is
// Ssa::TailRecursion's shape, and TRE beats peeling outright (O(1) frames for
// any n); inlining it also DESTROYS the TRE, because the surviving self-call
// lands behind the inlined `if`'s merge and the accumulator pattern stops
// matching -- measured tre_fact +49.2%, tre_horner +62.6%. Two or more is a
// genuine tree TRE declines, where the payoff is the shared-subtree CSE:
// tre_fp -41.3%, tre_sub -13.7%, fib_rec -11.4%, no corpus regression.
// The depth knob is a backstop; gcc's real policy is a SIZE budget.
Flag kInlineRecursiveDepth {"inline-recursive-depth", FlagTier::Internal, CacheImpact::ModuleOutput, 2,     "nested expansions of a self-recursive body allowed before emitting the ordinary call"};
// Copies-emitted x body-statements, gcc's arrangement: size binds, depth is only
// the backstop. It is what separates a LINEAR self-call chain from a TREE, which
// a depth constant cannot do -- at depth 6, tre_escape (1 self-call) is -35% and
// past gcc while fib_rec / tre_fp / tre_sub (2 self-calls) are +166% / +90% / +62%.
// 0 disables the size test and leaves the depth constant in sole charge.
//
// 64 rather than 128: s128 measured better on tre_escape (-60.0% against
// -54.8%) and was NOT taken, because it doubles the code growth for five more
// points at a higher CoV (4.66 vs 2.65), and code growth carries I-cache costs
// a 52-kernel bench cannot price.
Flag kInlineRecursiveSize  {"inline-recursive-size",  FlagTier::Internal, CacheImpact::ModuleOutput, 64,    "size budget for self-recursive inline expansion, as copies x body statements; 0 uses inline-recursive-depth alone"};
Flag kInlineRecursive      {"inline-recursive",       FlagTier::Internal, CacheImpact::ModuleOutput, true,  "auto-inline a self-recursive body that calls only itself, twice or more. Default ON"};
Flag kInlineSingleCall     {"inline-single-call",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "auto-inline a small wrapper whose only call is to an already-inline callee. Default ON"};
// Measured on `bench/cpp_std/run_tu.{phorm,cpp}`, which runs the SAME workload through phorm
// and through g++/clang: its `traverse_checked` row (a bounds-checked `at(arr,i)` over 4096
// elements) against its unchecked `traverse` row, medians of 7 at iters=200, identical CHECKSUM
// on every engine:
//
//   phorm, all three OFF   138.7 -> 1230.6 us   8.87x   <- a CALL per element
//   + inline-hot-callsite  138.7 ->  340.1 us   2.45x
//   + noreturn-edges       142.6 ->  242.6 us   1.70x
//   + loop-unswitch        144.6 ->  186.5 us   1.29x
//   gcc 16.1               189.4 ->  186.9 us   0.99x
//   clang 22.1             139.5 ->  139.5 us   1.00x
//
// The 8.87x is ONE fact -- gcc and clang inline the checked `at`, and without these phorm
// outlines it, paying a real call per element -- and these three close it to gcc's own figure.
Flag kInlineHotCallsite    {"inline-hot-callsite",    FlagTier::Internal, CacheImpact::ModuleOutput, true,  "expand a small single-call wrapper at callsites INSIDE A LOOP only, keeping its out-of-line body for the rest. Default ON"};
// The hot-callsite rule's SURVIVING-BOUNDARY count: 0 admitted as well as 1, rather than 1 alone.
// A body whose every call is itself inline lowers to no call boundary at all, yet `hasCall` is
// syntactic so `baseInlinable` rejects it, and an exact `== 1` would reject it again for having
// too FEW boundaries, leaving it out of line everywhere. ring_array's unchecked `[]` is exactly
// that shape (`begin` + `len`, both inline).
//
// Admission is restricted to a BRANCH-FREE body, and that restriction is what makes the default
// ON rather than a wash. Unrestricted, this trades ring_array.traverse 2.66x better against
// small_array.traverse 3.08x worse -- `small_array`'s `[]` forwards to `data(sa)`, an `if` over
// the inline/spilled arms, pure and with a loop-INVARIANT argument. Left out of line, Pre::LICM
// hoists that call into the preheader. Expanding it plants the branch in the loop and destroys
// the hoist, and nothing downstream recovers it -- Ssa::LoopUnswitch declines the guard because
// its operand's def (`sete`) is in-loop, while LICM leaves the chain behind because its remat
// gate declines the cheap `lea` roots and the prune cascade takes the invariant load and `and`
// with them.
//
// So the discriminator is CONTROL FLOW, not a count or a size proxy: the admission buys one less
// call per iteration, and a conditional spends that back twice over. Branch-free, both rows win.
Flag kInlineHotCallsiteZero {"inline-hot-callsite-zero", FlagTier::Internal, CacheImpact::ModuleOutput, true, "let the hot-callsite rule admit a BRANCH-FREE body with ZERO surviving call boundaries, not only one. Default ON"};
// A hot callsite runs the body per iteration, so what matters there is size, not shape --
// gcc's position (`stmt_cost` estimates instructions; there is no loop gate at all). The
// global path keeps both its 5-statement cap and its refusal of loops, because it expands at
// EVERY callsite including cold ones.
// Eligibility bound, not a policy cap: whether an eligible body is WORTH expanding is priced
// per callsite by the flag below. It exists only to keep a body nobody would ever expand out
// of the pricing path.
Flag kInlineHotStmtCeiling {"inline-hot-stmt-ceiling", FlagTier::Internal, CacheImpact::ModuleOutput, 40, "largest body the hot-callsite price will even consider"};
// clang's -O2 inline-threshold (InlineCost.cpp), in its units (InlineCostUnits,
// TypeChecker::estimateInlineCost).
Flag kInlineThreshold {"inline-threshold", FlagTier::Internal, CacheImpact::ModuleOutput, 225, "cost (LLVM inline-cost units) below which a callsite inside a loop expands"};
// clang at -O2 prices every site alike; OFF keeps the depth-0 refusal (a callsite outside any
// loop expands only at cost <= 0).
Flag kInlineStraightLine {"inline-straight-line", FlagTier::Internal, CacheImpact::ModuleOutput, false, "price a callsite outside any loop against inline-threshold too, as one inside a loop"};
// 10, not gcc's 15 (Marc, 2026-12-10; missed_optimization_review.md 3.21): it takes the small
// accessors a call outside a loop was left to (string's len, set_len, destructor: 30-45 units),
// string.lifecycle -16.6% and string.build -7.7%, for +5% on server_demo's cold compile; 15
// adds little more for a larger compile cost.
Flag kInlineAutoMaxInsns {"inline-auto-max-insns", FlagTier::Internal, CacheImpact::ModuleOutput, 10, "expand a callsite outside any loop whose price is under this many instructions (gcc's max-inline-insns-auto, 15 at -O2); 0 = only a price of zero or less"};
Flag kInlineTransportReachable {"inline-transport-reachable", FlagTier::Internal, CacheImpact::ModuleOutput, true, "an exported hot-only body whose only obstacle is a private callee travels, the callee declared to importers (rustc's reachability)"};
Flag kInlineHintPercent {"inline-hint-percent", FlagTier::Internal, CacheImpact::ModuleOutput, 200, "scale (percent) of the outside-loop limit for a fast-path callee, squared when the site also passes a constant (gcc's inline-heuristics-hint-percent); 100 = no hint"};
// auto_inline_improvements.md 17: a body priced as a site outside any loop emits it, its own calls
// outside its loops decided by that rule. OFF prices it as a loop site emits it everywhere.
// LLVM's shouldStop: a body's price walk stops once it passes the most any site could admit, so
// a body far over every threshold is not priced to the last statement (powf_cr: 33 ms).
Flag kInlineCostEarlyStop {"inline-cost-early-stop", FlagTier::Internal, CacheImpact::ModuleOutput, true, "stop a body's inline price walk once it passes the most any call site could admit (LLVM's shouldStop); 0 = price every body in full"};
Flag kInlineCostSweep {"inline-cost-sweep", FlagTier::Internal, CacheImpact::RuntimeOnly, true, "drop the inline price walk's known entries of locals nothing can reach (prices identical; 0 = keep them, the walk quadratic in its inlined calls)"};
Flag kInlineCostTimings {"inline-cost-timings", FlagTier::Debug, CacheImpact::RuntimeOnly, false, "print each priced body's inline estimate walks: time and statements walked, loop and outside-loop"};
Flag kInlineOutsideLoopPrice {"inline-outside-loop-price", FlagTier::Internal, CacheImpact::ModuleOutput, true, "price a callsite outside any loop with the body as such a site emits it (its own calls decided by the same rule); 0 = the loop site's price everywhere"};
Flag kLibcallSimplify {"libcall-simplify", FlagTier::Internal, CacheImpact::ModuleOutput, true, "fold strlen of a string literal to its length, and a memcpy of a constant size to an inline copy. Default ON"};
Flag kInlineDrops {"inline-drops", FlagTier::Internal, CacheImpact::ModuleOutput, true, "expand an inline-eligible destructor's body at each DROP site instead of calling it. Default ON"};
Flag kInlineLifecycle {"inline-lifecycle", FlagTier::Internal, CacheImpact::ModuleOutput, true, "auto-inline constructors, and bodies that declare a local needing construction, on the same price as any other call. Default ON"};
Flag kInlineLifecycleFn {"inline-lifecycle-fn", FlagTier::Internal, CacheImpact::ModuleOutput, "", "apply inline-lifecycle only to this comma list of exact function names; bisects a miscompile to one callee"};
// The arm that admits a LARGE body: a callable with one call site leaves no out-of-line body
// behind, so expanding it shrinks the program whatever its size. Separately switchable because
// it is the only arm whose admission ignores size, so it is the one to A/B when a widened
// inline surfaces something downstream.
Flag kInlineCalledOnce {"inline-called-once", FlagTier::Internal, CacheImpact::ModuleOutput, true, "let a single-call-site body expand on the net-size shrink regardless of its statement count"};
// Bisection pair for the price, the same shape fsm-thread-fn / fsm-thread-max have and for
// the same reason: a miscompile that appears when a body starts expanding has to be pinned
// to ONE callsite before it can be read. Per-CALLER rather than global, so the count is
// deterministic under parallel compile (IRGen walks one function's callsites in order).
Flag kInlineHotFn {"inline-hot-fn", FlagTier::Internal, CacheImpact::ModuleOutput, "", "restrict hot-callsite expansion to callers whose name contains this substring"};
Flag kInlineHotMax {"inline-hot-max", FlagTier::Internal, CacheImpact::ModuleOutput, -1, "expand at most N hot callsites per caller (-1 = no limit); bisects a miscompile to one expansion"};
// Unswitch's dead-predecessor phi fixup. A knob so the fix can be A/B'd against its own
// absence on one binary -- the only way to attribute a verifier finding to it rather than
// to whatever the run happened to compile first.
Flag kUnswitchSkipLoopSelect {"unswitch-skip-loop-select", FlagTier::Internal, CacheImpact::ModuleOutput, true, "loop unswitch: in a loop containing loops, unswitch only where the skipped iteration does no work (gcc's guard-hoist condition)"};
Flag kUnswitchSkipDecided {"unswitch-skip-decided", FlagTier::Internal, CacheImpact::ModuleOutput, true, "loop unswitch: decline a bounds-check candidate whose synthesized predicate a dominating branch already decided. Default ON"};
Flag kUnswitchParamGuards {"unswitch-param-guards", FlagTier::Internal, CacheImpact::ModuleOutput, true, "loop unswitch: accept a guard on a function parameter (no def yet) as loop-invariant. Default ON"};
Flag kUnswitchFoldSameGuards {"unswitch-fold-same-guards", FlagTier::Internal, CacheImpact::ModuleOutput, true, "loop unswitch: fold every guard in each loop copy that tests the same condition as the unswitched one, not only that one. Default ON"};
Flag kCollapsePhiThroughCopies {"collapse-phi-through-copies", FlagTier::Internal, CacheImpact::ModuleOutput, true, "trivial-phi collapse: rename uses to the ORIGIN of the phi's single value, following register copies, not to the copy itself. Default ON"};
Flag kPostLoadCse {"post-load-cse", FlagTier::Internal, CacheImpact::ModuleOutput, true, "run expression CSE right after load-CSE merges anything, so pure operations over a merged load become one value. Default ON"};
Flag kUnswitchDeadPredFix {"unswitch-deadpred-fix", FlagTier::Internal, CacheImpact::ModuleOutput, true, "re-fix phis in live blocks that lose a predecessor when unswitch folds a guard. Default ON"};
// Truncating the block at the noreturn CALL must leave it a TERMINATOR: BlockLayout bails on
// the whole FUNCTION at the first terminator-less block, losing the loop chain and fall-through
// layout. `CFG::build` appends `Instr::ret()` after the truncation -- RETURN not a self-JMP,
// which LoopAnalysis would read as a nested loop. The flag HELPS, 340.1 -> 242.6 above.
Flag kNoReturnEdges        {"noreturn-edges",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "a call that cannot return ends its block: drop the dead instructions after it and its CFG successors. Default ON"};
Flag kLoopUnswitch         {"loop-unswitch",          FlagTier::Internal, CacheImpact::ModuleOutput, true,  "clone a loop whose body holds a loop-invariant conditional guard and fold that guard in each copy, so the test runs once before the loop instead of every iteration. Default ON"};
// Rides on loop-unswitch because it IS an unswitch: the difference is only that the
// predicate is synthesized (`n <= len`) rather than found in the loop, and that the
// unproven copy keeps its check. Separate flag so the two can be A/B'd apart --
// loop-unswitch alone unguards the length load, and this then removes the check it
// enabled, so attributing a measurement to one of them needs both switches.
// Measured 186.5 -> 156.8 us on run_tu's checked row, i.e. 1.29x -> 0.98x: the check becomes
// FREE, matching gcc's 0.99x and clang's 1.00x. It is the only one of the four that DELETES a
// safety check rather than relocating work.
//
// What makes deleting it sound: the loop is versioned on `n <= len`, which is invariant, and
// `i < n <= len` holds for every value the IV takes -- so the check is redundant in that copy
// and nowhere else. The other copy KEEPS its check, which is what preserves the exact failing
// index in the diagnostic. The recognizer is narrow by construction (IV init 0, step +1, `<`
// continue test, the check compares the IV phi ITSELF not a derived `i+k`, unsigned
// throughout, both hoisted operands must already dominate) and every one of those is a
// soundness requirement rather than caution -- see rangeCheckGuard for which failure each
// prevents.
Flag kBoundsCheckElim      {"bounds-check-elim",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "version a loop on `bound <= length` so the copy that runs needs no per-element bounds check, leaving the check only on the copy that can still fail. Default ON"};
// Without it a loop moved into a helper charges nothing and the actor stops being preemptable:
// measured 4716 preemptions inline against ZERO one call away for identical work, i.e. the mechanism
// is defeated by ordinary code structure.
//
// Ssa::ReductionCost INSERTS a check at each loop head of an actor-reachable function (reaching the
// builtin via AnalysisManager::getCallableRegistry). IRGen still emits only in actor bodies, so
// nothing is added to code no actor reaches and a harness driving the pipeline directly is untouched.
//
// Default ON. =0 restores the actor-bodies-only behaviour.
Flag kActorCalleeChecks    {"actor-callee-checks",    FlagTier::Internal, CacheImpact::ModuleOutput, true,  "charge reductions in loops of functions an actor CALLS, not only in actor bodies"};
Flag kActorCycleChecks     {"actor-cycle-checks",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "charge reductions at the entry of actor-reachable functions on a call cycle, indirect calls included"};
Flag kActorModuleCharging  {"actor-module-charging",  FlagTier::Internal, CacheImpact::ModuleOutput, true,  "actor code is charged for preemption -- its own loops and calls, and charging versions of imported module functions built on demand; off, no actor code is ever preempted"};
// The check is a real call into the runtime, and in a cheap loop it is most of the body's actual
// cost -- charging it 0 makes light quanta run LONGER than heavy ones.
//
// Applies to the reduction charge ONLY. The unroller keeps charging 0 because its budget is code size
// and shrinking it could stop actor loops unrolling (worth 2.26x). Does NOT trip the call-body
// floor: cost and opacity are separate, and loopBodyCost's hasCall test excludes the check
// explicitly.
//
// 0 charges the check nothing.
Flag kReductionCheckCost   {"reduction-check-cost",   FlagTier::Tuning,   CacheImpact::ModuleOutput, 0,     "what ONE preemption check costs in the actor reduction work model"};
// Off, a preemption check is a CALL every register
// allocator spills around (a YMM and a vzeroupper at each actor loop head); on, it becomes the
// PREEMPT_CHECK op just before allocation, which clobbers only the flags and expands into an
// inline charge of the worker's budget slot with a register-preserving slow path. On by
// default; actor-reduction-budget (35000) is calibrated for it.
Flag kActorInlineCharge    {"actor-inline-charge",    FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "charge an actor's preemption check inline, calling out only to preempt and preserving every register"};// Walks the call graph from each actor entry summing worst-case frame sizes, and reports the path
// when an actor can overflow its fiber stack -- the silent SEGV class you otherwise hit only on the
// deepest input.
//
// This is the STATIC half of the runtime guard in phorm_actor_check_preempt, which catches an overflow
// only when it happens, at a loop head or at the entry of a function on a call cycle.
//
// =0 for compiler bringup, or to bisect an unrelated failure.
Flag kActorStackCheck      {"actor-stack-check",      FlagTier::Internal, CacheImpact::RuntimeOnly,  true,  "compile-time actor stack budget analysis: report when an actor can overflow its fiber stack"};
// Reporting only -- the inference itself always runs. RuntimeOnly because a
// trace changes no output.
Flag kPurityReport         {"purity-report",          FlagTier::Internal, CacheImpact::RuntimeOnly,  false, "print each function's inferred purity and termination, and each call memory SSA sees to a same-module callee whose purity is not inferred yet"};
// A consumer of the purity fact. Block-local: two calls to one
// PURE/CONST callee with the same argument registers and no intervening store
// collapse to one. This is the half that makes recursive self-inlining pay on
// tre_fp -- after inlining, the body holds two calls to f(n-3), and collapsing
// them is what turns the exponential tree linear.
Flag kCsePureCalls         {"cse-pure-calls",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "reuse a repeated pure call's result instead of calling again. Default ON"};
// Needs BOTH purity and termination: gcc and clang agree exactly here -- a pure
// terminating callee with an unused result has its call deleted, while a pure
// callee that might loop keeps the loop, because non-termination is observable.
Flag kDcePureCalls         {"dce-pure-calls",         FlagTier::Internal, CacheImpact::ModuleOutput, false, "delete a pure call whose result is unused. Default OFF"};
// Partial redundancy: the value exists on some paths into a block and not
// others, so it is INSERTED where missing and merged with a phi. Speculation,
// sound only because the callee is CONST and terminating.
Flag kPrePureCalls         {"pre-pure-calls",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "insert a pure call where it is missing to make a partial redundancy full. Default ON"};
// Hoists via the DOMINANCE tier, never the speculative one: that tier is for
// trap-free arithmetic that costs nothing to evaluate, and a call is neither.
Flag kLicmPureCalls        {"licm-pure-calls",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "hoist a loop-invariant pure call out of the loop. Default ON"};
Flag kLicmFpLoads          {"licm-fp-loads",          FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "hoist a loop-invariant scalar float / double load out of the loop, as a GPR one is"};
// The exception to the line above, and it is a COST judgement rather than a safety
// one. A callee already proven PURE (or CONSTANT) and alwaysTerminates is safe to
// SPECULATE: no side effects, no trap, and it finishes. Refusing it saves ONE call
// on a loop that runs zero times; it costs N calls on every loop whose invariant
// call sits after a branch, which is the shape a BOUNDS CHECK creates.
//
// OFF because it measures INERT (small_array.traverse_checked 6.80x -> 7.48x with it
// on, checksums identical): it removes the `not safe to hoist` decline, and the call
// STILL does not hoist, because `data`'s argument arrives through
// `lea v111 ; mov v112, v111` and `isSafeToHoist` hard-excludes MOV_RR/COPY (hoisting
// them has miscompiled the JIT). LICM's closure then drops the pure call for depending
// on a non-hoisted root. The unchecked `[]` has no copy in that chain and its root is
// PROMOTEd instead. So the binding constraint here is the COPY exclusion, not
// dominance. Kept, OFF, because it separates the two tiers cleanly and whatever fixes
// the operand chain will need it.
Flag kLicmSpeculatePureCalls {"licm-speculate-pure-calls", FlagTier::Internal, CacheImpact::ModuleOutput, false, "let a PURE always-terminating call hoist from a block that does not dominate every loop exit"};
// Reaches far past the pure-call hoist that motivated it: while every call is a
// clobber-all Def, NO load can move across ANY call either. LLVM's MemorySSA
// makes this same call from AA.getModRefInfo.
Flag kMssaPureCallUse      {"mssa-pure-call-use",     FlagTier::Internal, CacheImpact::ModuleOutput, true,  "model a non-writing call as a MemorySSA Use instead of a clobber-all Def. Default ON"};
// The remat gate declines an operand as "not worth hoisting alone"; without this
// that decline cascades and blocks whatever depends on it. Separate flag because
// it re-enables hoisting MOV_RI, whose own exclusion is a recorded JIT bug.
Flag kLicmPromoteRematOperands {"licm-promote-remat-operands", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "hoist a remat-declined operand when a hoisted instruction needs it. Default ON"};
// How far the clone half of that may reach. Cloning only a def that READS
// NOTHING is sufficient but not necessary: what a clone needs is
// that every register it reads is available in the PREHEADER, and an operand whose
// own def is itself cloneable satisfies that once the two are emitted in dependency
// order. Chains up to 4 deep, because the payoff decays with length while the
// register pressure does not.
//
// Default ON: it is what makes a BOUNDS CHECK free. `at`'s address arrives as
// `lea vA, [rip + slot] ; mov vB, vA`, the copy is unhoistable by the MOV_RR
// exclusion, and under the reads-nothing rule the whole address computation is
// PRUNEd back into the loop at one call PER ELEMENT. On bench/cpp_std:
// small_array.traverse_checked 2212 -> 369 us, so its check goes
// from 6.21x the unchecked walk to 1.00x (gcc 1.01x), and ring_array 2.04x -> 1.06x
// (gcc 1.34x). =0 restores the reads-nothing rule, for bisection.
Flag kLicmRematChain       {"licm-remat-chain",       FlagTier::Internal, CacheImpact::ModuleOutput, true,  "clone a remat operand whose own operands are themselves cloneable, in dependency order. Default ON"};
// Decides a conditional branch whose CMP compares two known constants, in the PRE-SSA
// scalar worklist beside ConstProp -- the only place early enough to matter, since
// dropping the dead edge is what leaves ONE reaching def where a merge of an inlined
// body's return paths was, and only then can StrengthReduce see a constant divisor.
// `deque`'s `_deque_block_cap<T>()` is the case: it folds to `4096/sizeof(T)`, but with
// all three returns still merging `at` divides by a REGISTER and the traverse loop pays
// a real UDIV plus UMOD PER ELEMENT.
Flag kFoldConstBranch      {"fold-const-branch",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "decide a conditional branch whose compare operands are both known constants. Default ON"};
Flag kFoldConstAsm         {"fold-const-asm",         FlagTier::Internal, CacheImpact::ModuleOutput, true,  "fold an #asm block whose declared inputs are all constants and whose body is pure register arithmetic. Default ON"};
// A `const` global whose initializer was statically materialized has a value the compiler
// already knows, and reading it through its ADDRESS throws that away. Measured on
// run_span_tu: `const size_t VIEW_LEN = 4096` as a loop bound emits `mov rdx, <addr>;
// mov rdx, qword [rdx]; cmp r8, rdx` against clang's `cmp $4096`, and losing the constant
// trip count keeps a remainder loop that 4096 % 4 == 0 makes dead. Only folds when
// `tryStaticInit` put the bytes in the segment; a const with a RUNTIME initializer holds
// zeros there and would fold to 0.
//
// It exposes a separate defect: on span.traverse the fold measures 13780 vs 13435 us --
// correct but slower -- because freeing the address register changes the reduction's shape:
// without the fold the adds accumulate IN PLACE into the loop-carried vreg, and with it they
// accumulate through rotating temps and need a copy back (`mov v11, v10`). That copy is not a
// missed CopyElimSsa elimination; it comes from the assignment the reduction chain is given
// upstream, a register-allocation weakness on loop-carried accumulators that any change
// freeing a register in a reduction loop can expose.
// Both default ON together: bitset.probe -6..-7.5%, ring_array.traverse_checked -1%,
// tre_escape -1.2%. The load hoist ALONE costs ring_array.traverse_checked 5-8% (the mask
// `cap - 1` stays in the loop behind an in-loop copy and is clobbered two-address); cloning the
// copy for its hoisted user removes that. stable_array.traverse reads +4.7%: fewer
// instructions, same taken-branch count, the loop rotated to start at its cold arm.
Flag kLicmHoistCopies {"licm-hoist-copies", FlagTier::Internal, CacheImpact::ModuleOutput, true, "LICM: clone an invariant register copy (MOV_RR / COPY) into the preheader when a hoisted user needs it, instead of pruning the user"};
Flag kLicmSpeculateStackLoads {"licm-speculate-stack-loads", FlagTier::Internal, CacheImpact::ModuleOutput, true, "LICM: hoist an invariant load out of a non-dominating block when its address is inside a stack object"};
Flag kSpillRematFromLive {"spill-remat-from-live", FlagTier::Internal, CacheImpact::ModuleOutput, false, "spiller: recompute a value from its still-live inputs instead of reloading it, or right after a call instead of holding a callee-saved register across it, when its def is one cheap register-only op (GCC lra-remat + IRA cost model)"};
Flag kCseCopyLookThrough {"cse-copy-look-through", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CSE: resolve a candidate's operands through full-width copies where that makes it equal to another candidate; a cheap one only within its block or sole predecessor, and not across a call"};
Flag kCseRenameSsa {"cse-rename-ssa", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CSE: delete a redundant computation and rename its uses to the survivor instead of leaving a copy"};
Flag kIfConvKeepStateBranch {"ifconv-keep-state-branch", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: leave a branch whose phi picks between constants that only go on to decide another branch"};
Flag kIfConvKeepDivArm {"ifconv-keep-div-arm", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: leave a branch whose arm divides or takes a square root"};
Flag kIfConvKeepLoadChain {"ifconv-keep-load-chain", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: leave a branch in a loop whose phi selects a loaded value that goes on to address another load"};
Flag kIfConvUmaxOneAdc {"ifconv-umax-one-adc", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: lower `x == 0 ? 1 : x` (umax(x, 1)) to `cmp x, 1; adc x, 0` instead of a cmov against a materialized 1"};
Flag kIfConvFpInt {"ifconv-fp-int", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: select between two integers under an FP compare with a CMOVcc on the compare's own flags"};
Flag kIfConvFpBlend {"ifconv-fp-blend", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: select between two FP values under an FP compare with `vcmpsd` + `vblendvpd` when the select is not a maxsd"};
Flag kIfConvAbsNeg {"ifconv-abs-neg", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: lower `x < 0 ? -x : x` (abs) to `neg t, x; cmovs t, x`, the flags of the neg selecting, instead of a compare and a cmov"};
Flag kSelectSink         {"select-sink",          FlagTier::Internal, CacheImpact::ModuleOutput, true, "move a scalar FP operation both arms of a select share past the merge: c ? a OP b : a OP d becomes a OP (c ? b : d)"};
Flag kIfConvBeforeUnroll {"ifconv-before-unroll", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: also form selects before loop unrolling, so a loop whose body is a cheap diamond is one block the unroller can splice"};
Flag kIfConvBeforeThread {"ifconv-before-thread", FlagTier::Internal, CacheImpact::ModuleOutput, false, "if-conversion: also form selects before the early jump threading, while each ternary is still its own diamond"};
Flag kScevRematRoots {"scev-remat-roots", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "SCEV expansion re-emits an address with no register inputs (a global's, a frame slot's) where its definition does not dominate (a vector loop's overlap check against a global or local buffer read in the body)"};
Flag kStaticInitFp {"static-init-fp", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "a const float / double global initialized by a constant expression (1.0 / 0.0) is computed at compile time, an immediate where read"};
Flag kIfConvGlobalLoads {"ifconv-global-loads", FlagTier::Tuning, CacheImpact::ModuleOutput, true, "if-conversion: an arm's read inside a global it addresses (a constant's) runs on both paths, as it cannot fault"};
Flag kIfConvSkipNops {"ifconv-skip-nops", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: a NOP in an arm (a deleted instruction) neither vetoes the arm nor counts toward its size limit"};
Flag kIfConvArmCountsWork {"ifconv-arm-counts-work", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: an arm's size limit counts its arithmetic, not the register copies and constant materializations around it"};
Flag kFoldCompareChain {"fold-compare-chain", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CFG simplify: lower a chain of three or more `x == C` branches to one target, all C within 64 of each other, to a range check and one bit test. Default ON"};
Flag kFoldRangeCheck {"fold-range-check", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CFG simplify: fold `x >= lo && x <= hi` written as two branches on one value into one unsigned test `(x - lo) <= hi - lo`. Default ON"};
Flag kFoldZeroTest {"fold-zero-test", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SSA CFG simplify: fold `x != 0 || y != 0` (and `x == 0 && y == 0`) written as two branches into one test of `x | y`. Default ON"};
Flag kIfConvMultiPredMerge {"ifconv-multi-pred-merge", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: convert a branch whose merge block has other predecessors too, folding just the two arm inputs of its phi into one select. Default ON"};
Flag kIfConvMultiPhi       {"ifconv-multi-phi",       FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: a two-predecessor merge with two phis becomes one select per phi (LLVM foldTwoEntryPHINode), not a kept branch"};
Flag kIfConvDiscountTransit {"ifconv-discount-transit", FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion pressure gate: leave out values live across the diamond's loop but neither defined nor used in it, as the unroll and LICM gates do"};
Flag kIfConvKeepIvBranch    {"ifconv-keep-iv-branch",    FlagTier::Internal, CacheImpact::ModuleOutput, true, "if-conversion: keep a branch on the loop's own induction variable against a loop-invariant value (it changes outcome once per loop run, gcc PRED_LOOP_IV_COMPARE)"};
Flag kSdivSignBranch        {"sdiv-sign-branch",        FlagTier::Internal, CacheImpact::ModuleOutput, true, "a signed /2^n on a loop-carried cycle, whose loop keeps the dividend b - a ordered (a <= b), rounds behind a predicted jns instead of a shr/add data dependency"};
Flag kSsaLowerSwitch        {"ssa-lower-switch",        FlagTier::Internal, CacheImpact::ModuleOutput, true, "lower a switch to its compare chain in SSA, before register allocation, instead of at emission"};
Flag kSpeculateArms         {"speculate-cheap-arms",    FlagTier::Internal, CacheImpact::ModuleOutput, true, "move a cheap arm that only computes a merge's phi inputs above its test, so the branch goes straight to the merge (gcc ifcvt IF-CASE-1)"};
Flag kSpeculateArmMaxOps    {"speculate-arm-max-ops",   FlagTier::Tuning,   CacheImpact::ModuleOutput, 2,    "largest arm speculate-cheap-arms moves, in instructions"};
Flag kFoldConstGlobalImport {"fold-const-global-import", FlagTier::Internal, CacheImpact::ModuleOutput, true, "fold-const-global for an IMPORTED const too, read from its module's segment"};
Flag kFoldConstGlobal      {"fold-const-global",      FlagTier::Internal, CacheImpact::ModuleOutput, true,  "read a statically-initialized const global as an immediate instead of an address plus a load. Default ON"};
// `movx vX, vX` is the narrow-int return canonicalization rewriting a value in
// place, not a second assignment -- counting it as one makes every call
// returning a sub-8-byte int multi-def and therefore unhoistable.
Flag kLicmIgnoreSelfWiden  {"licm-ignore-self-widen", FlagTier::Internal, CacheImpact::ModuleOutput, true,  "do not count an in-place self-widen as a second definition. Default ON"};
Flag kLicmHoistInplaceChains {"licm-hoist-inplace-chains", FlagTier::Internal, CacheImpact::ModuleOutput, false, "LICM: move a whole copy-then-update-in-place chain with loop-external inputs into the preheader"};
Flag kLicmHoistIndexedLea {"licm-hoist-indexed-lea", FlagTier::Internal, CacheImpact::ModuleOutput, true, "LICM: hoist an invariant LEA with a virtual index register, not only an index-free one"};
Flag kLicmChainReuse {"licm-chain-reuse", FlagTier::Internal, CacheImpact::ModuleOutput, true, "LICM: a hoisted in-place chain reuses a preheader register already holding the same value instead of a fresh copy"};
// Requires licm-gate-chain. Default ON.
Flag kLicmHoistSelfWiden   {"licm-hoist-self-widen",  FlagTier::Internal, CacheImpact::ModuleOutput, true,  "LICM: treat a vreg whose only in-loop defs are in-place self-widens as loop-invariant. Default ON"};
Flag kLoopVersionShareSext {"loop-version-share-sext", FlagTier::Tuning,  CacheImpact::ModuleOutput, true,  "LoopVersion: extend each invariant leaf once in the fast copy's preheader, shared by the parent's sums and every child"};
Flag kScevReuseFullExt     {"scev-reuse-full-ext",    FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "SCEV expander: reuse an extension into a full 8-byte register whose node is a typed 1-4 byte Add/Mul"};
Flag kScevMulSplitConst    {"scev-mul-split-const",   FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "SCEV expander: expand a product with a constant factor as its non-constant part (reusable) times the constant"};
Flag kLicmGatePeak         {"licm-gate-peak",         FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "LICM pressure gate: price a group by what hoisting it does to the loop's peak (a value already live at the peak costs nothing there); off: inc - dec"};
Flag kUnrollRemainderPeeled{"unroll-remainder-peeled", FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "Partial unroll of a vector loop with a runtime trip: its remainder as straight-line copies entered by a compare chain on how many are left (LLVM's unrolled epilogue); off: a rolled remainder loop"};
Flag kIvoptsBeforeUnroll   {"ivopts-before-unroll",   FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "Run loop strength reduction (and IV widening, whatever indvars-before-unroll says) on the vector loops before the unroller (gcc's order), so every copy it clones, a peeled remainder's included, inherits their pointer IVs"};
Flag kIndvarsBeforeUnroll {"indvars-before-unroll",  FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "Widen the vector loops' IVs before the unroller (gcc's order: IVOPTS on the vectorized loop, then the unroller), so it prices and clones a 64-bit counter, not a narrow one beside its extension"};
Flag kUnrollVectorCap      {"unroll-vector-cap",      FlagTier::Tuning,   CacheImpact::ModuleOutput, false, "Cap a vector loop's unroll factor as LLVM caps a vector loop's interleave count: at most 4 with AVX, and at most half a trip SCEV knows exactly or bounds"};
Flag kVecDceBeforeUnroll   {"vec-dce-before-unroll",  FlagTier::Tuning,   CacheImpact::ModuleOutput, false, "Remove what the loop vectorizer left dead before the unroller prices and clones the loop (off until the runtime remainder runs first: a larger U leaves short trips in the rolled remainder)"};
Flag kFmaFoldZmm           {"fma-fold-zmm",           FlagTier::Tuning,   CacheImpact::ModuleOutput, true,  "Fold a load into a 512-bit FMA's memory operand (its EVEX form), as a 256-bit one folds; off: zmm FMAs keep their loads in registers"};
Flag kLicmGateChain        {"licm-gate-chain",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "LICM pressure gate: price a whole dependency chain as one item instead of instruction by instruction. Default ON; =0 prices instruction by instruction."};
Flag kLoopRotate           {"loop-rotate",            FlagTier::Internal, CacheImpact::ModuleOutput, -1,    "IRGen loop-rotation override (-1 = opt default, 0 = off, 1 = on)"};
Flag kMaxCarriedRotate     {"max-carried-rotate",     FlagTier::Tuning,   CacheImpact::ModuleOutput, -1,    "loop-rotate max carried values (-1 = default)"};
Flag kRotateColumnLoops    {"rotate-column-loops",    FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "loop rotation: a column loop (a range-for with no loop inside, indexing memory by its own index, calling only #inline functions) rotates past max-carried-rotate"};
Flag kRotateCapPerClass    {"rotate-cap-per-class",   FlagTier::Tuning,   CacheImpact::ModuleOutput, true, "loop rotation's carried-value cap holds for the general-purpose and the XMM values separately, each its own register file, instead of for their sum"};
Flag kAutoProfile          {"auto-profile",           FlagTier::Internal, CacheImpact::ModuleOutput, false, "insert auto-profiling instrumentation"};

// ---- Verify (ForcesRecompile) -----------------------------------------------
// A verifier checks the PIPELINE, and loading a pmod skips it, so a pmod built
// without the verifier cannot count. ForcesRecompile makes pmods older than the
// recompile epoch stale (recompile-since); a multi-process sweep that shares one
// epoch compiles and verifies each module once, the first time it is needed.
Flag kVerify              {"verify",                 FlagTier::Internal, CacheImpact::ForcesRecompile, false, "run the clobber/IR verifier"};
Flag kFrameslotVerify      {"frameslot-verify",       FlagTier::Internal, CacheImpact::ForcesRecompile, false, "verify frame-slot assignment"};
Flag kReconStages          {"recon-stages",           FlagTier::Internal, CacheImpact::ForcesRecompile, false, "stage-by-stage reconstruction verify"};
Flag kHygieneVerify        {"hygiene-verify",         FlagTier::Internal, CacheImpact::ForcesRecompile, false, "verify macro hygiene"};
Flag kForceRecompile       {"force-recompile",        FlagTier::Internal, CacheImpact::ForcesRecompile, false, "treat every cached pmod this process did not write (or, under recompile-since, older than its stamp) as stale; recompile from source (cold-compile repro / A-B)"};
Flag kRecompileSince       {"recompile-since",        FlagTier::Internal, CacheImpact::RuntimeOnly, "", "stamp file whose mtime is the recompile epoch for force-recompile and the verifiers: a pmod newer than it was built under them and is reused (default: only the pmods this process wrote)"};
Flag kWatchdogMs           {"watchdog-ms",            FlagTier::Debug,    CacheImpact::RuntimeOnly, 0, "hang watchdog: abort + dump the run thread's stack after this many ms without progress (0 = off)"};
Flag kMinidump             {"minidump",               FlagTier::Debug,    CacheImpact::RuntimeOnly, "light", "crash .dmp written next to the exe: off | light (default: thread stacks + data segs, a few MB) | full (full committed memory, large)"};
Flag kCrashInject          {"crash-inject",           FlagTier::Debug,    CacheImpact::RuntimeOnly, "",      "fault on purpose in the first N backend jobs: pool:N; heap:N / stderr:N (the first faults holding that lock); stall:N (the report then blocks)"};

// ---- Trace / debug / tuning (RuntimeOnly) ----------------------------------
Flag kPressureTrace        {"pressure-trace",         FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace register pressure"};
Flag kWtrace               {"wtrace",                 FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "trace the W-set for the named vreg (empty = off)"};
// Wentry members become non-evictable inside the loop, so the latch's Wexit still contains them and
// `connect` emits no back-edge reload for them.
//
// Belady/MIN is a PER-POINT policy (evict farthest-next-use at each overflow) and re-decides through
// the body, so the header's set and the latch's exit set drift apart and the difference is reconciled
// EVERY ITERATION. Measured on callpress: 5 reloads on the inner back edge with Wentry(header)=5
// against a body running 12-13. gcc's IRA decides per REGION of the loop tree instead, and its two
// innermost regions spill an identical set at the same 33-against-15 pressure.
//
// Pins are bounded by k: one that would not fit degrades to an ordinary spill candidate.
// Default OFF pending measurement.
Flag kLoopStableResidency  {"loop-stable-residency",  FlagTier::Internal, CacheImpact::ModuleOutput, false, "hold a loop header's chosen resident set for the WHOLE loop, instead of re-deciding per point"};
// Answers "which decision produced this reload". wtrace follows ONE vreg you must already suspect,
// and the connect emission has no other trace (only its SKIP and remat paths do), so a
// per-iteration reload block at a back-edge tail is otherwise invisible.
//
// Independent of PHORM_CFG_DEBUG.
Flag kSpillTrace           {"spill-trace",          FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "trace Belady residency decisions for the named function: per-block Wentry/Wexit ([SPILL-W]) and every emitted connect edge reload ([SPILL-EDGE])"};
Flag kSpillPolicyFns       {"spill-policy-fns",     FlagTier::Debug,  CacheImpact::ModuleOutput, "",  "bisection: apply spill-store-at-drop and the per-edge phi spill only in functions whose name contains one of these comma-separated strings; every other function keeps store-after-def and eager phi spilling"};
// Measured a REGRESSION on callpress (86/30 -> 146/81). Rationale and result: call_split.h.
Flag kSplitAtCall          {"split-at-call",          FlagTier::Internal, CacheImpact::ModuleOutput, false, "split the live range of every value live across a call, so the callee-saved constraint binds only the crossing segment"};
Flag kSinkSpillToDef       {"sink-spill-to-def",      FlagTier::Internal, CacheImpact::ModuleOutput, false, "move a spill store from the eviction site back to the value's def site, making the load/ALU/store triple adjacent. Measured near-inert on callpress; rationale and result: belady_spill.h"};
// Removes the targeted instruction.
//
// Measured INERT across the whole bench (10 rounds, every kernel noise); not worth enabling.
// Rationale and numbers: buildBiasAdjacency in integrated_alloc.cpp.
Flag kBiasFreqRank         {"bias-freq-rank",         FlagTier::Internal, CacheImpact::ModuleOutput, false, "order a value's copy-bias partners by the copy edge's block frequency, so the hottest copy wins pick()"};
// gcc's update_costs_from_copies. See pickBiasColor in integrated_alloc.cpp.
Flag kCopyCostColor        {"copy-cost-color",        FlagTier::Internal, CacheImpact::ModuleOutput, true,  "colourer bias: choose the free colour with the highest SUMMED copy-edge frequency, not the first partner's free colour"};
Flag kMemPinVars           {"mem-pin-vars",           FlagTier::Internal, CacheImpact::ModuleOutput, true, "keep an accumulating variable memory-only, updated in place (gcc's shape), instead of spilling it and keeping it resident. Candidate test and rationale: belady_spill.h"};
// The whole-function half (a call-crossing class to memory when that beats the callee-saved
// register it frees) is on; its per-region half, the measured regression (matmul_tiled_unroll4
// +18.6%), is `mem-cost-region-drops`, off. allocator_quality.md, 2026-12-20.
Flag kMemCostModel         {"mem-cost-model",         FlagTier::Internal, CacheImpact::ModuleOutput, true, "decide memory-vs-register residency from gcc-style accumulated costs, not the boolean loop-header tests"};
// Pinning a value the allocator would have KEPT costs a materialization at the loop-carried merge
// every iteration.
//
// Default ON: callpress -2.86%, every other kernel noise, no regressions. Rationale at
// setMemPinCandidates in belady_spill.h.
Flag kMemPinOnEvict        {"mem-pin-on-evict",       FlagTier::Internal, CacheImpact::ModuleOutput, true, "pin a candidate class to memory only when the spiller EVICTS one of its members, not up front"};
// A volatile stays legal as a fallback: this is a soft hint, not a hard constraint. Rationale at the
// use site in integrated_alloc.cpp.
Flag kPreferCalleeByReason {"prefer-callee-by-reason", FlagTier::Internal, CacheImpact::ModuleOutput, true,"prefer-callee-crossers applies only to values the per-callee refinement relaxed, not to any value with a forbid mask"};
Flag kPreferCalleeCrossers {"prefer-callee-crossers",FlagTier::Internal, CacheImpact::ModuleOutput, true,  "a call-crossing value the per-callee refinement relaxed still PREFERS a callee-saved register"};
// Relaxed by the per-callee refinement, spilled anyway, ended up in a volatile. Their JOIN is the
// point. See logAllocDecisions in integrated_alloc.cpp.
Flag kAllocDecisions       {"alloc-decisions",        FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "per-value log of what BOTH pressure-relief passes decided for the named function"};
Flag kDumpPostBelady       {"dump-post-belady",       FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "dump IR of the named function after Belady spill"};
Flag kPipelineTrace        {"pipeline-trace",         FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace the CFG pass pipeline"};
Flag kDumpPhase25          {"dump-phase25",           FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "dump IR at pipeline phase 2.5"};
Flag kBreakOnRegallocFail  {"break-on-regalloc-fail", FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "debug-break when register allocation fails"};
Flag kEmitPadBefore        {"emit-pad-before",        FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "FN:BI:N[;FN:BI:N...] -- emit N NOP bytes before emitted block BI of function FN, per spec (a code-offset probe)"};
Flag kDumpFinal            {"dump-final",            FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "dump final IR of the named function"};
Flag kDumpAllocIn          {"dump-alloc-in",          FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "dump pre-coloring IR of the named function"};
Flag kAllocPressureAudit   {"alloc-pressure-audit",   FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "after each register-allocator stage (spill, phi-lower, CSSA isolation), print each function's points with more values live than registers, so the stage that breaks the spiller's budget is named"};
// Pre-SSA passes print as [PASS Pre::*] (LoopRotation plus the mid-level
// ConstProp/CopyProp/CSE/StrengthReduce/DCE/LICM block), SSA-pipeline ones as [PASS Ssa::*]. Diff
// consecutive dumps to pin which pass changed a value. The pipeline RUNS IN A LOOP, so number the
// dumps rather than assuming one block per pass name.
Flag kDumpPassFn           {"dump-pass-fn",           FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "dump the named function's IR after every pass"};
Flag kColorTrace           {"color-trace",            FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "trace coloring for the named function"};
Flag kDumpRegrewriteFail   {"dump-regrewrite-fail",   FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "on a RegRewrite uncolored-vreg failure, dump the offending function's post-coloring IR + whether the vreg is defined anywhere (undefined-value diagnosis)"};
Flag kCfgDebugFn           {"cfg-debug-fn",           FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "restrict PHORM_CFG_DEBUG output to functions whose name contains this substring"};
Flag kCfgDebugFnExact      {"cfg-debug-fn-exact",     FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "restrict PHORM_CFG_DEBUG output to functions named exactly one of this comma list"};
Flag kCfgDebugTag          {"cfg-debug-tag",          FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "restrict PHORM_CFG_DEBUG's tagged prints to this comma list of tags (e.g. IntegratedAlloc)"};
Flag kUnrollRecognize      {"unroll-recognize",       FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace unroll loop recognition"};
Flag kUnrollReport         {"unroll-report",          FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "report unroll decisions"};
Flag kUnrollMetrics        {"unroll-metrics",         FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "dump unroll metrics"};
Flag kLoopReverseTrace     {"loop-reverse-trace",     FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace loop reversal"};
Flag kLowerTrace           {"lower-trace",            FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace runtime-op lowering"};
Flag kLoopTailDupTrace     {"loop-tail-dup-trace",    FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace loop tail duplication"};
Flag kLicmChainCensus      {"licm-chain-census",      FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "print one [LICM-CHAIN] line per multiDef vreg: whether it is a hoistable copy-then-update-in-place chain, and why not"};
Flag kPromoteTrace         {"promote-trace",         FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace LICM promotion"};
Flag kTraceRewrite         {"trace-rewrite",          FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace peephole rewrites"};
Flag kEmitRewriteTrace     {"emit-rewrite-trace",     FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace emit-stage rewrites"};
Flag kTraceBlocks          {"trace-blocks",           FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace block emission"};
Flag kTraceInstrSize       {"trace-instr-size",       FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "cross-check instruction sizes"};
Flag kSelfEmitStats        {"self-emit-stats",        FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "self-emit statistics"};
Flag kSelfEmitTrace        {"self-emit-trace",        FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace self-emit encoding"};
Flag kRematObserve         {"remat-observe",          FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "observe rematerialization"};
Flag kInplaceSpillNet      {"inplace-spill-net",      FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace in-place spill net effect"};
Flag kDbgOverlap           {"dbg-overlap",            FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "debug live-range overlap"};
Flag kMssaTrace            {"mssa-trace",             FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace MemorySSA + regional liveness"};
Flag kLivenessTrace        {"liveness-trace",         FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace SsaLiveness rebuilds per function + phi / constraint-split counts (regalloc invalidation analysis)"};
Flag kNudTrace             {"nud-trace",              FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace next-use distance"};
// ONE flag with named modes rather than a bool per storage design: the modes are
// mutually exclusive by construction, so two booleans could be set together and
// would need an arbitration rule nobody would remember. The value is folded into
// the pmod key (moduleOutputOverrides lists currentString, not just
// overridden-ness), so each mode gets its own cached module.
//
// ModuleOutput, not RuntimeOnly, though every mode is meant to leave every
// distance untouched: a shared pmod would let a divergence in one build hide
// behind another's cached module, which is the one thing an equivalence claim
// must not do. `bias-occupancy` is classified the same way for the same reason.
//
// DEFAULT `uselist`. On a 4,310-line single-region function the per-point array
// costs 710 MB over 13,622 points x ~13k columns while the live set at any point is
// ~25-30, and Ssa::Belady::NextUse 299 ms of the compile. Storing use POSITIONS
// instead of a row per point:
//
//   Ssa::Belady::NextUse   299.4 -> 3.3 ms (92x), storage 710.68 -> 0.26 MB
//   the many-block shape    81.2 -> 12.6 ms (6.4x)
//   Ssa::Spill::Belady     375.8 -> 62.2 ms, big4000 wall -18%
//
// `sparse` (live columns only, still a row per point) is the third arm and loses on
// both axes -- its rows cost ~4.4 ms to materialize and buy no measurable query
// win, because the queries are not the bottleneck. `dense` is kept as the
// comparison arm and is what buildDense/buildRegional implement.
//
// The default is pmod-cache-safe only because the modes are output-identical: the
// fingerprint folds OVERRIDDEN flags, so a default build reuses baseline-named pmods
// built under another mode. That rests on the invariant nud-xcheck checks
// (distances identical to buildDense at every block/point/vreg).
// An unknown value is a hard error at the first build, never a silent fall back --
// see nudStorage() in next_use_distance.cpp.
Flag kNudStorage           {"nud-storage",            FlagTier::Debug,  CacheImpact::ModuleOutput, "uselist", "next-use distance storage per program point: uselist (no rows -- use positions plus block boundaries), sparse (live columns only), or dense rows"};
// Its own switch, not PHORM_CFG_DEBUG: the oracle is a dense points x vregs array, 19 GB on
// a 7,700-block function, and tracing must not cost that.
Flag kNudCrossCheck        {"nud-xcheck",             FlagTier::Debug,  CacheImpact::ForcesRecompile, false, "check every next-use distance against a dense build (memory: program points x vregs)"};
// A def of `v` invalidates every recorded register for an expression reading `v`.
// Default ON states that rule plainly. =0 erases the CROSS-BLOCK record only when
// the expression is also seeded into the current block -- incidental to how that
// scan finds its candidates (it iterates the seed map).
//
// Both arms are correct; ON can only refuse a reuse, never invent one. The
// difference IS reachable -- rangefor.advance / while.body / if.end, pre-SSA loop
// blocks where a vreg genuinely is redefined -- so "lost optimisation" is a real
// risk worth an A/B (`bench/ab.phorm --ab PHORM_CSE_KILL_GLOBAL`, and `--mode bytes`
// first).
Flag kCseKillGlobal        {"cse-kill-global",        FlagTier::Debug,  CacheImpact::ModuleOutput, true,  "a redefinition drops the cross-block register record for every expression reading it, not only ones seeded into the current block"};
Flag kReconTrace           {"recon-trace",            FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "trace reconstruction for functions matching this substring"};
Flag kRegionalProbeProp    {"regional-probe-propagation", FlagTier::Debug, CacheImpact::RuntimeOnly, false, "probe regional-liveness propagation"};
Flag kDumpPostPhilower     {"dump-post-philower",     FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "dump IR of the named function after phi-lower"};
Flag kTcoTrace             {"tco-trace",              FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace tail-call lowering: per-call verdict (LOWERED, or the guard that rejected it) plus a per-function lowered/rejected summary"};
Flag kDtorValidateVerbose  {"dtor-validate-verbose",  FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "verbose destructor validation"};
Flag kEmitTimings          {"emit-timings",           FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "per-module self-emit step timings"};
Flag kTimingsDetail        {"timings-detail",         FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "per-module compile-time breakdown"};
Flag kDumpAllocs           {"dump-allocs",            FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "dump live phorm-heap allocations (leaks) at the end of a phorm.exe run"};
Flag kCompileTimings       {"compile-timings",        FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "compileAll phase + per-function emit timing (buildFromIR/Pass1/Pass2emit, maxFunc, sumFunc)"};
Flag kTimingsDump          {"timings-dump",           FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "dump raw compile job records as JSON to this path (Gantt/timeline view: thread row, [start,end] span, kind/module/func). Requires compile-timings."};
Flag kGraftTimings         {"graft-timings",          FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "per-graft comptime cost: evaluateSyntaxOperand sub-phases (prefix-compile / syntax-eval / cleanup-scan) vs prefix + callable size"};
Flag kCallTrace            {"call-trace",             FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "duration-gated call tracer: who-calls-whom cascade to stderr, indent = depth, post-order, only for calls over call-trace-us"};
Flag kCallTraceUs          {"call-trace-us",          FlagTier::Debug,  CacheImpact::RuntimeOnly, 500,   "call-trace threshold in microseconds: only calls whose self+child time exceeds this print (default 500)"};
Flag kCompileTrace        {"compile-trace",          FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "per-thread parallel-compile scheduler trace (phorm_trace.h)"};
Flag kInlineDebug          {"inline-debug",           FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "trace auto-inline decisions"};
Flag kInlineSizeProbe      {"inline-size-probe",      FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "print each function's size in gcc's estimate_num_insns units, from the AST and from pre-allocation IR"};
Flag kInlineStats          {"inline-stats",           FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "count auto-inline decisions by reason at exit"};

// ---- Runtime tuning (RuntimeOnly) ------------------------------------------
// The actor, heap and tracing knobs the runtime reads are in platphorm/runtime_flags.cpp.
Flag kParallelThreads     {"parallel-threads",       FlagTier::Stable, CacheImpact::RuntimeOnly, -1,    "parallel-pool participant count incl. the main thread; 1 = no workers (main-only), -1 = default (the physical cores with an L3 cache)"};
Flag kPoolPerturb          {"pool-perturb",           FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "work-stealing pool torture mode: tiny deques + yields at the lock-free windows (pop/steal CAS, deque growth, registration, pre-sleep) to widen Chase-Lev races. Test-only"};
// One large function's back end is seconds in Release and over a minute under ASan with the
// verifier on, so an ASan build waits ten times as long before it calls a job stuck.
#ifdef PHORM_ASAN_BUILD
static const int kPoolStallAbortDefaultMs = 600000;
#else
static const int kPoolStallAbortDefaultMs = 60000;
#endif
Flag kPoolStallAbortMs     {"pool-stall-abort-ms",    FlagTier::Stable, CacheImpact::RuntimeOnly, kPoolStallAbortDefaultMs, "end the process (exit 124) after a compile-pool wait finds no work this many ms while its job is unfinished; 0 = wait forever"};
// Scheduling order only; output is byte-identical. fe-priority and critpath-sched order the
// jobs only where rank-jobs is off.
Flag kFePriority           {"fe-priority",            FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "route critical-path FE / Load / may-suspend module jobs to a high-priority queue drained ahead of the backend flood, so the serial FE spine is not starved"};
Flag kRankJobs             {"rank-jobs",              FlagTier::Debug,  CacheImpact::RuntimeOnly, true,  "of all compile jobs ready to run, module stages and functions alike, take the one with the longest chain of work behind it: instructions along the calls of its module, then source bytes of the modules importing that one"};
Flag kDumpDag              {"dump-dag",               FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "print the module dependency DAG built by the parallel-compile driver: per-node deps + level, and critical-path depth vs max width (the cross-module parallelism ceiling)"};
Flag kCritPathSched        {"critpath-sched",         FlagTier::Stable, CacheImpact::RuntimeOnly, false, "schedule ready modules highest-critical-path (b-level) first; weight = max(IR,AST) pmod-section bytes when warm, source bytes when cold. Default OFF; may help at low thread counts with many modules"};
Flag kMemReport           {"mem-report",             FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "print retained IR size against process private bytes after compilation, before the program runs"};
Flag kAllocSites          {"alloc-sites",            FlagTier::Debug,  CacheImpact::RuntimeOnly, 0,     "record the call stack of every Nth C++ allocation and name the stacks holding live memory in mem-report; 0 = off"};
Flag kGenericBodyEager    {"generic-body-eager",     FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "decode every imported generic body when its declaration is imported, instead of at first instantiation"};
Flag kDerivedOpEager      {"derived-op-eager",       FlagTier::Debug,  CacheImpact::ModuleOutput, false, "register every pointer / function-pointer type's operators when the type is registered, instead of at first lookup"};
Flag kOperatorSelectionTrace {"operator-selection-trace", FlagTier::Debug, CacheImpact::RuntimeOnly, "", "append every overload selection (name, argument types, chosen callable) to <value>.<pid>.txt"};
Flag kCallableLiveness    {"callable-liveness",      FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "track live CallableInfo objects and throw when a CALL is emitted to, or executes through, a freed or reused one"};
Flag kImageQuarantine     {"image-quarantine",       FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "when a JIT run's image is complete, keep the compile context and make every registry read throw, naming itself, instead of freeing it"};
Flag kImportUse           {"import-use",             FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "with mem-report: at the backend mark, report how much of what consumers import (template ASTs, spec-store IR, derived-type operators) is ever used"};
Flag kAllocSitesAt        {"alloc-sites-at",         FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "with alloc-sites and mem-report: also print the live-stack report at the first mem-phase mark of this name (e.g. imports)"};
Flag kRecompileReason     {"recompile-reason",       FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "print why each module is recompiled instead of loaded from its pmod"};
Flag kBorrowCheck         {"borrow-check",           FlagTier::Stable, CacheImpact::ModuleOutput, true, "infer borrow facts and refuse a pointer read after what it points into died; off skips both and writes no facts"};
Flag kDumpBorrowFacts     {"dump-borrow-facts",     FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "print each inferred function's borrow facts: what its result points into and which parameter it stores through which"};
Flag kBorrowTraceFn       {"borrow-trace-fn",        FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "while inferring a function whose name contains this substring, print each store fact, each return's origins, and each local's contents growing, with the statement that did it"};
Flag kIfaceDump          {"iface-dump",             FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "with recompile-reason: write the named module's hashed interface sections to trace/iface_<module>_<fe|pmod>_s<N>.bin, for diffing the front-end publish against the final pmod"};
Flag kPayloadTypeVerify  {"payload-type-verify",    FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "rebuild every shared payload type-dictionary entry a payload reuses and throw if it differs from the stored one"};
Flag kPayloadSharedTables {"payload-shared-tables", FlagTier::Debug,  CacheImpact::RuntimeOnly, true,  "spec payloads name strings by ISymbol index and types by session dictionary id; off = each payload carries its own string and type tables"};
Flag kInlineTraceFn      {"inline-trace-fn",        FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "log each inline decision made while generating a function whose name contains this substring"};
Flag kPayloadDumpDir     {"payload-dump-dir",       FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "write every published spec payload body to this directory, with an index of home, name, builder and side tables"};
// Spec-store rendezvous hooks (test-only): each takes `fn@module[=condition]` rules separated by
// ';', where fn is a substring of the mangled name and module is the compiling module.
Flag kSpecHoldFill       {"spec-hold-fill",         FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "a builder that wins a matching entry's claim holds it unfilled until a consumer sees it mid-fill (=any), through a steal (=steal), or is about to steal its job (=intent). Test-only"};
Flag kSpecHoldServe      {"spec-hold-serve",        FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "a matching consumer waits, before looking at the entry, until it is claimed and unfilled (=claimed) or its producer job is held (=job-held). Test-only"};
Flag kSpecHoldJob        {"spec-hold-job",          FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "a matching module's backend job holds at its start until a consumer is about to steal it. Test-only"};
Flag kSpecHoldMs         {"spec-hold-ms",           FlagTier::Debug,  CacheImpact::RuntimeOnly, 20000, "bound on every spec-hold wait; exceeding it is an error"};
Flag kSpecHoldTail       {"spec-hold-tail",         FlagTier::Debug,  CacheImpact::RuntimeOnly, "",    "MOD:DEP -- module MOD's backend tail waits until module DEP's front end has finished. Test-only"};
Flag kDropMaskTrace      {"drop-mask-trace",        FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "log each destructor call that spill-around-call reaches, with whether a computed callee clobber mask narrowed it"};
Flag kSharedTypeTrace    {"shared-type-trace",      FlagTier::Debug,  CacheImpact::RuntimeOnly, false, "log each shared payload type a consumer resolves, with the trait flags it applies"};
Flag kMemReportAfter     {"mem-report-after",       FlagTier::Debug,  CacheImpact::RuntimeOnly, 0,     "seconds into the run to print a second memory report (process, Phorm heap, heap walk); 0 = none"};
Flag kModulesPath          {"modules-path",           FlagTier::Stable, CacheImpact::RuntimeOnly, "",    "module search path (semicolon-separated); when set it replaces the installed library, <phorm's directory>/../lib"};
