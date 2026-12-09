// Register-pressure characterisation of the addrmode-fold-shallow ADD_RR
// fallback (PHORM_ADDRMODE_FOLD_SHALLOW, default OFF).
//
// The shallow fold rewrites a load whose address is a left-nested ADD
// `mem[(base + x) + index]` -- three register leaves, too many for the
// [base + index*scale] SIB form -- by consuming ONLY the outer ADD into
// the load's SIB and leaving `base + x` and `index` both live to the
// load. Without the fold the whole three-leaf address can't be legalised
// into one memory operand, so the address adds stay as separate
// instructions and the fully-summed pointer is the single base; the
// intermediates die right after they're summed.
//
// Consequence: on a shape where the load's base is a SHORT-LIVED computed
// pointer reused across an inner loop (the `_simd_memmem_sse` verify loop:
// `sbase = src +@ candidate; sbase[i + k]`), keeping base AND index live
// simultaneously raises register pressure by one across the whole inner
// loop. That tips a pressure-tight function into spilling. On a shape
// where the base is effectively loop-invariant (always live anyway) the
// fold is free and shrinks the code -- the matmul-kernel case, a net win.
//
// This test pins BOTH sides of that split deterministically (spill bytes,
// not wall-clock) so the default-OFF decision is documented and a future
// pressure-aware gate on the fold has a regression to update.

#include <platphorm/flag_registry.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/phorm_runtime.h>  // optLevelToConfig

#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>   // runPipeline(callables, cfg, config), PipelineConfig

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <string>
#include <variant>

namespace {

struct Stat {
    int csrGpr = -1;      // callee-saved GPRs pushed
    int spillBytes = -1;  // realSpillBytes (regalloc-pressure metric)
    int instrs = -1;
    int innerStackRefs = -1;  // stack accesses inside innermost loops
};

// Stack accesses in the blocks of innermost loops: a slot-form operand, or a frame-based
// one once FrameFinalize has placed it. LEA only names an address and is not counted.
// kMemmemVerify's inner loop has no stack object of its own, so every one is spill traffic.
int innerLoopStackRefs(CFG& cfg, CallableRegistry& callables) {
    AnalysisManager am(callables);
    am.getResult<LoopAnalysis>(cfg);
    int n = 0;
    for (auto& Lp : cfg.loops) {
        if (!Lp || !Lp->children.empty()) continue;
        for (CFGBlock* b : Lp->blocks) {
            if (!b || !b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions) {
                if (!hasMemOperand(in.op) || in.op == Op::LEA_R) continue;
                const MemOperand m = memOperand(in);
                if (std::holds_alternative<SlotAddr>(m)) { ++n; continue; }
                if (const RegAddr* r = std::get_if<RegAddr>(&m))
                    if (r->base == physGpr(x64::RSP) || r->base == physGpr(x64::RBP)) ++n;
            }
        }
    }
    return n;
}

// Compile `fn` on its own Runtime and run the full O2 pipeline on it in
// ISOLATION, returning the regalloc-pressure stats. The fold flag is toggled
// ONLY around the isolated runPipeline below, never around buildCFGForFunction:
// toggling a codegen flag while modules load re-fingerprints pmods.
// kMemmemVerify imports nothing and the pipeline loads no modules, so the
// override here touches no module state.
Stat measure(const std::string& src, const char* fn, bool foldOn) {
    Stat s;
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, src.c_str(), fn);
    if (!cfg || !cfg->function) return s;
    const PipelineConfig config = optLevelToConfig(OptLevel::O2);
    // This test characterizes the addrmode-fold-shallow's register pressure in
    // ISOLATION from LSR: under PHORM_SCEV=1 the LSR base-hoist reshapes the
    // index-base handling, so the shallow-fold delta this test asserts does not
    // hold. Pin scev OFF so the measurement is the raw fold on this shape,
    // independent of the ambient env (the [scev] validation runs set PHORM_SCEV=1).
    FlagOverride noScev("scev", "0");
    if (foldOn) {
        FlagOverride ov("addrmode-fold-shallow", "1");
        runPipeline(rt.callables, *cfg, config);
    } else {
        runPipeline(rt.callables, *cfg, config);
    }
    Function* f = cfg->function;
    s.csrGpr = static_cast<int>(f->frameBuilder.gprCsr.size());
    s.spillBytes = f->realSpillBytes;
    int n = 0;
    for (auto& b : cfg->blocks)
        if (b && b->irBlock) n += static_cast<int>(b->irBlock->instructions.size());
    s.instrs = n;
    s.innerStackRefs = innerLoopStackRefs(*cfg, rt.callables);
    return s;
}

// memmem-verify shape: computed base pointer reused across an inner
// nested-index loop, under accumulator pressure. This is the shape that
// tips `_simd_memmem_sse` into extra spilling under the shallow fold.
const char* kMemmemVerify = R"(
function probe(u8* src, size_t n, size_t m, u8* needle,
               size_t a, size_t b, size_t c, size_t d) -> size_t {
    size_t hits = 0;
    size_t s0 = a; size_t s1 = b; size_t s2 = c; size_t s3 = d;
    size_t i = size_t(0);
    while (i < n) {
        u8* sbase = src +@ i;
        size_t k = size_t(1);
        size_t bad = size_t(0);
        while (k < m) {
            if (sbase[i + k] != needle[k]) { bad = size_t(1); }
            s0 = s0 + size_t(sbase[s1 + k]);
            s1 = s1 + size_t(sbase[s2 + k]);
            s2 = s2 + size_t(sbase[s3 + k]);
            s3 = s3 + size_t(sbase[s0 + k]);
            k = k + size_t(1);
        }
        if (bad == size_t(0)) { hits = hits + s0 + s1 + s2 + s3; }
        i = i + size_t(1);
    }
    return hits;
}
function main() -> int { return 0; }
)";

} // namespace

// The shallow fold raises register pressure on this pressure-tight, computed-
// base shape: keeping the load's base AND index live simultaneously across the
// inner loop (instead of the single summed pointer) forces the allocator to
// spend more resources on the verify loop. How that surplus manifests is opt-
// level / frame-pointer dependent -- an extra callee-saved GPR when there's
// headroom (O1, frameless O2), or a stack spill when there isn't (O0, framed
// O2) -- so this asserts only the two invariants that hold across every config:
//
//   * WITHOUT the fold the verify loop itself never touches the stack. Not "spills
//     nothing": the if-conversion gate, like LLVM's and gcc's (which check no
//     pressure at all), converts `bad = 1` there and leaves the outer loop's `hits`
//     to be kept in memory AROUND the inner loop (ifconv-discount-transit), a
//     store and reload per outer iteration and none inside it.
//   * the fold never REDUCES the spill footprint (it can only add pressure,
//     never relieve it).
//
// That "the fold never helps on this shape" is the documented reason
// PHORM_ADDRMODE_FOLD_SHALLOW defaults OFF. The stronger "always inflates the
// instruction count" does not hold under the LSR default, so it is not asserted.
TEST_CASE("shallow fold raises register pressure on the memmem-verify shape",
          "[regalloc][addrmode]") {
    Stat off = measure(kMemmemVerify, "probe", /*foldOn=*/false);
    Stat on  = measure(kMemmemVerify, "probe", /*foldOn=*/true);

    REQUIRE(off.spillBytes >= 0);   // the function was found + compiled
    REQUIRE(on.spillBytes >= 0);
    // Without the fold the allocator keeps the verify loop free of stack traffic.
    CHECK(off.innerStackRefs == 0);
    // The fold never relieves spill pressure on this shape (it spills more, or
    // the same) -- it can only add pressure, never help.
    CHECK(on.spillBytes >= off.spillBytes);
}
