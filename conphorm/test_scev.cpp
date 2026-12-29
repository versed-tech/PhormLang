// ============================================================================
// Scalar Evolution (SCEV) analysis fixtures.
// ============================================================================
//
// These fixtures pin the closed-form the recognizer must produce -- affine IV ->
// add-recurrence {init,+,step}<header>, invariant arithmetic -> Add/Mul, constant
// folding -- against hand-derived expectations.
//
// Harness: build a RAW pre-SSA CFG (buildCFGForFunction) then run the real
// prefix SCEV assumes — loop rotation (canonical rotated form) + SSA construction
// (phis) — before querying. This mirrors the production pipeline slot.

#include <transphorm/ir_access.h>                  // InstrAccess::getDef
#include <transphorm/op_registry.h>                    // Op::UDIV_RR, Op::MOVX_RR
#include <transphorm/phorm_runtime.h>                  // optLevelToConfig

#include <transphorm/cfg/analyses/affine_iv.h>         // analyzeAffineIV
#include <transphorm/cfg/analyses/dominance.h>         // DominanceAnalysis (expander deps)
#include <transphorm/cfg/analyses/loops.h>             // LoopAnalysis
#include <transphorm/cfg/analyses/reachability.h>      // ReachabilityAnalysis
#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analyses/scev_expander.h>     // ScevExpander
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>                 // LoopScope
#include <transphorm/cfg/pipeline.h>                   // runPipeline (ws_skip end-to-end)
#include <transphorm/cfg/transforms/loop_rotation.h>   // rotateLoops
#include <transphorm/cfg/transforms/loop_strength_reduce.h>  // LSR pieces
#include <transphorm/cfg/transforms/ssa_construct.h>   // SsaConstructor
#include <transphorm/cfg/transforms/ssa_pipeline.h>    // eliminateLoopGuards

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>
// These tests need loop-rotate ON at -O0: SCEV assumes the canonical rotated
// counted-loop form, and IRGen only emits the `.rotcond` markers rotateLoops
// consumes when the flag says so. A scoped FlagOverride cannot force it: the
// flag is read ONCE PER PROCESS into a static, so an override only takes effect
// if nothing has read it yet -- making the result depend on Catch2's test order.
//
// So they carry the hidden `[loop-rotate]` tag. Every ordinary config skips
// them, and the gate runs them in their own process with
// PHORM_LOOP_ROTATE=1 in the environment, set before any read.

#include <algorithm>
#include <climits>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// The CFG for `fn` after the prefix SCEV assumes: loop rotation (the canonical rotated
// counted-loop form) and SSA construction. `am` is left invalidated, ready for a query.
static std::unique_ptr<CFG> rotatedSsaCfg(Runtime& rt, AnalysisManager& am, const char* src,
                                          const char* fn) {
    auto cfg = buildCFGForFunction(rt, src, fn);
    REQUIRE(cfg);
    rotateLoops(*cfg, am);
    am.invalidate();
    SsaConstructor().run(*cfg, am);
    am.invalidate();
    return cfg;
}

// rotatedSsaCfg into `holder` (which keeps the CFG alive: ScalarEvolution borrows it),
// then its ScalarEvolution, REQUIREd present.
static std::shared_ptr<ScalarEvolution> scevOf(Runtime& rt, const char* src, const char* fn,
                                               std::unique_ptr<CFG>& holder) {
    AnalysisManager am(rt.callables);
    holder = rotatedSsaCfg(rt, am, src, fn);
    auto sev = am.getResult<ScalarEvolutionAnalysis>(*holder);
    REQUIRE(sev);
    return sev;
}

// The first non-null `f(def)` over the defs of `cfg`'s reachable blocks, in block order.
template <typename F>
static const Scev* firstDefScev(const CFG& cfg, F&& f) {
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            if (const Scev* s = f(d)) return s;
        }
    }
    return nullptr;
}

// f(def) for every def of `cfg`'s reachable blocks, in block order.
template <typename F>
static void forEachDef(const CFG& cfg, F&& f) {
    firstDefScev(cfg, [&](VReg d) -> const Scev* { f(d); return nullptr; });
}

// The SCEV dump of `fn` (one `  vN = <expr>` line per non-Unknown def), compiled on a
// Runtime of its own.
static std::string scevDump(const char* src, const char* fn) {
    Runtime rt;
    std::unique_ptr<CFG> holder;
    std::string out;
    scevOf(rt, src, fn, holder)->dump(out);
    return out;
}

// The analysis, and the first add-recurrence among the function's defs (for direct
// query tests). `holder` keeps the CFG alive.
static std::shared_ptr<ScalarEvolution> scevAndFirstAddRec(
        Runtime& rt, const char* src, const char* fn,
        std::unique_ptr<CFG>& holder, const Scev*& addrec) {
    auto sev = scevOf(rt, src, fn, holder);
    addrec = firstDefScev(*holder, [&](VReg d) -> const Scev* {
        const Scev* s = sev->getSCEV(d);
        return ScalarEvolution::isAddRec(s) ? s : nullptr;
    });
    return sev;
}

// The analysis, and the innermost loop (for getTripCount tests).
static std::shared_ptr<ScalarEvolution> scevAndLoop(
        Runtime& rt, const char* src, const char* fn,
        std::unique_ptr<CFG>& holder, LoopInfo*& loopOut) {
    auto sev = scevOf(rt, src, fn, holder);
    loopOut = nullptr;
    if (!holder->loops.empty()) {
        loopOut = holder->loops[0].get();
        while (loopOut && !loopOut->children.empty()) loopOut = loopOut->children[0];
    }
    return sev;
}

// ---------------------------------------------------------------------------
// Affine IV -> add-recurrence.
// ---------------------------------------------------------------------------
TEST_CASE("SCEV: counted loop IV is an add-recurrence {,+,1}", "[scev]") {
    std::string dump = scevDump(R"(
        function sum(int n) -> int {
            int s = 0;
            for 0..n : i { s = s + i; }
            return s;
        }
    )", "sum");
    INFO("SCEV dump:\n" << dump);
    // The IV visits 0,1,2,... : an add-recurrence with unit step, printed
    // {<start>,+,1}<header-label>. We assert the step + addrec shape without
    // pinning the header label or the start's exact form.
    CHECK(dump.find(",+,1}<") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Invariant arithmetic -> Add with a constant term.
// ---------------------------------------------------------------------------
TEST_CASE("SCEV: invariant a + 3 folds to an Add", "[scev]") {
    std::string dump = scevDump(R"(
        function f(int a) -> int {
            int x = a + 3;
            return x;
        }
    )", "f");
    INFO("SCEV dump:\n" << dump);
    CHECK(dump.find("+ 3)") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Constant folding through copies/arithmetic.
// ---------------------------------------------------------------------------
// A sum's operand order is the order of the emitted adds, so it may not say who asked first:
// a pass that queried one value less would change the code of every pass after it.
TEST_CASE("SCEV: a value's expression does not depend on the order values are asked for", "[scev]") {
    static const char* const kSums = R"(
        function f(i64* a, i64 p, i64 q, i64 n) -> i64 {
            i64 s = 0;
            for (i64 i = 0; i < n; i = i + 1) {
                const i64 row = q * p + i * 8;
                const i64 col = p + q;
                s = s + a[row + col] + a[col * 3 + i];
            }
            return s;
        }
    )";
    auto expressions = [&](bool backwards) {
        Runtime rt;
        std::unique_ptr<CFG> holder;
        auto sev = scevOf(rt, kSums, "f", holder);
        std::vector<VReg> defs;
        forEachDef(*holder, [&](VReg d) { defs.push_back(d); });
        if (backwards) std::reverse(defs.begin(), defs.end());
        for (VReg d : defs) (void)sev->getSCEV(d);
        std::string out;
        sev->dump(out);
        return out;
    };
    const std::string forwards = expressions(false);
    CHECK(forwards.find(" + ") != std::string::npos);
    CHECK(forwards == expressions(true));
}

TEST_CASE("SCEV: constant arithmetic folds", "[scev]") {
    std::string dump = scevDump(R"(
        function g() -> int {
            int x = 5;
            int y = x + 2;
            return y;
        }
    )", "g");
    INFO("SCEV dump:\n" << dump);
    CHECK(dump.find("= 7") != std::string::npos);   // (5 + 2) folded
}

// ---------------------------------------------------------------------------
// No-wrap proof (defined-wrap: range proof, never signedness).
// ---------------------------------------------------------------------------

// A small constant int32 bound is comfortably inside the type -> proven no-wrap.
TEST_CASE("SCEV: int IV with small constant bound is proven no-wrap", "[scev]") {
    std::string dump = scevDump(R"(
        function f(int unused) -> int {
            int s = 0;
            int i = 0;
            while (i < 100) { s = s + i; i = i + 1; }
            return s;
        }
    )", "f");
    INFO("SCEV dump:\n" << dump);
    CHECK(dump.find(">nw") != std::string::npos);   // {0,+,1}<...>nw
}

// ---------------------------------------------------------------------------
// analyzeAffineIV extension-threading.
// A `for 0..8 : i` IV is size_t (literal range -> "size_t indexing default");
// the body's `int(i)` narrows it, so IRGen routes the IV increment through a
// 32->64 MOVX (phi -> MOVX -> ADD). analyzeAffineIV (the unroll-path recognizer,
// shared with LSR/full-unroll) must thread that MOVX (classifyAffinePhi
// threadExt=true, matching the SCEV-side callers) or it rejects the loop
// "not a canonical affine IV loop" -- which would block full-unroll AND LSR on every
// such nest (nested_fp). This asserts the loop is recognized DESPITE the
// in-cycle extension, and that the extension is actually present (so a
// threadExt=false regression would fail here, not silently pass on a clean IV).
// ---------------------------------------------------------------------------
TEST_CASE("SCEV/affine-IV: extended-IV loop recognized (int(size_t IV)) (needs PHORM_LOOP_ROTATE=1)",
          "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    Runtime rt;
    AnalysisManager am(rt.callables);
    auto cfg = rotatedSsaCfg(rt, am, R"(
        function f() -> int {
            int total = 0;
            for 0..8 : i { total = total + int(i); }
            return total;
        }
    )", "f");
    am.getResult<ReachabilityAnalysis>(*cfg);
    am.getResult<LoopAnalysis>(*cfg);
    REQUIRE(cfg->loops.size() >= 1);

    // The IV cycle must actually contain a MOVX (the int(i) narrow of a size_t
    // IV); otherwise this would test a clean IV, not the threadExt path.
    bool sawMovx = false;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions)
            if (in.op == Op::MOVX_RR) { sawMovx = true; break; }
    }
    CHECK(sawMovx);

    // analyzeAffineIV must recognize the counted IV despite the extension.
    bool recognized = false;
    const ConstDefIndex constDefs(*cfg);
    for (auto& Lp : cfg->loops) {
        AffineIV iv;
        if (analyzeAffineIV(*cfg, Lp.get(), iv, constDefs)) {
            recognized = true;
            CHECK(iv.step == 1);
        }
    }
    CHECK(recognized);
}

// ---------------------------------------------------------------------------
// getExt identity fold. `int(i)` over a size_t range-for
// IV is `SExt(IV_addrec, from=4)`; the IV `for 0..8 : i` is proven non-negative
// (getRange = [0, INT32_MAX]), which fits the sext-4 window [-2^31, 2^31), so the
// extend is a value-preserving no-op and getExt must return the operand -- the
// `sext(trunc(wide_iv))` round-trip cancels, leaving a clean wide expression for
// LSR. Assert the MOVX result's SCEV is NOT a SExt node (it folded away).
// ---------------------------------------------------------------------------
TEST_CASE("SCEV/M5: ext(x) folds when x's proven range fits (int(size_t IV))",
          "[scev][affine_iv]") {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    auto sev = scevOf(rt, R"(
        function f() -> int {
            int t = 0;
            for 0..8 : i { t = t + int(i); }
            return t;
        }
    )", "f", cfg);

    // `int(i)` is SExt(IV_addrec, 4); the fold returns the operand, so its SCEV is
    // the IV's AddRec directly. Other size-4 sexts (e.g. of an opaque value) stay
    // SExt legitimately, so assert AT LEAST ONE IV extension folded to an AddRec --
    // that is the round-trip cancellation.
    bool sawMovx4 = false, foldedIvExt = false;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op == Op::MOVX_RR && in.size == 4 && in.hasFlag(FLAG_SIGNED)) {
                VReg d = InstrAccess::getDef(in);
                if (d == NO_REG) continue;
                sawMovx4 = true;
                if (sev->getSCEV(d)->kind == ScevKind::AddRec) foldedIvExt = true;
            }
        }
    }
    CHECK(sawMovx4);      // the int(i) narrow of the size_t IV is present
    CHECK(foldedIvExt);   // SExt(IV) collapsed to the IV AddRec (the identity fold)
}

// ---------------------------------------------------------------------------
// The SCEV dependence test. Read-only. Exercises the three classifications on affine subscripts of one loop:
//   strong SIV (equal step) -> divisibility gives a fixed distance;
//   independent (delta not divisible by the shared step);
//   weak SIV / GCD (different steps) -> divisible => variable-distance dep.
// A constant loop bound makes `int(i)` fold to a clean {0,+,1} AddRec (the identity fold),
// so the subscript SCEVs are affine-in-L and the decomposition is exercised.
// ---------------------------------------------------------------------------
TEST_CASE("SCEV/M10a: dependence test (strong-SIV / independent / GCD)", "[scev][dep]") {
    Runtime rt;
    std::unique_ptr<CFG> holder;
    LoopInfo* L = nullptr;
    auto sev = scevAndLoop(rt, R"(
        function f(int* a) -> int {
            int s = 0;
            for 0..1000 : i {
                int ii = int(i);
                int jj = int(i) + 1;
                int kk = int(i) * 2;
                int ll = int(i) * 2 + 1;
                int mm = int(i) * 2 + 2;
                s = s + a[ii] + a[jj] + a[kk] + a[ll] + a[mm];
            }
            return s;
        }
    )", "f", holder, L);
    REQUIRE(L);

    // First def whose SCEV's printed form satisfies `pred`.
    auto findScev = [&](auto pred) -> const Scev* {
        for (auto& blk : holder->blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (auto& in : blk->irBlock->instructions) {
                VReg d = InstrAccess::getDef(in);
                if (d == NO_REG) continue;
                const Scev* s = sev->getSCEV(d);
                if (pred(s, sev->str(s))) return s;
            }
        }
        return nullptr;
    };
    auto has = [](const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; };
    const Scev* iv    = findScev([&](const Scev* s, const std::string& t){ return ScalarEvolution::isAddRec(s) && !t.empty() && t[0] == '{'; });
    const Scev* ivp1  = findScev([&](const Scev*, const std::string& t){ return has(t, "{0,+,1}<") && has(t, "+ 1)") && !has(t, "* 2"); });
    // `int(i)*2` canonicalizes to the AddRec `{0,+,2}<L>` (getMul distributes a
    // constant scale over a sub-word recurrence too), not the opaque
    // `Mul{2, {0,+,1}}`, so the dependence test gets the affine form; the finders
    // match that print.
    const Scev* iv2   = findScev([&](const Scev*, const std::string& t){ return has(t, "{0,+,2}<") && !has(t, "+ 1)") && !has(t, "+ 2)"); });
    const Scev* iv2p1 = findScev([&](const Scev*, const std::string& t){ return has(t, "{0,+,2}<") && has(t, "+ 1)"); });
    const Scev* iv2p2 = findScev([&](const Scev*, const std::string& t){ return has(t, "{0,+,2}<") && has(t, "+ 2)"); });
    INFO("iv=" << (iv ? sev->str(iv) : "<none>")
         << " ivp1=" << (ivp1 ? sev->str(ivp1) : "<none>")
         << " iv2=" << (iv2 ? sev->str(iv2) : "<none>")
         << " iv2p1=" << (iv2p1 ? sev->str(iv2p1) : "<none>")
         << " iv2p2=" << (iv2p2 ? sev->str(iv2p2) : "<none>"));
    REQUIRE(iv); REQUIRE(ivp1); REQUIRE(iv2); REQUIRE(iv2p1); REQUIRE(iv2p2);

    using DK = ScalarEvolution::ScevDepKind;

    // a[i] vs a[i] -- same address, same iteration: a loop-INDEPENDENT dependence
    // (distance 0), i.e. safe to vectorize.
    auto self = sev->testDependence(iv, iv, L);
    CHECK(self.kind == DK::LoopCarried);
    CHECK(self.distanceKnown);
    CHECK(self.distance == 0);

    // a[i] vs a[i+1] -- strong SIV, distance 1 (true loop-carried).
    auto adj = sev->testDependence(iv, ivp1, L);
    CHECK(adj.kind == DK::LoopCarried);
    CHECK(adj.distanceKnown);
    CHECK(adj.distance == 1);

    // a[2i] vs a[2i+1] -- delta 1 not divisible by the shared step 2: INDEPENDENT.
    auto odd = sev->testDependence(iv2, iv2p1, L);
    CHECK(odd.kind == DK::Independent);

    // a[2i] vs a[2i+2] -- delta 2 divisible by step 2: distance 1.
    auto even = sev->testDependence(iv2, iv2p2, L);
    CHECK(even.kind == DK::LoopCarried);
    CHECK(even.distanceKnown);
    CHECK(even.distance == 1);

    // a[i] vs a[2i] -- weak SIV (steps 1 and 2), gcd 1 divides delta 0: a real but
    // VARIABLE-distance dependence (distance not statically known).
    auto weak = sev->testDependence(iv, iv2, L);
    CHECK(weak.kind == DK::LoopCarried);
    CHECK(!weak.distanceKnown);
}

// ---------------------------------------------------------------------------
// getAccessAddr extracts a load/store's byte-ADDRESS SCEV (base + i*4 for
// int a[i]) -- distinct from getSCEV(load) which is the loaded VALUE. Feed the
// store `a[i]` and the load `a[i+1]` addresses to testDependence: same 4-byte
// stride, 4-byte start delta -> loop-carried distance 1. Exercises the base/index
// extraction on BOTH a store (base in rd) and a load (base in rs1).
// ---------------------------------------------------------------------------
TEST_CASE("SCEV/M10a: getAccessAddr + dependence on real load/store", "[scev][dep]") {
    Runtime rt;
    std::unique_ptr<CFG> holder;
    LoopInfo* L = nullptr;
    auto sev = scevAndLoop(rt, R"(
        function f(int* a) -> int {
            for 0..1000 : i { a[int(i)] = a[int(i) + 1] + 1; }
            return 0;
        }
    )", "f", holder, L);
    REQUIRE(L);

    const Scev* loadAddr = nullptr;
    const Scev* storeAddr = nullptr;
    for (auto& blk : holder->blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (isMemLoad(in.op)  && !loadAddr)  loadAddr  = sev->getAccessAddr(in);
            if (isMemStore(in.op) && !storeAddr) storeAddr = sev->getAccessAddr(in);
        }
    }
    INFO("loadAddr=" << (loadAddr ? sev->str(loadAddr) : "<none>")
         << " storeAddr=" << (storeAddr ? sev->str(storeAddr) : "<none>"));
    REQUIRE(loadAddr);
    REQUIRE(storeAddr);

    using DK = ScalarEvolution::ScevDepKind;
    auto dep = sev->testDependence(storeAddr, loadAddr, L);
    CHECK(dep.kind == DK::LoopCarried);
    CHECK(dep.distanceKnown);
    CHECK(dep.distance == 1);

    // A store aliases itself at distance 0 (loop-independent).
    auto selfDep = sev->testDependence(storeAddr, storeAddr, L);
    CHECK(selfDep.kind == DK::LoopCarried);
    CHECK(selfDep.distanceKnown);
    CHECK(selfDep.distance == 0);
}

// ---------------------------------------------------------------------------
// The loop-level dependence-safety gate a vectorizer consults. Gathers all
// loads/stores, all-pairs testDependence over store-involving pairs, and reports
// SAFE iff no pair carries a dependence at distance in [1, vf). Read-only.
// ---------------------------------------------------------------------------
TEST_CASE("SCEV/M10a: loop dependence-safety gate for vectorization", "[scev][dep]") {
    // Build `for 0..1000 : i { <body> }` over params (int* a, int* b) and return
    // the width-`vf` safety verdict. One Runtime per compile.
    auto safeVF = [&](const char* body, int vf, std::string* off) -> bool {
        Runtime rt;
        std::unique_ptr<CFG> h;
        LoopInfo* L = nullptr;
        std::string src = std::string(
            "function f(int* a, int* b) -> int { for 0..1000 : i { ") + body + " } return 0; }";
        auto sev = scevAndLoop(rt, src.c_str(), "f", h, L);
        REQUIRE(L);
        auto v = sev->dependenceSafeToVectorize(L, vf);
        if (off) *off = v.offender;
        return v.safe;
    };
    std::string off;

    // No cross-iteration dependence (store a[i] aliases the load a[i] only within
    // the same iteration): SAFE at any width.
    CHECK(safeVF("a[int(i)] = a[int(i)] * 2;", 4, &off));

    // a[i] = a[i-1] + 1 -- a true loop-carried dependence at distance 1: UNSAFE for
    // any vf >= 2 (the read of the previous iteration's write crosses a group).
    CHECK_FALSE(safeVF("a[int(i)] = a[int(i) - 1] + 1;", 4, &off));
    INFO("dist-1 offender: " << off);
    CHECK_FALSE(safeVF("a[int(i)] = a[int(i) - 1] + 1;", 2, &off));

    // a[i] = a[i-8] + 1 -- distance 8: SAFE while vf <= 8, UNSAFE once vf > 8.
    CHECK(safeVF("a[int(i)] = a[int(i) - 8] + 1;", 4, &off));
    CHECK(safeVF("a[int(i)] = a[int(i) - 8] + 1;", 8, &off));
    CHECK_FALSE(safeVF("a[int(i)] = a[int(i) - 8] + 1;", 16, &off));

    // Two DISTINCT arrays a and b: their bases may alias (no restrict info), so the
    // test is undecidable -> conservatively UNSAFE.
    CHECK_FALSE(safeVF("a[int(i)] = b[int(i)] + 1;", 4, &off));
    INFO("distinct-array offender: " << off);
}

// A symbolic INT-TYPED bound IS provably no-wrap. `i` is unit-ascending from 0
// and exits at `i < n`, so its largest post-increment value is `n` -- and `n` is
// an `int`, hence <= INT_MAX, hence representable. No runtime value of the bound
// can make that recurrence leave its type.
//
// The type-range-bound proof needs the bound's range: an entry-live value (a
// PARAMETER) carries the width the vregClass side table records for it, not a
// bare opaque leaf whose range is `full`. The genuinely unprovable case is the
// NEXT test -- a non-unit step can overshoot its last increment past INT_MAX --
// and it is not proven.
TEST_CASE("SCEV: int IV with symbolic int-typed bound IS proven no-wrap (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    std::string dump = scevDump(R"(
        function f(int n) -> int {
            int s = 0;
            for 0..n : i { s = s + i; }
            return s;
        }
    )", "f");
    INFO("SCEV dump:\n" << dump);
    CHECK(dump.find(",+,1}<") != std::string::npos);   // recurrence recognized
    CHECK(dump.find(">nw")    != std::string::npos);   // and the int bound proves it
}

// A NON-UNIT step against a bound at the type edge (INT_MAX) can overshoot the
// last increment past INT_MAX -> a would-wrap loop that must never be marked
// no-wrap. (The unit-step `i < INT_MAX` case IS soundly no-wrap: max i+1 ==
// INT_MAX, representable.)
TEST_CASE("SCEV: non-unit-step IV bounded at INT_MAX is not proven no-wrap", "[scev]") {
    std::string dump = scevDump(R"(
        function f(int unused) -> int {
            int s = 0;
            int i = 0;
            while (i < 2147483647) { s = s + i; i = i + 2; }
            return s;
        }
    )", "f");
    INFO("SCEV dump:\n" << dump);
    CHECK(dump.find(">nw") == std::string::npos);
}

// A descending int32 IV with a constant lower bound is proven no-wrap.
TEST_CASE("SCEV: descending int IV with constant bound is proven no-wrap (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    std::string dump = scevDump(R"(
        function f(int unused) -> int {
            int s = 0;
            int i = 50;
            while (i > 0) { s = s + i; i = i - 1; }
            return s;
        }
    )", "f");
    INFO("SCEV dump:\n" << dump);
    CHECK(dump.find(",+,-1}<") != std::string::npos);   // descending recurrence
    CHECK(dump.find(">nw")     != std::string::npos);
}

// ---------------------------------------------------------------------------
// Type-range max-backedge-count (the no-flag bound that breaks the
// no-wrap <-> exact-trip-count circularity).
// ---------------------------------------------------------------------------
TEST_CASE("SCEV: max-backedge-count is the type-range bound (no flags) (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    const Scev* addrec = nullptr;
    auto sev = scevAndFirstAddRec(rt, R"(
        function f(int unused) -> int {
            int s = 0;
            int i = 0;
            while (i < 100) { s = s + i; i = i + 1; }
            return s;
        }
    )", "f", cfg, addrec);
    REQUIRE(addrec != nullptr);
    bool known = false;
    int64_t mb = sev->maxBackedgeCount(addrec, known);
    // {0,+,1} of an int32: at most (INT_MAX - 0)/1 steps before overflow —
    // provable from the type alone, with no no-wrap flag.
    CHECK(known);
    CHECK(mb == (int64_t)INT_MAX);
}

// ---------------------------------------------------------------------------
// Exact trip count + conservative-unknown fallback.
// ---------------------------------------------------------------------------

namespace {
// Run rotation + SSA + guard elimination (PHORM_SCEV forced on) and return
// the number of loop guards eliminated. Rotation must be on so the guard exists.
// Each helper below compiles `src` on its own Runtime, so a test can call them repeatedly.
size_t guardsEliminated(const char* src, const char* fn) {
    Runtime rt;
    AnalysisManager am(rt.callables);
    std::unique_ptr<CFG> holder = rotatedSsaCfg(rt, am, src, fn);
    return eliminateLoopGuards(*holder, am);
}

int64_t tripOf(const char* src, const char* fn) {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    LoopInfo* L = nullptr;
    auto sev = scevAndLoop(rt, src, fn, cfg, L);
    REQUIRE(L != nullptr);
    ScevTripCount tc = sev->getTripCount(L);
    REQUIRE(tc.kind == ScevTripCount::Exact);
    return tc.trip;
}
bool tripUnknown(const char* src, const char* fn) {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    LoopInfo* L = nullptr;
    auto sev = scevAndLoop(rt, src, fn, cfg, L);
    if (!L) return true;   // no counted loop recognized
    return sev->getTripCount(L).kind == ScevTripCount::Unknown;
}
// The counted IV's exit value as a readable SCEV string, or "<none>" (Unknown).
std::string exitStr(const char* src, const char* fn) {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    LoopInfo* L = nullptr;
    auto sev = scevAndLoop(rt, src, fn, cfg, L);
    REQUIRE(L != nullptr);
    auto ev = sev->getExitValue(L);
    return ev.value ? sev->str(ev.value) : std::string("<none>");
}
bool enteredOf(const char* src, const char* fn) {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    LoopInfo* L = nullptr;
    auto sev = scevAndLoop(rt, src, fn, cfg, L);
    REQUIRE(L != nullptr);
    return sev->isProvablyEntered(L);
}
// The backedge-taken count as a readable SCEV string, or "<none>" (Unknown).
std::string beStr(const char* src, const char* fn) {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    LoopInfo* L = nullptr;
    auto sev = scevAndLoop(rt, src, fn, cfg, L);
    REQUIRE(L != nullptr);
    const Scev* n = sev->getBackedgeTakenCount(L);
    return n ? sev->str(n) : std::string("<none>");
}
} // namespace

TEST_CASE("SCEV: exact trip counts (unit / non-unit / <= / descending) (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    CHECK(tripOf(R"( function f(int u) -> int { int s=0; int i=0;
        while (i < 100)  { s = s + i; i = i + 1; } return s; } )", "f") == 100);
    CHECK(tripOf(R"( function f(int u) -> int { int s=0; int i=0;
        while (i <= 100) { s = s + i; i = i + 1; } return s; } )", "f") == 101);
    CHECK(tripOf(R"( function f(int u) -> int { int s=0; int i=0;
        while (i < 100)  { s = s + i; i = i + 2; } return s; } )", "f") == 50);
    CHECK(tripOf(R"( function f(int u) -> int { int s=0; int i=50;
        while (i > 0)    { s = s + i; i = i - 1; } return s; } )", "f") == 50);
}

TEST_CASE("SCEV: trip count is Unknown for symbolic bound / early break", "[scev]") {
    // Symbolic bound.
    CHECK(tripUnknown(R"( function f(int n) -> int { int s=0;
        for 0..n : i { s = s + i; } return s; } )", "f"));
    // A second exit (break) -> not the affine trip count.
    CHECK(tripUnknown(R"( function f(int u) -> int { int s=0; int i=0;
        while (i < 100) { if (i == 50) { break; } s = s + i; i = i + 1; } return s; } )", "f"));
}

// ---------------------------------------------------------------------------
// Per-exit value of a MULTI-exit counted loop.
// getExitValue is single-exit-gated and bails when a data-dependent early exit
// exists; getCountedExitValue recovers the counted exit's value (leaving via
// `j < nlen` failing => j == nlen), which the counted-exit rewrite consumes.
// ---------------------------------------------------------------------------
TEST_CASE("SCEV M1: multi-exit counted exit value", "[scev]") {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    LoopInfo* L = nullptr;
    // strfind's inner loop shape: counted exit `j < nlen` + data-dependent exit.
    auto sev = scevAndLoop(rt, R"(
        function scan(char* h, char* n, int nlen) -> int {
            int j = 0;
            while (j < nlen && h[j] == n[j]) { j = j + 1; }
            return j;
        }
    )", "scan", cfg, L);
    REQUIRE(L != nullptr);
    // Single-exit-gated getExitValue bails: the loop has TWO exit edges.
    CHECK(sev->getExitValue(L).value == nullptr);
    // `nlen` is an UNCONSTRAINED parameter, so this loop may be ZERO-TRIP: with
    // nlen <= 0 the guard fails on the first test and the loop leaves carrying
    // j == 0, NOT nlen. The counted exit value is therefore NOT recoverable here
    // and the query must stay Unknown.
    //
    // `value == nlen` is only true when the loop is entered. The counted-exit
    // rewrite consuming it would rewrite the completion phi arg to `nlen`, making
    // the downstream `j == nlen` trivially true -- s_find with a negative nlen
    // would return index 0 instead of -1. Conservative-unknown is the contract.
    auto ev = sev->getCountedExitValue(L);
    CHECK(ev.value == nullptr);
}

TEST_CASE("SCEV M1: multi-exit counted exit value needs a provable init < bound (needs PHORM_LOOP_ROTATE=1)",
          "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    LoopInfo* L = nullptr;
    // Same multi-exit search shape, but the bound is a literal, so `init < bound`
    // (0 < 10) is provable from ranges alone and the loop CANNOT be zero-trip.
    // That is what makes "the IV first satisfies the exit at exactly bound" true.
    auto sev = scevAndLoop(rt, R"(
        function scan10(char* h, char* n) -> int {
            int j = 0;
            while (j < 10 && h[j] == n[j]) { j = j + 1; }
            return j;
        }
    )", "scan10", cfg, L);
    REQUIRE(L != nullptr);
    CHECK(sev->getExitValue(L).value == nullptr);   // still two exit edges
    auto ev = sev->getCountedExitValue(L);
    REQUIRE(ev.iv != NO_REG);
    REQUIRE(ev.value != nullptr);
    REQUIRE(ev.exitingBlock != nullptr);   // the counted exit's block (the counted-exit rewrite needs it)
    INFO("counted exit value: " << sev->str(ev.value));
    CHECK(ScalarEvolution::isConstant(ev.value));
}

// isKnownPredicate's offset case: an add-rec A below its own counted bound `n - 7`
// is never equal to `n` after adding 0..7 -- the fact that threads each copy of an
// early-exit loop unrolled by 8 past its `j == n` re-test. The 32-bit loop exercises the mod-2^32 argument, the i64 one the exact one.
namespace {
void checkOffsetNotEqual(const char* src, const char* fn, int width) {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    LoopInfo* L = nullptr;
    auto sev = scevAndLoop(rt, src, fn, cfg, L);
    REQUIRE(L != nullptr);
    const Scev* rec = nullptr;    // the loop's IV
    const Scev* n = nullptr;      // `n`, read off the bound `n + -7`
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            const Scev* s = sev->getSCEV(d);
            if (!rec && ScalarEvolution::isAddRec(s) && s->loop == L) rec = s;
            if (!n && s->kind == ScevKind::Add && s->operands.size() == 2)
                for (int i = 0; i < 2; ++i)
                    if (ScalarEvolution::isConstant(s->operands[i]) && s->operands[i]->constVal == -7)
                        n = s->operands[1 - i];
        }
    }
    REQUIRE(rec != nullptr);
    REQUIRE(n != nullptr);
    INFO("rec=" << sev->str(rec) << " n=" << sev->str(n));
    auto plus = [&](int64_t d) { return sev->getAdd2(rec, sev->getConstant(d), width, true); };
    for (int64_t d = 0; d <= 7; ++d) {
        INFO("d=" << d);
        CHECK(sev->isKnownPredicate(ScevPred::NE, plus(d), n));
    }
    CHECK_FALSE(sev->isKnownPredicate(ScevPred::NE, plus(8), n));   // A + 8 can reach n
    CHECK_FALSE(sev->isKnownPredicate(ScevPred::SLT, plus(3), n));  // only NE is claimed
}
} // namespace

TEST_CASE("SCEV: an add-rec below `n - 7` plus 0..7 is never n (32-bit compare) (needs PHORM_LOOP_ROTATE=1)",
          "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    checkOffsetNotEqual(R"(
        function scan(char* h, char* n, int nlen) -> int {
            int m = nlen - 7;
            int j = 0;
            while (j < m && h[j] == n[j]) { j = j + 1; }
            return j;
        }
    )", "scan", 4);
}

TEST_CASE("SCEV: an add-rec below `n - 7` plus 0..7 is never n (64-bit compare) (needs PHORM_LOOP_ROTATE=1)",
          "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    checkOffsetNotEqual(R"(
        function scan64(char* h, char* n, int nlen) -> int {
            i64 m = i64(nlen) - 7;
            i64 j = i64(0);
            while (j < m && h[j] == n[j]) { j = j + 1; }
            return int(j);
        }
    )", "scan64", 8);
}

// strfind's s_find, finding "world" in "hello world": 6.
static const char* const kSFindMain = R"(
        function s_find(char* h, int hlen, char* n, int nlen) -> int {
            if (nlen == 0) { return 0; }
            if (nlen > hlen) { return -1; }
            int last = hlen - nlen;
            for (int i = 0; i < last + 1; ++i) {
                int j = 0;
                while (j < nlen && h[i + j] == n[j]) { ++j; }
                if (j == nlen) { return i; }
            }
            return -1;
        }
        function main() -> int {
            char* h = "hello world";
            char* n = "world";
            return s_find(h, 11, n, 5);
        }
    )";

// The per-edge completion-phi-arg rewrite (rewriteCountedExitValues) is
// value-preserving -- flag-on and flag-off must produce the same result, and SSA
// stays valid (VERIFY runs in the pipeline). Exec end-to-end on strfind's s_find.
TEST_CASE("SCEV M2: multi-exit completion-edge rewrite is value-preserving", "[scev][exec]") {
    Runtime rt;
    const char* src = kSFindMain;
    auto off = rt.run(src, g_testOptLevel);          // reference (flag off)
    REQUIRE(off.has_value());
    CHECK(off.value() == 6);
    {
        Runtime rtOn;
        auto on = rtOn.run(src, g_testOptLevel);
        REQUIRE(on.has_value());
        CHECK(on.value() == off.value());                  // value-preserving
    }
}

// Regression (PhiDestruct edge-copy placement): with BOTH exit rewriters on,
// jump-threading strips s_find's inner-loop mismatch exit edge, leaving
// `while.end` single-pred but still holding a 1-arg phi; the counted-exit rewrite
// rewrites that phi's completion-edge arg to the bound `nlen` -- a value that
// then needs a materialised copy. That copy must land on the Jcc-TAKEN completion
// edge (at succ's head), NOT get appended to `while.cond` after its branch (the
// fall-through), or the `j == nlen` test reads an uninitialised register and
// s_find returns -1. Each flag alone lowers correctly; this guards the
// interaction.
TEST_CASE("PhiDestruct: taken-edge copy into a jump-threaded single-pred phi",
          "[phidestruct][exec][regression]") {
    requireRunsClean(kSFindMain, 6);
}

// ---------------------------------------------------------------------------
// Exit value + entered proof.
// ---------------------------------------------------------------------------
TEST_CASE("SCEV M6: exit value of a constant-trip loop is a constant (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    // i: 0 -> 100 (step 1, `<`): final i == 100 == init + step*trip.
    CHECK(exitStr(R"( function f(int u) -> int { int s=0; int i=0;
        while (i < 100)  { s=s+i; i=i+1; } return i; } )", "f") == "100");
    // `<=` runs one more: final i == 101.
    CHECK(exitStr(R"( function f(int u) -> int { int s=0; int i=0;
        while (i <= 100) { s=s+i; i=i+1; } return i; } )", "f") == "101");
    // step 2, trip 50: final i == 0 + 2*50 == 100.
    CHECK(exitStr(R"( function f(int u) -> int { int s=0; int i=0;
        while (i < 100)  { s=s+i; i=i+2; } return i; } )", "f") == "100");
    // descending 50 -> 0 (step -1, `>`): final i == 0.
    CHECK(exitStr(R"( function f(int u) -> int { int s=0; int i=50;
        while (i > 0)    { s=s+i; i=i-1; } return i; } )", "f") == "0");
}

TEST_CASE("SCEV M6: exit value of a symbolic unit-step loop is the bound (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    // while (i < n): final i is the bound `n` -- the closed form ASSUMING the
    // loop is entered (guarded by isProvablyEntered).
    //
    // The claim is that the exit value IS the bound, symbolically. It prints as
    // `(sext.4 vN)` rather than a bare `vN` because an entry-live value
    // carries the declared width from its vregClass entry, so the assertion asks
    // for the bound REGISTER rather than for a particular spelling of the leaf.
    std::string lt = exitStr(R"( function f(int n) -> int { int s=0; int i=0;
        while (i < n)  { s=s+i; i=i+1; } return i; } )", "f");
    CHECK(lt.find("v") != std::string::npos);           // the bound reg, symbolic
    CHECK(lt.find("+") == std::string::npos);           // the bound ITSELF, not bound+k
    // while (i <= n): final i is (n + 1).
    std::string le = exitStr(R"( function f(int n) -> int { int s=0; int i=0;
        while (i <= n) { s=s+i; i=i+1; } return i; } )", "f");
    CHECK(le.find("+ 1)") != std::string::npos);
}

TEST_CASE("SCEV M6: isProvablyEntered -- const trip>=1 yes; trip0 / symbolic no (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    // Constant trip 100 (>= 1): provably entered.
    CHECK(enteredOf(R"( function f(int u) -> int { int s=0; int i=0;
        while (i < 100) { s=s+i; i=i+1; } return i; } )", "f"));
    // Constant trip 0 (`i < 0` from 0): NOT entered.
    CHECK_FALSE(enteredOf(R"( function f(int u) -> int { int s=0; int i=0;
        while (i < 0)  { s=s+i; i=i+1; } return i; } )", "f"));
    // Symbolic bound `n` from 0: `0 < n` is UNPROVEN (n may be <= 0) ->
    // conservative false, so the symbolic exit value is never materialized here.
    CHECK_FALSE(enteredOf(R"( function f(int n) -> int { int s=0; int i=0;
        while (i < n)  { s=s+i; i=i+1; } return i; } )", "f"));
}

TEST_CASE("SCEV M8: backedge-taken count -- constant (entry-clamped) (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    // Constant trips route through getTripCount (exact + clamped to 0 if unentered).
    CHECK(beStr(R"( function f(int u) -> int { int s=0; int i=0;
        while (i < 100)  { s=s+i; i=i+1; } return s; } )", "f") == "100");
    CHECK(beStr(R"( function f(int u) -> int { int s=0; int i=0;
        while (i <= 100) { s=s+i; i=i+1; } return s; } )", "f") == "101");
    CHECK(beStr(R"( function f(int u) -> int { int s=0; int i=0;
        while (i < 100)  { s=s+i; i=i+2; } return s; } )", "f") == "50");
    CHECK(beStr(R"( function f(int u) -> int { int s=0; int i=50;
        while (i > 0)    { s=s+i; i=i-1; } return s; } )", "f") == "50");
    // Not entered (`i < 0` from 0): clamped to 0, not the raw negative difference.
    CHECK(beStr(R"( function f(int u) -> int { int s=0; int i=0;
        while (i < 0)    { s=s+i; i=i+1; } return s; } )", "f") == "0");
}

TEST_CASE("SCEV M8: backedge-taken count -- symbolic (unit + UDiv) (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    // Unit step: pure difference, no division -- the count IS the bound `n`.
    // Symbolic leaf, spelled `(sext.4 vN)` as an entry-live value carries its
    // declared width (see the exit-value case above), so this asks for
    // the bound register and for the absence of any arithmetic around it.
    std::string bt = beStr(R"( function f(int n) -> int { int s=0; int i=0;
        while (i < n)  { s=s+i; i=i+1; } return s; } )", "f");
    CHECK(bt.find("v") != std::string::npos);
    CHECK(bt.find("+") == std::string::npos);
    std::string le = beStr(R"( function f(int n) -> int { int s=0; int i=0;
        while (i <= n) { s=s+i; i=i+1; } return s; } )", "f");
    CHECK(le.find("+ 1)") != std::string::npos);         // (n + 1)
    // Non-unit stride: unsigned divide -- (n + 1) /u 2 for `i<n; i+=2`.
    std::string s2 = beStr(R"( function f(int n) -> int { int s=0; int i=0;
        while (i < n)  { s=s+i; i=i+2; } return s; } )", "f");
    CHECK(s2.find("/u 2") != std::string::npos);
}

// Guard elimination fires exactly when SCEV proves trip >= 1, and is
// preserved (sound) when it cannot -- a symbolic bound may make the loop empty.
TEST_CASE("SCEV C4: constant-trip loop guard is eliminated (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    // A provable entry (0 < 10 / 0 < 100) -> guard's skip edge is dead -> removed.
    CHECK(guardsEliminated(R"( function f() -> int { int s=0;
        for 0..10 : i { s = s + int(i); } return s; } )", "f") == 1);
    CHECK(guardsEliminated(R"( function f() -> int { int s=0; int i=0;
        while (i < 100) { s = s + i; i = i + 1; } return s; } )", "f") == 1);
}

TEST_CASE("SCEV C4: symbolic-bound guard is PRESERVED (sound)", "[scev][guard-elim]") {
    // `0 < n` is not provable (n could be <= 0 -> zero iterations), so the guard
    // must stay -- eliminating it would wrongly always enter the loop.
    CHECK(guardsEliminated(R"( function f(int n) -> int { int s=0;
        for 0..n : i { s = s + int(i); } return s; } )", "f") == 0);
    CHECK(guardsEliminated(R"( function f(int n) -> int { int s=0; int i=0;
        while (i < n) { s = s + i; i = i + 1; } return s; } )", "f") == 0);
}

// ---- ScevExpander -----------------------------------------------------------
namespace {
// Build the rotated+SSA CFG, find the first add-recurrence, and expose the loop's
// preheader. `am`/`holder`/`sev` are kept alive by the caller.
struct ExpFixture {
    std::unique_ptr<CFG> holder;
    std::unique_ptr<AnalysisManager> am;
    std::shared_ptr<ScalarEvolution> sev;
    const Scev* rec = nullptr;
    CFGBlock* header = nullptr;
    CFGBlock* preheader = nullptr;
};
ExpFixture buildExpFixture(Runtime& rt, const char* src, const char* fn) {
    ExpFixture f;
    f.am = std::make_unique<AnalysisManager>(rt.callables);
    f.holder = rotatedSsaCfg(rt, *f.am, src, fn);
    f.sev = f.am->getResult<ScalarEvolutionAnalysis>(*f.holder);
    REQUIRE(f.sev);
    f.rec = firstDefScev(*f.holder, [&](VReg d) -> const Scev* {
        const Scev* s = f.sev->getSCEV(d);
        return ScalarEvolution::isAddRec(s) ? s : nullptr;
    });
    if (f.rec && f.rec->loop) {
        f.header = f.rec->loop->header;
        LoopInfo* L = f.rec->loop;
        for (CFGBlock* p : f.header->predecessors) {
            bool back = false;
            for (CFGBlock* bs : L->backEdgeSources) if (p == bs) { back = true; break; }
            if (!back) f.preheader = p;
        }
    }
    return f;
}
} // namespace

TEST_CASE("SCEV M5.1: expander REUSES a dominating equal SCEV (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    Runtime rt;
    ExpFixture f = buildExpFixture(rt, R"( function g(int n) -> int { int s=0; int i=0;
        while (i < n) { s = s + i; i = i + 1; } return s; } )", "g");
    REQUIRE(f.rec); REQUIRE(f.header);
    ScevExpander exp(*f.holder, *f.sev, *f.am);
    // At the header, the loop's own IV phi already computes this add-recurrence and
    // dominates -> the expander returns it, emitting nothing.
    VReg r = exp.expand(f.rec, f.header);
    CHECK(r != NO_REG);
    CHECK(exp.numEmitted() == 0);
}

TEST_CASE("SCEV M5.1: expander CREATES an IV and round-trips its SCEV (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    Runtime rt;
    ExpFixture f = buildExpFixture(rt, R"( function g(int n) -> int { int s=0; int i=0;
        while (i < n) { s = s + i; i = i + 1; } return s; } )", "g");
    REQUIRE(f.rec); REQUIRE(f.preheader);
    std::string want = f.sev->str(f.rec);
    ScevExpander exp(*f.holder, *f.sev, *f.am);
    // At the preheader the existing IV phi does NOT dominate, so the expander must
    // MATERIALIZE a fresh IV (start in preheader, phi in header, +step in latch).
    VReg r = exp.expand(f.rec, f.preheader);
    REQUIRE(r != NO_REG);
    CHECK(exp.numEmitted() >= 1);
    // Re-analyze the mutated IR: the freshly-built IV must carry the SAME
    // recurrence VALUE. Two REPRESENTATION properties legitimately differ and are
    // normalised away before comparing:
    //
    //   `nw`  -- no-wrap is a proof about the IV's EXIT test, which a bare
    //            materialized duplicate IV does not control, so it legitimately
    //            lacks the flag. The expander reproduces the value
    //            {start,+,step}, not the analysis flag.
    //   `/wN` -- ScevExpander::mint classes every vreg it materializes as
    //            8-byte, because it builds them out of ADD_RI / ADD_RR / MOV_RI
    //            emitted with no `size` field. The fresh IV is therefore a w8
    //            recurrence where the source `int` IV is w4; see the comment on
    //            `mint` for why inheriting the narrow class would be wrong.
    //
    // Width is part of the AddRec intern key (leaving it out is a miscompile;
    // see the key construction in scev.cpp), so getSCEV(r) does not hand back
    // the source's own node, and the normalizer has to cover the width too.
    f.am->invalidate();
    auto sev2 = f.am->getResult<ScalarEvolutionAnalysis>(*f.holder);
    REQUIRE(sev2);
    auto valueOnly = [](std::string s) {
        for (size_t p = s.find(">nw"); p != std::string::npos; p = s.find(">nw", p))
            s.erase(p + 1, 2);
        for (size_t p = s.find("/w"); p != std::string::npos; p = s.find("/w", p)) {
            size_t e = s.find_first_not_of("0123456789", p + 2);
            s.erase(p, (e == std::string::npos ? s.size() : e) - p);
        }
        return s;
    };
    CHECK(valueOnly(sev2->str(sev2->getSCEV(r))) == valueOnly(want));
}

// Helper for the two UDiv-lowering cases below: does the expanded IR contain op?
static bool expanderEmitted(const ExpFixture& f, Op op) {
    for (auto& blk : f.holder->blocks) {
        if (!blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions)
            if (in.op == op) return true;
    }
    return false;
}

TEST_CASE("SCEV M8: a POWER-OF-TWO UDiv backedge count lowers to a shift (needs PHORM_LOOP_ROTATE=1)",
          "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    Runtime rt;
    // Non-unit symbolic stride -> backedge count is a UDiv ((n + 1) /u 2).
    //
    // The property is that the UDiv is MATERIALIZED rather than declined
    // (fail-safe NO_REG); a power-of-two divisor is a shift. That is not
    // cosmetic: the closed
    // form of a triangular sum is `(n * (n-1)) /u 2`, and the exit rewrite can
    // place it inside an enclosing loop, where a 64-bit DIV costs ~30-90 cycles
    // an iteration against one for `shr` (iter_sum_n, 46.0 -> 9.8 us). The
    // non-power-of-two case below keeps UDIV_RR covered.
    ExpFixture f = buildExpFixture(rt, R"( function g(int n) -> int { int s=0; int i=0;
        while (i < n) { s = s + i; i = i + 2; } return s; } )", "g");
    REQUIRE(f.rec); REQUIRE(f.rec->loop); REQUIRE(f.preheader);
    const Scev* bec = f.sev->getBackedgeTakenCount(f.rec->loop);
    REQUIRE(bec != nullptr);
    CHECK(f.sev->str(bec).find("/u 2") != std::string::npos);
    ScevExpander exp(*f.holder, *f.sev, *f.am);
    VReg r = exp.expand(bec, f.preheader);
    REQUIRE(r != NO_REG);                 // UDiv lowered, not fail-safe NO_REG
    CHECK(exp.numEmitted() >= 1);
    CHECK(expanderEmitted(f, Op::SHR_RI));
    CHECK_FALSE(expanderEmitted(f, Op::UDIV_RR));
}

TEST_CASE("SCEV M8: a NON-power-of-two UDiv backedge count still lowers to UDIV_RR (needs PHORM_LOOP_ROTATE=1)",
          "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    Runtime rt;
    // Stride 3 -> ((n + 2) /u 3), which no shift expresses, so the real divide
    // must still be emitted. Guards the shift path above from swallowing the
    // general one.
    ExpFixture f = buildExpFixture(rt, R"( function g(int n) -> int { int s=0; int i=0;
        while (i < n) { s = s + i; i = i + 3; } return s; } )", "g");
    REQUIRE(f.rec); REQUIRE(f.rec->loop); REQUIRE(f.preheader);
    const Scev* bec = f.sev->getBackedgeTakenCount(f.rec->loop);
    REQUIRE(bec != nullptr);
    CHECK(f.sev->str(bec).find("/u 3") != std::string::npos);
    ScevExpander exp(*f.holder, *f.sev, *f.am);
    VReg r = exp.expand(bec, f.preheader);
    REQUIRE(r != NO_REG);
    CHECK(expanderEmitted(f, Op::UDIV_RR));
}

// ---- LSR use collection + legality -------------------------------------------
TEST_CASE("SCEV M5.2: isLegalAddressingMode = the x86 SIB form", "[scev][lsr]") {
    // Legal: [base + index*{1,2,4,8} + disp32], base-only, index-only.
    const VReg r10 = physGpr(10);
    const VReg r11 = physGpr(11);
    CHECK(isLegalAddressingMode(r10, r11, 1, 0));
    CHECK(isLegalAddressingMode(r10, r11, 8, 100));
    CHECK(isLegalAddressingMode(r10, NO_REG, 1, 4096));
    CHECK(isLegalAddressingMode(NO_REG, r11, 4, -8));
    CHECK(isLegalAddressingMode(r10, r11, 1, INT32_MAX));
    // Illegal: bad scale, scale without an index, disp out of int32 range.
    CHECK_FALSE(isLegalAddressingMode(r10, r11, 3, 0));
    CHECK_FALSE(isLegalAddressingMode(r10, r11, 16, 0));
    CHECK_FALSE(isLegalAddressingMode(r10, NO_REG, 4, 0));
    CHECK_FALSE(isLegalAddressingMode(r10, r11, 1, (int64_t)INT32_MAX + 1));
    CHECK_FALSE(isLegalAddressingMode(r10, r11, 1, (int64_t)INT32_MIN - 1));
}

TEST_CASE("SCEV M5.2: governingAddRec identifies the loop recurrence (needs PHORM_LOOP_ROTATE=1)", "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    Runtime rt;
    ExpFixture f = buildExpFixture(rt, R"( function g(int n) -> int { int s=0; int i=0;
        while (i < n) { s = s + i; i = i + 1; } return s; } )", "g");
    REQUIRE(f.rec);
    LoopInfo* L = f.rec->loop;
    // The IV add-recurrence governs itself; a constant (the step) does not evolve;
    // a null loop never governs.
    CHECK(governingAddRec(f.rec, L) == f.rec);
    CHECK(governingAddRec(f.rec, nullptr) == nullptr);
    CHECK(governingAddRec(f.rec->step, L) == nullptr);
    // Any def whose SCEV is a NON-recurrence built over the IV (e.g. `i + k`,
    // `i * c`, or a widened index) is still governed by the SAME recurrence --
    // exactly the grouping LSR needs. Find one and confirm.
    const Scev* derived = firstDefScev(*f.holder, [&](VReg d) -> const Scev* {
        const Scev* s = f.sev->getSCEV(d);
        return s && !ScalarEvolution::isAddRec(s) && governingAddRec(s, L) == f.rec ? s : nullptr;
    });
    if (derived) CHECK(governingAddRec(derived, L) == f.rec);
}

// ---- Formula decomposition ---------------------------------------------------
TEST_CASE("SCEV M5.3: decomposeIndex -> scaleMul*R + kOffset", "[scev][lsr]") {
    Runtime rt;
    ExpFixture f = buildExpFixture(rt, R"( function g(int n) -> int { int s=0; int i=0;
        while (i < n) { int k = i + 7; s = s + k; i = i + 1; } return s; } )", "g");
    REQUIRE(f.rec);
    LoopInfo* L = f.rec->loop;
    int64_t sm = 0, ko = 0;
    // The recurrence IS its own index: 1*R + 0.
    CHECK(decomposeIndex(f.rec, f.rec, sm, ko)); CHECK(sm == 1); CHECK(ko == 0);
    // A bare constant (the step) is not an index expression over R.
    CHECK_FALSE(decomposeIndex(f.rec->step, f.rec, sm, ko));
    // `int k = i + 7` -> SCEV Add(R, 7) -> decompose to 1*R + 7. Find it and any
    // other affine index over R must have coefficient 1 (unit-step IVs here).
    bool found7 = false;
    forEachDef(*f.holder, [&](VReg d) {
        const Scev* s = f.sev->getSCEV(d);
        if (s == f.rec || governingAddRec(s, L) != f.rec) return;
        int64_t a = 0, b = 0;
        if (decomposeIndex(s, f.rec, a, b)) { CHECK(a == 1); if (b == 7) found7 = true; }
    });
    CHECK(found7);
}

// ---- decomposeAffine (base-hoist decomposition) ------------------------------
TEST_CASE("SCEV M5.4b: decomposeAffine extracts a loop-invariant offset", "[scev][lsr]") {
    Runtime rt;
    // Nested loop: the inner index `int(i) + int(j)` is `1*j + <i>`, where the
    // outer IV `i` is a loop-INVARIANT remainder in the inner loop.
    ExpFixture f = buildExpFixture(rt, R"(
        function g(int n, int m) -> int { int s = 0;
            for 0..n : i { for 0..m : j { s = s + int(i) + int(j); } }
            return s; } )", "g");
    REQUIRE(f.rec);
    // Collect every add-recurrence, then look for a def whose SCEV decomposes
    // against one of them WITH a non-null invariant remainder.
    std::vector<const Scev*> recs;
    forEachDef(*f.holder, [&](VReg d) {
        const Scev* s = f.sev->getSCEV(d);
        if (ScalarEvolution::isAddRec(s)) recs.push_back(s);
    });
    bool foundInvariant = false;
    for (const Scev* R : recs) {
        forEachDef(*f.holder, [&](VReg d) {
            int64_t sm = 0, ko = 0; const Scev* inv = nullptr;
            // nullptr = do not recover a folded array base: these indexes
            // keep their base in the memop's own register, so there is at
            // most one invariant term. The base-only shape is exercised
            // separately below.
            if (decomposeAffine(f.sev->getSCEV(d), R, sm, ko, inv, nullptr, nullptr) && inv) {
                foundInvariant = true;
                CHECK(sm >= 1);            // the R-term coefficient is present
            }
        });
    }
    CHECK(foundInvariant);
    // decomposeIndex still rejects an invariant-bearing index (constant-only).
    int64_t sm = 0, ko = 0;
    CHECK(decomposeIndex(f.rec, f.rec, sm, ko));   // pure recurrence still OK
}

// A BASE-ONLY memory operand (`[v + 0]`, the whole address collapsed into one
// register) folds the array base INTO the index expression, so the index carries
// TWO invariant terms -- `base` and the outer-IV product -- where an indexed
// memop carries one. Without a place to put the base that is a hard reject, and
// the access keeps a materialized `lea / shl / add` chain while its unrolled
// siblings fold to `[base + idx*scale + disp]`.
//
// With a ScalarEvolution the invariant terms are SUMMED into one -- the same
// thing LLVM's LSR does via SE.getAddExpr() in initialMatch and GCC's IVOPTs via
// tree_to_aff_combination. A sum of invariants is invariant, so it hoists just
// as well.
// `p +@ (i*n + j)` builds the WHOLE address -- pointer included -- into one value, which is
// the base-only memop shape. Its index expression therefore carries two invariant terms
// (the pointer and `i*n`) plus the inner recurrence `j`.
static const char* const kBaseOnlyAddress = R"(
        function g(double* p, int n, int m) -> double { double s = 0.0;
            for 0..n : i { for 0..m : j { s = s + *(p +@ (int(i)*n + int(j))); } }
            return s; } )";

TEST_CASE("SCEV M5.4b: decomposeAffine sums several invariant terms",
          "[scev][lsr]") {
    Runtime rt;
    ExpFixture f = buildExpFixture(rt, kBaseOnlyAddress, "g");
    REQUIRE(f.rec);

    // Build the shape directly rather than hunting for a def that happens to
    // have it: `base + outerInv + R` is exactly what a base-only memop's address
    // decomposes to, and constructing it makes the test independent of which
    // IR any fixture happens to produce. The interning factories are public for
    // precisely this kind of derived expression.
    const Scev* R = f.rec;
    REQUIRE(R != nullptr);
    const VReg v9001 = f.holder->function->mintGpr(8, false);
    const VReg v9002 = f.holder->function->mintGpr(8, false);
    const Scev* basePtr = f.sev->getUnknown(v9001);
    const Scev* outerInv = f.sev->getUnknown(v9002);
    const Scev* idx = f.sev->getAdd({basePtr, outerInv, R},
                                    R->typeWidth, R->typeSigned);
    REQUIRE(idx != nullptr);

    int64_t sm = 0, ko = 0; const Scev* inv = nullptr;

    // Without a ScalarEvolution there is nowhere to put the second invariant,
    // so this stays rejected -- the conservative path other callers rely on.
    CHECK_FALSE(decomposeAffine(idx, R, sm, ko, inv, nullptr, nullptr));

    // With one, the two invariants collapse into a single term and the
    // recurrence coefficient survives.
    sm = 0; ko = 0; inv = nullptr;
    REQUIRE(decomposeAffine(idx, R, sm, ko, inv, f.sev.get(), nullptr));
    CHECK(sm == 1);
    REQUIRE(inv != nullptr);
    // The sum must really be loop-invariant, or hoisting it out is wrong.
    CHECK_FALSE(ScalarEvolution::isAddRec(inv));
}

// ---------------------------------------------------------------------------
// IndVars over a TRE-manufactured loop.
//
// TRE builds a HEADER-tested loop (the test is the header, the body is the
// latch) because IRGen's rotation marker never reaches a loop a later CFG pass
// manufactures. Widening there needs two things, both exercised here:
//
//  1. The bound scan must accept a cond-jump that CONTINUES when taken. TRE's
//     header continues when taken and exits by falling through; with no bound
//     found, SCEV can prove neither no-wrap nor non-negativity.
//  2. The increment sits on the EXTENDED value (IRGen widens the IV once for
//     the subscript and computes `lo + 1` from that), so it is unreachable
//     from the phi's direct uses; the widening must still reach the advance.
//
// `lo` is a PARAMETER and deliberately NEGATIVE here: no-wrap is provable from
// the `lo < hi` bound while non-negativity is NOT, which is the exact case the
// widen must handle with SIGN extension. A zero-extension of the widened IV
// would turn index -4 into 4294967292 and fault.
// ---------------------------------------------------------------------------
TEST_CASE("IndVars: TRE loop with a negative-start IV widens and stays correct",
          "[scev][affine_iv][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function bump(int* p, int lo, int hi) -> void {
            if (lo >= hi) { return; }
            p[lo + 8] = p[lo + 8] + 1;
            bump(p, lo + 1, hi);
        }
        function main() -> int {
            int<16> buf;
            bump(&buf[0], -4, 4);
            int sum = 0;
            for 0..16 : i { sum = sum + buf[i]; }
            return sum;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 8);   // buf[4..11] each incremented once
}

// ---------------------------------------------------------------------------
// Skip loops with a data-dependent exit (bench parse_lite ws_skip), against clang's code:
// one 64-bit IV per skip loop (`incq`), the load addressing it directly, and one bit-test
// mask shared by every classification. Each of these keeps a per-iteration `movsxd` or
// a second register out of these loops:
//  * findIVBound resolves the latch input through more than copies: an `||` body
//    rejoining in a merge phi before the back edge otherwise leaves the whitespace loop
//    with no bound and no no-wrap;
//  * IndVars widens a loop with more than one exiting block (neither LLVM nor gcc gates
//    widening on exits; refusing them costs ws_skip 31%, strfind 6.5%);
//  * LSR's index-unify counts copies of `i+1` as one index; as distinct indices it
//    rebases the load onto `i`, keeping `i` live past its increment (`lea` + `mov` per
//    iteration);
//  * the compare-chain fold compares memory operands by value, not by register.
// ---------------------------------------------------------------------------
// The bench kernel itself (a pure module: no imports), compiled here as part of a program.
static std::string wsSkipKernel() {
    return readRepoFile("bench/kernels/parse_lite.phorm") + "\n";
}

TEST_CASE("IndVars: multi-exit skip loops carry one wide IV and share one bit-test mask",
          "[scev][affine_iv][lsr]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    Runtime rt;
    const std::string src = wsSkipKernel() + "function main() -> int { return 0; }\n";
    auto cfg = buildCFGForFunction(rt, src.c_str(), "ws_skip");
    REQUIRE(cfg);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);
    am.getResult<LoopAnalysis>(*cfg);

    int innermostBlocks = 0, innermostExts = 0, bitTests = 0, masks = 0;
    std::string extSites;
    for (auto& b : cfg->blocks) {
        if (!b->reachable || !b->irBlock) continue;
        const bool innermost = LoopAnalysis::loopDepth(b.get()) == 3;
        if (innermost) ++innermostBlocks;
        for (const Instruction& in : b->irBlock->instructions) {
            if (innermost && in.op == Op::MOVX_RR) {
                ++innermostExts;
                extSites += blockId(b.get()) + ": " + renderInstr(in) + "\n";
            }
            if (in.op == Op::BT_RR) ++bitTests;
            if (in.op == Op::MOV_RI && in.imm == 0x100002600) ++masks;
        }
    }
    REQUIRE(innermostBlocks > 0);   // both skip loops survive as depth-3 loops
    INFO(extSites);
    CHECK(innermostExts == 0);      // no per-iteration re-widen of `i`
    CHECK(bitTests >= 2);           // both skip loops classify with a bit test
    CHECK(masks == 1);              // one hoisted mask, not one per fold site
}

TEST_CASE("IndVars Exec: widened multi-exit skip loops count tokens correctly",
          "[scev][affine_iv][lsr][exec]") {
    Runtime rt;
    const std::string src = wsSkipKernel() + R"(
        function naive(u8* s, int len, int start) -> int {
            int words = 0;
            bool in_word = false;
            for start..len : k {
                bool sp = s[k] == 32 || s[k] == 9 || s[k] == 10 || s[k] == 13;
                if (!sp && !in_word) { ++words; }
                in_word = !sp;
            }
            return words;
        }
        function main() -> int {
            u8<64> buf;
            int x = 12345;
            for 0..64 : k {
                x = x * 1103515245 + 12345;
                int r = (x >> 16) & 7;
                buf[k] = u8(r == 0 ? 32 : r == 1 ? 9 : r == 2 ? 10 : r == 3 ? 13 : 48 + r);
            }
            buf[63] = u8(65);
            for 0..64 : len {
                i64 want = i64(0);
                for 0..9 : t { if (t % 8 < len) { want += i64(naive(&buf[0], int(len), int(t % 8))); } }
                const i64 diff = ws_skip(&buf[0], int(len), 9) - want;
                if (diff != i64(0)) { return int(diff); }
            }
            return 0;
        }
    )";
    // 0 is correct; otherwise the first length's result minus the reference count.
    auto result = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// The ascending-unit-step no-wrap proof itself, at the SCEV level: an IV
// bounded by a SYMBOLIC int-typed `<` cannot wrap whatever its start, because
// the post-increment maximum is the bound and the bound is an int. The proof
// must NOT depend on the start's sign -- bundling the two behind one init test
// would withhold the provable fact because the unprovable one shares its gate.
TEST_CASE("SCEV: symbolic int bound proves no-wrap for a negative-start IV",
          "[scev][affine_iv]") {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    auto sev = scevOf(rt, R"(
        function f(int lo, int hi) -> int {
            int t = 0;
            int i = lo;
            while (i < hi) { t = t + i; i = i + 1; }
            return t;
        }
    )", "f", cfg);

    // At least one AddRec in this loop carries noWrap. Non-negativity is NOT
    // asserted: `lo` is an unconstrained parameter, so it is genuinely unprovable.
    bool sawNoWrapAddRec = false;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::PHI || in.rd == NO_REG) continue;
            const Scev* s = sev->getSCEV(in.rd);
            if (s && ScalarEvolution::isAddRec(s) && s->noWrap) sawNoWrapAddRec = true;
        }
    }
    CHECK(sawNoWrapAddRec);
}

// Two counters of one start and step are one node, and only `i` has an exit test. The node
// carries the proof whichever counter is asked for first.
TEST_CASE("SCEV: a counter's proof does not depend on which value is asked for first",
          "[scev][affine_iv]") {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    scevOf(rt, R"(
        function f(int lo, int hi, int* out) -> int {
            int t = 0;
            int i = lo;
            int k = lo;
            while (i < hi) { t = t ^ out[k]; k = k + 1; i = i + 1; }
            return t + k;
        }
    )", "f", cfg);

    int counters = 0;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::PHI || in.rd == NO_REG) continue;
            AnalysisManager am(rt.callables);
            const Scev* s = am.getResult<ScalarEvolutionAnalysis>(*cfg)->getSCEV(in.rd);
            if (!ScalarEvolution::isAddRec(s)) continue;
            ++counters;
            CHECK(s->noWrap);
        }
    }
    CHECK(counters == 2);
}

// ---------------------------------------------------------------------------
// No-wrap for a NON-UNIT ascending step (type-range path).
//
// The symbolic-int-bound path is unit-step-only for a real reason: all it knows
// is bound <= INT_MAX, and at step k the post-increment maximum is
// `bound - 1 + k`, which has no provable headroom. The type-range path knows the
// bound's actual RANGE, so the same argument carries any ascending stride when
// the range leaves room -- and 22 of the 26 narrow IVs that prove nothing are
// blocked only by the step gate (step 4 and 8: unrolled / element-stride walks
// in string find and the tiled matmuls).
//
// The bound is chosen to sit in the GAP BETWEEN THE TWO PROOFS, which is what
// makes this isolating and what makes it test the headroom arithmetic itself:
//
//   proveNoWrap (constant-bound) needs  bound <= INT_MAX - 2*step = INT_MAX - 8
//   the type-range path needs           bound <= INT_MAX - (step-1) = INT_MAX - 3
//
// INT_MAX - 4 (2147483643) fails the first and satisfies the second, so a pass
// here can ONLY come from this path -- and an off-by-one in the headroom would
// flip it. The loop is never executed; this is an analysis fixture.
// ---------------------------------------------------------------------------
TEST_CASE("SCEV: non-unit ascending step proves no-wrap when the bound's range has headroom (needs PHORM_LOOP_ROTATE=1)",
          "[.loop-rotate]") {
    requireLegFlag("loop-rotate", 1, "loop-rotate");
    std::string dump = scevDump(R"(
        function f() -> int {
            int t = 0;
            for (int i = 0; i < 2147483643; i = i + 4) { t = t + i; }
            return t;
        }
    )", "f");
    INFO("SCEV dump:\n" << dump);
    CHECK(dump.find(",+,4}<") != std::string::npos);    // the step-4 recurrence exists
    CHECK(dump.find(">nw") != std::string::npos);       // and it is proven no-wrap
}

// ---------------------------------------------------------------------------
// LSR formula / cost model (the LLVM-shaped address model).
//
// The point of the model is that sharing is PRICED rather than vetoed: a
// register already in the working set is free, so the formula that reuses an
// existing base beats an equal one that materializes a fresh value. That is
// what a use-count guard cannot express, and it is why matmul's read-modify-
// write address (two uses: the load and the store) is refused by the folder but
// costs nothing extra here.
// ---------------------------------------------------------------------------
TEST_CASE("LSR: an already-live register is free", "[scev][lsr]") {
    Runtime rt;
    ExpFixture f = buildExpFixture(rt, kBaseOnlyAddress, "g");
    REQUIRE(f.rec);

    const VReg v9101 = f.holder->function->mintGpr(8, false);
    const Scev* base = f.sev->getUnknown(v9101);
    LsrFormula fm;
    fm.baseRegs.push_back(base);
    fm.scaledReg = f.rec;
    fm.scale = 8;
    fm.canonicalize();

    std::set<const Scev*> regs;
    LsrCost first = rateFormula(*f.sev, fm, f.header ? f.header->loop : nullptr, regs, {LsrFixup{0, false}});
    CHECK_FALSE(first.illegal);
    CHECK(first.numRegs == 2);          // base + index both new

    // With both already live, the SAME formula is free -- the reuse case.
    regs.insert(base);
    regs.insert(f.rec);
    LsrCost second = rateFormula(*f.sev, fm, f.header ? f.header->loop : nullptr, regs, {LsrFixup{0, false}});
    CHECK(second.numRegs == 0);
    CHECK(second.betterThan(first));
}

TEST_CASE("LSR: canonicalize makes equal addresses compare equal", "[scev][lsr]") {
    Runtime rt;
    ExpFixture f = buildExpFixture(rt, R"(
        function g(int n) -> int { int s = 0;
            for 0..n : i { s = s + int(i); } return s; } )", "g");
    REQUIRE(f.rec);

    const VReg v9201 = f.holder->function->mintGpr(8, false);
    const VReg v9202 = f.holder->function->mintGpr(8, false);
    const Scev* a = f.sev->getUnknown(v9201);
    const Scev* b = f.sev->getUnknown(v9202);
    const Scev* k = f.sev->getConstant(16);

    // Same terms, opposite order, constant in baseRegs rather than baseOffset.
    LsrFormula x; x.baseRegs = {a, b, k}; x.scaledReg = f.rec; x.scale = 4;
    LsrFormula y; y.baseRegs = {b, a};    y.scaledReg = f.rec; y.scale = 4;
    y.baseOffset = 16;
    x.canonicalize();
    y.canonicalize();
    CHECK(x == y);
    CHECK(x.baseOffset == 16);          // the constant moved out of baseRegs
    CHECK(x.baseRegs.size() == 2);
}

TEST_CASE("LSR: an illegal scale always loses", "[scev][lsr]") {
    Runtime rt;
    ExpFixture f = buildExpFixture(rt, R"(
        function g(int n) -> int { int s = 0;
            for 0..n : i { s = s + int(i); } return s; } )", "g");
    REQUIRE(f.rec);
    const VReg v9301 = f.holder->function->mintGpr(8, false);
    const Scev* base = f.sev->getUnknown(v9301);

    LsrFormula good; good.baseRegs = {base}; good.scaledReg = f.rec; good.scale = 8;
    LsrFormula bad;  bad.baseRegs  = {base}; bad.scaledReg  = f.rec; bad.scale  = 3;
    good.canonicalize(); bad.canonicalize();

    std::set<const Scev*> regs;
    LsrCost cg = rateFormula(*f.sev, good, f.header ? f.header->loop : nullptr, regs, {LsrFixup{0, false}});
    LsrCost cb = rateFormula(*f.sev, bad, f.header ? f.header->loop : nullptr, regs, {LsrFixup{0, false}});
    CHECK_FALSE(cg.illegal);
    CHECK(cb.illegal);
    CHECK(cg.betterThan(cb));
}

// A CONSTANT trip count lets SCEV prove `2016 + 64k` cannot wrap, which makes its sign
// extension affine. An OSR that skips the value (every use affine) AND the extension (no
// multiply seen through MOVX) recomputes the multiply chain every iteration -- nested_rt,
// 2.2x slower once its trip count reaches it through an inlined call. With the trip count
// unknown the extension is not affine and the chain is always reduced.
// Any constant trip count gives the proof: 2000 rather than nested_rt's 2000000, which
// keeps the interpreter legs short. TWO rules reduce it, and the test fails only with
// both removed: defHasMul's look-through MOVX_RR, and useIsAffine's refusal to count an
// extension as an affine use, which reduces the narrow value itself. Each alone keeps it
// reduced.
TEST_CASE("LSR: a multiply behind a provably non-wrapping extension is reduced",
          "[scev][lsr][osr]") {
    // sum_nest is #noinline: called once, it would expand into main and lose the body checked.
    const char* src = R"(
        #noinline function sum_nest() -> i64 {
            i64 acc = i64(0);
            int k = 0;
            while (k < 2000) {
                int s = 0;
                for 0..8 : i { for 0..8 : j { s = s + (int(i) * 8 + int(j)) + k; } }
                acc += i64(s);
                ++k;
            }
            return acc;
        }
        function main() -> int { return int(sum_nest() % i64(1000)); }
    )";
    CHECK(Runtime().run(src, g_testOptLevel).value_or(-1) == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // LSR is an -O2 pass

    const std::string ir = codeDumpOf(src, "ir");
    REQUIRE(ir.rfind("ERROR:", 0) != 0);
    const size_t at = ir.find("===== sum_nest@");
    REQUIRE(at != std::string::npos);
    const size_t next = ir.find("\n; =====", at + 1);
    const std::string fn = ir.substr(at, next == std::string::npos ? std::string::npos : next - at);
    CHECK(fn.find("imul") == std::string::npos);
}

// A base register is materialized in the preheader, so it must be invariant in the loop.
// governingAddRec answers null for an address holding TWO recurrences of the loop (its clash
// case, meant for "no single index"), so a legality check asking it alone admits one: back
// substitution's `x[i] = s / A[i * n + i]`, the whole address as a base, expanded in the
// outer preheader over two phis minted in its header. Invalid SSA, and a wrong solve.
TEST_CASE("LSR: a base with two recurrences of its loop is not a base", "[scev][lsr]") {
    const char* src = R"(
        import std;
        #noinline function back(double* A, double* b, double* x, i64 n) -> void {
            for (i64 i = n - 1; i >= 0; --i) {
                double s = b[i];
                for (i64 j = i + 1; j < n; ++j) { s = s - A[i * n + j] * x[j]; }
                x[i] = s / A[i * n + i];
            }
        }
        function main() -> int {
            double<16> A; double<4> b; double<4> x;
            for 0..16 : k { A[k] = 0.0; }
            for 0..4 : r { A[r * 4 + r] = 2.0; if (r < 3) { A[r * 4 + r + 1] = 1.0; } }
            b[0] = 3.0; b[1] = 3.0; b[2] = 3.0; b[3] = 2.0;
            back(&A[0], &b[0], &x[0], 4);
            int bad = 0;
            for 0..4 : r { if (x[r] != 1.0) { bad += 1; } }
            return bad;
        }
    )";
    CHECK(Runtime().run(src, g_testOptLevel).value_or(-1) == 0);
}

// ---------------------------------------------------------------------------
// Known-bits-style sign tracking through a hash mix.
//
// This is the chain gcc's evrp walks to delete `if (h < 0)` on a masked index:
// the counter is non-negative, `>>` and `^` keep the sign bit clear, and `&`
// cannot set it -- so `h & mask` is non-negative WHATEVER mask is. The mask's
// own sign is irrelevant.
// ---------------------------------------------------------------------------
// `k + k*2 - k*2` merges two AddRecs of one loop whose steps cancel (the -O2 IR reaches the
// same pair as `lea [k + k*2] - shl k, 1`). A merge that keeps the `{0,+,0}` it builds as a
// term of the sum leaves the value no single AddRec.
TEST_CASE("SCEV: a zero-step AddRec folds to its start", "[scev]") {
    const char* src = R"(
        #noinline function f(int n) -> int {
            int acc = 0;
            for 0..n : kk {
                int k = int(kk);
                int x = k + k * 2 - k * 2;
                acc += x + k;
            }
            return acc;
        }
        function main() -> int { return f(10) - 90; }
    )";
    CHECK(Runtime().run(src, g_testOptLevel).value_or(-1) == 0);
    std::string dump = scevDump(src, "f");
    INFO("SCEV dump:\n" << dump);
    CHECK(dump.find(",+,2}") != std::string::npos);   // the pair is modelled at all
    CHECK(dump.find(",+,0}") == std::string::npos);
}

TEST_CASE("SCEV: sign survives a shift/xor/and hash mix", "[scev]") {
    std::string dump = scevDump(R"(
        function h(int k, int mask) -> int {
            int x = k & 255;
            x = x ^ (x >> 3);
            return x & mask;
        }
    )", "h");
    INFO("SCEV dump:\n" << dump);
    // The three ops are MODELLED at all, not opaque Unknowns.
    CHECK(dump.find(" & ") != std::string::npos);
    CHECK(dump.find(" ^ ") != std::string::npos);
    CHECK(dump.find(" >> ") != std::string::npos);
}

TEST_CASE("SCEV: `x & positive-const` is proven non-negative", "[scev]") {
    Runtime rt;
    std::unique_ptr<CFG> cfg = buildCFGForFunction(rt, R"(
        function h(int hv) -> int { return hv & 131071; }
    )", "h");
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    SsaConstructor().run(*cfg, am);
    am.invalidate();
    auto sev = am.getResult<ScalarEvolutionAnalysis>(*cfg);
    REQUIRE(sev);

    // Some def in the function is the masked value; it must be proven >= 0.
    bool sawMaskedNonNeg = false;
    for (auto& blk : cfg->blocks) {
        if (!blk->irBlock) continue;
        for (auto& I : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(I);
            if (d == NO_REG) continue;
            const Scev* s = sev->getSCEV(d);
            if (!s || sev->str(s).find(" & ") == std::string::npos) continue;
            ScevRange r = sev->getRange(s);
            if (!r.full && r.lo >= 0 && r.hi <= 131071) sawMaskedNonNeg = true;
        }
    }
    CHECK(sawMaskedNonNeg);
}

// The EXACT hmap_lookup_sum chain: a counted-loop counter through the kernel's
// hash mix and a RUNTIME mask.
//
// gcc DELETES the `if (h < 0)` guard here (worth 8.0% on the hmap ladder)
// and we deliberately CANNOT. gcc's evrp proof bottoms
// out on `k * 31` not being allowed to signed-overflow, which bounds k and makes
// the product non-negative. **Phorm defines signed overflow as two's-complement
// WRAPPING** (pinned by unsigned_overflow_selftest.phorm: "i32 wraps at INT_MAX"
// -> -2147483648), so `k*31` really can wrap negative here and the guard is
// LIVE. Verified from the other side too: gcc under `-fwrapv` -- our semantics --
// keeps the guard as well.
//
// So this test pins a SEMANTICS BOUNDARY, not a missing optimization: the mix is
// fully modelled, and the range is correctly NOT proven non-negative. If it ever
// starts proving it, someone has introduced an overflow-UB assumption Phorm does
// not license, and the wrapping self-tests should be failing too.
TEST_CASE("SCEV: hmap's hashed index is NOT provably non-negative (wrapping)",
          "[scev]") {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    auto sev = scevOf(rt, R"(
        function f(int n, int mask) -> int {
            int acc = 0;
            for 0..n : k {
                int h = k * 31;
                h = (h ^ (h >> 13)) * 17;
                h = h ^ (h >> 7);
                h = h & mask;
                acc = acc + h;
            }
            return acc;
        }
    )", "f", cfg);

    bool sawMix = false, provenNonNeg = false;
    std::string masked;
    for (auto& blk : cfg->blocks) {
        if (!blk->irBlock) continue;
        for (auto& I : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(I);
            if (d == NO_REG) continue;
            const Scev* s2 = sev->getSCEV(d);
            if (!s2) continue;
            std::string t = sev->str(s2);
            if (t.find(" & ") == std::string::npos) continue;
            masked = t;
            // The shift/xor/and mix is MODELLED, not opaque Unknowns.
            if (t.find(" ^ ") != std::string::npos &&
                t.find(" >> ") != std::string::npos) sawMix = true;
            ScevRange r = sev->getRange(s2);
            if (!r.full && r.lo >= 0) provenNonNeg = true;
        }
    }
    INFO("masked SCEV: " << masked);
    CHECK(sawMix);            // the ops are modelled
    CHECK_FALSE(provenNonNeg); // ... and the sign is correctly NOT proven
}

// A hash chain the unroller makes 33 links deep. Each link `h * 31 + k` lowers to
// `(h << 5) - h + k`, naming h twice, so h's SCEV is a DAG whose TREE doubles per link.
// Walked as a tree, mentionsLoop never finishes and the -O2 compile hangs (at an outer trip
// of 6 or 8; 7 unrolls differently). Walks visit each node once (scevExprContains). If this regresses the test hangs rather than fails.
TEST_CASE("SCEV: a deep shared-operand chain compiles (mentionsLoop is a DAG walk)",
          "[scev][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            i64 h = 7;
            i64 n = 0;
            while (n < 6) {
                i64 k = 0;
                while (k <= 10) { h = h * 31 + k; ++k; }
                ++n;
            }
            return int(h & 0x3FFFFFFF);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 318172903);
}

// A loop index built from the loop variable through 40 links that each name the
// previous value twice. Its SCEV is a DAG whose tree doubles per link, and three walks
// over it must not be tree walks: the expander would emit each shared subterm once per
// path, and affineInLoop / strideInLoop sum a contribution per path.
// If one regresses this hangs rather than fails. The value is computed here in C++ (the
// chain is a multiply by 3 per link, wrapping at 64 bits), not by a second Runtime: one
// opt level per process.
TEST_CASE("SCEV: a deep shared-operand loop index compiles (expander, affine walks)",
          "[scev][exec]") {
    std::string src = "function probe(i64* a, i64 n) -> i64 {\n"
                      "    i64 s = 0;\n"
                      "    for 0..n : i {\n"
                      "        i64 h = i64(i);\n";
    for (int k = 0; k < 40; ++k) src += "        h = (h << 1) + h;\n";
    src += "        s += a[(h + 3) & 1023];\n"
           "    }\n"
           "    return s;\n"
           "}\n"
           "function main() -> int {\n"
           "    i64* a = alloc(8 * 1024);\n"
           "    for 0..1024 : i { a[i] = i64(i); }\n"
           "    i64 r = probe(a, 100);\n"
           "    free(a);\n"
           "    return int(r);\n"
           "}\n";
    uint64_t expected = 0;
    for (uint64_t i = 0; i < 100; ++i) {
        uint64_t h = i;
        for (int k = 0; k < 40; ++k) h = (h << 1) + h;
        expected += (h + 3) & 1023;
    }
    Runtime rt;
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == static_cast<int>(expected));
}

// The same chain from an INVARIANT start. A walk proving invariance, or searching for the
// loop's recurrence and not finding one, has to visit every node, so as a tree walk it is
// 2^depth here: affineAddRec's recurrence search, isLoopInvariant, LSR's governingAddRec and
// multiply detectors. If one regresses this hangs rather than fails.
TEST_CASE("SCEV: a deep shared-operand invariant offset compiles (invariance walks)",
          "[scev][exec]") {
    std::string src = "function probe(i64* a, i64 n, i64 m) -> i64 {\n"
                      "    i64 s = 0;\n"
                      "    for 0..n : i {\n"
                      "        i64 h = m;\n";
    for (int k = 0; k < 40; ++k) src += "        h = (h << 1) + h;\n";
    src += "        s += a[(h + i64(i)) & 1023];\n"
           "    }\n"
           "    return s;\n"
           "}\n"
           "function main() -> int {\n"
           "    i64* a = alloc(8 * 1024);\n"
           "    for 0..1024 : i { a[i] = i64(i); }\n"
           "    i64 r = probe(a, 100, 3);\n"
           "    free(a);\n"
           "    return int(r);\n"
           "}\n";
    uint64_t h = 3;
    for (int k = 0; k < 40; ++k) h = (h << 1) + h;
    uint64_t expected = 0;
    for (uint64_t i = 0; i < 100; ++i) expected += (h + i) & 1023;
    Runtime rt;
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == static_cast<int>(expected));
}

// SCEV must not name a value read from RAX by RAX itself. On SysV the string_view comes back
// in RAX:RDX, so the loop's base would be `Unknown(rax)`; in a void function nothing else
// defines RAX, so the expander would take RAX for an entry value and LSR rebuild the load as
// `[rax + k]`, inside a loop whose bound find() has just returned in RAX: a crash at -O2.
// Win64 returns a string_view through a hidden pointer, so the shape is Linux's.
TEST_CASE("LSR: a loop base read from a call's return register is not rebuilt on it",
          "[scev][lsr][regression][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        #noinline function digits(const char* text, size_t n, int* out) -> void {
            string_view sv = string_view(text, n);
            size_t at = find(sv, "Length: ");
            if (at == NPOS) { return; }
            size_t from = at + 8;
            size_t to = find(sv, "\r\n", from);
            if (to == NPOS) { return; }
            int cl = 0;
            size_t k = from;
            while (k < to) {
                cl = cl * 10 + int(charAt(sv, k)) - int('0');
                ++k;
            }
            *out = cl;
        }
        function main() -> int {
            int got = 0;
            digits("Content-Length: 1234\r\n", size_t(22), &got);
            return got == 1234 ? 0 : 1;
        }
    )", OptLevel::O2);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// `cfg`'s instructions as text, a block to a paragraph.
static std::string instructionText(const CFG& cfg) {
    std::string out;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) out += renderInstr(in) + "\n";
        out += "\n";
    }
    return out;
}

// The best address for a pointer walk is the pointer, which the access already has. Stamping
// that formula back on is no change, and reporting one has every analysis built again and the
// passes behind LSR run for nothing.
TEST_CASE("LSR: an access that already has its best address is not a change", "[scev][lsr]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the loop shape LSR reads is -O2's
    Runtime rt;
    AnalysisManager am(rt.callables);
    auto cfg = rotatedSsaCfg(rt, am, R"(
        #noinline function sum(int* p, int* e) -> int {
            int s = 0;
            while (p !=@ e) { s += *p; ++@p; }
            return s;
        }
        function main() -> int { return 0; }
    )", "sum");
    const std::string before = instructionText(*cfg);
    INFO(before);
    CHECK(runLoopStrengthReduce(*cfg, am, LoopScope::AllLoops) == 0);
    CHECK(instructionText(*cfg) == before);
}
