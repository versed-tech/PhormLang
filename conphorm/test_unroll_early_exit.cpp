// Early-exit loop unrolling -- the off-by-one at the main/remainder boundary,
// and the shape that prevents it.
//
// A ROTATED two-condition `while` puts the induction test in the LATCH
// (while.rotcond) and only the secondary test in the header (and.rhs.rotmemb).
// The unrolled loop's fall-out therefore may not jump to the header: it fires
// with 0..U-1 iterations left, and at 0 the header runs one iteration too many.
// The transform routes it through `ee.rem`, a copy of the induction test.
//
// Unrouted, it is a miscompile: `_deflate_fixed` matching one byte past the end
// of its window, so every PNG the png module writes at -O2 is corrupt. What makes
// it hard to see is what the exec case below reproduces deliberately -- it needs
// the SECONDARY test to keep succeeding (so the count is what ends the loop) AND
// a trip count that is an exact multiple of U. Random data reproduces nothing:
// the early exit fires first every time.

#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>      // isFlagSettingCompare
#include <transphorm/phorm_runtime.h>    // optLevelToConfig

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>     // runPipeline, PipelineConfig

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <cstring>
#include <string>

// One buffer of equal bytes, so `src[cand+l] == src[pos+l]` never fails and the
// inner loop always ends on `l == maxLen`. maxLen is 64, a multiple of the U=8
// the cost model picks here. Nested to depth 3, which is what gets it unrolled
// at all, and walked through a `u8*`: an Array index carries a bounds test, and
// rejoining control flow in the body makes the recognizer decline.
// The kernels below are #noinline: each is called once, so it would expand into its
// caller and lose the body these tests inspect.
const char* kEeNest = R"(
#noinline function scan(u8* src, int n) -> int {
    int bad = 0;
    for 0..n : pi {
        int pos = int(pi);
        int maxLen = n - pos;
        if (maxLen > 64) { maxLen = 64; }
        int cand = pos - 1;
        int chain = 0;
        while (cand >= 0 && chain < 8) {
            int l = 0;
            while (l < maxLen && src[cand + l] == src[pos + l]) { ++l; }
            if (l > maxLen) { ++bad; }
            cand -= 17;
            ++chain;
        }
    }
    return bad;
}
function main() -> int {
    u8<512> buf;
    for 0..512 : i { buf[i] = u8(0x41); }
    return scan(begin(buf), 512);
}
)";

// The IR block with this label after the full O2 pipeline, or nullptr. Read off
// the FUNCTION, not cfg.blocks: the CFG's own block list is a view the pipeline
// rebuilds, and it does not necessarily still hold the new blocks by the time it
// returns -- the IR is what the emitter sees.
BasicBlock* blockNamed(Function& fn, const char* label) {
    for (auto& b : fn.blocks)
        if (b && std::strcmp(b->label.c_str(), label) == 0) return b.get();
    return nullptr;
}

// The correctness claim, at every opt level: `l` never exceeds maxLen, so `bad`
// is 0. -O0 and -O1 pass trivially (Unroll is O2-gated) and are kept because a
// silent change to where the pass runs should not silently retire the check.
TEST_CASE("early-exit unroll: the remainder does not run an extra iteration",
          "[unroll][early-exit][exec]") {
    Runtime rt;
    auto r = rt.run(kEeNest, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// The structural claim: the transform applied (ee.guard exists) AND its fall-out
// goes through the induction-test copy rather than straight back to the loop
// header. Without this the exec case above still passes on any data whose
// secondary test fails first, which is nearly all of it.
TEST_CASE("early-exit unroll: the fall-out is wired through ee.rem",
          "[unroll][early-exit]") {
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kEeNest, "scan");
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));

    Function& fn = *cfg->function;
    // ee.rem exists ONLY because the fall-out is routed through the induction
    // test, so finding it is already half the claim. Asserted on the IR at the
    // end of the pipeline: ee.guard / ee.latch do not survive that far (block
    // merging folds them), and ee.rem's own SUCCESSORS are CSSA edge-split
    // blocks by then, so neither is a stable thing for a test to name.
    BasicBlock* rem = blockNamed(fn, "ee.rem");
    REQUIRE(rem != nullptr);

    // REACHABLE is the other half. Restoring the bug (eeLatch -> the rolled
    // header) leaves nothing branching to ee.rem; measured, unreachable-code
    // elimination then deletes it outright and the REQUIRE above is what fires,
    // but that is a pass's behaviour rather than a guarantee -- so the check that
    // the shape is actually ENTERED stands on its own.
    const BasicBlock* jumpedFrom = nullptr;
    for (auto& b : fn.blocks)
        for (const Instruction& in : b->instructions)
            if (in.targetBlock() == rem) jumpedFrom = b.get();
    CHECK(jumpedFrom != nullptr);

    // And it must actually TEST something: a compare, then two ways out (carry
    // on in the rolled loop, or leave). A fall-through with one exit would be
    // the same unguarded re-entry under a new label.
    REQUIRE(!rem->instructions.empty());
    CHECK(isFlagSettingCompare(rem->instructions.front().op));
    int targets = 0;
    for (const Instruction& in : rem->instructions)
        if (in.targetBlock()) ++targets;
    CHECK(targets == 2);
}

// Upper-bound full unroll (full-unroll-max-upperbound): an early-exit loop whose
// counted exit caps it at 8 iterations is unrolled COMPLETELY -- every copy keeps
// its own exit, and neither the guard, the back edge nor a remainder survives.
// Every exit is taken once below: the mismatch at each position 0..7 and the full
// match, so a copy wired to the wrong exit or carrying the wrong `j` shows up.
const char* kUpperBound = R"(
#noinline function first_mismatch(u8* a, u8* b) -> int {
    int j = 0;
    while (j < 8 && a[j] == b[j]) { ++j; }
    return j;
}
function main() -> int {
    u8<8> a;
    u8<8> b;
    for 0..8 : i { a[i] = u8(i); }
    int bad = 0;
    for 0..9 : k {
        for 0..8 : i { b[i] = a[i]; }
        if (k < 8) { b[k] = u8(99); }
        if (first_mismatch(begin(a), begin(b)) != k) { ++bad; }
    }
    return bad;
}
)";

TEST_CASE("upper-bound full unroll: every exit of the complete unroll is right",
          "[unroll][early-exit][exec]") {
    Runtime rt;
    auto r = rt.run(kUpperBound, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// The rolled loop is GONE: a partial unroll keeps it as the remainder under its
// own header label, a complete one orphans it for the post-unroll simplify.
TEST_CASE("upper-bound full unroll: no rolled loop survives",
          "[unroll][early-exit]") {
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kUpperBound, "first_mismatch");
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));

    Function& fn = *cfg->function;
    CHECK(blockNamed(fn, "and.rhs.rotmemb") == nullptr);
    CHECK(blockNamed(fn, "ee.rem") == nullptr);
    // The eighth copy exists. Its label follows whichever block heads the cloned
    // region, which a CFG simplifier upstream decides (merging the rotated latch into
    // `while.body` leaves the header alone in the region), so match the suffix.
    bool copy7 = false;
    for (auto& b : fn.blocks) {
        const std::string label = b ? b->label.c_str() : "";
        if (label.size() > 4 && label.compare(label.size() - 4, 4, ".ee7") == 0) copy7 = true;
    }
    CHECK(copy7);
}

// A runtime-bound search, early-exit unrolled by 8 with a remainder, whose copies'
// mismatch exits are threaded past `j == nlen` (isKnownPredicate's offset case).
// Each needle is planted at `at` behind a near miss of every length 0..nlen-1, so
// the inner loop leaves through every copy and through the remainder, and the
// `j == nlen` test is exercised on both sides of every threaded edge.
TEST_CASE("early-exit unroll: threaded mismatch exits find every needle",
          "[unroll][early-exit][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
function s_find(u8* h, int hlen, u8* n, int nlen) -> int {
    if (nlen == 0) { return 0; }
    if (nlen > hlen) { return -1; }
    int last = hlen - nlen;
    for 0..last + 1 : i {
        int j = 0;
        while (j < nlen && h[i + j] == n[j]) { ++j; }
        if (j == nlen) { return i; }
    }
    return -1;
}
function main() -> int {
    u8<128> h;
    u8<24> n;
    int bad = 0;
    for 1..21 : nl {
        int nlen = int(nl);
        for 0..nlen : ms {
            int miss = int(ms);
            for 0..128 : i { h[i] = u8(120); }
            for 0..nlen : i { n[i] = u8(65 + i); }
            for 0..miss : i { h[10 + i] = n[i]; }
            int at = 40 + miss;
            for 0..nlen : i { h[at + i] = n[i]; }
            if (s_find(begin(h), 128, begin(n), nlen) != at) { ++bad; }
        }
        if (s_find(begin(h), 30, begin(n), nlen) != -1) { ++bad; }
    }
    return bad;
}
)", g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// Rejoining-body unrolling: a body that
// branches and REJOINS -- filter_compact's conditional store -- is cloned whole per
// copy by the same region clone the early-exit path uses, with no exit edges. The
// join is in the latch until hoistLatchWork moves it into `latch.join`, so the
// carried `k` is merged by a body block the clone copies.
//
// Two shapes, each swept over trip counts 0..17 so every remainder 0..U-1 and the
// main-loop-skipped guard path run: the conditional store (one arm empty) and an
// if/else whose arms update the carried value differently. Each result is checked
// against a straight-line reference computed without a loop body that branches.
const char* kRejoin = R"(
#noinline function compact(int* dst, int* src, int n, int thr) -> int {
    int k = 0;
    int i = 0;
    while (i < n) {
        int v = src[i];
        if (v > thr) { dst[k] = v; ++k; }
        ++i;
    }
    return k;
}
function both_arms(int* src, int n) -> int {
    int acc = 0;
    int i = 0;
    while (i < n) {
        int v = src[i];
        if (v % 3 == 0) { acc += v * 2; } else { acc -= v; }
        ++i;
    }
    return acc;
}
function main() -> int {
    int<32> src;
    int<32> dst;
    int x = 12345;
    for 0..32 : i { x = (x * 1103515245 + 12345) & 32767; src[i] = x % 100; }
    int bad = 0;
    for 0..18 : nn {
        int n = int(nn);
        for 0..32 : i { dst[i] = -1; }
        int k = compact(&dst[0], &src[0], n, 50);
        int want = 0;
        for 0..n : i {
            if (src[i] > 50) {
                if (dst[want] != src[i]) { ++bad; }
                ++want;
            }
        }
        if (k != want) { ++bad; }
        if (want < 32 && dst[want] != -1) { ++bad; }   // nothing written past k
        int expect = 0;
        for 0..n : i { expect += (src[i] % 3 == 0) ? src[i] * 2 : 0 - src[i]; }
        if (both_arms(&src[0], n) != expect) { ++bad; }
    }
    return bad;
}
)";

// 0 is correct at every level; -O0/-O1 pass trivially (Unroll is O2-gated) and are
// kept so a change to where the pass runs cannot retire the check silently.
TEST_CASE("rejoin unroll: conditional store and two-arm update keep their values",
          "[unroll][rejoin][exec]") {
    Runtime rt;
    auto r = rt.run(kRejoin, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// The exec case passes trivially if the loop is never unrolled, so this pins that it
// is: the rejoining body goes through the region clone (`rj.*` blocks), and copy 0 of
// its body exists.
TEST_CASE("rejoin unroll: a rejoining body is cloned, not declined",
          "[unroll][rejoin]") {
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kRejoin, "compact");
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    bool copy0 = false;
    for (auto& b : cfg->function->blocks)
        if (b && std::strstr(b->label.c_str(), ".rj0")) copy0 = true;
    CHECK(copy0);
}

// The original loop stays as the rolled remainder, entered from the guard (a trip too short
// for the unrolled loop) and from the unrolled loop's end. Both edges landing on its header
// left it a loop no later pass recognized, so its `int` counter was sign-extended for the
// address on every trip: the only loop a short search runs. They merge in one preheader
// (`ee.rem.preheader`), and the extension is made once there. The search goes through a
// table so that it has no vector form. Every length from 0 to 24 with the hit at every
// position and nowhere: each remainder count, entered both ways.
TEST_CASE("early-exit unroll: the rolled remainder is a loop the later passes recognize",
          "[unroll][early-exit][exec]") {
    const std::string src = R"(
        #noinline function find_class(const u8* p, int n, const u8* cls, int want) -> int {
            int hit = -1;
            int i = 0;
            while (i < n) {
                if (cls[p[i]] == want) { hit = i; break; }
                ++i;
            }
            return hit;
        }
        function main() -> int {
            u8<24> b;
            u8<256> cls;
            for 0..256 : i { cls[i] = u8((i * 7) & 255); }
            for 0..24 : i { b[i] = u8(i + 1); }
            int bad = 0;
            for (int n = 0; n <= 24; ++n) {
                for (int k = 0; k < 24; ++k) {
                    const int want = k < n ? k : -1;
                    if (find_class(&b[0], n, &cls[0], ((k + 1) * 7) & 255) != want) { ++bad; }
                }
                if (find_class(&b[0], n, &cls[0], 0) != -1) { ++bad; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string body = functionAsm(all, "find_class@");
    INFO(body);
    REQUIRE(countOf(body, ".ee0.") >= 1);   // unrolled at all
    CHECK(countOf(innermostLoopLines(body), "movsxd") == 0);
}
