// The flat unrollers (unrollOne's partial unroll, fullUnrollConstTrip) decide per body
// instruction whether each copy re-executes it or shares copy 0's (unrollPerCopyWork). A
// load whose address is loop-invariant is shared only while nothing in the body writes
// memory -- and a struct copy writes it without being a store: MEM_COPY carries no base
// position, so isMemStore answers false for it. Copying each element into ONE stack slot
// and reading its fields back from that slot is the shape: the field loads read a fixed
// address, and shared from copy 0 they would sum one element's fields U times.

#include <platphorm/flag_registry.h>     // FlagRegistry: whether the masked tail is on

#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>    // optLevelToConfig

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>     // runPipeline

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <algorithm>
#include <string>

TEST_CASE("flat unroll: fields read back from a struct copy are re-read in every copy",
          "[unroll][exec]") {
    Runtime rt;
    const char* src = R"(
        struct P { int x; int y; int z; int w; int v; }
        function main() -> int {
            P<40> ps;
            for (int i = 0; i < 40; ++i) { ps[i].x = i; ps[i].z = 3 * i; ps[i].v = 5 * i; }
            // A trip count no fold sees through, so the partial unroller takes the loop:
            // 14 of the 40 are multiples of 3, so n = 33.
            int m = 0;
            for (int i = 0; i < 40; ++i) { if (ps[i].x % 3 == 0) { ++m; } }
            int n = 2 * m + 5;
            int s = 0;
            for (int i = 0; i < n; ++i) {
                P p = ps[i];
                s += p.x + p.z + p.v;
            }
            return s - 4752;   // sum of 9*i for i < 33
        }
    )";
    auto r = rt.run(src, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

TEST_CASE("flat unroll: a constant-trip struct-copy loop fully unrolled keeps the value",
          "[unroll][exec]") {
    Runtime rt;
    const char* src = R"(
        struct P { int x; int y; int z; int w; int v; }
        function main() -> int {
            P<8> ps;
            for (int i = 0; i < 8; ++i) { ps[i].x = i; ps[i].z = 3 * i; ps[i].v = 5 * i; }
            int s = 0;
            for (int i = 0; i < 6; ++i) {
                P p = ps[i];
                s += p.x + p.z + p.v;
            }
            return s - 135;   // sum of 9*i for i < 6
        }
    )";
    auto r = rt.run(src, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// The partial unroller's store cap counts the stores of ONE address stream: a body unrolled
// at the source stores a stream at consecutive offsets (`C[c]` .. `C[c + 3]`, the matmul
// family, which loses at any auto-U > 1) and keeps U = 1, while a fused update of two
// arrays stores each once and unrolls like the two loops it replaces. Scalar, so both reach
// the unroller as written: the leg turns the loop vectorizer off. `storesAfterO2` is the
// most MOVSD_MR in any one block after the O2 pipeline: a loop body's stores, whatever
// versioned copies of the loop exist beside it.
const char* kStoreStreams = R"(
#noinline function fused(i64 n, double* x, double* y, double a, double b) -> void {
    for 0..n : i { const double xi = x[i] + a * y[i]; x[i] = xi; y[i] = y[i] + b * xi; }
}
#noinline function two_pass(i64 n, double* x, double* y, double a, double b) -> void {
    for 0..n : i { x[i] = x[i] + a * y[i]; }
    for 0..n : i { y[i] = y[i] + b * x[i]; }
}
#noinline function row4(double* c, double* b, double a, int n) -> void {
    int j = 0;
    while (j < n) {
        *(c +@ j)       = *(c +@ j)       + a * *(b +@ j);
        *(c +@ (j + 1)) = *(c +@ (j + 1)) + a * *(b +@ (j + 1));
        *(c +@ (j + 2)) = *(c +@ (j + 2)) + a * *(b +@ (j + 2));
        *(c +@ (j + 3)) = *(c +@ (j + 3)) + a * *(b +@ (j + 3));
        j += 4;
    }
}
function main() -> int {
    double<64> x1;
    double<64> y1;
    double<64> x2;
    double<64> y2;
    for 0..64 : i {
        x1[i] = double(i % 7) + 0.5;
        y1[i] = double(i % 5) - 1.5;
        x2[i] = x1[i];
        y2[i] = y1[i];
    }
    fused(61, &x1[0], &y1[0], 0.375, -0.625);
    two_pass(61, &x2[0], &y2[0], 0.375, -0.625);
    row4(&x2[0], &y2[0], 0.5, 60);
    row4(&x1[0], &y1[0], 0.5, 60);
    int bad = 0;
    for 0..64 : i { if (x1[i] != x2[i] || y1[i] != y2[i]) { ++bad; } }
    return bad;
}
)";

// The most instructions `counts` admits in any one block of `fnName` (in `src`) after the O2
// pipeline: a loop body's, whatever versioned copies of the loop exist beside it.
template <typename Pred>
int mostInOneBlockAfterO2(const char* src, const char* fnName, Pred counts) {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, src, fnName);
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    int most = 0;
    for (auto& b : cfg->function->blocks) {
        if (!b) continue;
        int n = 0;
        for (auto& in : b->instructions)
            if (counts(in)) ++n;
        most = std::max(most, n);
    }
    return most;
}

int storesAfterO2(const char* fnName) {
    return mostInOneBlockAfterO2(kStoreStreams, fnName, [](const Instruction& in) { return in.op == Op::MOVSD_MR; });
}

TEST_CASE("unroll store cap: stores to two streams unroll, one stream's source unroll does not "
          "(needs PHORM_LOOP_VECTORIZE=0)",
          "[.loop-vectorize-off]") {
    requireLegFlag("loop-vectorize", 0, "loop-vectorize-off");
    {
        Runtime rt;
        auto r = rt.run(kStoreStreams, g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(r.value() == 0);
    }
    if (g_testOptLevel != OptLevel::O2) return;
    CHECK(storesAfterO2("fused") > 2);   // unrolled: two stores a copy
    CHECK(storesAfterO2("row4") == 4);   // declined: the source unroll's four
}

// A running sum carried by an enclosing loop: the inner loop's exit has one predecessor, so
// no exit phi, and the outer loop reads the sum directly. The partial unroll declines such a
// loop ("a loop value is read directly outside the loop") unless the value gets its exit phi
// first (closeLoopLiveOuts) -- bench/cpp_std's array traverse, which the vectorizer does not
// take, would stay one element an iteration. The field is an int of a 32-byte struct
// summed into a size_t, which the loop vectorizer declines, so the unroller decides.
const char* kCarriedPastInner = R"(
struct Wide { int a; int b; int c; int d; int e; int f; int g; int h; }
#noinline function const_trip(Wide* p, int reps) -> size_t {
    size_t s = 0;
    for 0..reps : r { for 0..4096 : i { s += p[i].a; } }
    return s;
}
#noinline function runtime_trip(Wide* p, int n, int reps) -> size_t {
    size_t s = 0;
    for 0..reps : r { for 0..n : i { s += p[i].a; } }
    return s;
}
function main() -> int {
    Wide* p = alloc(32 * 4096);
    for 0..4096 : i { p[i].a = int(i) % 9 - 4; p[i].b = 7; }
    size_t want = 0;
    for 0..4096 : i { want += p[i].a; }
    int bad = 0;
    if (const_trip(p, 3) != want * 3) { bad += 1; }
    for 0..70 : n {
        size_t w = 0;
        for 0..n : i { w += p[i].a; }
        if (runtime_trip(p, int(n), 2) != w * 2) { bad += 1; }
    }
    free(p);
    return bad;
}
)";

// The inner loop body's copies of the field read: 4-byte extending loads in one block.
int fieldLoadsAfterO2(const char* src, const char* fnName) {
    return mostInOneBlockAfterO2(src, fnName,
                                 [](const Instruction& in) { return in.op == Op::MOVX_RM && in.size == 4; });
}

TEST_CASE("flat unroll: a sum the enclosing loop reads directly is unrolled", "[unroll][exec]") {
    {
        Runtime rt;
        auto r = rt.run(kCarriedPastInner, g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(r.value() == 0);
    }
    if (g_testOptLevel != OptLevel::O2) return;
    CHECK(fieldLoadsAfterO2(kCarriedPastInner, "const_trip") >= 2);
    CHECK(fieldLoadsAfterO2(kCarriedPastInner, "runtime_trip") >= 2);
}

// Every trip of a vector loop at every start, against loops the vectorizer cannot touch (each
// read through a #noinline call): a map loop (`c[j] += a * b[j]`) and an integer sum (a value
// carried through every unrolled copy). With unroll-remainder-peeled on (and vec-dce-before-unroll,
// which takes U to 8) the remainder is straight-line copies entered by a compare chain;
// the lengths 0 .. 140 cover every remainder at
// up to two main iterations, and each start makes `n - init` differ from n. The values are small
// integers and halves, so a fused and an unfused multiply-add agree exactly.
const char* kVectorTripSweep = R"(
    #noinline function at_d(const double* p, int i) -> double { return p[i]; }
    #noinline function at_i(const int* p, int i) -> int { return p[i]; }
    #noinline function axpy(double* c, const double* b, double a, int lo, int hi) -> void {
        for lo..hi : j { c[j] = c[j] + a * b[j]; }
    }
    #noinline function isum(const int* x, int lo, int hi) -> int {
        int s = 0;
        for lo..hi : i { s += x[i]; }
        return s;
    }
    function main() -> int {
        double<160> b;
        double<160> c;
        int<160> x;
        for int(0)..160 : i { b[i] = double(i % 7) * 0.5; x[i] = i * 3 - 100; }
        int bad = 0;
        for int(0)..5 : lo {
            for int(0)..141 : len {
                const int hi = lo + len;
                if (hi > 160) { continue; }
                for int(0)..160 : i { c[i] = double(i % 5); }
                axpy(&c[0], &b[0], 2.0, lo, hi);
                for int(0)..160 : i {
                    double want = double(i % 5);
                    if (i >= lo && i < hi) { want = want + 2.0 * at_d(&b[0], i); }
                    if (c[i] != want) { bad += 1; }
                }
                int s = 0;
                int i = lo;
                while (i < hi) { s += at_i(&x[0], i); i += 1; }
                if (isum(&x[0], lo, hi) != s) { bad += 1; }
            }
        }
        return bad;
    }
)";

TEST_CASE("flat unroll: a vector loop is right at every trip and start", "[unroll][loopvec][exec]") {
    Runtime rt;
    auto r = rt.run(kVectorTripSweep, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// A small_array's `[]` tests whether the elements are inline, a guard invariant in the loop,
// so unswitching makes two copies of the walk; each copy's folded guard leaves its other arm
// unreachable but still jumping to the loop's latch. Left in, that edge keeps the latch from
// fusing into the header, the body stays two blocks, and the partial unroll declines it
// ("multi-block body") -- cpp_std small_array.traverse 39.7 ms against clang's 31.2. A 32-byte element keeps
// the vectorizer out (its gaps cost more than the scalar loop).
const char* kSmallArrayWalk = R"(
    import small_array;
    struct Elem { int a; int b; i64 c; i64 d; i64 e; }
    #noinline function walk(small_array<Elem, 4>* sa) -> size_t {
        size_t sum = 0;
        for 0..4096 : i { sum += size_t((*sa)[i].a); }
        return sum;
    }
    function main() -> int {
        small_array<Elem, 4> sa;
        for 0..4096 : i {
            Elem e;
            e.a = int(i);
            push(&sa, e);
        }
        return walk(&sa) == size_t(4096 * 4095 / 2) ? 0 : 1;
    }
)";

TEST_CASE("flat unroll: a walk unswitching duplicated is unrolled in each copy", "[unroll][exec]") {
    {
        Runtime rt;
        auto r = rt.run(kSmallArrayWalk, g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(r.value() == 0);
    }
    if (g_testOptLevel != OptLevel::O2) return;
    CHECK(fieldLoadsAfterO2(kSmallArrayWalk, "walk") >= 2);
}

// A value stored and loaded back in the same iteration, through an address the IV does
// not reach (`*t`): the classifier has no vreg edge from the store to the load, so a load
// shared from copy 0 would hand every copy copy 0's value. Each copy must reload it. The store
// to `b`, which may alias `t`, keeps store-to-load forwarding from removing the reload.
TEST_CASE("flat unroll: a value relayed through a fixed address is reloaded in every copy",
          "[unroll][exec]") {
    Runtime rt;
    const char* src = R"(
        #noinline function relay(int* t, int* a, int* b, int n) -> int {
            int s = 0;
            for 0..n : i {
                *t = a[i] * 3;
                b[i] = 7;
                s += *t;
            }
            return s;
        }
        function main() -> int {
            int<64> a;
            int<64> b;
            for (int i = 0; i < 64; ++i) { a[i] = i; }
            int m = 0;
            for 0..64 : i { if (a[i] % 3 == 0) { ++m; } }   // 22, a trip no fold sees through
            int t = 0;
            return relay(&t, &a[0], &b[0], 2 * m + 9) - 3 * 1378;  // 3 * the sum of i for i < 53
        }
    )";
    auto r = rt.run(src, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// A runtime-trip sum of loads: its copies do not collapse (a load is no affine addend), but
// reassociation makes them a tree, so each doubling halves the carried add chain a lane --
// the unroll pays past 4 as a collapsing reduction does. ring_array's traverse is the shape
// (a masked index, a 32-byte element that keeps the vectorizer out); string_view's byte sum
// runs 1.5x faster at 8 than at 4.
const char* kMaskedSum = R"(
    struct Elem { int a; int b; i64 c; i64 d; i64 e; }
    #noinline function masked_sum(const Elem* p, size_t head, size_t mask, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += i64(p[(head + size_t(i)) & mask].a); }
        return s;
    }
    function main() -> int {
        Elem* p = alloc(32 * 128);
        for 0..128 : k { p[k].a = int(k) * 37 % 101 - 50; }
        int bad = 0;
        for 0..120 : n {
            i64 e = i64(0);
            for 0..n : k { e += i64(p[(size_t(5) + size_t(k)) & size_t(127)].a); }
            if (masked_sum(p, 5, 127, int(n)) != e) { bad += 1; }
        }
        free(p);
        return bad;
    }
)";

TEST_CASE("flat unroll: a sum of loads unrolls past the flat cap", "[unroll][exec]") {
    {
        Runtime rt;
        auto r = rt.run(kMaskedSum, g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(r.value() == 0);
    }
    if (g_testOptLevel != OptLevel::O2) return;
    CHECK(fieldLoadsAfterO2(kMaskedSum, "masked_sum") == 8);
}

// One accumulator, but each copy's three products and their partial sum do not read it, so
// the copies' temporaries overlap and pressure grows with U even though the carried set does
// not. soa_dot's shape: six streams, 12 of 15 GPRs live at one copy -- U=4 and U=8 spill
// partial products to the stack (4 and 12 slots a body), U=2 fits, as clang chooses.
const char* kSixStreamDot = R"(
    #noinline function dot6(const int* px, const int* py, const int* pz,
                            const int* qx, const int* qy, const int* qz, int n) -> i64 {
        int s = 0;
        int i = 0;
        while (i < n) {
            s += px[i] * qx[i] + py[i] * qy[i] + pz[i] * qz[i];
            ++i;
        }
        return i64(s);
    }
    function main() -> int {
        int* a = alloc(4 * 600);
        for 0..600 : k { a[k] = int(k) * 7 % 23 - 11; }
        int bad = 0;
        for 0..100 : n {
            int e = 0;
            for 0..n : k { e += a[k] * a[k + 100] + a[k + 200] * a[k + 300] + a[k + 400] * a[k + 500]; }
            if (dot6(&a[0], &a[200], &a[400], &a[100], &a[300], &a[500], int(n)) != i64(e)) { bad += 1; }
        }
        free(a);
        return bad;
    }
)";

// A latch may compare the stepped IV while the phi carries a copy of it (`add v1, v0, 4 ;
// mov v2, v1 ; cmp v1, n`, as SLP leaves cdot4): one value, so the loop unrolls, and the
// compare re-aimed at the U-way loop's own bound is that one. Re-aiming a compare of v2
// alone left `cmp v1, n` in place, and the U-way loop's last pass ran past n into the
// sentinels. The remainder runs fewer than U passes and stays rolled: unrolled again after
// SLP, it was eight copies its trip never reached.
static const std::string kCopyLatchDot = std::string(kCdot4Fn) + R"(
    function main() -> int {
        double<128> x;
        double<128> y;
        for 0..128 : i {
            if (i < 64) { x[i] = i % 5; } else { x[i] = 1000.0; }
            y[i] = 2.0;
        }
        int bad = 0;
        i64 n = 0;
        while (n <= 64) {
            double e = 0.0;
            for 0..n : i { e += x[i] * y[i]; }
            if (cdot4(&x[0], &y[0], n) != e) { bad += 1; }
            n += 4;
        }
        return bad;
    }
)";

TEST_CASE("flat unroll: a latch comparing the stepped IV's copy unrolls to its own bound",
          "[unroll][slp][exec]") {
    const std::string fn = functionAsm(asmOfZeroExit(kCopyLatchDot), "cdot4@");
    if (g_testOptLevel != OptLevel::O2) return;   // unrolling and SLP run at -O2
    INFO(fn);
    // A loop by its back edge, `jl -> <label>` with the label starting `prefix`: the block it
    // jumps to up to the jump. The remainder's body may be its header or the preheader merged
    // into it, so its label is not fixed.
    auto accumulatesIn = [&](const char* prefix) {
        const size_t jump = fn.find(std::string("jl -> ") + prefix);
        if (jump == std::string::npos) return size_t{0};
        const size_t name = jump + 6, end = fn.find_first_of(" \n", name);
        const size_t at = fn.find(fn.substr(name, end - name) + ":");
        if (at == std::string::npos || at > jump) return size_t{0};
        const std::string body = fn.substr(at, jump - at);
        return countOf(body, "vaddpd") + countOf(body, "vfmadd");
    };
    CHECK(accumulatesIn("while.body") >= 2);
    CHECK(accumulatesIn("rangefor.rem.") == 1);
    // The remainder carries on the main loop's accumulator: no lane is moved to rebuild it.
    CHECK(countOf(fn, "vunpcklpd") + countOf(fn, "vinsertf128") == 0);
}

TEST_CASE("flat unroll: one sum whose copies' temporaries overlap unrolls only as far as they fit",
          "[unroll][exec]") {
    {
        Runtime rt;
        auto r = rt.run(kSixStreamDot, g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(r.value() == 0);
    }
    if (g_testOptLevel != OptLevel::O2) return;
    // The main body's products, three a copy: one copy or two, as the register file allows
    // (two with 15 GPRs, one when the frame pointer takes a register) -- never the four or
    // eight that spill.
    const int products = mostInOneBlockAfterO2(kSixStreamDot, "dot6", [](const Instruction& in) {
        return in.op == Op::IMUL_RR || in.op == Op::IMUL_RM;
    });
    // The loop is a vectorized sum, and these are its scalar remainder's. Under a masked tail (at
    // 512 bits) the remainder is masked vector iterations and a loop with no store has no overlap
    // check to fall back on: there is no scalar loop left to unroll.
    const Flag* tail = FlagRegistry::instance().find("loop-vectorize-masked-tail");
    REQUIRE(tail);
    if (std::string(targetVecReg()) == "zmm" && tail->asBool()) {
        CHECK(products == 0);
        return;
    }
    CHECK(products >= 3);
    CHECK(products <= 6);
}
