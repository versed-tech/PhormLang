// ============================================================================
// The loop vectorizer's recognizer.
// ============================================================================
//
// The recognizer changes no code; under `trace-loopvec` it records one verdict per
// innermost loop as the pipeline reaches the unroller. Each kernel below is a shape the
// verdict must get right: the map loop over two unrelated bases (widened, given a runtime
// overlap check), a carried distance of 1 (declined), the same address read and written
// (distance 0, widened with no check), an FP reduction (declined), and a body unrolled by
// hand (an interleave group, not a gather). The program also runs, so a recognizer that
// disturbed the code would show up as a wrong result.

#include <inphorm/ir_ops.h>             // opToString

#include <platphorm/flag_registry.h>    // FlagOverride

#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>      // kLoopVectorize, kFpReassociate, kSsaRegalloc
#include <transphorm/phorm_runtime.h>
#include <transphorm/target_isa.h>       // targetIsa().level: the qword shift's form

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>                 // runPipeline, PipelineConfig
#include <transphorm/cfg/transforms/loop_vectorize.h>
#include <transphorm/cfg/verify.h>   // phorm_verify::begin / results

#include <conphorm/catch.hpp>
#include <conphorm/fp_sum_sources.h>
#include <conphorm/listing_blocks.h>
#include <conphorm/tools.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static bool anyContains(const std::vector<std::string>& lines, const char* needle) {
    for (const std::string& s : lines)
        if (s.find(needle) != std::string::npos) return true;
    return false;
}

// The single report for function `prefix`'s innermost loop; fails the test unless
// there is exactly one. With loop-vectorize-epilogue on, a zmm loop's scalar loop is planned
// again and reports again: that second report is not the loop's own.
static LoopVecReport reportFor(const std::vector<LoopVecReport>& reports, const char* prefix) {
    std::vector<const LoopVecReport*> found;
    for (const LoopVecReport& r : reports)
        if (r.function.rfind(prefix, 0) == 0 && !anyContains(r.notes, "the epilogue of a zmm loop")) found.push_back(&r);
    INFO("function " << prefix);
    REQUIRE(found.size() == 1);
    return *found[0];
}

static std::string describe(const LoopVecReport& r) {
    std::string s = r.function + " " + r.header + ":";
    for (const std::string& d : r.declines) s += "\n  decline: " + d;
    for (const std::string& c : r.checks) s += "\n  check: " + c;
    return s;
}

// Function `fn`'s outer nest widens (`transposed`: transposing it) at the target's width -- at
// 512 bits a zmm of elements of `elemBytes` -- and at 512 bits its scalar nest widens again at
// half that, as the remainder; at 256 nothing is a remainder. With or without a range check:
// a nest over three separate allocations needs none.
static void checkOuterNestWidths(const std::vector<LoopVecReport>& reports, const char* fn, int elemBytes,
                                 bool transposed) {
    bool full = false, remainder = false;
    for (const LoopVecReport& r : reports) {
        if (r.function.rfind(fn, 0) != 0 || r.verdict == LoopVecVerdict::Decline ||
            !anyContains(r.notes, "outer loop over"))
            continue;
        if (transposed && !anyContains(r.notes, "transposed")) continue;
        const bool rem = anyContains(r.notes, "the remainder of a zmm nest");
        INFO(describe(r));
        CHECK(r.vf == (rem ? targetLanes(elemBytes) / 2 : targetLanes(elemBytes)));
        if (rem) remainder = true;
        else full = true;
    }
    INFO("function " << fn);
    CHECK(full);
    CHECK(remainder == runsAtVectorBits(512));
}

// A differential program's data helpers: fill a buffer from a seed, and fold one into a hash.
// The label of the first loop block (a `.body` or `.header` label) in one function's listing
// that executes a VZEROUPPER, or empty when none does.
std::string vzeroupperLoopLabel(const std::string& body) {
    for (const ListingBlock& b : listingBlocks(body))
        if (isLoopLabel(b.label) && b.text.find("vzeroupper") != std::string::npos) return b.label;
    return "";
}

static const char* const kFillMixFns = R"(
    function fill(double* p, i64 n, i64 seed) -> void {
        for 0..n : i { p[i] = double((i * 7 + seed) % 23); }
    }
    function mix(i64 h, double* p, i64 n) -> i64 {
        i64 r = h;
        for 0..n : i { r = r * 31 + i64(p[i]); }
        return r;
    })";

// The program's result with the vectorizer off and on: the vector loop and the scalar
// remainder must compute exactly what the scalar loop does. Every length 0..19 (each
// remainder, and lengths below VF that never enter the vector loop), guard elements past
// the end (an overrun changes the checksum), and operands that overlap at every distance
// -5..5 (the runtime check's failing side, and d == 0). The data are small integers, so
// every FP result is exact and the checksum compares bits.
static const std::string kVecDifferentialSrc = std::string(R"(
    import std;
    #noinline function saxpy(double* x, double* y, double a, i64 n) -> void {
        for 0..n : i { y[i] = y[i] + a * x[i]; }
    }
    #noinline function saxpy_f32(float* x, float* y, float a, i64 n) -> void {
        for 0..n : i { y[i] = y[i] + a * x[i]; }
    }
    #noinline function shift_add(double* x, double* y, i64 n) -> void {
        for 0..n : i { y[i] = x[i] - 1.0; }
    }
    #noinline function pair_sum(double* x, double* y, i64 n) -> void {
        for 0..n : i { y[i] = x[i] + x[i + 1]; }   // x[i + 1]'s `i + 1` IS the IV's step
    }
    #noinline function row_axpy(double* c, double* b, double a, int row, int n) -> void {
        for (int j = 0; j < n; ++j) { c[row * n + j] = c[row * n + j] + a * b[row * n + j]; }
    }
)") + kFillMixFns + R"(
    function main() -> int {
        i64 cap = 64;
        double* x = alloc(8 * cap);
        double* y = alloc(8 * cap);
        float* fx = alloc(4 * cap);
        float* fy = alloc(4 * cap);
        i64 h = 7;
        i64 n = 0;
        while (n < 20) {
            fill(x, cap, 1); fill(y, cap, 2);
            saxpy(x, y, 3.0, n);
            h = mix(h, y, cap);
            fill(y, cap, 3);
            shift_add(y +@ 8, y +@ 16, n);     // apart by 8: the check passes
            h = mix(h, y, cap);
            fill(x, cap, 7); fill(y, cap, 8);
            pair_sum(x, y, n);
            h = mix(h, y, cap);
            i64 k = -5;
            while (k <= 5) {                   // overlapping: the check fails, or d == 0
                fill(x, cap, 4);
                saxpy(x +@ 10, x +@ (10 + k), 2.0, n);
                h = mix(h, x, cap);
                ++k;
            }
            for 0..cap : i { fx[i] = float((i * 5 + 1) % 13); fy[i] = float(i % 7); }
            saxpy_f32(fx, fy, 2.0f, n);
            for 0..cap : i { h = h * 31 + i64(fy[i]); }
            fill(x, cap, 5); fill(y, cap, 6);
            row_axpy(y, x, 2.0, 1, int(n));
            h = mix(h, y, cap);
            ++n;
        }
        free(x); free(y); free(fx); free(fy);
        return int(h & 0x3FFFFFFF);
    }
)";

// Runs `src` with the loop-vectorize trace on, requiring it to return; `result` is what it
// returned. The reports that run made.
static std::vector<LoopVecReport> tracedVecRun(const std::string& src,
                                               std::optional<int64_t>& result) {
    const FlagOverride trace("trace-loopvec", "1");
    (void)takeLoopVecReports();
    {
        Runtime rt;
        result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    }
    std::vector<LoopVecReport> reports = takeLoopVecReports();
    REQUIRE(result.has_value());
    return reports;
}

// The reports of function `fn`'s loops (every one, unlike reportFor).
static std::vector<LoopVecReport> reportsOf(const std::vector<LoopVecReport>& reports, const char* fn) {
    std::vector<LoopVecReport> found;
    for (const LoopVecReport& r : reports)
        if (r.function.rfind(fn, 0) == 0) found.push_back(r);
    return found;
}

// Runs `src` (traced) and requires it to return `scalarResult`, what its scalar loops compute.
// A [vec-differential] case runs in every leg, vectorized, and in the loop-vectorize-off leg,
// scalar: both halves against the one value, each in its own process, as the gate compares any
// flag's two settings. The value is the SSA pipeline's, which fuses a multiply into its add
// from -O0 (Ssa::FpContract): the legacy allocator's pipeline does not, so its FP results are
// its own, and it vectorizes nothing to compare. Returns the run's reports.
static std::vector<LoopVecReport> requireScalarResult(const std::string& src, int64_t scalarResult) {
    std::optional<int64_t> result;
    std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    if (testUsesSsaRegalloc()) CHECK(*result == scalarResult);
    return reports;
}

// The vectorizer's verdicts apply to this process: -O2 (the SSA loop pipeline) with the
// vectorizer on, which the loop-vectorize-off leg is not.
static bool vecVerdictsApply() {
    return g_testOptLevel == OptLevel::O2 && kLoopVectorize.asBool();
}

// Runs `src`, requiring it to exit 0 and (at -O2) function `fn`'s loop to widen: that function's
// asm, or "" below -O2, where nothing widens.
std::string widenedAsm(const std::string& src, const char* fn) {
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return std::string();
    const LoopVecReport r = reportFor(reports, fn);
    INFO(describe(r));
    REQUIRE(r.verdict != LoopVecVerdict::Decline);
    return functionAsm(asmOfZeroExit(src), fn);
}

// A packed multiply, add or subtract takes its loaded operand as a memory source, as the scalar
// ops and the FMAs already do: `vmulpd ymm, ymm, [mem]`, one fused uop where `vmovupd` + `vmulpd`
// are two. A subtract folds only its subtrahend. A separate load for every vector puts
// blas.scal 12-17% behind OpenBLAS's dscal / sscal in L2. An abs's AND (blas.asum) reads its
// load as `vpand`'s memory operand, whatever move loaded it.
static const char* const kVecLoadOperandSrc = R"(
    import memory;
    import math;
    #noinline function scale(double* x, double a, int n) -> void { for 0..n : i { x[i] *= a; } }
    #noinline function absd(double* z, const double* x, int n) -> void { for 0..n : i { z[i] = fabs(x[i]); } }
    #noinline function absf(float* z, const float* x, int n) -> void { for 0..n : i { z[i] = fabs(x[i]); } }
    #noinline function diff(double* z, const double* x, const double* y, int n) -> void {
        for 0..n : i { z[i] = x[i] - y[i]; }
    }
    #noinline function sumf(float* z, const float* x, const float* y, int n) -> void {
        for 0..n : i { z[i] = x[i] + y[i]; }
    }
    #noinline function scalef(float* x, float a, int n) -> void { for 0..n : i { x[i] *= a; } }
    #noinline function difff(float* z, const float* x, const float* y, int n) -> void {
        for 0..n : i { z[i] = x[i] - y[i]; }
    }
    function main() -> int {
        const int n = 1000;
        double* x = alloc(n * 8);
        double* y = alloc(n * 8);
        double* z = alloc(n * 8);
        float* xf = alloc(n * 4);
        float* yf = alloc(n * 4);
        float* zf = alloc(n * 4);
        float* wf = alloc(n * 4);
        for 0..n : i {
            x[i] = double(i);
            y[i] = double(2 * i);
            xf[i] = float(i);
            yf[i] = float(3 * i);
        }
        scale(x, 0.5, n);
        diff(z, x, y, n);
        sumf(zf, xf, yf, n);
        difff(wf, yf, xf, n);
        scalef(xf, 0.5f, n);
        int bad = 0;
        for 0..n : i {
            if (x[i] != double(i) * 0.5) { ++bad; }
            if (z[i] != double(i) * 0.5 - double(2 * i)) { ++bad; }
            if (zf[i] != float(4 * i)) { ++bad; }
            if (wf[i] != float(2 * i)) { ++bad; }
            if (xf[i] != float(i) * 0.5f) { ++bad; }
        }
        absd(y, z, n);
        absf(yf, wf, n);
        for 0..n : i {
            if (y[i] != double(2 * i) - double(i) * 0.5) { ++bad; }
            if (yf[i] != float(2 * i)) { ++bad; }
        }
        free(x); free(y); free(z); free(xf); free(yf); free(zf); free(wf);
        return bad;
    }
)";

// The innermost loop's packed lines of `fn` naming register `reg` ("ymm", "zmm"): its vector ops
// and loads.
static std::string vecLoopLines(const char* fn, const std::string& reg) {
    std::string out;
    std::istringstream lines(innermostLoopLines(widenedAsm(kVecLoadOperandSrc, fn)));
    for (std::string l; std::getline(lines, l);)
        if (l.find(reg) != std::string::npos) out += l + "\n";
    return out;
}

// The body of the two cases below, for vectors named `reg`.
void loadOperandAt(const std::string& reg) {
    if (g_testOptLevel != OptLevel::O2) {
        requireRunsCleanNoLeak(kVecLoadOperandSrc, 0);
        return;
    }
    auto n = [&](const std::string& text, const char* op) { return countOf(text, (std::string(op) + " " + reg).c_str()); };
    const std::string scale = vecLoopLines("scale@", reg);
    INFO(scale);
    CHECK(n(scale, "vmulpd") > 0);
    CHECK(n(scale, "vmovupd") == 0);   // every load folded into its multiply
    const std::string diff = vecLoopLines("diff@", reg);
    INFO(diff);
    CHECK(n(diff, "vsubpd") > 0);
    CHECK(n(diff, "vmovupd") == n(diff, "vsubpd"));   // x's loads stay: rs1
    const std::string sumf = vecLoopLines("sumf@", reg);
    INFO(sumf);
    CHECK(n(sumf, "vaddps") > 0);
    CHECK(n(sumf, "vmovups") == n(sumf, "vaddps"));   // one of two folds
    const std::string scalef = vecLoopLines("scalef@", reg);
    INFO(scalef);
    CHECK(n(scalef, "vmulps") > 0);
    CHECK(n(scalef, "vmovups") == 0);
    const std::string difff = vecLoopLines("difff@", reg);
    INFO(difff);
    CHECK(n(difff, "vsubps") > 0);
    CHECK(n(difff, "vmovups") == n(difff, "vsubps"));
    for (const char* fn : {"absd@", "absf@"}) {
        const std::string abs = vecLoopLines(fn, reg);
        INFO(abs);
        CHECK(countOf(abs, "vpand") > 0);
        CHECK(countOf(abs, "vandp") == 0);
        CHECK(n(abs, "vmovupd") + n(abs, "vmovups") == 0);   // every load folded
    }
}

TEST_CASE("LoopVec: a packed multiply, add or subtract reads its loaded operand from memory", "[vec][loopvec][exec]") {
    if (runsAtVectorBits(256)) loadOperandAt("ymm");
}

TEST_CASE("LoopVec: a packed multiply, add or subtract reads its loaded operand from memory (512)",
          "[vec][loopvec][exec][zmm]") {
    if (runsAtVectorBits(512)) loadOperandAt("zmm");
}

// A reduction's partial sums, a 512-byte buffer, passed by value to an inlined tree after the
// loop: blas's reduce_wide at 512 bits. The copy is above the inline copy tiers, and while it
// was a memcpy CALL in the IR the buffer counted as escaped (a call took its address), so the
// sums loop stayed in memory -- a load, add and store per vector -- behind an overlap check
// against x. As a MEM_COPY until after the optimizations, the buffer promotes: the sums loop
// is left to full unrolling, with no overlap check at any width, and at 512 bits the outer
// loop keeps its sums in zmm registers.
TEST_CASE("LoopVec: a sums buffer copied by value after its loop stays in registers", "[vec][loopvec][sra][exec]") {
    const std::string src = R"(
        import memory;
        #inline function<size_t N> tree(double<N> s) -> double {
            double t = 0.0;
            for 0..N : k { t += s[k]; }
            return t;
        }
        #noinline function wide(i64 n, const double* x) -> double {
            double<64> s;
            const i64 lanes = 64;
            const i64 m = n - n % lanes;
            i64 i = 0;
            while (i < m) {
                for 0..lanes : k { s[k] += x[i + k]; }
                i += lanes;
            }
            double sum = tree(s);
            for i..n : j { sum += x[j]; }
            return sum;
        }
        function main() -> int {
            double* x = alloc(8 * 1000);
            int bad = 0;
            for 0..1000 : k { x[k] = double(k % 9); }
            for 0..1000 : n {
                double ref = 0.0;
                for 0..n : k { ref += x[k]; }
                if (wide(n, x) != ref) { ++bad; }
            }
            free(x);
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (!vecVerdictsApply()) return;
    const std::vector<LoopVecReport> wide = reportsOf(reports, "wide@");
    REQUIRE(!wide.empty());
    for (const LoopVecReport& r : wide) {
        INFO(describe(r));
        CHECK(r.checks.empty());   // the buffer is no pointer's: nothing to check it against
    }
    const std::string fnAsm = functionAsm(asmOfZeroExit(src), "wide@");
    const std::string loop = innermostLoopLines(fnAsm);
    INFO(loop);
    if (runsAtVectorBits(512)) CHECK(countOf(loop, "vaddpd zmm") == 8);
    // No LANE spilled anywhere, at any width: the exit's in-order sum reads each lane as it is
    // extracted, just before its add (slp-sink-extracts), so the vectors and the sum are all that
    // is live. Extracted all at the exit's top, past SRA's copies, 64 lanes were live at once
    // and 48 to 52 spilled.
    {
        INFO(fnAsm);
        CHECK(countOf(fnAsm, "vmovsd [rsp") == 0);
    }
    // No sums stored in the loop, at any width. Below 512 the exit's in-order sum over 64 lanes
    // needs more registers than are free, and two accumulators are spilled at the exit: their
    // stores belong on the exit edge, once, not after their def in the loop, every pass
    // (SpilledPhiLower sank an exit phi's edge store into the loop).
    CHECK(countOf(loop, "vmovupd [") + countOf(loop, "vmovdqu [") + countOf(loop, "vmovapd [") == 0);
}

TEST_CASE("LoopVec: vectorized loops compute what the scalar loops do", "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecDifferentialSrc, 774871938);
    if (!vecVerdictsApply()) return;
    // And the vector loops were really built: each kernel's loop was admitted.
    for (const char* fn : {"saxpy@", "saxpy_f32@", "shift_add@", "pair_sum@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
    }
}

TEST_CASE("LoopVec: the recognizer's verdicts on the v1 shapes", "[vec][loopvec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::string src = R"(
        import std;
        #noinline function saxpy(double* x, double* y, double a, i64 n) -> void {
            for 0..n : i { y[i] = y[i] + a * x[i]; }
        }
        #noinline function shift1(double* a, i64 n) -> void {
            for 0..n : i { a[i + 1] = a[i] * 3.0; }
        }
        #noinline function scale(double* a, i64 n) -> void {
            for 0..n : i { a[i] = a[i] * 3.0; }
        }
        #noinline function dot(double* a, double* b, i64 n) -> double {
            double s = 0.0;
            for 0..n : i { s += a[i] * b[i]; }
            return s;
        }
        #noinline function pairs(double* a, double* b, i64 n) -> void {
            for 0..n : i {
                b[2 * i] = a[2 * i] * 3.0;
                b[2 * i + 1] = a[2 * i + 1] * 3.0;
            }
        }
        function main() -> int {
            i64 n = 16;
            double* x = alloc(8 * 33);
            double* y = alloc(8 * 33);
            for 0..33 : i { x[i] = double(i); y[i] = 1.0; }
            saxpy(x, y, 2.0, n);           // y[i] = 1 + 2i, i < 16
            shift1(x, n);                  // x[1..16] = 0 (x[0] is 0); x[17] stays 17
            scale(y, n);                   // y[i] = 3 + 6i, i < 16
            double d = dot(y, y, 2);       // 3*3 + 9*9
            pairs(y, x, 8);                // x[j] = 3 * y[j], j < 16
            int bad = 0;
            if (d != 90.0) { ++bad; }
            if (x[5] != 99.0) { ++bad; }   // 3 * (3 + 30)
            if (x[15] != 279.0) { ++bad; } // 3 * (3 + 90)
            if (x[16] != 0.0) { ++bad; }
            if (x[17] != 17.0) { ++bad; }
            free(x);
            free(y);
            return bad;
        }
    )";
    std::optional<int64_t> r;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, r);
    REQUIRE(*r == 0);

    const LoopVecReport saxpy = reportFor(reports, "saxpy@");
    INFO(describe(saxpy));
    CHECK(saxpy.verdict == LoopVecVerdict::WidenWithCheck);
    CHECK(saxpy.vf == targetLanes(8));
    CHECK(saxpy.checks.size() == 1);

    const LoopVecReport shift1 = reportFor(reports, "shift1@");
    INFO(describe(shift1));
    CHECK(shift1.verdict == LoopVecVerdict::Decline);
    CHECK(anyContains(shift1.declines, "distance 1"));

    const LoopVecReport scale = reportFor(reports, "scale@");
    INFO(describe(scale));
    CHECK(scale.verdict == LoopVecVerdict::Widen);
    CHECK(scale.checks.empty());

    // Without fp-reassociate, the sum widens in order.
    const LoopVecReport dot = reportFor(reports, "dot@");
    INFO(describe(dot));
    CHECK(dot.verdict == LoopVecVerdict::Widen);

    // f64 pairs at stride 2 under an IV of step 1: interleave groups (a load and a store
    // group), checked against each other.
    const LoopVecReport pairs = reportFor(reports, "pairs@");
    INFO(describe(pairs));
    CHECK(pairs.verdict == LoopVecVerdict::WidenWithCheck);
    CHECK(!anyContains(pairs.declines, "gather"));
}

// A body unrolled by hand (`j += 4` over `c[j] .. c[j+3]`) widens as one vector per
// source iteration. Off vs on over every length 0..19 -- the source's last iteration
// runs all four lanes past `n`, which the vector loop must reproduce, guard elements
// included -- with the operands overlapping at every distance -9..9 (the check's failing
// side), a lane that broadcasts an invariant, and f32 at eight lanes. Two shapes must
// stay scalar and still compute right: a dependence BETWEEN lanes of one iteration
// (`c[j+1] = c[j] + 1`, which grouping would reorder) and an IV step that is not the VF.
static const std::string kVecGroupedSrc = std::string(R"(
    import std;
    #noinline function iu4(double* c, double* b, double a, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j] = c[j] + a * b[j];
            c[j + 1] = c[j + 1] + a * b[j + 1];
            c[j + 2] = c[j + 2] + a * b[j + 2];
            c[j + 3] = c[j + 3] + a * b[j + 3];
            j += 4;
        }
    }
    #noinline function bcast4(double* c, double* b, double a, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j] = b[j] * 2.0 + a;
            c[j + 1] = b[j + 1] * 2.0 + a;
            c[j + 2] = b[j + 2] * 2.0 + a;
            c[j + 3] = b[j + 3] * 2.0 + a;
            j += 4;
        }
    }
    #noinline function chain4(double* c, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j + 1] = c[j] + 1.0;
            c[j + 2] = c[j + 1] + 1.0;
            c[j + 3] = c[j + 2] + 1.0;
            c[j + 4] = c[j + 3] + 1.0;
            j += 4;
        }
    }
    #noinline function f8(float* c, float* b, float a, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j] = c[j] + a * b[j];         c[j + 1] = c[j + 1] + a * b[j + 1];
            c[j + 2] = c[j + 2] + a * b[j + 2]; c[j + 3] = c[j + 3] + a * b[j + 3];
            c[j + 4] = c[j + 4] + a * b[j + 4]; c[j + 5] = c[j + 5] + a * b[j + 5];
            c[j + 6] = c[j + 6] + a * b[j + 6]; c[j + 7] = c[j + 7] + a * b[j + 7];
            j += 8;
        }
    }
    #noinline function f4(float* c, float* b, float a, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j] = c[j] + a * b[j];         c[j + 1] = c[j + 1] + a * b[j + 1];
            c[j + 2] = c[j + 2] + a * b[j + 2]; c[j + 3] = c[j + 3] + a * b[j + 3];
            j += 4;
        }
    }
    // The IV read after the loop: handed to a remainder loop (tiled_unroll4's shape), the
    // stepped value returned, and the phi's own value kept in `last`.
    #noinline function rem4(double* c, double* b, double a, int n) -> void {
        int j = 0;
        int jend = (n / 4) * 4;
        while (j < jend) {
            c[j] = c[j] + a * b[j];
            c[j + 1] = c[j + 1] + a * b[j + 1];
            c[j + 2] = c[j + 2] + a * b[j + 2];
            c[j + 3] = c[j + 3] + a * b[j + 3];
            j += 4;
        }
        while (j < n) { c[j] = c[j] + a * b[j]; ++j; }
    }
    #noinline function endj(double* c, double* b, int n) -> int {
        int j = 0;
        while (j < n) { c[j] = b[j] + 1.0; ++j; }
        return j;
    }
    #noinline function lastj(double* c, double* b, int n) -> int {
        int j = 0;
        int last = -1;
        while (j < n) { c[j] = b[j] * 2.0; last = j; ++j; }
        return last;
    }
)") + kFillMixFns + R"(
    function main() -> int {
        i64 cap = 96;
        double* x = alloc(8 * cap);
        double* y = alloc(8 * cap);
        float* fx = alloc(4 * cap);
        float* fy = alloc(4 * cap);
        i64 h = 7;
        int n = 0;
        while (n < 20) {
            fill(x, cap, 1); fill(y, cap, 2);
            iu4(y +@ 4, x +@ 4, 3.0, n);
            h = mix(mix(h, y, cap), x, cap);
            int k = -9;
            while (k <= 9) {
                fill(x, cap, 4);
                iu4(x +@ 30, x +@ (30 + k), 2.0, n);
                h = mix(h, x, cap);
                ++k;
            }
            fill(x, cap, 5); fill(y, cap, 6);
            bcast4(y +@ 4, x +@ 4, 1.0, n);
            h = mix(h, y, cap);
            fill(y, cap, 9);
            chain4(y +@ 4, n);
            h = mix(h, y, cap);
            for 0..cap : i { fx[i] = float((i * 5 + 1) % 13); fy[i] = float(i % 7); }
            f8(fy +@ 8, fx +@ 8, 2.0f, n);
            for 0..cap : i { h = h * 31 + i64(fy[i]); }
            for 0..cap : i { fy[i] = float(i % 7); }
            f4(fy +@ 8, fx +@ 8, 2.0f, n);
            for 0..cap : i { h = h * 31 + i64(fy[i]); }
            fill(x, cap, 3); fill(y, cap, 4);
            rem4(y +@ 4, x +@ 4, 2.0, n);
            h = mix(h, y, cap);
            fill(y, cap, 5);
            h = h * 31 + i64(endj(y +@ 4, x +@ 4, n));
            h = h * 31 + i64(lastj(y +@ 4, x +@ 4, n));
            h = mix(h, y, cap);
            ++n;
        }
        free(x); free(y); free(fx); free(fy);
        return int(h & 0x3FFFFFFF);
    }
)";

// At 512 bits a group of four doubles is half a zmm: two consecutive iterations' groups a vector
// (one load of 64 bytes, every lane its member's statement).
TEST_CASE("LoopVec: a hand-unrolled body of 32 bytes is two groups a zmm at 512 bits", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = codeDumpOf(kVecGroupedSrc, "asm");
    for (const char* fn : { "iu4@", "bcast4@", "rem4@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        REQUIRE(!loop.empty());
        CHECK(countOf(loop, "zmm") > 0);
    }
}

TEST_CASE("LoopVec M3: a hand-unrolled body computes what the scalar loop does",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecGroupedSrc, 631920404);
    if (!vecVerdictsApply()) return;
    // Every function's loops (LoopVersion's two copies included) get the same verdict.
    auto verdicts = [&](const char* prefix) {
        std::vector<const LoopVecReport*> out;
        for (const LoopVecReport& r : reports)
            if (r.function.rfind(prefix, 0) == 0) out.push_back(&r);
        return out;
    };
    for (const char* fn : {"iu4@", "bcast4@", "f8@", "rem4@", "endj@", "lastj@"}) {
        const auto rs = verdicts(fn);
        INFO("function " << fn);
        REQUIRE(!rs.empty());
        for (const LoopVecReport* r : rs) {
            INFO(describe(*r));
            CHECK(r->verdict != LoopVecVerdict::Decline);
        }
    }
    // chain4's lanes feed each other: store-to-load forwarding hands lane 0's sum straight
    // to lane 1, so the lanes are not isomorphic; were it not forwarded, the same-iteration
    // dependence between lanes declines it. Either reason keeps it scalar.
    for (const LoopVecReport* r : verdicts("chain4@")) {
        INFO(describe(*r));
        CHECK(r->verdict == LoopVecVerdict::Decline);
        CHECK((anyContains(r->declines, "between lanes") ||
               anyContains(r->declines, "is not lane 0 again")));
    }
    CHECK(!verdicts("chain4@").empty());
    for (const LoopVecReport* r : verdicts("f4@")) {
        INFO(describe(*r));
        CHECK(r->verdict == LoopVecVerdict::Decline);
        CHECK(anyContains(r->declines, "is not the VF"));
    }
    CHECK(!verdicts("f4@").empty());
}

// A body unrolled by hand into a group of 64 bytes (8 doubles, 16 floats or ints): one group a
// zmm at a 512-bit target, where 256 bits decline it (its step is not the VF). Every length
// 0..39, the operands overlapping at every distance -17..17 (the check's failing side). Each
// result checked against the scalar formula a call computes.
static const char* kVecGrouped64Src = R"(
    import std;
    #noinline function d8(double* c, double* b, double a, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j] = a * b[j] - c[j];             c[j + 1] = a * b[j + 1] - c[j + 1];
            c[j + 2] = a * b[j + 2] - c[j + 2]; c[j + 3] = a * b[j + 3] - c[j + 3];
            c[j + 4] = a * b[j + 4] - c[j + 4]; c[j + 5] = a * b[j + 5] - c[j + 5];
            c[j + 6] = a * b[j + 6] - c[j + 6]; c[j + 7] = a * b[j + 7] - c[j + 7];
            j += 8;
        }
    }
    #noinline function f16(float* c, float* b, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j] = b[j] * 2.0;           c[j + 1] = b[j + 1] * 2.0;   c[j + 2] = b[j + 2] * 2.0;
            c[j + 3] = b[j + 3] * 2.0;   c[j + 4] = b[j + 4] * 2.0;   c[j + 5] = b[j + 5] * 2.0;
            c[j + 6] = b[j + 6] * 2.0;   c[j + 7] = b[j + 7] * 2.0;   c[j + 8] = b[j + 8] * 2.0;
            c[j + 9] = b[j + 9] * 2.0;   c[j + 10] = b[j + 10] * 2.0; c[j + 11] = b[j + 11] * 2.0;
            c[j + 12] = b[j + 12] * 2.0; c[j + 13] = b[j + 13] * 2.0; c[j + 14] = b[j + 14] * 2.0;
            c[j + 15] = b[j + 15] * 2.0;
            j += 16;
        }
    }
    #noinline function ints16(int* c, int* b, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j] = b[j] + 3;           c[j + 1] = b[j + 1] + 3;   c[j + 2] = b[j + 2] + 3;
            c[j + 3] = b[j + 3] + 3;   c[j + 4] = b[j + 4] + 3;   c[j + 5] = b[j + 5] + 3;
            c[j + 6] = b[j + 6] + 3;   c[j + 7] = b[j + 7] + 3;   c[j + 8] = b[j + 8] + 3;
            c[j + 9] = b[j + 9] + 3;   c[j + 10] = b[j + 10] + 3; c[j + 11] = b[j + 11] + 3;
            c[j + 12] = b[j + 12] + 3; c[j + 13] = b[j + 13] + 3; c[j + 14] = b[j + 14] + 3;
            c[j + 15] = b[j + 15] + 3;
            j += 16;
        }
    }
    // An integer body: its loads' copies and adds are lane ops too (they crashed the widener at
    // every width, never recorded as covered by lane 0).
    #noinline function ints8(int* c, int* b, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j] = b[j] - 9;         c[j + 1] = b[j + 1] - 9; c[j + 2] = b[j + 2] - 9; c[j + 3] = b[j + 3] - 9;
            c[j + 4] = b[j + 4] - 9; c[j + 5] = b[j + 5] - 9; c[j + 6] = b[j + 6] - 9; c[j + 7] = b[j + 7] - 9;
            j += 8;
        }
    }
    // A lane per immediate: no lane is lane 0 again, so it stays scalar.
    #noinline function imms8(int* c, int* b, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j] = b[j] + 1;         c[j + 1] = b[j + 1] + 2; c[j + 2] = b[j + 2] + 3; c[j + 3] = b[j + 3] + 4;
            c[j + 4] = b[j + 4] + 5; c[j + 5] = b[j + 5] + 6; c[j + 6] = b[j + 6] + 7; c[j + 7] = b[j + 7] + 8;
            j += 8;
        }
    }
    // Products strength reduction makes LEAs differing only in their scale (`[x + x*2]`, `[x + x*4]`,
    // `[x + x*8]`): no lane is lane 0 again (they all read as `* 3` before the address shape was
    // compared).
    #noinline function lea8(int* c, int* b, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j] = b[j] * 3;         c[j + 1] = b[j + 1] * 5; c[j + 2] = b[j + 2] * 9; c[j + 3] = b[j + 3] * 3;
            c[j + 4] = b[j + 4] * 5; c[j + 5] = b[j + 5] * 9; c[j + 6] = b[j + 6] * 3; c[j + 7] = b[j + 7] * 5;
            j += 8;
        }
    }
    // Iteration t + 1 reads what iteration t stored (a distance of one): one group a vector keeps
    // the order, two groups a zmm (a 32-byte group at 512 bits) would not.
    #noinline function carry4(double* c, int n) -> void {
        int j = 0;
        while (j < n) {
            c[j + 4] = c[j] * 0.5 + 1.0;     c[j + 5] = c[j + 1] * 0.5 + 1.0;
            c[j + 6] = c[j + 2] * 0.5 + 1.0; c[j + 7] = c[j + 3] * 0.5 + 1.0;
            j += 4;
        }
    }
    #noinline function rd(double x) -> double { return x; }
    function main() -> int {
        const int cap = 160;
        double* x = alloc(8 * cap); double* e = alloc(8 * cap);
        float* fx = alloc(4 * cap); float* fe = alloc(4 * cap);
        int* ix = alloc(4 * cap); int* ie = alloc(4 * cap);
        int bad = 0;
        for 0..40 : n {
            for -17..18 : k {
                // The expected memory: the scalar loop's, run on a copy through a call.
                for 0..cap : i { x[i] = double(int(i) % 11) - 3.0; e[i] = x[i]; }
                int j = 0;
                while (j < int(n)) {
                    for 0..8 : l { e[40 + j + int(l)] = 2.0 * rd(e[40 + k + j + int(l)]) - rd(e[40 + j + int(l)]); }
                    j += 8;
                }
                d8(x +@ 40, x +@ (40 + k), 2.0, int(n));
                for 0..cap : i { if (x[i] != e[i]) { bad += 1; } }
                for 0..cap : i { fx[i] = float(int(i) % 7) - 2.0; fe[i] = fx[i]; }
                j = 0;
                while (j < int(n)) {
                    for 0..16 : l { fe[40 + j + int(l)] = fe[40 + k + j + int(l)] * float(rd(2.0)); }
                    j += 16;
                }
                f16(fx +@ 40, fx +@ (40 + k), int(n));
                for 0..cap : i { if (fx[i] != fe[i]) { bad += 1; } }
                for 0..cap : i { ix[i] = int(i) * 5 - 60; ie[i] = ix[i]; }
                j = 0;
                while (j < int(n)) {
                    for 0..16 : l { ie[40 + j + int(l)] = ie[40 + k + j + int(l)] + int(rd(3.0)); }
                    j += 16;
                }
                ints16(ix +@ 40, ix +@ (40 + k), int(n));
                for 0..cap : i { if (ix[i] != ie[i]) { bad += 1; } }
                for 0..cap : i { ix[i] = int(i) * 3 + 7; ie[i] = ix[i]; }
                j = 0;
                while (j < int(n)) {
                    for 0..8 : l { ie[40 + j + int(l)] = ie[40 + k + j + int(l)] - int(rd(9.0)); }
                    j += 8;
                }
                ints8(ix +@ 40, ix +@ (40 + k), int(n));
                for 0..cap : i { if (ix[i] != ie[i]) { bad += 1; } }
                for 0..cap : i { ix[i] = int(i) * 3 + 7; ie[i] = ix[i]; }
                j = 0;
                while (j < int(n)) {
                    for 0..8 : l { ie[40 + j + int(l)] = ie[40 + k + j + int(l)] + int(l) + int(rd(1.0)); }
                    j += 8;
                }
                imms8(ix +@ 40, ix +@ (40 + k), int(n));
                for 0..cap : i { if (ix[i] != ie[i]) { bad += 1; } }
                for 0..cap : i { ix[i] = int(i) * 3 + 7; ie[i] = ix[i]; }
                j = 0;
                while (j < int(n)) {
                    for 0..8 : l {
                        const int m = int(l) % 3 == 0 ? 3 : int(l) % 3 == 1 ? 5 : 9;
                        ie[40 + j + int(l)] = ie[40 + k + j + int(l)] * m * int(rd(1.0));
                    }
                    j += 8;
                }
                lea8(ix +@ 40, ix +@ (40 + k), int(n));
                for 0..cap : i { if (ix[i] != ie[i]) { bad += 1; } }
            }
            for 0..cap : i { x[i] = double(int(i) % 7) - 2.0; e[i] = x[i]; }
            int j = 0;
            while (j < int(n)) {
                for 0..4 : l { e[40 + j + 4 + int(l)] = rd(e[40 + j + int(l)]) * 0.5 + 1.0; }
                j += 4;
            }
            carry4(x +@ 40, int(n));
            for 0..cap : i { if (x[i] != e[i]) { bad += 1; } }
        }
        free(x); free(e); free(fx); free(fe); free(ix); free(ie);
        return bad;
    }
)";

// An outer loop widened across its IV, each lane its own inner-loop reduction (naive
// matmul's j around k). Off vs on for every n 0..13 with C disjoint, and overlapping B and
// A at several offsets (the nest's range check failing, which the scalar nest then runs);
// then n around the interleaved vector iteration's multiples.
// Two shapes stay scalar and still compute right: an inner loop whose trip moves with the
// outer IV (each lane a different count) and a store to one address from every lane.
static const char* kVecOuterSrc = R"(
    import std;
    #noinline function naive(double* A, double* B, double* C, int n) -> void {
        for 0..n : i {
            for 0..n : j {
                double acc = 0.0;
                for 0..n : k { acc = acc + A[i * n + k] * B[k * n + j]; }
                C[i * n + j] = acc;
            }
        }
    }
    // The bench kernel's spelling, widened out of line and inlined into its one caller, a
    // constant-size driver beside two more loops: there IndVars' seeds grew a preheader
    // that other IVs' staged edits pointed into (a use-after-free ASan reports in
    // naiveconst). A second caller would stop the inlining that shape needs.
    function naivei(double* A, double* B, double* C, int n) -> void {
        for 0..n : i {
            for 0..n : j {
                double acc = 0.0;
                for 0..n : k {
                    acc = acc + *(A +@ (i*n + k)) * *(B +@ (k*n + j));
                }
                *(C +@ (i*n + j)) = acc;
            }
        }
    }
    #noinline function naiveconst() -> i64 {
        int n = 64;
        double* A = alloc(8 * n * n);
        double* B = alloc(8 * n * n);
        double* C = alloc(8 * n * n);
        for 0..n*n : t { A[t] = double(t % 7); B[t] = double(t % 5); }
        naivei(A, B, C, n);
        double s = 0.0;
        for 0..n*n : t { s = s + C[t]; }
        free(A); free(B); free(C);
        return i64(s);
    }
    #noinline function naivef(float* A, float* B, float* C, int n) -> void {
        for 0..n : i {
            for 0..n : j {
                float acc = float(0.0);
                for 0..n : k { acc = acc + A[i * n + k] * B[k * n + j]; }
                C[i * n + j] = acc;
            }
        }
    }
    #noinline function tri(double* B, double* C, int n) -> void {
        for 0..n : j {
            double acc = 0.0;
            for 0..j : k { acc = acc + B[k * n + j]; }
            C[j] = acc;
        }
    }
    #noinline function last(double* B, double* C, int n) -> void {
        for 0..n : j {
            double acc = 0.0;
            for 0..n : k { acc = acc + B[k * n + j]; }
            C[0] = acc;
        }
    }
    function fill(double* p, i64 cnt, i64 seed) -> void {
        for 0..cnt : i { p[i] = double((i * 7 + seed) % 23) - 11.0; }
    }
    function mix(i64 h, double* p, i64 cnt) -> i64 {
        i64 r = h;
        for 0..cnt : i { r = r * 31 + i64(p[i] * 4.0); }
        return r;
    }
    function main() -> int {
        i64 cap = 900;
        double* buf = alloc(8 * cap);
        float* fa = alloc(4 * 256);
        float* fb = alloc(4 * 256);
        float* fc = alloc(4 * 256);
        i64 h = 7;
        int n = 0;
        while (n < 14) {
            fill(buf, cap, 3);
            naive(buf, buf +@ 300, buf +@ 600, n);
            h = mix(h, buf, cap);
            i64 off = -9;
            while (off <= 9) {
                fill(buf, cap, 5);
                naive(buf, buf +@ 300, buf +@ (300 + off * 3), n);
                h = mix(h, buf, cap);
                fill(buf, cap, 6);
                naive(buf +@ 300, buf +@ 600, buf +@ (300 + off * 2), n);
                h = mix(h, buf, cap);
                off += 3;
            }
            for 0..256 : i { fa[i] = float(i % 5) - 2.0f; fb[i] = float(i % 7) - 3.0f; fc[i] = 0.0f; }
            naivef(fa, fb, fc, n);
            for 0..256 : i { h = h * 31 + i64(fc[i]); }
            fill(buf, cap, 8);
            tri(buf, buf +@ 600, n);
            last(buf, buf +@ 700, n);
            h = mix(h, buf, cap);
            ++n;
        }
        // Past one interleaved vector iteration (VF 4 x IC 4 = 16 doubles, 8 x 4 = 32
        // floats), either side of its multiples: the vector nest, then the remainder.
        i64 bigCap = 3 * 41 * 41;
        double* big = alloc(8 * bigCap);
        float* ga = alloc(4 * 34 * 34);
        float* gb = alloc(4 * 34 * 34);
        float* gc = alloc(4 * 34 * 34);
        int m = 15;
        while (m <= 40) {
            i64 mm = i64(m) * m;
            fill(big, bigCap, 4);
            naive(big, big +@ mm, big +@ (2 * mm), m);
            h = mix(h, big, bigCap);
            fill(big, bigCap, 9);
            naive(big, big +@ mm, big +@ (mm + 5), m);
            h = mix(h, big, bigCap);
            if (m <= 34) {
                for 0..mm : i { ga[i] = float(i % 5) - 2.0f; gb[i] = float(i % 7) - 3.0f; gc[i] = 0.0f; }
                naivef(ga, gb, gc, m);
                for 0..mm : i { h = h * 31 + i64(gc[i]); }
            }
            ++m;
        }
        h = h * 31 + naiveconst();
        free(big); free(ga); free(gb); free(gc);
        free(buf); free(fa); free(fb); free(fc);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec M4: an outer loop widened across its IV computes what the scalar nest does",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecOuterSrc, 431105011);
    if (!vecVerdictsApply()) return;
    // naive / naivef: LoopVersion's fast copy of the j loop widens (its original copy, the
    // fallback when the no-wrap check fails, may not). naivei is called once and expands into
    // naiveconst, which has no out-of-line copy of it left: its loop widens THERE.
    for (const char* fn : {"naive@", "naiveconst@", "naivef@"})
        checkOuterNestWidths(reports, fn, std::string(fn) == "naivef@" ? 4 : 8, false);
    // tri: nothing widens. Its j loop may not even be an outer candidate -- LoopVersion
    // copies the inner loop, and a loop with two inner loops is not one the outer-loop widening takes.
    for (const LoopVecReport& r : reports) {
        if (r.function.rfind("tri@", 0) != 0) continue;
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::Decline);
    }
    bool lastDeclined = false;
    for (const LoopVecReport& r : reports) {
        if (r.function.rfind("last@", 0) != 0) continue;
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::Decline);
        if (anyContains(r.declines, "one address for every lane")) lastDeclined = true;
    }
    CHECK(lastDeclined);
}

// A map loop over two Arrays calling `exp` or `log`, each inlined. The loop reads each Array's
// data pointer from its header, which LICM must hoist for the loop to widen: the inlined body's
// struct copies between locals (its ExpParts argument and result) clobber nothing but their own
// slots, and the memory phi where its fast and slow paths merge, both arms coming back round to
// the loop header, is the header's own state. Each stopped the clobber walk until 2026-12-10, and
// the loop stayed scalar.
static const char* kVecArrayMathSrc = R"(
    import array;
    import math;
    import memory;
    #noinline function exp_all(const double[] x, double[] y) -> void {
        for 0..len(x) : i { y[i] = exp(x[i]); }
    }
    #noinline function log_all(const double[] x, double[] y) -> void {
        for 0..len(x) : i { y[i] = log(x[i]); }
    }
    function main() -> int {
        double[] x;
        double[] e;
        double[] l;
        for 0..1003 : i {
            push(x, i / 7.0 - 60.0);
            push(e, 0.0);
            push(l, 0.0);
        }
        exp_all(x, e);
        for 0..len(x) : i { x[i] = e[i] + 0.5; }
        log_all(x, l);
        u64 h = 1469598103934665603;
        for 0..len(x) : i {
            h = (h ^ bit_cast<u64>(e[i])) * 1099511628211;
            h = (h ^ bit_cast<u64>(l[i])) * 1099511628211;
        }
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec: a loop over Arrays calling exp or log widens and computes what the scalar loop does",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecArrayMathSrc, 63570325);
    if (!vecVerdictsApply()) return;
    for (const char* fn : {"exp_all@", "log_all@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::WidenWithCheck);
    }
}

// A nest whose access is contiguous along the inner loop and strided along the outer one --
// a transpose, trsm's copies of B into row-major scratch and back. The outer loop widens, the
// strided access moves as whole vectors transposed in registers, K in chunks of VF and a
// remainder. Over shapes either side of VF (and of the chunk), B overlapping the scratch, and
// stores that are not one write per address (w == 1, overlapping columns) -- each must give the
// scalar nest's result, which a copy reproduces exactly.
static const char* kVecTransposeSrc = R"(
    import std;
    #noinline function tr_in(const float* b, i64 ldb, float* s, i64 w, i64 m, i64 cw) -> void {
        for 0..cw : c {
            const float* bc = b +@ c * ldb;
            for 0..m : r { s[r * w + c] = bc[r]; }
        }
    }
    #noinline function tr_out(float* b, i64 ldb, const float* s, i64 w, i64 m, i64 cw) -> void {
        for 0..cw : c {
            float* bc = b +@ c * ldb;
            for 0..m : r { bc[r] = s[r * w + c]; }
        }
    }
    #noinline function tr_scale(const float* b, i64 ldb, float* s, i64 w, i64 m, i64 cw, float alpha) -> void {
        for 0..cw : c {
            const float* bc = b +@ c * ldb;
            for 0..m : r { s[r * w + c] = alpha * bc[r]; }
        }
    }
    // The DIRECT shape (while loops, no range-for guard): L's header falls straight into K, so
    // K's preheader is L's header -- which once mapped onto the chunk preheader and made the
    // vector nest's preheader jump to itself (bench linalg_lite.transpose spun forever).
    #noinline function tr_while(const double* a, double* t, i64 n) -> void {
        i64 i = 0;
        while (i < n) {
            i64 j = 0;
            while (j < n) {
                t[j * n + i] = a[i * n + j];
                ++j;
            }
            ++i;
        }
    }
    // Range-for over one n: the inner guard repeats the outer entry test and is eliminated,
    // leaving the direct shape (the bench kernel's own form).
    #noinline function tr_square(const double* a, double* t, i64 n) -> void {
        for 0..n : i {
            const i64 row = i * n;
            for 0..n : j { t[j * n + i] = a[row + j]; }
        }
    }
    #noinline function tr_in_d(const double* b, i64 ldb, double* s, i64 w, i64 m, i64 cw) -> void {
        for 0..cw : c {
            const double* bc = b +@ c * ldb;
            for 0..m : r { s[r * w + c] = bc[r]; }
        }
    }
    #noinline function tr_out_d(double* b, i64 ldb, const double* s, i64 w, i64 m, i64 cw) -> void {
        for 0..cw : c {
            double* bc = b +@ c * ldb;
            for 0..m : r { bc[r] = s[r * w + c]; }
        }
    }
    function fillf(float* p, i64 cnt, i64 seed) -> void {
        for 0..cnt : i { p[i] = float((i * 7 + seed) % 29) - 14.0f; }
    }
    function filld(double* p, i64 cnt, i64 seed) -> void {
        for 0..cnt : i { p[i] = double((i * 5 + seed) % 31) - 15.0; }
    }
    function mixf(i64 h, const float* p, i64 cnt) -> i64 {
        i64 r = h;
        for 0..cnt : i { r = r * 31 + i64(p[i] * 2.0f); }
        return r;
    }
    function mixd(i64 h, const double* p, i64 cnt) -> i64 {
        i64 r = h;
        for 0..cnt : i { r = r * 31 + i64(p[i] * 2.0); }
        return r;
    }
    function main() -> int {
        const i64 cap = 2048;
        float* fb = alloc(4 * cap);
        float* fs = alloc(4 * cap);
        double* db = alloc(8 * cap);
        double* ds = alloc(8 * cap);
        i64 h = 11;
        i64<26> ms;
        for 0..i64(20) : k { ms[k] = k; }
        ms[20] = 31; ms[21] = 32; ms[22] = 33; ms[23] = 39; ms[24] = 40; ms[25] = 41;
        for 0..26 : mi {
            const i64 m = ms[mi];
            for 0..i64(19) : cw {
                const i64 ldb = m + 3;
                const i64 w = cw + 2;
                fillf(fb, cap, m + cw); fillf(fs, cap, 1);
                tr_in(fb, ldb, fs, w, m, cw);
                h = mixf(h, fs, cap);
                fillf(fb, cap, 2);
                tr_out(fb, ldb, fs, w, m, cw);
                h = mixf(h, fb, cap);
                tr_scale(fb, ldb, fs, w, m, cw, 1.5f);
                h = mixf(h, fs, cap);
                filld(db, cap, m * 3 + cw); filld(ds, cap, 4);
                tr_in_d(db, ldb, ds, w, m, cw);
                h = mixd(h, ds, cap);
                filld(db, cap, 5);
                tr_out_d(db, ldb, ds, w, m, cw);
                h = mixd(h, db, cap);
            }
        }
        for 0..i64(20) : n {
            filld(db, cap, n); filld(ds, cap, 9);
            tr_while(db, ds, n);
            h = mixd(h, ds, cap);
            filld(ds, cap, 10);
            tr_square(db, ds, n);
            h = mixd(h, ds, cap);
        }
        // B overlapping the scratch, either side.
        for 0..i64(9) : k {
            const i64 off = k * 37 - 150;
            fillf(fb, cap, k);
            tr_in(fb +@ 400, 20, fb +@ (400 + off), 13, 17, 11);
            h = mixf(h, fb, cap);
            filld(db, cap, k);
            tr_out_d(db +@ 400, 20, db +@ (400 + off), 13, 17, 11);
            h = mixd(h, db, cap);
        }
        // Not one write per address: w == 1 (the scratch rows overlap) and ldb == 1 (B's columns do).
        fillf(fb, cap, 3); fillf(fs, cap, 6);
        tr_in(fb, 20, fs, 1, 17, 11);
        h = mixf(h, fs, cap);
        filld(db, cap, 7); filld(ds, cap, 8);
        tr_out_d(db, 1, ds, 13, 17, 11);
        h = mixd(h, db, cap);
        free(fb); free(fs); free(db); free(ds);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec M6: a transposing nest widens its outer loop and computes what the scalar nest does",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecTransposeSrc, 519053871);
    if (!vecVerdictsApply()) return;
    for (const char* fn : {"tr_in@", "tr_out@", "tr_scale@", "tr_in_d@", "tr_out_d@", "tr_while@", "tr_square@"}) {
        const bool f32 = std::string(fn).rfind("_d@") == std::string::npos && std::string(fn) != "tr_while@" &&
                         std::string(fn) != "tr_square@";
        checkOuterNestWidths(reports, fn, f32 ? 4 : 8, true);
    }
}

// The opt-in `fp-reassociate`: an FP sum the loop carries is widened to a partial sum per
// lane (and ParallelAcc splits the unrolled vector chain across accumulators), the lanes
// added into the start at the loop's end. With the flag off the sum widens IN ORDER (a
// scalar the lanes are added into one by one). Every input is a small integer, so every
// order sums exactly and the program checks itself: 0 when each total is right, with the
// flag off and on, at every n 0..40 (the vector loop, its remainder, and neither). `prefix`
// reads its partial sum in the loop and stays scalar.
static const char* kVecReduceSrc = R"(
    import std;
    #noinline function dot(double* a, double* b, int n) -> double {
        double s = 0.5;
        for 0..n : i { s = s + a[i] * b[i]; }
        return s;
    }
    #noinline function dotf(float* a, float* b, int n) -> float {
        float s = float(0.5);
        for 0..n : i { s = s + a[i] * b[i]; }
        return s;
    }
    #noinline function down(double* a, int n) -> double {
        double s = 1000.0;
        for 0..n : i { s = s - a[i]; }
        return s;
    }
    #noinline function twice(double* a, int n) -> double {
        double s = 0.0;
        for 0..n : i { s = s + a[i]; }
        double t = s * 2.0;
        return t + s;
    }
    #noinline function prefix(double* a, double* out, int n) -> double {
        double s = 0.0;
        for 0..n : i { s = s + a[i]; out[i] = s; }
        return s;
    }
    function main() -> int {
        double* a = alloc(8 * 64);
        double* b = alloc(8 * 64);
        double* o = alloc(8 * 64);
        float* fa = alloc(4 * 64);
        float* fb = alloc(4 * 64);
        for 0..64 : i {
            a[i] = double(i % 7) - 3.0; b[i] = double(i % 5) + 1.0;
            fa[i] = float(i % 7) - 3.0f; fb[i] = float(i % 5) + 1.0f;
        }
        int bad = 0;
        for 0..41 : n {
            i64 e = 0;
            i64 d = 0;
            for 0..n : i { e = e + i64((i % 7) - 3) * i64(i % 5 + 1); d = d + i64((i % 7) - 3); }
            if (dot(a, b, int(n)) != double(e) + 0.5) { bad += 1; }
            if (dotf(fa, fb, int(n)) != float(e) + 0.5f) { bad += 1; }
            if (down(a, int(n)) != 1000.0 - double(d)) { bad += 1; }
            if (twice(a, int(n)) != 3.0 * double(d)) { bad += 1; }
            if (prefix(a, o, int(n)) != double(d)) { bad += 1; }
            i64 run = 0;
            for 0..n : i { run = run + i64((i % 7) - 3); if (o[i] != double(run)) { bad += 1; } }
        }
        free(a); free(b); free(o); free(fa); free(fb);
        return bad;
    }
)";

// The FP sums widen, in order without fp-reassociate and per lane with it, and every total is
// kept; a prefix sum read in the loop declines either way. In order, a sum of values as loaded
// (`down`, `twice`) stays the scalar loop: its lanes would compute nothing and the add chain
// bounds it. One check for both settings, each in its own process (the default legs, and
// fp-reassociate-on).
static void checkVecReduce(bool reassociate) {
    std::optional<int64_t> r;
    const std::vector<LoopVecReport> reports = tracedVecRun(kVecReduceSrc, r);
    CHECK(*r == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    for (const char* fn : {"dot@", "dotf@", "down@", "twice@"}) {
        const bool loadsOnly = std::string(fn) == "down@" || std::string(fn) == "twice@";
        bool widened = false, loadSumDeclined = false;
        for (const LoopVecReport& rep : reports) {
            if (rep.function.rfind(fn, 0) != 0) continue;
            if (rep.verdict != LoopVecVerdict::Decline) widened = true;
            else if (anyContains(rep.declines, "in-order FP sums of values as loaded")) loadSumDeclined = true;
        }
        INFO("function " << fn);
        if (loadsOnly && !reassociate) {
            CHECK(!widened);
            CHECK(loadSumDeclined);
        } else {
            CHECK(widened);
        }
    }
    bool prefixDeclined = false;
    for (const LoopVecReport& rep : reports) {
        if (rep.function.rfind("prefix@", 0) != 0) continue;
        INFO(describe(rep));
        CHECK(rep.verdict == LoopVecVerdict::Decline);
        if (anyContains(rep.declines, "partial sum is read in the loop")) prefixDeclined = true;
    }
    CHECK(prefixDeclined);
}

TEST_CASE("LoopVec D4: an FP sum widens in order and keeps every total", "[vec][loopvec]") {
    checkVecReduce(false);
}

TEST_CASE("LoopVec D4: fp-reassociate widens an FP sum and keeps every total (needs PHORM_FP_REASSOCIATE=1)",
          "[.fp-reassociate-on]") {
    requireLegFlag("fp-reassociate", 1, "fp-reassociate-on");
    checkVecReduce(true);
}


// A sum kept in memory (`tmp[i] = tmp[i] + A[i*n+j] * x[j]`, atax / gesummv: the
// store-to-load forward leaves a carried sum written back every iteration) and an
// invariant load (`y[j] += A[i*n+j] * tmp[i]`) widen under runtime checks that the address
// meets no stream of the loop, nor the other sum's. The write-back is done once, after the
// vector loop. Every n 0..20, with the arrays disjoint and with tmp INSIDE another array
// (the checks must send those to the scalar loop): the same result vectorized or not.
static const char* kVecMemSumSrc = R"(
    import std;
    #noinline function rowsum(double* A, double* x, double* tmp, int n) -> void {
        for 0..n : i {
            tmp[i] = 0.0;
            for 0..n : j { tmp[i] = tmp[i] + A[i * n + j] * x[j]; }
        }
    }
    #noinline function twosum(double* A, double* B, double* x, double* t, double* y, int n) -> void {
        for 0..n : i {
            t[i] = 0.0;
            y[i] = 0.0;
            for 0..n : j {
                t[i] = A[i * n + j] * x[j] + t[i];
                y[i] = B[i * n + j] * x[j] + y[i];
            }
        }
    }
    #noinline function axpyrow(double* A, double* tmp, double* y, int n) -> void {
        for 0..n : i {
            for 0..n : j { y[j] = y[j] + A[i * n + j] * tmp[i]; }
        }
    }
    function fill(double* p, i64 cnt, i64 seed) -> void {
        for 0..cnt : k { p[k] = double((k * 3 + seed) % 7) - 3.0; }
    }
    function mix(i64 h, double* p, i64 cnt) -> i64 {
        i64 r = h;
        for 0..cnt : k { r = r * 31 + i64(p[k]); }
        return r;
    }
    function main() -> int {
        i64 cap = 4000;
        double* buf = alloc(8 * cap);
        i64 h = 7;
        int n = 0;
        while (n <= 20) {
            i64 nn = i64(n) * n;
            fill(buf, cap, 1);
            rowsum(buf, buf +@ 1000, buf +@ 2000, n);
            h = mix(h, buf, cap);
            fill(buf, cap, 2);
            rowsum(buf, buf +@ 1000, buf +@ (1000 + n / 2), n);     // tmp inside x
            h = mix(h, buf, cap);
            fill(buf, cap, 3);
            rowsum(buf, buf +@ 1000, buf +@ (nn / 2), n);           // tmp inside A
            h = mix(h, buf, cap);
            fill(buf, cap, 4);
            twosum(buf, buf +@ 500, buf +@ 1000, buf +@ 2000, buf +@ 3000, n);
            h = mix(h, buf, cap);
            fill(buf, cap, 5);
            twosum(buf, buf +@ 500, buf +@ 1000, buf +@ 2000, buf +@ 2000, n);  // t == y
            h = mix(h, buf, cap);
            fill(buf, cap, 6);
            axpyrow(buf, buf +@ 2000, buf +@ 3000, n);
            h = mix(h, buf, cap);
            fill(buf, cap, 7);
            axpyrow(buf, buf +@ (3000 + n / 2), buf +@ 3000, n);     // tmp inside y
            h = mix(h, buf, cap);
            ++n;
        }
        free(buf);
        return int(h & 0x3FFFFFFF);
    }
)";

// The memory sums' result is their scalar loops' (the loop-vectorize-off leg runs it so); a
// carried sum written back widens in order, the second sum only under fp-reassociate, the
// invariant load in any case. One check for every leg that runs it.
static void checkVecMemSum() {
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecMemSumSrc, 389667252);
    if (!vecVerdictsApply()) return;
    auto widened = [&](const char* fn) {
        for (const LoopVecReport& rep : reports)
            if (rep.function.rfind(fn, 0) == 0 && rep.verdict == LoopVecVerdict::WidenWithCheck) return true;
        return false;
    };
    CHECK(widened("rowsum@"));       // a carried sum written back: in order without the flag
    CHECK(widened("twosum@") == kFpReassociate.asBool());
    CHECK(widened("axpyrow@"));      // an invariant load is exact: no flag
}

TEST_CASE("LoopVec D4: a sum kept in memory and an invariant load widen under point checks",
          "[vec][loopvec][vec-differential]") {
    checkVecMemSum();
}

TEST_CASE("LoopVec D4: under fp-reassociate a second memory sum widens too (needs PHORM_FP_REASSOCIATE=1)",
          "[.fp-reassociate-on]") {
    requireLegFlag("fp-reassociate", 1, "fp-reassociate-on");
    checkVecMemSum();
}

// Integer loops. Lane data is what flows from the integer data loads (an `int`'s
// `movsxd` an i32 lane, its readers 4-byte) and the sums; an integer sum is exact in any
// order, so no flag. i32 at VF 8 and i64 at VF 4, sums (an i32 sum that wraps, a
// difference) and maps (add, xor, an i32 multiply), every n 0..40: the program checks
// itself and returns 0. An invariant operand, a constant operand and a constant or
// invariant store are broadcast in VP; an i64 multiply by one is VPMULQ_RR (AVX2 has no
// VPMULLQ: three `vpmuludq`); a gather (`a[b[i]]`) is a VPGATHERDD.
static const char* kVecIntSrc = R"(
    import std;
    #noinline function sum32(int* a, int n) -> int {
        int s = 7;
        for 0..n : i { s += a[i]; }
        return s;
    }
    #noinline function sum64(i64* a, int n) -> i64 {
        i64 s = i64(7);
        for 0..n : i { s += a[i]; }
        return s;
    }
    #noinline function down32(int* a, int n) -> int {
        int s = 1000;
        for 0..n : i { s -= a[i]; }
        return s;
    }
    #noinline function add32(int* a, int* b, int* c, int n) -> void {
        for 0..n : i { c[i] = a[i] + b[i]; }
    }
    #noinline function add64(i64* a, i64* b, i64* c, int n) -> void {
        for 0..n : i { c[i] = a[i] + b[i]; }
    }
    #noinline function xor32(int* a, int* b, int* c, int n) -> void {
        for 0..n : i { c[i] = a[i] ^ b[i]; }
    }
    #noinline function gather(int* a, int* idx, int n) -> int {
        int s = 0;
        for 0..n : i { s += a[idx[i]]; }
        return s;
    }
    #noinline function fill(int* c, int n) -> void {
        for 0..n : i { c[i] = 5; }
    }
    #noinline function fillk(int* c, int k, int n) -> void {
        for 0..n : i { c[i] = k; }
    }
    #noinline function mul32(int* a, int* b, int* c, int n) -> void {
        for 0..n : i { c[i] = a[i] * b[i]; }
    }
    #noinline function dot32(int* a, int* b, int n) -> int {
        int s = 3;
        for 0..n : i { s += a[i] * b[i]; }
        return s;
    }
    #noinline function scale32(int* a, int* c, int k, int n) -> void {
        for 0..n : i { c[i] = a[i] * k; }
    }
    #noinline function addc32(int* a, int* c, int n) -> void {
        for 0..n : i { c[i] = a[i] + 5; }
    }
    #noinline function scale64(i64* a, i64* c, i64 k, int n) -> void {
        for 0..n : i { c[i] = a[i] * k; }
    }
    #noinline function iota(int* c, int n) -> void {
        for 0..n : i { c[i] = int(i); }
    }
    function main() -> int {
        int* a = alloc(4 * 64);
        int* b = alloc(4 * 64);
        int* c = alloc(4 * 64);
        i64* la = alloc(8 * 64);
        i64* lb = alloc(8 * 64);
        i64* lc = alloc(8 * 64);
        for 0..64 : k {
            a[k] = int(k * 2654435 + 12345);
            b[k] = int(k * 7 - 100);
            la[k] = i64(k) * i64(1000000007) - i64(3);
            lb[k] = i64(k) * i64(-5);
        }
        int bad = 0;
        for 0..41 : n {
            int e32 = 7;
            i64 e64 = i64(7);
            int d32 = 1000;
            int g = 0;
            for 0..n : i { e32 += a[i]; e64 += la[i]; d32 -= a[i]; }
            if (sum32(a, int(n)) != e32) { bad += 1; }
            if (sum64(la, int(n)) != e64) { bad += 1; }
            if (down32(a, int(n)) != d32) { bad += 1; }
            for 0..64 : k { c[k] = -1; lc[k] = i64(-1); }
            add32(a, b, c, int(n));
            add64(la, lb, lc, int(n));
            for 0..64 : k {
                if (c[k] != (k < n ? a[k] + b[k] : -1)) { bad += 1; }
                if (lc[k] != (k < n ? la[k] + lb[k] : i64(-1))) { bad += 1; }
            }
            for 0..64 : k { c[k] = -1; }
            xor32(a, b, c, int(n));
            for 0..64 : k { if (c[k] != (k < n ? (a[k] ^ b[k]) : -1)) { bad += 1; } }
            for 0..64 : k { c[k] = int((k * 5) % 64); }
            for 0..n : i { g += a[c[i]]; }
            if (gather(a, c, int(n)) != g) { bad += 1; }
            for 0..64 : k { c[k] = -1; }
            fill(c, int(n));
            for 0..64 : k { if (c[k] != (k < n ? 5 : -1)) { bad += 1; } }
            for 0..64 : k { c[k] = -1; }
            fillk(c, -42, int(n));
            for 0..64 : k { if (c[k] != (k < n ? -42 : -1)) { bad += 1; } }
            for 0..64 : k { c[k] = -1; }
            mul32(a, b, c, int(n));
            for 0..64 : k { if (c[k] != (k < n ? a[k] * b[k] : -1)) { bad += 1; } }
            int e = 3;
            for 0..n : i { e += a[i] * b[i]; }
            if (dot32(a, b, int(n)) != e) { bad += 1; }
            for 0..64 : k { c[k] = -1; }
            scale32(a, c, -77, int(n));
            for 0..64 : k { if (c[k] != (k < n ? a[k] * -77 : -1)) { bad += 1; } }
            for 0..64 : k { c[k] = -1; }
            addc32(a, c, int(n));
            for 0..64 : k { if (c[k] != (k < n ? a[k] + 5 : -1)) { bad += 1; } }
            for 0..64 : k { lc[k] = i64(-1); }
            scale64(la, lc, i64(-3), int(n));
            for 0..64 : k { if (lc[k] != (k < n ? la[k] * i64(-3) : i64(-1))) { bad += 1; } }
            for 0..64 : k { c[k] = -1; }
            iota(c, int(n));
            for 0..64 : k { if (c[k] != (k < n ? int(k) : -1)) { bad += 1; } }
        }
        free(a); free(b); free(c); free(la); free(lb); free(lc);
        return bad;
    }
)";

// A self-checking program run under trace-loopvec: it must return 0, and at -O2 (the SSA
// loop pipeline) each function in `widen` must have a loop that widened, and each in
// `declined` none, with a decline naming the given reason; each function in `noted` must
// have a widened loop whose notes name the given text (how it widened). No legacy-SSE op may
// be left against dirty ymm upper halves (each pays the AVX/SSE transition).
static void checkLoopVecNotes(const char* source, std::initializer_list<const char*> widen,
                              std::initializer_list<std::pair<const char*, const char*>> declined,
                              std::initializer_list<std::pair<const char*, const char*>> noted) {
    (void)takeYmmLegacySites();
    std::optional<int64_t> r;
    const std::vector<LoopVecReport> reports = tracedVecRun(source, r);
    CHECK(*r == 0);
    CHECK(takeYmmLegacySites() == 0);
    if (g_testOptLevel != OptLevel::O2) return;
    // Whether one of `fn`'s loops widened; `any`, whether it has a report at all.
    auto widened = [&](const char* fn, bool& any) {
        any = false;
        bool w = false;
        for (const LoopVecReport& rep : reports) {
            if (rep.function.rfind(fn, 0) != 0) continue;
            any = true;
            if (rep.verdict != LoopVecVerdict::Decline) w = true;
        }
        return w;
    };
    for (const char* fn : widen) {
        bool any = false;
        INFO("function " << fn);
        CHECK(widened(fn, any));
        CHECK(any);
    }
    for (const auto& [fn, why] : declined) {
        bool any = false;
        INFO("function " << fn << ", reason " << why);
        CHECK_FALSE(widened(fn, any));
        bool named = false;
        std::string given;
        for (const LoopVecReport& rep : reports) {
            if (rep.function.rfind(fn, 0) != 0) continue;
            if (anyContains(rep.declines, why)) named = true;
            for (const std::string& d : rep.declines) given += "\n  " + d;
        }
        INFO("declines given:" << given);
        CHECK(named);
    }
    for (const auto& [fn, note] : noted) {
        INFO("function " << fn << ", note " << note);
        bool named = false;
        std::string given;
        for (const LoopVecReport& rep : reports) {
            if (rep.function.rfind(fn, 0) != 0 || rep.verdict == LoopVecVerdict::Decline) continue;
            if (anyContains(rep.notes, note)) named = true;
            for (const std::string& n : rep.notes) given += "\n  " + n;
        }
        INFO("notes given:" << given);
        CHECK(named);
    }
}

static void checkLoopVecVerdicts(const char* source, std::initializer_list<const char*> widen,
                                 std::initializer_list<std::pair<const char*, const char*>> declined) {
    checkLoopVecNotes(source, widen, declined, {});
}

TEST_CASE("LoopVec: a hand-unrolled body of 64 bytes is a zmm a group at 512 bits", "[vec][loopvec][zmm]") {
    // carry4's distance of one keeps its order at one group a vector, not at two (a 32-byte group
    // at 512 bits).
    if (runsAtVectorBits(512))
        checkLoopVecVerdicts(kVecGrouped64Src, {"ints8@"},
                             {{"imms8@", "another immediate"}, {"lea8@", "another address shape"},
                              {"carry4@", "iteration(s) apart within a vector of 2 groups"}});
    else
        checkLoopVecVerdicts(kVecGrouped64Src, {"ints8@", "carry4@"},
                             {{"imms8@", "another immediate"}, {"lea8@", "another address shape"}});
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecGrouped64Src);
    for (const char* fn : { "d8@", "f16@", "ints16@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        REQUIRE(!loop.empty());
        CHECK(countOf(loop, "zmm") > 0);
    }
}

// A hand-unrolled 32-byte body with an induction beside the IV: at 512 bits two groups a zmm,
// and the scalar loop resumes `j` at the iterations the vector loop ran -- vtrip over the
// group, not vtrip (the IV moves four a pass). Every trip that is a multiple of four to 196:
// those of an odd group count leave one group to the scalar loop. `inbody` reads j in its
// lanes (not widened at either width) and checks the same values.
static const char* const kVecGroupedInductionSrc = R"(
#noinline function grpind(double* y, const double* x, i64 n) -> i64 {
    i64 j = 7;
    i64 i = 0;
    while (i < n) {
        y[i] = x[i] * 2.0; y[i + 1] = x[i + 1] * 2.0; y[i + 2] = x[i + 2] * 2.0; y[i + 3] = x[i + 3] * 2.0;
        j += 3;
        i += 4;
    }
    return j;
}
#noinline function inbody(i64* y, const i64* x, i64 n) -> i64 {
    i64 j = 7;
    i64 i = 0;
    while (i < n) {
        y[i] = x[i] + j; y[i + 1] = x[i + 1] + j; y[i + 2] = x[i + 2] + j; y[i + 3] = x[i + 3] + j;
        j += 3;
        i += 4;
    }
    return j;
}
function main() -> int {
    double<200> x; double<200> y; i64<200> a; i64<200> b;
    for 0..200 : k { x[k] = k % 9; a[k] = k * 5 - 300; }
    int bad = 0;
    i64 n = 0;
    while (n <= 196) {
        for 0..200 : k { y[k] = -1.0; b[k] = -1; }
        if (grpind(&y[0], &x[0], n) != 7 + 3 * (n / 4)) { bad += 1; }
        for 0..200 : k { if (y[k] != (k < n ? 2.0 * x[k] : -1.0)) { bad += 1; } }
        if (inbody(&b[0], &a[0], n) != 7 + 3 * (n / 4)) { bad += 1; }
        for 0..200 : k { if (b[k] != (k < n ? a[k] + 7 + 3 * (i64(k) / 4) : -1)) { bad += 1; } }
        n += 4;
    }
    return bad;
}
)";

TEST_CASE("LoopVec: a hand-unrolled 32-byte body with an induction is two groups a zmm", "[vec][loopvec][zmm]") {
    if (runsAtVectorBits(512))
        checkLoopVecNotes(kVecGroupedInductionSrc, {"grpind@"}, {}, {{"grpind@", "512 bits: two groups of 4 a vector"}});
    else
        checkLoopVecVerdicts(kVecGroupedInductionSrc, {"grpind@"}, {});
    if (!vecVerdictsApply()) return;
    std::optional<int64_t> r;
    const std::vector<LoopVecReport> reports = tracedVecRun(kVecGroupedInductionSrc, r);
    for (const LoopVecReport& rep : reportsOf(reports, "grpind@")) {
        INFO(describe(rep));
        CHECK(rep.vf == targetLanes(8));
    }
    const std::vector<LoopVecReport> in = reportsOf(reports, "inbody@");
    CHECK(!in.empty());
    for (const LoopVecReport& rep : in) {   // j read in the lanes: kept scalar at either width
        INFO(describe(rep));
        CHECK(rep.verdict == LoopVecVerdict::Decline);
    }
}

// A loop of a constant trip under the vector width runs no vector iteration, so widening it adds
// only the preheader, the overlap check and a vector body that never executes, in front of the
// scalar loop that does the work. `block` is the shape a generic over a block operator gives a
// one-unknown block (its trip is constant only once `(i + 1) - i` folds); `three` is literal;
// `inlined` reaches its loop's 0 init through a move from an int-typed register (inlining's),
// which the IV's constant walk refused as a copy across register classes.
static const char* const kVecShortTripSrc = R"(
#noinline function block(double* x, const double* y, double a, i64 i) -> void {
    const i64 lo = i;
    for 0..(i + 1) - lo : k { x[lo + k] += a * y[lo + k]; }
}
#noinline function three(double* x, const double* y) -> void {
    for 0..3 : k { x[k] += y[k]; }
}
#noinline function many(double* x, const double* y, i64 n) -> void {
    for 0..n : k { x[k] += y[k]; }
}
function start(i64 i) -> i64 { return i; }
function resid(double* r, const double* b, i64 i) -> void {
    const i64 lo = start(i);
    for 0..start(i + 1) - lo : k { r[lo + k] = b[lo + k] - r[lo + k]; }
}
#noinline function inlined(double* r, const double* b, i64 n) -> void {
    for 0..n : i { resid(r, b, i); }
}
function main() -> int {
    double<8> r;
    for 0..8 : k { r[k] = 1.0; }
    double<8> b;
    for 0..8 : k { b[k] = double(k); }
    inlined(&r[0], &b[0], 8);
    double t = 0.0;
    for 0..8 : k { t += r[k]; }
    if (t != 28.0 - 8.0) { return 2; }
    double<64> x;
    double<64> y;
    for 0..64 : k {
        x[k] = 0.0;
        y[k] = double(k);
    }
    block(&x[0], &y[0], 2.0, 5);
    three(&x[0], &y[0]);
    many(&x[0], &y[0], 64);
    double s = 0.0;
    for 0..64 : k { s += x[k]; }
    // block: x[5] += 10; three: x[0..3) += 0, 1, 2; many: x[k] += k, 2016 in all
    return s == 10.0 + 3.0 + 2016.0 ? 0 : 1;
}
)";

TEST_CASE("LoopVec: a constant trip under one vector iteration stays scalar", "[vec][loopvec]") {
    // `inlined` has two loops: its trip-one inner loop is straight-line code before the
    // vectorizer looks, so the outer loop is innermost and widens, as it should.
    checkLoopVecVerdicts(kVecShortTripSrc, {"many@", "inlined@"}, {{"three@", "under one vector iteration"}});
    if (g_testOptLevel != OptLevel::O2) return;
    // A loop that runs once has lost its back edge by then: `block` has no loop to report on,
    // and `inlined` none that is refused.
    std::optional<int64_t> r;
    for (const LoopVecReport& rep : tracedVecRun(kVecShortTripSrc, r)) {
        INFO(describe(rep));
        CHECK(rep.function.rfind("block@", 0) != 0);
        CHECK_FALSE((rep.function.rfind("inlined@", 0) == 0 &&
                     anyContains(rep.declines, "under one vector iteration")));
    }
}

// A loop with a constant trip: its entry guard compares two constants, and the fill idiom,
// the vectorizer and the unroller each add tests of their own on that trip. None of them is
// left, nor the scalar loops only they lead to (a 160-byte sum kept an 8-way unrolled scalar
// loop, a byte remainder and six pushed registers beside its vector loop).
static const char* const kVecConstTripSrc = R"(
    import std;
    #noinline function fill_lit(u8* p) -> void { for 0..160 : i { p[i] = 0; } }
    #noinline function sum_lit(u8* p) -> i64 { i64 s = 0; for 0..160 : i { s += p[i]; } return s; }
    #noinline function sum_c(u8* p) -> i64 {
        i64 s = 0;
        for (int i = 0; i < 160; ++i) { s += p[i]; }
        return s;
    }
    #noinline function put(u8* p, i64 at, u8 v) -> void { p[at] = v; }
    #noinline function get(u8* p, i64 at) -> i64 { return p[at]; }
    function main() -> int {
        u8* b = alloc(168);
        int bad = 0;
        i64 k = 0;
        while (k < 168) { put(b, k, 9); ++k; }
        fill_lit(b +@ 4);
        k = 0;
        while (k < 168) {
            const i64 want = (k >= 4 && k < 164) ? 0 : 9;
            if (get(b, k) != want) { bad |= 1; }
            ++k;
        }
        i64 total = 0;
        k = 0;
        while (k < 160) { put(b, 4 + k, u8(k % 7)); total += k % 7; ++k; }
        if (sum_lit(b +@ 4) != total) { bad |= 2; }
        if (sum_c(b +@ 4) != total) { bad |= 4; }
        free(b);
        return bad;
    }
)";

TEST_CASE("LoopVec: a constant-trip loop keeps no guard, trip test or scalar remainder", "[vec][loopvec]") {
    if (g_testOptLevel != OptLevel::O2) {
        requireRunsCleanNoLeak(kVecConstTripSrc, 0);
        return;
    }
    const std::string dump = asmOfZeroExit(kVecConstTripSrc);
    const std::string fill = functionAsm(dump, "fill_lit@");
    INFO(fill);
    CHECK(countOf(fill, "  rep stosb") == 1);
    CHECK(countOf(fill, " -> ") == 0);              // no branch at all
    for (const char* fn : { "sum_lit@", "sum_c@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, " -> ") == 0);          // the vector loop's constant trip, fully unrolled
        CHECK(countOf(body, "  movzx ") == 0);      // no scalar byte loop
        CHECK(countOf(body, "  push ") == countOf(body, "  push rbp"));   // a frame's, no other
    }
}

// The copy idiom: a loop whose only effect is copying elements becomes a memcpy call past
// its threshold, versioned on the count and on the ranges being disjoint. A struct element's
// threshold is the copy tiers' boundary (copyTierMemcpyMin, 257 bytes); a scalar element's,
// whose loop the vectorizer widens, is copy-idiom-scalar-min-bytes (768): mid_i32 (400 bytes)
// stays a loop where mid_v3 (480 bytes) calls memcpy. The loop stays for short and
// overlapping runs: main's overlapping copy smears a[0] forward, as the loop does and a block
// copy would not. A compile-time trip past the threshold needs no size test.
static const char* const kCopyIdiomSrc = R"(
    struct V3 { double x; double y; double z; }
    #noinline function copy_i32(int* d, const int* s, int n) -> void {
        int i = 0;
        while (i < n) { d[i] = s[i]; ++i; }
    }
    #noinline function copy_v3(V3* d, const V3* s, i64 n) -> void { for 0..n : i { d[i] = s[i]; } }
    #noinline function copy_big(int* d, const int* s) -> void { for (int i = 0; i < 1000; ++i) { d[i] = s[i]; } }
    #noinline function copy_small(int* d, const int* s) -> void { for (int i = 0; i < 5; ++i) { d[i] = s[i]; } }
    #noinline function mid_i32(int* d, const int* s) -> void { for (int i = 0; i < 100; ++i) { d[i] = s[i]; } }
    #noinline function mid_v3(V3* d, const V3* s) -> void { for (int i = 0; i < 20; ++i) { d[i] = s[i]; } }
    function main() -> int {
        int* a = alloc(2000 * 4);
        int* b = alloc(2000 * 4);
        V3* u = alloc(100 * sizeof<V3>());
        V3* w = alloc(100 * sizeof<V3>());
        int bad = 0;
        for (int i = 0; i < 2000; ++i) { a[i] = -1; b[i] = i * 3 + 1; }
        copy_i32(a, b, 1500);
        for (int i = 0; i < 2000; ++i) { if (a[i] != (i < 1500 ? i * 3 + 1 : -1)) { bad |= 1; } }
        copy_i32(a +@ 1, a, 1000);
        for (int i = 0; i <= 1000; ++i) { if (a[i] != 1) { bad |= 2; } }
        for (int i = 0; i < 100; ++i) { w[i] = V3{double(i), 2.0, 3.0}; u[i] = V3{0.0, 0.0, 0.0}; }
        copy_v3(u, w, 100);
        for (int i = 0; i < 100; ++i) { if (u[i].x != double(i) || u[i].z != 3.0) { bad |= 4; } }
        for (int i = 0; i < 2000; ++i) { a[i] = -1; }
        copy_big(a, b);
        copy_small(a +@ 1500, b);
        for (int i = 0; i < 1505; ++i) {
            const int want = i < 1000 ? i * 3 + 1 : (i < 1500 ? -1 : (i - 1500) * 3 + 1);
            if (a[i] != want) { bad |= 8; }
        }
        mid_i32(a +@ 1600, b +@ 7);
        for (int i = 0; i < 100; ++i) { if (a[1600 + i] != (i + 7) * 3 + 1) { bad |= 16; } }
        for (int i = 0; i < 100; ++i) { u[i] = V3{0.0, 0.0, 0.0}; }
        mid_v3(u +@ 50, w);
        for (int i = 0; i < 20; ++i) { if (u[50 + i].x != double(i) || u[50 + i].y != 2.0) { bad |= 32; } }
        if (u[49].x != 0.0 || u[70].x != 0.0) { bad |= 32; }
        free(a);
        free(b);
        free(u);
        free(w);
        return bad;
    }
)";

TEST_CASE("LoopIdiom: a copy loop calls memcpy past its threshold and keeps the loop below it",
          "[loopidiom][exec]") {
    if (g_testOptLevel != OptLevel::O2) {
        requireRunsCleanNoLeak(kCopyIdiomSrc, 0);
        return;
    }
    // The size test compares the element count against the threshold in elements, rounded up.
    const size_t scalarMin = static_cast<size_t>(kCopyIdiomScalarMinBytes.asInt());
    auto countTest = [](size_t minBytes, size_t elem) {
        return std::string(", ") + std::to_string((minBytes + elem - 1) / elem) + "\n";
    };
    const std::string dump = asmOfZeroExit(kCopyIdiomSrc);
    for (const auto& [fn, test] : { std::pair<const char*, std::string>{ "copy_i32@", countTest(scalarMin, 4) },
                                    { "copy_v3@", countTest(copyTierMemcpyMin(), 24) } }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "name=memcpy") == 1);
        CHECK(countOf(body, test.c_str()) == 1);           // the size test
        CHECK(countOf(body, "\ncopy.disjoint.") == 2);     // both overlap tests' blocks
    }
    const std::string big = functionAsm(dump, "copy_big@");
    INFO(big);
    CHECK(countOf(big, "name=memcpy") == 1);
    CHECK(countOf(big, countTest(scalarMin, 4).c_str()) == 0);   // past it at compile time
    for (const auto& [fn, calls] : { std::pair<const char*, size_t>{ "copy_small@", 0 }, { "mid_i32@", 0 },
                                     { "mid_v3@", 1 } }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "name=memcpy") == calls);
    }
}

// The copy idiom's threshold is the copy tiers' own boundary: the fewest bytes the ladder
// sends to memcpy, and one byte fewer is an inline tier.
TEST_CASE("LoopIdiom: copyTierMemcpyMin is the copy tiers' memcpy boundary", "[loopidiom]") {
    const size_t min = copyTierMemcpyMin();
    REQUIRE(min > 1);
    CHECK(classifyCopyTier(min) == CopyTier::Memcpy);
    CHECK(classifyCopyTier(min - 1) != CopyTier::Memcpy);
    CHECK(classifyCopyTier(min * 4) == CopyTier::Memcpy);
}

// An `int` counter over a map the vectorizer splits in two parts and the unroller copies:
// every part addresses off the one widened counter. Part k's index is part 0's plus k*VF at
// 64 bits (the vector loop's range keeps `iv + k*VF` from wrapping); as the 4-byte
// `iv + k*VF` re-extended, the last part of the last copy needed more headroom than the
// unroller's guard proves and kept a `lea ; add ; movsxd` of its own.
static const char* const kVecPartIndexSrc = R"(
    import memory;
    #noinline function xor_map(int* dst, int* src, int n, int key) -> void {
        int i = 0;
        while (i < n) {
            dst[i] = src[i] ^ key;
            ++i;
        }
    }
    function main(int argc, char** argv) -> int {
        const int n = 1000 + (argc - 1);
        int* a = alloc(size_t(n) * 4);
        int* b = alloc(size_t(n) * 4);
        for 0..n : i { a[i] = i * 3 + 1; b[i] = 0; }
        xor_map(b, a, n, 0x55AA);
        int bad = 0;
        for 0..n : i { if (b[i] != ((i * 3 + 1) ^ 0x55AA)) { bad = 1; } }
        free(a);
        free(b);
        return bad;
    }
)";

// The body of the cases below, at target level `level` (countOpAt: `vmovdqu64` at v4 too) for
// vectors named `reg`.
void vecPartIndexAt(int level, const std::string& reg) {
    if (g_testOptLevel != OptLevel::O2) {
        requireRunsCleanNoLeak(kVecPartIndexSrc, 0);
        return;
    }
    const std::string fn = functionAsm(asmOfZeroExit(kVecPartIndexSrc), "xor_map@");
    INFO(fn);
    const size_t head = fn.find("\nvec.body");
    REQUIRE(head != std::string::npos);
    const size_t latch = fn.find("-> vec.body", head);
    REQUIRE(latch != std::string::npos);
    const std::string loop = fn.substr(head, latch - head);
    const std::string vex = "  vmovdqu " + reg, evex = "  vmovdqu64 " + reg;
    CHECK(countOpAt(level, loop, vex.c_str(), evex.c_str()) >= 8);   // unrolled: several parts' loads and stores
    CHECK(countOf(loop, "  movsxd ") == 0);         // no part re-extends the counter
    CHECK(countOf(loop, "  lea ") == 0);            // nor rebuilds its index
}

TEST_CASE("LoopVec: a part's index rides the one widened counter", "[vec][loopvec]") {
    if (runsAtLevel(3)) vecPartIndexAt(3, "ymm");
}

TEST_CASE("LoopVec: a part's index rides the one widened counter (v4)", "[vec][loopvec][evex]") {
    if (runsAtLevel(4) && runsAtVectorBits(256)) vecPartIndexAt(4, "ymm");
}

TEST_CASE("LoopVec: a part's index rides the one widened counter (v4, 512)", "[vec][loopvec][evex][zmm]") {
    if (runsAtLevel(4) && runsAtVectorBits(512)) vecPartIndexAt(4, "zmm");
}

TEST_CASE("LoopVec V2: integer maps and sums widen and keep every value", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecIntSrc,
                         {"sum32@", "sum64@", "down32@", "add32@", "add64@", "xor32@", "fill@", "fillk@",
                          "mul32@", "dot32@", "scale32@", "addc32@", "iota@",   // iota: the IV as lane data
                          "scale64@", "gather@"},                               // gather: VPGATHERDD
                         {});
}

// A select in the loop body. Scalar if-conversion (before the vectorizer) already
// turns a one-diamond `?:` / `if` into a compare to a mask and a blend (FP), a CMP + CMOVcc
// (integers), or MAXSD / MINSD; the vectorizer widens each lane for lane. FP: a relu, a
// float clamp against a literal (compared in single precision), a max. Integers: signed
// and unsigned compares at i32 and i64, abs (CMOVS on NEG's flags), a test of a bit,
// selects of constants and shifts. Every n 0..40; the program checks itself.
static const char* kVecSelectSrc = R"(
    import std;
    #noinline function relu(double* a, double* c, int n) -> void {
        for 0..n : i { double x = a[i]; c[i] = x > 0.0 ? x : 0.0; }
    }
    #noinline function clampf(float* a, float* c, int n) -> void {
        for 0..n : i { float x = a[i]; if (x > 1.5) { x = 1.5; } c[i] = x; }
    }
    #noinline function maxdd(double* a, double* b, double* c, int n) -> void {
        for 0..n : i { double x = a[i]; double y = b[i]; c[i] = x > y ? x : y; }
    }
    #noinline function maxi(int* a, int* b, int* c, int n) -> void {
        for 0..n : i { c[i] = a[i] > b[i] ? a[i] : b[i]; }
    }
    #noinline function minl(i64* a, i64* b, i64* c, int n) -> void {
        for 0..n : i { c[i] = a[i] <= b[i] ? a[i] : b[i]; }
    }
    #noinline function umax(u32* a, u32* b, u32* c, int n) -> void {
        for 0..n : i { c[i] = a[i] > b[i] ? a[i] : b[i]; }
    }
    #noinline function absi(int* a, int* c, int n) -> void {
        for 0..n : i { int x = a[i]; if (x < 0) { x = -x; } c[i] = x; }
    }
    #noinline function oddsel(int* a, int* c, int n) -> void {
        for 0..n : i { c[i] = (a[i] & 1) != 0 ? 7 : -3; }
    }
    #noinline function shifts(int* a, int* c, int n) -> void {
        for 0..n : i { c[i] = (a[i] >> 3) + (a[i] << 2); }
    }
    function main() -> int {
        double* a = alloc(8 * 64); double* b = alloc(8 * 64); double* c = alloc(8 * 64);
        float* fa = alloc(4 * 64); float* fc = alloc(4 * 64);
        int* ia = alloc(4 * 64); int* ib = alloc(4 * 64); int* ic = alloc(4 * 64);
        i64* la = alloc(8 * 64); i64* lb = alloc(8 * 64); i64* lc = alloc(8 * 64);
        u32* ua = alloc(4 * 64); u32* ub = alloc(4 * 64); u32* uc = alloc(4 * 64);
        for 0..64 : k {
            a[k] = double(int(k * 37) % 23 - 11) * 0.5;
            b[k] = double(int(k * 11) % 17 - 8) * 0.5;
            fa[k] = float(a[k]);
            ia[k] = int(k * 2654435) % 1000 - 500;
            ib[k] = int(k * 7) % 300 - 150;
            la[k] = i64(ia[k]) * i64(100000007);
            lb[k] = i64(ib[k]) * i64(300000001);
            ua[k] = u32(k * 2654435761);
            ub[k] = u32(k * 40503 + 2147483000);
        }
        int bad = 0;
        for 0..41 : n {
            for 0..64 : k { c[k] = -9.0; fc[k] = float(-9.0); ic[k] = -9; }
            relu(a, c, int(n));
            clampf(fa, fc, int(n));
            absi(ia, ic, int(n));
            for 0..64 : k {
                double r = a[k] > 0.0 ? a[k] : 0.0;
                float f = fa[k] > float(1.5) ? float(1.5) : fa[k];
                int x = ia[k] < 0 ? -ia[k] : ia[k];
                if (c[k] != (k < n ? r : -9.0)) { bad += 1; }
                if (fc[k] != (k < n ? f : float(-9.0))) { bad += 1; }
                if (ic[k] != (k < n ? x : -9)) { bad += 1; }
            }
            for 0..64 : k { c[k] = -9.0; ic[k] = -9; lc[k] = i64(-9); uc[k] = u32(9); }
            maxdd(a, b, c, int(n));
            maxi(ia, ib, ic, int(n));
            minl(la, lb, lc, int(n));
            umax(ua, ub, uc, int(n));
            for 0..64 : k {
                double m = a[k] > b[k] ? a[k] : b[k];
                int mi = ia[k] > ib[k] ? ia[k] : ib[k];
                i64 ml = la[k] <= lb[k] ? la[k] : lb[k];
                u32 mu = ua[k] > ub[k] ? ua[k] : ub[k];
                if (c[k] != (k < n ? m : -9.0)) { bad += 1; }
                if (ic[k] != (k < n ? mi : -9)) { bad += 1; }
                if (lc[k] != (k < n ? ml : i64(-9))) { bad += 1; }
                if (uc[k] != (k < n ? mu : u32(9))) { bad += 1; }
            }
            for 0..64 : k { ic[k] = -9; }
            oddsel(ia, ic, int(n));
            for 0..64 : k { if (ic[k] != (k < n ? ((ia[k] & 1) != 0 ? 7 : -3) : -9)) { bad += 1; } }
            for 0..64 : k { ic[k] = -9; }
            shifts(ia, ic, int(n));
            for 0..64 : k { if (ic[k] != (k < n ? (ia[k] >> 3) + (ia[k] << 2) : -9)) { bad += 1; } }
        }
        free(a); free(b); free(c); free(fa); free(fc); free(ia); free(ib); free(ic);
        free(la); free(lb); free(lc); free(ua); free(ub); free(uc);
        return bad;
    }
)";

// One conditional arm (`if (c) { ... }` with no else -- header, arm, latch). The
// branch's compare becomes a lane mask (VCMPPD / PS, or the integer conditions, unsigned
// included); the arm's stores are masked stores, its loads masked loads, its arithmetic
// runs in every lane. Inverted polarity (`!(a > 0)`, which reaches the vectorizer only once
// the bool it materializes is folded into the branch), f32, i32 and u64. Declined: an arm
// on both sides (four blocks) and an arm loading from an address the loop does not move
// (hoisting it would read it for every lane).
static const char* kVecArmSrc = R"(
    import std;
    #noinline function condstore(double* a, double* c, int n) -> void {
        for 0..n : i { if (a[i] > 0.0) { c[i] = a[i]; } }
    }
    #noinline function condload(double* a, double* b, double* c, int n) -> void {
        for 0..n : i { if (a[i] > 0.0) { c[i] = b[i] * 2.0 + a[i]; } }
    }
    #noinline function condnot(double* a, double* c, int n) -> void {
        for 0..n : i { if (!(a[i] > 0.0)) { c[i] = 1.0; } }
    }
    #noinline function condf(float* a, float* c, int n) -> void {
        for 0..n : i { if (a[i] < 0.5) { c[i] = a[i] * float(2.0); } }
    }
    #noinline function condi(int* a, int* b, int* c, int n) -> void {
        for 0..n : i { if (a[i] > b[i]) { c[i] = a[i] - b[i]; } }
    }
    #noinline function condu(u64* a, u64* c, int n) -> void {
        for 0..n : i { if (a[i] >= u64(1000)) { c[i] = a[i] >> 2; } }
    }
    #noinline function twoarms(double* a, double* c, double* d, int n) -> void {
        for 0..n : i { if (a[i] > 0.0) { c[i] = a[i]; } else { d[i] = a[i]; } }
    }
    #noinline function condpoint(double* a, double* p, double* c, int n) -> void {
        for 0..n : i { if (a[i] > 0.0) { c[i] = p[0]; } }
    }
    function main() -> int {
        double* a = alloc(8 * 64); double* b = alloc(8 * 64); double* c = alloc(8 * 64);
        double* d = alloc(8 * 64);
        float* fa = alloc(4 * 64); float* fc = alloc(4 * 64);
        int* ia = alloc(4 * 64); int* ib = alloc(4 * 64); int* ic = alloc(4 * 64);
        u64* ua = alloc(8 * 64); u64* uc = alloc(8 * 64);
        for 0..64 : k {
            a[k] = double(int(k * 37) % 23 - 11) * 0.5;
            b[k] = double(int(k * 11) % 17 - 8) * 0.25;
            fa[k] = float(a[k]) * float(0.25);
            ia[k] = int(k * 2654435) % 1000 - 500;
            ib[k] = int(k * 7) % 300 - 150;
            ua[k] = u64(k) * u64(0x9E3779B97F4A7C15);
        }
        int bad = 0;
        for 0..41 : n {
            for 0..64 : k { c[k] = -9.0; }
            condstore(a, c, int(n));
            for 0..64 : k { if (c[k] != (k < n && a[k] > 0.0 ? a[k] : -9.0)) { bad += 1; } }
            for 0..64 : k { c[k] = -9.0; }
            condload(a, b, c, int(n));
            for 0..64 : k { if (c[k] != (k < n && a[k] > 0.0 ? b[k] * 2.0 + a[k] : -9.0)) { bad += 1; } }
            for 0..64 : k { c[k] = -9.0; }
            condnot(a, c, int(n));
            for 0..64 : k { if (c[k] != (k < n && !(a[k] > 0.0) ? 1.0 : -9.0)) { bad += 1; } }
            for 0..64 : k { fc[k] = float(-9.0); }
            condf(fa, fc, int(n));
            for 0..64 : k { if (fc[k] != (k < n && fa[k] < float(0.5) ? fa[k] * float(2.0) : float(-9.0))) { bad += 1; } }
            for 0..64 : k { ic[k] = -9; }
            condi(ia, ib, ic, int(n));
            for 0..64 : k { if (ic[k] != (k < n && ia[k] > ib[k] ? ia[k] - ib[k] : -9)) { bad += 1; } }
            for 0..64 : k { uc[k] = u64(9); }
            condu(ua, uc, int(n));
            for 0..64 : k { if (uc[k] != (k < n && ua[k] >= u64(1000) ? ua[k] >> 2 : u64(9))) { bad += 1; } }
            for 0..64 : k { c[k] = -9.0; d[k] = -9.0; }
            twoarms(a, c, d, int(n));
            for 0..64 : k {
                if (c[k] != (k < n && a[k] > 0.0 ? a[k] : -9.0)) { bad += 1; }
                if (d[k] != (k < n && !(a[k] > 0.0) ? a[k] : -9.0)) { bad += 1; }
            }
            for 0..64 : k { c[k] = -9.0; }
            condpoint(a, b, c, int(n));
            for 0..64 : k { if (c[k] != (k < n && a[k] > 0.0 ? b[0] : -9.0)) { bad += 1; } }
        }
        free(a); free(b); free(c); free(d); free(fa); free(fc); free(ia); free(ib); free(ic);
        free(ua); free(uc);
        return bad;
    }
)";

// Find-first loops -- a counted loop with a second exit on a predicate of its data. The
// vector loop tests 32-byte-aligned windows (so a window never leaves the page of an element
// the scalar loop reads), masks the lanes before `init` and past the bound out of a hit, and
// hands the scalar loop the window of the first hit. Every start offset 0..2, every base
// phase (and a base that is not element-aligned, which falls back to the scalar loop), every
// trip 0..69 and every hit position (or matches past the bound only), i32 / i64 / f64, and a
// two-stream mismatch search. Trips past four windows run the window groups first (an OR of
// four windows' masks a test), whose hit hands the one-window loop the group.
// Declined: a find-first loop that also stores.
static const char* kVecFindSrc = R"(
    import std;
    #noinline function first_gt(int* a, int from, int n, int want) -> int {
        int hit = -1;
        int i = from;
        while (i < n) {
            if (a[i] > want) { hit = i; break; }
            ++i;
        }
        return hit;
    }
    #noinline function first_eq64(i64* a, int n, i64 want) -> int {
        for 0..n : i { if (a[i] == want) { return int(i); } }
        return -1;
    }
    #noinline function first_neg(double* a, int n) -> int {
        for 0..n : i { if (a[i] < 0.0) { return int(i); } }
        return -1;
    }
    #noinline function mismatch(int* a, int* b, int n) -> int {
        for 0..n : i { if (a[i] != b[i]) { return int(i); } }
        return n;
    }
    #noinline function first_sized(const int* a, size_t n, int want) -> size_t {
        for 0..n : i { if (a[i] == want) { return i; } }
        return n;
    }
    #noinline function first_u32(const int* a, u32 n, int want) -> u32 {
        for 0..n : i { if (a[i] == want) { return i; } }
        return n;
    }
    #noinline function place8(const int* a, int want) -> size_t {
        for 0..8 : k { if (a[k] == want) { return k; } }
        return 8;
    }
    // The search's last loop has under 8 elements left, whichever way it is reached.
    #noinline function after_blocks(const int* a, size_t n, int want) -> size_t {
        size_t i = 0;
        while (i + 8 <= n) {
            const size_t at = place8(a +@ i, want);
            if (at < 8) { return i + at; }
            i += 8;
        }
        while (i < n) {
            if (a[i] == want) { return i; }
            ++i;
        }
        return n;
    }
    // The same with the first loop left early too: any number of elements may remain.
    #noinline function after_break(const int* a, size_t n, int want) -> size_t {
        size_t i = 0;
        while (i + 8 <= n) {
            if (place8(a +@ i, want) < 8) { break; }
            i += 8;
        }
        while (i < n) {
            if (a[i] == want) { return i; }
            ++i;
        }
        return n;
    }
    #noinline function copy_until_neg(int* a, int* c, int n) -> int {
        for 0..n : i {
            if (a[i] < 0) { return int(i); }
            c[i] = a[i];
        }
        return n;
    }
    function main() -> int {
        u8* raw = alloc(4096 + 64);
        int bad = 0;
        for 0..9 : shift {
            int* a = int*(raw +@ (shift == 8 ? 2 : shift * 4));
            for 0..70 : n {
                for 0..(n + 1) : hitAt {
                    for 0..80 : k { a[k] = int(k % 5); }
                    if (hitAt < n) { a[hitAt] = 100; }
                    if (hitAt == n) { for n..80 : k { a[k] = 100; } }   // matches past the bound only
                    for 0..3 : from {
                        int e = -1;
                        for from..n : i { if (e < 0 && a[i] > 50) { e = int(i); } }
                        if (first_gt(a, int(from), int(n), 50) != e) { bad += 1; }
                    }
                }
            }
        }
        i64* l = alloc(8 * 80); double* d = alloc(8 * 80); int* b1 = alloc(4 * 80); int* b2 = alloc(4 * 80);
        int* c = alloc(4 * 80);
        for 0..70 : n {
            for 0..(n + 1) : hitAt {
                for 0..80 : k { l[k] = i64(k) * i64(3); d[k] = double(k) + 0.5; b1[k] = int(k); b2[k] = int(k); }
                if (hitAt < n) { l[hitAt] = i64(-7); d[hitAt] = -1.0; b2[hitAt] = -1; }
                int e = hitAt < n ? int(hitAt) : -1;
                if (first_eq64(l, int(n), i64(-7)) != e) { bad += 1; }
                if (first_neg(d, int(n)) != e) { bad += 1; }
                if (mismatch(b1, b2, int(n)) != (hitAt < n ? int(hitAt) : int(n))) { bad += 1; }
                if (first_sized(b2, n, -1) != (hitAt < n ? hitAt : n)) { bad += 1; }
                if (first_u32(b2, u32(n), -1) != u32(hitAt < n ? hitAt : n)) { bad += 1; }
                if (after_blocks(b2, n, -1) != (hitAt < n ? hitAt : n)) { bad += 1; }
                if (after_break(b2, n, -1) != (hitAt < n ? hitAt : n)) { bad += 1; }
                if (copy_until_neg(b2, c, int(n)) != (hitAt < n ? int(hitAt) : int(n))) { bad += 1; }
            }
        }
        free(raw); free(l); free(d); free(b1); free(b2); free(c);
        return bad;
    }
)";

TEST_CASE("LoopVec E4: find-first loops test aligned windows and keep every answer", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecFindSrc,
                         {"first_gt@", "first_eq64@", "first_neg@", "mismatch@", "first_sized@", "after_break@"},
                         {{"copy_until_neg@", "a store in a find-first loop"},
                          {"after_blocks@", "iterations by the branches before it, one vector's"},
                          {"first_u32@", "not an `i < bound` of step 1, signed or 64 bits wide"}});
}

// Byte lanes: u8 / i8 data at VF 32. A byte compared at int width
// against an invariant is the byte compare while the invariant is in the byte's range, which
// the vector loop's entry checks (else the scalar loop): needles below, inside and above
// it. Zero-extended bytes order unsigned (values >= 128 above the rest), sign-extended ones
// as the compare says. Every base phase 0..32, trip 0..99, every hit position; a two-stream
// byte mismatch; a byte copy and a byte add.
static const char* kVecByteSrc = R"(
    import std;
    #noinline function find_u8(u8* b, int n, int want) -> int {
        int hit = -1;
        int i = 0;
        while (i < n) {
            if (b[i] == want) { hit = i; break; }
            ++i;
        }
        return hit;
    }
    #noinline function above_u8(u8* b, int n, int t) -> int {
        for 0..n : i { if (b[i] > t) { return int(i); } }
        return -1;
    }
    #noinline function below_i8(i8* b, int n, int t) -> int {
        for 0..n : i { if (b[i] < t) { return int(i); } }
        return -1;
    }
    #noinline function mismatch_u8(u8* a, u8* b, int n) -> int {
        for 0..n : i { if (a[i] != b[i]) { return int(i); } }
        return n;
    }
    // From a constant 0 to a constant bound: IndVars proves the IV non-negative and it
    // indexes as the whole register, so the first window's start below 0 must be one.
    #noinline function find_tab(u8* t, int c) -> int {
        int k = 0;
        while (k < 256) {
            if (int(t[k]) == c) { break; }
            ++k;
        }
        return k;
    }
    #noinline function copy_u8(u8* d, u8* s, int n) -> void {
        for 0..n : i { d[i] = s[i]; }
    }
    #noinline function bump_u8(u8* d, u8* s, int n) -> void {
        for 0..n : i { d[i] = u8(s[i] + 1); }
    }
    function main() -> int {
        u8* raw = alloc(4096);
        u8* raw2 = alloc(4096);
        u8* dst = alloc(4096);
        int bad = 0;
        int<6> needles = [-1, 7, 130, 255, 256, 300];
        int<5> limits = [-129, -100, 0, 5, 200];
        for 0..33 : shift {
            u8* b = raw +@ shift;
            u8* b2 = raw2 +@ shift;
            i8* s = i8*(b);
            for 0..100 : n {
                for 0..140 : k { b[k] = u8(k * 37 % 251); b2[k] = b[k]; }
                for 0..6 : w {
                    int want = needles[w];
                    int e = -1;
                    for 0..n : i { if (e < 0 && b[i] == want) { e = int(i); } }
                    if (find_u8(b, int(n), want) != e) { bad += 1; }
                    e = -1;
                    for 0..n : i { if (e < 0 && b[i] > want) { e = int(i); } }
                    if (above_u8(b, int(n), want) != e) { bad += 1; }
                }
                for 0..5 : t {
                    int lim = limits[t];
                    int e = -1;
                    for 0..n : i { if (e < 0 && s[i] < lim) { e = int(i); } }
                    if (below_i8(s, int(n), lim) != e) { bad += 1; }
                }
                int m = int(n * 5 / 7);
                if (n > 0) { b2[m] = u8(b2[m] + 1); }
                if (mismatch_u8(b, b2, int(n)) != (n > 0 ? m : 0)) { bad += 1; }
                // One byte above 127 among smaller ones: only an unsigned byte order finds it.
                for 0..140 : k { b2[k] = u8(100); }
                if (n > 0) { b2[m] = u8(200); }
                if (above_u8(b2, int(n), 120) != (n > 0 ? m : -1)) { bad += 1; }
                for 0..140 : k { dst[k] = u8(0); }
                copy_u8(dst, b, int(n));
                for 0..140 : k { if (dst[k] != (k < n ? b[k] : u8(0))) { bad += 1; } }
                bump_u8(dst, b, int(n));
                for 0..n : k { if (dst[k] != u8(b[k] + 1)) { bad += 1; } }
            }
        }
        for 0..33 : shift {
            u8* t = raw +@ shift;
            for 0..256 : k { t[k] = u8(255 - k); }
            for 0..300 : c {
                if (find_tab(t, int(c)) != (c < 256 ? 255 - int(c) : 256)) { bad += 1; }
            }
        }
        free(raw); free(raw2); free(dst);
        return bad;
    }
)";

TEST_CASE("LoopVec bytes: u8 / i8 lanes compare and copy at VF 32", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecByteSrc,
                         {"find_u8@", "above_u8@", "below_i8@", "mismatch_u8@", "find_tab@", "copy_u8@", "bump_u8@"},
                         {});
}

// Byte arithmetic on byte lanes: add, sub and the bit logic (VPADDB / VPSUBB / VPAND ...), a
// select (VPBLENDVB, VPBLENDMB at 512) and a re-extension of either signedness, which is the
// byte itself. `case_shift` is string's to_lower / to_upper loop: a `movsx` load re-extended
// unsigned, `c - lo < 26` compared as bytes, a select of `delta` or 0, a byte add. `band` compares
// a zero-extended re-extension at int width under sign-extending loads, so its order is
// unsigned and its invariant's range check [0, 255] whatever the loads. Each against a scalar
// reference called per element; every base phase 0..32, trip 0..139, then longer trips through
// the unrolled main loop. Declined: a byte multiply and a byte shift (x86 has neither).
static const char* kVecByteArithSrc = R"(
    import std;
    #noinline function case_shift(char* p, size_t n, u8 lo, u8 delta) -> void {
        for 0..n : i {
            const u8 c = p[i];
            const u8 add = c - lo < 26 ? delta : 0;
            p[i] = char(c + add);
        }
    }
    #noinline function ref_shift(u8 c, u8 lo, u8 delta) -> u8 { return c - lo < 26 ? u8(c + delta) : c; }
    #noinline function mix_u8(u8* d, u8* s, int n, u8 k) -> void {
        for 0..n : i { d[i] = u8(((s[i] ^ k) | 1) - (s[i] & k) + 3); }
    }
    #noinline function ref_mix(u8 c, u8 k) -> u8 { return u8(((c ^ k) | 1) - (c & k) + 3); }
    #noinline function neg_u8(u8* d, u8* s, int n) -> void {
        for 0..n : i { d[i] = u8(~s[i] - s[i]); }
    }
    #noinline function ref_neg(u8 c) -> u8 { return u8(~c - c); }
    #noinline function band(u8* d, i8* s, int n, int lim) -> void {
        for 0..n : i {
            const u8 c = u8(s[i] + 5);
            d[i] = int(c) < lim ? u8(1) : u8(2);
        }
    }
    #noinline function ref_band(i8 v, int lim) -> u8 { return int(u8(v + 5)) < lim ? u8(1) : u8(2); }
    #noinline function mul_u8(u8* d, u8* s, int n) -> void {
        for 0..n : i { d[i] = u8(s[i] * 3); }
    }
    #noinline function shl_u8(u8* d, u8* s, int n) -> void {
        for 0..n : i { d[i] = u8(s[i] << 1); }
    }
    function check(u8* raw, u8* dst, int shift, int n, int seed) -> int {
        int bad = 0;
        u8* b = raw +@ shift;
        u8<4> los = [65, 97, 0, 200];
        u8<4> deltas = [32, 224, 1, 77];
        for 0..4 : c {
            for 0..(n + 40) : k { b[k] = u8(k * 37 + seed); }
            case_shift(char*(b), size_t(n), los[c], deltas[c]);
            for 0..(n + 40) : k {
                const u8 orig = u8(k * 37 + seed);
                if (b[k] != (k < n ? ref_shift(orig, los[c], deltas[c]) : orig)) { bad += 1; }
            }
        }
        for 0..(n + 40) : k { b[k] = u8(k * 37 + seed); }
        for 0..(n + 40) : k { dst[k] = u8(0); }
        mix_u8(dst, b, int(n), u8(seed));
        for 0..(n + 40) : k { if (dst[k] != (k < n ? ref_mix(b[k], u8(seed)) : u8(0))) { bad += 1; } }
        neg_u8(dst, b, int(n));
        for 0..n : k { if (dst[k] != ref_neg(b[k])) { bad += 1; } }
        mul_u8(dst, b, int(n));
        for 0..n : k { if (dst[k] != u8(b[k] * 3)) { bad += 1; } }
        shl_u8(dst, b, int(n));
        for 0..n : k { if (dst[k] != u8(b[k] << 1)) { bad += 1; } }
        int<7> lims = [-5, 0, 100, 133, 255, 256, 300];
        i8* sb = i8*(b);
        for 0..7 : t {
            band(dst, sb, int(n), lims[t]);
            for 0..n : k { if (dst[k] != ref_band(sb[k], lims[t])) { bad += 1; } }
        }
        return bad;
    }
    function main() -> int {
        u8* raw = alloc(4096);
        u8* dst = alloc(4096);
        int bad = 0;
        for 0..33 : shift {
            for 0..140 : n { bad += check(raw, dst, int(shift), int(n), int(n + shift)); }
        }
        for 0..3 : shift {
            for 140..700 : n { bad += check(raw, dst, int(shift), int(n), int(n)); }
        }
        free(raw); free(dst);
        return bad;
    }
)";

TEST_CASE("LoopVec bytes: byte arithmetic, selects and re-extensions on byte lanes", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecByteArithSrc, {"case_shift@", "mix_u8@", "neg_u8@", "band@"},
                         {{"mul_u8@", "byte lane data read by an op with no byte lane form"},
                          {"shl_u8@", "byte lane data read by an op with no byte lane form"}});
}

// The same shape's instructions at 256 bits: `c ? delta : 0` is an AND, `c ? 0 : delta` an ANDN and
// neither a blend (loop-vectorize-zero-select); the sign flip `v - lo < C` needs goes into lo, or
// into the constant, ahead of the loop (loop-vectorize-flip-fold), so the one VPXOR left of a
// function is lo's. Bytes and dwords, a kept sum (`both`: read by the compare and stored), and k - v.
TEST_CASE("LoopVec: a select against zero is an AND, an unsigned range test flips outside the loop",
          "[vec][loopvec][exec]") {
    const std::string src = R"(
        #noinline function low8(u8* p, i64 n, u8 lo, u8 delta) -> void {
            for 0..n : i { const u8 c = p[i]; p[i] = u8(c + (u8(c - lo) < 26 ? delta : 0)); }
        }
        #noinline function out8(u8* p, i64 n, u8 lo, u8 delta) -> void {
            for 0..n : i { const u8 c = p[i]; p[i] = u8(c + (u8(c - lo) < 26 ? 0 : delta)); }
        }
        #noinline function low32(u32* p, i64 n, u32 lo, u32 delta) -> void {
            for 0..n : i { const u32 c = p[i]; p[i] = c + (c - lo < 26 ? delta : 0); }
        }
        #noinline function both32(u32* p, i64 n, u32 lo, u32 delta) -> void {
            for 0..n : i { const u32 d = p[i] - lo; p[i] = d ^ (d < 26 ? delta : 0); }
        }
        #noinline function from32(u32* p, i64 n, u32 hi, u32 delta) -> void {
            for 0..n : i { const u32 c = p[i]; p[i] = c + (hi - c < 26 ? delta : 0); }
        }
        #noinline function shift8(u8 c, u8 lo, u8 yes, u8 no) -> u8 { return u8(c + (u8(c - lo) < 26 ? yes : no)); }
        function main() -> int {
            u8<300> b; u8<300> was; u32<300> w; u32<300> old;
            int bad = 0;
            u8<4> los = [65, 0, 200, 250];
            u32<4> starts = [65, 0, 0x7FFFFFF8, 0xFFFFFFF0];
            for 0..4 : t {
                for 0..i64(300) : n {
                    const u8 lo = los[t];
                    const u32 s = starts[t];
                    for 0..i64(300) : i { was[i] = u8(i * 7 + n); b[i] = was[i]; }
                    low8(b.begin(), n, lo, 32);
                    for 0..i64(300) : i { if (b[i] != (i < n ? shift8(was[i], lo, 32, 0) : was[i])) { ++bad; } b[i] = was[i]; }
                    out8(b.begin(), n, lo, 32);
                    for 0..i64(300) : i { if (b[i] != (i < n ? shift8(was[i], lo, 0, 32) : was[i])) { ++bad; } }
                    for 0..i64(300) : i { old[i] = s + u32(i) - 100; w[i] = old[i]; }
                    low32(w.begin(), n, s, 1000);
                    for 0..i64(300) : i { if (w[i] != old[i] + (i < n && i >= 100 && i < 126 ? 1000 : 0)) { ++bad; } w[i] = old[i]; }
                    both32(w.begin(), n, s, 1000);
                    for 0..i64(300) : i {
                        const u32 d = u32(i) - 100;
                        if (w[i] != (i < n ? d ^ (i >= 100 && i < 126 ? 1000 : 0) : old[i])) { ++bad; }
                        w[i] = old[i];
                    }
                    from32(w.begin(), n, s, 1000);
                    for 0..i64(300) : i { if (w[i] != old[i] + (i < n && i > 74 && i <= 100 ? 1000 : 0)) { ++bad; } }
                }
            }
            return bad == 0 ? 0 : 1;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || targetLanes(4) != 8) return;   // 256-bit vectors, -O2
    for (const char* fn : {"low8@", "out8@", "low32@", "both32@", "from32@"}) {
        const std::string f = functionAsm(all, fn);
        INFO(f);
        CHECK(countOf(f, "vpcmpgt") >= 1);
        CHECK(countOf(f, "vpblendvb") + countOf(f, "vblendvps") == 0);
        // both32's own `d ^ ...` is one more a copy of the body.
        if (std::string(fn) != "both32@") CHECK(countOf(f, "vpxor") <= 1);
    }
}

// Sentinel loops: no count, the exit is the data's (strlen). The windows run from `init`
// aligned down until one has a hit after `init`, and the scalar loop finds it. An index and
// a pointer IV, an int array, a sign-extended byte stopping at the first negative; every
// base phase 0..32, length 0..199, start 0..2. Declined: a sentinel loop that stores.
static const char* kVecSentinelSrc = R"(
    import std;
    #noinline function slen(u8* s, int from) -> int {
        int len = from;
        while (s[len] != 0) { ++len; }
        return len;
    }
    #noinline function pend(u8* s) -> u8* {
        u8* p = s;
        while (p[0] != 0) { p =@ p +@ 1; }
        return p;
    }
    #noinline function zero_at(int* a) -> int {
        int i = 0;
        while (a[i] != 0) { ++i; }
        return i;
    }
    #noinline function first_neg_i8(i8* a) -> int {
        int i = 0;
        while (a[i] >= 0) { ++i; }
        return i;
    }
    // An i16 IV wraps (32767 -> -32768) where no window load can follow its addresses:
    // the windows stop short and the scalar loop wraps.
    #noinline function scan16(u8* mid) -> int {
        i16 len = i16(0);
        while (mid[len] != 0) { ++len; }
        return int(len);
    }
    #noinline function scopy(u8* d, u8* s) -> int {
        int i = 0;
        while (s[i] != 0) { d[i] = s[i]; ++i; }
        return i;
    }
    function main() -> int {
        u8* raw = alloc(1024);
        u8* dst = alloc(1024);
        int bad = 0;
        for 0..33 : shift {
            u8* s = raw +@ shift;
            int* w = int*(raw +@ (shift & -4));
            i8* sb = i8*(s);
            for 0..200 : n {
                for 0..300 : k { s[k] = u8(65 + k % 7); }
                s[n] = u8(0);
                for 0..3 : from {
                    if (from <= n && slen(s, int(from)) != int(n)) { bad += 1; }
                }
                if (pend(s) !=@ s +@ n) { bad += 1; }
                if (scopy(dst, s) != int(n)) { bad += 1; }
                for 0..200 : k { w[k] = int(k) + 1; }
                w[n] = 0;
                if (zero_at(w) != int(n)) { bad += 1; }
                for 0..300 : k { s[k] = u8(5 + k % 100); }
                s[n] = u8(200);
                if (first_neg_i8(sb) != int(n)) { bad += 1; }
            }
        }
        u8* big = alloc(65536 * 2 + 1);
        for 0..(65536 * 2) : k { big[k] = u8(97); }
        big[65536 * 2 - 1] = u8(0);
        for 0..3 : q {
            u8* mid = big +@ (65536 + q);
            int back = 100 + int(q);
            mid[-back] = u8(0);
            if (scan16(mid) != -back) { bad += 1; }
            mid[-back] = u8(97);
        }
        free(big);
        free(raw); free(dst);
        return bad;
    }
)";

TEST_CASE("LoopVec sentinel: uncounted find-first loops run windows until a hit", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecSentinelSrc, {"slen@", "pend@", "zero_at@", "first_neg_i8@", "scan16@"},
                         {{"scopy@", "a store in a find-first loop"}});
}

// A hit hands the scalar loop the iteration that leaves, not its window's first element: a
// string shorter than a window was otherwise walked twice, wide and then a byte at a time
// (2.2x gcc's time on strings of 0 to 15 bytes). Strings of 0 to 40 bytes laid end to end, so
// every first window also holds earlier strings' terminators (the lanes before `init`),
// against a walk that reads each byte through a call; and a key in an int record of 0 to 19
// elements at every position, just before the record, just past it, and absent.
static const char* kVecExitAtHitSrc = R"(
    import std;
    #noinline function slen_at(u8* s, int from) -> int {
        int len = from;
        while (s[len] != 0) { ++len; }
        return len;
    }
    #noinline function find_key(int* a, int from, int n, int key) -> int {
        int i = from;
        while (i < n) {
            if (a[i] == key) { break; }
            ++i;
        }
        return i;
    }
    #noinline function key_index(const int* a, size_t n, int key) -> size_t {
        for 0..n : i { if (a[i] == key) { return i; } }
        return n;
    }
    #noinline function byte_at(u8* s, int i) -> u8 { return s[i]; }
    function main() -> int {
        u8* text = alloc(2048);
        int bad = 0;
        for 0..7 : salt {
            for 0..2048 : k { text[k] = u8(1 + k % 200); }
            int pos = int(salt);
            int k = 0;
            while (pos < 2000) {
                const int len = (k * 7 + 3 + int(salt)) % 41;
                text[pos + len] = u8(0);
                pos += len + 1;
                ++k;
            }
            text[2047] = u8(0);
            int at = int(salt);
            while (at < 2000) {
                int want = at;
                while (byte_at(text, want) != 0) { ++want; }
                if (slen_at(text, at) != want) { bad |= 1; }
                at = want + 1;
            }
        }
        int* recs = alloc(4 * 300);
        for 0..300 : k { recs[k] = int(k) * 3 + 1; }
        for 1..200 : from {
            for 0..20 : len {
                const int n = int(from) + int(len);
                for 0..len : h {
                    if (find_key(recs, int(from), n, recs[from + h]) != int(from) + int(h)) { bad |= 2; }
                }
                if (find_key(recs, int(from), n, recs[from - 1]) != n) { bad |= 4; }
                if (find_key(recs, int(from), n, recs[n]) != n) { bad |= 8; }
                if (find_key(recs, int(from), n, -5) != n) { bad |= 16; }
            }
        }
        for 1..9 : from {                 // past the scalar start's 16, and the groups' 32 lanes
            for 0..90 : len {
                const int* a = recs +@ from;
                for 0..len : h { if (key_index(a, len, a[h]) != h) { bad |= 32; } }
                if (key_index(a, len, recs[from - 1]) != len || key_index(a, len, a[len]) != len) { bad |= 64; }
            }
        }
        free(text); free(recs);
        return bad;
    }
)";

TEST_CASE("LoopVec: a find-first hit hands the scalar loop the iteration that leaves", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecExitAtHitSrc, {"slen_at@", "find_key@"}, {});
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecExitAtHitSrc);
    // At 512 bits a counted search's first window starts at `init` itself, masked to the
    // bound (loop-vectorize-masked-first-window): a second exit, which takes its hit's
    // iteration the same way.
    const bool maskedFirst = std::string(targetVecReg()) == "zmm";
    for (const char* fn : { "slen_at@", "find_key@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        const bool counted = std::string(fn) == "find_key@";
        CHECK(countOf(body, "  tzcnt ") == (counted && maskedFirst ? 2u : 1u));
        if (counted && maskedFirst) CHECK(countOf(body, "}{z}, [") >= 1);   // the masked first load
    }
}

// A sentinel search has no trip count, so nothing tells a short one from a long one: its
// first iterations run as a scalar copy of the loop, and the windows start where that stops
// (the same strings as above, walked in 2.2x the scalar loop's time when every search went
// through a window). A counted search has its trip, so it gets no copy; one under a size_t
// count sends a short trip to the scalar loop at the entry.
TEST_CASE("LoopVec: a sentinel search runs its first iterations scalar, then the windows", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecExitAtHitSrc, {"slen_at@", "find_key@", "key_index@"}, {});
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecExitAtHitSrc);
    const std::string sentinel = functionAsm(dump, "slen_at@");
    INFO(sentinel);
    CHECK(countOf(sentinel, ".first.test.") >= 1);
    // One window compare: VPCMPEQB, or at 512 VPCMPB into k (predicate 0, equality).
    CHECK(countOf(sentinel, std::string(targetVecReg()) == "zmm" ? "  vpcmpb k" : "  vpcmpeqb ") == 1);
    for (const char* fn : {"find_key@", "key_index@"}) {   // a signed count, and a size_t
        const std::string counted = functionAsm(dump, fn);
        INFO(counted);
        CHECK(countOf(counted, ".first.test.") == 0);
        CHECK(countOf(counted, "\nvec.body.") >= 1);
    }
    // The size_t bound's one entry test covers both ends: no 64-bit constant is loaded for it.
    CHECK(functionAsm(dump, "key_index@").find("92233720368547") == std::string::npos);
}

// A counted search's windows are counted at the IV's own width: the first begins up to a
// window below the first index (the stream's 32-byte phase), and stepping from the last one
// passes the bound by up to a window. Within a window of the type's limits either wraps, and
// the wrapped counter indexes 4 GiB away (a byte search with n = INT_MAX crashed). Such a
// bound or start goes to the scalar loop. The counter is brought to the limits through a base
// pointer set back, so only a small buffer is read; each search with no hit and with a hit at
// its last element, over the distances from the limit that change which window is last.
static const char* const kVecFindAtLimitsSrc = R"(
    #noinline function find_u8(const u8* p, int from, int n, int want) -> int {
        int hit = -1000;
        int i = from;
        while (i < n) {
            if (p[i] == want) { hit = i; break; }
            ++i;
        }
        return hit;
    }
    #noinline function find_int(const int* p, int from, int n, int want) -> int {
        int hit = -1000;
        int i = from;
        while (i < n) {
            if (p[i] == want) { hit = i; break; }
            ++i;
        }
        return hit;
    }
    function wrong(u8* bytes, int* ints, int at, int from, int span) -> int {
        int w = 0;
        const int n = from + span;
        const u8* b = &bytes[4096 + at] -@ i64(from);
        const int* v = &ints[2048 + at] -@ i64(from);
        if (find_u8(b, from, n, 1) != -1000) { ++w; }
        if (find_int(v, from, n, 1) != -1000) { ++w; }
        bytes[4096 + at + span - 1] = 1;
        ints[2048 + at + span - 1] = 1;
        if (find_u8(b, from, n, 1) != n - 1) { ++w; }
        if (find_int(v, from, n, 1) != n - 1) { ++w; }
        bytes[4096 + at + span - 1] = 0;
        ints[2048 + at + span - 1] = 0;
        return w;
    }
    function main() -> int {
        u8<8192> bytes;
        int<4096> ints;
        int bad = 0;
        for (int edge = 0; edge < 70; ++edge) {
            for (int span = 1; span < 200; span += 9) {
                bad += wrong(&bytes[0], &ints[0], edge & 31, 2147483647 - edge - span, span);
                bad += wrong(&bytes[0], &ints[0], edge & 31, -2147483647 - 1 + edge, span);
            }
        }
        for (int span = 1; span < 200; span += 9) { bad += wrong(&bytes[0], &ints[0], 3, 0, span); }
        return bad;
    }
)";

TEST_CASE("LoopVec: a counted search within a window of the counter's limits runs scalar",
          "[vec][loopvec][exec]") {
    checkLoopVecVerdicts(kVecFindAtLimitsSrc, {"find_u8@", "find_int@"}, {});
    Runtime rt;
    auto r = rt.run(kVecFindAtLimitsSrc, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// The same checks are what let a search's `int` counter index at 64 bits: every window of a
// group starts below a bound that is a window under the type's maximum, so window k's index
// is window 0's plus k*VF and the group extends its counter once (it re-extended it for each
// of its four windows, a `lea ; movsxd` a window), and the single-window loop's counter is
// proven wrap-free behind the bound's check and widened whole.
TEST_CASE("LoopVec: a counted search's windows share one extension of the counter", "[vec][loopvec]") {
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecFindAtLimitsSrc);
    for (const char* fn : { "find_u8@", "find_int@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << "\n" << body);
        REQUIRE(!body.empty());
        // The group's mask bits and the window's: VPMOVMSKB, or at 512 KMOVQ of the k mask.
        const char* bits = std::string(targetVecReg()) == "zmm" ? "  kmovq r" : "  vpmovmskb ";
        CHECK(countOf(body, bits) >= 2);
        CHECK(countOf(innermostLoopLines(body), "  movsxd ") <= 1);   // the group's one
    }
}

// Find-first windows at 512 bits: the window compared into a k
// register, its bits read by KMOVQ into a GPR (a bit a lane, so TZCNT gives the lane), and the
// windows 64-byte aligned (a window never crosses into a page the scalar loop does not read: the
// 32-byte phase a 256-bit loop uses would let a zmm window cross one).
TEST_CASE("LoopVec: find-first windows at 512 bits are aligned k-mask tests", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecFindAtLimitsSrc);
    for (const char* fn : { "find_u8@", "find_int@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << "\n" << body);
        REQUIRE(!body.empty());
        CHECK(body.find("zmm") != std::string::npos);
        CHECK(countOf(body, "  kmovq r") >= 1);
        CHECK(countOf(body, "  tzcnt ") >= 1);
        CHECK(body.find(", 63\n") != std::string::npos);
        CHECK(body.find("vpmovmskb") == std::string::npos);
    }
}

// A second induction beside the IV (`j` from its own start, stepping with `i`): the vector
// loop steps it a vector iteration at a time so lane-0 address arithmetic reads the right
// value, and resumes the scalar loop with it -- after the middle block (`init + step *
// vtrip`) and at a find-first or sentinel loop's exit window. A vector loop reading the
// scalar phi it never defined gives wrong values interpreted and a fault under the JIT.
static const char* kVecInductionSrc = R"(
    import std;
    #noinline function shifted(int* a, int* b, int n, int s0) -> void {
        int j = s0;
        int i = 0;
        while (i < n) { b[i] = a[j] * 3; ++j; ++i; }
    }
    #noinline function shifted_f(double* a, double* b, int n) -> void {
        int j = 5;
        int i = 0;
        while (i < n) { b[i] = a[j] + 1.5; ++j; ++i; }
    }
    #noinline function find_from(int* a, int n, int s0, int want) -> int {
        int j = s0;
        int i = 0;
        while (i < n) {
            if (a[j] == want) { return i; }
            ++j;
            ++i;
        }
        return -1;
    }
    #noinline function count_to_nul(u8* s, int s0) -> int {
        int j = s0;
        int i = 0;
        while (s[i] != 0) { ++i; j += 3; }
        return j;
    }
    function main() -> int {
        int* a = alloc(4 * 200); int* b = alloc(4 * 200);
        double* fa = alloc(8 * 200); double* fb = alloc(8 * 200);
        u8* s = alloc(200);
        for 0..200 : k { a[k] = int(k) * 7; fa[k] = double(k) * 0.25; }
        int bad = 0;
        for 0..70 : n {
            for 0..4 : s0 {
                shifted(a, b, int(n), int(s0));
                for 0..n : k { if (b[k] != a[k + s0] * 3) { bad += 1; } }
                for 0..(n + 1) : h {
                    int want = h < n ? a[h + s0] : -5;
                    if (find_from(a, int(n), int(s0), want) != (h < n ? int(h) : -1)) { bad += 1; }
                }
            }
            shifted_f(fa, fb, int(n));
            for 0..n : k { if (fb[k] != fa[k + 5] + 1.5) { bad += 1; } }
            for 0..200 : k { s[k] = u8(1 + k % 9); }
            s[n] = u8(0);
            if (count_to_nul(s, 11) != 11 + 3 * int(n)) { bad += 1; }
        }
        free(a); free(b); free(fa); free(fb); free(s);
        return bad;
    }
)";

TEST_CASE("LoopVec: a second induction steps with the vector loop and resumes the scalar one",
          "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecInductionSrc, {"shifted@", "shifted_f@", "find_from@", "count_to_nul@"}, {});
}

// Mixed widths, extending loads: lanes as wide as the widest integer element (here a sum),
// a narrower load extending into them as it loads -- u8 into i32 (a sum of absolute
// differences), i8 into i32 sign-extended, int into i64 sign-extended, u32 into i64 (a plain
// 32-bit load zero-extends). Values that need the sign: negative bytes and ints, and u32s
// past 2^31. Trips 0..139.
static const char* kVecExtLoadSrc = R"(
    import std;
    #noinline function sad(u8* a, u8* b, int n) -> int {
        int sum = 0;
        int i = 0;
        while (i < n) {
            int d = int(a[i]) - int(b[i]) + 3;
            sum += d < 0 ? -d : d;
            ++i;
        }
        return sum;
    }
    #noinline function bsum(i8* a, int n) -> int {
        int s = 0;
        for 0..n : i { s += a[i]; }
        return s;
    }
    #noinline function wsum(int* a, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += a[i]; }
        return s;
    }
    #noinline function usum(u32* a, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += i64(a[i]); }
        return s;
    }
    // int -> double: `vcvtdq2pd` from memory. A u32 is not its signed convert: declined.
    #noinline function cvt(int* a, double* y, int n, double s) -> void {
        for 0..n : i { y[i] = double(a[i]) * s; }
    }
    #noinline function ucvt(u32* a, double* y, int n) -> void {
        for 0..n : i { y[i] = double(a[i]); }
    }
    function main() -> int {
        u8* a = alloc(300); u8* b = alloc(300); int* w = alloc(4 * 300); u32* u = alloc(4 * 300);
        double* y = alloc(8 * 300);
        for 0..300 : k {
            a[k] = u8(k * 7 % 251); b[k] = u8(k * 13 % 199);
            w[k] = int(k) * 1000003 - 150000000; u[k] = u32(k) * u32(14000017);
        }
        int bad = 0;
        for 0..140 : n {
            int rs = 0; int rb = 0; i64 rw = i64(0); i64 ru = i64(0);
            for 0..n : k {
                int d = int(a[k]) - int(b[k]) + 3;
                rs += d < 0 ? -d : d;
                rb += int(i8*(a)[k]);
                rw += i64(w[k]);
                ru += i64(u[k]);
            }
            if (sad(a, b, int(n)) != rs) { bad += 1; }
            if (bsum(i8*(a), int(n)) != rb) { bad += 1; }
            if (wsum(w, int(n)) != rw) { bad += 1; }
            if (usum(u, int(n)) != ru) { bad += 1; }
            cvt(w, y, int(n), 1.5);
            for 0..n : k { if (y[k] != double(w[k]) * 1.5) { bad += 1; } }
            ucvt(u, y, int(n));
            for 0..n : k { if (y[k] != double(u[k])) { bad += 1; } }
        }
        free(a); free(b); free(w); free(u); free(y);
        return bad;
    }
)";

TEST_CASE("LoopVec mixed widths: narrower loads extend into the lanes", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecExtLoadSrc, {"sad@", "bsum@", "wsum@", "usum@", "cvt@"},
                         {{"ucvt@", "mixed integer and FP data"}});
}

// Bytes converted to the loop's FP type: an extending byte load, then vcvtdq2pd (four bytes
// into an xmm's dwords) or vcvtdq2ps (eight into a ymm's). Unsigned and signed bytes, scaled
// as pixel data is (`b / 255`), and accumulated into a double; an i32 sum into a double takes
// the sum's lanes as well. Every byte value; trips 0..139.
static const char* kVecByteCvtSrc = R"(
    import std;
    #noinline function u8_f64(u8* a, double* y, int n) -> void {
        for 0..n : i { y[i] = double(a[i]) / 255.0; }
    }
    #noinline function i8_f64(i8* a, double* y, int n) -> void {
        for 0..n : i { y[i] = double(a[i]) * 0.5 + y[i]; }
    }
    #noinline function u8_f32(u8* a, float* y, int n) -> void {
        for 0..n : i { y[i] = float(a[i]) / 255.0f; }
    }
    #noinline function i8_f32(i8* a, float* y, int n) -> void {
        for 0..n : i { y[i] = float(a[i]) * 2.0f; }
    }
    #noinline function u8_sum(u8* a, int n) -> double {
        double s = 0.0;
        for 0..n : i { s += double(a[i]); }
        return s;
    }
    #noinline function i32_sum(int* a, int n) -> double {
        double s = 0.0;
        for 0..n : i { s += double(a[i]); }
        return s;
    }
    function main() -> int {
        u8* a = alloc(300); double* y = alloc(8 * 300); float* f = alloc(4 * 300); int* w = alloc(4 * 300);
        for 0..300 : k { a[k] = u8(k * 37 % 256); w[k] = int(k) * 1000003 - 150000000; }
        int bad = 0;
        for 0..140 : n {
            u8_f64(a, y, int(n));
            for 0..n : k { if (y[k] != double(a[k]) / 255.0) { bad += 1; } }
            for 0..n : k { y[k] = 1.0; }
            i8_f64(i8*(a), y, int(n));
            for 0..n : k { if (y[k] != double(i8*(a)[k]) * 0.5 + 1.0) { bad += 1; } }
            u8_f32(a, f, int(n));
            for 0..n : k { if (f[k] != float(a[k]) / 255.0f) { bad += 1; } }
            i8_f32(i8*(a), f, int(n));
            for 0..n : k { if (f[k] != float(i8*(a)[k]) * 2.0f) { bad += 1; } }
            double s = 0.0;
            for 0..n : k { s += double(a[k]); }
            if (u8_sum(a, int(n)) != s) { bad += 1; }
            double t = 0.0;
            for 0..n : k { t += double(w[k]); }
            if (i32_sum(w, int(n)) != t) { bad += 1; }
        }
        free(a); free(y); free(f); free(w);
        return bad;
    }
)";

TEST_CASE("LoopVec: bytes converted to doubles and floats load extended, then convert", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecByteCvtSrc, {"u8_f64@", "i8_f64@", "u8_f32@", "i8_f32@", "u8_sum@", "i32_sum@"},
                         {});
}

// Mixed widths, widening sums: an i64 sum of i32 lane values extended (`sum += i64(v)`) keeps
// the lanes i32 -- the stores and compares stay at their width -- and two i64 accumulators,
// one per half of each vector, widened by `vpmovsxdq` (`vpmovzxdq` for a u32). A clamp that
// also stores, a sum of products with negative values, a u32 sum past 2^31; trips 0..119.
static const char* kVecWidenSumSrc = R"(
    import std;
    #noinline function clamp(int* dst, int* src, int n, int l, int hi) -> i64 {
        i64 sum = i64(0);
        int i = 0;
        while (i < n) {
            int v = src[i];
            v = v < l ? l : v;
            v = v > hi ? hi : v;
            dst[i] = v;
            sum += i64(v);
            ++i;
        }
        return sum;
    }
    #noinline function prods(int* a, int* b, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += i64(a[i] * b[i] - 7); }
        return s;
    }
    #noinline function usum(u32* a, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += i64(a[i] + u32(1)); }
        return s;
    }
    function main() -> int {
        int* s = alloc(4 * 200); int* d = alloc(4 * 200); int* b = alloc(4 * 200); u32* u = alloc(4 * 200);
        for 0..200 : k {
            s[k] = int(k) * 37 % 101 - 50; b[k] = 30000 - int(k) * 977; u[k] = u32(k) * u32(30000001);
        }
        int bad = 0;
        for 0..120 : n {
            i64 e = i64(0); i64 p = i64(0); i64 q = i64(0);
            for 0..n : k {
                int v = s[k]; v = v < -20 ? -20 : v; v = v > 30 ? 30 : v; e += i64(v);
                p += i64(s[k] * b[k] - 7);
                q += i64(u[k] + u32(1));
            }
            if (clamp(d, s, int(n), -20, 30) != e) { bad += 1; }
            for 0..n : k { int v = s[k]; v = v < -20 ? -20 : v; v = v > 30 ? 30 : v; if (d[k] != v) { bad += 1; } }
            if (prods(s, b, int(n)) != p) { bad += 1; }
            if (usum(u, int(n)) != q) { bad += 1; }
        }
        free(s); free(d); free(b); free(u);
        return bad;
    }
)";

TEST_CASE("LoopVec mixed widths: an i64 sum of i32 lanes keeps two accumulators", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecWidenSumSrc, {"clamp@", "prods@", "usum@"}, {});
}

// At 512 bits the i32 lanes are a zmm, its high 256 bits taken by VEXTRACTF64X4 before they are
// widened into the second accumulator.
TEST_CASE("LoopVec mixed widths: an i64 sum of i32 lanes widens at 512 bits", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecWidenSumSrc);
    for (const char* fn : { "clamp@", "prods@", "usum@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        REQUIRE(!loop.empty());
        CHECK(countOf(loop, "  vextractf64x4 ") > 0);
        CHECK(countOf(loop, "  vpaddq zmm") > 0);
    }
}

// A 64-bit sum of byte loads, each extended as it is read (`vpmovsxbq` / `vpmovzxbq`, four
// bytes a vector): string_view's traverse is `s += size_t(charAt(sv, i))`. Signed and
// unsigned bytes, negative values, trips 0..119.
static const char* kVecByteSumSrc = R"(
    #noinline function csum(char* a, int n) -> size_t {
        size_t s = 0;
        for 0..n : i { s += size_t(a[i]); }
        return s;
    }
    #noinline function usum8(u8* a, int n) -> u64 {
        u64 s = u64(0);
        for 0..n : i { s += u64(a[i]); }
        return s;
    }
    function main() -> int {
        char* c = alloc(200); u8* u = alloc(200);
        for 0..200 : k { c[k] = char(int(k) * 37 % 251 - 125); u[k] = u8(int(k) * 91 % 256); }
        int bad = 0;
        for 0..120 : n {
            size_t e = 0; u64 f = u64(0);
            for 0..n : k { e += size_t(c[k]); f += u64(u[k]); }
            if (csum(c, int(n)) != e) { bad += 1; }
            if (usum8(u, int(n)) != f) { bad += 1; }
        }
        free(c); free(u);
        return bad;
    }
)";

TEST_CASE("LoopVec mixed widths: an i64 sum of byte lanes extends each load", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecByteSumSrc, {"csum@", "usum8@"}, {});
}

// A weight affine in the loop, in i32 lanes: adler32's `u32(k - i)` (an invariant less the
// IV, truncated to the lanes' width), an int offset from the IV, and a 64-bit start past
// 2^32 whose low four bytes are what the lanes hold. Each widens; the reference sums in
// u64 and masks, so it is not the shape under test. `narrow` truncates to two bytes first,
// which no i32 lane carries: checked for its value only. Trips 0..119.
static const char* kVecAffineWeightSrc = R"(
    #noinline function adler(u8* p, size_t k) -> u32 {
        u32 s = 0;
        u32 w = 0;
        for 0..k : i { s += u32(p[i]); w += u32(k - i) * u32(p[i]); }
        return w ^ (s << u32(20));
    }
    #noinline function offset(u8* p, int n, int c) -> u32 {
        u32 s = 0;
        for 0..n : i { s += u32(c + i) * u32(p[i]); }
        return s;
    }
    #noinline function wide(u8* p, size_t n, u64 base) -> u32 {
        u32 s = 0;
        for 0..n : i { s += u32(base - i) * u32(p[i]); }
        return s;
    }
    #noinline function narrow(u8* p, size_t n) -> u32 {
        u32 s = 0;
        for 0..n : i { s += u32(u16(n * 9000 - i)) * u32(p[i]); }
        return s;
    }
    function main() -> int {
        u8* p = alloc(200);
        for 0..200 : k { p[k] = u8(int(k) * 91 % 256); }
        const u64 mask = u64(4294967295);
        const u64 base = u64(81985529216486895);
        int bad = 0;
        size_t n = 0;
        while (n < 120) {
            u64 s = u64(0);
            u64 w = u64(0);
            u64 o = u64(0);
            u64 b = u64(0);
            u64 r = u64(0);
            size_t k = 0;
            while (k < n) {
                const u64 v = u64(p[k]);
                s += v;
                w += (u64(n) - u64(k)) * v;
                o += u64(i64(-7) + i64(k)) * v;
                b += ((base - u64(k)) & mask) * v;
                r += ((u64(n) * u64(9000) - u64(k)) & u64(65535)) * v;
                ++k;
            }
            if (adler(p, n) != (u32(w & mask) ^ (u32(s & mask) << u32(20)))) { bad += 1; }
            if (offset(p, int(n), -7) != u32(o & mask)) { bad += 1; }
            if (wide(p, n, base) != u32(b & mask)) { bad += 1; }
            if (narrow(p, n) != u32(r & mask)) { bad += 1; }
            ++n;
        }
        free(p);
        return bad;
    }
)";

TEST_CASE("LoopVec: an i32 sum weighted by a value affine in the loop widens its weight as lanes", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecAffineWeightSrc, {"adler@", "offset@", "wide@"}, {});
}

// 2-byte elements extend into i32 lanes (vpmovzxwd / vpmovsxwd) and i64 lanes (vpmovzxwq /
// vpmovsxwq): a u16 weight times a byte, signed and unsigned word sums at both widths,
// negative words, trips 0..119. A loop of only 2-byte data runs in word lanes.
static const char* kVecWordLoadSrc = R"(
    #noinline function uw(u16* w, u8* p, int n) -> u32 {
        u32 s = 0;
        for 0..n : i { s += u32(w[i]) * u32(p[i]); }
        return s;
    }
    #noinline function sw(i16* w, int n) -> int {
        int s = 0;
        for 0..n : i { s += int(w[i]); }
        return s;
    }
    #noinline function uq(u16* w, int n) -> u64 {
        u64 s = u64(0);
        for 0..n : i { s += u64(w[i]); }
        return s;
    }
    #noinline function sq(i16* w, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += i64(w[i]); }
        return s;
    }
    #noinline function copy16(u16* d, u16* src, int n) -> void {
        for 0..n : i { d[i] = src[i]; }
    }
    function main() -> int {
        u16* w = alloc(400); i16* v = alloc(400); u8* p = alloc(200); u16* d = alloc(400);
        for 0..200 : k {
            w[k] = u16(int(k) * 2654 % 65536);
            v[k] = i16(int(k) * 2654 % 65536 - 32768);
            p[k] = u8(int(k) * 91 % 256);
        }
        int bad = 0;
        int n = 0;
        while (n < 120) {
            u64 a = u64(0); i64 b = i64(0); u64 c = u64(0);
            int k = 0;
            while (k < n) {
                a += u64(w[k]) * u64(p[k]);
                b += i64(v[k]);
                c += u64(w[k]);
                ++k;
            }
            if (uw(w, p, n) != u32(a & u64(4294967295))) { bad += 1; }
            if (sw(v, n) != int(b)) { bad += 1; }
            if (uq(w, n) != c) { bad += 1; }
            if (sq(v, n) != b) { bad += 1; }
            copy16(d, w, n);
            k = 0;
            while (k < n) {
                if (d[k] != w[k]) { bad += 1; }
                ++k;
            }
            ++n;
        }
        free(w); free(v); free(p); free(d);
        return bad;
    }
)";

TEST_CASE("LoopVec mixed widths: 2-byte elements extend into i32 and i64 lanes", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecWordLoadSrc, {"uw@", "sw@", "uq@", "sq@", "copy16@"}, {});
}

// Word lanes: what a word's own bits decide widens (a product, a right shift of a word as read, a
// select, a count, a search); a right shift of a sum, whose 17th bit no lane holds, does not. The
// values are word_lanes_selftest's to check over every trip.
static const char* kVecWordLaneSrc = R"(
    #noinline function scale(i16* d, const i16* a, i64 n, i16 by) -> void {
        for 0..n : i { d[i] = i16(a[i] * by + 3); }
    }
    #noinline function high(u16* d, const u16* a, i64 n) -> void {
        for 0..n : i { d[i] = u16(int(a[i]) >> 9); }
    }
    #noinline function most(i16* d, const i16* a, const i16* b, i64 n) -> void {
        for 0..n : i { d[i] = a[i] > b[i] ? a[i] : b[i]; }
    }
    #noinline function count(const u16* a, i64 n, u16 t) -> i64 {
        i64 c = 0;
        for 0..n : i { if (a[i] == t) { ++c; } }
        return c;
    }
    #noinline function find(const u16* a, i64 n, u16 t) -> i64 {
        for 0..n : i { if (a[i] == t) { return i; } }
        return -1;
    }
    #noinline function middle(u16* d, const u16* a, const u16* b, i64 n) -> void {
        for 0..n : i { d[i] = u16((int(a[i]) + int(b[i])) >> 1); }
    }
    function main() -> int {
        i16<67> a, b, d;
        u16<67> u, v, w;
        for 0..67 : i { a[i] = i16(i * 977 - 30000); b[i] = i16(20000 - i * 611); u[i] = u16(i * 977); v[i] = u16(65535 - i); }
        int bad = 0;
        scale(d.begin(), a.begin(), 67, -7);
        for 0..67 : i { if (d[i] != i16(int(a[i]) * -7 + 3)) { ++bad; } }
        most(d.begin(), a.begin(), b.begin(), 67);
        for 0..67 : i { if (int(d[i]) != (int(a[i]) > int(b[i]) ? int(a[i]) : int(b[i]))) { ++bad; } }
        high(w.begin(), u.begin(), 67);
        for 0..67 : i { if (int(w[i]) != int(u[i]) / 512) { ++bad; } }
        middle(w.begin(), u.begin(), v.begin(), 67);
        for 0..67 : i { if (int(w[i]) != (int(u[i]) + int(v[i])) / 2) { ++bad; } }
        if (find(u.begin(), 67, u[41]) != 41 || find(u.begin(), 67, 5) != -1 || count(u.begin(), 67, u[66]) != 1) { ++bad; }
        return bad;
    }
)";

TEST_CASE("LoopVec: words run in word lanes", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecWordLaneSrc, {"scale@", "high@", "most@", "count@", "find@"},
                         {{"middle@", "a right shift of a word with no extension"}});
}

// Integer min / max reductions: exact in any order, every lane starts at `init`, the middle
// block folds the lanes by the same compare and blend. Signed and unsigned, i32 and i64,
// either compare order, `?:` and `if` forms, a tie (`>=`) and a start outside the data. A
// select on an equality is a last-value choice, not a min / max: declined.
static const char* kVecMinMaxSrc = R"(
    import std;
    #noinline function imax(int* a, int n, int m0) -> int {
        int m = m0;
        for 0..n : i { m = a[i] > m ? a[i] : m; }
        return m;
    }
    #noinline function imin_r(int* a, int n) -> int {
        int m = 2147483647;
        for 0..n : i { m = m > a[i] ? a[i] : m; }
        return m;
    }
    #noinline function umax32(u32* a, int n) -> u32 {
        u32 m = u32(0);
        for 0..n : i { if (a[i] >= m) { m = a[i]; } }
        return m;
    }
    #noinline function lmax(i64* a, int n) -> i64 {
        i64 m = i64(-9000000000);
        for 0..n : i { if (a[i] > m) { m = a[i]; } }
        return m;
    }
    #noinline function umin64(u64* a, int n) -> u64 {
        u64 m = u64(18446744073709551615);
        for 0..n : i { if (a[i] < m) { m = a[i]; } }
        return m;
    }
    #noinline function lastdiff(int* a, int n) -> int {
        int m = 0;
        for 0..n : i { m = a[i] != m ? a[i] : m; }
        return m;
    }
    function main() -> int {
        int* a = alloc(4 * 200); u32* u = alloc(4 * 200); i64* l = alloc(8 * 200); u64* q = alloc(8 * 200);
        for 0..200 : k {
            a[k] = (int(k) * 7919) % 1001 - 500;
            u[k] = u32(k) * u32(2654435761);
            l[k] = i64(k) * i64(97531) * (k % 2 == 0 ? i64(1) : i64(-1)) - i64(3000000000);
            q[k] = u64(k) * u64(11400714819323198485);
        }
        int bad = 0;
        for 0..120 : n {
            int e1 = 7; int e2 = 2147483647; u32 e3 = u32(0); i64 e4 = i64(-9000000000);
            u64 e5 = u64(18446744073709551615); int e6 = 0;
            for 0..n : k {
                if (a[k] > e1) { e1 = a[k]; }
                if (a[k] < e2) { e2 = a[k]; }
                if (u[k] >= e3) { e3 = u[k]; }
                if (l[k] > e4) { e4 = l[k]; }
                if (q[k] < e5) { e5 = q[k]; }
                if (a[k] != e6) { e6 = a[k]; }
            }
            if (imax(a, int(n), 7) != e1) { bad += 1; }
            if (imin_r(a, int(n)) != e2) { bad += 1; }
            if (umax32(u, int(n)) != e3) { bad += 1; }
            if (lmax(l, int(n)) != e4) { bad += 1; }
            if (umin64(q, int(n)) != e5) { bad += 1; }
            if (lastdiff(a, int(n)) != e6) { bad += 1; }
        }
        free(a); free(u); free(l); free(q);
        return bad;
    }
)";

TEST_CASE("LoopVec: integer min / max reductions fold lane by lane", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecMinMaxSrc, {"imax@", "imin_r@", "umax32@", "lmax@", "umin64@"},
                         {{"lastdiff@", "its select is on an equality"}});
}

// FP min / max reductions (maxsd, and minss / the blend the if-converter makes for `?:`),
// bit for bit against a scalar reference the vectorizer declines (it stores): zeros of both
// signs in either order (the zero fallback reruns the scalar loop), a NaN in the data (never
// taken), a NaN start (kept), every length 0..40. A max beside a sum declines: the fallback
// would add the sum twice.
static const char* kVecFpMinMaxSrc = R"(
    import std;
    #noinline function vmax(double* a, int n, double init) -> double {
        double m = init;
        for 0..n : i { if (a[i] > m) { m = a[i]; } }
        return m;
    }
    #noinline function vmin(double* a, int n, double init) -> double {
        double m = init;
        for 0..n : i { m = a[i] < m ? a[i] : m; }
        return m;
    }
    #noinline function fmax32(float* a, int n) -> float {
        float m = -1.0e30;
        for 0..n : i { if (a[i] > m) { m = a[i]; } }
        return m;
    }
    #noinline function rmax(double* a, int n, double init, double* sink) -> double {
        double m = init;
        for 0..n : i { if (a[i] > m) { m = a[i]; } sink[i] = a[i]; }
        return m;
    }
    #noinline function rmin(double* a, int n, double init, double* sink) -> double {
        double m = init;
        for 0..n : i { m = a[i] < m ? a[i] : m; sink[i] = a[i]; }
        return m;
    }
    #noinline function maxsum(double* a, int n, double* s) -> double {
        double m = -1.0e300;
        double t = 0.0;
        for 0..n : i { if (a[i] > m) { m = a[i]; } t = t + a[i]; }
        s[0] = t;
        return m;
    }
    function same(double x, double y) -> bool { return bit_cast<u64>(x) == bit_cast<u64>(y); }
    function main() -> int {
        double* a = alloc(48 * 8);
        float* f = alloc(48 * 4);
        double* sink = alloc(48 * 8);
        double nan = 0.0 / 0.0;
        double nz = -0.0;
        int bad = 0;
        for 0..6 : pat {
            for 0..41 : len {
                int n = int(len);
                for 0..n : i {
                    double v = double((i * 37 + pat * 11) % 23) - 11.0;
                    if (pat == 1) { v = (i % 2 == 0) ? 0.0 : nz; }
                    if (pat == 2) { v = (i % 2 == 0) ? nz : 0.0; }
                    if (pat == 3 && i == n / 2) { v = nan; }
                    if (pat == 4) { v = -v * v; }
                    if (pat == 5 && i % 5 == 3) { v = nz; }
                    a[i] = v;
                    f[i] = float(v);
                }
                double<3> inits;
                inits[0] = -1.0e300;
                inits[1] = nz;
                inits[2] = nan;
                for 0..3 : k {
                    double init = inits[k];
                    if (!same(vmax(a, n, init), rmax(a, n, init, sink))) { bad += 1; }
                    double hi = k == 0 ? 1.0e300 : init;
                    if (!same(vmin(a, n, hi), rmin(a, n, hi, sink))) { bad += 1; }
                }
                if (pat != 3) {
                    float e = -1.0e30;
                    for 0..n : i { if (f[i] > e) { e = f[i]; } sink[0] = double(e); }
                    if (fmax32(f, n) != e) { bad += 1; }
                }
                if (!same(maxsum(a, n, sink), rmax(a, n, -1.0e300, sink +@ 0))) { bad += 1; }
            }
        }
        free(a); free(f); free(sink);
        return bad;
    }
)";

TEST_CASE("LoopVec: FP min / max reductions agree with the scalar loop bit for bit", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecFpMinMaxSrc, {"vmax@", "vmin@", "fmax32@"},
                         {{"rmax@", "an FP min / max in a loop that stores"},
                          {"maxsum@", "an FP min / max beside another reduction"}});
}

// A max or min that takes only a strictly better value and starts at a constant zero never
// reruns the scalar loop on a zero result: the result is the start, of the start's sign. So it
// widens in a loop that stores and beside another reduction too. `>=` takes an equal zero, of
// either sign: it still reruns, and still declines beside a store. Bit for bit against a
// copy whose compare is a call, every length 0..40: all zeros, zeros of both signs, all below zero, one value above, a NaN.
static const char* kVecFpMaxZeroSrc = R"(
    import std;
    #noinline function over(double x, double m) -> bool { return x > m; }
    #noinline function any32(const float* a, i64 n) -> float {
        float m = 0.0f;
        for 0..n : i { if (a[i] > m) { m = a[i]; } }
        return m;
    }
    #noinline function low64(const double* a, i64 n) -> double {
        double m = -0.0;
        for 0..n : i { m = a[i] < m ? a[i] : m; }
        return m;
    }
    #noinline function maxstore(const float* a, float* out, i64 n) -> float {
        float m = 0.0f;
        for 0..n : i { const float v = a[i] * 2.0f; out[i] = v; if (v > m) { m = v; } }
        return m;
    }
    #noinline function any16(const float* a) -> bool {
        float m = 0.0f;
        for 0..i64(16) : i { if (a[i] > m) { m = a[i]; } }
        return m > 0.0f;
    }
    #noinline function maxge(const float* a, float* out, i64 n) -> float {
        float m = 0.0f;
        for 0..n : i { const float v = a[i]; out[i] = v; if (v >= m) { m = v; } }
        return m;
    }
    function bits(float x) -> u32 { return bit_cast<u32>(x); }
    function main() -> int {
        float<48> a; double<48> d; float<48> out;
        const double nan = 0.0 / 0.0;
        int bad = 0;
        for 0..6 : pat {
            for 0..41 : len {
                const i64 n = i64(len);
                for 0..48 : i {
                    double v = 0.0;
                    if (pat == 1) { v = i % 2 == 0 ? -0.0 : 0.0; }
                    if (pat == 2) { v = -1.0 - double(i); }
                    if (pat == 3) { v = i == 7 ? 3.0 : -0.0; }
                    if (pat == 4) { v = i % 3 == 0 ? nan : -0.0; }
                    if (pat == 5) { v = double((i * 37) % 23) - 11.0; }
                    a[i] = float(v); d[i] = v; out[i] = 99.0f;
                }
                float m = 0.0f; float m2 = 0.0f; double lo = -0.0; bool some = false;
                for 0..n : i {
                    if (over(a[i], m)) { m = a[i]; }
                    if (over(a[i] * 2.0f, m2)) { m2 = a[i] * 2.0f; }
                    if (over(lo, d[i])) { lo = d[i]; }
                }
                for 0..16 : i { if (over(a[i], 0.0)) { some = true; } }
                if (bits(any32(&a[0], n)) != bits(m)) { bad += 1; }
                if (bit_cast<u64>(low64(&d[0], n)) != bit_cast<u64>(lo)) { bad += 1; }
                if (bits(maxstore(&a[0], &out[0], n)) != bits(m2)) { bad += 1; }
                for 0..n : i { if (bits(out[i]) != bits(a[i] * 2.0f)) { bad += 1; } }
                if (out[n] != 99.0f) { bad += 1; }
                if (any16(&a[0]) != some) { bad += 1; }
                if (maxge(&a[0], &out[0], n) != m) { bad += 1; }
            }
        }
        return bad;
    }
)";

TEST_CASE("LoopVec: a strict FP max from zero has no scalar rerun", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecFpMaxZeroSrc, {"any32@", "low64@", "maxstore@", "any16@"},
                         {{"maxge@", "an FP min / max in a loop that stores"}});
}

// A reduction's lanes fold to one at the loop's end: at 512 bits the zmm's upper 256 onto its
// lower first (vextracti64x4 / vextractf64x4, then the ymm fold), at 256 the ymm fold alone. An
// integer sum, an FP max, an i64 max and an i64 element-wise min, each right at every length
// 0..40. The i64 max and min are one VPMAXSQ / VPMINSQ at v4 (EVEX only), a compare and a blend
// at v3. The body of the three cases below, at `level`, for vectors named `reg`.
void reductionFoldAt(int level, const std::string& reg) {
    const std::string src = R"(
        import std;
        #noinline function isum(const i64* a, i64 n) -> i64 {
            i64 s = 3;
            for 0..n : i { s = s + a[i]; }
            return s;
        }
        #noinline function dmax(const double* a, i64 n) -> double {
            double m = -1.0e300;
            for 0..n : i { if (a[i] > m) { m = a[i]; } }
            return m;
        }
        #noinline function imax(const i64* a, i64 n) -> i64 {
            i64 m = -1000;
            for 0..n : i { if (a[i] > m) { m = a[i]; } }
            return m;
        }
        #noinline function qmin(const i64* a, const i64* b, i64* c, i64 n) -> void {
            for 0..n : i { const i64 x = a[i]; const i64 y = b[i]; c[i] = x < y ? x : y; }
        }
        function main() -> int {
            i64* a = alloc(40 * 8);
            i64* b = alloc(40 * 8);
            i64* c = alloc(40 * 8);
            double* d = alloc(40 * 8);
            int bad = 0;
            for 0..40 : n {
                i64 e = 3;
                double m = -1.0e300;
                i64 im = -1000;
                for 0..n : k {
                    a[k] = (k * 37) % 23 - 11;
                    b[k] = (k * 13) % 17 - 8;
                    d[k] = double((k * 29) % 31) - 15.0;
                    e = e + a[k];
                    if (d[k] > m) { m = d[k]; }
                    if (a[k] > im) { im = a[k]; }
                }
                if (isum(a, n) != e) { bad += 1; }
                if (dmax(d, n) != m) { bad += 1; }
                if (imax(a, n) != im) { bad += 1; }
                qmin(a, b, c, n);
                for 0..n : k {
                    const i64 want = a[k] < b[k] ? a[k] : b[k];
                    if (c[k] != want) { bad += 1; }
                }
            }
            free(a); free(b); free(c); free(d);
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const std::string s = functionAsm(all, "isum@");
    const std::string m = functionAsm(all, "dmax@");
    const std::string im = functionAsm(all, "imax@");
    const std::string qm = functionAsm(all, "qmin@");
    INFO(s);
    INFO(m);
    INFO(im);
    INFO(qm);
    const bool zmm = reg == "zmm";
    CHECK(countOf(s, ("vpaddq " + reg).c_str()) >= 1);
    CHECK(countOf(s, "vextracti64x4") == (zmm ? 1 : 0));
    CHECK(countOf(m, ("vmaxpd " + reg).c_str()) >= 1);
    CHECK(countOf(m, "vextractf64x4") == (zmm ? 1 : 0));
    CHECK(countOf(im, "vextracti64x4") == (zmm ? 1 : 0));
    if (level == 4) {
        CHECK(countOf(im, ("vpmaxsq " + reg).c_str()) >= 1);
        CHECK(countOf(qm, ("vpminsq " + reg).c_str()) >= 1);
        CHECK(countOf(im, "vpcmpgtq") + countOf(qm, "vpcmpgtq") == 0);
    } else {
        CHECK(countOf(im, ("vpcmpgtq " + reg).c_str()) >= 1);
        CHECK(countOf(qm, ("vpcmpgtq " + reg).c_str()) >= 1);
    }
}

TEST_CASE("LoopVec: a reduction's lanes fold to one", "[vec][loopvec][exec]") {
    if (runsAtLevel(3)) reductionFoldAt(3, "ymm");
}

TEST_CASE("LoopVec: a reduction's lanes fold to one (v4)", "[vec][loopvec][exec][evex]") {
    if (runsAtLevel(4) && runsAtVectorBits(256)) reductionFoldAt(4, "ymm");
}

TEST_CASE("LoopVec: a reduction's lanes fold to one (512)", "[vec][loopvec][exec][zmm]") {
    if (runsAtVectorBits(512)) reductionFoldAt(4, "zmm");
}

// The masked tail (loop-vectorize-masked-tail): at 512 bits the
// elements a vector loop leaves, and a trip shorter than one vector iteration, run as k-masked zmm
// iterations, no scalar loop. Every trip count from 0 past two vector iterations of an f64 and an
// i32 map (each with a sentinel one past the end, which a masked store must not touch) and of
// i64 and i32 sums, an i32 product, an i32 min and an i64 max (each lane past the end must keep
// its sum). Right in every configuration; where the tail is built, each loop has one.
// Whether a 512-bit loop here gets its masked tail: a zmm target with the tail's flag on. The
// tests below check its shape only then (the programs' results everywhere).
static bool maskedTailBuilt() {
    const Flag* tail = FlagRegistry::instance().find("loop-vectorize-masked-tail");
    REQUIRE(tail);
    return std::string(targetVecReg()) == "zmm" && tail->asBool();
}

TEST_CASE("LoopVec: a masked tail runs what the vector loop leaves", "[vec][loopvec][exec][zmm]") {
    const std::string src = R"(
        import memory;
        import string;
        #noinline function map64(double* c, const double* a, const double* b, i64 n) -> void {
            for 0..n : i { c[i] = a[i] * 2.0 + b[i]; }
        }
        #noinline function map32(int* c, const int* a, const int* b, i64 n) -> void {
            for 0..n : i { c[i] = a[i] + b[i] * 3; }
        }
        #noinline function sum64(const i64* a, i64 n) -> i64 { i64 s = 7; for 0..n : i { s += a[i]; } return s; }
        #noinline function sum32(const int* a, i64 n) -> int { int s = 7; for 0..n : i { s += a[i]; } return s; }
        #noinline function prod32(const int* a, i64 n) -> int { int p = 1; for 0..n : i { p *= a[i]; } return p; }
        #noinline function min32(const int* a, i64 n) -> int {
            int m = 1000000;
            for 0..n : i { if (a[i] < m) { m = a[i]; } }
            return m;
        }
        #noinline function max64(const i64* a, i64 n) -> i64 {
            i64 m = -5000000000;
            for 0..n : i { if (a[i] > m) { m = a[i]; } }
            return m;
        }
        function main() -> int {
            int<72> a; int<72> b; int<73> c;
            i64<72> la;
            double<72> da; double<72> db; double<73> dc;
            for 0..72 : i {
                a[i] = int(i * 37 % 11) - 5;
                b[i] = int(i % 13) + 1;
                la[i] = i * 1000000007 - 40000000000;
                da[i] = double(i % 9) * 0.25;
                db[i] = double(i % 5) - 1.5;
            }
            int bad = 0;
            for (i64 n = 0; n <= 70; n += 1) {
                c[n] = -77;
                dc[n] = -77.0;
                map32(&c[0], &a[0], &b[0], n);
                map64(&dc[0], &da[0], &db[0], n);
                i64 e64 = 7; int e32 = 7; int p32 = 1; int m32 = 1000000; i64 x64 = -5000000000;
                for (i64 i = 0; i < n; i += 1) {
                    if (c[i] != a[i] + b[i] * 3) { bad += 1; }
                    if (dc[i] != da[i] * 2.0 + db[i]) { bad += 1; }
                    e64 += la[i];
                    e32 += a[i];
                    p32 *= b[i];
                    if (a[i] < m32) { m32 = a[i]; }
                    if (la[i] > x64) { x64 = la[i]; }
                }
                if (c[n] != -77 || dc[n] != -77.0) { bad += 1000; }
                if (sum64(&la[0], n) != e64) { bad += 1; }
                if (sum32(&a[0], n) != e32) { bad += 1; }
                if (prod32(&b[0], n) != p32) { bad += 1; }
                if (min32(&a[0], n) != m32) { bad += 1; }
                if (max64(&la[0], n) != x64) { bad += 1; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !maskedTailBuilt()) return;   // the vectorizer is -O2's
    for (const char* fn : {"map64@", "map32@", "sum64@", "sum32@", "prod32@", "min32@", "max64@"}) {
        const std::string f = functionAsm(all, fn);
        INFO(f);
        CHECK(countOf(f, "bzhi") >= 1);
        CHECK(countOf(f, "}{z}") >= 1);   // a zero-masked load
        // A masked store writes no register: no copy of its value into the register numbered
        // as its base comes before it (a merge-masking tie once did: `vmovapd zmm1, zmm18` before
        // `vmovupd [rcx + ...]{k1}, zmm18`, clobbering zmm1).
        std::istringstream lines(f);
        std::string prev, line;
        while (std::getline(lines, line)) {
            if (line.find("]{k") != std::string::npos) {
                INFO(prev << "\n" << line);
                CHECK(prev.find("vmovap") == std::string::npos);
            }
            prev = line;
        }
    }
}

// The full-vector tail (loop-vectorize-full-tail): with no masked tail (a 256-bit target), a map
// of two parts runs the whole vectors its vector loop leaves one part at a time, then the scalar
// loop the rest from where the tail stopped. Every trip from 0 past three of the loop's
// iterations, a byte map (to_lower's shape) and an i32 map, each with a sentinel one past the
// end. Right everywhere; where the tail is built, each map has one.
static bool fullTailBuilt() {
    const Flag* tail = FlagRegistry::instance().find("loop-vectorize-full-tail");
    REQUIRE(tail);
    return std::string(targetVecReg()) == "ymm" && tail->asBool();
}

TEST_CASE("LoopVec: a full-vector tail runs the whole vectors the vector loop leaves", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import memory;
        #noinline function lower8(u8* p, i64 n) -> void {
            for 0..n : i {
                const u8 c = p[i];
                const u8 add = c - u8(65) < u8(26) ? u8(32) : u8(0);
                p[i] = c + add;
            }
        }
        #noinline function map32(int* c, const int* a, i64 n) -> void {
            for 0..n : i { c[i] = a[i] * 3 + 1; }
        }
        function main() -> int {
            u8<200> s;
            int<200> a; int<201> c;
            for 0..200 : i { a[i] = int(i % 17) - 8; }
            int bad = 0;
            for (i64 n = 0; n <= 199; n += 1) {
                for 0..200 : i { s[i] = u8(65 + int(i % 26)); }
                lower8(&s[0], n);
                for 0..200 : i {
                    const u8 want = i < n ? u8(97 + int(i % 26)) : u8(65 + int(i % 26));
                    if (s[i] != want) { bad += 1; }
                }
                c[n] = -77;
                map32(&c[0], &a[0], n);
                for (i64 i = 0; i < n; i += 1) { if (c[i] != a[i] * 3 + 1) { bad += 1; } }
                if (c[n] != -77) { bad += 1000; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !fullTailBuilt()) return;   // the vectorizer is -O2's
    for (const char* fn : {"lower8@", "map32@"}) {
        const std::string f = functionAsm(all, fn);
        INFO(f);
        CHECK(f.find("vec.tail.check") != std::string::npos);
        CHECK(f.find("vec.tail.b") != std::string::npos);
        // ... and half a vector of what is left after them (loop-vectorize-half-tail).
        const Flag* half = FlagRegistry::instance().find("loop-vectorize-half-tail");
        REQUIRE(half);
        CHECK((f.find("vec.half.b") != std::string::npos) == half->asBool());
    }
}

// The masked tail of a predicated body: the body's blocks copied --
// a branched-over arm and its join included -- each arm's k ANDed with the tail's for its loads
// and stores. The lane widths vec_width_crossover's predicated rows do not take: `fsel` branches
// over an f32 arm (16 lanes), `iarm` over an i64 arm's store (8 lanes), `icnt` sums an unsigned
// i32 compare's truth in one block, `chain_val` is an else-if chain of two branched-over f64
// arms. Every trip 0..70 against the element function, the elements past the trip untouched.
TEST_CASE("LoopVec: a predicated body's masked tail runs what the vector loop leaves", "[vec][loopvec][exec][zmm]") {
    const char* src = R"(
        import memory;
        #noinline function fsel(float* y, const float* x, int n) -> void {
            for 0..n : i { y[i] = x[i] < 1.5f ? y[i] + x[i] * 4.0f : x[i] - 0.25f; }
        }
        #noinline function fsel_ref(float y, float x) -> float { return x < 1.5f ? y + x * 4.0f : x - 0.25f; }
        #noinline function iarm(i64* z, const i64* x, const i64* y, int n) -> void {
            for 0..n : i { if (x[i] >= 9) { z[i] = x[i] * 5 - y[i]; } }
        }
        #noinline function icnt(const u32* x, const u32* y, int n) -> int {
            int c = 0;
            for 0..n : i { c += x[i] < y[i] ? 3 : 0; }
            return c;
        }
        #inline function chain1(double a) -> double {
            double t = a;
            double h = 0.0;
            if (a >= 2.0) {
                t = -1.0 / a;
                t = t * t * 0.5 + t * 1.25;
                h = 1.5;
            } else if (a >= 1.0) {
                t = (a - 1.0) / (a + 1.0);
                t = t * t * 0.25 - t * 1.5;
                h = 0.75;
            }
            return h + t * 3.0;
        }
        #noinline function chain_ref(double a) -> double { return chain1(a); }
        #noinline function chain_val(double* x, double* y, int n) -> void { for 0..n : i { y[i] = chain1(x[i]); } }
        function main() -> int {
            const int cap = 96;
            float* fx = alloc(4 * cap); float* fy = alloc(4 * cap); float* fy0 = alloc(4 * cap);
            double* x = alloc(8 * cap); double* y = alloc(8 * cap);
            i64* a = alloc(8 * cap); i64* b = alloc(8 * cap); i64* z = alloc(8 * cap);
            u32* ua = alloc(4 * cap); u32* ub = alloc(4 * cap);
            int bad = 0;
            for 0..71 : len {
                const int n = int(len);
                for 0..cap : k {
                    fx[k] = float(k % 7) * 0.5f - 0.75f;
                    fy[k] = float(k % 5) - 7.0f;
                    fy0[k] = fy[k];
                    x[k] = double(k % 9) * 0.5 - 0.5;
                    a[k] = i64(k * 7 % 17);
                    b[k] = i64(k % 4) * 4;
                    z[k] = -100;
                    ua[k] = u32(k * 5 % 11) + u32(0xFFFFFFF0);
                    ub[k] = u32(k % 3) + u32(0xFFFFFFF4);
                }
                fsel(fy, fx, n);
                for 0..cap : k { if (fy[k] != (k < n ? fsel_ref(fy0[k], fx[k]) : fy0[k])) { bad += 1; } }
                iarm(z, a, b, n);
                for 0..cap : k {
                    const i64 want = k < n && a[k] >= 9 ? a[k] * 5 - b[k] : -100;
                    if (z[k] != want) { bad += 1; }
                }
                int want = 0;
                for 0..n : k { if (ua[k] < ub[k]) { want += 3; } }
                if (icnt(ua, ub, n) != want) { bad += 100; }
                for 0..cap : k { y[k] = -9.0; }
                chain_val(x, y, n);
                for 0..cap : k { if (y[k] != (k < n ? chain_ref(x[k]) : -9.0)) { bad += 1; } }
            }
            free(fx); free(fy); free(fy0); free(x); free(y); free(a); free(b); free(z); free(ua); free(ub);
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !maskedTailBuilt()) return;   // the vectorizer is -O2's
    for (const char* fn : {"fsel@", "iarm@", "icnt@", "chain_val@"}) {
        const std::string f = functionAsm(all, fn);
        INFO(f);
        CHECK(countOf(f, "bzhi") >= 1);
        CHECK(f.find("vec.tail") != std::string::npos);
    }
    // iarm's arm: its load and store under the arm's lanes AND the tail's.
    CHECK(functionAsm(all, "iarm@").find("kandq") != std::string::npos);
    // icnt's `c + (lt ? 3 : 0)`: one merge-masked add, no select of the zero (foldMaskedAdds).
    const std::string cnt = functionAsm(all, "icnt@");
    CHECK(cnt.find("vpblendm") == std::string::npos);
    CHECK(cnt.find("vpaddd zmm") != std::string::npos);
}

// Interleave groups under an IV of step 1: f64 pairs at a stride of 16 bytes. A load group
// is two vectors split into the even and the odd elements in order (VUNPCKL/HPD, VPERMPD), a
// store group the reverse. A complex multiply (two load groups, a store group), pairs summed
// into a unit-stride stream (only right if the split keeps element order), and an in-place
// swap of each pair (a load group, then a store group on the same base). Trips 0..149.
// Declined: a group whose lane 1 is read before lane 0.
static const char* kVecInterleaveSrc = R"(
    import std;
    #noinline function cmul(double* a, double* b, double* o, i64 n, double s) -> void {
        for 0..n : i {
            i64 r = 2 * i;
            double ar = a[r];
            double ai = a[r + 1];
            double br = b[r] * s;
            double bi = b[r + 1] * s;
            o[r] = ar * br - ai * bi;
            o[r + 1] = ar * bi + ai * br;
        }
    }
    #noinline function pairsum(double* a, double* y, i64 n) -> void {
        for 0..n : i { y[i] = a[2 * i] - 2.0 * a[2 * i + 1]; }
    }
    #noinline function swap2(double* a, i64 n) -> void {
        for 0..n : i {
            double x = a[2 * i];
            double z = a[2 * i + 1];
            a[2 * i] = z;
            a[2 * i + 1] = x;
        }
    }
    #noinline function pairone(double* a, i64 k) -> double { return a[2 * k] - 2.0 * a[2 * k + 1]; }
    #noinline function oddfirst(double* a, double* y, i64 n) -> void {
        for 0..n : i {
            double z = a[2 * i + 1];
            y[i] = z * 3.0 + a[2 * i];
        }
    }
    function main() -> int {
        double* a = alloc(8 * 400); double* b = alloc(8 * 400); double* o = alloc(8 * 400); double* y = alloc(8 * 400);
        int bad = 0;
        for 0..150 : n {
            for 0..400 : k { a[k] = double(k) * 0.5 - 3.0; b[k] = 7.0 - double(k) * 0.25; }
            cmul(a, b, o, i64(n), 1.5);
            for 0..n : k {
                double br = b[2 * k] * 1.5; double bi = b[2 * k + 1] * 1.5;
                if (o[2 * k] != a[2 * k] * br - a[2 * k + 1] * bi) { bad += 1; }
                if (o[2 * k + 1] != a[2 * k] * bi + a[2 * k + 1] * br) { bad += 1; }
            }
            pairsum(a, y, i64(n));
            for 0..n : k { if (y[k] != a[2 * k] - 2.0 * a[2 * k + 1]) { bad += 1; } }
            // Writing into its own source: the ranges meet, so the scalar loop (the reference
            // calls per element, which no vectorizer takes).
            for 0..400 : k { o[k] = a[k]; b[k] = a[k]; }
            pairsum(o, o +@ 40, i64(n));
            for 0..n : k { b[40 + k] = pairone(b, i64(k)); }
            for 0..400 : k { if (o[k] != b[k]) { bad += 1; } }
            oddfirst(a, y, i64(n));
            for 0..n : k { if (y[k] != a[2 * k + 1] * 3.0 + a[2 * k]) { bad += 1; } }
            swap2(a, i64(n));
            for 0..(2 * n) : k {
                double want = double(k % 2 == 0 ? k + 1 : k - 1) * 0.5 - 3.0;
                if (a[k] != want) { bad += 1; }
            }
            if (a[2 * n] != double(2 * n) * 0.5 - 3.0) { bad += 1; }
        }
        free(a); free(b); free(o); free(y);
        return bad;
    }
)";

// rng's normal fill, in its three parts: u64 pairs at stride 2 read as an f64 loop's bit lanes
// (an interleave group of integer data); Box-Muller's pair, whose interleaved stores sit after
// log's and sin / cos's arms, in blocks every lane runs; and a strip-mined chunk loop,
// `min(rest, 256)` its parent's bound every entry, whose table gathers are not a CSR row's. Each
// checked bit for bit against one element at a time through a #noinline call.
static const char* kVecBoxMullerSrc = R"(
    import math;
    #noinline function ipairs(const u64* a, double* y, i64 n) -> void {
        for 0..n : p {
            y[2 * p] = double(a[2 * p] >> u64(11));
            y[2 * p + 1] = double(a[2 * p + 1] >> u64(11)) * 0.5;
        }
    }
    #noinline function bm(const u64* a, double* y, i64 n) -> void {
        for 0..n : p {
            const double rho = sqrt(-2.0 * log(double((a[2 * p] >> u64(11)) + u64(1)) * 1.1102230246251565e-16));
            const double t = 6.283185307179586 * (double(a[2 * p + 1] >> u64(11)) * 1.1102230246251565e-16);
            y[2 * p] = rho * cos(t);
            y[2 * p + 1] = rho * sin(t);
        }
    }
    #inline function chunk_of(i64 n, i64 base) -> i64 { return n - base < 256 ? n - base : 256; }
    #noinline function chunked(const double* x, double* y, i64 n) -> void {
        for (i64 base = 0; base < n; base += 256) {
            const i64 m = chunk_of(n, base);
            for 0..m : k { y[base + k] = log(x[base + k]); }
        }
    }
    #noinline function bmf(const u64* a, float* y, i64 n) -> void {
        for 0..n : p {
            const double rho = sqrt(-2.0 * log(double((a[2 * p] >> u64(11)) + u64(1)) * 1.1102230246251565e-16));
            const double t = 6.283185307179586 * (double(a[2 * p + 1] >> u64(11)) * 1.1102230246251565e-16);
            y[2 * p] = float(rho * cos(t));
            y[2 * p + 1] = float(rho * sin(t));
        }
    }
    #noinline function halfpair(const double* a, float* y, i64 n) -> void {
        for 0..n : p { y[2 * p] = float(a[2 * p] * 2.0); y[2 * p + 1] = float(a[2 * p + 1] * 3.0); }
    }
    #noinline function halfpair2(const double* a, const double* b, float* y, i64 n) -> void {
        for 0..n : p { y[2 * p] = float(a[p]); y[2 * p + 1] = float(b[p]); }
    }
    #noinline function bm_one(u64 a, u64 b, double* c, double* s) -> void {
        const double rho = sqrt(-2.0 * log(double((a >> u64(11)) + u64(1)) * 1.1102230246251565e-16));
        const double t = 6.283185307179586 * (double(b >> u64(11)) * 1.1102230246251565e-16);
        *c = rho * cos(t);
        *s = rho * sin(t);
    }
    #noinline function log_one(double v) -> double { return log(v); }
    function main() -> int {
        u64<512> a;
        u64 s = 0x9E3779B97F4A7C15;
        for 0..512 : k { s = s * u64(6364136223846793005) + u64(1442695040888963407); a[k] = s; }
        double<512> y;
        double<512> z;
        double<512> d;
        float<512> f;
        int bad = 0;
        for 0..131 : n {
            for 0..512 : k { y[k] = -1.0; }
            ipairs(&a[0], &y[0], i64(n));
            for 0..i64(n) : p {
                if (y[2 * p] != double(a[2 * p] >> u64(11))) { bad |= 1; }
                if (y[2 * p + 1] != double(a[2 * p + 1] >> u64(11)) * 0.5) { bad |= 1; }
            }
            if (y[2 * n] != -1.0) { bad |= 1; }
            bm(&a[0], &y[0], i64(n));
            for 0..i64(n) : p {
                double c = 0.0;
                double sn = 0.0;
                bm_one(a[2 * p], a[2 * p + 1], &c, &sn);
                if (bit_cast<u64>(y[2 * p]) != bit_cast<u64>(c) || bit_cast<u64>(y[2 * p + 1]) != bit_cast<u64>(sn)) { bad |= 2; }
            }
            for 0..512 : k { f[k] = -1.0f; }
            bmf(&a[0], &f[0], i64(n));
            for 0..i64(n) : p {
                double c = 0.0;
                double sn = 0.0;
                bm_one(a[2 * p], a[2 * p + 1], &c, &sn);
                if (bit_cast<u32>(f[2 * p]) != bit_cast<u32>(float(c)) || bit_cast<u32>(f[2 * p + 1]) != bit_cast<u32>(float(sn))) { bad |= 8; }
            }
            if (f[2 * n] != -1.0f) { bad |= 8; }
            for 0..512 : k { d[k] = double(k) * 1.25 - 100.0; f[k] = -1.0f; }
            halfpair(&d[0], &f[0], i64(n));
            for 0..i64(n) : p {
                if (f[2 * p] != float(d[2 * p] * 2.0) || f[2 * p + 1] != float(d[2 * p + 1] * 3.0)) { bad |= 16; }
            }
            if (f[2 * n] != -1.0f) { bad |= 16; }
            for 0..512 : k { f[k] = -1.0f; }
            halfpair2(&d[0], &d[256], &f[0], i64(n));
            for 0..i64(n) : p {
                if (f[2 * p] != float(d[p]) || f[2 * p + 1] != float(d[256 + p])) { bad |= 32; }
            }
            if (f[2 * n] != -1.0f) { bad |= 32; }
        }
        for 0..512 : k { z[k] = double(k) * 0.37 + 0.01; }
        for (i64 n = 0; n <= 512; n += 37) {
            chunked(&z[0], &y[0], n);
            for 0..n : k { if (bit_cast<u64>(y[k]) != bit_cast<u64>(log_one(z[k]))) { bad |= 4; } }
        }
        return bad;
    }
)";

TEST_CASE("LoopVec: Box-Muller's pairs widen -- integer bit lanes in a group, stores after arms, a strip-mined gather",
          "[vec][loopvec]") {
    // bmf and the halfpairs: an f64 loop's float pair store (halfF32), in the split's order
    // (halfpair, its doubles a group too) and in element order (halfpair2, unit-stride doubles).
    checkLoopVecNotes(kVecBoxMullerSrc, {"ipairs@", "bm@", "chunked@", "bmf@", "halfpair@", "halfpair2@"}, {},
                      {{"chunked@", "a strip-mined trip of at most 256"}});
    // The float pair store at the target's width: at 512 bits eight lanes, the pairs one zmm
    // (two ymm unpacks, a block shuffle), not AVX2's four.
    if (!vecVerdictsApply()) return;
    std::optional<int64_t> r;
    const std::vector<LoopVecReport> reports = tracedVecRun(kVecBoxMullerSrc, r);
    for (const char* f : {"bmf@", "halfpair@", "halfpair2@"})
        for (const LoopVecReport& rep : reportsOf(reports, f)) {
            INFO(describe(rep));
            CHECK(rep.vf == targetLanes(8));
        }
}

// rng's lane fills: xoshiro256** stepped over eight lane states in a local struct. rot64 / rot32:
// a rotate by an immediate at i64 and i32 (the two shifts' OR). lanedraw: the lanes forked by an indexed
// loop that does not flatten (eight serial draws), so the step loop over them is widened rather
// than left to a full unroll whose SRA could not promote them. lanelog: an indexed store into such
// a struct does not keep log's double-double temporaries in memory (the store's span is its whole
// object, apart from every other local). Against one-element oracles and next() on the lanes.
static const char* kVecLaneDrawSrc = R"(
    import math;
    import rng;
    #noinline function rot64(const u64* a, u64* b, i64 n) -> void {
        for 0..n : k { b[k] = ((a[k] << u64(13)) | (a[k] >> u64(51))) ^ ((a[k] >> u64(7)) | (a[k] << u64(57))); }
    }
    #noinline function rot32(const u32* c, u32* d, i64 n) -> void {
        for 0..n : k { d[k] = (c[k] << u32(5)) | (c[k] >> u32(27)); }
    }
    #noinline function rot_one(u64 a) -> u64 { return ((a << u64(13)) | (a >> u64(51))) ^ ((a >> u64(7)) | (a << u64(57))); }
    #noinline function rot32_one(u32 c) -> u32 { return (c << u32(5)) | (c >> u32(27)); }
    #noinline function lanedraw(Rng* r, u64* raw, i64 n) -> void {
        RngLanes L;
        r.lanes_fork(&L);
        lanes_draw(&L, raw, n);
    }
    #noinline function lanelog(Rng* r, const double* x, double* y, i64 n) -> void {
        RngLanes L;
        r.lanes_fork(&L);
        for 0..n : k { y[k] = log(x[k]); }
        y[n] = double(L.s2[3] >> u64(11));
    }
    #noinline function log_one(double v) -> double { return log(v); }
    function main() -> int {
        int bad = 0;
        u64<200> a;
        u64<200> b;
        u32<200> c;
        u32<200> d;
        u64 s = 0x9E3779B97F4A7C15;
        for 0..200 : k { s = s * u64(6364136223846793005) + u64(1442695040888963407); a[k] = s; c[k] = u32(s >> u64(17)); }
        for 0..131 : n {
            rot64(&a[0], &b[0], i64(n));
            rot32(&c[0], &d[0], i64(n));
            for 0..n : k { if (b[k] != rot_one(a[k]) || d[k] != rot32_one(c[k])) { bad |= 1; } }
        }
        u64<136> raw;
        Rng<8> lane;
        for (i64 n = 0; n <= 136; n += 8) {
            Rng r;
            r.seed(u64(12345 + n));
            Rng q = r;
            lanedraw(&r, &raw[0], n);
            RngLanes M;
            q.lanes_fork(&M);
            for 0..8 : j { lane[j].s0 = M.s0[j]; lane[j].s1 = M.s1[j]; lane[j].s2 = M.s2[j]; lane[j].s3 = M.s3[j]; }
            for 0..n : k { if (raw[k] != lane[k % 8].next()) { bad |= 2; } }
        }
        double<200> x;
        double<201> y;
        for 0..200 : k { x[k] = double(k) * 0.37 + 0.01; }
        for (i64 n = 0; n <= 200; n += 23) {
            Rng r;
            r.seed(u64(7));
            lanelog(&r, &x[0], &y[0], n);
            for 0..n : k { if (bit_cast<u64>(y[k]) != bit_cast<u64>(log_one(x[k]))) { bad |= 4; } }
        }
        return bad;
    }
)";

TEST_CASE("LoopVec: rng's lane fills widen -- rotates, a lane step over a struct local, log beside an indexed store",
          "[vec][loopvec]") {
    checkLoopVecNotes(kVecLaneDrawSrc, {"rot64@", "rot32@", "lanedraw@", "lanelog@"}, {}, {});
}

// LSR in a loop nest: a region's exits lead round the outer loop back to it, so a rewrite that
// drops a value's last read (the vector transform's, of `y`'s base, in rng's chunked uniform fill)
// can shrink liveness outside the region too. Kept liveness refreshed for the region alone leaves
// the next loop's pressure query reading `y` as still live, which the verifier's kept-liveness
// oracle checks.
// Every finding of the open phorm_verify scope but `counted`'s, one line each, newline-joined. A
// test scoped to one invariant also requires this empty: any other finding in its compile would
// otherwise pass silently and still mark the process as having findings, failing unrelated tests
// later in it (a colour-retry in main, seen 2026-12-14, failed two module tests).
static std::string otherVerifyFindings(const char* counted) {
    std::string out;
    for (const auto& v : phorm_verify::results())
        if (v.invariant != counted) out += v.invariant + " in " + v.function + ": " + v.detail + "\n";
    return out;
}

// rng recompiled here, under the verifier, so its fills are what it checks: forced, with no
// recompile-since stamp (a gate leg runs under one, and a pmod newer than it would be reused).
TEST_CASE("LSR: a rewrite in a loop nest that drops a value's last read refreshes liveness past the region",
          "[vec][loopvec]") {
    const FlagOverride force("force-recompile", "1");
    const FlagOverride noStamp("recompile-since", "");
    phorm_verify::begin();
    Runtime rt;
    auto r = rt.run(R"(
        import rng;
        function main() -> int {
            Rng g;
            g.seed(u64(5));
            double<1000> y;
            float<1000> f;
            g.fill_uniform(1000, &y[0]);
            g.fill_uniform(1000, &f[0]);
            int bad = 0;
            for 0..1000 : k { if (!(y[k] >= 0.0 && y[k] < 1.0 && f[k] >= 0.0f && f[k] < 1.0f)) { bad += 1; } }
            return bad;
        }
    )", g_testOptLevel);
    std::vector<std::string> stale;
    for (const auto& v : phorm_verify::results())
        if (v.invariant == "kept-liveness-mismatch") stale.push_back(v.function + " " + v.detail);
    const std::string others = otherVerifyFindings("kept-liveness-mismatch");
    phorm_verify::end();
    REQUIRE(r.has_value());
    CHECK(*r == 0);
    INFO((stale.empty() ? std::string() : stale.front()));
    CHECK(stale.empty());
    INFO(others);
    CHECK(others.empty());
}

// `double(i)` and `float(i)` of i64 lanes, which AVX2 has no packed instruction for: compiler-rt's
// __floatundidf in the lanes (a dword each into the mantissas of 2^52 and 2^84, the one rounding
// the final add's), a signed lane's sign bit flipped first (sd), the low step alone under 2^52
// (small), and a float the double narrowed under 2^53 (uf, rng's f32 uniform: an f64 loop whose
// floats are half-width), else a lane at a time (sf: narrowing would round twice). Against
// one-element oracles over the full i64 range, the extremes and 2^53 + 1; at -O2 each one's path.
static const char* kVecI64ConvertSrc = R"(
    import math;
    import memory;
    #noinline function uf(const u64* a, float* y, i64 n, float w, float lo) -> void {
        for 0..n : k { y[k] = fma(float(a[k] >> u64(40)) * 5.9604644775390625e-08f, w, lo); }
    }
    #noinline function ud(const u64* a, double* y, i64 n) -> void {
        for 0..n : k { y[k] = double(a[k] >> u64(11)) * 1.1102230246251565e-16; }
    }
    #noinline function ud1(const u64* a, double* y, i64 n) -> void {
        for 0..n : k { y[k] = double((a[k] >> u64(11)) + u64(1)); }
    }
    #noinline function sd(const i64* a, double* y, i64 n) -> void {
        for 0..n : k { y[k] = double(a[k]); }
    }
    #noinline function sf(const i64* a, float* y, i64 n) -> void {
        for 0..n : k { y[k] = float(a[k]); }
    }
    #noinline function small(const u64* a, double* y, i64 n) -> void {
        for 0..n : k { y[k] = double(a[k] >> u64(13)); }
    }
    #noinline function o_uf(u64 a, float w, float lo) -> float { return fma(float(a >> u64(40)) * 5.9604644775390625e-08f, w, lo); }
    #noinline function o_ud(u64 a) -> double { return double(a >> u64(11)) * 1.1102230246251565e-16; }
    #noinline function o_ud1(u64 a) -> double { return double((a >> u64(11)) + u64(1)); }
    #noinline function o_sd(i64 a) -> double { return double(a); }
    #noinline function o_sf(i64 a) -> float { return float(a); }
    #noinline function o_small(u64 a) -> double { return double(a >> u64(13)); }
    function main() -> int {
        const i64 N = 1031;
        u64* a = alloc(size_t(N) * 8);
        i64* s = alloc(size_t(N) * 8);
        double* y = alloc(size_t(N) * 8);
        float* f = alloc(size_t(N) * 4);
        u64 g = 0x9E3779B97F4A7C15;
        for 0..N : k {
            g = g * u64(6364136223846793005) + u64(1442695040888963407);
            a[k] = g;
            s[k] = k % 3 == 0 ? i64(g) : i64(g) >> i64(g >> u64(58));
        }
        s[0] = 0; s[1] = -1; s[2] = i64(1) << 62; s[3] = -(i64(1) << 62); s[4] = i64(0x7FFFFFFFFFFFFFFF);
        s[5] = i64(0x8000000000000000); s[6] = (i64(1) << 53) + 1; s[7] = (i64(1) << 54) + 3;
        s[8] = -((i64(1) << 53) + 1); s[9] = (i64(1) << 24) + 1;
        a[0] = u64(0); a[1] = u64(0xFFFFFFFFFFFFFFFF);
        int bad = 0;
        for (i64 n = 0; n <= N; n += 103) {
            uf(a, f, n, 1.5f, -0.25f);
            for 0..n : k { if (bit_cast<u32>(f[k]) != bit_cast<u32>(o_uf(a[k], 1.5f, -0.25f))) { bad |= 1; } }
            ud(a, y, n);
            for 0..n : k { if (bit_cast<u64>(y[k]) != bit_cast<u64>(o_ud(a[k]))) { bad |= 2; } }
            ud1(a, y, n);
            for 0..n : k { if (bit_cast<u64>(y[k]) != bit_cast<u64>(o_ud1(a[k]))) { bad |= 4; } }
            sd(s, y, n);
            for 0..n : k { if (bit_cast<u64>(y[k]) != bit_cast<u64>(o_sd(s[k]))) { bad |= 8; } }
            sf(s, f, n);
            for 0..n : k { if (bit_cast<u32>(f[k]) != bit_cast<u32>(o_sf(s[k]))) { bad |= 16; } }
            small(a, y, n);
            for 0..n : k { if (bit_cast<u64>(y[k]) != bit_cast<u64>(o_small(a[k]))) { bad |= 32; } }
        }
        free(a); free(s); free(y); free(f);
        return bad;
    }
)";

// The body of the two cases below, at target level `level` (countOpAt: `vpxorq` at v4 too).
void vecI64ConvertAt(int level) {
    checkLoopVecNotes(kVecI64ConvertSrc, {"uf@", "ud@", "ud1@", "sd@", "sf@", "small@"}, {}, {});
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string all = asmOfZeroExit(kVecI64ConvertSrc);
    const std::string uf = functionAsm(all, "uf@"), ud = functionAsm(all, "ud@"), sd = functionAsm(all, "sd@");
    const std::string small = functionAsm(all, "small@");
    INFO(uf);
    INFO(ud);
    INFO(sd);
    INFO(small);
    CHECK(countOf(uf, "vcvtpd2ps") >= 1);   // the double, exact under 2^53, narrowed
    CHECK(countOf(ud, "vaddpd") >= 1);      // the two-dword sum
    const std::string vex = std::string("vpxor ") + targetVecReg(), evex = std::string("vpxorq ") + targetVecReg();
    CHECK(countOpAt(level, ud, vex.c_str(), evex.c_str()) == 0);   // non-negative: no sign flip
    CHECK(countOpAt(level, sd, vex.c_str(), evex.c_str()) >= 1);   // signed: the sign bit flipped first
    CHECK(countOf(sd, "vaddpd") >= 1);
    CHECK(countOf(small, "vsubpd") >= 1);   // under 2^52: the low step alone
    CHECK(countOf(small, "vaddpd") == 0);
}

TEST_CASE("LoopVec: i64 lanes convert to double and float packed -- unsigned, signed, under 2^52, narrowed",
          "[vec][loopvec]") {
    if (runsAtLevel(3)) vecI64ConvertAt(3);
}

TEST_CASE("LoopVec: i64 lanes convert to double and float packed -- unsigned, signed, under 2^52, narrowed (v4)",
          "[vec][loopvec][evex]") {
    if (runsAtLevel(4)) vecI64ConvertAt(4);
}

// `float(i)` of a value computed at 32 bits, by the 64-bit convert IRGen emits (an `int` loads
// as `movsxd`, a u32 zero-extends): in an f32 loop the i32 convert of dword lanes, eight a
// vector -- a sign extension (i4, i4s), or a u32 under 2^31 (u4s). The extending load is a
// dword lane. And rng's float normal shape, a chunk loop around float sin / cos of each lane:
// LICM leaves the trig reduction's struct field, written then read each iteration, to SRA,
// where its promotion's preload / phi / writeback web was the inner loop's live-out (nf).
// Against one-element oracles.
static const char* kVecDwordToF32Src = R"(
    import math;
    import memory;
    #noinline function i4(const i32* h, float* y, i64 n) -> void { for 0..n : k { y[k] = float(h[k]); } }
    #noinline function i4s(const i32* h, float* y, i64 n) -> void { for 0..n : k { y[k] = float(h[k] >> 8); } }
    #noinline function u4s(const u32* h, float* y, i64 n) -> void { for 0..n : k { y[k] = float(h[k] >> u32(8)); } }
    #noinline function nf(const u32* src, float* y, i64 n) -> void {
        u32<257> h;
        for (i64 base = 0; base < n; base += 256) {
            const i64 m = n - base < 256 ? n - base : 256;
            for 0..m + 1 : k { h[k] = src[base + k]; }
            for 0..m / 2 : p {
                const float rho = sqrt(-2.0f * log((float(h[2 * p] >> u32(1)) + 0.5f) * 4.656612873077393e-10f));
                const float t = 6.2831855f * (float(h[2 * p + 1] >> u32(8)) * 5.9604644775390625e-08f);
                y[base + 2 * p] = rho * cos(t);
                y[base + 2 * p + 1] = rho * sin(t);
            }
            if (m % 2 == 1) {
                const float rho = sqrt(-2.0f * log((float(h[m - 1] >> u32(1)) + 0.5f) * 4.656612873077393e-10f));
                y[base + m - 1] = rho * cos(6.2831855f * (float(h[m] >> u32(8)) * 5.9604644775390625e-08f));
            }
        }
    }
    #noinline function o_i4(i32 h) -> float { return float(h); }
    #noinline function o_i4s(i32 h) -> float { return float(h >> 8); }
    #noinline function o_u4s(u32 h) -> float { return float(h >> u32(8)); }
    #noinline function o_rho(u32 h) -> float { return sqrt(-2.0f * log((float(h >> u32(1)) + 0.5f) * 4.656612873077393e-10f)); }
    #noinline function o_t(u32 h) -> float { return 6.2831855f * (float(h >> u32(8)) * 5.9604644775390625e-08f); }
    function main() -> int {
        const i64 N = 1030;
        u32<1031> u;   // nf reads one past a chunk's end (its odd tail's partner)
        i32<1030> s;
        float<1030> y;
        u64 g = 0x9E3779B97F4A7C15;
        for 0..N : k {
            g = g * u64(6364136223846793005) + u64(1442695040888963407);
            u[k] = u32(g >> u64(32));
            s[k] = i32(u32(g >> u64(16)));
        }
        u[0] = u32(0); u[1] = u32(0xFFFFFFFF); s[0] = i32(0x80000000); s[1] = i32(0x7FFFFFFF); s[2] = -1;
        int bad = 0;
        for (i64 n = 0; n <= N; n += 103) {
            i4(&s[0], &y[0], n);
            for 0..n : k { if (bit_cast<u32>(y[k]) != bit_cast<u32>(o_i4(s[k]))) { bad |= 1; } }
            i4s(&s[0], &y[0], n);
            for 0..n : k { if (bit_cast<u32>(y[k]) != bit_cast<u32>(o_i4s(s[k]))) { bad |= 2; } }
            u4s(&u[0], &y[0], n);
            for 0..n : k { if (bit_cast<u32>(y[k]) != bit_cast<u32>(o_u4s(u[k]))) { bad |= 4; } }
            nf(&u[0], &y[0], n);
            for (i64 base = 0; base < n; base += 256) {
                const i64 m = n - base < 256 ? n - base : 256;
                for 0..m / 2 : p {
                    const u32 a = u[base + 2 * p];
                    const u32 b = u[base + 2 * p + 1];
                    if (bit_cast<u32>(y[base + 2 * p]) != bit_cast<u32>(o_rho(a) * cos(o_t(b)))) { bad |= 8; }
                    if (bit_cast<u32>(y[base + 2 * p + 1]) != bit_cast<u32>(o_rho(a) * sin(o_t(b)))) { bad |= 8; }
                }
                if (m % 2 == 1 &&
                    bit_cast<u32>(y[base + m - 1]) != bit_cast<u32>(o_rho(u[base + m - 1]) * cos(o_t(u[base + m])))) { bad |= 8; }
            }
        }
        return bad;
    }
)";

TEST_CASE("LoopVec: float(i) of a 32-bit value widens eight a vector; LICM leaves an uncarried local to SRA",
          "[vec][loopvec]") {
    checkLoopVecNotes(kVecDwordToF32Src, {"i4@", "i4s@", "u4s@", "nf@"}, {}, {});
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string all = asmOfZeroExit(kVecDwordToF32Src);
    for (const char* fn : {"i4@", "i4s@", "u4s@"}) {
        const std::string a = functionAsm(all, fn);
        INFO(fn << "\n" << a);
        const std::string cvt = std::string("vcvtdq2ps ") + targetVecReg();   // floats from as many dwords
        CHECK(countOf(a, cvt.c_str()) >= 1);
    }
}

TEST_CASE("LoopVec: f64 pairs at stride 2 load and store as interleave groups", "[vec][loopvec]") {
    // oddfirst reads lane 1 first: the split is made there, lane 0's address one element back.
    checkLoopVecVerdicts(kVecInterleaveSrc, {"cmul@", "pairsum@", "swap2@", "oddfirst@"}, {});
}

// At 512 bits a pair is split and merged by two-table permutes (VPERMT2PD / VPERMI2PD, by the
// register the allocator gave), its lanes in element order: no unpack, no VPERMPD in the loop.
// Their indexes are qword ramps, whose upper half is built apart (VPERMPD by an immediate stays
// in each 256-bit half: the first try's ramp read lanes 4..7 as 0, half of pairsum's values).
TEST_CASE("LoopVec: f64 pairs at 512 bits split and merge by two-table permutes", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecInterleaveSrc);
    for (const char* fn : { "cmul@", "swap2@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        REQUIRE(!loop.empty());
        CHECK(countOf(loop, "  vpermt2pd zmm") + countOf(loop, "  vpermi2pd zmm") >= 4);   // two splits, two merges
        // Of the zmm loop: the remainder's pairs are SLP's, an xmm each, unpacked and shuffled.
        CHECK(countOf(loop, "  vunpcklpd zmm") + countOf(loop, "  vunpckhpd zmm") == 0);
        CHECK(countOf(loop, "  vpermpd zmm") == 0);
    }
}

// 4-byte pairs (f32 and i32 at stride 2): VSHUFPS 0x88 / 0xDD splits a load group, VUNPCKL/HPS
// rebuilds a store group. Every stream a group (the split's order kept), and a pair summed into
// a unit-stride stream (the split put in element order by VPERMPD), and an in-place swap.
// Trips 0..149.
static const char* kVecInterleave4Src = R"(
    import std;
    #noinline function f32pairs(float* a, float* o, int n, float s, float t) -> void {
        for 0..n : i { o[2 * i] = a[2 * i] * s; o[2 * i + 1] = a[2 * i + 1] * t; }
    }
    #noinline function f32pairsum(float* a, float* y, int n) -> void {
        for 0..n : i { y[i] = a[2 * i] - a[2 * i + 1] - a[2 * i + 1]; }
    }
    #noinline function i32pairs(int* a, int* o, int n) -> void {
        for 0..n : i { o[2 * i] = a[2 * i] + 1; o[2 * i + 1] = a[2 * i + 1] * 3; }
    }
    #noinline function i32pairsum(int* a, int* y, int n) -> void {
        for 0..n : i { y[i] = a[2 * i] * 5 - a[2 * i + 1]; }
    }
    #noinline function i32swap(int* a, int n) -> void {
        for 0..n : i {
            int x = a[2 * i];
            int z = a[2 * i + 1];
            a[2 * i] = z;
            a[2 * i + 1] = x;
        }
    }
    function main() -> int {
        float* fa = alloc(4 * 320); float* fo = alloc(4 * 320); float* fy = alloc(4 * 160);
        int* ia = alloc(4 * 320); int* io = alloc(4 * 320); int* iy = alloc(4 * 160);
        int bad = 0;
        float two = 2.0;
        float three = 3.0;
        float none = -1.0;
        for 0..150 : len {
            int n = int(len);
            for 0..320 : k { fa[k] = float(int(k) - 40); fo[k] = none; ia[k] = int(k) * 7 - 100; io[k] = -1; }
            for 0..160 : k { fy[k] = none; iy[k] = -1; }
            f32pairs(fa, fo, n, two, three);
            f32pairsum(fa, fy, n);
            i32pairs(ia, io, n);
            i32pairsum(ia, iy, n);
            for 0..320 : k {
                float wf = none;
                int wi = -1;
                if (k < 2 * n) {
                    wf = k % 2 == 0 ? fa[k] * two : fa[k] * three;
                    wi = k % 2 == 0 ? ia[k] + 1 : ia[k] * 3;
                }
                if (fo[k] != wf || io[k] != wi) { bad += 1; }
            }
            for 0..160 : k {
                float wf = k < n ? fa[2 * k] - fa[2 * k + 1] - fa[2 * k + 1] : none;
                int wi = k < n ? ia[2 * k] * 5 - ia[2 * k + 1] : -1;
                if (fy[k] != wf || iy[k] != wi) { bad += 1; }
            }
            i32swap(ia, n);
            for 0..320 : k {
                int src = k < 2 * n ? (k % 2 == 0 ? int(k) + 1 : int(k) - 1) : int(k);
                if (ia[k] != src * 7 - 100) { bad += 1; }
            }
        }
        free(fa); free(fo); free(fy); free(ia); free(io); free(iy);
        return bad;
    }
)";

TEST_CASE("LoopVec: f32 and i32 pairs at stride 2 load and store as interleave groups", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecInterleave4Src, {"f32pairs@", "f32pairsum@", "i32pairs@", "i32pairsum@", "i32swap@"},
                         {});
}

// Groups of three: qwords (VF 4) permuted and blended into the members, dwords (VF 8) blended
// then VPERMD, a store group the reverse. A map of every member (f64, f32), one that reads lane 2
// first and rotates the members on store (i64, i32), a triple folded into a unit-stride stream
// (its lanes must come out in element order: f64, and rgb's i32), and a pair beside a triple
// (the pair is then put in element order too). Trips 0..149.
static const char* kVecInterleave3Src = R"(
    import std;
    #noinline function scale3(double* a, double* o, int n) -> void {
        for 0..n : i {
            o[3 * i] = a[3 * i] * 2.0;
            o[3 * i + 1] = a[3 * i + 1] * 3.0;
            o[3 * i + 2] = a[3 * i + 2] - 4.0;
        }
    }
    #noinline function rot3(i64* a, i64* o, int n) -> void {
        for 0..n : i {
            i64 z = a[3 * i + 2];
            i64 y = a[3 * i + 1];
            i64 x = a[3 * i];
            o[3 * i] = y + 1;
            o[3 * i + 1] = z * 3;
            o[3 * i + 2] = x - y;
        }
    }
    #noinline function fold3(double* a, double* y, int n) -> void {
        for 0..n : i { y[i] = a[3 * i] * 0.5 - a[3 * i + 1] + a[3 * i + 2] * 4.0; }
    }
    #noinline function mix32(double* a, double* b, double* o, int n) -> void {
        for 0..n : i { o[2 * i] = a[3 * i] + b[2 * i + 1]; o[2 * i + 1] = a[3 * i + 1] * a[3 * i + 2] - b[2 * i]; }
    }
    #noinline function scale3f(float* a, float* o, int n) -> void {
        for 0..n : i {
            o[3 * i] = a[3 * i] * 2.0;
            o[3 * i + 1] = a[3 * i + 1] + 1.5;
            o[3 * i + 2] = a[3 * i + 2] * -3.0;
        }
    }
    #noinline function rot3i(int* a, int* o, int n) -> void {
        for 0..n : i {
            int z = a[3 * i + 2];
            int y = a[3 * i + 1];
            int x = a[3 * i];
            o[3 * i] = y - 5;
            o[3 * i + 1] = z * 7;
            o[3 * i + 2] = x ^ y;
        }
    }
    #noinline function rgb(int* a, int* y, int n) -> void {
        for 0..n : i { y[i] = a[3 * i] * 3 + a[3 * i + 1] * 6 + a[3 * i + 2]; }
    }
    function main() -> int {
        double* a = alloc(8 * 480); double* o = alloc(8 * 480); double* y = alloc(8 * 160); double* b = alloc(8 * 320);
        i64* ia = alloc(8 * 480); i64* io = alloc(8 * 480);
        float* fa = alloc(4 * 480); float* fo = alloc(4 * 480);
        int* ja = alloc(4 * 480); int* jo = alloc(4 * 480); int* jy = alloc(4 * 160);
        int bad = 0;
        for 0..150 : len {
            int n = int(len);
            for 0..480 : k { a[k] = double(int(k) - 70) * 0.25; o[k] = -1.0; ia[k] = i64(k) * 37 - 900; io[k] = i64(-1); }
            for 0..160 : k { y[k] = -1.0; }
            for 0..320 : k { b[k] = double(int(k) % 11) - 3.0; }
            scale3(a, o, n);
            for 0..480 : k {
                double w = -1.0;
                if (k < 3 * n) { w = k % 3 == 0 ? a[k] * 2.0 : k % 3 == 1 ? a[k] * 3.0 : a[k] - 4.0; }
                if (o[k] != w) { bad += 1; }
            }
            rot3(ia, io, n);
            for 0..480 : k {
                i64 w = i64(-1);
                if (k < 3 * n) {
                    const int e = int(k) - int(k) % 3;
                    w = k % 3 == 0 ? ia[e + 1] + 1 : k % 3 == 1 ? ia[e + 2] * 3 : ia[e] - ia[e + 1];
                }
                if (io[k] != w) { bad += 1; }
            }
            fold3(a, y, n);
            for 0..160 : k {
                double w = k < n ? a[3 * k] * 0.5 - a[3 * k + 1] + a[3 * k + 2] * 4.0 : -1.0;
                if (y[k] != w) { bad += 1; }
            }
            for 0..480 : k { o[k] = -1.0; }
            mix32(a, b, o, n);
            for 0..320 : k {
                double w = -1.0;
                if (k < 2 * n) {
                    const int i = int(k) / 2;
                    w = k % 2 == 0 ? a[3 * i] + b[2 * i + 1] : a[3 * i + 1] * a[3 * i + 2] - b[2 * i];
                }
                if (o[k] != w) { bad += 1; }
            }
            // The dword groups (VF 8): blends, then VPERMD.
            for 0..480 : k { fa[k] = float(int(k) % 29) * 0.5 - 6.0; fo[k] = -1.0; ja[k] = int(k) * 41 - 7000; jo[k] = -1; }
            for 0..160 : k { jy[k] = -1; }
            scale3f(fa, fo, n);
            rot3i(ja, jo, n);
            rgb(ja, jy, n);
            for 0..480 : k {
                float wf = -1.0;
                int wi = -1;
                if (k < 3 * n) {
                    const int e = int(k) - int(k) % 3;
                    wf = k % 3 == 0 ? fa[k] * 2.0 : k % 3 == 1 ? fa[k] + 1.5 : fa[k] * -3.0;
                    wi = k % 3 == 0 ? ja[e + 1] - 5 : k % 3 == 1 ? ja[e + 2] * 7 : ja[e] ^ ja[e + 1];
                }
                if (fo[k] != wf || jo[k] != wi) { bad += 1; }
            }
            for 0..160 : k {
                int w = k < n ? ja[3 * k] * 3 + ja[3 * k + 1] * 6 + ja[3 * k + 2] : -1;
                if (jy[k] != w) { bad += 1; }
            }
        }
        free(a); free(o); free(y); free(b); free(ia); free(io); free(fa); free(fo); free(ja); free(jo); free(jy);
        return bad;
    }
)";

// Flat maps: every stream a whole interleave group, each member's result from that member
// alone, computed in place -- one class (members differing only in a constant or an
// invariant), several (blended into the store), i32 / i64 / f32 / f64, two load groups of four,
// a load group with a gap a store group writes whole, and a call whose output overlaps its
// input by one struct (the overlap check's scalar loop: o[3j + k] = a0[k] + j c_k). Every n to
// 99 and every 4-byte phase of the base.
static const char* kVecFlatMapSrc = R"(
    import memory;
    #noinline function scale3f(float* a, float* o, int n) -> void {
        for 0..n : i {
            o[3 * i] = a[3 * i] * 2.0;
            o[3 * i + 1] = a[3 * i + 1] + 1.5;
            o[3 * i + 2] = a[3 * i + 2] * -3.0;
        }
    }
    #noinline function mix3f(float* a, float* o, int n) -> void {
        for 0..n : i {
            o[3 * i] = a[3 * i] * 2.0;
            o[3 * i + 1] = a[3 * i + 1] + 1.5;
            o[3 * i + 2] = a[3 * i + 2] - 3.0;
        }
    }
    #noinline function add3i(int* a, int* o, int n) -> void {
        for 0..n : i {
            o[3 * i] = a[3 * i] + 1;
            o[3 * i + 1] = a[3 * i + 1] + 20;
            o[3 * i + 2] = a[3 * i + 2] + 300;
        }
    }
    #noinline function pairs64(i64* a, i64* o, int n) -> void {
        for 0..n : i { o[2 * i] = a[2 * i] + 1; o[2 * i + 1] = a[2 * i + 1] - 7; }
    }
    #noinline function pairsd(double* a, double* o, int n) -> void {
        for 0..n : i { o[2 * i] = a[2 * i] * 2.0; o[2 * i + 1] = a[2 * i + 1] + 1.0; }
    }
    #noinline function scale2(int* a, int* o, int s, int t, int n) -> void {
        for 0..n : i { o[2 * i] = a[2 * i] * s; o[2 * i + 1] = a[2 * i + 1] * t; }
    }
    #noinline function add4(int* a, int* b, int* c, int n) -> void {
        for 0..n : i {
            c[4 * i] = a[4 * i] + b[4 * i];
            c[4 * i + 1] = a[4 * i + 1] + b[4 * i + 1];
            c[4 * i + 2] = a[4 * i + 2] + b[4 * i + 2];
            c[4 * i + 3] = a[4 * i + 3] + b[4 * i + 3];
        }
    }
    #noinline function inplace4(int* a, int n) -> void {
        for 0..n : i {
            a[4 * i] = a[4 * i] * 3;
            a[4 * i + 1] = a[4 * i + 1] ^ 5;
            a[4 * i + 2] = 9;
            a[4 * i + 3] = a[4 * i + 3] * 3;
        }
    }
    // Each q element read twice: the second load is the first's vector.
    #noinline function mulq4(int* p, int* q, int n) -> void {
        for 0..n : i {
            p[4 * i] = (p[4 * i] + q[4 * i]) * q[4 * i];
            p[4 * i + 1] = (p[4 * i + 1] + q[4 * i + 1]) * q[4 * i + 1];
            p[4 * i + 2] = (p[4 * i + 2] + q[4 * i + 2]) * q[4 * i + 2];
            p[4 * i + 3] = (p[4 * i + 3] + q[4 * i + 3]) * q[4 * i + 3];
        }
    }
    // A second load after a store to its element reads the stored value.
    #noinline function reload2(int* a, int* o, int n) -> void {
        for 0..n : i {
            a[2 * i] = a[2 * i] + 1;
            a[2 * i + 1] = a[2 * i + 1] + 2;
            o[2 * i] = a[2 * i] * 3;
            o[2 * i + 1] = a[2 * i + 1] * 3;
        }
    }
    function main() -> int {
        u8* rawF = alloc(4 * 3 * 104 + 64); u8* rawFo = alloc(4 * 3 * 104 + 64);
        u8* rawI = alloc(4 * 4 * 104 + 64); u8* rawIo = alloc(4 * 4 * 104 + 64); u8* rawIb = alloc(4 * 4 * 104 + 64);
        u8* rawL = alloc(8 * 2 * 104 + 64); u8* rawLo = alloc(8 * 2 * 104 + 64);
        int bad = 0;
        for 0..8 : sh {
            float* fa = float*(rawF +@ 4 * sh); float* fo = float*(rawFo +@ 4 * sh);
            int* ia = int*(rawI +@ 4 * sh); int* io = int*(rawIo +@ 4 * sh); int* ib = int*(rawIb +@ 4 * sh);
            i64* la = i64*(rawL +@ 8 * (sh & 1)); i64* lo = i64*(rawLo +@ 8 * (sh & 1));
            double* da = double*(rawL +@ 8 * (sh & 1)); double* dd = double*(rawLo +@ 8 * (sh & 1));
            for 0..100 : n {
                for 0..3 * 104 : k { fa[k] = float(int(k) % 29) - 7.0; fo[k] = -1.0; }
                scale3f(fa, fo, int(n));
                for 0..104 : i {
                    bool in = i < n;
                    if (fo[3 * i] != (in ? fa[3 * i] * 2.0 : -1.0) || fo[3 * i + 1] != (in ? fa[3 * i + 1] + 1.5 : -1.0) ||
                        fo[3 * i + 2] != (in ? fa[3 * i + 2] * -3.0 : -1.0)) { bad += 1; }
                }
                for 0..3 * 104 : k { fo[k] = -1.0; }
                mix3f(fa, fo, int(n));
                for 0..104 : i {
                    bool in = i < n;
                    if (fo[3 * i] != (in ? fa[3 * i] * 2.0 : -1.0) || fo[3 * i + 1] != (in ? fa[3 * i + 1] + 1.5 : -1.0) ||
                        fo[3 * i + 2] != (in ? fa[3 * i + 2] - 3.0 : -1.0)) { bad += 1; }
                }
                for 0..4 * 104 : k { ia[k] = int(k) * 7 - 50; ib[k] = 1000 - int(k) * 3; io[k] = -1; }
                add3i(ia, io, int(n));
                for 0..104 : i {
                    bool in = i < n;
                    if (io[3 * i] != (in ? ia[3 * i] + 1 : -1) || io[3 * i + 1] != (in ? ia[3 * i + 1] + 20 : -1) ||
                        io[3 * i + 2] != (in ? ia[3 * i + 2] + 300 : -1)) { bad += 1; }
                }
                for 0..4 * 104 : k { io[k] = -1; }
                scale2(ia, io, -3, 11, int(n));
                for 0..104 : i {
                    bool in = i < n;
                    if (io[2 * i] != (in ? ia[2 * i] * -3 : -1) || io[2 * i + 1] != (in ? ia[2 * i + 1] * 11 : -1)) { bad += 1; }
                }
                for 0..4 * 104 : k { io[k] = -1; }
                add4(ia, ib, io, int(n));
                for 0..4 * 104 : k {
                    if (io[k] != (int(k) < 4 * int(n) ? ia[k] + ib[k] : -1)) { bad += 1; }
                }
                for 0..2 * 104 : k { la[k] = i64(k) * 1000000007; lo[k] = i64(-1); }
                pairs64(la, lo, int(n));
                for 0..104 : i {
                    bool in = i < n;
                    if (lo[2 * i] != (in ? la[2 * i] + 1 : i64(-1)) || lo[2 * i + 1] != (in ? la[2 * i + 1] - 7 : i64(-1))) { bad += 1; }
                }
                for 0..2 * 104 : k { da[k] = double(int(k) % 13) - 2.5; dd[k] = -1.0; }
                pairsd(da, dd, int(n));
                for 0..104 : i {
                    bool in = i < n;
                    if (dd[2 * i] != (in ? da[2 * i] * 2.0 : -1.0) || dd[2 * i + 1] != (in ? da[2 * i + 1] + 1.0 : -1.0)) { bad += 1; }
                }
                for 0..4 * 104 : k { ia[k] = int(k) * 7 - 50; }
                inplace4(ia, int(n));
                for 0..4 * 104 : k {
                    int v = int(k) * 7 - 50;
                    int m = int(k) % 4;
                    int e = int(k) >= 4 * int(n) ? v : m == 0 || m == 3 ? v * 3 : m == 1 ? (v ^ 5) : 9;
                    if (ia[k] != e) { bad += 1; }
                }
                for 0..4 * 104 : k { ia[k] = int(k) * 7 - 50; ib[k] = 1000 - int(k) * 3; }
                mulq4(ia, ib, int(n));
                for 0..4 * 104 : k {
                    int v = int(k) * 7 - 50;
                    int w = 1000 - int(k) * 3;
                    if (ia[k] != (int(k) < 4 * int(n) ? (v + w) * w : v)) { bad += 1; }
                }
                for 0..4 * 104 : k { ia[k] = int(k) * 7 - 50; io[k] = -1; }
                reload2(ia, io, int(n));
                for 0..2 * 104 : k {
                    int v = int(k) * 7 - 50 + (int(k) < 2 * int(n) ? 1 + int(k) % 2 : 0);
                    if (ia[k] != v || io[k] != (int(k) < 2 * int(n) ? v * 3 : -1)) { bad += 1; }
                }
                // Output one struct past the input: a recurrence, which only the scalar loop keeps.
                for 0..4 * 104 : k { ia[k] = int(k) * 7 - 50; }
                add3i(ia, ia +@ 3, int(n));
                for 0..(int(n) + 1) : j {
                    if (ia[3 * j] != -50 + j || ia[3 * j + 1] != -43 + 20 * j || ia[3 * j + 2] != -36 + 300 * j) { bad += 1; }
                }
            }
        }
        free(rawF); free(rawFo); free(rawI); free(rawIo); free(rawIb); free(rawL); free(rawLo);
        return bad;
    }
)";

TEST_CASE("LoopVec: flat maps compute whole interleave groups in place", "[vec][loopvec]") {
    checkLoopVecNotes(kVecFlatMapSrc, {"scale3f@", "mix3f@", "add3i@", "pairs64@", "pairsd@", "scale2@", "add4@", "inplace4@",
                                       "mulq4@"},
                      {},
                      {{"scale3f@", "a flat map over groups of 3"}, {"mix3f@", "3 member class(es)"},
                       {"add3i@", "1 member class(es)"}, {"pairs64@", "a flat map over groups of 2"},
                       {"pairsd@", "a flat map over groups of 2"}, {"scale2@", "1 member class(es)"},
                       {"add4@", "a flat map over groups of 4"}, {"inplace4@", "a flat map over groups of 4"},
                       {"mulq4@", "a flat map over groups of 4"}});
}

// At 512 bits a flat map's chunks are zmm vectors, and a lane pattern of invariants (mix3f's
// three member classes) a VPBLENDM on a constant k mask where 256 bits has VPBLENDD's immediate.
TEST_CASE("LoopVec: flat maps widen at 512 bits", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecFlatMapSrc);
    for (const char* fn : { "scale3f@", "mix3f@", "add3i@", "pairs64@", "pairsd@", "scale2@", "add4@", "inplace4@",
                            "mulq4@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        REQUIRE(!loop.empty());
        CHECK(countOf(loop, "zmm") > 0);
        CHECK(countOf(loop, "  vpblendd ") == 0);
    }
}

TEST_CASE("LoopVec: groups of three load and store as interleave groups", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecInterleave3Src, {"scale3@", "rot3@", "fold3@", "mix32@", "scale3f@", "rot3i@", "rgb@"},
                         {});
    // At 512 bits a group of three is three zmm, each split or merged by two VPERMT2s.
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecInterleave3Src);
    for (const char* fn : {"rot3@", "rot3i@", "fold3@", "rgb@"}) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        CHECK(countOf(loop, "vpermt2") >= 6);
        CHECK(countOf(loop, "ymm") == 0);
    }
}

// Find-first loops spelled `while (i < n && cond)`: the latch is inverted (`Jcc exit ; jmp
// header`) and both exits join one block, whose phi takes the header's edge (the scalar
// loop's, at the hit) and the latch's (the vector loop's too, at the bound). u8, i32 from a
// start offset, f64; every base phase 0..32, trip 0..99, hit anywhere or nowhere.
static const char* kVecInvLatchSrc = R"(
    import std;
    #noinline function skip_eq(u8* s, int n, int c) -> int {
        int i = 0;
        while (i < n && s[i] == c) { ++i; }
        return i;
    }
    #noinline function find_ne(int* a, int from, int n, int v) -> int {
        int i = from;
        while (i < n && a[i] != v) { ++i; }
        return i;
    }
    #noinline function below(double* x, int n, double lim) -> int {
        int i = 0;
        while (i < n && x[i] < lim) { ++i; }
        return i;
    }
    function main() -> int {
        u8* raw = alloc(600); u8* rawA = alloc(600); u8* rawX = alloc(1100);
        int bad = 0;
        // The arrays are filled once per shift; each case plants one element and restores it,
        // so every call sees what a full refill gave it (a refill per case was ~40 M stores the
        // interpreter legs ran).
        for 0..33 : sh {
            u8* s = raw +@ sh;
            int* a = int*(rawA +@ (sh & -4));
            double* x = double*(rawX +@ (sh & -8));
            for 0..120 : k { s[k] = u8(7); a[k] = int(k) * 3; x[k] = double(k) * 0.5; }
            for 0..100 : n {
                for 0..(n + 1) : h {
                    if (h < n) { s[h] = u8(9); }
                    if (skip_eq(s, int(n), 7) != int(h)) { bad += 1; }
                    if (h < n) { s[h] = u8(7); a[h] = 7777; x[h] = 1000.0; }
                    for 0..3 : from {
                        int e = int(from) >= int(n) ? int(from) : (int(h) >= int(from) ? int(h) : int(n));
                        if (int(h) >= int(n) && int(from) < int(n)) { e = int(n); }
                        if (find_ne(a, int(from), int(n), 7777) != e) { bad += 1; }
                    }
                    if (below(x, int(n), 900.0) != int(h)) { bad += 1; }
                    if (h < n) { a[h] = int(h) * 3; x[h] = double(h) * 0.5; }
                }
            }
        }
        free(raw); free(rawA); free(rawX);
        return bad;
    }
)";

TEST_CASE("LoopVec: `while (i < n && cond)` find loops widen through their inverted latch", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecInvLatchSrc, {"skip_eq@", "find_ne@", "below@"}, {});
}

// An i64 multiply of two 32-bit lanes extended the same way is `vpmuludq` / `vpmuldq` (the
// only i64 multiply AVX2 has): a u32 x u32 high half summed (mul_high_pattern), an i32 x i32
// sum of products with negatives. Mixed signedness is neither: the full i64 multiply
// (VPMULQ_RR, three `vpmuludq`).
static const char* kVecMulDqSrc = R"(
    import std;
    #noinline function mulhi(u32* a, u32* b, int n) -> u64 {
        u64 s = u64(0);
        for 0..n : i { s = s + ((u64(a[i]) * u64(b[i])) >> 32); }
        return s;
    }
    #noinline function smul(int* a, int* b, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += i64(a[i]) * i64(b[i]); }
        return s;
    }
    #noinline function mixed(int* a, u32* b, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += i64(a[i]) * i64(b[i]); }
        return s;
    }
    function main() -> int {
        u32* a = alloc(4 * 300); u32* b = alloc(4 * 300); int* c = alloc(4 * 300); int* d = alloc(4 * 300);
        for 0..300 : k {
            a[k] = u32(k) * u32(2654435761); b[k] = u32(k) * u32(40503) + u32(4000000000);
            c[k] = int(k) * 999983 - 140000000; d[k] = 70000 - int(k) * 977;
        }
        int bad = 0;
        for 0..130 : n {
            u64 e = u64(0); i64 f = i64(0); i64 g = i64(0);
            for 0..n : k {
                e = e + ((u64(a[k]) * u64(b[k])) >> 32);
                f += i64(c[k]) * i64(d[k]);
                g += i64(c[k]) * i64(b[k]);
            }
            if (mulhi(a, b, int(n)) != e) { bad += 1; }
            if (smul(c, d, int(n)) != f) { bad += 1; }
            if (mixed(c, b, int(n)) != g) { bad += 1; }
        }
        free(a); free(b); free(c); free(d);
        return bad;
    }
)";

TEST_CASE("LoopVec: an i64 multiply of two 32-bit lanes is vpmuludq / vpmuldq", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecMulDqSrc, {"mulhi@", "smul@", "mixed@"}, {});
}

// Integer products and the full i64 multiply. A product reduction starts every lane at 1
// and multiplies the lanes in VM; ParallelAcc splits the vector product (one VPMULQ_RR until
// Ssa::LowerVecMulQ) over several accumulators. `fact` is tre_fact: after TRE its loop is
// entered from the `n <= 1` test (no dedicated preheader until the vectorizer splits the
// edge), counts down, and its only data is the IV, read at 8 bytes. `prodi` counts up from
// 1, `sumsq` sums the IV's squares (no stream at all). The maps multiply by an invariant,
// by a constant below 2^32 (two `vpmuludq`) and by a negative one (three). References go
// through a non-inlined multiply, which keeps their loops scalar. Every n 0..40.
static const char* kVecProductSrc = R"(
    import std;
    #noinline function mulq(i64 x, i64 y) -> i64 { return x * y; }
    #noinline function mull(int x, int y) -> int { return x * y; }
    #noinline function fact(int n) -> u64 {
        if (n <= 1) { return u64(1); }
        return u64(n) * fact(n - 1);
    }
    #noinline function prodi(int n) -> u64 {
        u64 p = u64(1);
        for 1..(n + 1) : i { p *= u64(i); }
        return p;
    }
    #noinline function sumsq(int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += i64(i) * i64(i); }
        return s;
    }
    #noinline function proda(i64* a, int n) -> i64 {
        i64 p = i64(3);
        for 0..n : i { p *= a[i]; }
        return p;
    }
    #noinline function prod32(int* a, int n) -> int {
        int p = 1;
        for 0..n : i { p *= a[i]; }
        return p;
    }
    #noinline function scale(i64* a, i64* c, i64 k, int n) -> void {
        for 0..n : i { c[i] = a[i] * k; }
    }
    #noinline function scalek(i64* a, i64* c, int n) -> void {
        for 0..n : i { c[i] = a[i] * i64(1000003); }
    }
    #noinline function scalen(i64* a, i64* c, int n) -> void {
        for 0..n : i { c[i] = a[i] * i64(-7); }
    }
    function main() -> int {
        i64* a = alloc(8 * 64); i64* c = alloc(8 * 64); int* b = alloc(4 * 64);
        for 0..64 : k {
            a[k] = mulq(i64(k) * i64(2654435761), i64(97)) - i64(1) << 40;
            b[k] = int(k * 7) - 100;
        }
        int bad = 0;
        for 0..41 : n {
            i64 p = i64(1); i64 q = i64(3); int r = 1; i64 s = i64(0);
            for 1..(n + 1) : i { p = mulq(p, i64(i)); }
            for 0..n : i { q = mulq(q, a[i]); r = mull(r, b[i]); s += mulq(i64(i), i64(i)); }
            if (i64(fact(int(n))) != p) { bad += 1; }
            if (i64(prodi(int(n))) != p) { bad += 1; }
            if (sumsq(int(n)) != s) { bad += 1; }
            if (proda(a, int(n)) != q) { bad += 1; }
            if (prod32(b, int(n)) != r) { bad += 1; }
            for 0..64 : k { c[k] = i64(-1); }
            scale(a, c, i64(-4294967311), int(n));
            for 0..64 : k { if (c[k] != (k < n ? mulq(a[k], i64(-4294967311)) : i64(-1))) { bad += 1; } }
            for 0..64 : k { c[k] = i64(-1); }
            scalek(a, c, int(n));
            for 0..64 : k { if (c[k] != (k < n ? mulq(a[k], i64(1000003)) : i64(-1))) { bad += 1; } }
            for 0..64 : k { c[k] = i64(-1); }
            scalen(a, c, int(n));
            for 0..64 : k { if (c[k] != (k < n ? mulq(a[k], i64(-7)) : i64(-1))) { bad += 1; } }
        }
        free(a); free(c); free(b);
        return bad;
    }
)";

TEST_CASE("LoopVec: integer products and i64 multiplies widen and keep every value", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecProductSrc,
                         {"fact@", "prodi@", "sumsq@", "proda@", "prod32@", "scale@", "scalek@", "scalen@"}, {});
}

// A sum updated in several steps (`s = s + a - b + 3`) is a chain of them, one family (adds
// and subtracts); a partial value read by anything but the next step (`c[i] = t`) declines.
// Division by a constant arrives as its magic multiply, `imul r64, sext(v), C ; sar r64, k`
// (k in 32..63): in i32 lanes the pair is mulhi -- vpmuldq on the even and the odd dwords,
// the high halves blended back -- then `sar k - 32`; unsigned, vpmuludq and `shr`.
// sdiv_const's `s + v / 7 + v / 10 - v % 3`, the unsigned `/ 7` (a 33-bit magic) and `% 10`,
// maps by 3 and by -5; INT_MIN and INT_MAX among the values. References through
// non-inlined divisions, which keep their loops scalar. Every n 0..40.
static const char* kVecDivConstSrc = R"(
    import std;
    #noinline function sdiv(int x, int y) -> int { return x / y; }
    #noinline function smod(int x, int y) -> int { return x % y; }
    #noinline function udiv(u32 x, u32 y) -> u32 { return x / y; }
    #noinline function umod(u32 x, u32 y) -> u32 { return x % y; }
    #noinline function sdivc(int* a, int n) -> int {
        int s = 0;
        for 0..n : i { int v = a[i]; s = s + v / 7 + v / 10 - v % 3; }
        return s;
    }
    #noinline function udivc(u32* a, int n) -> u32 {
        u32 s = u32(0);
        for 0..n : i { u32 v = a[i]; s = s + v / u32(7) + v % u32(10); }
        return s;
    }
    #noinline function div3(int* a, int* c, int n) -> void { for 0..n : i { c[i] = a[i] / 3; } }
    #noinline function divneg(int* a, int* c, int n) -> void { for 0..n : i { c[i] = a[i] / -5; } }
    #noinline function chain(int* a, int* b, int n) -> int {
        int s = 0;
        for 0..n : i { s = s + a[i] - b[i] + 3; }
        return s;
    }
    #noinline function leak(int* a, int* b, int* c, int n) -> int {
        int s = 0;
        for 0..n : i { int t = s + a[i]; c[i] = t; s = t + b[i]; }
        return s;
    }
    function main() -> int {
        int* a = alloc(4 * 64); int* b = alloc(4 * 64); int* c = alloc(4 * 64); u32* u = alloc(4 * 64);
        for 0..64 : k {
            a[k] = int(k * 2654435) % 2000000 - 1000000;
            b[k] = int(k * 40503) % 30000 - 15000;
            u[k] = u32(k) * u32(2654435761);
        }
        a[3] = int(i64(-2147483648)); a[5] = 2147483647; a[8] = -1; a[9] = -7; a[10] = 6;
        u[4] = u32(4294967295); u[6] = u32(6);
        int bad = 0;
        for 0..41 : n {
            int es = 0; u32 eu = u32(0); int ec = 0; int el = 0;
            for 0..n : i {
                es = es + sdiv(a[i], 7) + sdiv(a[i], 10) - smod(a[i], 3);
                eu = eu + udiv(u[i], u32(7)) + umod(u[i], u32(10));
                ec = ec + a[i] - b[i] + 3;
                el = el + a[i] + b[i];
            }
            if (sdivc(a, int(n)) != es) { bad += 1; }
            if (udivc(u, int(n)) != eu) { bad += 1; }
            if (chain(a, b, int(n)) != ec) { bad += 1; }
            if (leak(a, b, c, int(n)) != el) { bad += 1; }
            for 0..64 : k { c[k] = -9; }
            div3(a, c, int(n));
            for 0..64 : k { if (c[k] != (k < n ? sdiv(a[k], 3) : -9)) { bad += 1; } }
            for 0..64 : k { c[k] = -9; }
            divneg(a, c, int(n));
            for 0..64 : k { if (c[k] != (k < n ? sdiv(a[k], -5) : -9)) { bad += 1; } }
        }
        free(a); free(b); free(c); free(u);
        return bad;
    }
)";

// An integer sum written back to one address every iteration (volatile_acc's `acc[0] =
// acc[0] + src[i]`, which store-to-load forwarding leaves as a register sum and a store):
// VM stores the total, under a check that the address lies outside the stream -- here
// once outside it and once INSIDE it (acc = src + 5: the scalar loop, every partial sum
// stored as it goes, is the only right answer). References through a non-inlined add.
static const char* kVecIntWriteBackSrc = R"(
    import std;
    #noinline function plus(int x, int y) -> int { return x + y; }
    #noinline function vacc(int* src, int* acc, int n) -> int {
        acc[0] = 7;
        int i = 0;
        while (i < n) { acc[0] = acc[0] + src[i]; ++i; }
        return acc[0];
    }
    function main() -> int {
        int* a = alloc(4 * 64); int* b = alloc(4 * 64); int* box = alloc(4 * 4);
        int bad = 0;
        for 0..41 : n {
            for 0..64 : k { a[k] = int(k) * 7 - 200; b[k] = a[k]; }
            int e = 7;
            for 0..n : k { e = plus(e, a[k]); }
            if (vacc(a, box, int(n)) != e || box[0] != e) { bad += 1; }
            // Aliased: b[5] is the sum; from k = 5 on, each b[k] read after it is stored.
            int f = 7;
            for 0..n : k { f = plus(f, k == 5 ? f : b[k]); }
            if (vacc(b, b +@ 5, int(n)) != f) { bad += 1; }
        }
        free(a); free(b); free(box);
        return bad;
    }
)";

TEST_CASE("LoopVec: an integer sum written back to one address widens under a point check", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecIntWriteBackSrc, {"vacc@"}, {});
}

// Flat sums (gcc's SLP reduction group, no load permutation): an integer sum over whole
// interleave groups whose members compute one expression each reads the groups as plain
// vectors -- which member a lane holds does not matter to a sum. aos_dot's `p.x*q.x +
// p.y*q.y + p.z*q.z` (groups of 3: three vectors a group per vector iteration, 3 not
// dividing VF), i64 pairs scaled by an invariant (VPMULQ_RR), a group of 4 summed as a
// chain. Declined: a member computing other code (`p.z + q.z`), a subtract between members,
// products across members. Groups with gaps (strided_sum's `a[3i]`, positions 1 and 3 of
// 4, an i64 `a[3i + 2]`): every chunk's lanes at no member masked off before the add, the
// last iteration the scalar loop's. References through a non-inlined multiply. Every n 0..40.
// (Pairs of i64, not of int: an 8-byte struct's field access goes through a frame slot.)
static const char* kVecFlatSrc = R"(
    import std;
    struct V3 { int x; int y; int z; }
    struct P2 { i64 a; i64 b; }
    struct V4 { int a; int b; int c; int d; }
    #noinline function mul(int x, int y) -> int { return x * y; }
    #noinline function mulq(i64 x, i64 y) -> i64 { return x * y; }
    #noinline function dot3(V3* p, V3* q, int n) -> int {
        int s = 0;
        for 0..n : i { s += p[i].x * q[i].x + p[i].y * q[i].y + p[i].z * q[i].z; }
        return s;
    }
    #noinline function pairs(P2* p, i64 k, int n) -> i64 {
        i64 s = i64(5);
        for 0..n : i { s += p[i].a * k + p[i].b * k; }
        return s;
    }
    #noinline function quads(V4* p, int n) -> int {
        int s = 0;
        for 0..n : i { s = s + (p[i].a + 1) + (p[i].b + 1) + (p[i].c + 1) + (p[i].d + 1); }
        return s;
    }
    #noinline function skew(V3* p, V3* q, int n) -> int {
        int s = 0;
        for 0..n : i { s += p[i].x * q[i].x + p[i].y * q[i].y + (p[i].z + q[i].z); }
        return s;
    }
    #noinline function diff(P2* p, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += p[i].a * i64(3) - p[i].b * i64(3); }
        return s;
    }
    #noinline function cross(P2* p, P2* q, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += p[i].a * q[i].b + p[i].b * q[i].a; }
        return s;
    }
    #noinline function third(int* a, int n) -> int {
        int s = 0;
        for 0..n : i { s = s + a[3 * i]; }
        return s;
    }
    #noinline function odd4(int* a, int n) -> int {
        int s = 0;
        for 0..n : i { s += a[4 * i + 1] * 3 + a[4 * i + 3] * 3; }
        return s;
    }
    #noinline function third64(i64* a, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s = s + a[3 * i + 2]; }
        return s;
    }
    // Members whose products strength reduction makes LEAs of other scales: not one member's code.
    #noinline function odd35(int* a, int n) -> int {
        int s = 0;
        for 0..n : i { s += a[4 * i + 1] * 3 + a[4 * i + 3] * 5; }
        return s;
    }
    // One position of eight: eight chunks' masks, more than the seven k registers at 512 bits.
    #noinline function eighth(int* a, int n) -> int {
        int s = 0;
        for 0..n : i { s = s + a[8 * i + 3]; }
        return s;
    }
    function main() -> int {
        V3* p = alloc(12 * 64); V3* q = alloc(12 * 64); P2* r = alloc(16 * 64); P2* t = alloc(16 * 64);
        V4* u = alloc(16 * 64);
        int* w = alloc(4 * 400); i64* wl = alloc(8 * 256);
        for 0..400 : k { w[k] = int(k) * 37 - 4000; }
        for 0..256 : k { wl[k] = i64(k) * i64(3000000019) - i64(7); }
        for 0..64 : k {
            int i = int(k);
            p[k].x = i * 7 - 90; p[k].y = 11 - i * 3; p[k].z = i * i - 300;
            q[k].x = i + 4; q[k].y = 2 - i; q[k].z = i * 5 - 77;
            r[k].a = i64(i) * i64(1000000007) - i64(400); r[k].b = i64(70 - i) << 33;
            t[k].a = i64(i * 3); t[k].b = i64(i) - i64(20);
            u[k].a = i; u[k].b = -i; u[k].c = i * 9; u[k].d = 1000 - i;
        }
        int bad = 0;
        for 0..41 : n {
            int e3 = 0; i64 ep = i64(5); int eq = 0; int es = 0; i64 ed = i64(0); i64 ec = i64(0);
            for 0..n : i {
                e3 += mul(p[i].x, q[i].x) + mul(p[i].y, q[i].y) + mul(p[i].z, q[i].z);
                ep += mulq(r[i].a, i64(-3)) + mulq(r[i].b, i64(-3));
                eq = eq + (u[i].a + 1) + (u[i].b + 1) + (u[i].c + 1) + (u[i].d + 1);
                es += mul(p[i].x, q[i].x) + mul(p[i].y, q[i].y) + (p[i].z + q[i].z);
                ed += mulq(r[i].a, i64(3)) - mulq(r[i].b, i64(3));
                ec += mulq(r[i].a, t[i].b) + mulq(r[i].b, t[i].a);
            }
            if (dot3(p, q, int(n)) != e3) { bad += 1; }
            if (pairs(r, i64(-3), int(n)) != ep) { bad += 1; }
            if (quads(u, int(n)) != eq) { bad += 1; }
            if (skew(p, q, int(n)) != es) { bad += 1; }
            if (diff(r, int(n)) != ed) { bad += 1; }
            if (cross(r, t, int(n)) != ec) { bad += 1; }
            // Groups with gaps: the elements between the members are read and masked off.
            int g3 = 0; int g4 = 0; i64 g6 = i64(0);
            for 0..n : i {
                g3 = g3 + w[3 * i];
                g4 += mul(w[4 * i + 1], 3) + mul(w[4 * i + 3], 3);
                g6 = g6 + wl[3 * i + 2];
            }
            if (third(w, int(n)) != g3) { bad += 1; }
            if (odd4(w, int(n)) != g4) { bad += 1; }
            if (third64(wl, int(n)) != g6) { bad += 1; }
            int g35 = 0; int g8 = 0;
            for 0..n : i {
                g35 += mul(w[4 * i + 1], 3) + mul(w[4 * i + 3], 5);
                g8 = g8 + w[8 * i + 3];
            }
            if (odd35(w, int(n)) != g35) { bad += 1; }
            if (eighth(w, int(n)) != g8) { bad += 1; }
        }
        free(p); free(q); free(r); free(t); free(u); free(w); free(wl);
        return bad;
    }
)";

TEST_CASE("LoopVec: a sum over whole interleave groups reads them as flat vectors", "[vec][loopvec]") {
    // diff (a - b over i64 pairs) and cross (products across two i64 pair streams, q's read
    // lane 1 first) are no flat sums, and widen as interleave pair groups; skew (its third
    // member added, not multiplied) is none either, and widens as two dword groups of three.
    // third64 (one i64 of three) reads three vectors a chunk of four lanes for one scalar
    // load a struct, and is left scalar: measured 18% slower widened.
    checkLoopVecVerdicts(kVecFlatSrc, {"dot3@", "pairs@", "quads@", "third@", "odd4@", "diff@",
                                       "cross@", "skew@"},
                         {{"third64@", "scalar a struct"}});
}

// A flat sum with gaps reads every slot of the group to keep one, so it pays only while a
// chunk's instructions undercut the scalar loop's for the structs it covers. An int field of
// a 32-byte struct summed into a size_t is a group of 8 in i64 lanes, four a vector: two
// vectors read a struct where the scalar loop loads once, and widening it makes
// bench/cpp_std's array traverse 2.2x slower.
static const char* kVecFlatGapCostSrc = R"(
    import std;
    struct Wide { int a; int b; int c; int d; int e; int f; int g; int h; }
    #noinline function field_sum(Wide* p, int n) -> size_t {
        size_t s = 0;
        for 0..n : i { s += p[i].a; }
        return s;
    }
    function main() -> int {
        Wide* p = alloc(32 * 80);
        int bad = 0;
        for 0..81 : len {
            int n = int(len);
            size_t want = 0;
            for 0..n : i {
                p[i].a = int(i) % 13 - 6;
                p[i].b = 1000;
                want += p[i].a;
            }
            if (field_sum(p, n) != want) { bad += 1; }
        }
        free(p);
        return bad;
    }
)";

// At 512 bits a flat sum reads its groups sixteen dwords (eight qwords) a chunk, and a group
// with gaps keeps its members' lanes by a blend of zero on a k mask (the remainders compared
// into k, ORed by KORQ) where 256 bits ANDs with a vector mask; the blend then folds into the
// sum's add as a merge mask (`vpaddd zmm{k}`).
TEST_CASE("LoopVec: flat sums over groups widen at 512 bits", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecFlatSrc);
    for (const char* fn : { "dot3@", "pairs@", "quads@", "third@", "odd4@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        REQUIRE(!loop.empty());
        CHECK(countOf(loop, "zmm") > 0);
    }
    for (const char* fn : { "third@", "odd4@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        CHECK(countOf(loop, "  vpaddd zmm") > 0);
        CHECK(countOf(loop, "{k") > 0);
        CHECK(countOf(loop, "  vpand") == 0);
    }
}

TEST_CASE("LoopVec: a flat sum whose gaps cost more than the scalar loop stays scalar", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecFlatGapCostSrc, {}, {{"field_sum@", "scalar a struct"}});
}

// FP flat sums, under fp-reassociate only: a Vec3 dot product (groups of three f64), an f32
// group of four, an f64 sum over two of four positions (gaps). Small integer values keep every
// partial sum exact, so any order gives the scalar result. Trips 0..80. The FP form copies an
// add's left operand first, which the plan reads through.
static const char* kVecFlatFpSrc = R"(
    import std;
    struct V3 { double x; double y; double z; }
    #noinline function fdot3(V3* p, V3* q, int n) -> double {
        double s = 0.0;
        for 0..n : i { s += p[i].x * q[i].x + p[i].y * q[i].y + p[i].z * q[i].z; }
        return s;
    }
    #noinline function rgba(float* c, int n) -> float {
        float s = 0.0;
        for 0..n : i { s += c[4 * i] + c[4 * i + 1] + c[4 * i + 2] + c[4 * i + 3]; }
        return s;
    }
    #noinline function fgaps(double* a, int n) -> double {
        double s = 0.0;
        for 0..n : i { s += a[4 * i] + a[4 * i + 2]; }
        return s;
    }
    function main() -> int {
        V3* p = alloc(24 * 80); V3* q = alloc(24 * 80);
        float* c = alloc(16 * 80);
        double* a = alloc(32 * 80);
        int bad = 0;
        for 0..81 : len {
            int n = int(len);
            double w = 0.0;
            float wf = 0.0;
            double wg = 0.0;
            for 0..n : i {
                p[i].x = double(int(i) % 7); p[i].y = double(int(i) % 5) - 2.0; p[i].z = double(int(i) % 3);
                q[i].x = 1.0; q[i].y = 2.0; q[i].z = double(int(i) % 4);
                w += p[i].x * q[i].x + p[i].y * q[i].y + p[i].z * q[i].z;
                for 0..4 : k { c[4 * i + k] = float(int(i + k) % 9); a[4 * i + k] = double(int(i * k) % 11); }
                wf += c[4 * i] + c[4 * i + 1] + c[4 * i + 2] + c[4 * i + 3];
                wg += a[4 * i] + a[4 * i + 2];
            }
            if (fdot3(p, q, n) != w) { bad += 1; }
            if (rgba(c, n) != wf) { bad += 1; }
            if (fgaps(a, n) != wg) { bad += 1; }
        }
        free(p); free(q); free(c); free(a);
        return bad;
    }
)";

TEST_CASE("LoopVec: FP sums over interleave groups read them as flat vectors under fp-reassociate "
          "(needs PHORM_FP_REASSOCIATE=1)",
          "[.fp-reassociate-on]") {
    requireLegFlag("fp-reassociate", 1, "fp-reassociate-on");
    checkLoopVecVerdicts(kVecFlatFpSrc, {"fdot3@", "rgba@", "fgaps@"}, {});
}

// Without it the sums keep their order: the groups are no flat-sum candidates. fdot3's V3
// streams are groups of three, its sum the in-order one; rgba's four f32 are no group.
TEST_CASE("LoopVec: FP sums over interleave groups keep their order without fp-reassociate",
          "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecFlatFpSrc, {"fdot3@"}, {{"rgba@", "an interleave group: 4 loads"}});
}

// A narrow index in an address (an i16 `a + i`, an `i * 4` shifted at 16 bits, an int
// second induction's `j`) wraps where its exact value leaves its width, and there the
// address jumps: the vector loop reads a stream only behind a check that the index stays
// inside over every iteration it runs (VecPlan::narrow), else the scalar loop. Each runs
// across the wrap -- landing inside a vector, not at its edge -- and clear of it. The
// buffer holds 1 at non-negative offsets of `mid` and 3 at negative ones; references
// through a non-inlined load.
static const char* kVecNarrowSrc = R"(
    import std;
    #noinline function at(u8* p, int k) -> int { return int(p[k]); }
    #noinline function run16(u8* mid, i16 a, int n) -> int {
        int s = 0;
        for 0..n : i { i16 j = a + i16(i); s += int(mid[j]); }
        return s;
    }
    #noinline function scaled16(u8* mid, i16 from, i16 to) -> int {
        int s = 0;
        i16 i = from;
        while (i < to) { s += int(mid[i * i16(4)]); ++i; }
        return s;
    }
    #noinline function second(u8* mid, int j0, int n) -> int {
        int s = 0;
        int j = j0;
        for 0..n : i { s += int(mid[j - j0]) + int(mid[j - j0 - 5]); j += 1; }
        return s;
    }
    function main() -> int {
        const int half = 65536;
        u8* buf = alloc(size_t(2 * half));
        for 0..(2 * half) : i { buf[i] = int(i) < half ? u8(3) : u8(1); }
        u8* mid = buf +@ half;
        int bad = 0;
        for 0..40 : n {
            for (int a = 32740; a < 32767; a += 3) {
                int e = 0;
                for 0..n : i { e += at(mid, int(i16(a) + i16(i))); }
                if (run16(mid, i16(a), int(n)) != e) { bad += 1; }
            }
            int e2 = 0;
            for 0..n : i { e2 += at(mid, int(i16(100) + i16(i))); }
            if (run16(mid, i16(100), int(n)) != e2) { bad += 1; }
        }
        for (int from = 8170; from < 8192; from += 1) {
            int e = 0;
            for (int i = from; i < 8200; ++i) { e += at(mid, int(i16(i) * i16(4))); }
            if (scaled16(mid, i16(from), i16(8200)) != e) { bad += 1; }
        }
        for 0..40 : n {
            if (second(mid, 2147483647 - 20, int(n)) != second(mid, 0, int(n))) { bad += 1; }
        }
        free(buf);
        return bad;
    }
)";

TEST_CASE("LoopVec: a narrow index in an address widens only behind a no-wrap check", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecNarrowSrc, {"run16@", "scaled16@"}, {});
}

TEST_CASE("LoopVec: sum chains and division by a constant widen and keep every value", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecDivConstSrc, {"sdivc@", "udivc@", "div3@", "divneg@", "chain@"},
                         {{"leak@", "the partial sum is read in the loop"}});
}

// At 512 bits a division's mulhi merges its odd dwords by VPBLENDMD on a constant k (there is no
// EVEX VPBLENDD): the loops are zmm loops.
TEST_CASE("LoopVec: division by a constant widens at 512 bits", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecDivConstSrc);
    for (const char* fn : { "sdivc@", "udivc@", "div3@", "divneg@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        REQUIRE(!loop.empty());
        CHECK(countOf(loop, "  vpblendmd zmm") > 0);
        CHECK(countOf(loop, "  vpblendd ") == 0);
    }
}

// Byte permutations run before the vectorizer too (Ssa::PreVecBytePerm, then DCE): a u32
// assembled from four byte loads is one 32-bit load, four byte stores of a u32's bytes one
// 32-bit store, and the loop a plain u32 map. Little-endian pack and unpack widen, and a
// big-endian pack (a load and a `bswap`: shifts, masks and ors lane by lane).
static const char* kVecBytePermSrc = R"(
    import std;
    #noinline function pack(u32* dst, u8* src, int n, u32 k) -> void {
        int i = 0;
        while (i < n) {
            u8* p = src +@ (i * 4);
            u32 v = u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24);
            dst[i] = v ^ k;
            ++i;
        }
    }
    #noinline function unpack(u8* dst, u32* src, int n, u32 k) -> void {
        int i = 0;
        while (i < n) {
            u32 v = src[i] ^ k;
            u8* p = dst +@ (i * 4);
            p[0] = u8(v);
            p[1] = u8(v >> 8);
            p[2] = u8(v >> 16);
            p[3] = u8(v >> 24);
            ++i;
        }
    }
    #noinline function pack_be(u32* dst, u8* src, int n) -> void {
        int i = 0;
        while (i < n) {
            u8* p = src +@ (i * 4);
            dst[i] = (u32(p[0]) << 24) | (u32(p[1]) << 16) | (u32(p[2]) << 8) | u32(p[3]);
            ++i;
        }
    }
    // References one element a call, which no vectorizer (nor byte combine across calls) takes:
    // the loops under test would otherwise check themselves against their own idiom.
    #noinline function byte_at(u8* b, int k) -> u32 { return u32(b[k]); }
    function main() -> int {
        u8* b = alloc(1200); u32* w = alloc(4 * 300); u8* b2 = alloc(1200);
        for 0..1200 : k { b[k] = u8(k * 31 % 251); }
        int bad = 0;
        for 0..130 : n {
            pack(w, b, int(n), u32(0xA5A5A5A5));
            for 0..n : i {
                const int q = int(i) * 4;
                u32 e = (byte_at(b, q) | (byte_at(b, q + 1) << 8) | (byte_at(b, q + 2) << 16) |
                         (byte_at(b, q + 3) << 24)) ^ u32(0xA5A5A5A5);
                if (w[i] != e) { bad += 1; }
            }
            unpack(b2, w, int(n), u32(0xA5A5A5A5));
            for 0..(4 * n) : i { if (byte_at(b2, int(i)) != byte_at(b, int(i))) { bad += 1; } }
            pack_be(w, b, int(n));
            for 0..n : i {
                const int q = int(i) * 4;
                u32 e = (byte_at(b, q) << 24) | (byte_at(b, q + 1) << 16) | (byte_at(b, q + 2) << 8) | byte_at(b, q + 3);
                if (w[i] != e) { bad += 1; }
            }
        }
        free(b); free(w); free(b2);
        return bad;
    }
)";

TEST_CASE("LoopVec: bytes combined into a u32 load or store make a plain u32 map", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecBytePermSrc, {"pack@", "unpack@", "pack_be@"}, {});
}

// At 512 bits the big-endian pack's bswap is VPSHUFB zmm, its control the same in all four
// 128-bit lanes (VPERMPD by an immediate fills only the lower 256 bits; the upper is inserted).
TEST_CASE("LoopVec: a byte swap widens at 512 bits", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecBytePermSrc);
    const std::string loop = innermostLoopLines(functionAsm(dump, "pack_be@"));
    INFO(loop);
    REQUIRE(!loop.empty());
    CHECK(countOf(loop, "  vpshufb zmm") > 0);
}

// The IV as lane data: a value the loop moves, affine with a constant step, is lane 0's
// value splat plus each lane's offset ([0, s, 2s, ...], built in registers). `a[i] = i`,
// `a[i] + 3 i + 1`, a select against `i`, and `double(i)` (its i32 lanes, then vcvtdq2pd).
// References one element a call. An i64 `base + i`: the int IV counts up from 0 under a
// signed `<`, so its sign extension changes no value and its i64 lanes are its own.
static const char* kVecIvLaneSrc = R"(
    import std;
    #noinline function iota(int* a, int n) -> void { for 0..n : i { a[i] = int(i); } }
    #noinline function addlin(int* a, int* b, int n) -> void { for 0..n : i { b[i] = a[i] + 3 * int(i) + 1; } }
    #noinline function iota64(i64* a, int n, i64 base) -> void {
        int i = 0;
        while (i < n) { a[i] = base + i64(i); ++i; }
    }
    #noinline function halves(double* y, int n) -> void { for 0..n : i { y[i] = double(int(i)) * 0.5; } }
    #noinline function clampi(int* a, int* b, int n) -> void {
        for 0..n : i { int v = a[i]; b[i] = v > int(i) ? int(i) : v; }
    }
    #noinline function ref_int(int k) -> int { return k; }
    function main() -> int {
        int* a = alloc(4 * 300); int* b = alloc(4 * 300); i64* l = alloc(8 * 300); double* y = alloc(8 * 300);
        for 0..300 : k { a[k] = (int(k) * 7919) % 401 - 200; }
        int bad = 0;
        for 0..140 : n {
            iota(b, int(n));
            for 0..n : k { if (b[k] != ref_int(int(k))) { bad += 1; } }
            addlin(a, b, int(n));
            for 0..n : k { if (b[k] != a[k] + 3 * ref_int(int(k)) + 1) { bad += 1; } }
            iota64(l, int(n), i64(-5000000000));
            for 0..n : k { if (l[k] != i64(-5000000000) + i64(ref_int(int(k)))) { bad += 1; } }
            halves(y, int(n));
            for 0..n : k { if (y[k] != double(ref_int(int(k))) * 0.5) { bad += 1; } }
            clampi(a, b, int(n));
            for 0..n : k { int r = ref_int(int(k)); int e = a[k] > r ? r : a[k]; if (b[k] != e) { bad += 1; } }
        }
        free(a); free(b); free(l); free(y);
        return bad;
    }
)";

TEST_CASE("LoopVec: the IV as lane data is a splat plus each lane's offset", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecIvLaneSrc, {"iota@", "addlin@", "halves@", "clampi@", "iota64@"}, {});
}

// At 512 bits the offsets are sixteen dwords or eight qwords (qwordRamp's upper half inserted):
// every one of these loops is a zmm loop.
TEST_CASE("LoopVec: the IV as lane data widens at 512 bits", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecIvLaneSrc);
    for (const char* fn : { "iota@", "addlin@", "halves@", "clampi@", "iota64@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        REQUIRE(!loop.empty());
        CHECK(countOf(loop, "zmm") > 0);
    }
}

// `double(v)` and `float(v)` of a value the loop moves, through its low dwords: exact where v fits
// an i32, which a check before the loop decides for a 64-bit or u32 v (the scalar loop takes the
// rest). Each loop against a one-element oracle, over trips 0..70, at starts whose values stay
// inside the i32 range, cross each end of it (2^31, -2^31, 2^32) and lie past it, where the low
// dwords would answer another number; float(v) past 2^24, where the conversion rounds; an f64
// loop's half-width floats (mixed) and an f32 loop's double pairs (paired).
static const char* kVecIvConvertSrc = R"(
    import memory;
    #noinline function d_i64(double* y, i64 n) -> void { for 0..n : i { y[i] = double(i) * 0.5; } }
    #noinline function d_size(double* y, size_t n) -> void { for 0..n : i { y[i] = double(i) * 0.5; } }
    #noinline function d_from(double* y, i64 a, i64 n) -> void { for 0..n : i { y[i] = double(a + 3 * i); } }
    #noinline function d_down(double* y, i64 a, i64 n) -> void { for 0..n : i { y[i] = double(a - i); } }
    #noinline function d_u32(double* y, u32 a, u32 n) -> void { for 0..n : i { y[i] = double(a + i); } }
    #noinline function f_i32(float* y, int a, int n) -> void { for 0..n : i { y[i] = float(a + i); } }
    #noinline function f_from(float* y, i64 a, i64 n) -> void { for 0..n : i { y[i] = float(a + 3 * i); } }
    #noinline function f_u32(float* y, u32 a, u32 n) -> void { for 0..n : i { y[i] = float(a + i); } }
    #noinline function back(double* y, i64 a, i64 n) -> void {
        i64 k = n - 1;
        while (k >= 0) { y[k] = double(a + k); --k; }
    }
    #noinline function mixed(const float* x, float* y, i64 a, i64 n) -> void {
        for 0..n : i { y[i] = float(double(x[i]) * double(a + i)) + float(a + i); }
    }
    #noinline function paired(const float* x, i64 a, i64 n) -> float {
        float m = 0.0f;
        for 0..n : i {
            const float v = float(double(x[i]) * double(a + i));
            m = v > m ? v : m;
        }
        return m;
    }
    #noinline function od(i64 v) -> double { return double(v); }
    #noinline function of(i64 v) -> float { return float(v); }
    function main() -> int {
        const i64 N = 70;
        double* y = alloc(8 * 80); float* f = alloc(4 * 80); float* x = alloc(4 * 80);
        for 0..80 : k { x[k] = float((int(k) * 37) % 11) * 0.25f - 1.0f; }
        i64<11> starts;
        starts[0] = 0; starts[1] = -40; starts[2] = 2147483600; starts[3] = -2147483700;
        starts[4] = 2147483648; starts[5] = 4294967290; starts[6] = -4294967300; starts[7] = 5000000000;
        starts[8] = 9223372036854775000; starts[9] = 16777200; starts[10] = -2147483600;
        int bad = 0;
        for 0..11 : s {
            const i64 a = starts[s];
            for (i64 n = 0; n <= N; ++n) {
                d_i64(y, n);
                for 0..n : k { if (y[k] != od(k) * 0.5) { bad |= 1; } }
                d_size(y, size_t(n));
                for 0..n : k { if (y[k] != od(k) * 0.5) { bad |= 1; } }
                d_from(y, a, n);
                for 0..n : k { if (y[k] != od(a + 3 * k)) { bad |= 2; } }
                d_down(y, a, n);
                for 0..n : k { if (y[k] != od(a - k)) { bad |= 4; } }
                d_u32(y, u32(a), u32(n));
                for 0..n : k { if (y[k] != od(i64(u32(a + k)))) { bad |= 8; } }
                f_i32(f, int(a), int(n));
                for 0..n : k { if (f[k] != of(i64(int(a + k)))) { bad |= 16; } }
                f_from(f, a, n);
                for 0..n : k { if (f[k] != of(a + 3 * k)) { bad |= 32; } }
                f_u32(f, u32(a), u32(n));
                for 0..n : k { if (f[k] != of(i64(u32(a + k)))) { bad |= 64; } }
                back(y, a, n);
                for 0..n : k { if (y[k] != od(a + k)) { bad |= 128; } }
                mixed(x, f, a, n);
                float m = 0.0f;
                for 0..n : k {
                    const float p = float(double(x[k]) * od(a + k));
                    if (f[k] != p + of(a + k)) { bad |= 256; }
                    m = p > m ? p : m;
                }
                if (paired(x, a, n) != m) { bad |= 512; }
            }
        }
        free(y); free(f); free(x);
        return bad;
    }
)";

TEST_CASE("LoopVec: a moved value converts to double and float through its low dwords", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecIvConvertSrc,
                         {"d_i64@", "d_size@", "d_from@", "d_down@", "d_u32@", "f_i32@", "f_from@", "f_u32@", "back@",
                          "mixed@"},
                         {});
}

TEST_CASE("LoopVec: a moved value converts to double and float at 512 bits", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecIvConvertSrc);
    for (const char* fn : { "d_i64@", "d_from@", "f_i32@", "f_from@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        REQUIRE(!loop.empty());
        CHECK(countOf(loop, "zmm") > 0);
    }
}

// Two loops in a row that count from the same constants: the second's lanes start at 1000 and
// -50, which the first loop's body holds in registers its vector loop goes around. Each start is
// made anew before its own loop. Derived values two to a loop, stepping up and down.
TEST_CASE("LoopVec: derived index lanes start from values their own loop's entry makes", "[vec][loopvec]") {
    checkLoopVecVerdicts(R"(
        import memory;
        #noinline function two(int* a, int* b, int* c, int n) -> void {
            for 0..n : i { a[i] = 7 * i - 50; b[i] = 1000 - 3 * i; }
            for 0..n : i { c[i] = (1000 - 3 * i) ^ (7 * i - 50); }
        }
        #noinline function at(int k, int step, int from) -> int { return k * step + from; }
        function main() -> int {
            int* a = alloc(4 * 80); int* b = alloc(4 * 80); int* c = alloc(4 * 80);
            int bad = 0;
            for (int n = 0; n < 70; ++n) {
                two(a, b, c, n);
                for (int k = 0; k < n; ++k) {
                    if (a[k] != at(k, 7, -50) || b[k] != at(k, -3, 1000)) { bad += 1; }
                    if (c[k] != (at(k, -3, 1000) ^ at(k, 7, -50))) { bad += 1; }
                }
            }
            free(a); free(b); free(c);
            return bad;
        }
    )", {"two@"}, {});
}

// Descending loops (IV step -1 under `>` / `>=`): a vector iteration is the window k ..
// k-VF+1, addressed from its low end, the phi its top. A sum that reads k too (countdown_iv:
// the IV as lane data, its offsets negated), a map under `>=`, an unsigned count down to 0,
// every trip 0..139. A store that reads what the previous (higher) iteration wrote declines.
static const char* kVecDownSrc = R"(
    import std;
    #noinline function cdown(int* a, int n) -> int {
        int s = 0;
        int k = n;
        while (k > 0) { s = s + a[k - 1] * k; --k; }
        return s;
    }
    #noinline function rcopy(int* d, int* a, int n) -> void {
        int k = n - 1;
        while (k >= 0) { d[k] = a[k] * 3; --k; }
    }
    #noinline function usum(u32* a, u32 n) -> u32 {
        u32 s = u32(0);
        u32 k = n;
        while (k > u32(0)) { s = s + a[k - u32(1)]; k = k - u32(1); }
        return s;
    }
    #noinline function carry(int* d, int n) -> void {
        int k = n - 2;
        while (k >= 0) { d[k] = d[k + 1] + 1; --k; }
    }
    #noinline function ref_int(int k) -> int { return k; }
    function main() -> int {
        int* a = alloc(4 * 300); int* d = alloc(4 * 300); u32* u = alloc(4 * 300);
        for 0..300 : k { a[k] = (int(k) * 7919) % 401 - 200; u[k] = u32(k) * u32(2654435761); }
        int bad = 0;
        for 0..140 : n {
            int e = 0;
            for 0..n : k { e += a[k] * ref_int(int(k) + 1); }
            if (cdown(a, int(n)) != e) { bad += 1; }
            rcopy(d, a, int(n));
            for 0..n : k { if (d[k] != a[k] * ref_int(3)) { bad += 1; } }
            u32 f = u32(0);
            for 0..n : k { f = f + u[ref_int(int(k))]; }
            if (usum(u, u32(n)) != f) { bad += 1; }
            for 0..300 : k { d[k] = 0; }
            if (n > 0) { d[n - 1] = 5; }
            carry(d, int(n));
            for 0..n : k { if (d[k] != 5 + (int(n) - 1 - ref_int(int(k)))) { bad += 1; } }
        }
        free(a); free(d); free(u);
        return bad;
    }
)";

TEST_CASE("LoopVec: descending loops widen from each window's low end", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecDownSrc, {"cdown@", "rcopy@", "usum@"}, {{"carry@", "carried dependence"}});
}

// At 512 bits a descending window is sixteen dwords from its low end, as at 256 it is eight: the
// lanes are in memory order either way, so nothing in the loop permutes.
TEST_CASE("LoopVec: descending loops widen at 512 bits", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecDownSrc);
    for (const char* fn : { "cdown@", "rcopy@", "usum@" }) {
        const std::string loop = innermostLoopLines(functionAsm(dump, fn));
        INFO(fn << "\n" << loop);
        REQUIRE(!loop.empty());
        CHECK(countOf(loop, "zmm") > 0);
        CHECK(countOf(loop, "  vperm") == 0);
    }
}

// The program (kVecOrderedSrc) is in fp_sum_sources.h.
TEST_CASE("LoopVec: FP sums widen in order and keep every bit", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecOrderedSrc, {"osum@", "ochain@", "orev@", "odown@", "ofsum@", "owb@", "onest@"},
                         {{"oload@", "in-order FP sums of values as loaded"}});
}

// Kept in order, a sum's add chain bounds the loop at either width, so lanes that only carry
// loaded values to the extracts are overhead: a struct array summed per field (a group of three
// put in element order first) ran 1.3x to 1.8x the scalar loop's time widened. `fields` and
// `plain` stay scalar; `weighted` computes its terms in the lanes and widens. Every total is
// checked against a reference that adds through a call.
static const char* const kVecOrderedLoadSumSrc = R"(
    import std;
    struct P3 { double x; double y; double z; }
    #noinline function fields(P3* p, int n, P3* o) -> void {
        double sx = 0.0; double sy = 0.0; double sz = 0.0;
        for 0..n : i { sx = sx + p[i].x; sy = sy + p[i].y; sz = sz + p[i].z; }
        o.x = sx; o.y = sy; o.z = sz;
    }
    #noinline function plain(double* a, int n) -> double {
        double s = 0.0;
        for 0..n : i { s = s + a[i]; }
        return s;
    }
    #noinline function weighted(P3* p, double w, int n) -> double {
        double s = 0.0;
        for 0..n : i { s = s + (p[i].x * w + p[i].y * p[i].z); }
        return s;
    }
    #noinline function add(double x, double y) -> double { return x + y; }
    #noinline function wterm(double x, double y, double z) -> double { return x * 2.0 + y * z; }
    function main() -> int {
        P3* p = alloc(24 * 64);
        P3* q = alloc(24 * 64);   // small integers: weighted's products and sums are exact
        double* a = alloc(8 * 64);
        for 0..64 : i {
            int v = (int(i) * 7919) % 401 - 200;
            p[i].x = double(v) * (i % 5 == 0 ? 1.0e15 : 0.3);
            p[i].y = double(v) * (i % 3 == 0 ? 0.7 : 1.0e14);
            p[i].z = double(v) * 0.11;
            a[i] = p[i].y;
            q[i].x = double(v); q[i].y = double(v + 1); q[i].z = 3.0;
        }
        int bad = 0;
        for 0..41 : n {
            double ex = 0.0; double ey = 0.0; double ez = 0.0; double ew = 0.0;
            for 0..n : i {
                ex = add(ex, p[i].x); ey = add(ey, p[i].y); ez = add(ez, p[i].z);
                ew = add(ew, wterm(q[i].x, q[i].y, q[i].z));
            }
            P3 o;
            fields(p, int(n), &o);
            if (o.x != ex || o.y != ey || o.z != ez) { bad += 1; }
            if (plain(a, int(n)) != ey) { bad += 1; }
            if (weighted(q, 2.0, int(n)) != ew) { bad += 1; }
        }
        free(p); free(q); free(a);
        return bad;
    }
)";

TEST_CASE("LoopVec: in-order FP sums of values as loaded stay the scalar loop", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecOrderedLoadSumSrc, {"weighted@"},
                         {{"fields@", "in-order FP sums of values as loaded"},
                          {"plain@", "in-order FP sums of values as loaded"}});
}

// Gathers: `a[idx[i]]` over i32 lanes is one VPGATHERDD a vector (Ssa::LowerVecGather
// gives each its all-ones mask). Offsets below the base (sign-extended, as the dword offsets
// are), repeated ones, an i64 sum of gathered ints, every n 0..69 for the remainders;
// a loop that also stores keeps its scalar order (the gather may read what it writes), and
// so does a CSR row, whose bound the parent sets every entry (likely short: sparse_spmv).
static const char* kVecGatherSrc = R"(
    import std;
    #noinline function gsum(int* a, int* idx, int n) -> int {
        int s = 3;
        for 0..n : i { s = s + a[idx[i]]; }
        return s;
    }
    #noinline function gneg(int* mid, int* idx, int n) -> int {
        int s = 0;
        for 0..n : i { s = s + mid[idx[i]] * 3; }
        return s;
    }
    #noinline function gwide(int* a, int* idx, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s = s + i64(a[idx[i]]); }
        return s;
    }
    #noinline function gstore(int* a, int* idx, int* out, int n) -> void {
        for 0..n : i { out[i] = a[idx[i]] + 1; }
    }
    #noinline function gcsr(int* a, int* idx, int* rowptr, int rows) -> int {
        int t = 0;
        for 0..rows : r {
            int s = 0;
            int k = rowptr[r];
            int e = rowptr[r + 1];
            while (k < e) { s = s + a[idx[k]]; ++k; }
            t = t + s * (int(r) + 1);
        }
        return t;
    }
    #noinline function at(int* a, int k) -> int { return a[k]; }
    function main() -> int {
        int* a = alloc(4 * 1000); int* idx = alloc(4 * 70); int* neg = alloc(4 * 70);
        int* out = alloc(4 * 70);
        for 0..1000 : k { a[k] = (int(k) * 7919) % 100001 - 50000; }
        for 0..70 : k { idx[k] = (int(k) * 613) % 1000; neg[k] = (int(k) * 37) % 999 - 499; }
        idx[5] = idx[4];
        int bad = 0;
        for 0..70 : n {
            int e = 3;
            int f = 0;
            i64 w = i64(0);
            for 0..n : i {
                e = e + at(a, idx[i]);
                f = f + at(a, 500 + neg[i]) * 3;
                w = w + i64(at(a, idx[i]));
            }
            if (gsum(a, idx, int(n)) != e) { bad += 1; }
            if (gneg(a +@ 500, neg, int(n)) != f) { bad += 1; }
            if (gwide(a, idx, int(n)) != w) { bad += 1; }
            gstore(a, idx, out, int(n));
            for 0..n : i { if (out[i] != at(a, idx[i]) + 1) { bad += 1; } }
        }
        int* rowptr = alloc(4 * 9);
        for 0..9 : r { rowptr[r] = (int(r) * int(r) * 7) % 70; }
        for 1..9 : r { if (rowptr[r] < rowptr[r - 1]) { rowptr[r] = rowptr[r - 1]; } }
        int c = 0;
        for 0..8 : r {
            int s = 0;
            for (int k = rowptr[r]; k < rowptr[r + 1]; ++k) { s = s + at(a, idx[k]); }
            c = c + s * (int(r) + 1);
        }
        if (gcsr(a, idx, rowptr, 8) != c) { bad += 1; }
        free(a); free(idx); free(neg); free(out); free(rowptr);
        return bad;
    }
)";

TEST_CASE("LoopVec: a load through an index array widens as a gather", "[vec][loopvec]") {
    // gstore's gather is checked clear of its store (VecPlan::GatherScan).
    checkLoopVecVerdicts(kVecGatherSrc, {"gsum@", "gneg@", "gstore@"}, {{"gcsr@", "a CSR row"}});
}

// A gather whose loop stores into the table it gathers from: the offset scan (GatherScan) finds
// the overlap and the loop runs in order. At 512 bits the loop is a zmm (the scan stays 32 bytes
// a step, its own loop over the gathered offsets). Against an in-order reference through a
// #noinline read, every trip to 200 and stores starting below, inside and past the offsets.
static const char* kVecGatherOverlapSrc = R"(
    import std;
    #noinline function at(int* a, int i) -> int { return a[i]; }
    #noinline function gstore(int* a, int* idx, int* out, int n) -> void {
        for 0..n : i { out[i] = a[idx[i]] + 1; }
    }
    function main() -> int {
        int* a = alloc(4 * 1300); int* b = alloc(4 * 1300); int* idx = alloc(4 * 200);
        for 0..200 : k { idx[k] = (int(k) * 613) % 1000; }
        int<5> offs;
        offs[0] = 0; offs[1] = 150; offs[2] = 400; offs[3] = 990; offs[4] = 1050;
        int bad = 0;
        for 0..201 : n {
            for 0..5 : j {
                const int o = offs[j];
                for 0..1300 : k { a[k] = (int(k) * 7919) % 100001 - 50000; b[k] = a[k]; }
                gstore(a, idx, a +@ o, int(n));
                for 0..n : i { b[o + int(i)] = at(b, idx[i]) + 1; }
                for 0..1300 : k { if (a[k] != b[k]) { bad += 1; } }
            }
        }
        free(a); free(b); free(idx);
        return bad;
    }
)";

TEST_CASE("LoopVec: a gather into its own table runs in order at the target width", "[vec][loopvec][exec]") {
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(kVecGatherOverlapSrc, result);
    CHECK(*result == 0);
    if (!vecVerdictsApply()) return;
    const std::vector<LoopVecReport> g = reportsOf(reports, "gstore@");
    REQUIRE(!g.empty());
    for (const LoopVecReport& r : g) {
        INFO(describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
        CHECK(r.vf == targetLanes(4));
    }
}

// Gathers of the other widths through an i32 index the gather owns: f32 (VGATHERDPS, eight
// offsets), f64 and i64 (VGATHERDPD, four offsets in an xmm -- an i64's bits move the same).
// The FP sums widen reassociated only. A loop that also reads the index as data cannot give a
// qword gather its offsets (the lane data would be extended qwords). Trips 0..299, scattered
// indices; the references sum in the loops' order, which reassociation may not keep, so
// every value is a small integer (exact either way).
static const char* kVecGatherWidthsSrc = R"(
    import std;
    #noinline function gf32(float* a, int* idx, int n) -> float {
        float s = 0.0;
        for 0..n : i { s += a[idx[i]]; }
        return s;
    }
    #noinline function gf64(double* a, int* idx, int n) -> double {
        double s = 0.0;
        for 0..n : i { s += a[idx[i]] * 2.0; }
        return s;
    }
    #noinline function gi64(i64* a, int* idx, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += a[idx[i]] - i64(3); }
        return s;
    }
    #noinline function gshared(i64* a, int* idx, int n) -> i64 {
        i64 s = i64(0);
        for 0..n : i { s += a[idx[i]] + i64(idx[i]); }
        return s;
    }
    function main() -> int {
        float* fa = alloc(4 * 512); double* da = alloc(8 * 512); i64* la = alloc(8 * 512);
        int* idx = alloc(4 * 300);
        for 0..512 : k { fa[k] = float(int(k) % 13) - 4.0; da[k] = double(int(k) % 17) * 0.5; la[k] = i64(k) * 3 - 700; }
        for 0..300 : k { idx[k] = (int(k) * 37 + 11) % 512; }
        int bad = 0;
        for 0..300 : len {
            int n = int(len);
            float wf = 0.0; double wd = 0.0; i64 wl = i64(0); i64 ws = i64(0);
            for 0..n : k {
                wf += fa[idx[k]]; wd += da[idx[k]] * 2.0; wl += la[idx[k]] - i64(3); ws += la[idx[k]] + i64(idx[k]);
            }
            if (gf32(fa, idx, n) != wf) { bad += 1; }
            if (gf64(da, idx, n) != wd) { bad += 1; }
            if (gi64(la, idx, n) != wl) { bad += 1; }
            if (gshared(la, idx, n) != ws) { bad += 1; }
        }
        free(fa); free(da); free(la); free(idx);
        return bad;
    }
)";

// Gathers in loops that store: the vector loop runs only when what the gathers can read (the
// scanned min / max of their offsets) meets no store. Disjoint maps of every width widen and
// keep their values. In place -- `a[i] = a[idx[i]] + 1` with idx[i] = i - 1, and the same
// chain through a second view of one buffer -- the scalar loop must run: in its order each
// iteration reads the one before, `a[i] = a[0] + i`, where gathering first would read the old
// values. The expectations are those closed forms, not a loop the vectorizer also takes.
static const char* kVecGatherStoreSrc = R"(
    import std;
    #noinline function mi32(int* a, int* idx, int* o, int n) -> void {
        for 0..n : i { o[i] = a[idx[i]] * 3 + 1; }
    }
    #noinline function mf32(float* a, int* idx, float* o, int n) -> void {
        for 0..n : i { o[i] = a[idx[i]] - 0.5; }
    }
    #noinline function mf64(double* a, int* idx, double* o, int n) -> void {
        for 0..n : i { o[i] = a[idx[i]] * 2.0; }
    }
    #noinline function mi64(i64* a, int* idx, i64* o, int n) -> void {
        for 0..n : i { o[i] = a[idx[i]] + i64(7); }
    }
    #noinline function chain(int* a, int* idx, int* o, int n) -> void {
        for 0..n : i { o[i] = a[idx[i]] + 1; }
    }
    function main() -> int {
        int* ia = alloc(4 * 512); float* fa = alloc(4 * 512); double* da = alloc(8 * 512); i64* la = alloc(8 * 512);
        int* io = alloc(4 * 300); float* fo = alloc(4 * 300); double* dout = alloc(8 * 300); i64* lo = alloc(8 * 300);
        int* idx = alloc(4 * 300); int* prev = alloc(4 * 300); int* buf = alloc(4 * 512);
        for 0..512 : k { ia[k] = int(k) * 5 - 900; fa[k] = float(int(k) % 19) * 0.25; da[k] = double(int(k) % 23); la[k] = i64(k) * 1000003; }
        for 0..300 : k { idx[k] = (int(k) * 37 + 5) % 512; prev[k] = int(k) - 1; }
        prev[0] = 0;
        int bad = 0;
        for 0..300 : len {
            int n = int(len);
            mi32(ia, idx, io, n); mf32(fa, idx, fo, n); mf64(da, idx, dout, n); mi64(la, idx, lo, n);
            for 0..n : k {
                const int j = idx[k];
                if (io[k] != ia[j] * 3 + 1 || fo[k] != fa[j] - 0.5 || dout[k] != da[j] * 2.0 || lo[k] != la[j] + i64(7)) {
                    bad += 1;
                }
            }
            // In place: a[i] = a[i - 1] + 1 in the scalar order.
            for 0..512 : k { buf[k] = 1000 + int(k) * 3; }
            chain(buf, prev, buf, n);
            for 0..n : k { if (buf[k] != 1001 + int(k)) { bad += 1; } }
            // Through a second view: o = buf + 64 reads o[i - 1] (offset 64 + i - 1 of buf).
            for 0..512 : k { buf[k] = 1000 + int(k) * 3; }
            int* view = buf +@ 64;
            for 0..300 : k { idx[k] = 63 + int(k); }
            chain(buf, idx, view, n);
            for 0..n : k { if (view[k] != buf[63] + 1 + int(k)) { bad += 1; } }
            for 0..300 : k { idx[k] = (int(k) * 37 + 5) % 512; }
        }
        free(ia); free(fa); free(da); free(la); free(io); free(fo); free(dout); free(lo); free(idx); free(prev); free(buf);
        return bad;
    }
)";

TEST_CASE("LoopVec: a gather in a loop that stores runs vectorized only clear of the stores", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecGatherStoreSrc, {"mi32@", "mf32@", "mf64@", "mi64@", "chain@"}, {});
}

TEST_CASE("LoopVec: gathers of f32, f64 and i64 lanes load their own dword offsets (needs PHORM_FP_REASSOCIATE=1)",
          "[.fp-reassociate-on]") {
    requireLegFlag("fp-reassociate", 1, "fp-reassociate-on");
    checkLoopVecVerdicts(kVecGatherWidthsSrc, {"gf32@", "gf64@", "gi64@"},
                         {{"gshared@", "a qword gather through an index the loop also reads"}});
}

// Kept in order, an FP sum's add chain bounds the loop: the gathers are not worth it.
TEST_CASE("LoopVec: an FP gather feeding a sum kept in order stays scalar", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecGatherWidthsSrc, {"gi64@"},
                         {{"gf32@", "an FP gather feeding a sum kept in order"},
                          {"gf64@", "an FP gather feeding a sum kept in order"}});
}

// The late vectorizer: loops full unrolling made innermost. mm4x4's row loop once its k
// loop is flattened: with a runtime row length (`mmj`) the late slot widens it, and its
// splat of s0 must not leave a legacy-SSE register copy against dirty upper halves (a
// `movsd` copy, which the ymm finalize does not count as a copy, costs 100x on mm4x4).
// With a constant 4 (`mmc`) the late unroll flattens the row and SLP takes it, so the late
// slot declines it.
// mm4x4's blocked kernel as `name`: each of C's `nb` 4x4 blocks from A's and B's, every
// element s0 plus a 4-term k sum, the row loop running to `jEnd`. `extraParams` (written
// with a trailing ", ") go between `nb` and `s0`.
static std::string blockMm4Fn(const char* name, const char* extraParams, const char* jEnd) {
    return std::string(R"(
    #noinline function )") + name + "(double* A, double* B, double* C, i64 nb, " + extraParams +
           R"(double s0) -> void {
        for 0..nb : b {
            i64 o = b * 16;
            for 0..i64(4) : i {
                for 0..)" + jEnd + R"( : j {
                    double s = s0;
                    for 0..i64(4) : k { s = s + A[o + i * 4 + k] * B[o + k * 4 + j]; }
                    C[o + i * 4 + j] = s;
                }
            }
        }
    })";
}

static const std::string kVecLateSrc = "\n    import std;" + blockMm4Fn("mmj", "i64 m, ", "m") +
                                       blockMm4Fn("mmc", "", "i64(4)") + R"(
    #noinline function madd(double s, double a, double b) -> double { return s + a * b; }
    function main() -> int {
        double* A = alloc(8 * 160); double* B = alloc(8 * 160); double* C = alloc(8 * 160);
        double* D = alloc(8 * 160);
        for 0..160 : q { A[q] = double(int(q) % 7 - 3); B[q] = double(int(q) % 5 - 2); }
        int bad = 0;
        for 0..9 : nb {
            for 0..160 : q { C[q] = -1.0; D[q] = -1.0; }
            mmj(A, B, C, i64(nb), 4, 0.5);
            for 0..nb : b { for 0..16 : e {
                i64 i = i64(e) / 4;
                i64 j = i64(e) % 4;
                double s = 0.5;
                for 0..i64(4) : k { s = madd(s, A[i64(b) * 16 + i * 4 + k], B[i64(b) * 16 + k * 4 + j]); }
                D[i64(b) * 16 + i64(e)] = s;
            } }
            for 0..160 : q { if (C[q] != D[q]) { bad += 1; } }
            for 0..160 : q { C[q] = -1.0; }
            mmc(A, B, C, i64(nb), 0.5);
            for 0..160 : q { if (C[q] != D[q]) { bad += 1; } }
        }
        free(A); free(B); free(C); free(D);
        return bad;
    }
)";

TEST_CASE("LoopVec: the late vectorizer widens a row full unrolling exposed", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecLateSrc.c_str(), {"mmj@"}, {});
    if (g_testOptLevel != OptLevel::O2) return;
    std::optional<int64_t> r;
    bool deferred = false;
    for (const LoopVecReport& rep : tracedVecRun(kVecLateSrc, r))
        if (rep.function.rfind("mmc@", 0) == 0 && anyContains(rep.declines, "the late unroll flattens")) deferred = true;
    CHECK(deferred);
}

// An inner loop over a block of systems, inside a loop over rows, inside one over blocks: the
// batched tridiagonal elimination's shape. Its overlap checks pair row pointers that advance
// together (their difference is the arrays' distance, the same on every row) and a row against
// `fl`, which stays put (a difference that moves by the row stride); both are decided once,
// outside the two outer loops, and each entry tests the one flag. Rows are `ld` apart and hold
// `m` systems, so layouts can place `fl` in a gap between rows (the hoisted range test fails,
// every row's own check passes), one element below a row of `d` (row 2's iterations read what
// the one before wrote), and `e` one element below the next row of `d` (so on every row).
static const char* const kVecHoistedChecksSrc = R"(
    import memory;   // bit_cast
    #noinline function rows(double* d, double* e, double* b, double* fl, i64 n, i64 m, i64 ld, i64 sb) -> void {
        i64 s0 = 0;
        while (s0 < m) {
            const i64 s1 = s0 + sb < m ? s0 + sb : m;
            for 0..n - 1 : i {
                const double* di = d +@ i * ld;
                double* dn = d +@ (i + 1) * ld;
                double* ei = e +@ i * ld;
                const double* bi = b +@ i * ld;
                double* bn = b +@ (i + 1) * ld;
                for s0..s1 : s {
                    const double p = di[s];
                    fl[s] = fl[s] == 0.0 && p <= 0.0 ? double(i + 1) : fl[s];
                    const double ev = ei[s];
                    ei[s] = ev / p;
                    dn[s] = dn[s] - ei[s] * ev;
                    bn[s] = bn[s] - bi[s] * ei[s];
                }
            }
            s0 += sb;
        }
    }
    function fill(double* p, i64 k, i64 seed) -> void {
        for 0..k : j { p[j] = double((j * 7 + seed) % 23) - 3.0; }
    }
    function mix(i64 h, double* p, i64 k) -> i64 {
        i64 r = h;
        for 0..k : j { r = r * 31 + i64(bit_cast<u64>(p[j]) >> 11); }
        return r;
    }
    function main() -> int {
        const i64 n = 9;
        const i64 cap = 4096;
        double* buf = alloc(size_t(8 * cap));
        double* e0 = alloc(size_t(8 * cap));
        double* b0 = alloc(size_t(8 * cap));
        double* f0 = alloc(size_t(8 * cap));
        i64 h = 7;
        for 0..5 : layout {
            for 0..3 : w {
                const i64 m = w == 2 ? 32 : 13;
                const i64 ld = 2 * m + 8;
                const i64 sb = w == 0 ? 4 : 8;
                fill(buf, cap, layout + w);
                fill(e0, cap, 3); fill(b0, cap, 5);
                for 0..cap : j { f0[j] = j % 5 == 0 ? 1.0 : 0.0; }
                double* d = buf;
                double* e = e0;
                double* b = b0;
                double* fl = f0;
                if (layout == 1) { fl =@ d +@ (3 * ld + m); }       // in a gap: each row's check passes
                if (layout == 2) { fl =@ d +@ (3 * ld - 1); }       // fl[s] is row 2's dn[s - 1]
                if (layout == 3) { e =@ d +@ (ld - 1); }            // e_i[s] is d_{i+1}[s - 1]: every row
                if (layout == 4) { b =@ d +@ (n * ld + 64); }       // b in the same buffer, apart
                rows(d, e, b, fl, n, m, ld, sb);
                h = mix(h, buf, cap);
                h = mix(h, e0, cap);
                h = mix(h, b0, cap);
                h = mix(h, f0, cap);
            }
        }
        free(buf); free(e0); free(b0); free(f0);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec: overlap checks invariant in the enclosing loops are decided outside them", "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecHoistedChecksSrc, 502862021);
    if (!vecVerdictsApply()) return;
    bool hoisted = false;
    std::string given;
    for (const LoopVecReport& rep : reports) {
        if (rep.function.rfind("rows@", 0) != 0 || rep.verdict == LoopVecVerdict::Decline) continue;
        if (anyContains(rep.notes, "every overlap check decided out of 2 loops")) hoisted = true;
        given += "\n" + describe(rep);
        for (const std::string& n : rep.notes) given += "\n  note: " + n;
    }
    INFO("rows' widened loops:" << given);
    CHECK(hoisted);
}

// svd's transpose_square: a swap of a column's tail with a row's, each row of the outer loop.
// The hoisted check's difference is already computed at the outer preheader, so expanding it
// writes nothing there, and the check written beside it must still reach the mention index the
// widening keeps (PHORM_VERIFY: "LoopVectorize: MentionIndex misses").
TEST_CASE("LoopVec: a hoisted check whose difference is already at the outer preheader is indexed", "[vec][loopvec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const char* src = R"(
        import blas;
        #noinline function transpose(i64 n, double* a, i64 lda) -> void {
            for 0..n - 1 : j { vswap(n - j - 1, a +@ (j + 1 + j * lda), 1, a +@ (j + (j + 1) * lda), lda); }
        }
        function main() -> int {
            double* a = alloc(8 * 16);
            transpose(i64(4), a, i64(4));
            free(a);
            return 0;
        }
    )";
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, src, "transpose");
    REQUIRE(cfg);
    requirePipelineVerifies(rt, *cfg, OptLevel::O2);
}

TEST_CASE("LoopVec V3: one conditional arm widens under a lane mask", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecArmSrc,
                         {"condstore@", "condload@", "condnot@", "condf@", "condi@", "condu@", "twoarms@"},
                         {{"condpoint@", "not one element a lane"}});
}

// More than one conditional arm: if / else storing to different arrays and to one, two ifs
// in a row (their index re-extended in the first arm, a phi the downgrade before the
// vectorizer makes trivial), and a diamond loading in each arm (two masked loads). Trips
// 0..149 against the scalar meaning, and a nested if (its own arm).
static const char* kVecTwoArmsSrc = R"(
    import std;
    #noinline function ifelse_store(int* a, int* b, int* c, int n) -> void {
        for 0..n : i { if (a[i] > 0) { b[i] = a[i]; } else { c[i] = a[i]; } }
    }
    #noinline function two_ifs(int* a, int* b, int* c, int n) -> void {
        for 0..n : i {
            if (a[i] > 3) { b[i] = 1; }
            if (a[i] < -3) { c[i] = 2; }
        }
    }
    #noinline function ifelse_value(double* a, double* b, int n) -> void {
        for 0..n : i {
            double v = a[i];
            if (v > 0.0) { b[i] = v * 2.0; } else { b[i] = v - 1.0; }
        }
    }
    #noinline function ifelse_load(int* a, int* b, int* c, int* d, int n) -> void {
        for 0..n : i { if (a[i] > 0) { b[i] = c[i] + 1; } else { b[i] = d[i] * 2; } }
    }
    #noinline function nested(int* a, int* b, int n) -> void {
        for 0..n : i { if (a[i] > 0) { if (a[i] > 4) { b[i] = 7; } } }
    }
    function main() -> int {
        int* a = alloc(4 * 160); int* b = alloc(4 * 160); int* c = alloc(4 * 160); int* d = alloc(4 * 160);
        double* x = alloc(8 * 160); double* y = alloc(8 * 160);
        int bad = 0;
        for 0..150 : len {
            int n = int(len);
            for 0..160 : k {
                a[k] = int(k * 7 % 13) - 6; b[k] = -100; c[k] = -200; d[k] = int(k) * 3; x[k] = double(a[k]); y[k] = 0.0;
            }
            ifelse_store(a, b, c, n);
            for 0..160 : k {
                int wb = -100; int wc = -200;
                if (k < n) { if (a[k] > 0) { wb = a[k]; } else { wc = a[k]; } }
                if (b[k] != wb || c[k] != wc) { bad += 1; }
            }
            for 0..160 : k { b[k] = 0; c[k] = 0; }
            two_ifs(a, b, c, n);
            for 0..160 : k {
                if (b[k] != (k < n && a[k] > 3 ? 1 : 0)) { bad += 1; }
                if (c[k] != (k < n && a[k] < -3 ? 2 : 0)) { bad += 1; }
            }
            ifelse_value(x, y, n);
            for 0..160 : k {
                double want = k < n ? (x[k] > 0.0 ? x[k] * 2.0 : x[k] - 1.0) : 0.0;
                if (y[k] != want) { bad += 1; }
            }
            for 0..160 : k { c[k] = int(k) + 5; b[k] = -1; }
            ifelse_load(a, b, c, d, n);
            for 0..160 : k {
                int want = k < n ? (a[k] > 0 ? c[k] + 1 : d[k] * 2) : -1;
                if (b[k] != want) { bad += 1; }
            }
            for 0..160 : k { b[k] = 0; }
            nested(a, b, n);
            for 0..160 : k { if (b[k] != (k < n && a[k] > 4 ? 7 : 0)) { bad += 1; } }
        }
        free(a); free(b); free(c); free(d); free(x); free(y);
        return bad;
    }
)";

// A select chain (math's atan picks its reduction point by four nested ternaries) and an && /
// || of FP compares (fmod's window, the specials' guards). Converting one diamond a sweep
// leaves the chain's next one out a two-block arm (the select's block and its merge), and an
// && / || reaches its shared arm from both tests, so that arm has two predecessors and is no
// arm at all: both stay branches the vectorizer declines ("not one straight line"). Each
// against its element function, trips 0..149.
static const char* kVecSelectChainSrc = R"(
    import std;
    #inline function chain1(double a) -> double {
        return a >= 2.4375 ? 4.0 : a >= 1.1875 ? 3.0 : a >= 0.6875 ? 2.0 : a >= 0.4375 ? 1.0 : 0.0;
    }
    #inline function and1(double a) -> double { return a < 1.0 && a > 0.25 ? a : 2.0 * a; }
    #inline function or1(double a) -> double { return a > 3.0 || a < -1.0 ? a * a : a + 0.5; }
    #noinline function chain1_ref(double a) -> double { return chain1(a); }
    #noinline function and1_ref(double a) -> double { return and1(a); }
    #noinline function or1_ref(double a) -> double { return or1(a); }
    #noinline function chain(double* x, double* y, int n) -> void { for 0..n : i { y[i] = chain1(x[i]); } }
    #noinline function andand(double* x, double* y, int n) -> void { for 0..n : i { y[i] = and1(x[i]); } }
    #noinline function oror(double* x, double* y, int n) -> void { for 0..n : i { y[i] = or1(x[i]); } }
    function main() -> int {
        double* x = alloc(8 * 160); double* y = alloc(8 * 160);
        int bad = 0;
        for 0..150 : len {
            const int n = int(len);
            for 0..160 : k { x[k] = double(k % 23) * 0.17 - 0.9; y[k] = -7.0; }
            chain(x, y, n);
            for 0..160 : k { if (y[k] != (k < n ? chain1_ref(x[k]) : -7.0)) { bad += 1; } }
            andand(x, y, n);
            for 0..160 : k { if (y[k] != (k < n ? and1_ref(x[k]) : -7.0)) { bad += 1; } }
            oror(x, y, n);
            for 0..160 : k { if (y[k] != (k < n ? or1_ref(x[k]) : -7.0)) { bad += 1; } }
        }
        free(x); free(y);
        return bad;
    }
)";

TEST_CASE("LoopVec V3: a select chain and an && / || of FP compares widen", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecSelectChainSrc, {"chain@", "andand@", "oror@"}, {});
}

// A struct with padding, returned by an inlined helper and copied between locals (math's
// AsinParts: four doubles and a bool, 40 bytes of which 7 are padding). No access names
// padding, so an SRA that splits a copy only where the partitions tile the range never splits
// one: every copy stays a mem_copy, and the loop declines on "a side-effecting op".
// Against the element function, trips 0..149.
static const char* kVecPaddedStructSrc = R"(
    import std;
    struct Parts { double a; double b; double c; bool big; }
    #inline function parts(double x) -> Parts {
        Parts p;
        p.big = x >= 0.5;
        p.a = p.big ? x * 0.25 : x;
        p.b = p.a * p.a;
        p.c = p.big ? 1.5 : 0.5;
        return p;
    }
    #inline function use1(double x) -> double {
        const Parts p = parts(x);
        return p.big ? p.c - p.b : p.a + p.b * p.c;
    }
    #noinline function use1_ref(double x) -> double { return use1(x); }
    #noinline function padded(double* x, double* y, int n) -> void { for 0..n : i { y[i] = use1(x[i]); } }
    function main() -> int {
        double* x = alloc(8 * 160); double* y = alloc(8 * 160);
        int bad = 0;
        for 0..150 : len {
            const int n = int(len);
            for 0..160 : k { x[k] = double(k % 17) * 0.07; y[k] = -7.0; }
            padded(x, y, n);
            for 0..160 : k { if (y[k] != (k < n ? use1_ref(x[k]) : -7.0)) { bad += 1; } }
        }
        free(x); free(y);
        return bad;
    }
)";

TEST_CASE("LoopVec: a struct with padding copied between locals is split and widens", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecPaddedStructSrc, {"padded@"}, {});
}

// A call in a conditional arm, made a lane at a time: math's slow paths (fmod's out-of-window
// remainder, sin's huge-argument reduction) are pure functions behind a rare test. The arm
// is branched over when no lane takes it, and each lane that does calls on its own element.
// The callee must write no memory a caller sees: `slow` zeroes and fills a local buffer in a
// loop -- frame traffic, which the purity of allocated code (the .pmod's) must not read as a
// write through `lea r9, [rsp + n]` -- while `noisy` writes a global and its loop stays
// scalar. `uniform_other`'s and `constant_other`'s value around the arm is one the loop reads
// nowhere else, so its splat is first asked for when the arm ends, and must not be made in the
// arm the join's other edge skips. The first window takes no lane (the hits are k % 7 == 5),
// so no register still holds an earlier window's splat to hide an undefined value. Against
// the element functions, trips 0..149, the global's total too.
static const char* kVecLaneCallSrc = R"(
    import std;
    #noinline function slow(double x) -> double {
        u64<8> b;
        for 0..8 : i { b[i] = bit_cast<u64>(x) >> u64(8 * i); }
        double s = 0.0;
        for 0..8 : i { s += double(b[i] & u64(255)); }
        return s + x;
    }
    #inline function f1(double x) -> double {
        double v = x * 2.0;
        if (x > 100.0) v = slow(x);
        return v;
    }
    #noinline function f1_ref(double x) -> double { return f1(x); }
    #noinline function lanecall(double* x, double* y, int n) -> void { for 0..n : i { y[i] = f1(x[i]); } }
    #noinline function f2_ref(double x, double c) -> double { return x > 100.0 ? slow(x) : c; }
    #noinline function uniform_other(double* x, double* y, int n, double c) -> void {
        for 0..n : i {
            double v = c;
            if (x[i] > 100.0) v = slow(x[i]);
            y[i] = v;
        }
    }
    #noinline function constant_other(double* x, double* y, int n) -> void {
        for 0..n : i {
            double v = 0.375;
            if (x[i] > 100.0) v = slow(x[i]);
            y[i] = v;
        }
    }
    double g_sink = 0.0;
    #noinline function noisy(double x) -> double { g_sink += x; return x * 3.0; }
    #noinline function impure(double* x, double* y, int n) -> void {
        for 0..n : i {
            double v = x[i];
            if (v > 100.0) v = noisy(v);
            y[i] = v;
        }
    }
    function main() -> int {
        double* x = alloc(8 * 160); double* y = alloc(8 * 160);
        int bad = 0;
        for 0..150 : len {
            const int n = int(len);
            for 0..160 : k { x[k] = k % 7 == 5 ? 1000.0 + double(k) : double(k) * 0.5; y[k] = -7.0; }
            lanecall(x, y, n);
            for 0..160 : k { if (y[k] != (k < n ? f1_ref(x[k]) : -7.0)) { bad += 1; } }
            for 0..160 : k { y[k] = -7.0; }
            uniform_other(x, y, n, 0.25 + double(n));
            for 0..160 : k { if (y[k] != (k < n ? f2_ref(x[k], 0.25 + double(n)) : -7.0)) { bad += 1; } }
            for 0..160 : k { y[k] = -7.0; }
            constant_other(x, y, n);
            for 0..160 : k { if (y[k] != (k < n ? f2_ref(x[k], 0.375) : -7.0)) { bad += 1; } }
            g_sink = 0.0;
            double want = 0.0;
            impure(x, y, n);
            for 0..n : k { if (x[k] > 100.0) { want += x[k]; } }
            for 0..160 : k {
                const double w = k < n ? (x[k] > 100.0 ? x[k] * 3.0 : x[k]) : -7.0;
                if (y[k] != w) { bad += 1; }
            }
            if (g_sink != want) { bad += 1; }
        }
        free(x); free(y);
        return bad;
    }
)";

// A table read whose index counts the bounds a lane's bits reach -- atan's interval, `(b >= K1 ?
// 1 : 0) + (b >= K2 ? 1 : 0) + ..` on a double's bits: each select is of two constants, and
// is a lane only by its compare's flags. A select taken for a lane only when one side is
// lanes would make the read no gather and decline the loop. Against a
// scalar reference, trips 0..149, zeros and a NaN among the inputs.
static const char* kVecCountedIndexSrc = R"(
    import std;
    const double<4> TBL = [0.25, 0.5, 2.0, 4.0];
    #inline function scaled(double x) -> double {
        const u64 b = bit_cast<u64>(x);
        const u64 id = (b >= u64(0x3FF0000000000000) ? u64(1) : u64(0))
                     + (b >= u64(0x4000000000000000) ? u64(1) : u64(0))
                     + (b >= u64(0x4010000000000000) ? u64(1) : u64(0));
        return x * TBL[id];
    }
    #noinline function scaled_ref(double x) -> double { return scaled(x); }
    #noinline function counted(double* x, double* y, int n) -> void { for 0..n : i { y[i] = scaled(x[i]); } }
    function main() -> int {
        double* x = alloc(8 * 160); double* y = alloc(8 * 160);
        int bad = 0;
        for 0..150 : len {
            const int n = int(len);
            for 0..160 : k { x[k] = k % 11 == 4 ? 0.0 : double(k) * 0.0625; y[k] = -7.0; }
            x[7] = 0.0 / 0.0;
            counted(x, y, n);
            for 0..160 : k {
                const double w = k < n ? scaled_ref(x[k]) : -7.0;
                if (y[k] != w && !(y[k] != y[k] && w != w)) { bad += 1; }
            }
        }
        free(x); free(y);
        return bad;
    }
)";

TEST_CASE("LoopVec: a table read at an index counted from lane compares widens", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecCountedIndexSrc, {"counted@"}, {});
}

TEST_CASE("LoopVec: a pure call in a conditional arm is made a lane at a time", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecLaneCallSrc, {"lanecall@", "uniform_other@", "constant_other@"},
                         {{"impure@", "a callee that may write memory"}});
}

TEST_CASE("LoopVec V3: if / else and consecutive ifs widen, an arm per lane mask", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecTwoArmsSrc, {"ifelse_store@", "two_ifs@", "ifelse_value@", "ifelse_load@", "nested@"},
                         {});
}

// Nested arms: a triangle or diamond inside an arm is its own
// arm, its lanes its compare's within its parent's. `nest_store`'s inner test does not imply the
// outer one, so a masked store that read the inner compare alone would write lanes the outer
// test rules out; `two_in` has two ifs in a row in one arm, the first's meeting block the
// second's branch and the second meeting where the arm does. `chain_val` is math's atan shape: an else-if chain of divides, each arm big
// enough to be branched over, its values merged at every nested join. `deep` nests three
// triangles. The first 40 elements take one path in every lane, so each branch around an arm
// runs both ways. Each against its element function, trips 0..149.
static const char* kVecNestedArmsSrc = R"(
    import std;
    #noinline function nest_store(int* a, int* b, int n) -> void {
        for 0..n : i { if (a[i] > 0) { if (a[i] < 4) { b[i] = 7; } else { b[i] = 9; } } }
    }
    #noinline function two_in(int* a, int* b, int* c, int n) -> void {
        for 0..n : i { if (a[i] > -3) { if (a[i] > 2) { b[i] = 5; } if (a[i] < 1) { c[i] = 6; } } }
    }
    #inline function chain1(double a) -> double {
        double t = a;
        double h = 0.0;
        if (a >= 2.0) {
            t = -1.0 / a;
            t = fma(t, t * 0.5, t) * 1.25 + t * t;
            h = 1.5;
        } else if (a >= 1.0) {
            t = (a - 1.0) / (a + 1.0);
            t = fma(t, t * 0.25, t) * 1.5 - t * t;
            h = 0.75;
        } else if (a >= 0.5) {
            t = (a - 0.5) / fma(0.5, a, 1.0);
            t = fma(t, t * 0.125, t) * 1.75 + t * t * t;
            h = 0.25;
        }
        return h + t * 3.0;
    }
    #noinline function chain_ref(double a) -> double { return chain1(a); }
    #noinline function chain_val(double* x, double* y, int n) -> void { for 0..n : i { y[i] = chain1(x[i]); } }
    #inline function deep1(double v) -> double {
        double y = v;
        if (v > 0.0) {
            y = v * 2.0;
            if (v > 1.0) {
                y = y + 1.0;
                if (v > 2.0) { y = y * y; }
            }
        }
        return y;
    }
    #noinline function deep_ref(double v) -> double { return deep1(v); }
    #noinline function deep(double* x, double* y, int n) -> void { for 0..n : i { y[i] = deep1(x[i]); } }
    function main() -> int {
        int* a = alloc(4 * 160); int* b = alloc(4 * 160); int* c = alloc(4 * 160);
        double* x = alloc(8 * 160); double* y = alloc(8 * 160);
        int bad = 0;
        for 0..150 : len {
            const int n = int(len);
            for 0..160 : k {
                a[k] = k < 40 ? 2 : int(k * 7 % 13) - 6;
                b[k] = -100;
                c[k] = -200;
                x[k] = k < 40 ? 3.0 : (double(k % 37) - 9.0) * 0.125;
                y[k] = -7.0;
            }
            nest_store(a, b, n);
            for 0..160 : k {
                const int w = k < n && a[k] > 0 ? (a[k] < 4 ? 7 : 9) : -100;
                if (b[k] != w) { bad += 1; }
            }
            for 0..160 : k { b[k] = -100; }
            two_in(a, b, c, n);
            for 0..160 : k {
                const bool inside = k < n && a[k] > -3;
                if (b[k] != (inside && a[k] > 2 ? 5 : -100)) { bad += 1; }
                if (c[k] != (inside && a[k] < 1 ? 6 : -200)) { bad += 1; }
            }
            chain_val(x, y, n);
            for 0..160 : k {
                if (bit_cast<u64>(y[k]) != bit_cast<u64>(k < n ? chain_ref(x[k]) : -7.0)) { bad += 1; }
            }
            for 0..160 : k { y[k] = -7.0; }
            deep(x, y, n);
            for 0..160 : k {
                if (bit_cast<u64>(y[k]) != bit_cast<u64>(k < n ? deep_ref(x[k]) : -7.0)) { bad += 1; }
            }
        }
        free(a); free(b); free(c); free(x); free(y);
        return bad;
    }
)";

TEST_CASE("LoopVec V3: nested arms widen with each arm's lanes within its parent's", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecNestedArmsSrc, {"nest_store@", "two_in@", "chain_val@", "deep@"}, {});
}

// The same arms at 512 bits: their lanes are k registers -- compares
// into k, the arms' stores and loads masked by k, merges VBLENDM, a branched-over arm's test
// KORTEST, an if-converted select's VCMPSD / VBLENDVPD as VCMPPD k / VBLENDMPD -- and nothing of
// AVX2's vector masks (VMASKMOV, a ymm VBLENDV, VPMOVMSKB) is left. The
// program's own check (each element against its function, trips 0..149) runs as well.
TEST_CASE("LoopVec: nested arms at 512 bits run on k masks", "[vec][loopvec][exec][zmm]") {
    if (!runsAtVectorBits(512)) return;
    const std::string all = asmOfZeroExit(kVecNestedArmsSrc);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    for (const char* name : {"nest_store@", "two_in@", "chain_val@", "deep@"}) {
        const std::string fn = functionAsm(all, name);
        INFO(fn);
        REQUIRE(fn.find("vec.body") != std::string::npos);
        CHECK(fn.find("zmm") != std::string::npos);
        CHECK((fn.find("vpcmpd k") != std::string::npos || fn.find("vcmppd k") != std::string::npos));
        // No 256-bit vector at all (the scalar remainder's own selects are xmm VBLENDVs).
        CHECK(fn.find("ymm") == std::string::npos);
        CHECK(fn.find("vmaskmov") == std::string::npos);
        CHECK(fn.find("vpmaskmov") == std::string::npos);
        CHECK(fn.find("vpmovmskb") == std::string::npos);
    }
    // The stores in nest_store's and two_in's arms are k-masked; chain_val's arms are branched
    // over when no lane takes them, and its joins merge with VBLENDMPD.
    CHECK(functionAsm(all, "nest_store@").find("]{k") != std::string::npos);
    CHECK(functionAsm(all, "two_in@").find("]{k") != std::string::npos);
    const std::string chain = functionAsm(all, "chain_val@");
    CHECK(chain.find("kortest") != std::string::npos);
    CHECK(chain.find("vblendmpd zmm") != std::string::npos);
}

// The same with no arm branched over: every merge is a blend in the one straight line, and a
// nested meeting block holding only its phis has no instruction of its own to merge before --
// its blend must not wait for the body's end, after the arms that read it (math's atan(float)
// buffer form: "single-def ... does not dominate this use").
TEST_CASE("LoopVec V3: nested arms widen with no arm branched over (needs PHORM_LOOP_VECTORIZE_ARM_SKIP=0)",
          "[.loop-vectorize-arm-skip-zero]") {
    requireLegFlag("loop-vectorize-arm-skip", 0, "loop-vectorize-arm-skip-zero");
    checkLoopVecVerdicts(kVecNestedArmsSrc, {"nest_store@", "two_in@", "chain_val@", "deep@"}, {});
}

// Arm merging: `tails` is acos's shape, three tails behind an
// else-if chain computing one tree on different constants and a sign -- the inner two sunk into
// one tree by SelectSink, which the outer arms then share with the first; `diam` a diamond of
// two fused tails, which SelectSink alone makes one tree; `unlike` a diamond whose arms are
// different trees (predicated, no merge). Each against its element function, trips
// 0..149, the first 40 elements in one arm.
static const char* kVecSiblingMergeSrc = R"(
    import std;
    #inline function tails1(double x) -> double {
        const double ax = fabs(x);
        const double t = ax * 0.5 + 0.125;
        const double sgn = copysign(1.0, x);
        double v = 0.0;
        if (ax < 0.5) {
            v = (1.5 - sgn * t) * 3.0 + t;
        } else if (x < 0.0) {
            v = (3.25 - 1.75 * t) * 3.0 + t;
        } else {
            v = (0.25 - -1.25 * t) * 3.0 + t;
        }
        return v;
    }
    #noinline function tails_ref(double x) -> double { return tails1(x); }
    #noinline function tails(double* x, double* y, int n) -> void { for 0..n : i { y[i] = tails1(x[i]); } }
    #inline function diam1(double x) -> double {
        double v = 0.0;
        if (x > 1.0) { v = fma(x, 0.75, 2.5) * x; } else { v = fma(x, -1.25, 0.5) * x; }
        return v;
    }
    #noinline function diam_ref(double x) -> double { return diam1(x); }
    #noinline function diam(double* x, double* y, int n) -> void { for 0..n : i { y[i] = diam1(x[i]); } }
    #inline function unlike1(double x) -> double {
        double v = 0.0;
        if (x > 1.0) { v = x * x + 1.0; } else { v = sqrt(fabs(x)) - 0.5; }
        return v;
    }
    #noinline function unlike_ref(double x) -> double { return unlike1(x); }
    #noinline function unlike(double* x, double* y, int n) -> void { for 0..n : i { y[i] = unlike1(x[i]); } }
    function main() -> int {
        double* x = alloc(8 * 160); double* y = alloc(8 * 160);
        int bad = 0;
        for 0..150 : len {
            const int n = int(len);
            for 0..160 : k { x[k] = k < 40 ? 0.25 : (double(k % 37) - 18.0) * 0.0625; y[k] = -7.0; }
            tails(x, y, n);
            for 0..160 : k {
                if (bit_cast<u64>(y[k]) != bit_cast<u64>(k < n ? tails_ref(x[k]) : -7.0)) { bad += 1; }
            }
            for 0..160 : k { y[k] = -7.0; x[k] = k < 40 ? 3.0 : (double(k % 29) - 9.0) * 0.25; }
            diam(x, y, n);
            for 0..160 : k {
                if (bit_cast<u64>(y[k]) != bit_cast<u64>(k < n ? diam_ref(x[k]) : -7.0)) { bad += 1; }
            }
            for 0..160 : k { y[k] = -7.0; }
            unlike(x, y, n);
            for 0..160 : k {
                if (bit_cast<u64>(y[k]) != bit_cast<u64>(k < n ? unlike_ref(x[k]) : -7.0)) { bad += 1; }
            }
        }
        free(x); free(y);
        return bad;
    }
)";

TEST_CASE("LoopVec V3: sibling arms of one tree merge into one", "[vec][loopvec]") {
    checkLoopVecNotes(kVecSiblingMergeSrc, {"tails@", "diam@", "unlike@"}, {}, {{"tails@", "merged into one tree"}});
}

// A value the arms' meeting block merges, a table read under an arm, a branch on a double's
// bits: math's exp / log shape. `merged` merges a diamond's values (one arm small, the other
// branched over); `tabled` reads a const
// table at the bits' low bits under an integer test of the bits against a 64-bit constant (a
// uniform operand), with a ternary in the arm (an arm of several blocks) and enough work that
// the arm is branched over when no lane takes it -- the first 40 elements take it in no lane,
// later vectors in some or all; `tabledf` is that over floats computed in double (a merge of
// four floats), its test against an immediate; `outside` computes an index past the table in
// every lane its arm does not run -- the gather is masked by the arm's lanes, so those read
// nothing. Each against its element function
// called one element at a time, trips 0..149.
static const char* kVecArmMergeSrc = R"(
    import std;
    const double<8> TBL = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5];
    #inline function merge1(double v) -> double {
        double y = 0.0;
        if (v > 3.0) {
            y = (v * 2.0 - 1.5) * (v + 0.25);
        } else {
            const double w = v * v - 0.5;
            const double z = (w * v + 2.0) * (w - v);
            y = (z * w - v * 3.0) * (z + 1.25) - w * 0.75;
        }
        return y;
    }
    #inline function table1(double v) -> double {
        const u64 u = bit_cast<u64>(v);
        double y = v;
        if (u - u64(0x4000000000000000) < u64(0x0010000000000000)) {   // v in [2, 4)
            double t = TBL[u & 7] * v + 1.0;
            t = t > 20.0 ? 20.0 : t;
            y = t * t - v * 3.0 + TBL[(u >> 3) & 7];
        }
        return y;
    }
    #inline function table1f(float f) -> float {
        const double v = double(f);
        const u64 u = bit_cast<u64>(v);
        float y = f;
        if ((u >> 52) - u64(1024) < u64(1)) {                           // v in [2, 4)
            double t = TBL[u & 7] * v + 1.0;
            t = t > 20.0 ? 20.0 : t;
            y = float(t * t - v * 3.0 + TBL[(u >> 3) & 7]);
        }
        return y;
    }
    #inline function outside1(double v) -> double {
        const u64 k = bit_cast<u64>(v) & 15;
        double y = v;
        if (k < 8) { y = TBL[k] * v; }
        return y;
    }
    #noinline function merge1_ref(double v) -> double { return merge1(v); }
    #noinline function table1_ref(double v) -> double { return table1(v); }
    #noinline function table1f_ref(float v) -> float { return table1f(v); }
    #noinline function outside1_ref(double v) -> double { return outside1(v); }
    #noinline function merged(double* a, double* b, int n) -> void { for 0..n : i { b[i] = merge1(a[i]); } }
    #noinline function tabled(double* a, double* b, int n) -> void { for 0..n : i { b[i] = table1(a[i]); } }
    #noinline function tabledf(float* a, float* b, int n) -> void { for 0..n : i { b[i] = table1f(a[i]); } }
    #noinline function outside(double* a, double* b, int n) -> void { for 0..n : i { b[i] = outside1(a[i]); } }
    function main() -> int {
        double* x = alloc(8 * 160); double* y = alloc(8 * 160);
        float* xf = alloc(4 * 160); float* yf = alloc(4 * 160);
        for 0..160 : k { x[k] = double(k) * 0.05; xf[k] = float(x[k]); }
        int bad = 0;
        for 0..150 : len {
            const int n = int(len);
            for 0..160 : k { y[k] = -9.0; }
            merged(x, y, n);
            for 0..160 : k { if (y[k] != (k < n ? merge1_ref(x[k]) : -9.0)) { bad += 1; } }
            for 0..160 : k { y[k] = -9.0; }
            tabled(x, y, n);
            for 0..160 : k { if (y[k] != (k < n ? table1_ref(x[k]) : -9.0)) { bad += 1; } }
            for 0..160 : k { yf[k] = float(-9.0); }
            tabledf(xf, yf, n);
            for 0..160 : k { if (yf[k] != (k < n ? table1f_ref(xf[k]) : float(-9.0))) { bad += 1; } }
            for 0..160 : k { y[k] = -9.0; }
            outside(x, y, n);
            for 0..160 : k { if (y[k] != (k < n ? outside1_ref(x[k]) : -9.0)) { bad += 1; } }
        }
        free(x); free(y); free(xf); free(yf);
        return bad;
    }
)";

TEST_CASE("LoopVec V3: merged values, table reads and bit-lane branches widen, big arms branched over",
          "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecArmMergeSrc, {"merged@", "tabled@", "tabledf@", "outside@"}, {});
}

// A vector loop's constant folded into its one reader as a 32-byte pool entry
// (fp-pool-operands): `ramp`'s i32 lane step, beside 8-byte entries for its scalar
// broadcasts. The emitter re-emits a function until its branches settle, and the vector
// pool's labels must start each round afresh with the scalar pool's: kept across one, a
// scalar broadcast reads the step's entry (0x100000000 for 0.25) and every x comes out wrong
// under the JIT. Trips 0..63 against a scalar element function.
static const char* kVecPoolOperandSrc = R"(
    import std;
    #noinline function ramp_ref(int i) -> double { return double(i) * 0.25 - 1.0; }
    #noinline function ramp(double* x, int n) -> void { for 0..n : i { x[i] = double(i) * 0.25 - 1.0; } }
    function main() -> int {
        double* x = alloc(8 * 64);
        int bad = 0;
        for 0..64 : len {
            for 0..64 : k { x[k] = -9.0; }
            ramp(x, int(len));
            for 0..64 : k { if (x[k] != (k < len ? ramp_ref(int(k)) : -9.0)) { bad += 1; } }
        }
        free(x);
        return bad;
    }
)";

TEST_CASE("LoopVec: a constant folded into its reader reads its own pool entry", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecPoolOperandSrc, {"ramp@"}, {});
}

// A blend's mask is an XMM source too (VBLENDVPD's rs3): math's exp over passes, cold-arm
// lanes (800, -800, a NaN, 709.9) mixed into vectors that take both arms. When the allocator
// resolves a register cycle into the cold arm that carries the hot lanes' mask, a mask missing
// from the blend's XMM uses lets Peephole's copy-propagation take its register for dead at the
// cycle's end and drop the mask's reload: the cold lanes read the hot formula. The kernel is
// math_fn.exp_f64's, its checksum loop included, which the allocation meeting the cycle needs.
// Each element against the scalar exp.
static const char* kVecBlendMaskSrc = R"(
    import std;
    import math;
    #noinline function exp1(double v) -> double { return exp(v); }
    #noinline function passes(const double* x, double* y, int n, int iters) -> i64 {
        for 0..iters : t {
            const double d = double(t) * 0.0009765625;
            for 0..n : i { y[i] = exp(x[i] + d); }
        }
        i64 acc = i64(0);
        for 0..n : i { acc += i64(floor(y[i] * 16.0 + 0.5)); }
        return acc;
    }
    function main() -> int {
        const int n = 256;
        double* x = alloc(8 * 256); double* y = alloc(8 * 256);
        for 0..n : i { x[i] = double(i) * 0.078125 - 10.0; }
        x[5] = 800.0; x[100] = -800.0; x[150] = bit_cast<double>(u64(0x7FF8000000000000)); x[201] = 709.9;
        passes(x, y, n, 3);
        const double d = 2.0 * 0.0009765625;
        int bad = 0;
        for 0..n : i { if (bit_cast<u64>(y[i]) != bit_cast<u64>(exp1(x[i] + d))) bad += 1; }
        free(x); free(y);
        return bad;
    }
)";

TEST_CASE("LoopVec V3: a blend's mask stays live across the copies before it", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecBlendMaskSrc, {"passes@"}, {});
}

// A struct built in the loop and passed by value to two inlined callees, one of them a
// branch's condition: each binding copies it whole into a parameter slot. An SRA that takes
// any other copy of the struct as a reason to leave its partitions for a later round lets the
// two copies keep each other from being split, and the struct stays in memory and the loop
// scalar. math's exp takes this shape with its fast-window test. Each element against the
// scalar computation.
static const char* kVecStructArgsSrc = R"(
    import std;
    struct P { double r; u64 a; u64 j; }
    #inline function mk(double x) -> P { P v; v.r = x * 2.0; v.a = bit_cast<u64>(x); v.j = v.a & 7; return v; }
    #inline function fast(P v) -> bool { return v.a - u64(0x3FF0000000000000) < u64(0x0010000000000000); }
    #inline function tail(P v) -> double { return v.r * 3.0 + bit_cast<double>(v.j | u64(0x3FF0000000000000)); }
    #inline function slow(double x) -> double {
        const double c = x > 10.0 ? 10.0 : x;
        const P v = mk(c);
        return tail(v) * 0.5;
    }
    #inline function g(double x) -> double {
        const P v = mk(x);
        if (fast(v)) { return tail(v); }
        return slow(x);
    }
    #noinline function f(const double* x, double* y, int n) -> void { for 0..n : i { y[i] = g(x[i]); } }
    #noinline function g1(double x) -> double { return g(x); }
    function main() -> int {
        const int n = 64;
        double* x = alloc(8 * 64); double* y = alloc(8 * 64);
        for 0..n : i { x[i] = double(i) * 0.25 - 4.0; }
        f(x, y, n);
        int bad = 0;
        for 0..n : i { if (bit_cast<u64>(y[i]) != bit_cast<u64>(g1(x[i]))) bad += 1; }
        free(x); free(y);
        return bad;
    }
)";

// An unsigned `t < 2^k` branch (math's exp fast window): the arm of the lanes at or past 2^k
// is entered behind one vptest of t's upper bits, its lane mask made inside it for its blend;
// the other arm is not branched over. Both orders -- the window's arm first (inside) and the
// outside one first -- with lanes of both kinds in one vector, each element against scalar.
static const char* kVecWindowSrc = R"(
    import std;
    // Arms past loop-vectorize-arm-skip's 8 instructions, so the outside one is branched over.
    #inline function inside(double x) -> double { return ((((x * 3.0 + 1.0) * x - 2.0) * x + 0.5) * x - 4.0) * x + 9.0; }
    #inline function outside(double x) -> double { return ((((x * x - 7.0) * x + 3.0) * x - 0.25) * x + 6.0) * x - 1.0; }
    #inline function win(double x) -> bool { return bit_cast<u64>(x) - u64(0x3FF0000000000000) < u64(131072); }
    #inline function first(double x) -> double { if (win(x)) { return inside(x); } return outside(x); }
    #inline function second(double x) -> double {
        if (bit_cast<u64>(x) - u64(0x3FF0000000000000) >= u64(131072)) { return outside(x); }
        return inside(x);
    }
    // A bound past imm32 (log's window, 2^62), compared from a register.
    #inline function third(double x) -> double {
        if (bit_cast<u64>(x) - u64(0x2000000000000000) < u64(0x4000000000000000)) { return inside(x); }
        return outside(x);
    }
    #noinline function f1(const double* x, double* y, int n) -> void { for 0..n : i { y[i] = first(x[i]); } }
    #noinline function f2(const double* x, double* y, int n) -> void { for 0..n : i { y[i] = second(x[i]); } }
    #noinline function f3(const double* x, double* y, int n) -> void { for 0..n : i { y[i] = third(x[i]); } }
    #noinline function s1(double x) -> double { return first(x); }
    #noinline function s2(double x) -> double { return second(x); }
    #noinline function s3(double x) -> double { return third(x); }
    function main() -> int {
        const int n = 64;
        double* x = alloc(8 * 64); double* y = alloc(8 * 64); double* z = alloc(8 * 64);
        double* w = alloc(8 * 64);
        for 0..n : i {   // 1 + a few ulps: inside; every third element far outside (and 1e300 past 2^513)
            x[i] = bit_cast<double>(u64(0x3FF0000000000000) + u64(i) * u64(1000));
            if (i % 3 == 1) { x[i] = double(i) + 5.5; }
            if (i % 5 == 2) { x[i] = 1.0e300; }
        }
        f1(x, y, n); f2(x, z, n); f3(x, w, n);
        int bad = 0;
        for 0..n : i {
            if (bit_cast<u64>(y[i]) != bit_cast<u64>(s1(x[i]))) bad += 1;
            if (bit_cast<u64>(z[i]) != bit_cast<u64>(s2(x[i]))) bad += 1;
            if (bit_cast<u64>(w[i]) != bit_cast<u64>(s3(x[i]))) bad += 1;
        }
        free(x); free(y); free(z); free(w);
        return bad;
    }
)";

// Two selects on one condition inside an arm, one of them a double's bits (math's log outside
// its fast window: a subnormal scaled by 2^52, the shift beside it). Merged into one diamond
// with a `movq` from the product back to an integer in each side, which if-conversion must not
// take for unhoistable work: kept as a branch, it is an arm inside an arm and the loop stays
// scalar.
// Each element against scalar.
static const char* kVecArmSelectsSrc = R"(
    import std;
    #inline function cold(double x) -> double {
        const u64 u = bit_cast<u64>(x);
        const bool small = u < u64(0x0010000000000000);
        const u64 xs = bit_cast<u64>(x * bit_cast<double>(small ? u64(0x4330000000000000) : u64(0x3FF0000000000000)));
        const double k = bit_cast<double>(small ? u64(0x404A000000000000) : u64(0));
        return bit_cast<double>(xs) - k;
    }
    #inline function g(double x) -> double {
        if (bit_cast<u64>(x) - u64(0x3FF0000000000000) < u64(131072)) { return x * 2.0; }
        return cold(x);
    }
    #noinline function f(const double* x, double* y, int n) -> void { for 0..n : i { y[i] = g(x[i]); } }
    #noinline function g1(double x) -> double { return g(x); }
    function main() -> int {
        const int n = 64;
        double* x = alloc(8 * 64); double* y = alloc(8 * 64);
        for 0..n : i { x[i] = i % 4 == 0 ? double(i) * 1.0e-310 : bit_cast<double>(u64(0x3FF0000000000000) + u64(i)); }
        f(x, y, n);
        int bad = 0;
        for 0..n : i { if (bit_cast<u64>(y[i]) != bit_cast<u64>(g1(x[i]))) bad += 1; }
        free(x); free(y);
        return bad;
    }
)";

// A float loop's bit lanes compared and selected on (math's f32 log outside its window: the
// subnormal scale picked by an unsigned compare of the bits). Lane masks and blends built at
// the INTEGER loops' width, which a float loop does not set, are qword compares, a qword sign
// flip and vblendvpd on dword lanes, so a subnormal's lane takes the normal side. Each
// element against scalar, with an arithmetic shift of the bits as i32 beside it.
static const char* kVecF32BitSelectSrc = R"(
    import std;
    #inline function sel(float v) -> float {
        const u32 u = bit_cast<u32>(v);
        const bool normal = u - u32(0x00800000) < u32(0x7F000000);
        return bit_cast<float>(normal ? u32(0x3F800000) : u32(0x4B000000));
    }
    #inline function sar(float v) -> float {
        const u32 k = bit_cast<u32>(v) - u32(0x4B400000);
        return bit_cast<float>((u32(i32(k) >> 1) << 23) + u32(0x3F800000));
    }
    #noinline function fl(const float* x, float* y, int n) -> void { for 0..n : i { y[i] = sel(x[i]); } }
    #noinline function fs(const float* x, float* y, int n) -> void { for 0..n : i { y[i] = sar(x[i]); } }
    #noinline function s1(float v) -> float { return sel(v); }
    #noinline function s2(float v) -> float { return sar(v); }
    function main() -> int {
        const int n = 64;
        float* x = alloc(4 * 64); float* y = alloc(4 * 64);
        int bad = 0;
        for 0..n : i { x[i] = i % 2 == 0 ? float(i) + 1.0f : bit_cast<float>(u32(i)); }
        fl(x, y, n);
        for 0..n : i { if (bit_cast<u32>(y[i]) != bit_cast<u32>(s1(x[i]))) bad += 1; }
        for 0..n : i { x[i] = bit_cast<float>(u32(0x4B400000) + u32(i * 5) - u32(150)); }
        fs(x, y, n);
        for 0..n : i { if (bit_cast<u32>(y[i]) != bit_cast<u32>(s2(x[i]))) bad += 1; }
        free(x); free(y);
        return bad;
    }
)";

// A float loop reading an 8-entry const table at its lanes' bits (math's exp_t8 / log_t8):
// one vpermd of the table, loaded into a register before the loop, where a gather would take
// eight loads a vector. A float table and a u32 one read as bits, and both at an index a struct
// field carries (exp_t8's, which arrives through a u32's zero extension). A 4-entry table at an
// index masked below 4 is no register's worth from element 0: a dword gather (exp_t128's and
// log_t128's tables), which the loop's float stores cannot meet -- the table is const.
static const char* kVecTablePermSrc = R"(
    import std;
    const float<8> TF = [0.5f, 1.25f, -3.0f, 7.5f, 0.125f, -0.75f, 2.0f, 9.0f];
    const u32<8> TU = [u32(3), u32(0x100), u32(7), u32(0x8000), u32(1), u32(0x40), u32(5), u32(0x2000)];
    const u32<4> T4 = [u32(1), u32(2), u32(3), u32(4)];
    #inline function pf(float v) -> float { return v + TF[(bit_cast<u32>(v) >> 20) & u32(7)]; }
    #inline function pu(float v) -> float {
        const u32 u = bit_cast<u32>(v);
        return bit_cast<float>(u + TU[u & u32(7)]);
    }
    #inline function p4(float v) -> float {
        const u32 u = bit_cast<u32>(v);
        return bit_cast<float>(u + T4[u & u32(3)]);
    }
    struct PZ { float r; u32 zb; }
    #inline function pzof(float v) -> PZ {
        PZ q;
        q.r = v * 0.5f;
        q.zb = bit_cast<u32>(v * 3.0f);
        return q;
    }
    #inline function pz(float v) -> float {
        const PZ q = pzof(v);
        return q.r + TF[q.zb & u32(7)] * bit_cast<float>(TU[q.zb & u32(7)] + u32(0x3F800000));
    }
    #noinline function tf(const float* x, float* y, int n) -> void { for 0..n : i { y[i] = pf(x[i]); } }
    #noinline function tu(const float* x, float* y, int n) -> void { for 0..n : i { y[i] = pu(x[i]); } }
    #noinline function t4(const float* x, float* y, int n) -> void { for 0..n : i { y[i] = p4(x[i]); } }
    #noinline function tz(const float* x, float* y, int n) -> void { for 0..n : i { y[i] = pz(x[i]); } }
    #noinline function s1(float v) -> float { return pf(v); }
    #noinline function s2(float v) -> float { return pu(v); }
    #noinline function s3(float v) -> float { return p4(v); }
    #noinline function s4(float v) -> float { return pz(v); }
    function main() -> int {
        const int n = 64;
        float* x = alloc(4 * 64); float* y = alloc(4 * 64);
        int bad = 0;
        for 0..n : i { x[i] = float(i) * 0.37f - 5.0f; }
        tf(x, y, n);
        for 0..n : i { if (bit_cast<u32>(y[i]) != bit_cast<u32>(s1(x[i]))) bad += 1; }
        tu(x, y, n);
        for 0..n : i { if (bit_cast<u32>(y[i]) != bit_cast<u32>(s2(x[i]))) bad += 1; }
        t4(x, y, n);
        for 0..n : i { if (bit_cast<u32>(y[i]) != bit_cast<u32>(s3(x[i]))) bad += 1; }
        tz(x, y, n);
        for 0..n : i { if (bit_cast<u32>(y[i]) != bit_cast<u32>(s4(x[i]))) bad += 1; }
        free(x); free(y);
        return bad;
    }
)";

TEST_CASE("LoopVec V3: a float loop's 8-entry table read is one vpermd, a larger one a gather", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecTablePermSrc, {"tf@", "tu@", "tz@", "t4@"}, {});
}

// At 512 bits the permute's memory operand would read 64 bytes of a 32-byte table: the table is
// loaded once into a register (as a ymm, its upper half zero) and VPERMD zmm reads it there.
TEST_CASE("LoopVec: an 8-entry table permute at 512 bits reads its table from a register", "[vec][loopvec][zmm]") {
    if (!runsAtVectorBits(512) || g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(kVecTablePermSrc);
    for (const char* fn : { "tf@", "tu@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << "\n" << body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "  vpermd zmm") >= 1);
        // No permute names memory: each one's operands are registers.
        size_t at = 0;
        while ((at = body.find("vpermd ", at)) != std::string::npos) {
            const std::string line = body.substr(at, body.find('\n', at) - at);
            CHECK(line.find('[') == std::string::npos);
            ++at;
        }
    }
}

// The same tables at an index widened AFTER its mask -- `i64(bits & u32(7))` zero-extends,
// `i64(int(v * 2) & 7)` sign-extends a value the mask keeps in [0, 7] -- read under an arm's
// condition (powf's cascade: its stages' reads follow an early return), so each read must be a
// permute, or a gather proved inside the table, to run in every lane.
static const char* kVecTablePermExtSrc = R"(
    import std;
    const float<8> TF = [0.5f, 1.25f, -3.0f, 7.5f, 0.125f, -0.75f, 2.0f, 9.0f];
    #inline function pe(float v) -> float {
        if (!(v < 20.0f)) return v;
        const i64 a = i64((bit_cast<u32>(v) >> 20) & u32(7));
        const i64 b = i64(int(v * 2.0f) & 7);
        return v + TF[a] * TF[b];
    }
    #noinline function te(const float* x, float* y, int n) -> void { for 0..n : i { y[i] = pe(x[i]); } }
    #noinline function se(float v) -> float { return pe(v); }
    function main() -> int {
        const int n = 64;
        float* x = alloc(4 * 64); float* y = alloc(4 * 64);
        int bad = 0;
        for 0..n : i { x[i] = float(i) * 0.43f - 6.0f; }
        te(x, y, n);
        for 0..n : i { if (bit_cast<u32>(y[i]) != bit_cast<u32>(se(x[i]))) bad += 1; }
        free(x); free(y);
        return bad;
    }
)";

TEST_CASE("LoopVec V3: an 8-entry table read at an index widened after its mask is a permute under an arm",
          "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecTablePermExtSrc, {"te@"}, {});
}

// Two branched-over regions, one inside the other: each join takes zero from the edge around
// its region. An inner region's zero made at its end, inside the outer region, leaves the edge
// around the inner one no definition of it (strict-ssa-undef, from Ssa::LoopVectorize on),
// though the program may still run right by its registers' luck. powf's cascade (its early
// returns) has this shape.
static const char* kVecNestedArmJoinSrc = R"(
    import std;
    #inline function f(float v) -> float {
        float r = v;
        if (v < 50.0f) {
            float a = fma(v, 1.5f, 0.25f) * (v + 2.0f) - fma(v, v, -0.5f) * 0.125f + v * 0.75f;
            if (a < 30.0f) { a = fma(a, 0.5f, v) * (a - 1.0f) + a * a * 0.0625f - v * (a + 3.0f); }
            r = a * 0.5f + v;
        }
        return r;
    }
    #noinline function tf(const float* x, float* y, int n) -> void { for 0..n : i { y[i] = f(x[i]); } }
    #noinline function sf(float v) -> float { return f(v); }
    function main() -> int {
        const int n = 64;
        float* x = alloc(4 * 64); float* y = alloc(4 * 64);
        int bad = 0;
        for 0..n : i { x[i] = float(i) * 1.1f - 10.0f; }
        tf(x, y, n);
        for 0..n : i { if (bit_cast<u32>(y[i]) != bit_cast<u32>(sf(x[i]))) bad += 1; }
        free(x); free(y);
        return bad;
    }
)";

// math's f64 atan2 loop, widened in its charging version (an actor's: the reduction check's call
// in the loop): its regions' joins take zeros the spiller rematerializes, each right before its
// phi's isolation copy in a split edge, so each dies at its copy and the next one may take its
// colour. Folded by phi destruction into the edge's parallel copies at the block's end, those
// copies read all three zeros there in one register (independent-overlap).
static const char* kVecAtan2LoopSrc = R"(
    import std;
    import math_array;
    const int N = 64;
    double<64> g_x;
    double<64> g_y;
    double<64> g_o;
    int g_done = 0;
    actor worker() {
        atan2(i64(N), &g_y[0], &g_x[0], &g_o[0]);
        g_done = 1;
    }
    function main() -> int {
        int bad = 0;
        for 0..N : i { g_x[i] = double(i) - 31.5; g_y[i] = 2.0 - double(i) * 0.25; }
        actor<worker>* a = spawn(worker);
        while (alive(a)) { }
        const int done = g_done;
        for 0..N : i { if (bit_cast<u64>(g_o[i]) != bit_cast<u64>(atan2(g_y[i], g_x[i]))) bad += 1; }
        // On a mismatch (seen once, in a gate's nojit leg, not reproduced): which lanes, both values'
        // bits, and whether the actor had finished its body when alive() said it was gone.
        if (bad != 0) {
            print(`atan2 actor loop: {bad} of {N} differ; actor done when alive() went false: {done}`);
            for 0..N : i {
                const double w = atan2(g_y[i], g_x[i]);
                if (bit_cast<u64>(g_o[i]) != bit_cast<u64>(w))
                    print(`  lane {i}: actor 0x{to_hex(bit_cast<u64>(g_o[i]))} main 0x{to_hex(bit_cast<u64>(w))}`);
            }
        }
        return bad;
    }
)";

TEST_CASE("PhiDestruct: isolation copies fold into edge copies only where no def intervenes", "[vec][loopvec]") {
    phorm_verify::begin();
    Runtime rt;
    auto r = rt.run(kVecAtan2LoopSrc, g_testOptLevel);
    size_t overlaps = 0;
    for (const auto& v : phorm_verify::results())
        if (v.invariant == "independent-overlap") ++overlaps;
    const std::string others = otherVerifyFindings("independent-overlap");
    phorm_verify::end();
    REQUIRE(r.has_value());
    CHECK(*r == 0);
    CHECK(overlaps == 0);
    INFO(others);
    CHECK(others.empty());
}

TEST_CASE("LoopVec V3: nested branched-over regions' joins take a zero defined around each", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecNestedArmJoinSrc, {"tf@"}, {});
    phorm_verify::begin();
    Runtime rt;
    auto r = rt.run(kVecNestedArmJoinSrc, g_testOptLevel);
    size_t undef = 0;
    for (const auto& v : phorm_verify::results())
        if (v.invariant == "strict-ssa-undef") ++undef;
    const std::string others = otherVerifyFindings("strict-ssa-undef");
    phorm_verify::end();
    REQUIRE(r.has_value());
    CHECK(*r == 0);
    CHECK(undef == 0);
    INFO(others);
    CHECK(others.empty());
}

TEST_CASE("LoopVec V3: a float loop's bit lanes compare and select at the floats' width", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecF32BitSelectSrc, {"fl@", "fs@"}, {});
}

TEST_CASE("LoopVec V3: two selects on one condition inside an arm widen", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecArmSelectsSrc, {"f@"}, {});
}

TEST_CASE("LoopVec V3: a power-of-two window branch tests its outside arm with one vptest", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecWindowSrc, {"f1@", "f2@", "f3@"}, {});
}

TEST_CASE("LoopVec V3: a struct passed by value to two inlined callees leaves no copy", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecStructArgsSrc, {"f@"}, {});
}

TEST_CASE("LoopVec V3: selects widen lane for lane and keep every value", "[vec][loopvec]") {
    checkLoopVecVerdicts(kVecSelectSrc,
                         {"relu@", "clampf@", "maxdd@", "maxi@", "minl@", "umax@", "absi@", "oddsel@", "shifts@"},
                         {});
}

// ---------------------------------------------------------------------------------------
// SLP (slp_vectorize.h): VF stores to consecutive addresses whose values compute the
// same ops lane by lane become one vector computation and store. mm4x4's block (each row
// of C: s0 + A's elements broadcast times B's rows) runs in a copy of its loop behind a
// check that C's whole range meets neither A's nor B's; a straight-line block on one base
// needs no check; lanes computing different ops make no tree. Values are small integers,
// exact whatever FMA contraction does.
// ---------------------------------------------------------------------------------------
static const std::string kSlpFns = blockMm4Fn("mm", "", "i64(4)") + R"(
    #noinline function axpy4(double* p, double k) -> void {
        p[4] = p[0] * k + p[8];
        p[5] = p[1] * k + p[9];
        p[6] = p[2] * k + p[10];
        p[7] = p[3] * k + p[11];
    }
    #noinline function axpy8f(float* p, float k) -> void {
        p[8] = p[0] * k - p[16];   p[9] = p[1] * k - p[17];
        p[10] = p[2] * k - p[18];  p[11] = p[3] * k - p[19];
        p[12] = p[4] * k - p[20];  p[13] = p[5] * k - p[21];
        p[14] = p[6] * k - p[22];  p[15] = p[7] * k - p[23];
    }
    #noinline function mixed(double* p, double k) -> void {
        p[4] = p[0] * k;
        p[5] = p[1] + k;
        p[6] = p[2] * k;
        p[7] = p[3] - k;
    }
    struct SQ4 { int x; int y; int z; int w; }
    struct SL2 { i64 a; i64 b; }
    #noinline function iadd4(SQ4* p, SQ4* q, int n) -> void {
        for 0..n : i {
            p[i].x = p[i].x + q[i].x + 7;
            p[i].y = p[i].y + q[i].y + 7;
            p[i].z = p[i].z + q[i].z + 7;
            p[i].w = p[i].w + q[i].w + 7;
        }
    }
    #noinline function imul4(SQ4* p, SQ4* q, int n) -> void {
        for 0..n : i {
            p[i].x = (p[i].x + q[i].x) * q[i].x;
            p[i].y = (p[i].y + q[i].y) * q[i].y;
            p[i].z = (p[i].z + q[i].z) * q[i].z;
            p[i].w = (p[i].w + q[i].w) * q[i].w;
        }
    }
    #noinline function iandsub(SQ4* p, SQ4* q, int n) -> void {
        for 0..n : i {
            p[i].x = (p[i].x - q[i].x) & 255;
            p[i].y = (p[i].y - q[i].y) & 255;
            p[i].z = (p[i].z - q[i].z) & 255;
            p[i].w = (p[i].w - q[i].w) & 255;
        }
    }
    #noinline function ixor2(SL2* p, SL2* q, int n) -> void {
        for 0..n : i {
            p[i].a = p[i].a ^ q[i].a;
            p[i].b = p[i].b ^ q[i].b;
        }
    }
    struct SD4 { double x; double y; double z; double w; }
    // A gathered operand: scattered loads of two arrays, packed (two vunpcklpd, a vinsertf128).
    #noinline function gath4(SD4* p, double* a, double* b, int n) -> void {
        for 0..n : i {
            p[i].x = p[i].x * a[i];
            p[i].y = p[i].y * b[i];
            p[i].z = p[i].z * a[i + 1];
            p[i].w = p[i].w * b[i + 2];
        }
    }
    // Shifts by one immediate: VPSLLQ beside adds (i64), VPSRAD (i32, arithmetic).
    #noinline function shl2(SL2* p, SL2* q, SL2* r, int n) -> void {
        for 0..n : i {
            p[i].a = q[i].a + r[i].a * 4 + 3;
            p[i].b = q[i].b + r[i].b * 4 + 3;
        }
    }
    #noinline function sar4(SQ4* p, SQ4* q, int n) -> void {
        for 0..n : i {
            p[i].x = (q[i].x >> 2) + p[i].x;
            p[i].y = (q[i].y >> 2) + p[i].y;
            p[i].z = (q[i].z >> 2) + p[i].z;
            p[i].w = (q[i].w >> 2) + p[i].w;
        }
    }
    // One lane shifting by another count: no one packed shift.
    #noinline function sarmix(SQ4* p, SQ4* q, int n) -> void {
        for 0..n : i {
            p[i].x = (q[i].x >> 2) + p[i].x;
            p[i].y = (q[i].y >> 2) + p[i].y;
            p[i].z = (q[i].z >> 3) + p[i].z;
            p[i].w = (q[i].w >> 2) + p[i].w;
        }
    }
    // i32 lanes of four different ops: a vmovd each besides the shuffles, which the cost refuses.
    #noinline function igath4(SQ4* p, SQ4* q, int n) -> void {
        for 0..n : i {
            p[i].x = p[i].x + (q[i].x << 1);
            p[i].y = p[i].y + (q[i].y ^ 5);
            p[i].z = p[i].z + q[i].z * 3;
            p[i].w = p[i].w + (q[i].w - 7);
        }
    }
)";

// The vector stores in `fn` after the O2 pipeline (FP or integer, 256- or 128-bit): the SLP
// trees it kept. `flatMap` "0" keeps the loop vectorizer's flat maps (which take whole-struct
// loops first) out of the way, so what is counted is SLP's; slp-unroll stays off, which would
// count each tree once a copy.
static int slpVectorStoresIn(const std::string& src, const char* fn, const char* flatMap) {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, src.c_str(), fn);
    if (!cfg || !cfg->function) return -1;
    {
        const FlagOverride map("loop-vectorize-flat-map", flatMap);
        const FlagOverride unroll("slp-unroll", "0");
        runPipeline(rt.callables, *cfg, optLevelToConfig(g_testOptLevel));
    }
    int n = 0;
    for (const auto& b : cfg->function->blocks)
        for (const Instruction& in : b->instructions)
            if (in.op == Op::VMOVUPD_MR || in.op == Op::VMOVUPS_MR || in.op == Op::VMOVDQU_MR) ++n;
    return n;
}

static int slpVectorStores(const char* fn, const char* flatMap) { return slpVectorStoresIn(kSlpFns, fn, flatMap); }

TEST_CASE("SLP: a block's lane-alike stores become one vector computation", "[vec][loopvec][slp]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level a process
    CHECK(slpVectorStores("mm", "0") >= 4);    // one a row of C, in the checked copy
    CHECK(slpVectorStores("axpy4", "0") == 1);
    CHECK(slpVectorStores("axpy8f", "0") == 1);
    CHECK(slpVectorStores("mixed", "0") == 0);
    // Integer trees, 128-bit (a 16-byte struct a lane group), in the loop copy the base
    // check guards: fused loads (`add r, [m]`), a shared immediate, an i32 multiply, i64 pairs.
    CHECK(slpVectorStores("iadd4", "0") == 1);
    CHECK(slpVectorStores("imul4", "0") == 1);
    CHECK(slpVectorStores("iandsub", "0") == 1);
    CHECK(slpVectorStores("ixor2", "0") == 1);
    // Gathers: an f64 operand packed from scattered loads pays; an i32 one of four ops does not.
    CHECK(slpVectorStores("gath4", "0") >= 1);
    CHECK(slpVectorStores("igath4", "0") == 0);
    // Shifts by an immediate: one count across the lanes is one packed shift. sar4 is SLP's
    // (four i32 members: no interleave group); shl2's i64 pairs are interleave pair groups,
    // which the loop vectorizer widens first -- widened either way.
    CHECK(slpVectorStores("shl2", "0") >= 1);
    CHECK(slpVectorStores("sar4", "0") == 1);
    // With flat maps, the loop vectorizer takes the whole-struct loops first, at VF 8 (each
    // vector two structs): more than SLP's one 128-bit store a struct.
    for (const char* fn : {"iadd4", "imul4", "iandsub", "ixor2", "sar4"}) {
        INFO("function " << fn);
        CHECK(slpVectorStores(fn, "1") > 1);
    }
}

TEST_CASE("SLP: shift lanes keep every value, one count or several", "[vec][loopvec][slp]") {
    const std::string src = std::string("import std;\n") + kSlpFns + R"(
        function main() -> int {
            SL2* lp = alloc(16 * 64); SL2* lq = alloc(16 * 64); SL2* lr = alloc(16 * 64);
            SQ4* p = alloc(16 * 64); SQ4* q = alloc(16 * 64);
            int bad = 0;
            for 0..64 : n {
                for 0..64 : i {
                    lq[i].a = i64(i) * 1000003; lq[i].b = i64(-7) * i64(i); lr[i].a = i64(3) - i64(i); lr[i].b = i64(i);
                    lp[i].a = i64(-1); lp[i].b = i64(-1);
                    q[i].x = int(i) * -977; q[i].y = int(i) * 61; q[i].z = -int(i); q[i].w = 1 << 20;
                    p[i].x = 1; p[i].y = 2; p[i].z = 3; p[i].w = 4;
                }
                shl2(lp, lq, lr, int(n));
                sar4(p, q, int(n));
                for 0..64 : i {
                    const bool done = int(i) < int(n);
                    if (lp[i].a != (done ? lq[i].a + lr[i].a * 4 + 3 : i64(-1)) ||
                        lp[i].b != (done ? lq[i].b + lr[i].b * 4 + 3 : i64(-1))) { bad += 1; }
                    if (p[i].x != (done ? (q[i].x >> 2) + 1 : 1) || p[i].y != (done ? (q[i].y >> 2) + 2 : 2) ||
                        p[i].z != (done ? (q[i].z >> 2) + 3 : 3) || p[i].w != (done ? (q[i].w >> 2) + 4 : 4)) { bad += 1; }
                }
                for 0..64 : i { p[i].x = 1; p[i].y = 2; p[i].z = 3; p[i].w = 4; }
                sarmix(p, q, int(n));
                for 0..64 : i {
                    const bool done = int(i) < int(n);
                    if (p[i].z != (done ? (q[i].z >> 3) + 3 : 3) || p[i].y != (done ? (q[i].y >> 2) + 2 : 2)) { bad += 1; }
                }
            }
            free(lp); free(lq); free(lr); free(p); free(q);
            return bad;
        }
    )";
    REQUIRE(Runtime().run(Strng(src.c_str(), src.size()), g_testOptLevel) == 0);
}

TEST_CASE("SLP: a gathered operand keeps every lane's value", "[vec][loopvec][slp]") {
    const std::string src = std::string("import std;\n") + kSlpFns + R"(
        function main() -> int {
            SD4* p = alloc(32 * 64); double* a = alloc(8 * 80); double* b = alloc(8 * 80);
            int bad = 0;
            for 0..64 : n {
                for 0..64 : i { p[i].x = double(int(i)); p[i].y = 2.0; p[i].z = 0.5; p[i].w = -1.0; }
                for 0..80 : k { a[k] = double(int(k) % 7); b[k] = double(int(k) % 5) - 2.0; }
                gath4(p, a, b, int(n));
                for 0..64 : i {
                    const bool done = int(i) < int(n);
                    const double wx = done ? double(int(i)) * a[i] : double(int(i));
                    const double wy = done ? 2.0 * b[i] : 2.0;
                    const double wz = done ? 0.5 * a[i + 1] : 0.5;
                    const double ww = done ? -b[i + 2] : -1.0;
                    if (p[i].x != wx || p[i].y != wy || p[i].z != wz || p[i].w != ww) { bad += 1; }
                }
            }
            free(p); free(a); free(b);
            return bad;
        }
    )";
    REQUIRE(Runtime().run(Strng(src.c_str(), src.size()), g_testOptLevel) == 0);
}

// Four `#asm` outputs read from one physical register and stored to consecutive ints: each lane
// is its own value, never a splat of the register's other def (here the function's return).
TEST_CASE("SLP: stored values read from a physical register stay their own lanes", "[vec][loopvec][slp]") {
    const std::string src = R"(
        import std;
        function main() -> int {
            int<4> arr;
            int i = 0;
            while (i < 4) {
                int x = i + 10;
                #asm out(eax, arr[i]), in(eax, x) { ADD eax, 1; }
                ++i;
            }
            return arr[0] * 1000 + arr[1] * 100 + arr[2] * 10 + arr[3] - (11000 + 1200 + 130 + 14);
        }
    )";
    REQUIRE(Runtime().run(Strng(src.c_str(), src.size()), g_testOptLevel) == 0);
}

// Two calls in one block: sink12's p10 and p11 are stack arguments in adjacent slots, and the
// first call's p11 and the second's p10 are one value. If the block's argument stores form ONE
// seed stream, SLP widens that pair into a single 16-byte store at the second call -- moving
// the first call's argument store past the call that reads it, which then gets whatever the
// slot held before. The callee returns the
// addresses rather than reading through them, so a stale slot is a wrong value, not a fault.
TEST_CASE("SLP: a call's stack-argument store does not move past the call", "[vec][loopvec][slp]") {
    const std::string src = R"(
        import memory;
        #noinline function sink12(i64 a0, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6, i64 a7, i64 a8, i64 a9,
                                  const double* p10, const double* p11) -> u64 {
            return bit_cast<u64>(p10) + 3 * bit_cast<u64>(p11);
        }
        #noinline function two_calls(const double* base, i64 n, i64 i, i64 j) -> u64 {
            u64 s = sink12(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, base, base +@ (i * n + j));
            s += sink12(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, base +@ (i * n + j), base);
            return s;
        }
        function main() -> int {
            double<64> m;
            const u64 b = bit_cast<u64>(&m[0]);
            const u64 at = bit_cast<u64>(&m[19]);
            return two_calls(&m[0], 8, 2, 3) == (b + 3 * at) + (at + 3 * b) ? 0 : 1;
        }
    )";
    REQUIRE(Runtime().run(Strng(src.c_str(), src.size()), OptLevel::O2) == 0);
}

TEST_CASE("SLP: integer trees keep every value, the same array as both sides included", "[vec][loopvec][slp]") {
    const std::string src = std::string("import std;\n") + kSlpFns + R"(
        function main() -> int {
            int n = 61;
            SQ4* p = alloc(16 * 62); SQ4* q = alloc(16 * 62); SQ4* r = alloc(16 * 62);
            SL2* s = alloc(16 * 62); SL2* t = alloc(16 * 62);
            int bad = 0;
            for 0..4 : round {
                for 0..62 : i {
                    int k = int(i);
                    p[i].x = k; p[i].y = k * 2 - 50; p[i].z = 7 - k; p[i].w = k % 13;
                    q[i].x = k % 5 - 2; q[i].y = 3; q[i].z = k % 7; q[i].w = -k;
                    r[i] = p[i];
                    s[i].a = i64(k) * 1000003; s[i].b = i64(-k); t[i].a = i64(k) * 31; t[i].b = i64(k) * k;
                }
                if (round == 0) {
                    iadd4(p, q, n);
                    for 0..62 : i {
                        int dx = int(i) < n ? q[i].x + 7 : 0;
                        int dw = int(i) < n ? q[i].w + 7 : 0;
                        if (p[i].x != r[i].x + dx || p[i].w != r[i].w + dw) { bad += 1; }
                    }
                    ixor2(s, t, n);
                    for 0..n : i {
                        int k = int(i);
                        if (s[i].a != (i64(k) * 1000003 ^ i64(k) * 31) || s[i].b != (i64(-k) ^ i64(k) * k)) { bad += 1; }
                    }
                } else if (round == 1) {
                    imul4(p, q, n);
                    for 0..n : i {
                        if (p[i].x != (r[i].x + q[i].x) * q[i].x || p[i].w != (r[i].w + q[i].w) * q[i].w) { bad += 1; }
                    }
                } else if (round == 2) {
                    iandsub(p, q, n);
                    for 0..n : i {
                        if (p[i].y != ((r[i].y - q[i].y) & 255) || p[i].z != ((r[i].z - q[i].z) & 255)) { bad += 1; }
                    }
                } else {
                    // The same array on both sides: the base check fails, the scalar copy runs.
                    iadd4(p, p, n);
                    for 0..n : i { if (p[i].x != r[i].x * 2 + 7 || p[i].y != r[i].y * 2 + 7) { bad += 1; } }
                }
            }
            free(p); free(q); free(r); free(s); free(t);
            return bad;
        }
    )";
    REQUIRE(Runtime().run(Strng(src.c_str(), src.size()), g_testOptLevel) == 0);
}

TEST_CASE("SLP: vectorized blocks keep every value, aliased arrays included", "[vec][loopvec][slp]") {
    const std::string src = std::string("import std;\n") + kSlpFns + R"(
        #noinline function madd(double s, double a, double b) -> double { return s + a * b; }
        #noinline function ref(double* A, double* B, double* C, i64 nb, double s0) -> void {
            for 0..nb : b {
                i64 o = b * 16;
                for 0..i64(4) : i {
                    for 0..i64(4) : j {
                        double s = s0;
                        for 0..i64(4) : k { s = madd(s, A[o + i * 4 + k], B[o + k * 4 + j]); }
                        C[o + i * 4 + j] = s;
                    }
                }
            }
        }
        function main() -> int {
            double* A = alloc(8 * 160); double* B = alloc(8 * 160); double* C = alloc(8 * 160);
            double* R = alloc(8 * 160); double* X = alloc(8 * 200); double* Y = alloc(8 * 200);
            int bad = 0;
            for 0..9 : nb {
                for 0..160 : q { A[q] = double(int(q) % 7 - 3); B[q] = double(int(q) % 5 - 2); C[q] = -1.0; R[q] = -1.0; }
                mm(A, B, C, i64(nb), 0.5);
                ref(A, B, R, i64(nb), 0.5);
                for 0..160 : q { if (C[q] != R[q]) { bad += 1; } }
                // C one element past B: lane j of a row reads what lane j - 1 stored, so the
                // checked copy, which stores the row at once, must not run. (Two blocks at
                // most: each row feeds the next, and past 2^53 the values stop being exact.)
                const i64 an = nb < 3 ? i64(nb) : i64(2);
                for 0..200 : q { X[q] = double(int(q) % 6 - 2); Y[q] = X[q]; }
                mm(A, X, X +@ 1, an, 0.5);
                ref(A, Y, Y +@ 1, an, 0.5);
                for 0..200 : q { if (X[q] != Y[q]) { bad += 1; } }
            }
            double* p = alloc(8 * 16);
            for 0..16 : q { p[q] = double(int(q) - 5); }
            axpy4(p, 3.0);
            for 0..4 : q { if (p[q + 4] != double(int(q) - 5) * 3.0 + double(int(q) + 3)) { bad += 1; } }
            float* f = alloc(4 * 32);
            for 0..32 : q { f[q] = float(int(q) - 9); }
            axpy8f(f, float(2.0));
            for 0..8 : q {
                if (f[q + 8] != float(int(q) - 9) * float(2.0) - float(int(q) + 7)) { bad += 1; }
            }
            free(A); free(B); free(C); free(R); free(X); free(Y); free(p); free(f);
            return bad;
        }
    )";
    Runtime rt;
    auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(*r == 0);
}

// A struct copy wide enough for an XMM temp, after an SLP tree has dirtied the upper
// halves: the ymm finalize asks whether each XMM op there is legacy SSE, and the copy is a
// runtime op with no encoding row of its own (raster_fill's edge copy).
TEST_CASE("SLP: a struct copy after a vector tree", "[vec][loopvec][slp]") {
    const char* src = R"(
        import std;
        struct Five { double a; double b; double c; double d; double e; }
        #noinline function axpyCopy(double* p, double k, Five* dst, Five* src) -> void {
            p[4] = p[0] * k + p[8];
            p[5] = p[1] * k + p[9];
            p[6] = p[2] * k + p[10];
            p[7] = p[3] * k + p[11];
            dst[0] = src[0];
        }
        function main() -> int {
            double* p = alloc(8 * 16);
            for 0..16 : q { p[q] = double(int(q) - 5); }
            Five s = Five{1.0, 2.0, 3.0, 4.0, 5.0};
            Five d = Five{0.0, 0.0, 0.0, 0.0, 0.0};
            axpyCopy(p, 3.0, &d, &s);
            int bad = 0;
            for 0..4 : q { if (p[q + 4] != double(int(q) - 5) * 3.0 + double(int(q) + 3)) { bad += 1; } }
            if (d.a != 1.0 || d.b != 2.0 || d.c != 3.0 || d.d != 4.0 || d.e != 5.0) { bad += 1; }
            free(p);
            return bad;
        }
    )";
    Runtime rt;
    auto r = rt.run(Strng(src), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(*r == 0);
}

// Local buffers declared without an initializer start zeroed. Once full unrolling writes every
// lane, the zeroing is dead, and it must be gone before SLP: SLP may not move a load across it
// (`rr`'s fill sits between the loads of `ra`, `rb` and the stores to `r`). mulz16's buffers are
// 128 bytes, past DSE's 64-byte cover bitmap; mulpart writes three lanes, so its fourth must
// still read zero.
static const std::string kSlpZeroFns = R"(
    #noinline function mulz4(const double* a, const double* b, double* r) {
        double<4> ra;
        double<4> rb;
        for 0..4 : k { ra[k] = a[k]; }
        for 0..4 : k { rb[k] = b[k]; }
        double<4> rr;
        for 0..4 : k { rr[k] = ra[k] * rb[k]; }
        for 0..4 : k { r[k] = rr[k]; }
    }
    #noinline function mulz16(const double* a, const double* b, double* r) {
        double<16> ra;
        double<16> rb;
        for 0..16 : k { ra[k] = a[k]; }
        for 0..16 : k { rb[k] = b[k]; }
        double<16> rr;
        for 0..16 : k { rr[k] = ra[k] * rb[k]; }
        for 0..16 : k { r[k] = rr[k]; }
    }
    #noinline function mulpart(const double* a, const double* b, double* r) {
        double<4> rr;
        for 0..3 : k { rr[k] = a[k] * b[k]; }
        for 0..4 : k { r[k] = rr[k]; }
    }
)";

TEST_CASE("SLP: a zeroed local buffer whose lanes are all written does not stop a tree", "[vec][loopvec][slp]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level a process
    if (targetIsa().vectorBits >= 256) {   // double<4> is one ymm
        CHECK(slpVectorStoresIn(kSlpZeroFns, "mulz4", "0") >= 1);
        CHECK(slpVectorStoresIn(kSlpZeroFns, "mulz16", "0") == 16 / (targetIsa().vectorBits / 64));
    }
    const std::string src = std::string("import std;\n") + kSlpZeroFns + R"(
        function main() -> int {
            double* a = alloc(8 * 16); double* b = alloc(8 * 16); double* r = alloc(8 * 16);
            int bad = 0;
            for 0..16 : k { a[k] = double(int(k) + 1); b[k] = double(int(k) - 3); r[k] = -1.0; }
            mulz4(a, b, r);
            for 0..4 : k { if (r[k] != a[k] * b[k]) { bad += 1; } }
            mulz16(a, b, r);
            for 0..16 : k { if (r[k] != a[k] * b[k]) { bad += 1; } }
            for 0..16 : k { r[k] = -1.0; }
            mulpart(a, b, r);
            for 0..3 : k { if (r[k] != a[k] * b[k]) { bad += 1; } }
            if (r[3] != 0.0) { bad += 1; }
            free(a); free(b); free(r);
            return bad;
        }
    )";
    requireRunsCleanNoLeak(Strng(src.c_str(), src.size()), 0);
}

// Bytes and words, the store runs a flattened fixed-count loop leaves: packed at the widest
// vector that fits, a splat, a constant or a fused load beside an op of the lane's own width.
// A lane read past its store has no extract and stays scalar, as do shuffled lanes and a vector
// load of bytes just stored one at a time (swap16's copy back). A local filled by a vector store
// (through16) is copied by vectors too.
static const std::string kSlpNarrowFns = R"(
    #noinline function fill16(u8* p, u8 a) { for 0..16 : k { p[k] = a; } }
    #noinline function fill48(u8* p, u8 a) { for 0..48 : k { p[k] = a; } }
    #noinline function clear16(u8* p) { for 0..16 : k { p[k] = 0; } }
    #noinline function add16(u8* p, u8 a) { for 0..16 : k { p[k] += a; } }
    #noinline function and16(u8* p) { for 0..16 : k { p[k] = p[k] & 15; } }
    #noinline function fill8w(u16* p, u16 a) { for 0..8 : k { p[k] = a; } }
    #noinline function mul8w(u16* p, u16 a) { for 0..8 : k { p[k] = p[k] * a; } }
    #noinline function shr8w(u16* p) { for 0..8 : k { p[k] = p[k] >> 5; } }
    #noinline function last16(u8* p, u8 a) -> int {
        int last = 0;
        for 0..16 : k { const u8 v = p[k] + a; p[k] = v; last = v; }
        return last;
    }
    #noinline function through16(u8* p, u8 a) {
        u8<16> t;
        for 0..16 : k { t[k] = p[k] + a; }
        for 0..16 : k { p[k] = t[k]; }
    }
    #noinline function swap16(u8* p) {
        u8<16> t;
        for 0..16 : k { t[k] = p[15 - k]; }
        for 0..16 : k { p[k] = t[k]; }
    }
)";

TEST_CASE("SLP: runs of byte and word stores are packed", "[vec][loopvec][slp]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level a process
    const FlagOverride loopvec("loop-vectorize", "0");   // the flattened loops, not widened ones
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "fill16", "0") == 1);
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "fill48", "0") == 2);   // 32 bytes, then 16
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "clear16", "0") == 1);
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "add16", "0") == 1);
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "and16", "0") == 1);
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "fill8w", "0") == 1);
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "mul8w", "0") == 1);
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "shr8w", "0") == 1);
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "last16", "0") == 0);
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "swap16", "0") == 0);
    CHECK(slpVectorStoresIn(kSlpNarrowFns, "through16", "0") >= 1);
}

// A `= noinit` buffer a fully unrolled loop fills is promoted like a zeroed one. The loop's
// entry guard (`cmp 0, 16`) kept its zero-trip edge until after late SRA, whose must-defined
// analysis took it as a path skipping the fill, so ra stayed in memory: a copies into a stack
// buffer and back. Only the stores to r may be left.
static const std::string kSraNoinitFns = R"(
    #noinline function mul16n(const double* a, const double* b, double* r) {
        double<16> ra = noinit;
        double<16> rb = noinit;
        for 0..16 : k { ra[k] = a[k]; }
        for 0..16 : k { rb[k] = b[k]; }
        double<16> rr = noinit;
        for 0..16 : k { rr[k] = ra[k] * rb[k]; }
        for 0..16 : k { r[k] = rr[k]; }
    }
)";

TEST_CASE("SRA: a noinit buffer a fully unrolled loop fills is promoted", "[vec][slp][sra]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level a process
    if (targetIsa().vectorBits >= 256)
        CHECK(slpVectorStoresIn(kSraNoinitFns, "mul16n", "0") == 16 / (targetIsa().vectorBits / 64));
    const std::string src = std::string("import std;\n") + kSraNoinitFns + R"(
        function main() -> int {
            double* a = alloc(8 * 16); double* b = alloc(8 * 16); double* r = alloc(8 * 16);
            int bad = 0;
            for 0..16 : k { a[k] = double(int(k) + 1); b[k] = double(int(k) - 3); r[k] = -1.0; }
            mul16n(a, b, r);
            for 0..16 : k { if (r[k] != a[k] * b[k]) { bad += 1; } }
            free(a); free(b); free(r);
            return bad;
        }
    )";
    requireRunsCleanNoLeak(Strng(src.c_str(), src.size()), 0);
}

// A straight-line tree's loads run where their lanes were, not at its store. mul8p loads every
// lane before storing any: the second tree's loads would otherwise cross the first tree's store
// to another base and wait for a check straight-line code never takes. addin's own stores sit
// between the loads of p's lanes (they go, so the vector load reads p as the scalars did);
// aliasmid stores through r between a's lanes, called with r == a, so its tree must not widen
// a's loads past that store.
static const std::string kSlpInPlaceFns = R"(
    #noinline function mul8p(const double* a, const double* b, double* r) {
        const double a0 = a[0]; const double a1 = a[1]; const double a2 = a[2]; const double a3 = a[3];
        const double a4 = a[4]; const double a5 = a[5]; const double a6 = a[6]; const double a7 = a[7];
        const double b0 = b[0]; const double b1 = b[1]; const double b2 = b[2]; const double b3 = b[3];
        const double b4 = b[4]; const double b5 = b[5]; const double b6 = b[6]; const double b7 = b[7];
        r[0] = a0 * b0; r[1] = a1 * b1; r[2] = a2 * b2; r[3] = a3 * b3;
        r[4] = a4 * b4; r[5] = a5 * b5; r[6] = a6 * b6; r[7] = a7 * b7;
    }
    #noinline function addin(double* p, const double* q) {
        for 0..4 : k { p[k] = p[k] + q[k]; }
    }
    #noinline function aliasmid(const double* a, double* r) {
        const double x0 = a[0];
        const double x1 = a[1];
        r[0] = 5.0;
        const double x2 = a[2];
        const double x3 = a[3];
        r[4] = x0 * 2.0;
        r[5] = x1 * 2.0;
        r[6] = x2 * 2.0;
        r[7] = x3 * 2.0;
    }
)";

TEST_CASE("SLP: a tree's loads run where their lanes were", "[vec][loopvec][slp]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level a process
    if (targetIsa().vectorBits >= 256)
        CHECK(slpVectorStoresIn(kSlpInPlaceFns, "mul8p", "0") == 8 / (targetIsa().vectorBits / 64));
    const std::string src = std::string("import std;\n") + kSlpInPlaceFns + R"(
        function main() -> int {
            double* a = alloc(8 * 16); double* b = alloc(8 * 16); double* r = alloc(8 * 16);
            int bad = 0;
            for 0..16 : k { a[k] = double(int(k) + 1); b[k] = double(int(k) - 3); r[k] = -1.0; }
            mul8p(a, b, r);
            for 0..8 : k { if (r[k] != a[k] * b[k]) { bad += 1; } }
            if (r[8] != -1.0) { bad += 1; }
            addin(r, a);
            for 0..4 : k { if (r[k] != a[k] * b[k] + a[k]) { bad += 1; } }
            aliasmid(a, a);
            if (a[0] != 5.0 || a[1] != 2.0 || a[2] != 3.0 || a[3] != 4.0) { bad += 1; }
            if (a[4] != 2.0 || a[5] != 4.0 || a[6] != 6.0 || a[7] != 8.0) { bad += 1; }
            free(a); free(b); free(r);
            return bad;
        }
    )";
    requireRunsCleanNoLeak(Strng(src.c_str(), src.size()), 0);
}

// A Load leaf's lanes read by scalar code BEFORE the tree's place: a norm taken from the
// components the tree then scales (`unit4`, a quaternion normalized in straight-line code).
// There is no extract to hand such a reader, so the scalar loads stay for it and the tree loads
// the vector beside them (declining instead would leave the four divisions scalar).
// `both` reads a lane before and after the tree (the kept scalar serves both); `mixed` reads one
// lane before and another only after (that one is extracted, the tree's scalars deleted, the
// kept load not); `early_op` reads a COMPUTED lane before the tree's place, which still
// declines; `inplace` is unit4 with the result over its input.
static const std::string kSlpKeptLoadFns = R"(
    #noinline function unit4(const double* a, double* o) {
        const double w = a[0]; const double x = a[1]; const double y = a[2]; const double z = a[3];
        const double n = __sqrt(w * w + x * x + y * y + z * z);
        o[0] = w / n; o[1] = x / n; o[2] = y / n; o[3] = z / n;
    }
    #noinline function both(const double* a, double* o) -> double {
        const double w = a[0]; const double x = a[1]; const double y = a[2]; const double z = a[3];
        const double n = w + x + y + z;
        o[0] = w / n; o[1] = x / n; o[2] = y / n; o[3] = z / n;
        return x * 3.0;
    }
    #noinline function mixed(const double* a, double* o) -> double {
        const double w = a[0]; const double x = a[1]; const double y = a[2]; const double z = a[3];
        const double t = w * 4.0;
        o[0] = w * t; o[1] = x * t; o[2] = y * t; o[3] = z * t;
        return y + t;
    }
    #noinline function early_op(const double* a, double* o, double* e) {
        const double p0 = a[0] * 2.0; const double p1 = a[1] * 2.0;
        const double p2 = a[2] * 2.0; const double p3 = a[3] * 2.0;
        e[0] = p0 + 1.0;
        o[0] = p0; o[1] = p1; o[2] = p2; o[3] = p3;
    }
)";

TEST_CASE("SLP: a tree keeps the scalar loads of lanes read before it", "[vec][loopvec][slp]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level a process
    if (targetIsa().vectorBits >= 256) {
        CHECK(slpVectorStoresIn(kSlpKeptLoadFns, "unit4", "0") == 1);
        CHECK(slpVectorStoresIn(kSlpKeptLoadFns, "both", "0") == 1);
        CHECK(slpVectorStoresIn(kSlpKeptLoadFns, "mixed", "0") == 1);
        const FlagOverride off("slp-keep-read-loads", "0");
        CHECK(slpVectorStoresIn(kSlpKeptLoadFns, "unit4", "0") == 0);
        CHECK(slpVectorStoresIn(kSlpKeptLoadFns, "both", "0") == 0);
        CHECK(slpVectorStoresIn(kSlpKeptLoadFns, "mixed", "0") == 0);
    }
    const std::string src = std::string("import std;\n") + kSlpKeptLoadFns + R"(
        function main() -> int {
            double* a = alloc(8 * 4); double* o = alloc(8 * 4); double* e = alloc(8);
            int bad = 0;
            a[0] = 1.0; a[1] = 2.0; a[2] = 2.0; a[3] = 4.0;      // norm 5, sum 9
            unit4(a, o);
            if (o[0] != 1.0 / 5.0 || o[1] != 2.0 / 5.0 || o[2] != 2.0 / 5.0 || o[3] != 4.0 / 5.0) { bad += 1; }
            if (both(a, o) != 6.0) { bad += 1; }
            if (o[0] != 1.0 / 9.0 || o[1] != 2.0 / 9.0 || o[2] != 2.0 / 9.0 || o[3] != 4.0 / 9.0) { bad += 1; }
            if (mixed(a, o) != 6.0) { bad += 1; }
            if (o[0] != 4.0 || o[1] != 8.0 || o[2] != 8.0 || o[3] != 16.0) { bad += 1; }
            early_op(a, o, e);
            if (e[0] != 3.0 || o[0] != 2.0 || o[1] != 4.0 || o[2] != 4.0 || o[3] != 8.0) { bad += 1; }
            unit4(a, a);                                           // in place
            if (a[0] != 1.0 / 5.0 || a[1] != 2.0 / 5.0 || a[2] != 2.0 / 5.0 || a[3] != 4.0 / 5.0) { bad += 1; }
            free(a); free(o); free(e);
            return bad;
        }
    )";
    requireRunsCleanNoLeak(Strng(src.c_str(), src.size()), 0);
}

TEST_CASE("SLP: a tree keeps a scalar its own gather reads when a lane is read past it", "[vec][loopvec][slp]") {
    // A cross product added to a vector: x and y pair, each lane's products crossing the other's
    // operands, so the tree gathers scalars that are its own lanes; z, after them, reads lanes too,
    // so the tree deletes the scalars it replaces. It deleted the gathered one: "uncolored virtual
    // register". No straight-line tree had the check the loop-body graph has.
    const std::string src = R"(
        #noinline function wrench(double* o, const double* c, const double* m, const double* f) {
            const double fx = f[0]; const double fy = f[1]; const double fz = f[2];
            const double rx = c[0] - c[3]; const double ry = c[1] - c[4]; const double rz = c[2] - c[5];
            const double m0 = m[0]; const double m1 = m[1]; const double m2 = m[2];
            o[0] = m0 + (ry * fz - rz * fy);
            o[1] = m1 + (rz * fx - rx * fz);
            o[2] = m2 + (rx * fy - ry * fx);
        }
        function main() -> int {
            double<6> c = [5.0, 7.0, 9.0, 4.0, 5.0, 6.0];     // r = 1 2 3, r x f = -1 5 -3
            double<3> m = [1.0, 1.0, 1.0];
            double<3> f = [4.0, 5.0, 7.0];
            double<3> o;
            wrench(o.begin(), c.begin(), m.begin(), f.begin());
            return o[0] == 0.0 && o[1] == 6.0 && o[2] == -2.0 ? 0 : 1;
        }
    )";
    requireRunsCleanNoLeak(Strng(src.c_str(), src.size()), 0);
}

// A block op (MEM_ZERO / MEM_COPY / MEM_FILL) between an access a tree moves and where the tree
// runs. Each local stays in memory by a read at a runtime index, so neither SRA nor DSE removes
// it. Apart, the tree widens across the op: mullive's zeroing of `z`, a slot no pointer reaches.
// Meeting, the order stays: recopy copies into the struct whose lanes the tree loads, copysrc
// copies to a pointer the tree's loads may share, copyout copies out of the struct whose lanes it
// stores, and twice loads one stream on both sides of a copy into it (SLP's vector-load CSE must
// not merge them). fillok and fillmid fill a buffer between a tree's lanes; the fill idiom's
// MEM_FILL lands in the loop's preheader, a block apart from both trees, so they check results.
static const std::string kSlpBlockOpFns = R"(
    struct SQd { double<4> v; }
    #noinline function mullive(const double* a, const double* b, double* r, i64 i) -> double {
        double<4> ra = noinit;
        double<4> rb = noinit;
        for 0..4 : k { ra[k] = a[k]; }
        for 0..4 : k { rb[k] = b[k]; }
        double<8> z;
        z[1] = ra[1];
        for 0..4 : k { r[k] = ra[k] * rb[k]; }
        return z[i];
    }
    #noinline function fillok(const i64* a, i64* r, i64 i) -> i64 {
        i64<128> buf = noinit;
        r[0] = a[0] + 5;
        r[1] = a[1] + 5;
        for 0..100 : k { buf[k] = 7; }
        r[2] = a[2] + 5;
        r[3] = a[3] + 5;
        return buf[i];
    }
    #noinline function recopy(const SQd* p, const SQd* s, i64 i) -> double {
        SQd q = *p;
        SQd o = noinit;
        o.v[0] = q.v[0] * 2.0;
        o.v[1] = q.v[1] * 2.0;
        q = *s;
        o.v[2] = q.v[2] * 2.0;
        o.v[3] = q.v[3] * 2.0;
        return o.v[i] + q.v[i];
    }
    #noinline function copysrc(const double* a, SQd* d, i64 i) -> double {
        SQd t;
        t.v[0] = a[0] * 2.0;
        t.v[1] = a[1] * 2.0;
        d = t;
        t.v[2] = a[2] * 2.0;
        t.v[3] = a[3] * 2.0;
        return t.v[i];
    }
    #noinline function copyout(const double* a, i64 i) -> double {
        SQd t;
        SQd dd = noinit;
        t.v[0] = a[0] * 2.0;
        t.v[1] = a[1] * 2.0;
        dd = t;
        t.v[2] = a[2] * 2.0;
        t.v[3] = a[3] * 2.0;
        return t.v[i] + dd.v[i];
    }
    #noinline function fillmid(const i64* a, i64 i) -> i64 {
        i64<128> buf = noinit;
        buf[0] = a[0] + 5;
        buf[1] = a[1] + 5;
        for 0..100 : k { buf[k] = 7; }
        buf[2] = a[2] + 5;
        buf[3] = a[3] + 5;
        return buf[i];
    }
    #noinline function twice(SQd* x, const SQd* y, double* r1, double* r2) {
        double<4> t1 = noinit;
        for 0..4 : k { t1[k] = x.v[k] * 2.0; }
        x = *y;
        double<4> t2 = noinit;
        for 0..4 : k { t2[k] = x.v[k] * 2.0; }
        for 0..4 : k { r1[k] = t1[k]; }
        for 0..4 : k { r2[k] = t2[k]; }
    }
)";

TEST_CASE("SLP: a block op between a tree's accesses", "[vec][loopvec][slp]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level a process
    if (targetIsa().vectorBits >= 256) CHECK(slpVectorStoresIn(kSlpBlockOpFns, "mullive", "0") >= 1);
    const std::string src = std::string("import std;\n") + kSlpBlockOpFns + R"(
        function main() -> int {
            double* a = alloc(8 * 16); double* b = alloc(8 * 16); double* r = alloc(8 * 16);
            int bad = 0;
            for 0..16 : k { a[k] = double(int(k) + 1); b[k] = double(int(k) - 3); r[k] = -1.0; }
            if (mullive(a, b, r, i64(1)) != a[1] || mullive(a, b, r, i64(6)) != 0.0) { bad += 1; }
            for 0..4 : k { if (r[k] != a[k] * b[k]) { bad += 1; } }
            i64* ia = alloc(8 * 16); i64* ir = alloc(8 * 16);
            for 0..16 : k { ia[k] = i64(k) * 3; ir[k] = -1; }
            if (fillok(ia, ir, i64(99)) != 7) { bad += 1; }
            for 0..4 : k { if (ir[k] != ia[k] + 5) { bad += 1; } }
            if (fillmid(ia, i64(0)) != 7 || fillmid(ia, i64(1)) != 7) { bad += 1; }
            if (fillmid(ia, i64(2)) != 11 || fillmid(ia, i64(3)) != 14 || fillmid(ia, i64(4)) != 7) { bad += 1; }
            free(ia); free(ir);
            SQd p; SQd s; SQd d;
            for 0..4 : k { p.v[k] = double(int(k) + 1); s.v[k] = double(10 * (int(k) + 1)); d.v[k] = -1.0; }
            if (recopy(&p, &s, i64(0)) != 12.0 || recopy(&p, &s, i64(1)) != 24.0) { bad += 1; }
            if (recopy(&p, &s, i64(2)) != 90.0 || recopy(&p, &s, i64(3)) != 120.0) { bad += 1; }
            if (copysrc(a, &d, i64(2)) != 6.0) { bad += 1; }
            if (d.v[0] != 2.0 || d.v[1] != 4.0 || d.v[2] != 0.0 || d.v[3] != 0.0) { bad += 1; }
            if (copyout(a, i64(0)) != 4.0 || copyout(a, i64(1)) != 8.0) { bad += 1; }
            if (copyout(a, i64(2)) != 6.0 || copyout(a, i64(3)) != 8.0) { bad += 1; }
            SQd x; SQd y;
            for 0..4 : k { x.v[k] = double(int(k) + 1); y.v[k] = double(10 * (int(k) + 1)); }
            twice(&x, &y, r, &r[4]);
            for 0..4 : k {
                if (r[k] != 2.0 * double(int(k) + 1) || r[k + 4] != 20.0 * double(int(k) + 1)) { bad += 1; }
            }
            free(a); free(b); free(r);
            return bad;
        }
    )";
    requireRunsCleanNoLeak(Strng(src.c_str(), src.size()), 0);
}

// Loop-carried accumulators, each lane its own sum: the order is written in the source, so packing the lanes is exact. No tail
// loop, so a vector value in these is SLP's, not the loop vectorizer's.
static const std::string kSlpCarriedFns = std::string(kCdot4Fn) + R"(
    #noinline function cdot16(const double* x, const double* y, i64 n) -> double {
        double s0 = 0.0; double s1 = 0.0; double s2 = 0.0; double s3 = 0.0;
        double s4 = 0.0; double s5 = 0.0; double s6 = 0.0; double s7 = 0.0;
        double s8 = 0.0; double s9 = 0.0; double s10 = 0.0; double s11 = 0.0;
        double s12 = 0.0; double s13 = 0.0; double s14 = 0.0; double s15 = 0.0;
        i64 i = 0;
        while (i < n) {
            s0 += x[i] * y[i];             s1 += x[i + 1] * y[i + 1];
            s2 += x[i + 2] * y[i + 2];     s3 += x[i + 3] * y[i + 3];
            s4 += x[i + 4] * y[i + 4];     s5 += x[i + 5] * y[i + 5];
            s6 += x[i + 6] * y[i + 6];     s7 += x[i + 7] * y[i + 7];
            s8 += x[i + 8] * y[i + 8];     s9 += x[i + 9] * y[i + 9];
            s10 += x[i + 10] * y[i + 10];  s11 += x[i + 11] * y[i + 11];
            s12 += x[i + 12] * y[i + 12];  s13 += x[i + 13] * y[i + 13];
            s14 += x[i + 14] * y[i + 14];  s15 += x[i + 15] * y[i + 15];
            i += 16;
        }
        return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
             + ((s8 + s9) + (s10 + s11)) + ((s12 + s13) + (s14 + s15));
    }
    #noinline function csum8f(const float* x, i64 n) -> float {
        float s0 = 0.0; float s1 = 0.0; float s2 = 0.0; float s3 = 0.0;
        float s4 = 0.0; float s5 = 0.0; float s6 = 0.0; float s7 = 0.0;
        i64 i = 0;
        while (i < n) {
            s0 += x[i];     s1 += x[i + 1]; s2 += x[i + 2]; s3 += x[i + 3];
            s4 += x[i + 4]; s5 += x[i + 5]; s6 += x[i + 6]; s7 += x[i + 7];
            i += 8;
        }
        return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    }
    #noinline function csumbuf8f(const float* x, i64 n) -> float {
        float<8> s;
        i64 i = 0;
        while (i < n) {
            for 0..i64(8) : j { s[j] += x[i + j]; }
            i += 8;
        }
        return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    }
    // blas reduce's shape for floats: 32 partial sums, two zmm or four ymm, a fixed tree after.
    #noinline function csumbuf32f(const float* x, i64 n) -> float {
        float<32> s;
        i64 i = 0;
        while (i < n) {
            for 0..i64(32) : j { s[j] += x[i + j]; }
            i += 32;
        }
        float<8> t;
        for 0..i64(8) : j { t[j] = (s[j] + s[j + 8]) + (s[j + 16] + s[j + 24]); }
        return ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    }
    // Sixteen partial sums, one zmm, added in order after the loop: no tree to vectorize, so
    // every lane is read out of the accumulator on its own.
    #noinline function csumbuf16f(const float* x, i64 n) -> float {
        float<16> s;
        i64 i = 0;
        while (i < n) {
            for 0..i64(16) : j { s[j] += x[i + j]; }
            i += 16;
        }
        float r = 0.0;
        for 0..i64(16) : j { r += s[j]; }
        return r;
    }
    #noinline function csum4i(const i64* x, i64 n) -> i64 {
        i64 s0 = 0; i64 s1 = 0; i64 s2 = 0; i64 s3 = 0;
        i64 i = 0;
        while (i < n) {
            s0 += x[i]; s1 += x[i + 1]; s2 += x[i + 2]; s3 += x[i + 3];
            i += 4;
        }
        return (s0 + s1) + (s2 + s3);
    }
    // The same sums in a local buffer: scalars once the lane loop unrolls (the late SRA, before
    // SLP), then one vector accumulator in a register, not a buffer stored back every step.
    #noinline function cdotbuf(const double* x, const double* y, i64 n) -> double {
        double<4> acc;
        i64 i = 0;
        while (i < n) {
            for 0..i64(4) : j { acc[j] += x[i + j] * y[i + j]; }
            i += 4;
        }
        return (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    // The buffer reduced by a helper taking it by value: inlined, a 128-byte copy into the
    // parameter's local, which SRA splits so both sides promote.
    function tree4(const double<4> s) -> double { return (s[0] + s[1]) + (s[2] + s[3]); }
    #noinline function cdotbuftree(const double* x, const double* y, i64 n) -> double {
        double<4> acc;
        i64 i = 0;
        while (i < n) {
            for 0..i64(4) : j { acc[j] += x[i + j] * y[i + j]; }
            i += 4;
        }
        return tree4(acc);
    }
    // |x| as max(x, 0 - x): the load is read twice, one node two others share (a DAG).
    #noinline function casumbuf(const double* x, i64 n) -> double {
        double<4> acc;
        i64 i = 0;
        while (i < n) {
            for 0..i64(4) : j {
                const double a = x[i + j];
                const double na = 0.0 - a;
                acc[j] += a > na ? a : na;
            }
            i += 4;
        }
        return (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    // Float data summed in double: each lane a float load widened (vcvtps2pd).
    #noinline function cdsdotbuf(const float* x, const float* y, i64 n) -> double {
        double<4> acc;
        i64 i = 0;
        while (i < n) {
            for 0..i64(4) : j { acc[j] += double(x[i + j]) * double(y[i + j]); }
            i += 4;
        }
        return (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    // Eight widened lanes: one zmm (vcvtps2pd zmm, ymm) at 512 bits, two ymm at 256.
    #noinline function cdsdot8buf(const float* x, const float* y, i64 n) -> double {
        double<8> acc;
        i64 i = 0;
        while (i < n) {
            for 0..i64(8) : j { acc[j] += double(x[i + j]) * double(y[i + j]); }
            i += 8;
        }
        return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    }
    // Lane maxima initialized by a short loop over the buffer: the loop vectorizer leaves that
    // loop to full unrolling, so the buffer promotes and the maxima stay in a register.
    #noinline function cmaxbuf(const double* x, i64 n) -> double {
        double<4> s;
        for 0..i64(4) : k { s[k] = x[k]; }
        i64 i = 4;
        while (i < n) {
            for 0..i64(4) : k {
                const double a = x[i + k];
                s[k] = a > s[k] ? a : s[k];
            }
            i += 4;
        }
        const double l = s[0] > s[1] ? s[0] : s[1];
        const double r = s[2] > s[3] ? s[2] : s[3];
        return l > r ? l : r;
    }
    // trsm's row update: every lane's term a coefficient loaded once a pass times its own x. The
    // coefficient's load is each lane's first, shared by all of them; the x loads order the lanes.
    #noinline function caxpybuf8f(const float* w, const float* x, i64 n) -> float {
        float<8> acc;
        i64 k = 0;
        while (k < n) {
            const float c = w[k];
            for 0..i64(8) : j { acc[j] += c * x[k * 8 + j]; }
            ++k;
        }
        return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    }
    #noinline function caxpybuf4(const double* w, const double* x, i64 n) -> double {
        double<4> acc;
        i64 k = 0;
        while (k < n) {
            const double c = w[k];
            for 0..i64(4) : j { acc[j] += c * x[k * 4 + j]; }
            ++k;
        }
        return (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    // A lane read in the loop besides its own sum: no lane may leave the tree inside the loop.
    #noinline function cdotpeek(const double* x, const double* y, i64 n) -> double {
        double s0 = 0.0; double s1 = 0.0; double s2 = 0.0; double s3 = 0.0;
        double peek = 0.0;
        i64 i = 0;
        while (i < n) {
            s0 += x[i] * y[i];         s1 += x[i + 1] * y[i + 1];
            s2 += x[i + 2] * y[i + 2]; s3 += x[i + 3] * y[i + 3];
            peek += s1;
            i += 4;
        }
        return (s0 + s1) + (s2 + s3) + peek;
    }
    #noinline function cdot2rows(const double* a, const double* b, const double* x, i64 n, double* tb) -> double {
        double s0 = 0.0; double s1 = 0.0; double s2 = 0.0; double s3 = 0.0;
        double t0 = 0.0; double t1 = 0.0; double t2 = 0.0; double t3 = 0.0;
        i64 i = 0;
        while (i < n) {
            const double x0 = x[i]; const double x1 = x[i + 1];
            const double x2 = x[i + 2]; const double x3 = x[i + 3];
            s0 += a[i] * x0; s1 += a[i + 1] * x1; s2 += a[i + 2] * x2; s3 += a[i + 3] * x3;
            t0 += b[i] * x0; t1 += b[i + 1] * x1; t2 += b[i + 2] * x2; t3 += b[i + 3] * x3;
            i += 4;
        }
        *tb = (t0 + t1) + (t2 + t3);
        return (s0 + s1) + (s2 + s3);
    }
)";

// After the O2 pipeline, `slp-carried` set to `carried`: the vector accumulators in `fn` --
// the registers its packed accumulating ops write (a packed add, or a packed FMA once
// FpContract fuses one) -- and the vector stores in its loop, which a register accumulator
// needs none of. Registers, not ops: an unrolled loop updates each accumulator once a copy,
// and its remainder once more, in the one register. The loop is a block that is its own
// successor (a rotated loop of these kernels is one block); the prologue's callee-saved XMM
// saves are vector stores too, and are not the accumulator's.
struct CarriedCounts {
    int packed = -1;
    int vectorStores = -1;
    int loopMaxPacked = -1;   // the registers VMAXPD / VMAXPS write in the loops
    int loopMaxScalar = -1;   // MAXSD / MAXSS in the loop
    int loopVectorReads = -1; // packed loads a pass of the body, alone or an op's memory operand
    int widest = -1;          // the widest packed accumulating op's bytes
    int extract128 = -1;      // VEXTRACTF32X4: a zmm's 128-bit lane out in one shuffle
    int extract256 = -1;      // VEXTRACTF64X4
};
static CarriedCounts carriedCountsWith(const char* fn, const char* flag, const char* value) {
    CarriedCounts c;
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kSlpCarriedFns.c_str(), fn);
    if (!cfg || !cfg->function) return c;
    {
        const FlagOverride f(flag, value);
        runPipeline(rt.callables, *cfg, optLevelToConfig(g_testOptLevel));
    }
    std::vector<VReg> accumulators, maxima;
    int loopAccumulates = 0;   // the accumulating ops in the loop blocks: one an accumulator, a pass
    auto noteReg = [](std::vector<VReg>& regs, VReg r) {
        if (std::find(regs.begin(), regs.end(), r) == regs.end()) regs.push_back(r);
    };
    c.packed = 0;
    c.vectorStores = 0;
    c.loopMaxPacked = 0;
    c.loopMaxScalar = 0;
    c.loopVectorReads = 0;
    c.widest = 0;
    c.extract128 = 0;
    c.extract256 = 0;
    for (const auto& b : cfg->blocks) {
        if (!b || !b->irBlock) continue;
        const bool loop = std::find(b->successors.begin(), b->successors.end(), b.get()) != b->successors.end();
        for (const Instruction& in : b->irBlock->instructions) {
            const std::string m = opToString(in.op);   // the op's name: VADDPD_RR, VFMADD231PD_RM_MEM
            // The pseudo (FMA_PD_RRR) until emission, an encoded VFMADD when a load folded into it.
            const bool fmaPacked = in.op == Op::FMA_PD_RRR || in.op == Op::FMA_PS_RRR ||
                                   (m.rfind("VFMADD", 0) == 0 &&
                                    (m.find("PD_") != std::string::npos || m.find("PS_") != std::string::npos));
            if (m.rfind("VADDP", 0) == 0 || m.rfind("VPADD", 0) == 0 || fmaPacked) {
                c.widest = std::max(c.widest, static_cast<int>(in.size));
                noteReg(accumulators, in.rd);
                if (loop) ++loopAccumulates;
            }
            if (in.op == Op::VEXTRACTF32X4_RRI) ++c.extract128;
            if (in.op == Op::VEXTRACTF64X4_RRI) ++c.extract256;
            if (loop && m.rfind("VMAXP", 0) == 0) noteReg(maxima, in.rd);
            const bool packedName = m.find("PD_") != std::string::npos || m.find("PS_") != std::string::npos ||
                                    m.find("DQU_") != std::string::npos;
            if (loop && packedName && m.find("_RM") != std::string::npos) ++c.loopVectorReads;
            if (loop && (m.rfind("MAXS", 0) == 0 || m.rfind("VMAXS", 0) == 0)) ++c.loopMaxScalar;
            const bool store = loop && m.size() > 3 && m.compare(m.size() - 3, 3, "_MR") == 0;
            if (store && (m.rfind("VMOVUP", 0) == 0 || m.rfind("VMOVAP", 0) == 0 || m.rfind("VMOVDQ", 0) == 0 ||
                          m.rfind("MOVUP", 0) == 0 || m.rfind("MOVAP", 0) == 0)) ++c.vectorStores;
        }
    }
    c.packed = static_cast<int>(accumulators.size());
    c.loopMaxPacked = static_cast<int>(maxima.size());
    // The passes of the body the loops hold, each accumulator updated once a pass (a peeled
    // remainder, straight-line blocks, has accumulates but no loop reads).
    if (loopAccumulates > 0) c.loopVectorReads = c.loopVectorReads * c.packed / loopAccumulates;
    return c;
}
static CarriedCounts slpCarriedCounts(const char* fn, const char* carried) {
    return carriedCountsWith(fn, "slp-carried", carried);
}
static int slpPackedAccumulates(const char* fn, const char* carried) {
    return slpCarriedCounts(fn, carried).packed;
}

// csum4i unrolled and split (ParallelAcc): the remainder loop's sums start as phis of its
// preheader, a join of the edge that skips the main loop (zeros) and the main loop's combined
// lanes. They are one vector phi there, its edges' trees built before their blocks' branches:
// the main loop's vector halved (an extract and an add) rather than its lanes moved to GPRs and
// packed back. The exit's phis (zeros, the halved vector past the remainder, the remainder's
// lanes) are one vector phi too, and the return's sum of its lanes one fold (an integer sum
// reassociates exactly): one lane moved to a GPR in the whole function, the result. cxor4 has
// 4-byte lanes and a 16-byte remainder, csum8d eight i32 lanes. The values every n, every width:
// the zero tree once sat after a branch, and CSE took it for the main loop's own zeros on the
// other path (256 bits returned garbage).
TEST_CASE("SLP: a remainder loop's sums start from the main loop's vector", "[vec][loopvec][slp][exec]") {
    const std::string src = std::string("import std;\n") + kSlpCarriedFns + R"(
        #noinline function cxor4(const i32* x, i64 n) -> i32 {
            i32 a0 = 0; i32 a1 = 0; i32 a2 = 0; i32 a3 = 0;
            i64 i = 0;
            while (i < n) {
                a0 ^= x[i]; a1 ^= x[i + 1]; a2 ^= x[i + 2]; a3 ^= x[i + 3];
                i += 4;
            }
            return (a0 ^ a1) ^ (a2 ^ a3);
        }
        #noinline function csum8d(const i32* x, i64 n) -> i32 {
            i32 a0 = 0; i32 a1 = 0; i32 a2 = 0; i32 a3 = 0; i32 a4 = 0; i32 a5 = 0; i32 a6 = 0; i32 a7 = 0;
            i64 i = 0;
            while (i < n) {
                a0 += x[i]; a1 += x[i + 1]; a2 += x[i + 2]; a3 += x[i + 3];
                a4 += x[i + 4]; a5 += x[i + 5]; a6 += x[i + 6]; a7 += x[i + 7];
                i += 8;
            }
            return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
        }
        function main() -> int {
            i64* w = alloc(8 * 400);
            i32* d = alloc(4 * 400);
            for 0..400 : k {
                w[k] = i64(k) * 7 - 300;
                d[k] = i32(k * 7919 % 1000) - 400;
            }
            int bad = 0;
            for 0..51 : q {
                const i64 n = i64(q) * 4;
                i64 iw = 0;
                i32 ix = 0;
                for 0..n : i {
                    iw += w[i];
                    ix ^= d[i];
                }
                if (csum4i(w, n) != iw) { bad += 1; }
                if (cxor4(d, n) != ix) { bad += 1; }
                const i64 m = n * 2;
                i32 is = 0;
                for 0..m : i { is += d[i]; }
                if (csum8d(d, m) != is) { bad += 1; }
            }
            free(w);
            free(d);
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (!vecVerdictsApply()) return;
    for (const char* name : {"csum4i@", "cxor4@", "csum8d@"}) {
        const std::string fn = functionAsm(dump, name);
        INFO(name << "\n" << fn);
        CHECK(countOf(fn, "vmovq xmm") + countOf(fn, "vmovd xmm") == 0);   // no GPR into a vector
        CHECK(countOf(fn, "vinsertf128") == 0);
        CHECK(countOf(fn, "vmovq r") + countOf(fn, "vmovd e") + countOf(fn, "vmovd r") == 1);   // the result
    }
}

// The library's 512-bit reduction shape: a `float<128>` of partial sums, promoted by SRA to
// vectors before SLP runs, then a fixed tree over its lanes (blas's reduce_wide at 512 bits). The
// tree's s[k] are SRA's lane extracts, which SLP records as its vectors' lanes, as LLVM's SLP
// reads an extractelement: the tree folds as vector adds in the order written, one scalar add
// left. Before, SLP knew only lanes it extracted itself, and the tree was 127 scalar adds with
// 112 lanes spilled -- at every width (blas.sasum / blas.sdot, 2026-12-18).
TEST_CASE("SLP: a promoted buffer's lanes are its vectors' lanes, so a tree over them folds packed",
          "[vec][slp][sra][exec]") {
    const std::string src = R"(
        function tree(const float<128> s) -> float {
            return ((((((s[0] + s[64]) + (s[32] + s[96])) + ((s[16] + s[80]) + (s[48] + s[112]))) + (((s[8] + s[72])
                  + (s[40] + s[104])) + ((s[24] + s[88]) + (s[56] + s[120])))) + ((((s[4] + s[68]) + (s[36] + s[100]))
                  + ((s[20] + s[84]) + (s[52] + s[116]))) + (((s[12] + s[76]) + (s[44] + s[108])) + ((s[28] + s[92])
                  + (s[60] + s[124]))))) + (((((s[2] + s[66]) + (s[34] + s[98])) + ((s[18] + s[82]) + (s[50] + s[114])))
                  + (((s[10] + s[74]) + (s[42] + s[106])) + ((s[26] + s[90]) + (s[58] + s[122])))) + ((((s[6] + s[70])
                  + (s[38] + s[102])) + ((s[22] + s[86]) + (s[54] + s[118]))) + (((s[14] + s[78]) + (s[46] + s[110]))
                  + ((s[30] + s[94]) + (s[62] + s[126])))))) + ((((((s[1] + s[65]) + (s[33] + s[97])) + ((s[17]
                  + s[81]) + (s[49] + s[113]))) + (((s[9] + s[73]) + (s[41] + s[105])) + ((s[25] + s[89]) + (s[57]
                  + s[121])))) + ((((s[5] + s[69]) + (s[37] + s[101])) + ((s[21] + s[85]) + (s[53] + s[117]))) + (((s[13]
                  + s[77]) + (s[45] + s[109])) + ((s[29] + s[93]) + (s[61] + s[125]))))) + (((((s[3] + s[67]) + (s[35]
                  + s[99])) + ((s[19] + s[83]) + (s[51] + s[115]))) + (((s[11] + s[75]) + (s[43] + s[107])) + ((s[27]
                  + s[91]) + (s[59] + s[123])))) + ((((s[7] + s[71]) + (s[39] + s[103])) + ((s[23] + s[87]) + (s[55]
                  + s[119]))) + (((s[15] + s[79]) + (s[47] + s[111])) + ((s[31] + s[95]) + (s[63] + s[127]))))));
        }
        #noinline function sdot128(const float* x, const float* y, i64 n) -> float {
            float<128> s;
            i64 i = 0;
            while (i + 128 <= n) {
                for 0..i64(128) : j { s[j] += x[i + j] * y[i + j]; }
                i += 128;
            }
            return tree(s);
        }
        function main() -> int {
            float* x = alloc(4 * 1024);
            float* y = alloc(4 * 1024);
            for 0..1024 : k {
                x[k] = float(k % 7) - 3.0;
                y[k] = float(k % 5) + 0.5;
            }
            float ref = 0.0;   // every partial sum an exact half-integer: any order gives these bits
            for 0..1024 : k { ref += x[k] * y[k]; }
            const float got = sdot128(x, y, 1024);
            free(x);
            free(y);
            return got == ref ? 0 : 1;
        }
    )";
    const std::string fn = functionAsm(asmOfZeroExit(src), "sdot128@");
    if (!vecVerdictsApply()) return;
    INFO(fn);
    CHECK(countOf(fn, "vaddss") == 1);   // the last pair; every level above it packed
    CHECK(countOf(fn, "vmovss [rsp") + countOf(fn, "vmovsd [rsp") == 0);   // no lane spilled
}

TEST_CASE("SLP: loop-carried accumulators become vector phis", "[vec][loopvec][slp]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level a process
    CHECK(slpPackedAccumulates("cdot4", "1") == 1);      // four f64 lanes, one ymm
    CHECK(slpPackedAccumulates("cdot16", "1") == 16 / targetLanes(8));   // sixteen: four ymm, two zmm
    CHECK(slpPackedAccumulates("csum8f", "1") == 1);     // eight f32 lanes
    // Four i64 lanes, one ymm at least. An integer sum reassociates, so once the loop unrolls
    // ParallelAcc may split it for its latency: over two ymm, or eight lanes in one zmm.
    const CarriedCounts sumi = slpCarriedCounts("csum4i", "1");
    CHECK(sumi.packed >= 1);
    CHECK(sumi.widest == 8 * targetLanes(8));   // the target's vector: a zmm at 512, ymm below
    // s1 is read outside its own sum, so no four-lane bundle holds it; s2 and s3 still pair
    // as one 128-bit accumulator.
    CHECK(slpPackedAccumulates("cdotpeek", "1") == 1);
    // Two rows' sums over one x (gemv N's four rows a pass): the x loads are each tree's leaf,
    // so both bundles pack, and the loads stay for the other tree's reads.
    const CarriedCounts rows = slpCarriedCounts("cdot2rows", "1");
    CHECK(rows.packed == 2);
    // ... and x is read once a pass: SLP's own CSE merges the two trees' loads of it.
    CHECK(rows.loopVectorReads == 3);
    // The buffer: one vector accumulator, and no store of it -- it lives in a register.
    const CarriedCounts buf = slpCarriedCounts("cdotbuf", "1");
    CHECK(buf.packed == 1);
    CHECK(buf.vectorStores == 0);
    const CarriedCounts buff = slpCarriedCounts("csumbuf8f", "1");   // f32 lanes, a float zero def
    CHECK(buff.packed == 1);
    CHECK(buff.vectorStores == 0);
    // Reduced by a by-value helper: the same, once SRA splits the parameter's copy; whole, the
    // copy keeps the buffer in memory.
    const CarriedCounts tree = carriedCountsWith("cdotbuftree", "sra-split-copies", "1");
    CHECK(tree.packed == 1);
    CHECK(tree.vectorStores == 0);
    CHECK(carriedCountsWith("cdotbuftree", "sra-split-copies", "0").vectorStores > 0);
    // A lane load two nodes read (abs), and float lanes widened to double: one accumulator each.
    CHECK(slpPackedAccumulates("casumbuf", "1") == 1);
    CHECK(slpPackedAccumulates("cdsdotbuf", "1") == 1);
    const CarriedCounts w8 = slpCarriedCounts("cdsdot8buf", "1");
    CHECK(w8.packed == static_cast<int>(8 / targetLanes(8)));
    CHECK(w8.widest == static_cast<int>(8 * targetLanes(8)));
    CHECK(w8.vectorStores == 0);
    // A buffer initialized by a loop full unrolling flattens: the loop vectorizer leaves that
    // loop alone, so the maxima are one packed register in the loop; widened, the buffer's
    // address escaped into the alias check and the maxima ran scalar through memory.
    const CarriedCounts mx = carriedCountsWith("cmaxbuf", "loop-vec-defer-local", "1");
    CHECK(mx.loopMaxPacked == 1);
    CHECK(mx.loopMaxScalar == 0);
    CHECK(mx.vectorStores == 0);
    // With the flag off the init loop widens at 256 bits. Its four doubles are one whole vector, run as
    // one with no tail (choosePartCount), so the buffer still leaves memory and the maxima pack.
    if (runsAtVectorBits(256)) CHECK(carriedCountsWith("cmaxbuf", "loop-vec-defer-local", "0").loopMaxScalar == 0);
    // A coefficient every lane shares does not order them: the lanes' own loads do. One vector
    // accumulator, its update unrolled as f64's is (caxpybuf4).
    const CarriedCounts ax = slpCarriedCounts("caxpybuf8f", "1");
    CHECK(ax.packed == slpPackedAccumulates("caxpybuf4", "1"));
    CHECK(ax.packed > 0);
    CHECK(ax.vectorStores == 0);
    for (const char* fn : {"cdot4", "cdot16", "csum8f", "csum4i", "cdotpeek", "cdot2rows"}) {
        INFO("function " << fn);
        CHECK(slpPackedAccumulates(fn, "0") == 0);
    }
}

// At 512 bits SLP builds zmm trees: a carried bundle of sixteen doubles or floats is one zmm
// accumulator. Before, SLP's widths were ymm and xmm only, so blas's reductions (their 32 or 64
// partial sums) ran in ymm on a 512-bit target while the loop vectorizer's maps ran in zmm.
TEST_CASE("SLP: carried accumulators are zmm at 512 bits", "[vec][loopvec][slp][evex]") {
    if (g_testOptLevel != OptLevel::O2 || !runsAtVectorBits(512)) return;
    const CarriedCounts d16 = slpCarriedCounts("cdot16", "1");
    CHECK(d16.packed == 2);
    CHECK(d16.widest == 64);
    const CarriedCounts f32 = slpCarriedCounts("csumbuf32f", "1");
    CHECK(f32.widest == 64);
    CHECK(f32.vectorStores == 0);
    // Eight floats are a ymm's worth: no zmm to fill.
    CHECK(slpCarriedCounts("csum8f", "1").widest == 32);
    // Each of sixteen lanes read out alone: a lane above the low 128 bits comes out of the zmm in
    // one VEXTRACTF32X4, not a VEXTRACTF64X4 and then a VEXTRACTF128.
    const CarriedCounts in16 = slpCarriedCounts("csumbuf16f", "1");
    CHECK(in16.widest == 64);
    CHECK(in16.extract128 >= 3);
    CHECK(in16.extract256 == 0);
}

// Every lane is its own sum in its own order, so the result is the scalar loop's bit for bit:
// against a reference that walks each lane in turn.
// A half-width block over the main loop's accumulators (blas reduce) keeps them VECTORS,
// written as a zero-or-once loop or as an `if`. The loop's initial values are lanes 0..15 of
// the first loop's vectors, in order, one vector phi a vector: gathered back lane by lane,
// sixteen scalars are live between the loops and four accumulators spill inside the first.
// The `if`'s join merges the lanes in phis; as leaves to SLP, every lane goes scalar there,
// and the half block and the exit tree run as 92 scalar adds.
// The body of the two cases below, at target level `level` (countOpAt: `vmovdqu64` at v4 too).
void slpHalfBlockAt(int level) {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA pipeline's SLP runs at -O2
    for (const char* half : {"while", "if"}) {
        INFO("half step: " << half);
        const std::string src =
            laneDotSource("dot2", "double", 32, half, LaneExit::Tree) + laneDotMain("dot2", "double");
        const std::string fn = functionAsm(asmOfZeroExit(src), "dot2@");
        INFO(fn);
        REQUIRE(!fn.empty());
        CHECK(countOf(fn, "vinsertf128") == 0);   // no gather
        CHECK(countOpAt(level, fn, "vmovdqu [rsp", "vmovdqu64 [rsp") + countOf(fn, "vmovupd [rsp") +
              countOf(fn, "movsd [rsp") == 0);   // no spill
        // The exit tree's whole-vector levels: 32 sums in eight ymm or four zmm, one add fewer.
        CHECK(countOf(fn, (std::string("vaddpd ") + targetVecReg()).c_str()) >=
              static_cast<size_t>(32 / targetLanes(8) - 1));
    }
}

TEST_CASE("SLP: a reduction's half-width block keeps the accumulators as vectors", "[vec][loopvec][slp]") {
    if (runsAtLevel(3)) slpHalfBlockAt(3);
}

TEST_CASE("SLP: a reduction's half-width block keeps the accumulators as vectors (v4)",
          "[vec][loopvec][slp][evex]") {
    if (runsAtLevel(4)) slpHalfBlockAt(4);
}

// BIT LANES (VecPlan::bitLanes): an FP loop that moves a lane's value into a GPR as its bits,
// computes on them as integers and moves them back -- exp's 2^n, `bits(p) + (bits(n + magic) <<
// 52)` -- widens with the moves as nothing (one register, read as the other kind of lane) and
// the integer ops packed at the element's width: vpsllq / vpaddq for f64, vpslld / vpaddd for
// f32. Every lane computes exactly what the scalar function does, so the bits match a scalar
// call for every input.
TEST_CASE("LoopVec: an FP loop's integer ops on its lanes' bits widen as integer lanes", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import std;
        import math;
        #inline function exp_dv(double x) -> double {
            const double n = roundeven(x * 1.4426950408889634);
            double f = fma(n, -0.693145751953125, x);
            f = fma(n, -1.4286068203094172e-06, f);
            double p = fma(0.0082903147161651879, f, 0.041897929296372108);
            p = fma(p, f, 0.16667636194789795);
            p = fma(p, f, 0.49999149530711406);
            p = fma(p, f, 0.99999970718949105);
            p = fma(p, f, 1.0);
            return bit_cast<double>(bit_cast<u64>(p) + (bit_cast<u64>(n + 6755399441055744.0) << 52));
        }
        #inline function exp_fv(float x) -> float {
            const float n = roundeven(x * 1.44269504f);
            float f = fma(n, -0.693145752f, x);
            f = fma(n, -1.42860677e-06f, f);
            float p = fma(0.00829031691f, f, 0.04189789295f);
            p = fma(p, f, 0.166676357f);
            p = fma(p, f, 0.499991506f);
            p = fma(p, f, 0.999999702f);
            p = fma(p, f, 1.0f);
            return bit_cast<float>(bit_cast<u32>(p) + (bit_cast<u32>(n + 12582912.0f) << 23));
        }
        #noinline function vexp_d(i64 n, const double* x, double* y) -> void { for 0..n : i { y[i] = exp_dv(x[i]); } }
        #noinline function vexp_f(i64 n, const float* x, float* y) -> void { for 0..n : i { y[i] = exp_fv(x[i]); } }
        #noinline function one_d(double x) -> double { return exp_dv(x); }
        #noinline function one_f(float x) -> float { return exp_fv(x); }
        function main() -> int {
            double<203> xd;
            double<203> yd;
            float<203> xf;
            float<203> yf;
            for 0..203 : i {
                xd[i] = double(i) * 6.9 - 700.0;
                xf[i] = float(i) * 0.86f - 87.0f;
            }
            vexp_d(203, &xd[0], &yd[0]);
            vexp_f(203, &xf[0], &yf[0]);
            int bad = 0;
            for 0..203 : i {
                if (bit_cast<u64>(yd[i]) != bit_cast<u64>(one_d(xd[i]))) { bad += 1; }
                if (bit_cast<u32>(yf[i]) != bit_cast<u32>(one_f(xf[i]))) { bad += 1; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const std::string d = functionAsm(all, "vexp_d@");
    const std::string f = functionAsm(all, "vexp_f@");
    INFO(d);
    INFO(f);
    const std::string reg = targetVecReg();   // at 512 bits the roundings are VRNDSCALE: a zmm loop
    CHECK(countOf(d, ("vpsllq " + reg).c_str()) >= 1);
    CHECK(countOf(d, ("vpaddq " + reg).c_str()) >= 1);
    CHECK(countOf(f, ("vpslld " + reg).c_str()) >= 1);
    CHECK(countOf(f, ("vpaddd " + reg).c_str()) >= 1);
}

// A RUNTIME STRIDE speculated to be 1 (LLVM LoopAccessAnalysis's SymbolicStrides): `p[i * s]`
// with s a parameter is a unit-stride stream when s == 1, which the loop checks at entry
// (`vec.stride`), running the scalar loop for any other value. A BLAS routine written for any
// increment is called at increment 1 nearly always; blas's beta = 0 zeroing `y[j * inc]` is
// 7% of sgemv T at 256^2 as 256 scalar stores. Inside the vector loop the stride reads 1, so
// the address math folds: no `imul` by it. Strides 1 (widened), 3, -1 and 0 (scalar), exact.
// The body of the two cases below, for vectors named `reg`.
void runtimeStrideAt(const char* reg) {
    const std::string src = R"(
        #noinline function zero_strided(i64 n, float* y, i64 inc) -> void {
            for 0..n : j { y[j * inc] = 0.0; }
        }
        #noinline function axpy_strided(i64 n, double a, const double* x, i64 incx, double* y, i64 incy) -> void {
            for 0..n : j { y[j * incy] = y[j * incy] + a * x[j * incx]; }
        }
        function main() -> int {
            int bad = 0;
            float<300> y;
            for 0..300 : i { y[i] = 1.0; }
            zero_strided(100, &y[0], 1);
            zero_strided(50, &y[100], 3);
            zero_strided(20, &y[299], -1);
            for 0..300 : i {
                const bool zeroed = i < 100 || (i >= 100 && i < 250 && (i - 100) % 3 == 0) || i >= 280;
                if (y[i] != (zeroed ? 0.0 : 1.0)) { bad += 1; }
            }
            y[5] = 7.0;
            zero_strided(9, &y[5], 0);
            if (y[5] != 0.0 || y[6] != 0.0) { bad += 1000; }
            double<200> xd;
            double<400> yd;
            for 0..200 : i { xd[i] = double(i); }
            for 0..400 : i { yd[i] = 1.0; }
            axpy_strided(100, 2.0, &xd[0], 1, &yd[0], 1);
            axpy_strided(50, 2.0, &xd[0], 2, &yd[100], 3);
            for 0..100 : i { if (yd[i] != 1.0 + 2.0 * double(i)) { bad += 1; } }
            for 0..50 : j { if (yd[100 + 3 * j] != 1.0 + 2.0 * double(2 * j)) { bad += 1; } }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    for (const char* name : {"zero_strided@", "axpy_strided@"}) {
        const std::string fn = functionAsm(all, name);
        INFO(fn);
        // The check: before the vector body, the stride compared with 1 and a branch on it to the
        // scalar loop or the vector preheader, whichever the layout falls through to. (Its own
        // block, `vec.stride`, merges into the one before when that one tests nothing: under a
        // masked tail the zero-trip test is the preheader's.)
        std::istringstream lines(fn.substr(0, fn.find("vec.body")));
        std::string line, prev;
        bool checked = false;
        while (std::getline(lines, line)) {
            if (prev.find("cmp ") != std::string::npos && prev.size() > 3 &&
                prev.compare(prev.size() - 3, 3, ", 1") == 0 &&
                (line.find("-> vec.scalar.ph") != std::string::npos || line.find("-> vec.ph") != std::string::npos))
                checked = true;
            prev = line;
        }
        REQUIRE(checked);
        const size_t body = fn.find("vec.body");
        REQUIRE(body != std::string::npos);
        const std::string loop = fn.substr(body, fn.find("jl -> vec.body", body) - body);
        CHECK(loop.find("imul") == std::string::npos);
        CHECK(countOf(loop, reg) >= 4);
    }
}

TEST_CASE("LoopVec: a runtime stride is widened behind a check that it is 1", "[vec][loopvec][exec]") {
    if (runsAtVectorBits(256)) runtimeStrideAt("ymm");
}

TEST_CASE("LoopVec: a runtime stride is widened behind a check that it is 1 (512)", "[vec][loopvec][exec][zmm]") {
    if (runsAtVectorBits(512)) runtimeStrideAt("zmm");
}

// A do-while runs once past its bound, so `bound - init` is its count only when its test holds
// on `init`. With n <= 0 that difference read unsigned was a huge trip: the vector loop stored
// a whole vector (and `vend` wrapped) where the loop writes one element.
TEST_CASE("LoopVec: a do-while entered past its bound runs once", "[vec][loopvec][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
        #noinline function fill_do_while(int* dst, int n, int v) -> void {
            int i = 0;
            do { dst[i] = v; ++i; } while (i < n);
        }
        #noinline function sum_do_while(const i64* a, i64 n) -> i64 {
            i64 s = 0;
            i64 i = 0;
            do { s += a[i]; ++i; } while (i < n);
            return s;
        }
        function main() -> int {
            int<80> a;
            i64<80> b;
            for 0..80 : k { b[k] = i64(k) + 1; }
            int bad = 0;
            for (int n = -5; n <= 40; ++n) {
                for 0..80 : k { a[k] = -1; }
                fill_do_while(&a[0], n, 5);
                const int want = n > 0 ? n : 1;
                for 0..80 : k { if (a[k] != (k < want ? 5 : -1)) { bad += 1; } }
                const i64 w = i64(want);
                if (sum_do_while(&b[0], i64(n)) != w * (w + 1) / 2) { bad += 100; }
            }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// Loop rotation's carried-value cap (a register-pressure signal, max-carried-rotate 14) holds
// for each register file: sgemv T's eight-row update carries eight row pointers, y, j and n
// (11 GPR) and eight broadcast scalars (8 XMM), 19 together. Summed, the loop stays top-tested,
// so the vectorizer, which needs the compare at the latch, leaves it scalar: 3.9x the four-row
// loop's time. Every lane is checked against the rows added in order.
// The body of the two cases below, for vectors named `reg`.
void rotationCapAt(const std::string& reg) {
    const std::string src = R"(
        #noinline function rows8(i64 n, float* y, const float* r0, const float* r1, const float* r2, const float* r3,
                                 const float* r4, const float* r5, const float* r6, const float* r7, float t0,
                                 float t1, float t2, float t3, float t4, float t5, float t6, float t7) -> void {
            for 0..n : j {
                y[j] = (((((((y[j] + t0 * r0[j]) + t1 * r1[j]) + t2 * r2[j]) + t3 * r3[j]) + t4 * r4[j]) +
                        t5 * r5[j]) + t6 * r6[j]) + t7 * r7[j];
            }
        }
        function main() -> int {
            float<256> y;
            float<2048> a;
            for 0..2048 : i { a[i] = float(i % 5); }
            rows8(256, &y[0], &a[0], &a[256], &a[512], &a[768], &a[1024], &a[1280], &a[1536], &a[1792],
                  1.0, 2.0, 0.5, 4.0, 1.0, 2.0, 0.5, 4.0);
            float<8> t;
            t[0] = 1.0; t[1] = 2.0; t[2] = 0.5; t[3] = 4.0; t[4] = 1.0; t[5] = 2.0; t[6] = 0.5; t[7] = 4.0;
            int bad = 0;
            for 0..256 : j {
                float want = 0.0;
                for 0..8 : k { want += t[k] * a[k * 256 + j]; }
                if (y[j] != want) { bad += 1; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // rotation and the vectorizer are -O2's
    const std::string fn = functionAsm(all, "rows8@");
    INFO(fn);
    REQUIRE(fn.find("vec.body") != std::string::npos);
    CHECK(countOf(fn, ("vfmadd231ps " + reg).c_str()) + countOf(fn, ("vfmadd213ps " + reg).c_str()) >= 8);
}

TEST_CASE("LoopVec: a loop under the rotation cap in each register file is rotated and widened",
          "[vec][loopvec][exec]") {
    if (runsAtVectorBits(256)) rotationCapAt("ymm");
}

TEST_CASE("LoopVec: a loop under the rotation cap in each register file is rotated and widened (512)",
          "[vec][loopvec][exec][zmm]") {
    if (runsAtVectorBits(512)) rotationCapAt("zmm");
}

// A carried loop's bundles run in lane order: each one goes after the ops computing its lanes,
// not after the copies into the header phis, which an unrolled reduction lists last lane first.
// Placed after those, eight accumulators' trees run from lane 28 down, each pass reading its two
// cache lines high one first: dsdot 15% slower from DRAM. The loop's loads must not go backwards.
TEST_CASE("SLP: a carried loop's vector trees run in lane order", "[vec][loopvec][slp]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA pipeline's SLP runs at -O2
    const std::string src =
        laneDotSource("dot32", "double", 32, "", LaneExit::Tree) + laneDotMain("dot32", "double");
    const std::string fn = functionAsm(asmOfZeroExit(src), "dot32@");
    INFO(fn);
    const size_t loop = fn.find("while.body");
    REQUIRE(loop != std::string::npos);
    const std::string body = fn.substr(loop, fn.find("jl -> while.body", loop) - loop);
    // Each access's displacement, `[base + index*8 + D]`, in program order.
    std::vector<long> disps;
    for (size_t at = body.find("*8 + "); at != std::string::npos; at = body.find("*8 + ", at + 1))
        disps.push_back(std::stol(body.substr(at + 5)));
    REQUIRE(disps.size() >= 8);
    CHECK(std::is_sorted(disps.begin(), disps.end()));
}

TEST_CASE("SLP: loop-carried accumulators keep every lane's sum exactly", "[vec][loopvec][slp]") {
    const std::string src = std::string("import std;\n") + kSlpCarriedFns + R"(
        function lane_sum(const double* x, const double* y, i64 n, i64 lanes, i64 k) -> double {
            double s = 0.0;
            i64 i = k;
            while (i < n) { s += x[i] * y[i]; i += lanes; }
            return s;
        }
        // Lane k of caxpybuf*: the sum over m passes of w[p] * x[p * lanes + k], fused or not. The
        // unfused product comes from a call, which no contraction reaches across: `s + w * x`
        // written inline is contracted even at -O0.
        #noinline function mul_unfused(double a, double b) -> double { return a * b; }
        #noinline function mul_unfusedf(float a, float b) -> float { return a * b; }
        #noinline function lane_axpy(const double* w, const double* x, i64 m, i64 lanes, i64 k, bool fused) -> double {
            double s = 0.0;
            for 0..m : p { s = fused ? __fma(w[p], x[p * lanes + k], s) : s + mul_unfused(w[p], x[p * lanes + k]); }
            return s;
        }
        #noinline function lane_axpyf(const float* w, const float* x, i64 m, i64 lanes, i64 k, bool fused) -> float {
            float s = 0.0f;
            for 0..m : p { s = fused ? __fma(w[p], x[p * lanes + k], s) : s + mul_unfusedf(w[p], x[p * lanes + k]); }
            return s;
        }
        function main() -> int {
            i64 n = 1024;
            double* x = alloc(8 * n); double* y = alloc(8 * n);
            float* f = alloc(4 * n); i64* w = alloc(8 * n);
            for 0..n : i {
                x[i] = (i % 13) * 0.1 - 0.6; y[i] = 1.0 / (i + 1);
                f[i] = float((i % 7) * 0.3 - 1.0); w[i] = i * 7919 - 400000;
            }
            int bad = 0;
            double r4 = (lane_sum(x, y, n, 4, 0) + lane_sum(x, y, n, 4, 1)) + (lane_sum(x, y, n, 4, 2) + lane_sum(x, y, n, 4, 3));
            if (cdot4(x, y, n) != r4) { bad += 1; }
            if (cdotbuf(x, y, n) != r4) { bad += 32; }
            if (cdotbuftree(x, y, n) != r4) { bad += 1024; }
            // Two rows over one x, each lane its own sum: unfused, or fused when FpContract
            // takes eight chains (it leaves cdot4's four).
            double tb = 0.0;
            const double sa = cdot2rows(y, x, y, n, &tb);
            double<4> lu;
            double<4> lf;
            for 0..i64(4) : k {
                lu[k] = lane_sum(y, y, n, 4, k);
                i64 i = k;
                while (i < n) { lf[k] = __fma(y[i], y[i], lf[k]); i += 4; }
            }
            const double ru = (lu[0] + lu[1]) + (lu[2] + lu[3]);
            const double rf = (lf[0] + lf[1]) + (lf[2] + lf[3]);
            for 0..i64(4) : k {
                lu[k] = lane_sum(x, y, n, 4, k);
                i64 i = k;
                lf[k] = 0.0;
                while (i < n) { lf[k] = __fma(x[i], y[i], lf[k]); i += 4; }
            }
            const double tu = (lu[0] + lu[1]) + (lu[2] + lu[3]);
            const double tf = (lf[0] + lf[1]) + (lf[2] + lf[3]);
            if ((sa != ru && sa != rf) || (tb != tu && tb != tf)) { bad += 16384; }
            // abs and widened lanes, against per-lane loops in the same order.
            double<4> la;
            double<4> ld;
            for 0..i64(4) : k {
                i64 i = k;
                while (i < n) {
                    la[k] += x[i] < 0.0 ? 0.0 - x[i] : x[i];
                    ld[k] += double(f[i]) * double(f[i]);
                    i += 4;
                }
            }
            if (casumbuf(x, n) != (la[0] + la[1]) + (la[2] + la[3])) { bad += 2048; }
            double mxv = x[0];
            for 1..n : i { if (x[i] > mxv) { mxv = x[i]; } }
            if (cmaxbuf(x, n) != mxv) { bad += 8192; }
            if (cdsdotbuf(f, f, n) != (ld[0] + ld[1]) + (ld[2] + ld[3])) { bad += 4096; }
            double<8> l8;
            for 0..i64(8) : k {
                i64 i = k;
                while (i < n) { l8[k] += double(f[i]) * double(f[i]); i += 8; }
            }
            const double r8 = ((l8[0] + l8[1]) + (l8[2] + l8[3])) + ((l8[4] + l8[5]) + (l8[6] + l8[7]));
            if (cdsdot8buf(f, f, n) != r8) { bad += 524288; }
            // The zero-trip edge: the exit's vector phi takes the initial vector there.
            if (cdotbuf(x, y, 0) != 0.0 || cdot4(x, y, 0) != 0.0) { bad += 128; }
            if (cdotbuf(x, y, 4) != (x[0] * y[0] + x[1] * y[1]) + (x[2] * y[2] + x[3] * y[3])) { bad += 256; }
            double r16 = 0.0;
            double<16> l;
            for 0..i64(16) : k { l[k] = lane_sum(x, y, n, 16, k); }
            r16 = ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
                + ((l[8] + l[9]) + (l[10] + l[11])) + ((l[12] + l[13]) + (l[14] + l[15]));
            if (cdot16(x, y, n) != r16) { bad += 2; }
            float<8> fl;
            for 0..i64(8) : k {
                float s = 0.0;
                i64 i = k;
                while (i < n) { s += f[i]; i += 8; }
                fl[k] = s;
            }
            const float rf8 = ((fl[0] + fl[1]) + (fl[2] + fl[3])) + ((fl[4] + fl[5]) + (fl[6] + fl[7]));
            if (csum8f(f, n) != rf8) { bad += 4; }
            if (csumbuf8f(f, n) != rf8) { bad += 64; }
            if (csumbuf8f(f, 0) != 0.0 || csum8f(f, 0) != 0.0) { bad += 512; }
            float<32> l32;
            for 0..i64(32) : k {
                float s = 0.0;
                i64 i = k;
                while (i < n) { s += f[i]; i += 32; }
                l32[k] = s;
            }
            float<8> t32;
            for 0..i64(8) : k { t32[k] = (l32[k] + l32[k + 8]) + (l32[k + 16] + l32[k + 24]); }
            const float rf32 = ((t32[0] + t32[1]) + (t32[2] + t32[3])) + ((t32[4] + t32[5]) + (t32[6] + t32[7]));
            if (csumbuf32f(f, n) != rf32) { bad += 131072; }
            float<16> l16;
            for 0..i64(16) : k {
                float s = 0.0;
                i64 i = k;
                while (i < n) { s += f[i]; i += 16; }
                l16[k] = s;
            }
            float rf16 = 0.0;
            for 0..i64(16) : k { rf16 += l16[k]; }
            if (csumbuf16f(f, n) != rf16) { bad += 262144; }
            i64 iw = 0;
            for 0..n : i { iw += w[i]; }
            if (csum4i(w, n) != iw) { bad += 8; }
            // cdotpeek: s1 as it runs, added into `peek` once a step, s2 and s3 as their own lanes.
            double s1 = 0.0;
            double peek = 0.0;
            i64 j = 1;
            while (j < n) { s1 += x[j] * y[j]; peek += s1; j += 4; }
            double rp = (lane_sum(x, y, n, 4, 0) + s1) + (lane_sum(x, y, n, 4, 2) + lane_sum(x, y, n, 4, 3)) + peek;
            if (cdotpeek(x, y, n) != rp) { bad += 16; }
            // A shared coefficient: each lane its own sum over the passes, unfused or fused.
            float<8> au;
            float<8> af;
            for 0..i64(8) : k {
                au[k] = lane_axpyf(f, f, n / 8, 8, k, false);
                af[k] = lane_axpyf(f, f, n / 8, 8, k, true);
            }
            const float cu = ((au[0] + au[1]) + (au[2] + au[3])) + ((au[4] + au[5]) + (au[6] + au[7]));
            const float cf = ((af[0] + af[1]) + (af[2] + af[3])) + ((af[4] + af[5]) + (af[6] + af[7]));
            const float cs = caxpybuf8f(f, f, n / 8);
            if (cs != cu && cs != cf) { bad += 32768; }
            double<4> du;
            double<4> dfm;
            for 0..i64(4) : k {
                du[k] = lane_axpy(y, x, n / 4, 4, k, false);
                dfm[k] = lane_axpy(y, x, n / 4, 4, k, true);
            }
            const double dcu = (du[0] + du[1]) + (du[2] + du[3]);
            const double dcf = (dfm[0] + dfm[1]) + (dfm[2] + dfm[3]);
            const double ds = caxpybuf4(y, x, n / 4);
            if (ds != dcu && ds != dcf) { bad += 65536; }
            free(x); free(y); free(f); free(w);
            return bad;
        }
    )";
    Runtime rt;
    auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(*r == 0);
}

// A ymm function's scalar max / min is VEX-encoded. As a legacy MAXSD, the dirty upper
// halves force a VZEROUPPER in front of it -- INSIDE the scalar tail loop, paid every
// iteration (blas's dasum: `vsubsd ; vzeroupper ; maxsd` per remainder element).
static const char* kAsumTail = R"(
#noinline function asum(const double* x, i64 n) -> double {
    double s = 0.0;
    for 0..n : i {
        const double a = x[i];
        const double na = 0.0 - a;
        s += a > na ? a : na;
    }
    return s;
}
#noinline function pick(const double* x, const double* y, double* out, i64 n) -> void {
    for 0..n : i { const double a = x[i]; const double b = y[i]; out[i] = a > b ? a : b; }
}
)";

TEST_CASE("ymm: a scalar max in a vectorized function is VEX-encoded", "[vec][loopvec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the vector loop exists at -O2
    const std::string src = std::string(kAsumTail) + "function main() -> int { return 0; }\n";
    const std::string body = functionAsm(codeDumpOf(src, "asm"), "asum@");
    REQUIRE(!body.empty());
    CHECK(countOf(body, "ymm") > 0);
    CHECK(countOf(body, "  maxsd ") == 0);
    CHECK(countOf(body, "vmaxsd ") > 0);
}

TEST_CASE("ymm Exec: the VEX scalar max keeps every value", "[vec][loopvec][exec]") {
    const std::string src = std::string("import memory;\n") + kAsumTail + R"(
        function main() -> int {
            double* x = alloc(40 * 8);
            int bad = 0;
            for 0..40 : n {
                double e = 0.0;
                for 0..n : i {
                    x[i] = (i % 3 == 0) ? 0.0 - double(i) : double(i) * 0.5;
                    e += i % 3 == 0 ? double(i) : double(i) * 0.5;
                }
                if (asum(x, n) != e) { bad += 1; }
            }
            // The operand order: the second operand wins on a NaN and on a tie of zeros.
            // Three elements, so only the scalar tail runs.
            double* y = alloc(3 * 8);
            double* o = alloc(3 * 8);
            const double zero = 0.0;
            x[0] = zero / zero; y[0] = 1.0;
            x[1] = 0.0 - zero;  y[1] = zero;
            x[2] = 2.0;         y[2] = 0.0 - 3.0;
            pick(x, y, o, 3);
            if (o[0] != 1.0) { bad += 100; }
            if (1.0 / o[1] < 0.0) { bad += 200; }
            if (o[2] != 2.0) { bad += 400; }
            free(x); free(y); free(o);
            return bad;
        }
    )";
    // 0 is correct; otherwise the number of lengths whose sum came out wrong, plus 100 / 200
    // / 400 for a max that took the wrong operand on a NaN / a zero tie / ordinary values.
    Runtime rt;
    auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(*r == 0);
}

// math's IEEE ops widen in a loop: sqrt, the roundings, fma, fabs, copysign and negation,
// in double and float -- and division (without it in `packedOf`, a `/` loop stays scalar
// `divsd` where `*` becomes `vmulpd`).
// Off vs on over lengths 0..37, with a NaN, a negative zero, ties, x / 0 and 0 / 0 among
// the inputs; at -O2 every loop is admitted.
TEST_CASE("LoopVec: math's IEEE ops widen, f64 and f32", "[vec][loopvec][math][vec-differential]") {
    const std::string src = R"(
        import std;
        import math;
        import memory;
        #noinline function v_sqrt(double* x, double* z, i64 n) -> void { for 0..n : i { z[i] = sqrt(x[i]); } }
        #noinline function v_floor(double* x, double* z, i64 n) -> void { for 0..n : i { z[i] = floor(x[i]); } }
        #noinline function v_even(double* x, double* z, i64 n) -> void { for 0..n : i { z[i] = roundeven(x[i]); } }
        #noinline function v_fma(double* x, double* y, double* z, i64 n) -> void { for 0..n : i { z[i] = fma(x[i], y[i], z[i]); } }
        #noinline function v_fabs(double* x, double* z, i64 n) -> void { for 0..n : i { z[i] = fabs(x[i]); } }
        #noinline function v_copysign(double* x, double* y, double* z, i64 n) -> void { for 0..n : i { z[i] = copysign(x[i], y[i]); } }
        #noinline function v_neg(double* x, double* z, i64 n) -> void { for 0..n : i { z[i] = -x[i]; } }
        #noinline function f_sqrt(float* x, float* z, i64 n) -> void { for 0..n : i { z[i] = sqrt(x[i]); } }
        #noinline function f_trunc(float* x, float* z, i64 n) -> void { for 0..n : i { z[i] = trunc(x[i]); } }
        #noinline function f_fma(float* x, float* y, float* z, i64 n) -> void { for 0..n : i { z[i] = fma(x[i], y[i], z[i]); } }
        #noinline function f_fabs(float* x, float* z, i64 n) -> void { for 0..n : i { z[i] = fabs(x[i]); } }
        #noinline function f_neg(float* x, float* z, i64 n) -> void { for 0..n : i { z[i] = -x[i]; } }
        #noinline function v_div(double* x, double* y, double* z, i64 n) -> void { for 0..n : i { z[i] = x[i] / y[i]; } }
        #noinline function f_div(float* x, float* y, float* z, i64 n) -> void { for 0..n : i { z[i] = x[i] / y[i]; } }
        function main() -> int {
            double* x = alloc(8 * 40);
            double* y = alloc(8 * 40);
            double* z = alloc(8 * 40);
            float* xf = alloc(4 * 40);
            float* yf = alloc(4 * 40);
            float* zf = alloc(4 * 40);
            i64 h = 7;
            for 0..38 : n {
                for 0..40 : i {
                    x[i] = double(i * 3 - 50) * 0.5;   // halves: ties for roundeven
                    y[i] = double(i % 5 - 2);
                    xf[i] = float(x[i]);
                    yf[i] = float(y[i]);
                }
                x[4] = -0.0;
                x[9] = 0.0 / 0.0;
                x[12] = 0.0;   // y[12] is 0 too: 0 / 0
                xf[4] = float(-0.0);
                xf[12] = float(0.0);
                for 0..13 : k {
                    for 0..40 : i { z[i] = 0.25; zf[i] = float(0.25); }
                    if (k == 0) { v_sqrt(x, z, n); }
                    if (k == 1) { v_floor(x, z, n); }
                    if (k == 2) { v_even(x, z, n); }
                    if (k == 3) { v_fma(x, y, z, n); }
                    if (k == 4) { v_fabs(x, z, n); }
                    if (k == 5) { v_copysign(x, y, z, n); }
                    if (k == 6) { v_neg(x, z, n); }
                    if (k == 7) { f_sqrt(xf, zf, n); }
                    if (k == 8) { f_trunc(xf, zf, n); }
                    if (k == 9) { f_fma(xf, yf, zf, n); f_fabs(xf, zf, n / 2); }
                    if (k == 10) { f_neg(xf, zf, n); }
                    if (k == 11) { v_div(x, y, z, n); }
                    if (k == 12) { f_div(xf, yf, zf, n); }
                    for 0..40 : i {
                        h = h * 31 + i64(bit_cast<u64>(z[i]) >> 20) + bit_cast<u32>(zf[i]);
                        h = h & 0x3FFFFFFFFFFF;
                    }
                }
            }
            free(x); free(y); free(z); free(xf); free(yf); free(zf);
            return int(h & 0x3FFFFFFF);
        }
    )";
    const std::vector<LoopVecReport> reports = requireScalarResult(src, 870963233);
    if (!vecVerdictsApply()) return;
    for (const char* fn : {"v_sqrt@", "v_floor@", "v_even@", "v_fma@", "v_fabs@", "v_copysign@", "v_neg@",
                           "f_sqrt@", "f_trunc@", "f_fma@", "f_fabs@", "f_neg@", "v_div@", "f_div@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
    }
    // At 512 bits the roundings are VRNDSCALEPD / PS (VROUND's EVEX form), a zmm of lanes.
    if (runsAtVectorBits(512)) {
        for (const auto& [fn, vf] : std::vector<std::pair<const char*, int>>{{"v_floor@", 8}, {"v_even@", 8}, {"f_trunc@", 16}}) {
            const LoopVecReport r = reportFor(reports, fn);
            INFO(describe(r));
            CHECK(r.vf == vf);
        }
    }
    // The scalar tails stay VEX in these ymm functions, so no VZEROUPPER lands inside a loop:
    // a legacy `andpd` / `roundss` / `sqrtss` with no VEX twin puts one in every iteration of
    // the scalar loop. (The program returns a hash, which the off / on run above compared.)
    const std::string dump = codeDumpOf(src, "asm");
    for (const char* fn : {"v_sqrt@", "v_floor@", "v_fabs@", "v_copysign@", "v_neg@", "f_sqrt@",
                           "f_trunc@", "f_fabs@", "f_neg@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << ":\n" << body);
        REQUIRE(!body.empty());
        CHECK(vzeroupperLoopLabel(body).empty());
    }
}

// The same in blas's dasum / sasum: their scalar tails follow ymm code on a path the upper
// halves may be dirty on, and a legacy `andpd` for `fabs` puts a VZEROUPPER at the top of
// both scalar loops. The VEX twins keep them out.
TEST_CASE("LoopVec: blas's abs reductions keep VZEROUPPER out of their loops",
          "[vec][loopvec][math]") {
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string src = R"(
        import blas;
        function main() -> int {
            double<4> x;
            float<4> y;
            return dasum(4, &x[0], 1) + double(sasum(4, &y[0], 1)) == 0.0 ? 0 : 1;
        }
    )";
    const std::string dump = codeDumpWithImportsOf(src, "asm");
    for (const char* fn : {"blas.dasum@", "blas.sasum@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << ":\n" << body);
        REQUIRE(!body.empty());
        // abs is one op a vector: an AND, as `vpand` when it reads its load from memory.
        size_t ands = 0;
        for (const char* op : {"vandpd ymm", "vandpd zmm", "vpand ymm", "vpandq ymm", "vpandq zmm"})
            ands += countOf(body, op);
        CHECK(ands > 0);
        CHECK(vzeroupperLoopLabel(body).empty());
    }
}

// LICM promotes an FP field of a stack object. A `double<16>` of lane maxima filled in a
// loop and then passed by value to a reduction that is NOT inlined: with every lane declined
// ("FP class has no base-register-free slot form"), the lanes stay in memory and SLP sees
// sixteen one-store streams -- 16 scalar `vmaxsd` where the inlined shape is 4 `vmaxpd`. Values against a naive scan at every length 0..70; at
// -O2 the loop packs.
TEST_CASE("LICM: an FP field of a stack buffer promotes, so its lanes vectorize",
          "[cfg][licm][vec][exec]") {
    const std::string src = R"(
        import std;
        function larger(double a, double b) -> double { return a > b ? a : b; }
        #noinline function lanemax(const double<16> s) -> double {
            double m = s[0];
            for 1..16 : k { m = larger(m, s[k]); }
            return m;
        }
        #noinline function maxval(i64 n, const double* x) -> double {
            const double none = -1.0 / 0.0;
            i64 lanes = n - n % 16;
            double<16> s;
            for 0..16 : k { s[k] = none; }
            i64 i = 0;
            const i64 step = 16;
            while (i < lanes) {
                for 0..step : k {
                    const double a = x[i + k];
                    s[k] = a > s[k] ? a : s[k];
                }
                i += 16;
            }
            double best = lanemax(s);
            for lanes..n : j { best = larger(best, x[j]); }
            return best;
        }
        function main() -> int {
            double* x = alloc(8 * 70);
            int bad = 0;
            for 0..71 : n {
                for 0..70 : i { x[i] = double((i * 37 + n * 11) % 97) - 50.0; }
                double want = -1.0 / 0.0;
                for 0..n : i { want = larger(want, x[i]); }
                if (maxval(n, x) != want) { bad += 1; }
            }
            free(x);
            return bad;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string body = functionAsm(asmOfZeroExit(src), "maxval@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(body.find("vmaxpd") != std::string::npos);
}

// LICM promotes FP fields of a stack buffer itself, where SRA cannot (the buffer is read at
// a run-time index after the loop). Two ways to leave lanes stored to the frame on every
// iteration: declining an FP location in a frame slot (no base-register-free FP load /
// store), and bounding the promotion rounds by the loop's BLOCK count, which promotes two
// of a one-block loop's four lanes. Values
// against the same function with slot promotion off; at -O2 the loop body stores nothing
// to the frame.
static const char* const kFrameLanesSrc = R"(
        #noinline function lanes(i64 n, const double* x, i64 j) -> double {
            double<4> s;
            for 0..n : i {
                s[0] = s[0] + x[i];
                s[1] = s[1] * 0.5 + x[i];
                s[2] = s[2] - x[i];
                s[3] = s[3] + x[i] * x[i];
            }
            return s[j];
        }
        function main() -> int {
            double<8> x;
            for 0..8 : i { x[i] = double(i); }
            int bad = 0;
            if (lanes(8, &x[0], 0) != 28.0) { bad += 1; }
            if (lanes(8, &x[0], 1) != 12.015625) { bad += 2; }
            if (lanes(8, &x[0], 2) != -28.0) { bad += 4; }
            if (lanes(8, &x[0], 3) != 140.0) { bad += 8; }
            if (lanes(0, &x[0], 3) != 0.0) { bad += 16; }
            return bad;
        }
    )";

TEST_CASE("LICM: with slot promotion off a frame buffer's lanes keep their values (needs PHORM_LICM_PROMOTE_SLOTS=0)",
          "[.licm-promote-slots-off]") {
    requireLegFlag("licm-promote-slots", 0, "licm-promote-slots-off");
    requireRunsClean(Strng(kFrameLanesSrc), 0);
}

TEST_CASE("LICM: every FP lane of a frame buffer a loop updates is promoted",
          "[cfg][licm][exec]") {
    const std::string src = kFrameLanesSrc;
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string body = functionAsm(asmOfZeroExit(src), "lanes@");
    INFO(body);
    const size_t loop = body.find("rangefor.body");
    REQUIRE(loop != std::string::npos);
    const std::string inLoop = body.substr(loop, body.find("jl -> rangefor.body", loop) - loop);
    CHECK(inLoop.find("movsd [rsp") == std::string::npos);
    CHECK(inLoop.find("movsd [rbp") == std::string::npos);
}

// A LANE-USER SEED: scalar ops reading a carried vector's lanes,
// lane for lane, become one vector op on it whatever their other operands are -- here loads of
// `w`, which no store seeds. `wdiv`'s exit divides each lane by its weight before an in-order
// sum: one `vdivpd` for four divides, each lane's quotient its scalar's, so the sum is bit for
// bit the scalar order's. `wdot`'s products are bundled too: their readers are the adds of
// the exit's sum, a loop as written, which FpContract leaves unfused (Ssa::FpRecurrenceMark),
// so a vector multiply rounds each product as the scalar one does and the adds stay in order.
TEST_CASE("SLP: ops over a carried vector's lanes and loads become one vector op", "[vec][slp][exec]") {
    const std::string kernel = R"(
        #noinline function KERNEL(i64 n, const double* x, const double* y, const double* w) -> double {
            double<4> s;
            const i64 lanes = 4;
            const i64 m = n - n % lanes;
            i64 i = 0;
            while (i < m) {
                for 0..lanes : k { s[k] += x[i + k] * y[i + k]; }
                i += lanes;
            }
            double sum = 0.0;
            for 0..lanes : k { sum += s[k] OP w[k]; }
            return sum;
        }
    )";
    auto kernelOf = [&](const char* name, const char* op) {
        std::string k = kernel;
        k.replace(k.find("KERNEL"), 6, name);
        k.replace(k.find("OP w"), 2, op);
        return k;
    };
    // The reference walks each lane's sum in the loop's order, then the exit's.
    const std::string src = kernelOf("wdiv", "/") + kernelOf("wdot", "*") + R"(
        function main() -> int {
            double<200> x;
            double<200> y;
            double<4> w;
            for 0..200 : i {
                x[i] = double(i % 7) + 0.25;
                y[i] = 2.0;
            }
            for 0..4 : k { w[k] = double(k) + 1.5; }
            double quot = 0.0;
            double prod = 0.0;
            for 0..4 : k {
                double lane = 0.0;
                for 0..50 : j { lane += x[4 * j + k] * y[4 * j + k]; }
                quot += lane / w[k];
                prod += lane * w[k];
            }
            int bad = 0;
            if (wdiv(200, &x[0], &y[0], &w[0]) != quot) { bad += 1; }
            if (wdot(200, &x[0], &y[0], &w[0]) != prod) { bad += 2; }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA pipeline's SLP runs at -O2
    const std::string div = functionAsm(all, "wdiv@");
    const std::string dot = functionAsm(all, "wdot@");
    INFO(div);
    INFO(dot);
    REQUIRE(!div.empty());
    REQUIRE(!dot.empty());
    CHECK(countOf(div, "vdivpd ymm") == 1);
    CHECK(countOf(div, "vdivsd") == 0);
    // The loop's (once a copy, unrolled) and the exit's four products, none left scalar.
    CHECK(countOf(dot, "vmulpd ymm") >= 2);
    CHECK(countOf(dot, "vmulsd") == 0);
    CHECK(countOf(dot, "vfmadd") == 0);
    CHECK(countOf(dot, "vaddsd") == 4);
}

// The 4-row block of a Cholesky panel (the robots engine's cholPanel2x4, vectorization item 26),
// as slp_transpose_selftest's panel4: four rows' dot products with a pivot row carried as four
// `double<4>` accumulators, each reduced pairwise (`(s[0] + s[2]) + (s[1] + s[3])`, four rows at
// a time: a 4x4 transpose), then a solve over the four rows' elements at one column, loaded
// before a branch and inside one, the results stored back to the four rows. Each step reads
// lane k of four different vectors or one element of four rows, so no seed started there and
// the whole tail ran scalar: 32 extracts, 24 adds and the solve one lane at a time. Now the
// reduction is unpck and vperm2f128 (4 + 4) and 32-byte adds, the rows' elements vmovsd +
// vmovhpd + vinsertf128 where the tree runs, the solve 32-byte ops on both arms. The self-test
// checks the values, every bit, in every configuration; this, the code.
TEST_CASE("SLP: a 4-row panel's transposed reduction and gathered rows become vector ops", "[vec][slp]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA pipeline's SLP runs at -O2
    const std::string all = codeDumpOf(readRepoFile("scripts/selftests/slp_transpose_selftest.phorm"), "asm",
                                       repoRoot() + "scripts/selftests");
    const std::string fn = functionAsm(all, "panel4@");
    INFO(fn);
    REQUIRE(!fn.empty());
    // The transpose: a column each, its unpcks shared with the column two lanes on.
    CHECK(countOf(fn, "vperm2f128") == 4);
    CHECK(countOf(fn, "vunpcklpd ymm") + countOf(fn, "vunpckhpd ymm") == 4);
    // The rows' elements: c before the branch and x on its arm, each gathered where its tree runs.
    CHECK(countOf(fn, "vmovhpd") >= 4);
    // No lane computed alone: the reduction's adds and the solve are all packed.
    CHECK(countOf(fn, "vaddsd") == 0);
    CHECK(countOf(fn, "vsubsd") == 0);
    CHECK(countOf(fn, "vmulsd") == 0);
}

// The same pairwise reduction of four rows' accumulators in gemv's shape (blas dot4): each sum
// goes on as a scalar, into a tail loop's chain and a strided update of y, never into a lane-wise
// op. Transposed, the four sums take 8 shuffles and 3 adds and then 4 extracts: as many
// instructions as each vector's own fold (extract and add, twice) and a longer chain, +2.6%
// cycles on a gemv at the robots solver's shapes. So no transpose: four folds. Every bit against
// one row at a time.
TEST_CASE("SLP: four rows' sums that go on as scalars are each vector's own fold, not a transpose",
          "[vec][slp][exec]") {
    const std::string src = R"(
        import memory;   // bit_cast
        #noinline function rows4(const double* a, i64 lda, const double* x, i64 n, double alpha, double* y,
                                 i64 incy) -> void {
            const double* r0 = a;
            const double* r1 = a +@ lda;
            const double* r2 = a +@ 2 * lda;
            const double* r3 = a +@ 3 * lda;
            double<4> s0;
            double<4> s1;
            double<4> s2;
            double<4> s3;
            for 0..4 : q { s0[q] = 0.0; s1[q] = 0.0; s2[q] = 0.0; s3[q] = 0.0; }
            const i64 m = n - n % 4;
            i64 j = 0;
            while (j < m) {
                for 0..i64(4) : q {
                    s0[q] += r0[j + q] * x[j + q];
                    s1[q] += r1[j + q] * x[j + q];
                    s2[q] += r2[j + q] * x[j + q];
                    s3[q] += r3[j + q] * x[j + q];
                }
                j += 4;
            }
            double d0 = (s0[0] + s0[2]) + (s0[1] + s0[3]);
            double d1 = (s1[0] + s1[2]) + (s1[1] + s1[3]);
            double d2 = (s2[0] + s2[2]) + (s2[1] + s2[3]);
            double d3 = (s3[0] + s3[2]) + (s3[1] + s3[3]);
            for m..n : t {
                d0 += r0[t] * x[t];
                d1 += r1[t] * x[t];
                d2 += r2[t] * x[t];
                d3 += r3[t] * x[t];
            }
            y[0] += alpha * d0;
            y[incy] += alpha * d1;
            y[2 * incy] += alpha * d2;
            y[3 * incy] += alpha * d3;
        }
        // The same sums as sixteen chains of one array (fp-contract fuses a loop's products only
        // with eight chains or more, so the reference keeps rows4's count), each row's reduced,
        // finished and added one at a time.
        #noinline function ref4(const double* a, i64 lda, const double* x, i64 n, double alpha, double* y,
                                i64 incy) -> void {
            double<16> s;
            for 0..16 : q { s[q] = 0.0; }
            const i64 m = n - n % 4;
            i64 j = 0;
            while (j < m) {
                for 0..i64(16) : q { s[q] += a[(q / 4) * lda + j + q % 4] * x[j + q % 4]; }
                j += 4;
            }
            for 0..i64(4) : r {
                double d = (s[4 * r] + s[4 * r + 2]) + (s[4 * r + 1] + s[4 * r + 3]);
                for m..n : t { d += a[r * lda + t] * x[t]; }
                y[r * incy] += alpha * d;
            }
        }
        function main() -> int {
            const i64 lda = 40;
            double* a = alloc(size_t(4 * lda) * 8);
            double* x = alloc(size_t(lda) * 8);
            double* y = alloc(size_t(12) * 8);
            double* ry = alloc(size_t(12) * 8);
            u64 g = 0x9E3779B97F4A7C15;
            for 0..4 * lda : k {
                g = g * u64(6364136223846793005) + u64(1442695040888963407);
                a[k] = double(g >> 11) * (1.0 / 9007199254740992.0) - 0.5;
            }
            for 0..lda : k { x[k] = 0.25 + 0.01 * double(k % 7); }
            int bad = 0;
            for 21..lda : n {   // tails of 0 to 3
                for 0..12 : k { y[k] = 0.5; ry[k] = 0.5; }
                rows4(a, lda, x, n, 1.5, y, 3);
                ref4(a, lda, x, n, 1.5, ry, 3);
                for 0..12 : k { if (bit_cast<u64>(y[k]) != bit_cast<u64>(ry[k])) { bad += 1; } }
            }
            free(a); free(x); free(y); free(ry);
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA pipeline's SLP runs at -O2
    const std::string fn = functionAsm(all, "rows4@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(countOf(fn, "vperm2f128") == 0);
    CHECK(countOf(fn, "vunpcklpd ymm") + countOf(fn, "vunpckhpd ymm") == 0);
}

// Eight systems of a batched tridiagonal solve down both sweeps in fixed lanes, d, b and the
// first failing pivot carried from row to row (the source shape of a blocked batch). Every lane
// is a loop-carried recurrence -- `dc[k]` is the next row's pivot, stored and read again -- and
// its failure flag a select of an i64 on an f64 compare (`inf[k] == 0 && p <= 0 ? i + 1 :
// inf[k]`), so the row is one SLP tree over carried phis: divides, multiplies and subtracts
// over two ymm halves, and the select as compare masks and blends. Against a reference solving
// one system at a time with the same operations in the same order, every bit and every flag;
// pivots fail at rows 3 and 6 in two systems, 0 in a third.
TEST_CASE("SLP: a fixed-width body's carried lanes, divides and select become vector ops", "[vec][slp][exec]") {
    const std::string src = R"(
        import memory;   // bit_cast
        #noinline function walk8(double* d, double* e, double* b, i64* info, i64 n, i64 m, i64 s0) -> void {
            double<8> dc;
            double<8> bc;
            i64<8> inf;
            for 0..i64(8) : k {
                dc[k] = d[s0 + k];
                bc[k] = b[s0 + k];
                inf[k] = 0;
            }
            for 0..n - 1 : i {
                double* er = e +@ (i * m + s0);
                double* dn = d +@ ((i + 1) * m + s0);
                double* bn = b +@ ((i + 1) * m + s0);
                for 0..8 : k {
                    const double p = dc[k];
                    inf[k] = inf[k] == 0 && p <= 0.0 ? i + 1 : inf[k];
                    const double ev = er[k];
                    const double q = ev / p;
                    er[k] = q;
                    const double dnew = dn[k] - q * ev;
                    dn[k] = dnew;
                    dc[k] = dnew;
                    const double bnew = bn[k] - bc[k] * q;
                    bn[k] = bnew;
                    bc[k] = bnew;
                }
            }
            double* bl = b +@ ((n - 1) * m + s0);
            for 0..8 : k {
                inf[k] = inf[k] == 0 && dc[k] <= 0.0 ? n : inf[k];
                const double x = bl[k] / dc[k];
                bl[k] = x;
                bc[k] = x;
            }
            for 0..n - 1 : q {
                const i64 i = n - 2 - q;
                double* br = b +@ (i * m + s0);
                const double* dr = d +@ (i * m + s0);
                const double* er = e +@ (i * m + s0);
                for 0..8 : k {
                    const double x = br[k] / dr[k] - bc[k] * er[k];
                    br[k] = x;
                    bc[k] = x;
                }
            }
            for 0..i64(8) : k { info[s0 + k] = inf[k]; }
        }
        #noinline function one(double* d, double* e, double* b, i64* info, i64 n, i64 m, i64 s) -> void {
            i64 f = 0;
            for 0..n - 1 : i {
                const double p = d[i * m + s];
                f = f == 0 && p <= 0.0 ? i + 1 : f;
                const double ev = e[i * m + s];
                const double q = ev / p;
                e[i * m + s] = q;
                d[(i + 1) * m + s] = d[(i + 1) * m + s] - q * ev;
                b[(i + 1) * m + s] = b[(i + 1) * m + s] - b[i * m + s] * q;
            }
            f = f == 0 && d[(n - 1) * m + s] <= 0.0 ? n : f;
            b[(n - 1) * m + s] = b[(n - 1) * m + s] / d[(n - 1) * m + s];
            for 0..n - 1 : q {
                const i64 i = n - 2 - q;
                b[i * m + s] = b[i * m + s] / d[i * m + s] - b[(i + 1) * m + s] * e[i * m + s];
            }
            info[s] = f;
        }
        function main() -> int {
            const i64 n = 12;
            const i64 m = 24;
            const size_t bytes = size_t(n * m) * 8;
            double* d = alloc(bytes); double* e = alloc(bytes); double* b = alloc(bytes);
            double* rd = alloc(bytes); double* re = alloc(bytes); double* rb = alloc(bytes);
            i64* info = alloc(size_t(m) * 8); i64* rinfo = alloc(size_t(m) * 8);
            u64 g = 0x9E3779B97F4A7C15;
            for 0..n * m : j {
                g = g * u64(6364136223846793005) + u64(1442695040888963407);
                const double u = double(g >> 11) * (1.0 / 9007199254740992.0);
                d[j] = 4.0 + u; e[j] = 0.5 * u - 0.25; b[j] = u - 0.5;
            }
            d[3 * m + 2] = -1.0;    // system 2 fails at row 3
            d[6 * m + 13] = -2.0;   // 13 at row 6
            d[0 * m + 20] = 0.0;    // 20 at row 0
            for 0..n * m : j { rd[j] = d[j]; re[j] = e[j]; rb[j] = b[j]; }
            i64 s0 = 0;
            while (s0 < m) {
                walk8(d, e, b, info, n, m, s0);
                s0 += 8;
            }
            for 0..m : s { one(rd, re, rb, rinfo, n, m, s); }
            int bad = 0;
            for 0..n * m : j {
                if (bit_cast<u64>(d[j]) != bit_cast<u64>(rd[j]) || bit_cast<u64>(e[j]) != bit_cast<u64>(re[j]) ||
                    bit_cast<u64>(b[j]) != bit_cast<u64>(rb[j])) { bad += 1; }
            }
            for 0..m : s { if (info[s] != rinfo[s]) { bad += 100; } }
            if (info[2] != 4 || info[13] != 7 || info[20] != 1) { bad += 1000; }
            free(d); free(e); free(b); free(rd); free(re); free(rb); free(info); free(rinfo);
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA pipeline's SLP runs at -O2
    const std::string w = functionAsm(all, "walk8@");
    INFO(w);
    REQUIRE(!w.empty());
    // The rows' loops are versioned on a check that e, d and b do not meet within a row; their
    // scalar fallbacks keep their divides.
    // Two ymm a sweep's row, and the last row's; a zmm does two ymm's lanes (a row loop is one
    // zmm graph at 512 bits).
    CHECK(countOf(w, "vdivpd ymm") + 2 * countOf(w, "vdivpd zmm") >= 6);
    // The failure flags: a VBLENDV a ymm half, or at 512 bits one VBLENDMPD on a k mask.
    CHECK(countOf(w, "blendv") + 2 * countOf(w, "vblendmpd zmm") >= 2);
}

// THE LANE REPACK (the lane-user seed's lanes-with-lanes case, under the same flag): a carried
// reduction's fixed exit tree that pairs lane k of one accumulator with lane k of another
// reduces whole vectors -- three `vaddpd ymm`, a half `vaddpd xmm` and one scalar add for
// sixteen doubles, where extracting every lane and adding in scalar is 27 ops. Each lane computes exactly its scalar op, so the bits do not
// move: values with the repack on and off, f64 (16 lanes) and f32 (32 lanes, two half levels),
// every length 0..100; at -O2 the half ops only the repack makes. `maxd`'s tree is maxes
// (`a > b ? a : b`), which reach SLP only if-converted: with sixteen lanes live after the
// loop, the pressure gate must not keep every one a branch: a max whose inputs are the
// compare's own operands adds no live value.
static std::string laneRepackSource() {
    return std::string("import memory;\n") + laneDotSource("dotd", "double", 16, "", LaneExit::Tree) +
                            laneDotSource("dotf", "float", 32, "", LaneExit::Tree) + R"(
        function larger(double a, double b) -> double { return a > b ? a : b; }
        #noinline function maxd(i64 n, const double* x) -> double {
            const double none = -1.0 / 0.0;
            double<16> s;
            for 0..16 : k { s[k] = none; }
            const i64 lanes = 16;
            const i64 m = n - n % lanes;
            i64 i = 0;
            while (i < m) {
                for 0..lanes : k { s[k] = larger(x[i + k], s[k]); }
                i += lanes;
            }
            double best = larger(larger(larger(larger(s[0], s[8]), larger(s[4], s[12])), larger(larger(s[2], s[10]), larger(s[6], s[14]))), larger(larger(larger(s[1], s[9]), larger(s[5], s[13])), larger(larger(s[3], s[11]), larger(s[7], s[15]))));
            for m..n : j { best = larger(x[j], best); }
            return best;
        }
        function main() -> int {
            double<100> x;
            double<100> y;
            float<100> xf;
            float<100> yf;
            for 0..100 : i {
                x[i] = double((i * 37) % 11) * 0.37 - 1.1;
                y[i] = double((i * 13) % 7) * 0.29 + 0.5;
                xf[i] = float(x[i]);
                yf[i] = float(y[i]);
            }
            i64 h = 7;
            for 0..101 : n {
                h = (h * 31 + i64(bit_cast<u64>(dotd(n, &x[0], &y[0])) >> 13)) & 0x3FFFFFFFFFFF;
                h = (h * 31 + bit_cast<u32>(dotf(n, &xf[0], &yf[0]))) & 0x3FFFFFFFFFFF;
                h = (h * 31 + i64(bit_cast<u64>(maxd(n, &x[0])) >> 13)) & 0x3FFFFFFFFFFF;
            }
            return int(h & 0x3FFFFFFF);
        }
    )";
}

// What the repack program returns at -O2, the repack on or off: the bits are the claim. SLP runs
// only at -O2, so it is checked there: on here, off in the gate's slp-lane-repack-off leg. The
// scalar build (PHORM_LOOP_VECTORIZE=0 PHORM_SLP_VECTORIZE=0) returned the same when this value
// last moved (2026-12-18, run by hand; no leg turns both off): which multiply-adds fuse is
// decided on the loops as written (Ssa::FpRecurrenceMark), so packing them does not change it.
static const int64_t kLaneRepackResultO2 = 898702851;

TEST_CASE("SLP: with the lane repack off a carried reduction's values are the same (needs PHORM_SLP_LANE_REPACK=0)",
          "[.slp-lane-repack-off]") {
    requireLegFlag("slp-lane-repack", 0, "slp-lane-repack-off");
    if (g_testOptLevel != OptLevel::O2) return;   // SLP is -O2's
    const std::string src = laneRepackSource();
    Runtime rt;
    const std::optional<int64_t> off = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(off.has_value());
    CHECK(*off == kLaneRepackResultO2);
}

TEST_CASE("SLP: a carried reduction's exit tree repacks into vector ops, bit for bit",
          "[vec][slp][exec]") {
    const std::string src = laneRepackSource();
    std::optional<int64_t> on;
    {
        Runtime rt;
        on = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    }
    REQUIRE(on.has_value());
    if (g_testOptLevel != OptLevel::O2) return;   // SLP is -O2's
    CHECK(*on == kLaneRepackResultO2);
    const std::string dump = codeDumpOf(src, "asm");
    const std::string d = functionAsm(dump, "dotd@");
    const std::string f = functionAsm(dump, "dotf@");
    const std::string mx = functionAsm(dump, "maxd@");
    INFO("dotd:\n" << d << "\ndotf:\n" << f << "\nmaxd:\n" << mx);
    CHECK(d.find("vaddpd xmm") != std::string::npos);
    CHECK(f.find("vaddps xmm") != std::string::npos);
    CHECK(mx.find("vmaxpd xmm") != std::string::npos);
}

// A find-first loop on an FP EQUALITY: `x[i] == want` lowers to `vcmpss ; movd ; test ; jne`
// (ucomis alone cannot say "false on NaN"), which the planner must not read as an FP op
// outside its vocabulary and a branch with no lane mask (isamax's rescan for the first element
// equal to the maximum would run a lane at a time). The branch's mask is `vcmpps` of the
// same operands, the predicate the compare's own (JNE) or its complement (JE, p ^ 4). Off vs
// on over every length 0..80 and hit position, `==` and `!=`, f64 and f32, a NaN (equal to
// nothing) and -0.0 against +0.0 (equal); at -O2 all three widen.
TEST_CASE("LoopVec E4: a find-first loop on an FP == or != widens", "[vec][loopvec][vec-differential]") {
    const std::string src = R"(
        import memory;
        #noinline function firsteq(i64 n, const double* x, double want) -> i64 {
            for 0..n : i { if (x[i] == want) { return i; } }
            return -1;
        }
        #noinline function firsteqf(i64 n, const float* x, float want) -> i64 {
            for 0..n : i { if (x[i] == want) { return i; } }
            return -1;
        }
        #noinline function firstne(i64 n, const double* x, double want) -> i64 {
            for 0..n : i { if (x[i] != want) { return i; } }
            return -1;
        }
        function main() -> int {
            double<80> x;
            float<80> xf;
            i64 h = 7;
            for 0..81 : n {
                for 0..80 : hit {
                    for 0..80 : i { x[i] = double(i % 13) * 0.5; xf[i] = float(x[i]); }
                    x[3] = 0.0 / 0.0;
                    xf[3] = float(0.0 / 0.0);
                    x[hit] = -0.0;
                    xf[hit] = float(-0.0);
                    h = (h * 31 + firsteq(n, &x[0], 0.0) + 2 * firsteqf(n, &xf[0], float(0.0))) & 0x3FFFFFFFFFFF;
                    h = (h * 31 + firstne(n, &x[0], 0.0) + firsteq(n, &x[0], 0.0 / 0.0)) & 0x3FFFFFFFFFFF;
                }
            }
            return int(h & 0x3FFFFFFF);
        }
    )";
    const std::vector<LoopVecReport> reports = requireScalarResult(src, 6370819);
    if (!vecVerdictsApply()) return;
    for (const char* fn : {"firsteq@", "firsteqf@", "firstne@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
    }
}

// `x > c ? c : x` is minsd(c, x): c < x ? c : x gives x when unordered or equal, which is the
// branch's answer too (x > c is false). Taking only the max shape, if-conversion would leave a
// clamp from above a compare and a blend in the vector loop (vexp's range clamp).
// The body of the two cases below, for vectors named `reg`.
void clampIsMinAt(const std::string& reg) {
    const std::string src = R"(
        import std;
        #noinline function hi_d(const double* x, double* y, i64 n) -> void {
            for 0..n : i { const double v = x[i]; y[i] = v > 710.0 ? 710.0 : v; }
        }
        #noinline function hi_f(const float* x, float* y, i64 n) -> void {
            for 0..n : i { const float v = x[i]; y[i] = v > 89.0f ? 89.0f : v; }
        }
        #noinline function one_d(double v) -> double { return v > 710.0 ? 710.0 : v; }
        #noinline function one_f(float v) -> float { return v > 89.0f ? 89.0f : v; }
        function main() -> int {
            double* x = alloc(40 * 8); double* y = alloc(40 * 8);
            float* xf = alloc(40 * 4); float* yf = alloc(40 * 4);
            const double nan = 0.0 / 0.0;
            int bad = 0;
            for 0..40 : n {
                for 0..40 : k {
                    x[k] = double(k) * 40.0 - 100.0;
                    xf[k] = float(k) * 5.0f - 10.0f;
                }
                x[3] = nan; x[5] = 710.0; x[7] = -0.0; x[9] = 1.0 / 0.0;
                xf[3] = float(nan); xf[5] = 89.0f; xf[7] = -0.0f; xf[9] = float(1.0 / 0.0);
                hi_d(x, y, i64(n));
                hi_f(xf, yf, i64(n));
                for 0..n : k {
                    if (bit_cast<u64>(y[k]) != bit_cast<u64>(one_d(x[k]))) { bad += 1; }
                    if (bit_cast<u32>(yf[k]) != bit_cast<u32>(one_f(xf[k]))) { bad += 1; }
                }
            }
            if (bit_cast<u64>(one_d(nan)) != bit_cast<u64>(nan)) { bad += 1; }
            if (one_d(800.0) != 710.0 || one_d(5.0) != 5.0 || one_f(100.0f) != 89.0f) { bad += 1; }
            free(x); free(y); free(xf); free(yf);
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const std::string d = functionAsm(all, "hi_d@");
    const std::string f = functionAsm(all, "hi_f@");
    const std::string s = functionAsm(all, "one_d@");
    INFO(d);
    INFO(f);
    INFO(s);
    CHECK(countOf(d, ("vminpd " + reg).c_str()) >= 1);
    CHECK(countOf(d, "vblendvpd") == 0);
    CHECK(countOf(f, ("vminps " + reg).c_str()) >= 1);
    CHECK(countOf(f, "vblendvps") == 0);
    CHECK(countOf(s, "minsd") >= 1);
}

TEST_CASE("LoopVec: a clamp from above is a min", "[vec][loopvec][exec]") {
    if (runsAtVectorBits(256)) clampIsMinAt("ymm");
}

TEST_CASE("LoopVec: a clamp from above is a min (512)", "[vec][loopvec][exec][zmm]") {
    if (runsAtVectorBits(512)) clampIsMinAt("zmm");
}

// A table read at an index computed from the lanes' bits -- exp's 2^(j/128) at
// `bits(x 128 / ln 2 + 1.5 * 2^52) & 127` -- is a gather: the f64 loop's qword lanes are the
// offsets (VGATHERQPD), and a u64 table's element is a bit lane again (here added to and moved
// back). A double table beside a store of
// doubles stays scalar: nothing separates what it reads from what the loop writes, and a
// computed index has no stream to check the bytes against. Two gathers at one index (TB and
// TB2, and a[idx[i]] with b[idx[i]] for the dword form) need a mask each: a gather zeroes its
// mask, so if value numbering merges the two identical ones the second reads nothing.
TEST_CASE("LoopVec: a table read at an index from the lanes' bits is a qword gather", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import std;
        const u64<8> TB = [0x3FF0000000000000, 0x4000000000000000, 0x4008000000000000, 0x4010000000000000,
                           0x4014000000000000, 0x4018000000000000, 0x401C000000000000, 0x4020000000000000];
        const u64<8> TB2 = [0x3CA0000000000000, 0xBCA0000000000000, 0x3CB0000000000000, 0xBCB0000000000000,
                            0x3CC0000000000000, 0xBCC0000000000000, 0x3CD0000000000000, 0xBCD0000000000000];
        #inline function one_u(double x) -> double {
            const u64 j = bit_cast<u64>(x + 6755399441055744.0) & 7;
            return bit_cast<double>(TB[j] + (u64(1) << 52)) + bit_cast<double>(TB2[j]) * 1.0e16 + x;
        }
        #noinline function pair(const double* a, const double* b, const int* idx, double* y, i64 n) -> void {
            for 0..n : i { y[i] = a[idx[i]] * b[idx[i]]; }
        }
        #inline function one_d(const double* t, double x) -> double {
            return t[bit_cast<u64>(x + 6755399441055744.0) & 7] * x;
        }
        #noinline function lut_u(const double* x, double* y, i64 n) -> void { for 0..n : i { y[i] = one_u(x[i]); } }
        #noinline function lut_d(const double* t, const double* x, double* y, i64 n) -> void {
            for 0..n : i { y[i] = one_d(t, x[i]); }
        }
        #noinline function ref_u(double x) -> double { return one_u(x); }
        #noinline function ref_d(const double* t, double x) -> double { return one_d(t, x); }
        function main() -> int {
            double<40> x; double<40> y; double<8> t; int<40> idx;
            for 0..8 : k { t[k] = double(k) * 1.25 - 3.0; }
            for 0..40 : k { idx[k] = int((k * 3) % 8); }
            int bad = 0;
            for 0..41 : n {
                for 0..40 : i { x[i] = double((i * 5) % 23) - 9.0; }
                lut_u(&x[0], &y[0], i64(n));
                for 0..n : i { if (bit_cast<u64>(y[i]) != bit_cast<u64>(ref_u(x[i]))) { bad += 1; } }
                lut_d(&t[0], &x[0], &y[0], i64(n));
                for 0..n : i { if (bit_cast<u64>(y[i]) != bit_cast<u64>(ref_d(&t[0], x[i]))) { bad += 1; } }
                pair(&t[0], &x[0], &idx[0], &y[0], i64(n));
                for 0..n : i { if (y[i] != t[idx[i]] * x[idx[i]]) { bad += 1; } }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const std::string u = functionAsm(all, "lut_u@");
    const std::string d = functionAsm(all, "lut_d@");
    INFO(u);
    INFO(d);
    const std::string pr = functionAsm(all, "pair@");
    INFO(pr);
    const std::string qgather = std::string("vgatherqpd ") + targetVecReg();   // with a k mask at 512
    CHECK(countOf(u, qgather.c_str()) >= 2);
    CHECK(countOf(d, "vgatherqpd") == 0);
    // pair's gathers scan their offsets against y's store, at either width (a zmm at 512).
    CHECK(countOf(pr, (std::string("vgatherdpd ") + targetVecReg()).c_str()) >= 2);
    // A gather merges into its destination, so it waits on the value the register held unless
    // that is zeroed first: every gather, VEX or EVEX (the k-masked forms at 512), follows a
    // vpxor of its own destination. Without it lut_u's two gathers into one register chain, each
    // waiting for the last (math's exp f64 ran 26% slower at 512 than at 256 on Zen 5).
    for (const std::string* fn : {&u, &pr}) {
        std::istringstream lines(*fn);
        std::string line, prev;
        int gathers = 0;
        while (std::getline(lines, line)) {
            const size_t g = line.find_first_not_of(" \t");
            if (g != std::string::npos && (line.compare(g, 7, "vgather") == 0 || line.compare(g, 8, "vpgather") == 0)) {
                const size_t reg = line.find("mm", g);   // the destination: xmmN / ymmN / zmmN
                REQUIRE(reg != std::string::npos);
                size_t end = reg + 2;
                while (end < line.size() && std::isdigit(static_cast<unsigned char>(line[end]))) end++;
                const std::string zeroed = "xmm" + line.substr(reg + 2, end - reg - 2) + ",";
                INFO(prev);
                INFO(line);
                CHECK(prev.find("vpxor") != std::string::npos);
                CHECK(prev.find(zeroed) != std::string::npos);
                gathers++;
            }
            if (line.find_first_not_of(" \t") != std::string::npos) prev = line;
        }
        CHECK(gathers >= 2);
    }
}

// A parallel move with no free register breaks its cycle through a spill slot (CopyElimSsa),
// a spill of a PHYSICAL register with no width to record: SpillLower takes an XMM access of
// no recorded width at the function's vector width. A spill / reload whose size is left at the
// Instruction default, 8, reads as recorded: a ymm constant swapped on the edge into math's
// exp remainder loop comes back as one double, lanes 1-3 zero.
TEST_CASE("SpillLower: a vector swapped through memory on an edge keeps its upper lanes", "[vec][loopvec][exec]") {
    auto result = Runtime().run(R"(
        import std;
        import math;
        import math_array;
        #noinline function one(double x) -> double { return exp(x); }
        function main() -> int {
            double<48> x; double<48> y;
            int bad = 0;
            for 0..41 : n {
                for 0..48 : i { x[i] = 499.4 + double(i); y[i] = 0.0; }
                exp(i64(n), &x[0], &y[0]);
                for 0..n : i { if (bit_cast<u64>(y[i]) != bit_cast<u64>(one(x[i]))) { bad += 1; } }
            }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A const global buffer read at a constant index is its element, an immediate, as a named
// const scalar is: a coefficient set can be `const double<10>`. As loads of the global, the
// buffer's reads cost the vector loop a runtime check against every store stream, one per
// base. A literal buffer and a `#run` one (static data).
TEST_CASE("LoopVec: a const buffer read at a constant index is an immediate", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import std;
        const double<3> C = [2.5, -0.75, 1.25];
        function make() -> double<2> { double<2> t; t[0] = 0.5; t[1] = 4.0; return t; }
        const double<2> R = #run { return make(); };
        const double C0 = 2.5;
        #noinline function viabuf(const double* x, double* y, i64 n) -> void {
            for 0..n : i { y[i] = fma(x[i], C[0], C[1]) * C[2] + R[0] * R[1]; }
        }
        #noinline function viascalar(const double* x, double* y, i64 n) -> void {
            for 0..n : i { y[i] = fma(x[i], C0, -0.75) * 1.25 + 2.0; }
        }
        function main() -> int {
            double<20> x; double<20> y; double<20> z;
            for 0..20 : i { x[i] = double(i) - 7.0; }
            viabuf(&x[0], &y[0], 20);
            viascalar(&x[0], &z[0], 20);
            int bad = 0;
            for 0..20 : i { if (y[i] != z[i]) { bad += 1; } }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const LoopVecReport buf = reportFor(reports, "viabuf@");
    const LoopVecReport scal = reportFor(reports, "viascalar@");
    INFO(describe(buf));
    CHECK(buf.verdict != LoopVecVerdict::Decline);
    CHECK(buf.checks.size() == scal.checks.size());
}

// Float in, double arithmetic, float out: an f64 loop whose floats are half-width lanes, four
// in an xmm -- a 128-bit load or store, packed `ps` ops at 16 bytes, `vcvtps2pd` /
// `vcvtpd2ps` between them. The f32 exp and log computed in double need it,
// and so does float arithmetic beside them (`exp(x[i] + d)`).
TEST_CASE("LoopVec: floats widened to doubles and narrowed back widen at f64 lanes", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import std;
        #noinline function elem(float x) -> float { return float(fma(double(x), 1.5, 0.25) * double(x)); }
        #noinline function f2f(const float* x, float* y, i64 n) -> void {
            for 0..n : i { const double d = double(x[i]); y[i] = float(fma(d, 1.5, 0.25) * d); }
        }
        #noinline function f2d(const float* x, double* y, i64 n) -> void { for 0..n : i { y[i] = double(x[i]) * 2.0 + 1.0; } }
        #noinline function d2f(const double* x, float* y, i64 n) -> void { for 0..n : i { y[i] = float(x[i] * 0.5 - 3.0); } }
        // The converts reached through an inlined function's argument and return copies.
        #inline function e2(float x) -> float { const double d = double(x); return float(d * d - 0.5); }
        #noinline function viainline(const float* x, float* y, i64 n) -> void { for 0..n : i { y[i] = e2(x[i]); } }
        // Float arithmetic beside the converts: half-width float lanes (four floats in an xmm)
        // -- before the widening (`exp(x[i] + d)`'s shape), after the narrowing, a uniform
        // float operand.
        #noinline function mixed(const float* x, float* y, i64 n) -> void {
            for 0..n : i { y[i] = float(double(x[i]) * 2.0) + x[i]; }
        }
        #noinline function before(const float* x, float* y, i64 n, float d) -> void {
            for 0..n : i { y[i] = float(fma(double(x[i] + d), 1.5, 0.25)); }
        }
        #noinline function after(const double* x, float* y, i64 n) -> void {
            for 0..n : i { y[i] = float(x[i] * 0.5) * 3.0f - 1.0f; }
        }
        function main() -> int {
            float<23> x; float<23> y; double<23> d; double<23> w; float<23> v; float<23> m;
            for 0..23 : i { x[i] = float(i) * 0.37f - 4.1f; d[i] = double(i) * 1.7 - 9.0; }
            f2f(&x[0], &y[0], 23);
            f2d(&x[0], &w[0], 23);
            d2f(&d[0], &v[0], 23);
            mixed(&x[0], &m[0], 23);
            float<23> u;
            viainline(&x[0], &u[0], 23);
            float<23> b1; float<23> a1;
            before(&x[0], &b1[0], 23, 0.125f);
            after(&d[0], &a1[0], 23);
            int bad = 0;
            for 0..23 : i {
                if (bit_cast<u32>(b1[i]) != bit_cast<u32>(float(fma(double(x[i] + 0.125f), 1.5, 0.25)))) { bad += 1; }
                if (bit_cast<u32>(a1[i]) != bit_cast<u32>(float(d[i] * 0.5) * 3.0f - 1.0f)) { bad += 1; }
            }
            for 0..23 : i {
                if (y[i] != elem(x[i])) { bad += 1; }
                if (w[i] != double(x[i]) * 2.0 + 1.0) { bad += 1; }
                if (v[i] != float(d[i] * 0.5 - 3.0)) { bad += 1; }
                if (m[i] != float(double(x[i]) * 2.0) + x[i]) { bad += 1; }
                if (u[i] != float(double(x[i]) * double(x[i]) - 0.5)) { bad += 1; }
            }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    for (const char* fn : {"f2f@", "f2d@", "d2f@", "viainline@", "mixed@", "before@", "after@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(fn << " " << describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
    }
}

// A float compare in an f64 loop of half-width floats (math's f32 functions computed in double,
// with a test on the float input: log1p_exact's |x| < 2^-25): its mask is VCMPPS on the four
// floats, widened to the doubles' qwords -- for a select, and for a branch over a region (here
// log1p_exact's, the loop that stayed scalar). Against the scalar function bit for bit.
TEST_CASE("LoopVec: an f64 loop's float compare masks its lanes widened to qwords", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import std;
        import math;
        #noinline function selem(float x) -> float { return x < 0.5f ? x : float(double(x) * 3.0 + 1.0); }
        #noinline function sel(const float* x, float* y, i64 n) -> void {
            for 0..n : i { y[i] = x[i] < 0.5f ? x[i] : float(double(x[i]) * 3.0 + 1.0); }
        }
        #noinline function belem(float x) -> float { return log1p_exact(x); }
        #noinline function br(const float* x, float* y, i64 n) -> void { for 0..n : i { y[i] = log1p_exact(x[i]); } }
        function main() -> int {
            float<37> x; float<37> s; float<37> b;
            for 0..37 : i { x[i] = float(i) * 0.0625f - 1.0f; }
            x[20] = 1.0e-9f;
            x[21] = -0.0f;
            sel(&x[0], &s[0], 37);
            br(&x[0], &b[0], 37);
            int bad = 0;
            for 0..37 : i {
                if (bit_cast<u32>(s[i]) != bit_cast<u32>(selem(x[i]))) { bad += 1; }
                if (bit_cast<u32>(b[i]) != bit_cast<u32>(belem(x[i]))) { bad += 1; }
            }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    for (const char* fn : {"sel@", "br@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(fn << " " << describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
    }
}

// Selects in a loop of floats and doubles, straight-line and merged: each at its VALUES' width, its
// mask a lane (a bit at 512) for each of the loop's lanes whichever width was compared. In an f64
// loop of half-width floats these came out a double each two floats -- every odd lane wrong -- where
// the compare was against a double constant, an arm was zero, or a merge met two float constants;
// a compare that does not vary, hoisted, had no k mask at 512 at all. Against a reference made one
// element at a time in the driver.
TEST_CASE("LoopVec: a select of floats in an f64 loop is made at the floats' width", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import math;
        const i64 N = 37;
        struct lanes { float<N> f; double<N> d; double<N> e; float<N> x; float<N> y; double<N> z; }
        lanes g_l;
        #noinline function consts(lanes* m) -> void { for 0..N : i { m.x[i] = double(m.f[i]) > 1.0e-8 ? 7.0 : 3.0; } }
        #noinline function direct(lanes* m) -> void {
            for 0..N : i {
                const float v = m.f[i]; const bool on = double(v) > 1.0e-8;
                m.x[i] = 1.0 / (on ? v : 1.0); m.y[i] = on ? 7.0 : v;
            }
        }
        #noinline function onroot(lanes* m) -> void {
            for 0..N : i {
                const float len = sqrt(m.f[i] * m.f[i]);
                const float v = m.y[i] == 0.0 ? len : 0.0;
                const bool on = double(v) > 1.0e-8;
                m.x[i] = 1.0 / (on ? v : 1.0); m.y[i] = on ? 7.0 : v;
            }
        }
        #noinline function zero(lanes* m) -> void { for 0..N : i { const float a = float(m.d[i]); m.x[i] = m.e[i] > 0.5 ? a : 0.0; } }
        #noinline function unless0(lanes* m) -> void { for 0..N : i { const float a = float(m.d[i]); m.x[i] = m.e[i] > 0.5 ? 0.0 : a; } }
        #noinline function dbl(lanes* m) -> void { for 0..N : i { const float h = 0.75; const double a = m.d[i]; m.z[i] = m.f[i] > h ? a : 0.0; } }
        #noinline function fixedf(lanes* m, float t) -> void {
            for 0..N : i { const float a = float(m.d[i]); const float b = float(m.e[i]); m.x[i] = t > 0.5f ? a : b; }
        }
        #noinline function fixedd(lanes* m, double t) -> void {
            for 0..N : i { const float a = float(m.d[i]); const float b = float(m.e[i]); m.x[i] = t > 0.5 ? a : b; }
        }
        // A merge of two float constants, behind a branch, beside a double compare.
        #noinline function merged(lanes* m) -> void {
            for 0..N : i {
                const float a = m.f[i]; const float b = m.y[i];
                const float r = b <= a ? 1.0 : 0.0; const float s = b <= a ? 0.0 : 1.0;
                const float p = a <= 0.25 ? 1.0 : 0.0; const float q = a <= 0.25 ? 0.0 : r; const float t = a <= 0.25 ? 0.0 : s;
                const float w = a * p + b * q - t;
                m.x[i] = double(w) > 1.0e-8 ? w : a;
            }
        }
        function fill() -> void {
            for 0..N : i {
                g_l.f[i] = float((i * 5) % 7) * 0.25; g_l.d[i] = double(i) + 1.0; g_l.e[i] = double((i * 3) % 5) * 0.25;
                g_l.x[i] = -1.0; g_l.y[i] = i % 3 == 0 ? 1.0 : 0.0; g_l.z[i] = -1.0;
            }
        }
        #noinline function off(double got, double want) -> int { return got == want ? 0 : 1; }
        function main() -> int {
            lanes* m = &g_l;
            int bad = 0;
            fill(); consts(m);
            for 0..N : i { if (off(m.x[i], m.f[i] > 0.0f ? 7.0 : 3.0) != 0) { bad |= 1; } }
            fill(); direct(m);
            for 0..N : i {
                const float v = m.f[i];
                if (off(m.x[i], v > 0.0f ? 1.0f / v : 1.0f) + off(m.y[i], v > 0.0f ? 7.0f : 0.0f) != 0) { bad |= 2; }
            }
            fill(); onroot(m);
            for 0..N : i {
                const float v = i % 3 == 0 ? 0.0f : m.f[i];
                if (off(m.x[i], v > 0.0f ? 1.0f / v : 1.0f) + off(m.y[i], v > 0.0f ? 7.0f : 0.0f) != 0) { bad |= 4; }
            }
            fill(); zero(m);
            for 0..N : i { if (off(m.x[i], (i * 3) % 5 > 2 ? double(i) + 1.0 : 0.0) != 0) { bad |= 8; } }
            fill(); unless0(m);
            for 0..N : i { if (off(m.x[i], (i * 3) % 5 > 2 ? 0.0 : double(i) + 1.0) != 0) { bad |= 16; } }
            fill(); dbl(m);
            for 0..N : i { if (off(m.z[i], (i * 5) % 7 > 3 ? double(i) + 1.0 : 0.0) != 0) { bad |= 32; } }
            fixedf(m, 1.0f);
            for 0..N : i { if (off(m.x[i], m.d[i]) != 0) { bad |= 64; } }
            fixedf(m, 0.0f);
            for 0..N : i { if (off(m.x[i], m.e[i]) != 0) { bad |= 64; } }
            fixedd(m, 1.0);
            for 0..N : i { if (off(m.x[i], m.d[i]) != 0) { bad |= 128; } }
            fixedd(m, 0.0);
            for 0..N : i { if (off(m.x[i], m.e[i]) != 0) { bad |= 128; } }
            fill(); merged(m);
            for 0..N : i {
                const float a = m.f[i]; const float b = m.y[i];
                float w = 0.0f;
                if (a <= 0.25f) { w = a; } else if (b <= a) { w = b; } else { w = -1.0f; }
                if (off(m.x[i], w > 0.0f ? w : a) != 0) { bad |= 256; }
            }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    for (const char* fn : {"consts@", "direct@", "onroot@", "zero@", "unless0@", "dbl@", "fixedf@", "fixedd@", "merged@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(fn << " " << describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
    }
}

// `f > 1.0e-8` over float lanes, a literal no float holds: compared as a float with its neighbour
// (IRGen::floatCompareLiteral), so the loop is an f32 one with no double in it.
TEST_CASE("LoopVec: a float compare with a double literal keeps the loop in single precision", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import memory;
        #noinline function pick(const float* a, const float* b, float* y, i64 n) -> void {
            for 0..n : i { const float v = a[i]; y[i] = v > 1.0e-8 && 0.1 >= v ? v * 2.0 : b[i]; }
        }
        #noinline function one(float a, float b) -> float { const double v = a; return v > 1.0e-8 && 0.1 >= v ? a * 2.0f : b; }
        function main() -> int {
            float<39> a; float<39> b; float<39> y;
            const u32<6> near = [0x322BCC76, 0x322BCC77, 0x322BCC78, 0x3DCCCCCC, 0x3DCCCCCD, 0x3DCCCCCE];
            for 0..39 : i { a[i] = bit_cast<float>(near[i % 6]); b[i] = float(int(i)) + 3.0f; }
            pick(&a[0], &b[0], &y[0], 39);
            int bad = 0;
            for 0..39 : i { if (y[i] != one(a[i], b[i])) { ++bad; } }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const LoopVecReport r = reportFor(reports, "pick@");
    INFO(describe(r));
    CHECK(r.verdict != LoopVecVerdict::Decline);
    const std::string fn = functionAsm(asmOfZeroExit(src.c_str()), "pick@");
    INFO(fn);
    CHECK(countOf(fn, "vcvtps2pd") + countOf(fn, "vcvtss2sd") == 0);
}

// One bool of a float `!=` or `==` that a branch tests and selects read: at 512 bits the branch's
// move of the mask into a GPR kept the whole loop at 256 ("reads an FP compare's mask as a value").
// Its lanes run at the target's own width, against the scalar function bit for bit, a NaN, -0.0
// and both outcomes among the lanes; floats and doubles.
TEST_CASE("LoopVec: a bool that a branch and selects both read keeps the full width", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import memory;
        #noinline function<T> one(T w, T a, T b, T* q) -> T {
            const bool live = w != T(0);
            const T x = live ? a : T(0);
            const T y = live ? b : T(0);
            *q = live ? x * y : T(1);
            return x + w * y;
        }
        #noinline function picks(const float* w, const float* a, const float* b, float* o, float* q) -> void {
            for 0..16 : i {
                const bool live = w[i] != 0.0;
                const float x = live ? a[i] : 0.0;
                const float y = live ? b[i] : 0.0;
                o[i] = x + w[i] * y;
                q[i] = live ? x * y : 1.0;
            }
        }
        #noinline function pickd(const double* w, const double* a, const double* b, double* o, double* q) -> void {
            for 0..16 : i {
                const bool dead = w[i] == 0.0;
                const double x = dead ? 0.0 : a[i];
                const double y = dead ? 0.0 : b[i];
                o[i] = x + w[i] * y;
                q[i] = dead ? 1.0 : x * y;
            }
        }
        function main() -> int {
            float<16> w; float<16> a; float<16> b; float<16> o; float<16> q;
            double<16> wd; double<16> ad; double<16> bd; double<16> od; double<16> qd;
            for 0..16 : i {
                w[i] = i % 3 == 0 ? 0.0f : float(int(i)) - 7.0f;
                a[i] = float(int(i)) + 1.0f;
                b[i] = float(int(i)) * 2.0f - 5.0f;
            }
            w[4] = bit_cast<float>(u32(0x7FC00000));
            w[5] = bit_cast<float>(u32(0x80000000));
            for 0..16 : i { wd[i] = w[i]; ad[i] = a[i]; bd[i] = b[i]; }
            picks(&w[0], &a[0], &b[0], &o[0], &q[0]);
            pickd(&wd[0], &ad[0], &bd[0], &od[0], &qd[0]);
            int bad = 0;
            for 0..16 : i {
                float qs; double qt;
                const float os = one(w[i], a[i], b[i], &qs);
                const double ot = one(wd[i], ad[i], bd[i], &qt);
                if (bit_cast<u32>(os) != bit_cast<u32>(o[i]) || bit_cast<u32>(qs) != bit_cast<u32>(q[i])) { ++bad; }
                if (bit_cast<u64>(ot) != bit_cast<u64>(od[i]) || bit_cast<u64>(qt) != bit_cast<u64>(qd[i])) { ++bad; }
            }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const LoopVecReport s = reportFor(reports, "picks@");
    const LoopVecReport d = reportFor(reports, "pickd@");
    INFO(describe(s) << describe(d));
    CHECK(s.verdict != LoopVecVerdict::Decline);
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(s.vf == targetLanes(4));
    CHECK(d.vf == targetLanes(8));
}

// A rare path behind `a || b || c` (powf: the special inputs tested after the main path), each
// condition a branch: its lanes are a | b | c, two VPORs -- not a | (~a & b) | (~a & ~b & c),
// the ANDN chain the edges give (loop-vectorize-or-chain). The unsigned
// `x - lo >= span` against constants is one compare `x - lo > span - 1`, its complement never made
// (loop-vectorize-strict-const), its sign flip in `lo` (loop-vectorize-flip-fold): one VPXOR, the
// float compare's complement. Against the scalar function bit for bit, the rare lanes
// included.
// An 8-entry table read at a bucket made from a value -- `int(r < 7 ? r : 7)` of r = 8 |x| / |y|,
// a table atan2's -- is in [0, 7]: x86's min returns its second source when either is a NaN, and
// |x| / |y| is >= 0 or a NaN. So it is one permute of the table, not a gather (five of them are
// ~40 loads a vector). Zeros, infinities and a NaN in the data; against the scalar function.
TEST_CASE("LoopVec: a table bucket from a clamped float is a permute", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import memory;
        const float<8> TB = [0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f];
        #inline function e_tb(float x, float y) -> float {
            const float r = 8.0f * __fabs(x) / __fabs(y);
            const int i = int(r < 7.0f ? r : 7.0f);
            return TB[i] * x + y;
        }
        #noinline function s_tb(float x, float y) -> float { return e_tb(x, y); }
        #noinline function l_tb(const float* x, const float* y, float* o, i64 n) -> void {
            for 0..n : i { o[i] = e_tb(x[i], y[i]); }
        }
        function main() -> int {
            float<37> x; float<37> y; float<37> o;
            for 0..37 : i { x[i] = float(int(i)) * 0.07f - 1.2f; y[i] = 1.0f + float(int(i)) * 0.03f; }
            x[3] = 0.0f; y[4] = 0.0f; x[5] = -0.0f; y[6] = bit_cast<float>(u32(0x7f800000));
            x[7] = bit_cast<float>(u32(0x7fc00000)); x[8] = 0.0f; y[8] = 0.0f;
            l_tb(&x[0], &y[0], &o[0], 37);
            int bad = 0;
            for 0..37 : i { if (bit_cast<u32>(o[i]) != bit_cast<u32>(s_tb(x[i], y[i]))) { ++bad; } }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const LoopVecReport r = reportFor(reports, "l_tb@");
    INFO(describe(r));
    CHECK(r.verdict != LoopVecVerdict::Decline);
    const std::string fn = widenedAsm(src, "l_tb@");
    INFO(fn);
    CHECK(countOf(fn, "vgather") == 0);
    CHECK(countOf(fn, "vperm") >= 1);
}

// A select's arm reading a global, `z > 0.5 ? z : G - z`. The read lies inside G and cannot
// fault, so if-conversion runs the arm on both paths (ifconv-global-loads); the read is then in
// the body, and the vector loop checks G's bytes against the stream it writes, G's address
// re-emitted in the preheader (scev-remat-roots). Either missing keeps the loop scalar
// (atan2's `below ? z : PIO2 - z`). Every lane against the scalar formula, trips 0..40.
TEST_CASE("LoopVec: a select's arm reading a global widens", "[vec][loopvec][exec]") {
    const char* src = R"(
        import std;
        double G = 7.5;
        #noinline function glob_sel(i64 n, const double* t, double* r) -> void {
            for 0..n : i { const double z = t[i]; r[i] = z > 0.5 ? z : G - z; }
        }
        function main() -> int {
            double* t = alloc(8 * 48);
            double* r = alloc(8 * 48);
            int bad = 0;
            for 0..41 : trip {
                for 0..48 : k { t[k] = double(k) * 0.03125; r[k] = -1.0; }
                glob_sel(i64(trip), t, r);
                for 0..48 : k {
                    const double want = k < trip ? (t[k] > 0.5 ? t[k] : 7.5 - t[k]) : -1.0;
                    if (r[k] != want) { ++bad; }
                }
            }
            free(t);
            free(r);
            return bad;
        }
    )";
    widenedAsm(src, "glob_sel@");
}

// A program summing the squares of x into the local `float<128> s` 128 at a time, then s's lanes
// in order: function `fn`, `top` beside it, `decls` after s and `body` in the step loop (k over
// `lanes`, from `i`). Over x[i] = i % 5 for 512 elements, main returns 0 when the sum is 3061
// (102 * 30 + 0 + 1).
static std::string localSquaresSource(const char* fn, const char* top, const char* decls, const char* body) {
    std::ostringstream src;
    src << "import memory;\n" << top << "\n"
        << "#noinline function " << fn << "(i64 n, const float* x) -> float {\n"
        << "    float<128> s;\n"
        << "    " << decls << "\n"
        << "    const i64 lanes = 128;\n"
        << "    i64 i = 0;\n"
        << "    while (i + 128 <= n) {\n"
        << body << "\n"
        << "        i += 128;\n"
        << "    }\n"
        << "    float sum = 0.0f;\n"
        << "    for 0..128 : k { sum += s[k]; }\n"
        << "    return sum;\n"
        << "}\n"
        << "function main() -> int {\n"
        << "    float<512> x;\n"
        << "    for 0..512 : i { x[i] = float(i % 5); }\n"
        << "    return " << fn << "(512, &x[0]) == 3061.0f ? 0 : 1;\n"
        << "}\n";
    return src.str();
}

// Two local buffers share the frame as their base, but each access stays inside its own buffer
// in every iteration (an index leaving it is undefined), so `s[k] += t[k] * x[i + k]` needs no
// check of s against t. A check would use both addresses as values: they escape, and SRA could
// no longer promote the buffers (walk8's back sweep stayed scalar). Promoted, `s` is the while
// loop's carried vectors and reaches the sum after it through a phi past the loop's exit (SSA's
// pruned placement), which the runtime unroll of that loop must not take for a loop-closed
// merge: it rewired only exit phis, and the remainder's path read `s` undefined.
TEST_CASE("LoopVec: two local buffers need no overlap check", "[vec][loopvec][exec]") {
    const std::string src = localSquaresSource("two", "", "float<128> t;",
                                               "for 0..lanes : k { t[k] = x[i + k]; }\n"
                                               "for 0..lanes : k { s[k] += t[k] * x[i + k]; }");
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (!vecVerdictsApply()) return;
    size_t widened = 0;
    for (const LoopVecReport& r : reportsOf(reports, "two@")) {
        INFO(describe(r));
        CHECK(r.checks.empty());
        if (r.verdict == LoopVecVerdict::Widen) ++widened;
    }
    CHECK(widened == 2);
}

// A local whose address escapes (to `seed`) may be what x points at, so the loop checks the
// buffer against x. Its address is a frame-slot LEA, which the expander re-emits in the
// preheader as it does a global's (scev-remat-roots): with only globals rematerialized the
// check base "does not expand" and the loop stays scalar.
TEST_CASE("LoopVec: a check against an escaped local expands its address", "[vec][loopvec][exec]") {
    const std::string src =
        localSquaresSource("esc", "#noinline function seed(float* p, i64 n) -> void { for 0..n : k { p[k] = 0.0f; } }",
                           "seed(&s[0], 128);", "for 0..lanes : k { s[k] += x[i + k] * x[i + k]; }");
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (!vecVerdictsApply()) return;
    size_t checked = 0;
    for (const LoopVecReport& r : reportsOf(reports, "esc@")) {
        INFO(describe(r));
        CHECK(!anyContains(r.declines, "does not expand"));
        if (r.verdict == LoopVecVerdict::WidenWithCheck) ++checked;
    }
    CHECK(checked == 1);
}

// A local buffer whose address never escapes cannot overlap memory reached through a pointer
// argument in any iteration: the proof is about objects (alias analysis's different-base
// rules), not one execution's offsets. Planning asked for a runtime check of the buffer
// against x and y, then could not expand it, and dot128f's k loop ran scalar: 21x the time.
TEST_CASE("LoopVec: a local buffer needs no overlap check against pointer arguments", "[vec][loopvec][exec]") {
    const std::string src =
        laneDotSource("dot128f", "float", 128, "", LaneExit::InOrder) + laneDotMain("dot128f", "float");
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (!vecVerdictsApply()) return;
    size_t widened = 0;
    for (const LoopVecReport& r : reportsOf(reports, "dot128f@")) {
        INFO(describe(r));
        CHECK(r.checks.empty());
        if (r.verdict == LoopVecVerdict::Widen) ++widened;
    }
    CHECK(widened >= 1);
}

// A const double from a constant expression, `1.0 / 0.0`, is computed at compile time and read
// as an immediate (static-init-fp): a load of what __phorm_init wrote would leave `z > 0.5 ? z : INF`'s
// arm a conditional load (asserted with that arm's speculation off). The folded values are the
// program's own: a float quotient in float, a sum, a const of a const.
TEST_CASE("LoopVec: a const double from a constant expression is an immediate (needs PHORM_IFCONV_GLOBAL_LOADS=0)",
          "[.ifconv-global-loads-off]") {
    requireLegFlag("ifconv-global-loads", 0, "ifconv-global-loads-off");
    const char* src = R"(
        import std;
        const double INF = 1.0 / 0.0;
        const float THIRD = 1.0f / 3.0f;
        const double SUM = 0.1 + 0.2;
        const double SUM3 = SUM * 3.0;
        #noinline function inf_sel(i64 n, const double* t, double* r) -> void {
            for 0..n : i { const double z = t[i]; r[i] = z > 0.5 ? z : INF; }
        }
        #noinline function quot(float a, float b) -> float { return a / b; }
        #noinline function add(double a, double b) -> double { return a + b; }
        function main() -> int {
            int bad = 0;
            if (bit_cast<u32>(THIRD) != bit_cast<u32>(quot(1.0f, 3.0f))) { ++bad; }
            if (bit_cast<u64>(SUM) != bit_cast<u64>(add(0.1, 0.2))) { ++bad; }
            if (bit_cast<u64>(SUM3) != bit_cast<u64>(add(0.1, 0.2) * 3.0)) { ++bad; }
            double* t = alloc(8 * 48);
            double* r = alloc(8 * 48);
            for 0..41 : trip {
                for 0..48 : k { t[k] = double(k) * 0.03125; r[k] = -1.0; }
                inf_sel(i64(trip), t, r);
                for 0..48 : k {
                    const double want = k < trip ? (t[k] > 0.5 ? t[k] : 1.0 / 0.0) : -1.0;
                    if (r[k] != want) { ++bad; }
                }
            }
            free(t);
            free(r);
            return bad;
        }
    )";
    widenedAsm(src, "inf_sel@");
}

// The body of the two cases below, at target level `level` (countOpAt: the q-suffixed EVEX
// names at v4 too).
void vecRareOrChainAt(int level) {
    const std::string src = R"(
        import std;
        #noinline function rare(float x, float y) -> float { return x * y + 1000.0f; }
        #inline function e(float x, float y) -> float {
            const u32 ix = bit_cast<u32>(x);
            const u32 iy = bit_cast<u32>(y);
            const float v = fma(fma(x, 0.25f, -1.5f), y, 3.0f) * 0.125f + 7.0f;
            if (ix - u32(0x00800000) >= u32(0x7f000000) || u32(2) * iy - u32(1) >= u32(0xfeffffff) || !(__fabs(v) < 100.0f))
                return rare(x, y);
            return v;
        }
        #noinline function s_e(float x, float y) -> float { return e(x, y); }
        #noinline function l_e(const float* x, const float* y, float* r, i64 n) -> void { for 0..n : i { r[i] = e(x[i], y[i]); } }
        function main() -> int {
            float<45> x; float<45> y; float<45> r;
            for 0..45 : i { x[i] = float(i) * 3.7f - 40.0f; y[i] = float(i % 7) * 9.5f - 20.0f; }
            x[3] = 0.0f; x[11] = bit_cast<float>(u32(0x7f800000)); y[20] = 0.0f; y[30] = bit_cast<float>(u32(0x7fc00000));
            l_e(&x[0], &y[0], &r[0], 45);
            int bad = 0;
            for 0..45 : i {
                if (bit_cast<u32>(r[i]) != bit_cast<u32>(s_e(x[i], y[i]))) { bad += 1; }
            }
            return bad;
        }
    )";
    const std::string fn = widenedAsm(src, "l_e@");
    if (fn.empty()) return;   // below -O2
    INFO(fn);
    if (std::string(targetVecReg()) == "zmm") {   // k masks: the compares into k, unsigned ones native
        CHECK(countOf(fn, "  kandnq ") == 0);   // no complement chain
        CHECK(countOf(fn, "  korq ") == 2);     // a | b | c
        CHECK(countOf(fn, "  kxorq ") == 1);    // the `!` alone: no complement of the >= compares
        return;
    }
    CHECK(countOpAt(level, fn, "vpandn ymm", "vpandnq ymm") == 0);   // no complement chain
    CHECK(countOpAt(level, fn, "vpor ymm", "vporq ymm") == 2);       // a | b | c
    CHECK(countOpAt(level, fn, "vpxor ymm", "vpxorq ymm") == 1);     // the `!` alone, as at 512
}

TEST_CASE("LoopVec: a rare path behind a || b || c takes the OR of three compares", "[vec][loopvec][exec]") {
    if (runsAtLevel(3)) vecRareOrChainAt(3);
}

TEST_CASE("LoopVec: a rare path behind a || b || c takes the OR of three compares (v4)",
          "[vec][loopvec][exec][evex]") {
    if (runsAtLevel(4)) vecRareOrChainAt(4);
}

// `a || (b && c) ? 1 : 0`: the join's lanes are a | (b & c), not a | (~a & b & c) -- the branch on
// a's AND dropped below b's, which stays (loop-vectorize-or-chain) -- and its 0 arrives on two
// edges (b false, c false), one blend for both on their lanes' OR (loop-vectorize-phi-group).
// Values against the scalar function on inputs taking every edge; one blend per vector store.
TEST_CASE("LoopVec: a || (b && c) is one OR and one blend", "[vec][loopvec][exec]") {
    const std::string src = R"(
        #noinline function f(double x, double y) -> double {
            return x > 1.0 || (y > 2.0 && x < -3.0) ? 1.0 : 0.0;
        }
        #noinline function g(const double* x, const double* y, double* o, i64 n) -> void {
            for 0..n : i { o[i] = x[i] > 1.0 || (y[i] > 2.0 && x[i] < -3.0) ? 1.0 : 0.0; }
        }
        function main() -> int {
            double<64> x; double<64> y; double<64> o;
            for 0..64 : i {
                x[i] = double(i % 9) - 5.0;
                y[i] = double((i * 7) % 6);
            }
            g(&x[0], &y[0], &o[0], 64);
            int bad = 0;
            for 0..64 : i { if (o[i] != f(x[i], y[i])) { bad += 1; } }
            return bad;
        }
    )";
    const std::string fn = widenedAsm(src, "g@");
    if (fn.empty()) return;   // below -O2
    INFO(fn);
    // One blend a stored vector: VBLENDVPD on a vector mask, or at 512 VBLENDMPD by a k mask.
    const std::string blend = std::string(targetVecReg()) == "zmm" ? "vblendmpd zmm" : "vblendvpd ymm";
    CHECK(countOf(fn, blend.c_str()) == countOf(fn, "vmovupd ["));
}

// An f32 loop reading more constants than the registers hold (a degree-19 polynomial, twenty
// coefficients): the ones over budget are the ops' 32-byte pool operands -- the float's bits in
// every dword -- read by the op itself, not each rebuilt by a broadcast on the back edge
// every iteration (fp-pool-operands' f32 forms: VMULPS_RC, VADDPS_RC, the FMA_PS pseudos).
TEST_CASE("LoopVec: an f32 loop's constants over the register budget are pool operands", "[vec][loopvec][exec]") {
    // The pool entries are 32 bytes (fp_const_fold folds only a ymm's broadcast), and at 512 bits
    // the twenty constants fit the 32 registers: no 512-bit case until zmm pool operands exist.
    if (!runsAtVectorBits(256)) return;
    const std::string src = R"(
        import std;
        const float<20> C = [1.0f, -0.5f, 0.33f, -0.25f, 0.2f, -0.166f, 0.142f, -0.125f, 0.111f, -0.1f,
                             0.0909f, -0.0833f, 0.0769f, -0.0714f, 0.0666f, -0.0625f, 0.0588f, -0.0555f, 0.0526f, -0.05f];
        #inline function e(float x) -> float {
            float p = fma(fma(fma(fma(fma(C[19], x, C[18]), x, C[17]), x, C[16]), x, C[15]), x, C[14]);
            p = fma(fma(fma(fma(fma(p, x, C[13]), x, C[12]), x, C[11]), x, C[10]), x, C[9]);
            p = fma(fma(fma(fma(fma(p, x, C[8]), x, C[7]), x, C[6]), x, C[5]), x, C[4]);
            p = fma(fma(fma(fma(p, x, C[3]), x, C[2]), x, C[1]), x, C[0]);
            return p * 1.5f + 0.75f;
        }
        #noinline function s_e(float x) -> float { return e(x); }
        #noinline function l_e(const float* x, float* r, i64 n) -> void { for 0..n : i { r[i] = e(x[i]); } }
        function main() -> int {
            float<45> x; float<45> r;
            for 0..45 : i { x[i] = float(i) * 0.037f - 0.8f; }
            l_e(&x[0], &r[0], 45);
            int bad = 0;
            for 0..45 : i { if (bit_cast<u32>(r[i]) != bit_cast<u32>(s_e(x[i]))) { bad += 1; } }
            return bad;
        }
    )";
    const std::string fn = widenedAsm(src, "l_e@");
    if (fn.empty()) return;   // below -O2
    INFO(fn);
    // The vector body: from its label (a line ending `:`, not a jump naming it) to the next block's.
    size_t at = fn.find("vec.body.");
    while (at != std::string::npos && fn.find(':', at) > fn.find('\n', at)) at = fn.find("vec.body.", at + 1);
    REQUIRE(at != std::string::npos);
    const size_t from = fn.find('\n', at);
    const size_t to = fn.find(":\n", from);
    const std::string body = fn.substr(from, to == std::string::npos ? std::string::npos : to - from);
    INFO(body);
    // Lines that are a packed FMA reading the pool itself.
    size_t poolFmas = 0;
    for (size_t p = 0; (p = body.find("vfmadd", p)) != std::string::npos; ++p) {
        const size_t eol = body.find('\n', p);
        if (body.substr(p, eol - p).find("ps ymm") != std::string::npos &&
            body.substr(p, eol - p).find("[rip -> const pool]") != std::string::npos)
            ++poolFmas;
    }
    CHECK(poolFmas >= 10);
    // Rebuilt in the loop: only the leading coefficient, a multiplicand the destructive FMA needs in
    // a register, at most once a part -- a part being one vector of results, so one store. (The
    // unroller decides how many parts an iteration runs: two when dead vectorizer leftovers were
    // priced into its cost, four once they are removed first.)
    const size_t parts = countOf(body, "vmovups [");
    INFO(parts << " parts");
    CHECK(parts >= 1);
    CHECK(countOf(body, "vbroadcastss") <= parts);
    CHECK(countOf(body, "[rsp") == 0);   // nothing spilled
}

// The converse: an f32 loop computing in double between float data the half-width floats do not
// take (a float table read, float bits) -- eight lanes, each double two vectors of four. Its
// double ops twice, `double(f)` / `float(d)` a half at a time, a double compare's masks packed
// to dwords, a double merged under them, a double's bits (`movq`) as dword lanes, a double table
// read by two VGATHERDPDs, `double(i)` / `i32(d)` of dword lanes. Each loop against its scalar
// function, bit for bit (powf in double at eight lanes).
TEST_CASE("LoopVec: an f32 loop's doubles widen as pairs of four", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import std;
        const float<8> T8 = [1.0f, 1.25f, 1.5f, 1.75f, 2.0f, 2.25f, 2.5f, 2.75f];
        const double<16> D16 = [1.0, 1.0625, 1.125, 1.1875, 1.25, 1.3125, 1.375, 1.4375,
                                1.5, 1.5625, 1.625, 1.6875, 1.75, 1.8125, 1.875, 1.9375];
        const double SHIFT = 6755399441055744.0;
        #inline function e_perm(float x) -> float {
            const float t = T8[i64(bit_cast<u32>(x) & u32(7))];
            return float(fma(double(x), double(t), 0.1) * double(x));
        }
        #inline function e_gather(float x) -> float {
            return float(double(x) * D16[i64((bit_cast<u32>(x) >> 3) & u32(15))] - 0.75);
        }
        // A branch on a double compare, its arm big enough to be branched over, a double merged.
        #inline function e_arm(float x) -> float {
            double d = double(x) * 3.0 + double(T8[i64(bit_cast<u32>(x) & u32(7))]);
            if (d > 1.0) { d = fma(d, 0.5, -2.0) * d; d = fma(d, d, 0.25) * 0.125; d = d * d - 3.0; }
            return float(d);
        }
        // A double's bits: round(x * 8) in its low dword, a table index and a scale.
        #inline function e_bits(float x) -> float {
            double kd = double(x) * 8.0 + SHIFT;
            const u32 k = u32(bit_cast<u64>(kd));
            kd -= SHIFT;
            return T8[i64(k & u32(7))] * float(double(x) * 8.0 - kd) + bit_cast<float>((k & u32(15)) << 20);
        }
        // `double(i)` of an exponent, `i32(d)` as a table index.
        #inline function e_cvt(float x) -> float {
            const i32 k = i32(bit_cast<u32>(x) & u32(0x7f800000)) >> 23;
            const int j = int(double(x) * 2.5) & 7;
            return float(double(k) * 0.25 + double(x)) * T8[j];
        }
        // Selects whose mask has the other width: floats on a double compare, doubles on a float one.
        #inline function e_sel(float x) -> float {
            const double d = double(x) * 1.25 + double(T8[i64(bit_cast<u32>(x) & u32(7))]);
            const float a = __fabs(d) < 3.0 ? x * 0.5f : x + 1.0f;
            const double b = x < 1.5f ? d * 2.0 : d - 0.75;
            return a + float(b);
        }
        // A float constant lifted from a GPR by an 8-byte movq (log_special's -inf), merged in a
        // rare arm: a float, not a double pair, whatever width the lift moves.
        const double LIFT_INF = #run { return bit_cast<double>(u64(0x7FF0000000000000)); };
        #inline function e_lift(float x) -> float {
            const u32 ix = bit_cast<u32>(x);
            if (ix - 0x20000000 >= 0x40000000) {
                const float inf = float(LIFT_INF);
                const float s = x == 0.0f ? -inf : (x - x) * inf;
                const float r = x > 0.0f ? x * 0.5f : s;
                return x == inf ? inf : r;
            }
            const u32 top = (ix - 0x3f350000) & 0xff800000;
            const double z = double(bit_cast<float>(ix - top));
            return float(fma(z, D16[i64((ix >> 19) & 15)], double(i32(top) >> 23)) * 0.25);
        }
        #noinline function s_lift(float x) -> float { return e_lift(x); }
        #noinline function l_lift(const float* x, float* y, i64 n) -> void { for 0..n : i { y[i] = e_lift(x[i]); } }
        #noinline function s_sel(float x) -> float { return e_sel(x); }
        #noinline function l_sel(const float* x, float* y, i64 n) -> void { for 0..n : i { y[i] = e_sel(x[i]); } }
        #noinline function s_perm(float x) -> float { return e_perm(x); }
        #noinline function s_gather(float x) -> float { return e_gather(x); }
        #noinline function s_arm(float x) -> float { return e_arm(x); }
        #noinline function s_bits(float x) -> float { return e_bits(x); }
        #noinline function s_cvt(float x) -> float { return e_cvt(x); }
        #noinline function l_perm(const float* x, float* y, i64 n) -> void { for 0..n : i { y[i] = e_perm(x[i]); } }
        #noinline function l_gather(const float* x, float* y, i64 n) -> void { for 0..n : i { y[i] = e_gather(x[i]); } }
        #noinline function l_arm(const float* x, float* y, i64 n) -> void { for 0..n : i { y[i] = e_arm(x[i]); } }
        #noinline function l_bits(const float* x, float* y, i64 n) -> void { for 0..n : i { y[i] = e_bits(x[i]); } }
        #noinline function l_cvt(const float* x, float* y, i64 n) -> void { for 0..n : i { y[i] = e_cvt(x[i]); } }
        function main() -> int {
            float<37> x; float<37> a; float<37> b; float<37> c; float<37> d; float<37> e; float<37> f;
            float<37> g;
            for 0..37 : i { x[i] = float(i) * 0.37f - 4.1f; }
            x[11] = 0.0f;
            x[12] = bit_cast<float>(u32(0x7f800000));
            l_lift(&x[0], &g[0], 37);
            l_sel(&x[0], &f[0], 37);
            l_perm(&x[0], &a[0], 37);
            l_gather(&x[0], &b[0], 37);
            l_arm(&x[0], &c[0], 37);
            l_bits(&x[0], &d[0], 37);
            l_cvt(&x[0], &e[0], 37);
            int bad = 0;
            for 0..37 : i {
                if (bit_cast<u32>(a[i]) != bit_cast<u32>(s_perm(x[i]))) { bad += 1; }
                if (bit_cast<u32>(b[i]) != bit_cast<u32>(s_gather(x[i]))) { bad += 1; }
                if (bit_cast<u32>(c[i]) != bit_cast<u32>(s_arm(x[i]))) { bad += 1; }
                if (bit_cast<u32>(d[i]) != bit_cast<u32>(s_bits(x[i]))) { bad += 1; }
                if (bit_cast<u32>(e[i]) != bit_cast<u32>(s_cvt(x[i]))) { bad += 1; }
                if (bit_cast<u32>(f[i]) != bit_cast<u32>(s_sel(x[i]))) { bad += 1; }
                if (bit_cast<u32>(g[i]) != bit_cast<u32>(s_lift(x[i]))) { ++bad; }
            }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    // Sixteen lanes at 512 bits, each double two zmm of eight: the halves' masks the k's eight bits
    // each (KSHIFTRQ), a double compare's two k joined (KSHIFTLQ, KORQ), the bits packed by
    // VPERMT2PS, the gathers VGATHERDPD on k.
    const int vf = runsAtVectorBits(512) ? 16 : 8;
    for (const char* fn : {"l_perm@", "l_gather@", "l_arm@", "l_bits@", "l_cvt@", "l_sel@", "l_lift@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(fn << " " << describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
        CHECK(r.vf == vf);
    }
}

// An FP `==` / `!=` select: the compare reaches the branch as `vcmpsd` + `movq` of its mask +
// `test` (no flags carry an FP equality without the parity jump), which if-conversion must not
// read as an integer compare selecting an FP value and keep as a branch (the loop stays scalar).
// The mask IS the blend's: the select is one `vblendv` on it. Zeros, -0, and NaNs in the data.
TEST_CASE("LoopVec: an FP equality select is a blend on the compare's mask", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import std;
        #noinline function e_eq(double x) -> double { return x == 0.0 ? -1.0 : x + 1.0; }
        #noinline function e_ne(double x) -> double { return x != x ? 0.0 : x * 2.0; }
        #noinline function e_eqf(float x) -> float { return x == 0.0f ? -1.0f : x + 1.0f; }
        #noinline function eq(i64 n, const double* x, double* y) -> void { for 0..n : i { y[i] = x[i] == 0.0 ? -1.0 : x[i] + 1.0; } }
        #noinline function ne(i64 n, const double* x, double* y) -> void { for 0..n : i { y[i] = x[i] != x[i] ? 0.0 : x[i] * 2.0; } }
        #noinline function eqf(i64 n, const float* x, float* y) -> void { for 0..n : i { y[i] = x[i] == 0.0f ? -1.0f : x[i] + 1.0f; } }
        // An order compare kept as a bool (`ucomisd ; setcc ; test`): its mask is a vcmp's.
        #noinline function e_kept(double x) -> double { const bool s = x < 0.5; const double a = s ? x * 3.0 : x; return s ? a - 52.0 : a; }
        #noinline function kept(i64 n, const double* x, double* y) -> void {
            for 0..n : i { const bool s = x[i] < 0.5; const double a = s ? x[i] * 3.0 : x[i]; y[i] = s ? a - 52.0 : a; }
        }
        // The bool shared by two selects with work between (log's subnormal scaling): the second
        // tests it below the first's merge, so its setcc is in another block.
        #noinline function e_shared(double x) -> double {
            const bool s = x < 0.5; const double a = s ? x * 4.0 : x; const double b = fma(a, a, 1.0); return s ? b - 52.0 : b;
        }
        #noinline function shared(i64 n, const double* x, double* y) -> void {
            for 0..n : i {
                const bool s = x[i] < 0.5; const double a = s ? x[i] * 4.0 : x[i]; const double b = fma(a, a, 1.0);
                y[i] = s ? b - 52.0 : b;
            }
        }
        function main() -> int {
            double<19> x; double<19> a; double<19> b; float<19> xf; float<19> c; double<19> k; double<19> m;
            for 0..19 : i { x[i] = double(i % 3) - 1.0; }
            x[4] = -0.0;
            x[7] = 0.0 / 0.0;
            for 0..19 : i { xf[i] = float(x[i]); }
            eq(19, &x[0], &a[0]);
            ne(19, &x[0], &b[0]);
            eqf(19, &xf[0], &c[0]);
            kept(19, &x[0], &k[0]);
            shared(19, &x[0], &m[0]);
            int bad = 0;
            for 0..19 : i {
                if (bit_cast<u64>(k[i]) != bit_cast<u64>(e_kept(x[i]))) { bad += 1; }
                if (bit_cast<u64>(m[i]) != bit_cast<u64>(e_shared(x[i]))) { bad += 1; }
                if (bit_cast<u64>(a[i]) != bit_cast<u64>(e_eq(x[i]))) { bad += 1; }
                if (bit_cast<u64>(b[i]) != bit_cast<u64>(e_ne(x[i]))) { bad += 1; }
                if (bit_cast<u32>(c[i]) != bit_cast<u32>(e_eqf(xf[i]))) { bad += 1; }
            }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    for (const char* fn : {"eq@", "ne@", "eqf@", "kept@", "shared@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(fn << " " << describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
    }
}

// A gather from a const table, its bytes fixed at compile time, beside the loop's own stores
// of the same type: no store writes such a global (`const-globals-unwritten`; IRGen marks the load
// FLAG_READS_CONST), so the gather needs no separation by type. Otherwise a typed `double` table
// read at a computed index declines as "a gather ... beside a store its type does not
// separate".
TEST_CASE("LoopVec: a gather from a const table needs no separation from the loop's stores", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import std;
        const double<8> T = #run { double<8> t; for 0..8 : i { t[i] = double(i) * 1.5 + 0.25; } return t; };
        #noinline function e(double x) -> double { return T[bit_cast<u64>(x * 8.0 + 6755399441055744.0) & 7] * x; }
        #noinline function g(i64 n, const double* x, double* y) -> void {
            for 0..n : i { y[i] = T[bit_cast<u64>(x[i] * 8.0 + 6755399441055744.0) & 7] * x[i]; }
        }
        function main() -> int {
            double<21> x; double<21> y;
            for 0..21 : i { x[i] = double(i) * 0.37 - 2.0; }
            g(21, &x[0], &y[0]);
            int bad = 0;
            for 0..21 : i { if (bit_cast<u64>(y[i]) != bit_cast<u64>(e(x[i]))) { bad += 1; } }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const LoopVecReport r = reportFor(reports, "g@");
    INFO(describe(r));
    CHECK(r.verdict != LoopVecVerdict::Decline);
}

// More vector constants than registers: each splat is one broadcast from the FP constant
// pool (VBROADCASTSD_RC / SS_RC), which is also what the spiller rematerializes, not the
// `mov ; vmovq ; vbroadcast` chain, three instructions per constant back in the loop. Eighteen distinct coefficients, double and float, against the element form.
TEST_CASE("LoopVec: a vector constant is a pool broadcast", "[vec][loopvec][exec]") {
    const std::string src = R"(
        import std;
        #inline function p(double x) -> double {
            double a = fma(x, 1.25, 0.5);    double b = fma(x, -2.5, 0.75);   double c = fma(x, 3.125, -1.5);
            double d = fma(x, 0.375, 2.25);  double e = fma(x, -4.75, 0.0625); double f = fma(x, 5.5, -0.875);
            double g = fma(x, 6.25, 1.75);   double h = fma(x, -7.125, 3.5);  double k = fma(x, 8.0625, -2.125);
            return a * b + c * d + e * f + g * h + k;
        }
        #inline function pf(float x) -> float {
            float a = fma(x, 1.25f, 0.5f);   float b = fma(x, -2.5f, 0.75f);  float c = fma(x, 3.125f, -1.5f);
            float d = fma(x, 0.375f, 2.25f); float e = fma(x, -4.75f, 0.0625f); float f = fma(x, 5.5f, -0.875f);
            float g = fma(x, 6.25f, 1.75f);  float h = fma(x, -7.125f, 3.5f); float k = fma(x, 8.0625f, -2.125f);
            return a * b + c * d + e * f + g * h + k;
        }
        #noinline function e(double x) -> double { return p(x); }
        #noinline function ef(float x) -> float { return pf(x); }
        #noinline function v(i64 n, const double* x, double* y) -> void { for 0..n : i { y[i] = p(x[i]); } }
        #noinline function vf(i64 n, const float* x, float* y) -> void { for 0..n : i { y[i] = pf(x[i]); } }
        function main() -> int {
            double<23> x; double<23> y; float<23> xf; float<23> yf;
            for 0..23 : i { x[i] = double(i) * 0.31 - 3.0; xf[i] = float(x[i]); }
            v(23, &x[0], &y[0]);
            vf(23, &xf[0], &yf[0]);
            int bad = 0;
            for 0..23 : i {
                if (bit_cast<u64>(y[i]) != bit_cast<u64>(e(x[i]))) { bad += 1; }
                if (bit_cast<u32>(yf[i]) != bit_cast<u32>(ef(xf[i]))) { bad += 1; }
            }
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    for (const char* fn : {"v@", "vf@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(fn << " " << describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
    }
}

// A loop-invariant INTEGER value an FP loop's bit lanes read -- pow_log's kd, `(e ^ 0x800) +
// (bits(SH) - 0x800)`, whose second term is computed, not one constant -- is a GPR value: its
// splat must move it across (vmovq) before broadcasting. A splat that asks the LOOP's kind
// (an FP loop: no lift) instead of the VALUE's class broadcasts the GPR's number as an XMM
// register, and every lane is wrong.
TEST_CASE("LoopVec Exec: an invariant integer in an FP loop's bit lanes is moved across before its splat",
          "[loopvec][exec][regression]") {
    const char* src = R"(
        import memory;
        const double SH = 6755399441055744.0;
        #noinline function kd(const double* x, double* y, int n) -> void {
            for 0..n : i {
                const u64 e = bit_cast<u64>(x[i]) >> 52;
                y[i] = bit_cast<double>((e ^ u64(0x800)) + (bit_cast<u64>(SH) - u64(0x800))) - SH;
            }
        }
        #noinline function kd1(double x) -> double {
            const u64 e = bit_cast<u64>(x) >> 52;
            return bit_cast<double>((e ^ u64(0x800)) + (bit_cast<u64>(SH) - u64(0x800))) - SH;
        }
        function main() -> int {
            double* x = alloc(64 * 8); double* y = alloc(64 * 8);
            for 0..64 : i { x[i] = 0.75 * double(i + 1); }
            kd(x, y, 64);
            int bad = 0;
            for 0..64 : i { if (y[i] != kd1(x[i])) { bad += 1; } }
            free(x); free(y);
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const LoopVecReport r = reportFor(reports, "kd@");
    INFO(describe(r));
    CHECK(r.verdict != LoopVecVerdict::Decline);
}

// The same loop with nothing hoisted (pow's loop, whose register pressure stops LICM): the
// constant's bits are rebuilt in the body, `mov ; movq x, r ; movq r, x`, the GPR -> XMM move an
// invariant the vector preheader computes once as a SCALAR, and the XMM -> GPR bit move must
// not take that scalar as its lanes (lane 0 right, lanes 1-3 whatever the register's upper
// half holds). A bit move's lanes are its source's VECTOR.
TEST_CASE("LoopVec Exec: a bit move of an invariant the loop rebuilds reads the invariant's splat "
          "(needs PHORM_LICM_HOIST_GPR_BUDGET=0 and PHORM_LICM_HOIST_XMM_BUDGET=0)",
          "[.licm-hoist-budget-zero]") {
    requireLegFlag("licm-hoist-gpr-budget", 0, "licm-hoist-budget-zero");
    requireLegFlag("licm-hoist-xmm-budget", 0, "licm-hoist-budget-zero");
    const char* src = R"(
        import memory;
        const double SH = 6755399441055744.0;
        #noinline function kd(const double* x, double* y, int n) -> void {
            for 0..n : i {
                const u64 e = bit_cast<u64>(x[i]) >> 52;
                y[i] = bit_cast<double>((e ^ u64(0x800)) + (bit_cast<u64>(SH) - u64(0x800))) - SH;
            }
        }
        #noinline function kd1(double x) -> double {
            const u64 e = bit_cast<u64>(x) >> 52;
            return bit_cast<double>((e ^ u64(0x800)) + (bit_cast<u64>(SH) - u64(0x800))) - SH;
        }
        function main() -> int {
            double* x = alloc(64 * 8); double* y = alloc(64 * 8);
            for 0..64 : i { x[i] = 0.75 * double(i + 1); }
            kd(x, y, 64);
            int bad = 0;
            for 0..64 : i { if (y[i] != kd1(x[i])) { bad += 1; } }
            free(x); free(y);
            return bad;
        }
    )";
    std::optional<int64_t> result;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, result);
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const LoopVecReport r = reportFor(reports, "kd@");
    INFO(describe(r));
    CHECK(r.verdict != LoopVecVerdict::Decline);
}

// A map loop run in parts (loop-vectorize-parts, default 2): each instruction is emitted for
// both vectors before the next, so the stores to x and the stores to y sit in pairs, and the
// overlap check covers two vectors (|d| >= 64 bytes, not 32). The update of two arrays at
// once (DGESVJ's fused shear) and a plain rotation, every length 0..40 (under VF * parts the
// vector loop is never entered; every remainder past it), operands overlapping at every
// distance -12..12 (the scalar side up to 7 elements apart, where one vector's check
// would pass) and apart by exactly 8 and 9. Integer data and coefficients: every result exact.
//
// The shear and its sweep over operand distances, shared by the parts and reload sources.
static const char* const kShearFns = R"(
    #noinline function shear(double* x, double* y, double a, double b, i64 n) -> void {
        for 0..n : i { const double xi = x[i] + a * y[i]; x[i] = xi; y[i] = y[i] + b * xi; }
    }
    function shear_at_distances(double* x, i64 cap, i64 h, i64 n) -> i64 {
        i64 r = h;
        i64 k = -12;
        while (k <= 12) {
            fill(x, cap, 3);
            shear(x +@ 20, x +@ (20 + k), 3.0, -2.0, n);
            r = mix(r, x, cap);
            ++k;
        }
        return r;
    })";

static const std::string kPartsSrc = std::string(R"(
    import std;
    #noinline function rot(double* x, double* y, double c, double s, i64 n) -> void {
        for 0..n : i { const double xi = c * x[i] + s * y[i]; y[i] = c * y[i] - s * x[i]; x[i] = xi; }
    }
)") + kFillMixFns + kShearFns + R"(
    function main() -> int {
        i64 cap = 96;
        double* x = alloc(8 * cap);
        i64 h = 11;
        i64 n = 0;
        while (n <= 40) {
            h = shear_at_distances(x, cap, h, n);
            for (i64 k = -12; k <= 12; ++k) {
                fill(x, cap, 5);
                rot(x +@ 20, x +@ (20 + k), 3.0, 2.0, n);
                h = mix(h, x, cap);
            }
            for (i64 d = 8; d <= 9; ++d) {
                fill(x, cap, 7);
                shear(x +@ 4, x +@ (4 + d), 3.0, -2.0, n);
                h = mix(h, x, cap);
            }
            ++n;
        }
        free(x);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec parts: a two-array map loop in parts computes what the scalar loop does",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kPartsSrc, 426604580);
    if (!vecVerdictsApply()) return;
    for (const char* fn : {"shear@", "rot@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::WidenWithCheck);
        CHECK(anyContains(r.notes, "2 parts"));
        // Two parts of the vector's bytes (targetLanes(1)): 64 at 256 bits. Both arrays are read
        // before and after a store to the other, so both sides of d are refused.
        const int64_t w = 2 * targetLanes(1);
        const std::string bound = "(d not in [" + std::to_string(-(w - 1)) + ", " + std::to_string(w - 1) + "])";
        CHECK(anyContains(r.checks, bound.c_str()));
    }
}

// A one-sided overlap check (loop-vectorize-directional-checks, LLVM's diff check): two
// same-size unit-stride accesses in one straight-line body conflict only where the LATER one
// reaches into the window ahead of the earlier one. `addrow` loads src before it stores dst (a
// robots mass matrix row added into its parent's row, which lies before it); `setadd` stores x
// before it loads y. Each is run with its second operand at every distance -20..20 elements
// from the first -- the refused side, the side let through at every distance under the window,
// and d == 0 -- and every length 0..40. Small integers: every result exact.
static const std::string kDirectionalSrc = std::string(R"(
    import std;
    #noinline function addrow(double* dst, const double* src, i64 n) -> void {
        for 0..n : i { dst[i] = dst[i] + src[i]; }
    }
    #noinline function setadd(double* x, double* y, i64 n) -> void {
        for 0..n : i { x[i] = 7.0; y[i] = y[i] + 1.0; }
    }
)") + kFillMixFns + R"(
    function main() -> int {
        i64 cap = 128;
        double* x = alloc(8 * cap);
        i64 h = 13;
        for 0..41 : n {
            for (i64 k = -20; k <= 20; ++k) {
                fill(x, cap, 3);
                addrow(x +@ 40, x +@ (40 + k), n);
                h = mix(h, x, cap);
                fill(x, cap, 5);
                setadd(x +@ 40, x +@ (40 + k), n);
                h = mix(h, x, cap);
            }
        }
        free(x);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec directional checks: a one-sided overlap check computes what the scalar loop does",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kDirectionalSrc, 466774722);
    const Flag* directional = FlagRegistry::instance().find("loop-vectorize-directional-checks");
    REQUIRE(directional);
    if (!vecVerdictsApply() || !directional->asBool()) return;
    for (const char* fn : {"addrow@", "setadd@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::WidenWithCheck);
        // Two parts of the vector's bytes, one side of d: which side depends on which base the
        // check names first.
        const int64_t w = 2 * targetLanes(1);
        const std::string up = "(d not in [0, " + std::to_string(w - 1) + "])";
        const std::string down = "(d not in [" + std::to_string(-(w - 1)) + ", 0])";
        CHECK((anyContains(r.checks, up.c_str()) || anyContains(r.checks, down.c_str())));
    }
}

// Whether some overlap check in `checks` refuses the difference `d` of its two bases: each prints
// the range it refuses, "(d not in [lo, hi])".
static bool checksRefuse(const std::vector<std::string>& checks, int64_t d) {
    const std::string mark = "(d not in [";
    for (const std::string& c : checks) {
        const size_t at = c.find(mark);
        if (at == std::string::npos) continue;
        const size_t comma = c.find(", ", at);
        REQUIRE(comma != std::string::npos);
        const int64_t lo = std::stoll(c.substr(at + mark.size()));
        const int64_t hi = std::stoll(c.substr(comma + 2));
        if (d >= lo && d <= hi) return true;
    }
    return false;
}

// Two rows of eight, k and m, each read in one table and written in another 208 doubles on: the
// pair of row addresses conflicts at three distances, 0 and the tables' distance either way, and
// a check refusing everything between them refused every pair of rows there is (a robots L'DL
// two-row pivot, reported as widened, always ran its scalar loop). Every pair of rows of a table
// of 26, and rows whose reads lie in the other table: each conflict and each gap between.
static const std::string kCheckGapsSrc = std::string(R"(
    import std;
    #noinline function pivot(double* p, i64 k, i64 m) -> void {
        for 0..i64(8) : w {
            const double a = p[k * 8 + w];
            const double b = p[m * 8 + w];
            p[208 + k * 8 + w] = a * 2.0;
            p[208 + m * 8 + w] = b - a;
        }
    }
)") + kFillMixFns + R"(
    function main() -> int {
        i64 cap = 1024;
        double* x = alloc(8 * cap);
        i64 h = 13;
        for 0..i64(54) : k {
            for 0..i64(54) : m {
                fill(x, cap, 3 + k);
                pivot(x, k, m);
                h = mix(h, x, cap);
            }
        }
        free(x);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec: an overlap check refuses each conflicting distance, not what lies between them",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kCheckGapsSrc, 338996049);
    if (!vecVerdictsApply()) return;
    const LoopVecReport r = reportFor(reports, "pivot@");
    INFO(describe(r));
    CHECK(r.verdict == LoopVecVerdict::WidenWithCheck);
    CHECK(checksRefuse(r.checks, 0));
    CHECK(checksRefuse(r.checks, 208 * 8));
    CHECK(checksRefuse(r.checks, -208 * 8));
    for (int64_t rows : {1, 12, 25}) {
        INFO(rows << " rows apart");
        CHECK(!checksRefuse(r.checks, rows * 64));
        CHECK(!checksRefuse(r.checks, -rows * 64));
    }
}

// Fields of one struct, reached through a pointer: a loop over two of its arrays needs no
// check, a scalar field stays in a register across a store to an array field, and two pointers
// to the type are no different. What keeps its check: two places of ONE field, a plain pointer
// against a field, and fields of two types a union lays over each other. The robots contact
// solver keeps its working arrays in one struct, and each lane loop checked them pairwise.
static const std::string kFieldsSrc = std::string(R"(
    import std;
    struct Work {
        i64<32> col;
        double<208> M;
        double<64> v;
        double<64> out;
        double<8> acc;
        double scale;
        i64 n;
    }
    struct Near { double<8> pad; double<32> x; }
    struct Far { double<32> y; double<8> tail; }
    union Either { near(Near), far(Far) };
    #noinline function apart(Work* w, i64 k, i64 m) -> void {
        for 0..i64(8) : i { w.out[k * 8 + i] = w.v[m * 8 + i] * 2.0 + w.M[m * 8 + i]; }
    }
    #noinline function scaled(Work* w) -> void {
        for 0..w.n : i { w.out[i] = w.v[i] * w.scale; }
    }
    #noinline function two(Work* a, Work* b, i64 n) -> void {
        for 0..n : i { a.out[i] = b.v[i] + 1.0; }
    }
    #noinline function same(Work* w, i64 k, i64 m) -> void {
        for 0..i64(16) : i { w.v[k + i] = w.v[m + i] + 1.0; }
    }
    #noinline function plain(Work* w, const double* p, i64 n) -> void {
        for 0..n : i { w.out[i] = p[i] + 1.0; }
    }
    #noinline function laid(Either* u, i64 k, i64 n) -> void {
        for 0..n : i { u.near.x[k + i] = u.far.y[i] + 1.0; }
    }
    #noinline function walk(Work* w, int turns) -> double {
        double s = 0.0;
        double* p = &w.v[0];
        for 0..turns : t {
            w.v[0] = double(t) + s;
            w.out[0] = 3.0;
            s = s + *p;
            p =@ (t % 2 == 0) ? &w.out[0] : &w.v[0];
        }
        return s;
    }
)") + kFillMixFns + R"(
    function main() -> int {
        Work* w = alloc(2 * sizeof<Work>());
        const i64 cap = i64(2 * sizeof<Work>() / 8);
        double* all = double*(w);
        Either* u = alloc(sizeof<Either>());
        double* un = double*(u);
        i64 h = 13;
        for 0..i64(8) : k {
            for 0..i64(8) : m {
                fill(all, cap, 3 + k);
                w.scale = 3.0;
                w.n = 40 + m;
                apart(w, k, m);
                scaled(w);
                two(w, w, 50);
                two(w, w +@ 1, 50);
                same(w, k, m);
                plain(w, &w.out[m], 40);
                plain(w, &w.v[k], 40);
                w.n = 5;
                h = mix(h, all, cap);
                fill(un, 40, 2 + m);
                laid(u, k, 20);
                h = mix(h, un, 40);
                h = h * 31 + i64(walk(w, int(k + m)));
            }
        }
        free(w); free(u);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec: the fields of one struct never meet, whatever their arrays are indexed by",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kFieldsSrc, 477104646);
    if (!vecVerdictsApply()) return;
    for (const char* free : {"apart@", "scaled@", "two@"}) {
        const LoopVecReport r = reportFor(reports, free);
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::Widen);
        CHECK(r.checks.empty());
    }
    for (const char* checked : {"same@", "plain@", "laid@"}) {
        const LoopVecReport r = reportFor(reports, checked);
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::WidenWithCheck);
    }
}

// Structs inside a struct. Free of a check: an array of the outer struct against one of an inner,
// the same array of two inner ones, and an inner struct's array through a pointer to it against
// another of its arrays. Checked: one array twice, two elements of an array of structs (the
// indices may be equal), the outer struct's array against a pointer to an inner struct (which
// may point anywhere the types allow), and the two arms of a union that is a field.
static const std::string kNestedFieldsSrc = std::string(R"(
    import std;
    struct Inner { double<64> a; double<64> b; }
    struct Near { double<8> pad; double<32> x; }
    struct Far { double<32> y; double<8> tail; }
    union Either { near(Near), far(Far) };
    struct Outer {
        Inner one;
        Inner two;
        double<64> own;
        Inner<3> rows;
        Either either;
    }
    #noinline function outer_inner(Outer* o, i64 k, i64 m) -> void {
        for 0..i64(16) : i { o.own[k + i] = o.one.a[m + i] + 1.0; }
    }
    #noinline function twins(Outer* o, i64 k, i64 m) -> void {
        for 0..i64(16) : i { o.two.a[k + i] = o.one.a[m + i] + 1.0; }
    }
    #noinline function row_field(Outer* o, i64 r, i64 k, i64 m) -> void {
        for 0..i64(16) : i { o.own[k + i] = o.rows[r].b[m + i] + 1.0; }
    }
    #noinline function pointed(Outer* o, const Inner* p, i64 k, i64 m) -> void {
        for 0..i64(16) : i { o.one.b[k + i] = p.a[m + i] + 1.0; }
    }
    #noinline function once(Outer* o, i64 k, i64 m) -> void {
        for 0..i64(16) : i { o.one.a[k + i] = o.one.a[m + i] + 1.0; }
    }
    #noinline function two_rows(Outer* o, i64 r, i64 q, i64 k, i64 m) -> void {
        for 0..i64(16) : i { o.rows[r].a[k + i] = o.rows[q].a[m + i] + 1.0; }
    }
    #noinline function own_pointed(Outer* o, const Inner* p, i64 k, i64 m) -> void {
        for 0..i64(16) : i { o.own[k + i] = p.a[m + i] + 1.0; }
    }
    #noinline function arms(Outer* o, i64 k, i64 m) -> void {
        for 0..i64(16) : i { o.either.near.x[k + i] = o.either.far.y[m + i] + 1.0; }
    }
)") + kFillMixFns + R"(
    function main() -> int {
        Outer* o = alloc(sizeof<Outer>());
        const i64 cap = i64(sizeof<Outer>() / 8);
        double* all = double*(o);
        i64 h = 13;
        for 0..i64(12) : k {
            for 0..i64(12) : m {
                fill(all, cap, 3 + k);
                outer_inner(o, k, m);
                twins(o, k, m);
                row_field(o, m % 3, k, m);
                pointed(o, &o.one, k, m);
                pointed(o, &o.rows[k % 3], k, m);
                once(o, k, m);
                two_rows(o, k % 3, m % 3, k, m);
                own_pointed(o, &o.two, k, m);
                arms(o, k, m);
                h = mix(h, all, cap);
            }
        }
        free(o);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec: a field of a struct inside a struct never meets the outer struct's other fields",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kNestedFieldsSrc, 222779600);
    if (!vecVerdictsApply()) return;
    for (const char* free : {"outer_inner@", "twins@", "row_field@", "pointed@"}) {
        const LoopVecReport r = reportFor(reports, free);
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::Widen);
        CHECK(r.checks.empty());
    }
    for (const char* checked : {"once@", "two_rows@", "own_pointed@", "arms@"}) {
        const LoopVecReport r = reportFor(reports, checked);
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::WidenWithCheck);
    }
}

// Two arms of a union hold one struct type at different offsets, so near.c.x and far.c.y are the
// same bytes: a field of an arm says nothing beside another arm's. The union is an object of its
// own and a field of a struct, whose other fields still need no check.
static const std::string kUnionArmsSrc = std::string(R"(
    import std;
    struct C { double<32> x; double<32> y; }
    struct Near { double<32> pad; C c; }
    struct Far { C c; double<32> tail; }
    union Either { near(Near), far(Far) };
    struct Holder { double<64> own; Either either; }
    #noinline function arms(Either* u, i64 k, i64 m, i64 n) -> void {
        for 0..n : i { u.near.c.x[k + i] = u.far.c.y[m + i] + 1.0; }
    }
    #noinline function held_arms(Holder* h, i64 k, i64 m, i64 n) -> void {
        for 0..n : i { h.either.near.c.x[k + i] = h.either.far.c.y[m + i] + 1.0; }
    }
    #noinline function beside(Holder* h, i64 k, i64 m, i64 n) -> void {
        for 0..n : i { h.own[k + i] = h.either.far.c.y[m + i] + 1.0; }
    }
    #noinline function reread(Either* u) -> double {
        u.near.c.x[0] = 1.0;
        const double before = u.far.c.y[0];
        u.near.c.x[0] = 2.0;
        return before * 10.0 + u.far.c.y[0];
    }
)") + kFillMixFns + R"(
    function main() -> int {
        Holder* o = alloc(sizeof<Holder>());
        const i64 cap = i64(sizeof<Holder>() / 8);
        double* all = double*(o);
        i64 h = 13;
        for 0..i64(12) : k {
            for 0..i64(12) : m {
                fill(all, cap, 3 + k);
                arms(&o.either, k, m, 20);
                held_arms(o, m, k, 20);
                beside(o, k, m, 20);
                h = mix(h, all, cap);
                if (reread(&o.either) != 12.0) { return -1; }
            }
        }
        free(o);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec: a field of one union arm may meet any field of another",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kUnionArmsSrc, 785824127);
    if (!vecVerdictsApply()) return;
    for (const char* checked : {"arms@", "held_arms@"}) {
        const LoopVecReport r = reportFor(reports, checked);
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::WidenWithCheck);
    }
    const LoopVecReport r = reportFor(reports, "beside@");
    INFO(describe(r));
    CHECK(r.verdict == LoopVecVerdict::Widen);
}

// Two structs behind two pointers, three arrays read in one and three written in the other: their
// accesses conflict at five distances, which are asked as one range first (merge-checks). The
// calls lie apart (outside that range), overlap (a refused distance, the scalar loop), and lie
// inside the range between two refused distances, where each check decides by itself.
static const std::string kMergedChecksSrc = std::string(R"(
    import std;
    struct In { double<128> a; double<128> b; double<128> c; }
    struct Out { double<128> x; double<128> y; double<128> z; }
    #noinline function fields(Out* o, const In* p, i64 k, i64 m) -> void {
        for 0..i64(8) : w {
            const double a = p.a[k * 8 + w];
            const double b = p.b[k * 8 + w];
            const double c = p.c[k * 8 + w];
            o.x[m * 8 + w] = a + b;
            o.y[m * 8 + w] = b - c;
            o.z[m * 8 + w] = c * 2.0 - a;
        }
    }
)") + kFillMixFns + R"(
    function main() -> int {
        const i64 cap = 1024;
        double* x = alloc(8 * cap);
        i64 h = 13;
        for 0..i64(16) : k {
            for 0..i64(16) : m {
                fill(x, cap, 3 + k);
                fields(Out*(x +@ 512), In*(x), k, m);
                fields(Out*(x), In*(x +@ 512), k, m);
                h = mix(h, x, cap);
                fill(x, cap, 5 + m);
                fields(Out*(x +@ (8 * m)), In*(x +@ (k - 8 + 16)), k, m);
                h = mix(h, x, cap);
                fill(x, cap, 7);
                fields(Out*(x +@ 192), In*(x), k, m);
                fields(Out*(x +@ 128), In*(x +@ 1), k, m);
                h = mix(h, x, cap);
            }
        }
        free(x);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec: the distances refused for two objects are asked as one range first",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kMergedChecksSrc, 730264665);
    if (!vecVerdictsApply()) return;
    const LoopVecReport r = reportFor(reports, "fields@");
    INFO(describe(r));
    CHECK(r.verdict == LoopVecVerdict::WidenWithCheck);
    CHECK(r.checks.size() == 5);
    CHECK(anyContains(r.notes, "5 overlap checks asked as 1 first"));
    // Two rows of one table lie between its refused distances, so their checks stay apart.
    const LoopVecReport rows = reportFor(requireScalarResult(kCheckGapsSrc, 338996049), "pivot@");
    INFO(describe(rows));
    CHECK(rows.checks.size() > 1);
    CHECK(!anyContains(rows.notes, "asked as"));
}

// A global named by several address instructions is one base (global-names): rows a constant
// distance apart need no check, and `g[i] += x`, whose load and store are one address, ran its
// scalar loop on every entry behind a check of that address against itself. `shifted` moves rows
// of the global a run-time distance and keeps its check.
static const std::string kGlobalRowsSrc = std::string(R"(
    import std;
    double<512> g_rows;
    #noinline function rows(const double* p, i64 n) -> void {
        for 0..n : b {
            const i64 ib = 3 * b;
            for 0..i64(8) : w {
                g_rows[(ib + 0) * 8 + w] = p[w] + double(b);
                g_rows[(ib + 1) * 8 + w] = p[8 + w] - p[w];
                g_rows[(ib + 2) * 8 + w] = p[w] * 2.0;
            }
        }
    }
    #noinline function added(const i64* parent, i64 n) -> void {
        for (i64 b = n - 1; b >= 1; b -= 1) {
            const i64 ip = 6 * parent[b];
            const i64 ib = 6 * b;
            for 0..i64(6) : c {
                for 0..i64(8) : w { g_rows[(ip + c) * 8 + w] += g_rows[(ib + c) * 8 + w]; }
            }
        }
    }
    #noinline function shifted(i64 k, i64 m) -> void {
        for 0..i64(16) : w { g_rows[k + w] = g_rows[m + w] + 1.0; }
    }
)") + kFillMixFns + R"(
    function main() -> int {
        const i64 cap = 128;
        double* x = alloc(8 * cap);
        i64<8> parent;
        for 0..8 : i { parent[i] = i64(i == 0 ? 0 : (i - 1) / 2); }
        i64 h = 13;
        for 0..i64(12) : k {
            fill(x, cap, 3 + k);
            rows(x, 20);
            rows(&g_rows[k], 4);
            h = mix(h, &g_rows[0], 512);
            fill(&g_rows[0], 512, k);
            added(&parent[0], 8);
            h = mix(h, &g_rows[0], 512);
            parent[5] = 5;
            fill(&g_rows[0], 512, k);
            added(&parent[0], 8);
            parent[5] = 2;
            shifted(k, 6);
            shifted(200, k);
            h = mix(h, &g_rows[0], 512);
        }
        free(x);
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec: a global's rows are one object, whichever instruction made its address",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kGlobalRowsSrc, 645384192);
    if (!vecVerdictsApply()) return;
    int seen = 0;
    for (const LoopVecReport& r : reports) {
        if (r.verdict == LoopVecVerdict::Decline) continue;
        INFO(describe(r));
        if (r.function.rfind("rows@", 0) == 0) {
            ++seen;
            CHECK(r.checks.size() == 1);   // the pointer against the global
        } else if (r.function.rfind("added@", 0) == 0) {
            ++seen;
            CHECK(r.checks.size() == 1);   // the parent's row against the child's
        } else if (r.function.rfind("shifted@", 0) == 0) {
            ++seen;
            CHECK(r.verdict == LoopVecVerdict::WidenWithCheck);
        }
    }
    CHECK(seen >= 3);
}

// The matrices of an outer-widened nest in a global: its address, made in the loop that uses it,
// is no value the outer loop computes. `within` writes the product into the matrix it reads, at
// run-time offsets: apart, on top of each other, and partly so (the range check's scalar nest).
static const std::string kGlobalNestSrc = std::string(R"(
    import std;
    double<4096> g_m;
    double<4096> g_o;
    #noinline function product(i64 n) -> void {
        for 0..n : i {
            for 0..n : j {
                double s = 0.0;
                for 0..n : k { s += g_m[i * n + k] * g_m[k * n + j]; }
                g_o[i * n + j] = s;
            }
        }
    }
    #noinline function within(i64 a, i64 b, i64 n) -> void {
        for 0..n : i {
            for 0..n : j {
                double s = 0.0;
                for 0..n : k { s += g_m[a + i * n + k] * g_m[a + k * n + j]; }
                g_m[b + i * n + j] = s;
            }
        }
    }
)") + kFillMixFns + R"(
    function main() -> int {
        i64 h = 13;
        const i64<6> sizes = [1, 3, 8, 17, 33, 40];
        for 0..6 : t {
            const i64 n = sizes[t];
            fill(&g_m[0], 4096, n);
            product(n);
            h = mix(h, &g_o[0], n * n);
            fill(&g_m[0], 4096, n);
            within(0, 2048, n);
            h = mix(h, &g_m[0], 4096);
            fill(&g_m[0], 4096, n % 2);
            within(7, 7 + n, n / 6);
            within(5, 5, n / 6);
            h = mix(h, &g_m[0], 200);
        }
        return int(h & 0x3FFFFFFF);
    }
)";

TEST_CASE("LoopVec: an outer nest over a global's rows widens", "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kGlobalNestSrc, 158142050);
    if (!vecVerdictsApply()) return;
    for (const char* fn : {"product@", "within@"}) {
        std::string given;
        bool outer = false;
        for (const LoopVecReport& r : reports) {
            if (r.function.rfind(fn, 0) != 0) continue;
            given += "\n" + describe(r);
            outer = outer || (r.verdict != LoopVecVerdict::Decline && anyContains(r.notes, "outer loop over"));
        }
        INFO(given);
        CHECK(outer);
    }
}

// The loop around a lane loop: once the lanes are one vector, what the rows read and accumulate
// at one address stays in registers (licm-vector-memory). `rows` is the shape that should; the
// others are where a vector kept across the loop would be wrong, compared against the scalar run:
// an accumulator inside the array the rows read, a loop left early, one that never runs.
static const char* kLaneAccumulatorSrc = R"(
    import string;
    struct Lanes { double<8> acc; double<256> m; double<8> x; i64<8> n; i64<256> k; float<16> f; float<256> g; }
    Lanes g_s;

    #noinline function rows(Lanes* s, int n) -> void {
        for 0..n : k { for 0..8 : w { s.acc[w] += s.m[k * 8 + w] * s.x[w]; } }
    }
    #noinline function inside(Lanes* s, int n, int at) -> void {
        for 0..n : k { for 0..8 : w { s.m[at + w] += s.m[k * 8 + w] * s.x[w]; } }
    }
    #noinline function leave_past(Lanes* s, int n, double stop) -> int {
        for 0..n : k {
            for 0..8 : w { s.acc[w] += s.m[k * 8 + w]; }
            if (s.acc[3] > stop) { return k; }
        }
        return -1;
    }
    #noinline function counts(Lanes* s, int n) -> void {
        for 0..n : k { for 0..8 : w { s.n[w] += s.k[k * 8 + w]; } }
    }
    #noinline function floats(Lanes* s, int n) -> void {
        for 0..n : k { for 0..16 : w { s.f[w] += s.g[k * 16 + w]; } }
    }

    function main() -> int {
        Lanes* s = &g_s;
        for 0..8 : w { s.acc[w] = 1.0; s.x[w] = 0.5 + w; s.n[w] = i64(w); }
        for 0..16 : w { s.f[w] = 2.0f; }
        for 0..256 : i { s.m[i] = (i * 7) % 11; s.k[i] = (i * 5) % 13; s.g[i] = float((i * 3) % 7); }
        i64 h = 0;
        const int<4> trips = [32, 0, 1, 7];
        for 0..4 : t {
            const int n = trips[t];
            rows(s, n);
            inside(s, n % 9, 24);
            inside(s, n % 5, 3);
            h = h * 31 + leave_past(s, n, 900.0);
            counts(s, n);
            floats(s, n / 2);
        }
        for 0..8 : w { h = h * 31 + i64(s.acc[w] * 4.0) + s.n[w] * 7; }
        for 0..16 : w { h = h * 31 + i64(s.f[w]); }
        for 0..64 : i { h = h * 31 + i64(s.m[i] * 4.0); }
        return int(h % 1000000007);
    }
)";
TEST_CASE("LoopVec: what the rows around a lane loop accumulate stays in a register", "[vec][loopvec][licm]") {
    if (g_testOptLevel != OptLevel::O2) return;
    requireScalarResult(kLaneAccumulatorSrc, 987956870);
    if (!vecVerdictsApply()) return;
    const std::string dump = codeDumpOf(kLaneAccumulatorSrc, "asm");
    // One write-back an exit, none in the loop, whose rows then touch memory once each: every
    // access of `rows` at a displacement without an index is outside the loop.
    for (const char* fn : {"rows@", "counts@", "floats@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << ":\n" << body);
        REQUIRE(!body.empty());
        const size_t loop = body.find("rangefor.body.us");
        REQUIRE(loop != std::string::npos);
        const std::string inLoop = body.substr(loop, body.find("vec.loop.exit", loop) - loop);
        for (const char* store : {"vmovupd [", "vmovups [", "vmovdqu [", "vmovdqu64 ["})
            CHECK(countOf(inLoop, store) == 0);
    }
}

// Two global arrays are two objects: no overlap check between them (alias-distinct-globals).
// `within` moves one array onto itself at a run-time distance and keeps its check.
static const char* kGlobalsSrc = R"(
    import string;
    double<256> g_a;
    double<256> g_b;
    double<256> g_c;
    #noinline function apart(int n) -> void { for 0..n : i { g_a[i] = g_b[i] + 2.0 * g_c[i]; } }
    #noinline function within(int n, int k) -> void { for 0..n : i { g_a[i] = g_a[i + k] + 1.0; } }
    function main() -> int {
        for 0..256 : i { g_b[i] = i; g_c[i] = 1.0; }
        apart(256);
        within(200, 0); within(200, 3); within(200, 40);
        double h = 0.0;
        for 0..256 : i { h = h + g_a[i] * double(i % 7 + 1); }
        return int(h);
    }
)";
TEST_CASE("LoopVec: two global arrays need no overlap check", "[vec][loopvec][alias]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(kGlobalsSrc, 167812);
    if (!vecVerdictsApply()) return;
    const LoopVecReport apart = reportFor(reports, "apart@");
    INFO(describe(apart));
    CHECK(apart.verdict == LoopVecVerdict::Widen);
    CHECK(apart.checks.empty());
    const std::vector<LoopVecReport> within = reportsOf(reports, "within@");   // a versioned loop: two
    CHECK(!within.empty());
    for (const LoopVecReport& r : within) {
        INFO(describe(r));
        CHECK(r.verdict == LoopVecVerdict::WidenWithCheck);
    }
}

// A local zeroed or copied in a function of wide vectors, one element then written and the whole
// read back: the fill and the copy move the function's width (wide-block-moves), whose stores the
// wide loads can be forwarded from. `tail` ends in 32, 16, 8 and 4 bytes; `plain` holds no wide
// vector and keeps 16.
static const char* kWideMovesSrc = R"(
    import string;
    struct Row { double<32> v; }
    struct Odd { double<14> v; double x; float y; }
    struct Out { Row a; double<32> sum; double<64> v; double<64> in; Odd odd; }
    Out g_o;
    #noinline function zeroed(Out* o, size_t at) -> void {
        double<64> t;
        t[at] = 1.0;
        for 0..64 : i { o.v[i] = o.v[i] + t[i] * o.in[i]; }
    }
    #noinline function copied(Out* o, size_t at) -> void {
        Row t = o.a;
        t.v[at] = 1.0;
        for 0..32 : i { o.sum[i] = o.sum[i] + t.v[i]; }
    }
    #noinline function tail(Out* o, size_t at) -> double {
        Odd t = o.odd;
        t.v[at] = 3.0;
        for 0..8 : i { o.sum[i] = o.sum[i] + t.v[i]; }
        return t.x + double(t.y) + t.v[13];
    }
    #noinline function plain(Out* o, Out* from) -> void { o.odd = from.odd; }
    function main() -> int {
        Out* o = &g_o;
        for 0..64 : i { o.in[i] = i; }
        for 0..32 : i { o.a.v[i] = i * 2; }
        for 0..14 : i { o.odd.v[i] = i + 1; }
        o.odd.x = 5.0; o.odd.y = 7.0f;
        double h = 0.0;
        for 0..64 : k { zeroed(o, k); copied(o, k % 32); h += tail(o, k % 14); }
        Out other;
        plain(&other, o);
        for 0..64 : i { h = h + o.v[i] * double(i % 5 + 1); }
        for 0..32 : i { h = h + o.sum[i] * double(i % 3 + 1); }
        return int(h + other.odd.x + double(other.odd.y) + other.odd.v[13]);
    }
)";
TEST_CASE("LoopVec: a wide function zeroes and copies its locals at its own width", "[vec][loopvec][codegen]") {
    if (g_testOptLevel != OptLevel::O2) return;
    requireScalarResult(kWideMovesSrc, 133886);
    if (!vecVerdictsApply()) return;
    const std::string dump = codeDumpOf(kWideMovesSrc, "asm");
    for (const char* fn : {"zeroed@", "copied@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << ":\n" << body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "], xmm") <= 1);   // the one element written
        CHECK(countOf(body, "vzeroupper") == 1);
    }
    const std::string plain = functionAsm(dump, "plain@");
    INFO(plain);
    REQUIRE(!plain.empty());
    CHECK(countOf(plain, "ymm") + countOf(plain, "zmm") == 0);
}

// Rows of a constant trip, added into another row of the same buffer: `add<T>` for every trip
// from 3 to 33 doubles and `iadd<T>` for dwords, the second row at every distance -12..12 from
// the first, so each side of the overlap check runs. `accum` is a robots mass matrix's
// backward accumulation: a local buffer filled a row at a time, each row then added into its
// parent's, which a run-time index names. Small integers: every result exact.
static std::string shortTripSrc() {
    std::string fns, calls;
    for (int t = 3; t <= 33; ++t) {
        const std::string n = std::to_string(t);
        fns += "#noinline function add" + n + "(double* d, const double* s) -> void { for 0.." + n +
               " : i { d[i] = d[i] + s[i]; } }\n";
        fns += "#noinline function iadd" + n + "(int* d, const int* s) -> void { for 0.." + n +
               " : i { d[i] = d[i] + s[i]; } }\n";
        // A function a trip: all of them in main is one 190-loop function, a minute to compile.
        fns += "#noinline function run" + n + "(double* x, int* q, i64 cap, i64 k, i64 h0) -> i64 {\n"
               "i64 h = h0; fill(x, cap, 3); add" + n + "(x +@ 40, x +@ (40 + k)); h = mix(h, x, cap);\n"
               "for 0..cap : i { q[i] = int(i % 11); } iadd" + n + "(q +@ 40, q +@ (40 + k));\n"
               "for 0..cap : i { h = h * 31 + i64(q[i]); } return h; }\n";
        calls += "h = run" + n + "(x, q, cap, k, h);\n";
    }
    return "import std;\n" + fns + R"(
        #noinline function accum(const i64* parent, const double* src, i64 nl, double* out) -> void {
            double<80> row = noinit;
            for 0..nl : b {
                for 0..10 : c { row[b * 10 + i64(c)] = src[b * 10 + i64(c)]; }
            }
            for (i64 b = nl - 1; b >= 1; b = b - 1) {
                const i64 p = parent[b];
                for 0..10 : c { row[p * 10 + i64(c)] = row[p * 10 + i64(c)] + row[b * 10 + i64(c)]; }
            }
            for 0..nl : b {
                for 0..10 : c { out[b * 10 + i64(c)] = row[b * 10 + i64(c)]; }
            }
        }
    )" + kFillMixFns + R"(
        function main() -> int {
            i64 cap = 96;
            double* x = alloc(8 * cap);
            double* y = alloc(8 * cap);
            int* q = alloc(4 * cap);
            i64 h = 13;
            for (i64 k = -12; k <= 12; ++k) {
    )" + calls + R"(
            }
            i64<8> parent = [-1, 0, 0, 2, 1, 4, 2, 6];
            fill(x, cap, 5);
            fill(y, cap, 1);
            accum(&parent[0], x, 8, y);
            h = mix(h, y, cap);
            free(x); free(y); free(q);
            return int(h & 0x3FFFFFFF);
        }
    )";
}

TEST_CASE("LoopVec: a short constant trip takes the vector width that fits it",
          "[vec][loopvec][vec-differential]") {
    const std::vector<LoopVecReport> reports = requireScalarResult(shortTripSrc(), 891700905);
    if (!vecVerdictsApply()) return;
    const LoopVecReport ten = reportFor(reports, "add10@");
    INFO(describe(ten));
    CHECK(ten.verdict == LoopVecVerdict::WidenWithCheck);
    CHECK(ten.vf == 4);                              // 512 bits: one vector and a two-lane tail
    const LoopVecReport sixteen = reportFor(reports, "add16@");
    INFO(describe(sixteen));
    CHECK(sixteen.vf == targetLanes(8));             // whole vectors at either width
    const LoopVecReport long33 = reportFor(reports, "add33@");
    INFO(describe(long33));
    CHECK(long33.vf == targetLanes(8));
    // Whole vectors are run whole: a zmm vector iteration of two would leave one to a masked tail.
    for (const char* fn : {"add8@", "add24@"}) {
        const LoopVecReport whole = reportFor(reports, fn);
        INFO(describe(whole));
        CHECK(anyContains(whole.notes, targetLanes(8) == 8 ? "1 parts" : "2 parts"));
    }
    // The accumulation's rows stay memory whatever unrolls: it widens, not left to the unroller.
    bool widened = false;
    for (const LoopVecReport& r : reportsOf(reports, "accum@"))
        if (r.verdict == LoopVecVerdict::WidenWithCheck && r.vf == 4) widened = true;
    CHECK(widened);
}

// A second load of an address the vector iteration already loaded takes that load's vector
// when no store between can write it (VecPlan::reloads). `shear` reads y[i] again after
// storing x[i] (another base: the overlap check keeps x a sweep from y); `ahead` reads x[i]
// again after storing x[i + 8] (the same base, a whole vector away); `clobber` reads x[i]
// again after storing x[i] itself, which must reload -- reusing would add a + a, not
// a + (a + 1). Every length 0..40, the shear's operands at every distance -12..12. Store-to-
// load forwarding is off: it would replace clobber's reload with the stored value before the
// vectorizer sees it, and the refusal would go untested.
static const std::string kReloadSrc = std::string(R"(
    import std;
    #noinline function ahead(double* x, double* y, i64 n) -> void {
        for 0..n : i { const double a = x[i]; x[i + 8] = a * 2.0; y[i] = a + x[i]; }
    }
    #noinline function clobber(double* x, double* y, i64 n) -> void {
        for 0..n : i { const double a = x[i]; x[i] = a + 1.0; y[i] = a + x[i]; }
    }
)") + kFillMixFns + kShearFns + R"(
    function main() -> int {
        i64 cap = 96;
        double* x = alloc(8 * cap);
        double* y = alloc(8 * cap);
        i64 h = 13;
        i64 n = 0;
        while (n <= 40) {
            h = shear_at_distances(x, cap, h, n);
            fill(x, cap, 4); fill(y, cap, 6);
            ahead(x, y, n);
            h = mix(mix(h, x, cap), y, cap);
            fill(x, cap, 5); fill(y, cap, 2);
            clobber(x, y, n);
            h = mix(mix(h, x, cap), y, cap);
            ++n;
        }
        free(x); free(y);
        return int(h & 0x3FFFFFFF);
    }
)";

// Store-to-load forwarding off, so the reloads reach the vectorizer as loads.
TEST_CASE("LoopVec reloads: a second load reuses the first's vector only when no store can write it "
          "(needs PHORM_SKIP_STORE_TO_LOAD=1)",
          "[.skip-store-to-load-on]") {
    requireLegFlag("skip-store-to-load", 1, "skip-store-to-load-on");
    const std::vector<LoopVecReport> reports = requireScalarResult(kReloadSrc, 569816936);
    if (!vecVerdictsApply()) return;
    for (const char* fn : {"shear@", "ahead@"}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
        CHECK(anyContains(r.notes, "1 reload(s) reuse a vector"));
    }
    const LoopVecReport c = reportFor(reports, "clobber@");
    INFO(describe(c));
    CHECK(c.verdict != LoopVecVerdict::Decline);
    CHECK_FALSE(anyContains(c.notes, "reload"));
}

// A module's own loop calling its own pure function in an arm: the module's early purity run
// (computeFunctionFacts) must have published the callee's fact before the loop's pipeline asks.
// Seeing only the end-of-backend run, math's sin / cos / tan buffer loops stay scalar while a
// script's loop calling the same functions through math's pmod widens. The callee passes a
// struct returned through a slot on to another function, which emits a CONSUME_SLOT the early
// run must not read as an effect (tan_any).
TEST_CASE("LoopVec: a module's loop calls its own pure function for the lanes that take an arm",
          "[vec][loopvec][modules]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    auto dir = testTempDir() / "phorm_lanepure_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "lanepure.phorm");
        m << "struct Two { double a; double b; }\n"
             "#inline function split2(double v) -> Two { Two t; t.a = v; t.b = v * v; return t; }\n"
             "#inline function join2(Two t) -> double { return t.a + t.b; }\n"
             "#noinline function far(double v) -> double { return join2(split2(v)) + 1.0; }\n"
             "export function apply(i64 n, const double* x, double* y) -> void {\n"
             "    for 0..n : i {\n"
             "        double v = x[i] * 2.0;\n"
             "        if (x[i] > 100.0) v = far(x[i]);\n"
             "        y[i] = v;\n"
             "    }\n"
             "}\n";
    }
    const std::string src =
        "import memory;\n"
        "import lanepure;\n"
        "function main() -> int {\n"
        "    double* x = alloc(8 * 16);\n"
        "    double* y = alloc(8 * 16);\n"
        "    for 0..16 : i { x[i] = double(i); }\n"
        "    x[5] = 200.0;\n"
        "    apply(16, x, y);\n"
        "    const int r = int(y[5] - 40201.0) + int(y[7] - 14.0);\n"
        "    free(x);\n"
        "    free(y);\n"
        "    return r;\n"
        "}\n";
    const FlagOverride trace("trace-loopvec", "1");
    (void)takeLoopVecReports();
    std::optional<int64_t> r;
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    }
    const std::vector<LoopVecReport> reports = takeLoopVecReports();
    REQUIRE(r.has_value());
    CHECK(*r == 0);
    const LoopVecReport a = reportFor(reports, "lanepure.apply@");
    INFO(describe(a));
    CHECK(a.verdict != LoopVecVerdict::Decline);
    CHECK_FALSE(anyContains(a.declines, "may write memory"));
    std::filesystem::remove_all(dir);
}

// An f32 loop's lane call: the call's widths are checked against the lane type, which the body
// scan decides -- checked during the scan, they read the default f64 and every float callee's
// 4-byte result is "not an FP lane".
TEST_CASE("LoopVec: an f32 loop calls a float function for the lanes that take an arm", "[vec][loopvec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::string src = R"(
        import memory;
        #noinline function farf(float v) -> float { return v * v + 1.0f; }
        #noinline function applyf(i64 n, const float* x, float* y) -> void {
            for 0..n : i {
                float v = x[i] * 2.0f;
                if (x[i] > 100.0f) v = farf(x[i]);
                y[i] = v;
            }
        }
        function main() -> int {
            float* x = alloc(4 * 32);
            float* y = alloc(4 * 32);
            for 0..32 : i { x[i] = float(i); }
            x[5] = 200.0f;
            applyf(32, x, y);
            const int r = int(y[5] - 40001.0f) + int(y[7] - 14.0f);
            free(x);
            free(y);
            return r;
        }
    )";
    std::optional<int64_t> r;
    const std::vector<LoopVecReport> reports = tracedVecRun(src, r);
    CHECK(*r == 0);
    const LoopVecReport a = reportFor(reports, "applyf@");
    INFO(describe(a));
    CHECK(a.verdict != LoopVecVerdict::Decline);
    CHECK(a.vf == targetLanes(4));   // at 512 its mask bits are KMOVQ's, its result two ymm halves
}

// A body whose branches form a DAG, not a nest: atan(float)'s
// reduction written with two `mid && !big ? ... : 0` selects, whose shared test jump threading
// duplicates across them, leaving a join entered from three blocks of different arms. It widens,
// every lane computing what the scalar loop does (a hash of all 200 results, over trips 0..199 so
// every remainder runs), on inputs spanning all three intervals.

// `kernel` (`fn(i64 n, const T* x, T* y)`, T float or double) and a main returning a hash of every
// result it gives over trips 0..199, so every remainder runs, on x from -6 by 1/16.
static std::string withKernelHashMain(const char* kernel, const char* fn, bool f64) {
    const std::string t = f64 ? "double" : "float";
    const std::string suffix = f64 ? "" : "f";
    // A result's bits, as a u32: a double's two halves folded together.
    const std::string bits = f64 ? "u32((bit_cast<u64>(y[i]) >> 32) ^ (bit_cast<u64>(y[i]) & u64(0xFFFFFFFF)))"
                                 : "bit_cast<u32>(y[i])";
    return std::string(kernel) + R"(
    function main() -> int {
        )" + t + "* x = alloc(" + (f64 ? "8" : "4") + R"( * 200);
        )" + t + "* y = alloc(" + (f64 ? "8" : "4") + R"( * 200);
        u32 h = u32(0);
        for 0..200 : n {
            for 0..200 : i { x[i] = )" + t + "(i) * 0.0625" + suffix + " - 6.0" + suffix + "; y[i] = -9.0" + suffix + R"(; }
            )" + fn + R"((i64(n), x, y);
            for 0..200 : i { h = h * u32(31) + )" + bits + R"(; }
        }
        free(x);
        free(y);
        return int(h & u32(0x7FFFFFFF));
    }
)";
}

static std::string withFloatKernelHashMain(const char* kernel, const char* fn) {
    return withKernelHashMain(kernel, fn, false);
}

static const char* kVecDagSrc = R"(
    import std;
    struct Red { float t; float tl; float ch; float cl; }
    #inline function tsl(float a, float b, float s) -> float {
        const float bb = s - a;
        return (a - (s - bb)) + (b - bb);
    }
    #inline function red(float a) -> Red {
        const bool big = a > 2.4142135f;
        const bool mid = a > 0.41421357f;
        const float am = a - 1.0f;
        const float ap = a + 1.0f;
        const float num = big ? -1.0f : (mid ? am : a);
        const float den = big ? a : (mid ? ap : 1.0f);
        const float numl = mid && !big ? tsl(a, -1.0f, am) : 0.0f;
        const float denl = mid && !big ? tsl(a, 1.0f, ap) : 0.0f;
        Red r;
        r.t = num / den;
        r.tl = (fma(-r.t, den, num) + fma(-r.t, denl, numl)) / den;
        const float c = big ? 1.0f : (mid ? 0.5f : 0.0f);
        r.ch = c * 1.5707963f;
        r.cl = c * -4.3711388e-8f;
        return r;
    }
    #noinline function dag(i64 n, const float* x, float* y) -> void {
        for 0..n : i {
            const float a = fabs(x[i]);
            const Red r = red(a);
            const float w = r.t * r.t;
            const float p = fma(fma(w, 0.08f, -0.14f), w, -0.33333334f);
            const float sh = r.ch + r.t;
            const float sl = (r.ch - sh) + r.t;
            y[i] = sh + (sl + (r.cl + fma(r.tl, fma(w, w - 1.0f, 1.0f), r.t * w * p)));
        }
    }
)";

TEST_CASE("LoopVec: a body whose branches form a DAG, not a nest, widens", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withFloatKernelHashMain(kVecDagSrc, "dag"), 713311143);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "dag@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(d.vf == targetLanes(4));
}

// Filters: a count stepped in one arm and read only to address stores there (VecPlan::Reduction::
// filter). `kept` packs its lanes; the rest decline: `reads` adds the count up in the loop, `twos`
// steps it by two, and `always` stores at it on every iteration, where the next store overwrites
// an element not kept. scripts/selftests/filter_loop_selftest.phorm runs every trip and element.
static const char* kVecFilterSrc = R"(
    #noinline function kept(int* o, const int* a, i64 n, int t) -> i64 {
        i64 k = 0;
        for 0..n : i { if (a[i] > t) { o[k] = a[i]; ++k; } }
        return k;
    }
    #noinline function reads(int* o, const int* a, i64 n, int t, i64* sum) -> i64 {
        i64 k = 0;
        i64 s = 0;
        for 0..n : i { if (a[i] > t) { o[k] = a[i]; s += k; ++k; } }
        *sum = s;
        return k;
    }
    #noinline function twos(int* o, const int* a, i64 n, int t) -> i64 {
        i64 k = 0;
        for 0..n : i { if (a[i] > t) { o[k] = a[i]; k += 2; } }
        return k;
    }
    #noinline function always(int* o, const int* a, i64 n, int t) -> i64 {
        i64 k = 0;
        for 0..n : i { o[k] = a[i]; if (a[i] > t) { ++k; } }
        return k;
    }
    function main() -> int {
        int<40> a;
        int<80> o;
        for 0..40 : i { a[i] = int(i * 7 % 40); }          // 0..39, each once: 20 of them above 19
        int bad = 0;
        if (kept(o.begin(), a.begin(), 40, 19) != 20 || o[0] != 21 || o[19] != 33) { bad += 1; }
        i64 sum = 0;
        if (reads(o.begin(), a.begin(), 40, 19, &sum) != 20 || sum != 190) { bad += 2; }
        if (twos(o.begin(), a.begin(), 40, 19) != 40 || o[2] != 28 || o[38] != 33) { bad += 4; }
        if (always(o.begin(), a.begin(), 40, 19) != 20 || o[0] != 21 || o[19] != 33) { bad += 8; }
        return bad;
    }
)";

TEST_CASE("LoopVec: a loop that keeps some elements packs each vector's kept lanes", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecFilterSrc, 0);
    if (!vecVerdictsApply()) return;
    const LoopVecReport kept = reportFor(reports, "kept@");
    INFO(describe(kept));
    CHECK(kept.verdict == LoopVecVerdict::WidenWithCheck);   // `o` apart from `a`
    CHECK(kept.vf == targetLanes(4));
    for (const char* fn : {"reads@", "twos@", "always@"}) {
        const LoopVecReport d = reportFor(reports, fn);
        INFO(describe(d));
        CHECK(d.verdict == LoopVecVerdict::Decline);
    }
}

// Counts (VecPlan::Reduction::count): the lanes are the elements' whatever the counter's width, an
// FP `==` (a vcmp's mask moved to a GPR and tested) counts as any compare does, and paths that step
// a count merge into one (`&&`, `||`, an `if` in an `if`). `same`, whose counter has the elements'
// width, stays a sum of lanes; `stored` has its truths for elements. `reads` declines: the loop
// reads its count. scripts/selftests/count_loop_selftest.phorm runs every trip, type and order.
static const char* kVecCountSrc = R"(
    #noinline function bytes(const u8* a, i64 n, u8 t) -> i64 {
        i64 k = 0;
        for 0..n : i { if (a[i] == t) { ++k; } }
        return k;
    }
    #noinline function wide(const int* a, i64 n, int t) -> i64 {
        i64 k = 0;
        for 0..n : i { if (a[i] < t) { ++k; } }
        return k;
    }
    #noinline function same(const int* a, i64 n, int t) -> int {
        int k = 0;
        for 0..n : i { if (a[i] == t) { ++k; } }
        return k;
    }
    #noinline function floats(const float* a, i64 n, float t) -> i64 {
        i64 k = 0;
        for 0..n : i { if (a[i] == t) { ++k; } }
        return k;
    }
    #noinline function both(const int* a, const int* b, i64 n, int lo, int hi) -> i64 {
        i64 k = 0;
        for 0..n : i { if (a[i] > lo && b[i] < hi) { ++k; } }
        return k;
    }
    #noinline function either(const int* a, const int* b, i64 n, int lo, int hi) -> i64 {
        i64 k = 0;
        for 0..n : i { if (a[i] > lo || b[i] < hi) { ++k; } }
        return k;
    }
    #noinline function nested(const int* a, const int* b, i64 n, int lo, int hi, i64* outer) -> i64 {
        i64 k = 0, all = 0;
        for 0..n : i { if (a[i] > lo) { ++all; if (b[i] < hi) { ++k; } } }
        *outer = all;
        return k;
    }
    #noinline function stored(int* o, const int* a, i64 n, int t) -> void {
        for 0..n : i { o[i] = a[i] == t ? 1 : 0; }
    }
    #noinline function reads(const int* a, i64 n, int t, i64* sum) -> i64 {
        i64 k = 0, s = 0;
        for 0..n : i { if (a[i] > t) { ++k; } s += k; }
        *sum = s;
        return k;
    }
    function main() -> int {
        u8<100> c;
        int<100> a, b, o;
        float<100> f;
        for 0..100 : i { a[i] = int(i * 7 % 100); b[i] = 99 - a[i]; c[i] = u8(i % 10); f[i] = i % 4; }
        int bad = 0;
        if (bytes(c.begin(), 100, 3) != 10) { bad += 1; }
        if (wide(a.begin(), 100, 30) != 30) { bad += 2; }
        if (same(a.begin(), 100, 30) != 1) { bad += 4; }
        if (floats(f.begin(), 100, 2.0f) != 25) { bad += 8; }
        if (both(a.begin(), b.begin(), 100, 49, 20) != 20) { bad += 16; }
        if (either(a.begin(), b.begin(), 100, 79, 50) != 50) { bad += 32; }
        i64 outer = 0;
        if (nested(a.begin(), b.begin(), 100, 49, 20, &outer) != 20 || outer != 50) { bad += 64; }
        stored(o.begin(), a.begin(), 100, 7);
        if (o[0] != 0 || o[1] != 1 || o[99] != 0) { bad += 128; }
        i64 sum = 0;
        if (reads(a.begin(), 100, 49, &sum) != 50 || sum == 0) { bad += 256; }
        return bad;
    }
)";

TEST_CASE("LoopVec: a count widens at its elements' width", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecCountSrc, 0);
    if (!vecVerdictsApply()) return;
    for (const auto& [fn, elemBytes] : {std::pair<const char*, int>{"bytes@", 1}, {"wide@", 4}, {"same@", 4},
                                        {"floats@", 4}, {"both@", 4}, {"either@", 4}, {"nested@", 4}, {"stored@", 4}}) {
        const LoopVecReport r = reportFor(reports, fn);
        INFO(describe(r));
        CHECK(r.verdict != LoopVecVerdict::Decline);
        CHECK(r.vf == targetLanes(elemBytes));
    }
    const LoopVecReport reads = reportFor(reports, "reads@");
    INFO(describe(reads));
    CHECK(reads.verdict == LoopVecVerdict::Decline);
}

// An 8-byte struct passed BY VALUE to an inline function, and on from it to another: the inliner
// moves the struct whole (a qword load and one qword store per copy it makes -- here one per
// field read). An SRA that splits that copy only when the value has a single store reader leaves
// every field slot of two copies overlapped by a qword access: the slots stay memory and the
// loop declines (atan(float)'s tail through a shared helper as a struct).
static const char* kVecStructArgSrc = R"(
    import std;
    struct P2 { float a; float b; }
    #inline function mk(float x) -> P2 { P2 p; p.a = x * 2.0f; p.b = x + 1.0f; return p; }
    #inline function sum(P2 p) -> P2 { P2 v; v.a = p.a + p.b; v.b = p.a - p.b; return v; }
    #inline function fin(float x, P2 p) -> float { const P2 v = sum(p); return x * v.a + v.b; }
    #noinline function sarg(i64 n, const float* x, float* y) -> void {
        for 0..n : i { y[i] = fin(x[i], mk(x[i])); }
    }
)";

// math's f32 atan2 and atan, whose struct copies go further than kVecStructArgSrc's: a qword
// copy read through a register copy before its stores, and a 16-byte copy split before its float
// fields were named, its gaps moved as dwords and later read as floats (SRA promotes such a
// partition in its FP class, moving the dwords' bits). Either can leave the loop scalar.
static const char* kVecMathAtanSrc = R"(
    import std;
    import math;
    #noinline function atans(i64 n, const float* x, float* y) -> void {
        for 0..n : i { y[i] = atan2_fast(x[i], x[i] * 0.7f - 1.0f) + atan_acc(x[i]); }
    }
)";

TEST_CASE("LoopVec: math's f32 atan2 and atan widen through their struct copies", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withFloatKernelHashMain(kVecMathAtanSrc, "atans"), 1957347899);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "atans@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(d.vf == (runsAtVectorBits(512) ? 16 : 8));   // f32 lanes, its doubles pairs of zmm at 512
}

// Bools merged at a join: `a || b` and `a && b` set 0 or 1 on each edge and meet in a phi, which
// a select then tests (pow(float)'s "y an odd integer"). A phi of bools and 0 / 1 constants is
// bools in bit lanes, blended like any merged value, and a test of one at a qword is the same test
// at the lanes' width. Every lane against the scalar loop, odd and even integers and not.
static const char* kVecBoolMergeSrc = R"(
    import std;
    #noinline function bools(i64 n, const float* x, float* y) -> void {
        for 0..n : i {
            const float v = x[i];
            const float ay = fabs(v * 2.0f);
            const bool yint = ay >= 8388608.0f || (ay + 8388608.0f) - 8388608.0f == ay;
            const bool odd = yint && (bit_cast<u32>(ay + 8388608.0f) & u32(1)) != u32(0);
            y[i] = v < 0.0f ? (yint ? (odd ? -v : v) : 0.5f) : v;
        }
    }
)";

TEST_CASE("LoopVec: bools merged by || and && widen as bit lanes", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withFloatKernelHashMain(kVecBoolMergeSrc, "bools"), 1952448512);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "bools@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(d.vf == targetLanes(4));
}

// A value ANDed with an FP compare's mask: a select of a negation (`v < 0 ? -w : w`, a sign bit
// ANDed with the mask, XORed in, as math's erfc does) and of a value against zero. At 512 the mask
// is a k register and each AND a VBLENDM against zero (kMaskedZeroSide); every lane against the
// scalar loop.
static const char* kVecMaskAndSrc = R"(
    import std;
    #noinline function zsel(i64 n, const double* x, double* y) -> void {
        for 0..n : i {
            const double v = x[i];
            const double w = v * 0.25 + 1.0;
            y[i] = (v < 0.0 ? -w : w) + (v > 1.0 ? v * 3.0 : 0.0);
        }
    }
)";

TEST_CASE("LoopVec: a value ANDed with an FP compare's mask widens at every width", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withKernelHashMain(kVecMaskAndSrc, "zsel", true), 1268111360);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "zsel@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(d.vf == targetLanes(8));
}

// float / int32 conversions of lane data in an f32 loop: `i32(f)` truncates into int32 bit lanes
// (vcvttps2dq), integer lane ops on them, and `float(i)` back (vcvtdq2ps). Every lane against the
// scalar loop, negative values (truncation toward zero) among them.
static const char* kVecF32IntConvertSrc = R"(
    import std;
    #noinline function cvts(i64 n, const float* x, float* y) -> void {
        for 0..n : i {
            const i32 k = i32(x[i] * 3.0f);
            y[i] = float(k + i32(7)) * 0.5f + bit_cast<float>(u32(i32(x[i] * 16.0f) & i32(255)) + u32(0x3F800000));
        }
    }
)";

TEST_CASE("LoopVec: float / int32 conversions widen in an f32 loop", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withFloatKernelHashMain(kVecF32IntConvertSrc, "cvts"), 841856969);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "cvts@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(d.vf == targetLanes(4));
}

// An f64 loop's conversions, its lanes qwords: `i32(d)` (VCVTTPD2DQ, zero-extended), `double(i)`
// of an i32 computed in the lanes (VPERMD's packing, VCVTDQ2PD), and `i64(d)` / `double(i)` of an
// i64 (a lane at a time). Every lane against the scalar loop.
static const char* kVecF64IntConvertSrc = R"(
    import std;
    #noinline function cvtd(i64 n, const float* x, float* y) -> void {
        for 0..n : i {
            const double v = double(x[i]) * 3.0;
            const i32 k = i32(v);
            const i64 q = i64(v * 1.0e12);
            y[i] = float(double(k) * 0.5 + double(q) * 1.0e-12);
        }
    }
)";

TEST_CASE("LoopVec: float / integer conversions widen in an f64 loop", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withFloatKernelHashMain(kVecF64IntConvertSrc, "cvtd"), 1169227776);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "cvtd@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
}

// An f64 loop's qword bit lanes read by 32-bit ops -- `k + 7`, a compare and select of `k`, a
// `u32` copy of a lane's bits -- and by a 64-bit arithmetic shift (`q >> 20`, AVX2 having no
// VPSRAQ): each lane against the scalar loop, negative values among them.
static const char* kVecQwordLaneOpsSrc = R"(
    import std;
    #noinline function qops(i64 n, const float* x, float* y) -> void {
        for 0..n : i {
            const double v = double(x[i]) * 3.0;
            const i32 k = i32(v) + i32(7);
            const i32 m = k > i32(9) ? k - i32(20) : k * i32(3);
            const i64 q = i64(v * 1.0e12);
            const u32 lo = u32(bit_cast<u64>(v));
            y[i] = float(double(m) * 0.5 + double(q >> 20) * 1.0e-6 + double(i32(lo & u32(255))));
        }
    }
)";

TEST_CASE("LoopVec: an f64 loop's bit lanes take 32-bit ops and a 64-bit arithmetic shift", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withFloatKernelHashMain(kVecQwordLaneOpsSrc, "qops"), 776180827);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "qops@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
}

// Its 64-bit arithmetic shift: VPSRAQ at v4 (ymm or zmm), which AVX2 lacks (sraQwords: there, the
// logical shift and a VPCMPGTQ sign mask).
TEST_CASE("LoopVec: a qword arithmetic shift is VPSRAQ at v4", "[vec][loopvec]") {
    const std::string src = std::string(kVecQwordLaneOpsSrc) + R"(
        function main() -> int {
            float* x = alloc(4 * 64);
            float* y = alloc(4 * 64);
            for 0..64 : i { x[i] = float(i) * 0.25f - 8.0f; }
            qops(64, x, y);
            free(x);
            free(y);
            return 0;
        }
    )";
    const std::string fn = widenedAsm(src, "qops@");
    if (fn.empty()) return;   // below -O2
    INFO(fn);
    // `q >> 20`: VPSRAQ by 20, or the sign mask shifted into the top 20 bits (VPSLLQ by 44).
    const bool v4 = targetIsa().level >= 4;
    auto shiftBy = [&](const std::string& op, const std::string& count) {   // lines of `op` ending in `count`
        size_t at = 0, n = 0;
        while ((at = fn.find(op, at)) != std::string::npos) {
            const std::string line = fn.substr(at, fn.find('\n', at) - at);
            if (line.size() >= count.size() && line.compare(line.size() - count.size(), count.size(), count) == 0) ++n;
            ++at;
        }
        return n;
    };
    CHECK((shiftBy("  vpsraq ", ", 20") >= 1) == v4);
    CHECK((shiftBy("  vpsllq ", ", 44") >= 1) == !v4);
}

// An f64 loop's unit-stride i64 data, loaded and stored at the lanes' width, selected by an f64
// compare: banded's batched ptsv records each system's first failed pivot as
// `info[s] = info[s] == 0 && d[s] <= 0 ? k : info[s]` (and the plain `d[s] <= 0 ? k : info[s]`).
// The i64 loads are bit lanes, the f64 compare's mask picks them, the i64 store writes them.
// Every lane against the scalar loop over n 0..199, signs and zeros (and -0.0) in d.
static const char* kVecI64MemLanesSrc = R"(
    import std;
    #noinline function firstbad(i64 n, const double* d, i64* info, i64 k) -> void {
        for 0..n : s { info[s] = info[s] == 0 && d[s] <= 0.0 ? k : info[s]; }
    }
    #noinline function lastbad(i64 n, const double* d, i64* info, i64 k) -> void {
        for 0..n : s { info[s] = d[s] <= 0.0 ? k : info[s]; }
    }
    function main() -> int {
        double* d = alloc(8 * 200);
        i64* info = alloc(8 * 200);
        u64 h = u64(0);
        for 0..200 : n {
            for 0..200 : s {
                const i64 r = (s * 7 + n) % 5;
                d[s] = r == 0 ? -1.5 : (r == 1 ? 0.0 : (r == 2 ? -0.0 : double(s) * 0.25));
                info[s] = (s % 3 == 0) ? i64(s) : 0;
            }
            for 0..4 : k {
                firstbad(i64(n), d, info, i64(k + 1));
                lastbad(i64(n), d, info, i64(k + 10));
            }
            for 0..200 : s { h = h * u64(31) + u64(info[s]); }
        }
        free(d);
        free(info);
        return int(h & u64(0x7FFFFFFF));
    }
)";

TEST_CASE("LoopVec: an f64 loop's i64 data are bit lanes an f64 compare selects", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecI64MemLanesSrc, 1924900584);
    if (!vecVerdictsApply()) return;
    for (const char* fn : {"firstbad@", "lastbad@"}) {
        const LoopVecReport d = reportFor(reports, fn);
        INFO(fn << describe(d));
        CHECK(d.verdict != LoopVecVerdict::Decline);
        CHECK(d.vf == targetLanes(8));
    }
    // firstbad's `d[s] <= 0.0 ? k : info[s]` reaches the vectorizer if-converted: a CMOV on the
    // UCOMISD's flags, the bit lanes chosen on that compare's mask.
    const LoopVecReport f = reportFor(reports, "firstbad@");
    INFO(describe(f));
    CHECK(anyContains(f.notes, "selected on an FP compare's mask"));
}

// An integer loop's i64 arithmetic shift right (VPSRAQ emulated), every lane against the scalar
// loop, over negative and positive values and every remainder.
static const char* kVecI64SarSrc = R"(
    import std;
    #noinline function sarq(i64 n, const i64* x, i64* y) -> void {
        for 0..n : i { y[i] = (x[i] >> 13) + (x[i] >> 1); }
    }
    function main() -> int {
        i64* x = alloc(8 * 64);
        i64* y = alloc(8 * 64);
        u64 h = u64(0);
        for 0..64 : n {
            for 0..64 : i { x[i] = (i64(i) - 32) * i64(123456789013); y[i] = 0; }
            sarq(i64(n), x, y);
            for 0..64 : i { h = h * u64(31) + u64(y[i]); }
        }
        free(x);
        free(y);
        return int(h & u64(0x7FFFFFFF));
    }
)";

TEST_CASE("LoopVec: an i64 arithmetic shift right widens", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecI64SarSrc, 1128462472);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "sarq@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
}

// math's f32 pow: its sign and special-value tests are such bools.
static const char* kVecMathPowSrc = R"(
    import std;
    import math;
    #noinline function pows(i64 n, const float* x, float* y) -> void {
        for 0..n : i { y[i] = pow_fast(x[i], x[i] * 0.5f + 0.25f) + pow_acc(-x[i], 3.0f); }
    }
)";

TEST_CASE("LoopVec: math's f32 pow widens", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withFloatKernelHashMain(kVecMathPowSrc, "pows"), 730782611);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "pows@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(d.vf == (runsAtVectorBits(512) ? 16 : 8));   // f32 lanes, its doubles pairs of zmm at 512
}

// The normal distribution and density, as an option's price takes them: two of the first and one
// of the second in a loop. Not `#inline` and over the inliner's threshold, they would stay calls,
// which the vectorizer declines in a block every lane runs.
static const char* kVecNormalSrc = R"(
    import std;
    import math;
    #noinline function phis(i64 n, const double* x, double* y) -> void {
        for 0..n : i { y[i] = normal_cdf(x[i]) - normal_cdf(-0.5 * x[i]) * normal_pdf(x[i]); }
    }
)";

TEST_CASE("LoopVec: math's normal distribution and density widen", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withKernelHashMain(kVecNormalSrc, "phis", true), 632782163);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "phis@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(d.vf == targetLanes(8));
}

// An option's price and Greeks (Black-Scholes, a dividend yield, expiry an arm): the forced
// `#inline` math bodies take the loop's function past the inliner's growth limit, after which
// `bit_cast` -- no bigger than its call -- must not be refused as growth and stay a CALL the
// vectorizer declines. x drives the strike and t; t is 0 at x = 0, so the expired arm runs.
static const char* kVecOptionSrc = R"(
    import std;
    import math;
    #noinline function options(i64 n, const double* x, double* y) -> void {
        for 0..n : i {
            double s = x[i] < 1.0 ? 1.0 : -1.0;
            double spot = 100.0;
            double strike = 100.0 * exp(0.05 * x[i]);
            double t = 0.1 * x[i] * x[i];
            double price = 0.0;
            double greeks = 0.0;
            if (t > 0.0) {
                double rate = 0.04;
                double dividend = 0.01;
                double vol = 0.25;
                double root_t = sqrt(t);
                double vol_t = vol * root_t;
                double df_rate = exp(-rate * t);
                double df_dividend = exp(-dividend * t);
                double d2 = (log(spot / strike) + (rate - dividend - 0.5 * vol * vol) * t) / vol_t;
                double d1 = d2 + vol_t;
                double cdf1 = normal_cdf(s * d1);
                double cdf2 = normal_cdf(s * d2);
                double pdf1 = normal_pdf(d1);
                price = s * (df_dividend * spot * cdf1 - strike * df_rate * cdf2);
                double delta = s * df_dividend * cdf1;
                double gamma = df_dividend * pdf1 / (spot * vol_t);
                double vega = spot * df_dividend * pdf1 * root_t;
                double decay = -spot * df_dividend * pdf1 * vol * 0.5 / root_t
                             - s * rate * strike * df_rate * cdf2 + s * dividend * spot * df_dividend * cdf1;
                double rho = s * strike * t * df_rate * cdf2;
                greeks = delta + gamma + vega + decay * (t >= 1.0 / 365.0 ? 1.0 / 365.0 : t) + rho;
            } else {
                double payoff = s * (spot - strike);
                price = payoff > 0.0 ? payoff : 0.0;
            }
            y[i] = price + 0.001 * greeks;
        }
    }
)";

TEST_CASE("LoopVec: an option's Greeks widen once forced inline bodies outgrow the inline limit", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withKernelHashMain(kVecOptionSrc, "options", true), 2092958008);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "options@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(d.vf == targetLanes(8));
}

// Seven input columns and seven output ones, a book's shape: with the index, fifteen values the
// loop carries, past loop rotation's cap of 14 for a scalar loop's pressure. A loop that indexes
// its columns by its own index and has no call or loop in it rotates whatever it carries, and
// the vectorizer counts only a rotated loop. Trips 0..63, a hash of every output.
static const char* kVecColumnsSrc = R"(
    import std;
    #noinline function columns(i64 n, const double* a, const double* b, const double* c, const double* d,
                               const double* e, const double* f, const double* g,
                               double* o1, double* o2, double* o3, double* o4, double* o5, double* o6, double* o7) -> void {
        for 0..n : i {
            const double s = a[i] + b[i];
            const double p = c[i] * d[i] - e[i];
            o1[i] = s * p;
            o2[i] = s - f[i];
            o3[i] = p + g[i];
            o4[i] = s * g[i] + p;
            o5[i] = a[i] > 0.5 ? s : p;
            o6[i] = f[i] * e[i];
            o7[i] = s + p + a[i];
        }
    }
    function main() -> int {
        double* m = alloc(8 * 64 * 14);
        u32 h = u32(0);
        for 0..64 : n {
            for 0..64 * 14 : k { m[k] = double(k % 97) * 0.03125 - 1.0; }
            columns(i64(n), m, m +@ 64, m +@ 128, m +@ 192, m +@ 256, m +@ 320, m +@ 384,
                    m +@ 448, m +@ 512, m +@ 576, m +@ 640, m +@ 704, m +@ 768, m +@ 832);
            for 0..64 * 14 : k { h = h * u32(31) + u32(bit_cast<u64>(m[k]) >> 32) + u32(bit_cast<u64>(m[k]) & u64(0xFFFFFFFF)); }
        }
        free(m);
        return int(h & u32(0x7FFFFFFF));
    }
)";

TEST_CASE("LoopVec: a column loop carrying more than rotation's cap is rotated and widens", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(kVecColumnsSrc, 783947072);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "columns@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(d.vf == targetLanes(8));   // doubles; its select is VBLENDMPD on a k mask at 512
}

TEST_CASE("LoopVec: a struct passed by value through inline functions widens", "[vec][loopvec][vec-differential]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA loop pipeline is -O2
    const std::vector<LoopVecReport> reports = requireScalarResult(withFloatKernelHashMain(kVecStructArgSrc, "sarg"), 635624960);
    if (!vecVerdictsApply()) return;
    const LoopVecReport d = reportFor(reports, "sarg@");
    INFO(describe(d));
    CHECK(d.verdict != LoopVecVerdict::Decline);
    CHECK(d.vf == targetLanes(4));
}

// The SVD's shear (x += a y, then y += b x with the new x) over two columns of one buffer, in the
// forms that group the stores by column: four elements a step (`g4`), eight (`g8`), and eight once,
// straight-line (`g8once`) -- each checked bit for bit against the one-element form, every n 0..40.
static const char* const kShearForms = R"(
    import memory;   // bit_cast
    #noinline function one(i64 n, double* x, double* y, double a, double b) -> void {
        for 0..n : i {
            const double xi = x[i] + a * y[i];
            x[i] = xi;
            y[i] = y[i] + b * xi;
        }
    }
    #noinline function g4(i64 n, double* x, double* y, double a, double b) -> void {
        i64 i = 0;
        while (i + 4 <= n) {
            double<4> xs;
            for 0..i64(4) : k { xs[k] = x[i + k] + a * y[i + k]; }
            for 0..i64(4) : k { x[i + k] = xs[k]; }
            for 0..i64(4) : k { y[i + k] = y[i + k] + b * xs[k]; }
            i += 4;
        }
        one(n - i, x +@ i, y +@ i, a, b);
    }
    #noinline function g8(i64 n, double* x, double* y, double a, double b) -> void {
        i64 i = 0;
        while (i + 8 <= n) {
            double<8> xs;
            for 0..i64(8) : k { xs[k] = x[i + k] + a * y[i + k]; }
            for 0..i64(8) : k { x[i + k] = xs[k]; }
            for 0..i64(8) : k { y[i + k] = y[i + k] + b * xs[k]; }
            i += 8;
        }
        one(n - i, x +@ i, y +@ i, a, b);
    }
    // x and y one buffer, 64 elements apart: the displacements separate them, so no tree here
    // waits on a check a straight-line block cannot take.
    #noinline function g8once(double* p, double a, double b) -> void {
        double<8> xs;
        for 0..i64(8) : k { xs[k] = p[k] + a * p[k + 64]; }
        for 0..i64(8) : k { p[k] = xs[k]; }
        for 0..i64(8) : k { p[k + 64] = p[k + 64] + b * xs[k]; }
    }
    function fill(double* p, i64 n) -> void {
        for 0..n : i { p[i] = double(i % 13) * 0.25 + 1.0; p[i + 64] = double(i % 7) * 0.5 - 1.0; }
    }
    function differ(double* p, double* q) -> int {
        int bad = 0;
        for 0..i64(128) : i { if (bit_cast<u64>(p[i]) != bit_cast<u64>(q[i])) { ++bad; } }
        return bad;
    }
    function main() -> int {
        double<128> want;
        double<128> got;
        int bad = 0;
        for 0..i64(41) : n {
            fill(&want[0], 64);
            one(n, &want[0], &want[64], 0.375, -0.625);
            fill(&got[0], 64);
            g4(n, &got[0], &got[64], 0.375, -0.625);
            bad += differ(&want[0], &got[0]);
            fill(&got[0], 64);
            g8(n, &got[0], &got[64], 0.375, -0.625);
            bad += differ(&want[0], &got[0]);
        }
        fill(&want[0], 64);
        one(8, &want[0], &want[64], 0.375, -0.625);
        fill(&got[0], 64);
        g8once(&got[0], 0.375, -0.625);
        bad += differ(&want[0], &got[0]);
        return bad;
    }
)";

// `fn`'s listing out of kShearForms, after its run returned 0: "" below -O2.
static std::string shearAsm(const char* fn) {
    const std::string dump = asmOfZeroExit(kShearForms);
    if (g_testOptLevel != OptLevel::O2) return std::string();
    return functionAsm(dump, fn);
}

// A splat SLP makes inside a loop of a value from outside it is made at the loop's entry
// (slp-hoist-splats), not broadcast by g4's tree every iteration.
TEST_CASE("SLP: a splat of a value from outside the loop is made before it", "[vec][slp][exec]") {
    const std::string fn = shearAsm("g4@");
    if (fn.empty()) return;
    INFO(fn);
    CHECK(countOf(innermostLoopLines(fn), "vbroadcast") == 0);
}

// A loop body of store runs alone is one graph (slp-loop-body-stores): x's runs and the y runs
// reading their lanes are costed and emitted together, y's operand x's vector. Tree by tree, y's
// second run gathers x's lanes the x tree then extracts: an extract and a repack of one value.
TEST_CASE("SLP: store streams sharing their scalars are one loop-body graph", "[vec][slp][exec]") {
    const std::string fn = shearAsm("g8@");
    if (fn.empty()) return;
    INFO(fn);
    const std::string loops = innermostLoopLines(fn);
    CHECK(countOf(loops, "vinsertf128") == 0);
    CHECK(countOf(loops, "vunpck") == 0);
}

// A loop-body graph's vector loads of one address are one (slp-loop-body-cse): the source reads y
// for x's update and again for y's, two scalar loads x's stores kept apart. Each y loaded twice is
// three loads to two stores; once, the loop loads no more than it stores.
TEST_CASE("SLP: a loop-body graph loads each address once", "[vec][slp][exec]") {
    const std::string fn = shearAsm("g8@");
    if (fn.empty()) return;
    INFO(fn);
    // The vector loop's lines (the scalar fallback the check versions out loads y twice, as the
    // source does).
    std::string vec;
    std::istringstream lines(innermostLoopLines(fn));
    for (std::string l; std::getline(lines, l);)
        if (l.find("ymm") != std::string::npos) vec += l + "\n";
    const size_t stores = countOf(vec, "], ");
    CHECK(countOf(vec, "[") - stores <= stores);
}

// A loop SLP vectorized is unrolled after it (slp-unroll): before SLP its body was source-unrolled
// scalar code the unroller leaves alone, after it one vector iteration of two stores a column.
TEST_CASE("SLP: a loop SLP vectorized is unrolled after it", "[vec][slp][exec]") {
    const std::string fn = shearAsm("g8@");
    if (fn.empty()) return;
    INFO(fn);
    CHECK(countOf(innermostLoopLines(fn), "vmovupd [") >= 8);
}

// One function a load order and a sign pattern of `lanes` elements of `ty`: `o[l] = a[order[l]] *
// b[l] + c[l]` for each order, `o[l] = c[l] +- a[l] * b[l]` for each pattern, and `m<k>`, both at
// once with `o` one of its own inputs. main checks each lane against the operation done alone
// (`#noinline`, so scalar), on small whole numbers, exact however a product fuses.
static std::string slpShuffleSrc(const char* ty, int lanes, const std::vector<std::vector<int>>& orders,
                                 const std::vector<uint32_t>& signs) {
    const std::string T = ty;
    std::string fns = "#noinline function one(" + T + " x, " + T + " y, " + T + " z, bool sub) -> " + T +
                      " { return sub ? z - x * y : z + x * y; }\n";
    std::string checks;
    auto emit = [&](const std::string& name, const std::vector<int>& order, uint32_t sub, bool inPlace) {
        const std::string ps = "const " + T + "* a, const " + T + "* b, const " + T + "* c, " + T + "* o";
        fns += "#noinline function " + name + "(" + ps + ") -> void {\n";
        std::string stores;
        for (int l = 0; l < lanes; ++l) {
            const std::string i = std::to_string(l);
            fns += "    const " + T + " v" + i + " = c[" + i + "] " + (sub >> l & 1 ? "-" : "+") + " a[" +
                   std::to_string(order[static_cast<size_t>(l)]) + "] * b[" + i + "];\n";
            stores += "    o[" + i + "] = v" + i + ";\n";
        }
        fns += stores + "}\n";
        checks += "    reset(&a[0], &b[0], &c[0], &o[0]);\n";
        for (int l = 0; l < lanes; ++l)
            checks += "    w[" + std::to_string(l) + "] = one(a[" + std::to_string(order[static_cast<size_t>(l)]) + "], b[" +
                      std::to_string(l) + "], c[" + std::to_string(l) + "], " + (sub >> l & 1 ? "true" : "false") + ");\n";
        const std::string out = inPlace ? "a" : "o";
        checks += "    " + name + "(&a[0], &b[0], &c[0], &" + out + "[0]);\n    for 0.." + std::to_string(lanes) +
                  " : i { if (" + out + "[i] != w[i]) { bad += 1; } }\n";
    };
    std::vector<int> same;
    for (int l = 0; l < lanes; ++l) same.push_back(l);
    for (size_t k = 0; k < orders.size(); ++k) emit("p" + std::to_string(k), orders[k], 0, false);
    for (size_t k = 0; k < signs.size(); ++k) emit("s" + std::to_string(k), same, signs[k], false);
    for (size_t k = 0; k < orders.size(); ++k)
        emit("m" + std::to_string(k), orders[k], signs[k % signs.size()], true);
    const std::string n = std::to_string(lanes), arr = T + "<" + n + "> ";
    return fns + "#noinline function reset(" + T + "* a, " + T + "* b, " + T + "* c, " + T + "* o) -> void {\n" +
           "    for 0.." + n + " : i { a[i] = " + T + "(int(i) * 3 + 2); b[i] = " + T + "(5 - int(i) * 2); c[i] = " + T +
           "(int(i) * int(i) + 1); o[i] = " + T + "(0); }\n}\n" + "function main() -> int {\n    int bad = 0;\n    " +
           arr + "a = noinit;\n    " + arr + "b = noinit;\n    " + arr + "c = noinit;\n    " + arr + "o = noinit;\n    " +
           arr + "w = noinit;\n" + checks + "    return bad;\n}\n";
}

static std::vector<std::vector<int>> allOrders(int lanes) {
    std::vector<int> o;
    for (int l = 0; l < lanes; ++l) o.push_back(l);
    std::vector<std::vector<int>> all;
    do all.push_back(o);
    while (std::next_permutation(o.begin(), o.end()));
    return all;
}

// Loads out of address order are one vector load shuffled (slp-permute), and adds mixed with
// subtracts one packed add with the subtracting lanes' product negated (slp-alternate): LLVM's
// ReorderIndices and its alternate opcodes.
TEST_CASE("SLP: every order of four loads and every mix of add and subtract keeps its lanes", "[vec][loopvec][slp][exec]") {
    std::vector<uint32_t> signs;
    for (uint32_t s = 0; s < 16; ++s) signs.push_back(s);
    const std::vector<std::vector<int>> orders = allOrders(4);
    for (const char* ty : {"double", "float"}) {
        INFO(ty);
        const std::string dump = asmOfZeroExit(slpShuffleSrc(ty, 4, orders, signs));
        if (g_testOptLevel != OptLevel::O2) continue;
        const bool d = std::string(ty) == "double";
        const char* scalarMul = d ? "mulsd" : "mulss";
        for (size_t k = 0; k < orders.size(); ++k)
            for (const char* f : {"p", "m"}) {
                const std::string fn = functionAsm(dump, (f + std::to_string(k) + "@").c_str());
                INFO(fn);
                CHECK(countOf(fn, scalarMul) + countOf(fn, d ? "13sd" : "13ss") + countOf(fn, d ? "31sd" : "31ss") == 0);
            }
        for (size_t k = 0; k < signs.size(); ++k) {
            const std::string fn = functionAsm(dump, ("s" + std::to_string(k) + "@").c_str());
            INFO(fn);
            CHECK(countOf(fn, "vxorps") == (signs[k] == 0 || signs[k] == 15 ? 0 : 1));
            CHECK(countOf(fn, scalarMul) == 0);
        }
    }
}

// Eight lanes: a zmm of doubles or a ymm of floats where the target has it, narrower trees where
// no one shuffle makes the order.
TEST_CASE("SLP: eight lanes in other orders and mixed signs keep their values", "[vec][loopvec][slp][exec]") {
    const std::vector<std::vector<int>> orders = {
        {1, 0, 3, 2, 5, 4, 7, 6}, {3, 2, 1, 0, 7, 6, 5, 4}, {2, 0, 3, 1, 6, 4, 7, 5}, {7, 6, 5, 4, 3, 2, 1, 0},
        {4, 5, 6, 7, 0, 1, 2, 3}, {0, 1, 3, 2, 4, 5, 6, 7}, {5, 1, 7, 3, 0, 2, 6, 4}};
    const std::vector<uint32_t> signs = {0x01, 0x80, 0xAA, 0x55, 0x0F, 0x96, 0x7F};
    for (const char* ty : {"double", "float"}) {
        INFO(ty);
        (void)asmOfZeroExit(slpShuffleSrc(ty, 8, orders, signs));
    }
}

// A quaternion product: four products a lane, three of them over b in another order, the signs of
// each level different. All packed: b loaded once and shuffled three times.
TEST_CASE("SLP: a quaternion product is packed throughout", "[vec][loopvec][slp][exec]") {
    const std::string dump = asmOfZeroExit(R"(
        #noinline function qmul(const double* a, const double* b, double* o) -> void {
            const double w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
            const double x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
            const double y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
            const double z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
            o[0] = w; o[1] = x; o[2] = y; o[3] = z;
        }
        function main() -> int {
            double<4> a = [1.0, 2.0, 3.0, 4.0];
            double<4> b = [5.0, 6.0, 7.0, 8.0];
            double<4> o = noinit;
            qmul(&a[0], &b[0], &o[0]);
            int bad = o[0] != -60.0 || o[1] != 12.0 || o[2] != 30.0 || o[3] != 24.0 ? 1 : 0;
            qmul(&a[0], &b[0], &b[0]);
            for 0..4 : i { if (b[i] != o[i]) { bad += 1; } }
            return bad;
        }
    )");
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string fn = functionAsm(dump, "qmul@");
    INFO(fn);
    CHECK(countOf(fn, "vmovupd [") == 1);
    CHECK(countOf(fn, "mulsd") + countOf(fn, "addsd") + countOf(fn, "subsd") == 0);
    CHECK(countOf(fn, "vpermpd") + countOf(fn, "vshufps") == 3);
}

// A balanced sum of four like operands or more is one vector op on them, folded in halves in the
// pairing written (slp-sums): the sums below round differently in another order. `b` comes from
// outside sums' loop in registers and is packed once, at its entry. Two operands stay scalar: a
// 16-byte load of values often stored apart, to save one instruction. Products that fp-contract
// fuses into the adds stay scalar too (packed, they would round twice), and pack without it.
TEST_CASE("SLP: a balanced sum is packed in the order written", "[vec][loopvec][slp][exec]") {
    const std::string dump = asmOfZeroExit(R"(
        #noinline function sub(double x, double y) -> double { return x - y; }
        #noinline function add(double x, double y) -> double { return x + y; }
        #noinline function gap4(const double* a, const double* b) -> double {
            return ((a[0] - b[0]) + (a[2] - b[2])) + ((a[1] - b[1]) + (a[3] - b[3]));
        }
        #noinline function gap8(const float* a, const float* b) -> float {
            return (((a[0] - b[0]) + (a[4] - b[4])) + ((a[2] - b[2]) + (a[6] - b[6]))) +
                   (((a[1] - b[1]) + (a[5] - b[5])) + ((a[3] - b[3]) + (a[7] - b[7])));
        }
        #noinline function gap2(const double* a, const double* b) -> double { return (a[0] - b[0]) + (a[1] - b[1]); }
        #noinline function dot4(const double* a, const double* b) -> double {
            return (a[0] * b[0] + a[2] * b[2]) + (a[1] * b[1] + a[3] * b[3]);
        }
        #noinline function sums(const double* a, double p, double q, double r, double s, double* o, i64 n) -> void {
            for 0..n : i {
                const double* v = &a[i * 5];
                o[i] = ((v[0] - p) + (v[2] - r)) + ((v[1] - q) + (v[3] - s));
            }
        }
        function main() -> int {
            double<40> a = noinit;
            double<4> b = [0.1, 0.7, 3.3, 9.9];
            double<8> o = noinit;
            float<8> x = noinit;
            float<8> y = noinit;
            for 0..40 : i { a[i] = 1.0 / double(int(i) + 3); }
            for 0..8 : i { x[i] = float(int(i) + 1); y[i] = float(3 - int(i)); }
            int bad = 0;
            int moved = 0;
            sums(&a[0], b[0], b[1], b[2], b[3], &o[0], 8);
            for 0..8 : i {
                const double* v = &a[i * 5];
                const double w = add(add(sub(v[0], b[0]), sub(v[2], b[2])), add(sub(v[1], b[1]), sub(v[3], b[3])));
                if (o[i] != w) { bad += 1; }
                if (gap4(v, &b[0]) != w) { bad += 1; }
                if (add(add(sub(v[0], b[0]), sub(v[1], b[1])), add(sub(v[2], b[2]), sub(v[3], b[3]))) != w) { moved += 1; }
            }
            if (moved == 0) { bad += 1; }   // the values must tell the orders apart
            if (gap8(&x[0], &y[0]) != float(40)) { bad += 1; }
            if (gap2(&a[0], &b[0]) != add(sub(a[0], b[0]), sub(a[1], b[1]))) { bad += 1; }
            const double<4> c = [1.0, 2.0, 3.0, 4.0];
            if (dot4(&c[0], &c[0]) != 30.0) { bad += 1; }
            return bad;
        }
    )");
    if (g_testOptLevel != OptLevel::O2) return;
    for (const char* name : {"gap4@", "gap8@", "sums@"}) {
        const std::string fn = functionAsm(dump, name);
        INFO(fn);
        CHECK(countOf(fn, "vsubp") >= 1);
        CHECK(countOf(fn, "subsd") + countOf(fn, "subss") == 0);
    }
    const std::string loop = innermostLoopLines(functionAsm(dump, "sums@"));
    INFO(loop);
    CHECK(countOf(loop, "vinsertf128") + countOf(loop, "vunpcklpd") == 0);
    CHECK(countOf(functionAsm(dump, "gap2@"), "vsubpd") == 0);
    const Flag* contract = FlagRegistry::instance().find("fp-contract");
    REQUIRE(contract);
    CHECK(countOf(functionAsm(dump, "dot4@"), "vmulpd") == (contract->asBool() ? 0 : 1));
}
