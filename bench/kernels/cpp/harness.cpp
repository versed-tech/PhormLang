// Native bench harness — C++ counterpart of bench/harness.phorm.
//
// Links the header-free kernel .cpp files as SEPARATE translation units, so
// each kernel's codegen is the standalone -O2 output and the harness's
// call into it is opaque (can't be inlined/constant-folded — the trap that
// made a naive smoke test fold to 0 us). Times each hot call with rdtsc, takes
// the MIN over `reps`, and prints `BENCHRESULT <tag> <us> us` in the exact
// format bench/harness.phorm emits, plus a `CHECKSUM <tag> <val>` line so the
// Phorm driver can assert per-kernel parity with the Phorm side.
//
// Mirrors the Phorm harness's setup/prep/run/checksum and parameters exactly:
// matmul n=512 Bsize=32, sha1 1 MiB, iters 20M, fib n=30, reps=5.

#if defined(_WIN32)
#  include <windows.h>   // QueryPerformance* -- TSC calibration
#  include <intrin.h>    // __rdtsc
#else
#  include <time.h>        // clock_gettime -- TSC calibration
#  include <x86intrin.h>   // __rdtsc, _mm_lfence
#endif
#include <cmath>       // std::floor (run_band's checksum)
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <utility>     // std::swap (run_math_fn's shuffle)
#include <vector>      // matmul_arr's std::vector<double> parameters

// ---- kernel prototypes (defined in the per-kernel .cpp TUs) -----------------
long long mix(int);                                  // int_alu_mix
long long bench(int);                                // inline_leaves
long long call_overhead(int);                        // call_overhead (a #noinline call)
long long cp_run(int, int);                          // callpress
long long cp_run_nr(int, int);                       // callpress_norec (control for callpress)
long long single_call(int);                          // single_call (wrapper shape)
long long rot8(int);                                 // shuffle
long long nested_rt(int);                            // nested (run-time)
long long nested_ct(int);                            // nested (compile-time)
long long nested_fp(int);                            // nested (FP, pure-unroll)
long long prefix_sum(int*, int*, int, int);          // array1d (loop-carried store)
long long saxpy(double*, double*, double, int, int); // array1d (mul-add, LICM)
long long dot(double*, double*, int, int);           // array1d (reduction IV)
long long triangular_nest(int, int);                 // loop_algebra (triangular SCEV)
long long poly_eval_iter(int*, int, int, int);       // loop_algebra (Horner loop)
long long iter_sum_n(int, int);                      // loop_algebra (closed form)
long long iter_gcd(int, int);                        // loop_algebra (Euclid loop)
long long gather_sum(int*, int*, int, int);          // indirect_mem (non-affine load)
long long scatter_add(int*, int*, int, int);         // indirect_mem (non-affine store)
long long histogram_u8(int*, int*, int, int);        // indirect_mem (indirect inc)
long long early_exit_scan(int*, int, int, int);         // byte_scan (counted, early break)
long long memchr_scalar(unsigned char*, int, int, int); // byte_scan (same shape, byte width)
long long strlen_scalar(unsigned char*, int);           // byte_scan (sentinel, no bound)
long long strlen_short(unsigned char*, int, int);       // byte_scan (sentinel, short strings)
long long memchr_short(unsigned char*, int, int, int, int); // byte_scan (counted, short records)
long long slen_call_short(unsigned char*, int, int);    // byte_scan (sentinel behind a call)
struct Node { Node* next; int val; int pad; };          // mem_shapes
struct Vec3 { int x; int y; int z; };                   // mem_shapes
long long list_sum(Node*, int);                         // mem_shapes (dependence chain)
long long stencil_1d(int*, int*, int, int);             // mem_shapes (overlapping window)
long long aos_dot(Vec3*, Vec3*, int, int);              // mem_shapes (interleaved fields)
long long soa_dot(int*, int*, int*, int*, int*, int*, int, int);  // mem_shapes (split arrays)
long long binary_search(int*, int, int*, int, int);     // branch_shapes (diamond)
long long state_machine(unsigned char*, int, int);      // branch_shapes (carried target)
long long interp_dispatch(unsigned char*, int, int);    // branch_shapes (switch dispatch)
long long switch_const(unsigned char*, int, int);       // branch_shapes (dense switch of constants)
long long switch_work(unsigned char*, int, int);        // branch_shapes (dense switch of work)
long long bswap_buffer(unsigned int*, unsigned int*, int, int);   // bytes_peep (bswap idiom)
long long pack_bytes(unsigned int*, unsigned char*, int, int);    // bytes_peep (4 bytes -> u32)
long long unpack_bytes(unsigned char*, unsigned int*, int, int);  // bytes_peep (u32 -> 4 bytes)
long long atoi_loop(unsigned char*, int, int);          // parse_lite (mul10 + digit)
long long ws_skip(unsigned char*, int, int);            // parse_lite (whitespace classify)
void insertion_sort(int*, int, int);                    // sort_adjacent (small blocks)
void heapsort_iter(int*, int);                          // sort_adjacent (sift-down CFG)
long long filter_compact(int*, int*, int, int);         // filter_compact (carried write index)
long long clamp_loop(int*, int*, int, int, int, int);   // select_arith (two selects)
long long abs_diff_sum(unsigned char*, unsigned char*, int, int);  // select_arith (abs idiom)
long long count_if(int*, int, int);                     // select_arith (carried count, int)
long long count_lt_u8(unsigned char*, int, int);        // select_arith (carried count, byte)
long long gesummv(double*, double*, double*, double*, double*, int, int);  // polybench_lite
long long atax(double*, double*, double*, double*, int, int);              // polybench_lite
long long gemv_row(double*, double*, double*, long long, int);             // linalg_lite (ordered dot)
long long gemv_col(double*, double*, double*, long long, int);             // linalg_lite (axpy per column)
long long ger(double*, double*, double*, double*, long long, int);         // linalg_lite (rank-1 update)
long long transpose(double*, double*, long long, int);                     // linalg_lite (strided store)
long long conv1d(double*, double*, long long, int);                        // linalg_lite (overlapping loads)
long long mm4x4(double*, double*, double*, long long, int);                // linalg_lite (SLP shape)
long long saxpy_f32(float*, float*, float*, long long, int);               // vec_modes (f32 map)
long long isum_i32(int*, long long, int);                                  // vec_modes (int reduction)
long long isum_i64(long long*, long long, int);                            // vec_modes (i64 reduction)
long long fmax_f64(double*, long long, int);                               // vec_modes (max reduction)
long long cvt_i32_f64(int*, double*, long long, int);                      // vec_modes (int -> double)
long long select_f64(double*, double*, long long, int);                    // vec_modes (blend)
long long cmul_aos(double*, double*, double*, long long, int);             // vec_modes (interleave 2)
long long matmul_arr(std::vector<double>&, std::vector<double>&, std::vector<double>&, size_t);  // matmul_arr
long long geom_series(int, int);                        // iv_shapes (geometric recurrence)
long long countdown_iv(int*, int, int);                 // iv_shapes (count-down IV)
long long strided_sum(int*, int, int);                  // iv_shapes (stride 3)
long long memcpy_loop(int*, int*, int, int);            // mem_loops (keyed copy)
long long memset_loop(int*, int, int);                  // mem_loops (fill)
long long sparse_spmv(int*, int*, int*, int*, int*, int, int);  // spmv (CSR gather)
int gtsv_solve(double*, double*, double*, double*, int);                  // band_solve (banded's ports)
int ptsv_solve(double*, double*, double*, int);
int gbtrf_factor(double*, long long*, int, int, int);
int gbsv_solve(double*, long long*, double*, int, int, int);
int ptsv_batch_solve(double*, double*, double*, long long*, int, int);
struct V3 { double x; double y; double z; };                              // vec3_args
struct M9 { double m[9]; };
struct Obj { M9 mat; V3 pos; double size[3]; };
long long vec3_forward(const V3*, int, int);
long long vec3_inline(const V3*, int, int);
long long vec3_support(const Obj*, const V3*, int, int);
extern const double gjkStP[3072];                                         // gjk_simplex
extern const long long gjkStN[256];
long long gjk_s1d(const double*, const long long*, int);
long long gjk_s2d(const double*, const long long*, int);
long long gjk_s3d(const double*, const long long*, int);
long long exp_f64(const double*, double*, int, int);    // math_fn (the C library's exp)
long long exp_f32(const float*, float*, int, int);
long long log_f64(const double*, double*, int, int);    // math_fn (the C library's log)
long long log_f32(const float*, float*, int, int);
long long sin_f64(const double*, double*, int, int);    // math_fn (the rest of the C library)
long long cos_f64(const double*, double*, int, int);
long long tan_f64(const double*, double*, int, int);
long long atan_f64(const double*, double*, int, int);
long long asin_f64(const double*, double*, int, int);
long long acos_f64(const double*, double*, int, int);
long long atan2_f64(const double*, double*, int, int);
long long sinh_f64(const double*, double*, int, int);
long long cosh_f64(const double*, double*, int, int);
long long tanh_f64(const double*, double*, int, int);
long long expm1_f64(const double*, double*, int, int);
long long log1p_f64(const double*, double*, int, int);
long long erf_f64(const double*, double*, int, int);
long long erfc_f64(const double*, double*, int, int);
long long sin_f32(const float*, float*, int, int);
long long cos_f32(const float*, float*, int, int);
long long tan_f32(const float*, float*, int, int);
long long atan_f32(const float*, float*, int, int);
long long asin_f32(const float*, float*, int, int);
long long acos_f32(const float*, float*, int, int);
long long atan2_f32(const float*, float*, int, int);
long long sinh_f32(const float*, float*, int, int);
long long cosh_f32(const float*, float*, int, int);
long long tanh_f32(const float*, float*, int, int);
long long expm1_f32(const float*, float*, int, int);
long long log1p_f32(const float*, float*, int, int);
long long erf_f32(const float*, float*, int, int);
long long erfc_f32(const float*, float*, int, int);
long long log10_f32(const float*, float*, int, int);
long long fmod_f32(const float*, float*, int, int);
long long pow_f32(const float*, const float*, float*, int, int);
long long log10_f64(const double*, double*, int, int);
long long fmod_f64(const double*, double*, int, int);
long long pow_f64(const double*, const double*, double*, int, int);
long long mutual_even_odd(int, int);                    // call_shapes (mutual recursion)
long long many_leaves(int, int);                        // call_shapes (eight tiny helpers)
long long tree_sum_ptr(int*, int*, int*, int, int);     // call_shapes (non-tail recursion)
long long mul_high_pattern(unsigned int*, unsigned int*, int, int);  // int_idioms (mul high)
long long sdiv_const(int*, int, int);                   // int_idioms (divide by constant)
long long csv_split_count(unsigned char*, int, int);    // parse_scan (field count)
long long line_hash(unsigned char*, int, int);          // parse_scan (hash to newline)
long long utf8_validate_ascii(unsigned char*, int, int);  // parse_scan (ASCII fast path)
long long merge_pass(int*, int, int*, int, int*, int);  // sort_more (merge two runs)
long long counting_sort_u8(unsigned char*, int, unsigned char*, int*, int);  // sort_more
long long volatile_acc(int*, int*, int, int);           // negative_controls (memory accumulator)
long long ordered_fp_sum(double*, int, int);            // negative_controls (strict FP order)
long long opaque_div(int*, int*, int, int);             // negative_controls (runtime divisor)
int fib_rec(int);
int fib_iter(int);
int tre_sum(int, int);
int tre_gcd(int, int);
unsigned long long tre_fact(int);
unsigned long long tre_horner(int);
void tre_walk(int*, int, int);
double tre_fp(int);
int tre_sub(int);
int tre_escape(int, int*);
void _block(unsigned int*, const unsigned char*);    // sha1
void naive(double*, double*, double*, int);
void interchange(double*, double*, double*, int);
void inter_unroll4(double*, double*, double*, int);
void tiled(double*, double*, double*, int, int);
void tiled64(double*, double*, double*, long long, long long);
void tiled_unroll4(double*, double*, double*, int, int);
void qsort_int(int*, int);
void hmap_insert_n(int*, int*, unsigned char*, int, int);
long long hmap_lookup_sum(int*, int*, unsigned char*, int, int);
void hmap_u_insert_n(int*, int*, unsigned char*, int, int);
long long hmap_u_lookup_sum(int*, int*, unsigned char*, int, int);
long long s_find_all_misses(char*, int, char*, int, int);
long long s_find_repeat_invariant(char*, int, char*, int, int);

static volatile long long g_sink;   // defeat dead-store elimination of results

// ---- timing: rdtsc cycles, calibrated to us via the invariant TSC ----------
static double g_tsc_hz = 0.0;
// Seconds on the OS's monotonic clock, for calibrating the TSC against.
static double monotonic_seconds() {
#if defined(_WIN32)
    LARGE_INTEGER qf, q;
    QueryPerformanceFrequency(&qf);
    QueryPerformanceCounter(&q);
    return double(q.QuadPart) / double(qf.QuadPart);
#else
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
#endif
}
static void calibrate_tsc() {
    const double s0 = monotonic_seconds();
    unsigned long long c0 = __rdtsc();
    double s1 = s0;
    do { s1 = monotonic_seconds(); } while (s1 - s0 < 0.05);   // ~50ms
    unsigned long long c1 = __rdtsc();
    g_tsc_hz = double(c1 - c0) / (s1 - s0);
}
static inline unsigned long long rdtsc_lfence() {
    _mm_lfence(); unsigned long long t = __rdtsc(); _mm_lfence(); return t;
}
static double cycles_to_us(unsigned long long c) { return double(c) * 1e6 / g_tsc_hz; }

static const int REPS = 5;

// Untimed calls before the timed ones, for at least this long (and at least one call):
// bench/kernel_macro.phorm's bench_warmup_us(). The core can start a kernel below its
// clock and ramp up mid-measurement -- a register-only add chain timed beside
// abs_diff_sum slowed in exactly the calls the kernel did -- and over 24 processes the
// kernel settled after 68..1460 us of running (23 of them within 600). Five ~12 us calls
// ended inside that in ~40% of processes. 3 ms is twice the worst seen.
static const double WARMUP_US = 3000.0;

// The fastest of REPS timed calls of `run`, each after `prep` (outside the timer), once
// the warm-up has run the same pair untimed.
template <class Prep, class Run>
static unsigned long long best_of_reps(Prep&& prep, Run&& run) {
    const unsigned long long w0 = rdtsc_lfence();
    do { prep(); run(); } while (cycles_to_us(rdtsc_lfence() - w0) < WARMUP_US);
    unsigned long long best = ~0ull;
    for (int r = 0; r < REPS; ++r) {
        prep();
        unsigned long long t0 = rdtsc_lfence();
        run();
        unsigned long long t1 = rdtsc_lfence();
        if (t1 - t0 < best) best = t1 - t0;
    }
    return best;
}
static void no_prep() {}

// Kernel selection. `want` is exact-match, for one benchable variant; a group
// function that benches several variants is entered on `want_prefix` and then
// filters each variant with `want`. Without that second filter, asking for one
// matmul variant runs the whole group -- including `naive` at 512^3, which
// dominates the wall time of a sweep that does not care about it.
static int    g_argc = 0;
static char** g_argv = nullptr;

static bool want(const char* k) {
    if (g_argc < 2) return true;
    for (int i = 1; i < g_argc; ++i) if (strcmp(g_argv[i], k) == 0) return true;
    return false;
}

static bool want_prefix(const char* p) {
    if (g_argc < 2) return true;
    size_t n = strlen(p);
    for (int i = 1; i < g_argc; ++i) if (strncmp(g_argv[i], p, n) == 0) return true;
    return false;
}

static void report(const char* tag, unsigned long long best_cycles, long long checksum) {
    printf("BENCHRESULT %s %.3f us\n", tag, cycles_to_us(best_cycles));
    printf("CHECKSUM %s %lld\n", tag, checksum);
}

// ---- matmul: n=512, Bsize=32; A/B/C init + zero-C prep + sum checksum -------
static void run_matmul() {
    // Bsize is sweepable so the tile-BOUNDARY share of dynamic instructions can
    // be varied without touching a line of kernel code: the inner body runs
    // Bsize/8 times per (i,k) pair, so doubling Bsize halves the per-boundary
    // overhead. Both harnesses read the same variable to stay in lockstep.
    // NOT a PHORM_-prefixed name: that prefix belongs to the registered Flag
    // system, and a raw getenv of one comes back null.
    const int n = 512;
    const char* bsEnv = getenv("BENCH_BSIZE");
    const int Bsize = bsEnv ? atoi(bsEnv) : 32;
    size_t cnt = size_t(n) * n;
    double* A = (double*)malloc(cnt * 8);
    double* B = (double*)malloc(cnt * 8);
    double* C = (double*)malloc(cnt * 8);
    for (size_t i = 0; i < cnt; ++i) {
        A[i] = double(i % 7) * 0.5 + 1.0;
        B[i] = double(i % 5) * 0.25 + 0.5;
        C[i] = 0.0;
    }
    struct V { const char* tag; void (*fn)(double*, double*, double*, int, int); };
    auto zero_c = [&]() { for (size_t i = 0; i < cnt; ++i) C[i] = 0.0; };
    auto checksum = [&]() -> long long { double s = 0; for (size_t i = 0; i < cnt; ++i) s += C[i]; return (long long)s; };
    auto bench_variant = [&](const char* tag, auto&& call) {
        if (!want(tag)) return;
        const unsigned long long best = best_of_reps(zero_c, call);
        long long ck = checksum(); g_sink = ck;
        report(tag, best, ck);
    };
    bench_variant("matmul_naive",         [&]{ naive(A, B, C, n); });
    bench_variant("matmul_interchange",   [&]{ interchange(A, B, C, n); });
    bench_variant("matmul_inter_unroll4", [&]{ inter_unroll4(A, B, C, n); });
    bench_variant("matmul_tiled",         [&]{ tiled(A, B, C, n, Bsize); });
    bench_variant("matmul_tiled64",       [&]{ tiled64(A, B, C, n, Bsize); });
    bench_variant("matmul_tiled_unroll4", [&]{ tiled_unroll4(A, B, C, n, Bsize); });
    free(A); free(B); free(C);
}

// ---- sha1: 1 MiB through _block; re-init IV before each rep -----------------
static void run_sha1() {
    const size_t N = 1048576;
    unsigned char* buf = (unsigned char*)malloc(N);
    memset(buf, 0xAA, N);
    unsigned int h[5];
    const unsigned long long best = best_of_reps(
        [&] { h[0] = 0x67452301u; h[1] = 0xEFCDAB89u; h[2] = 0x98BADCFEu;
              h[3] = 0x10325476u; h[4] = 0xC3D2E1F0u; },
        [&] { for (size_t off = 0; off < N; off += 64) _block(h, buf + off); });
    long long ck = (long long)h[0]; g_sink = ck;
    report("sha1", best, ck);
    free(buf);
}

// ---- scalar iters kernels (no prep): mix / bench / rot8 / fib ---------------
template <class F>
static void bench_scalar(const char* tag, F&& run) {
    long long ck = 0;
    const unsigned long long best = best_of_reps(no_prep, [&] { ck = run(); });
    g_sink = ck;
    report(tag, best, ck);
}

// ---- in-place kernels: restore the input before each rep, time only `run`, -
// then read the result -- the Phorm harness's per-rep prep, outside the timer.
template <class Restore, class Run, class Checksum>
static void bench_restored(const char* tag, Restore&& restore, Run&& run, Checksum&& checksum) {
    // The result read once, after the last timed call: each call restored its input first,
    // so it is every call's.
    const unsigned long long best = best_of_reps(restore, run);
    const long long ck = checksum();
    g_sink = ck;
    report(tag, best, ck);
}

// ---- sort: 200k ints, xorshift seed, restored before each rep --------------
static void run_sort() {
    const int n = 200000;
    int* a    = (int*)malloc(size_t(n) * 4);
    int* seed = (int*)malloc(size_t(n) * 4);
    int x = 1234567;
    for (int i = 0; i < n; ++i) {
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        seed[i] = x;
    }
    bench_restored("qsort_int",
        [&]{ for (int i = 0; i < n; ++i) a[i] = seed[i]; },
        [&]{ qsort_int(a, n); },
        [&]{ long long ck = 0; for (int i = 0; i < n; ++i) ck += (long long)a[i]; return ck; });
    free(a); free(seed);
}

// ---- hmap: insert 64k then lookup 64k, 50% load ----------------------------
static void run_hmap() {
    const int n = 65536, cap = 131072;
    int* keys = (int*)malloc(size_t(cap) * 4);
    int* vals = (int*)malloc(size_t(cap) * 4);
    unsigned char* used = (unsigned char*)malloc(size_t(cap));
    long long ck = 0;
    const unsigned long long best = best_of_reps(
        [&] { memset(used, 0, size_t(cap)); },
        [&] { hmap_insert_n(keys, vals, used, cap, n); ck = hmap_lookup_sum(keys, vals, used, cap, n); });
    g_sink = ck;
    report("hmap_mixed", best, ck);
    free(keys); free(vals); free(used);
}

// ---- hmap_u: the same, with an UNSIGNED hash and probe index ---------------
// The pair separates a language-semantics difference from codegen quality. On
// the SIGNED kernel gcc and clang delete the `if (h < 0)` guard by assuming
// `k*31` cannot signed-overflow -- UB Phorm does not have, and that `-fwrapv`
// takes back; MSVC never takes it at all. Here no UB is available to anyone, so
// every column is compiling the same thing.
static void run_hmap_u() {
    const int n = 65536, cap = 131072;
    int* keys = (int*)malloc(size_t(cap) * 4);
    int* vals = (int*)malloc(size_t(cap) * 4);
    unsigned char* used = (unsigned char*)malloc(size_t(cap));
    long long ck = 0;
    const unsigned long long best = best_of_reps(
        [&] { memset(used, 0, size_t(cap)); },
        [&] { hmap_u_insert_n(keys, vals, used, cap, n); ck = hmap_u_lookup_sum(keys, vals, used, cap, n); });
    g_sink = ck;
    report("hmap_u_mixed", best, ck);
    free(keys); free(vals); free(used);
}

// ---- strfind: 64 KB haystack, 8-byte needle mismatching on its last char.
//
// Two kernels over the SAME search code, differing only in data. Mirrors
// bench/harness.phorm's strfind / strfind_deep -- keep the two sides in step.
//
//   shallow  haystack cycles ABCDEFG, needle "ABCDEFGZ". The needle starts
//            with 'A', so only 1 position in 7 gets past j=0 (that one matches
//            7 characters and fails at j=7); the other 6 fail on the FIRST
//            character. Average inner-loop trip = (6*1 + 1*8)/7 = 2.
//   deep     haystack all 'A', needle "AAAAAAAZ". EVERY position matches 7
//            characters before failing -- average trip 8.
//
// A pair rather than one blended kernel: a codegen change that trades setup
// cost against inner-loop cost scores opposite signs on the two, and only the
// pair makes that visible. The deep scan is ~4x the wall time at equal
// iteration counts, so its iters is 1/4 to keep the two rows comparably cheap
// (and so a blend would have been a silent 4:1 deep benchmark).
static void bench_strfind(const char* name, bool deep, int iters,
                          long long (*search)(char*, int, char*, int, int)) {
    const int hlen = 65536, nlen = 8;
    char* h = (char*)malloc(size_t(hlen));
    char* n = (char*)malloc(size_t(nlen));
    for (int i = 0; i < hlen; ++i)     h[i] = deep ? 'A' : char('A' + (i % 7));
    for (int i = 0; i < nlen - 1; ++i) n[i] = deep ? 'A' : char('A' + i);
    n[nlen - 1] = 'Z';
    long long ck = 0;
    const unsigned long long best = best_of_reps(no_prep, [&] { ck = search(h, hlen, n, nlen, iters); });
    g_sink = ck;
    report(name, best, ck);
    free(h); free(n);
}
static void run_strfind()      { bench_strfind("strfind",      false, 500, s_find_all_misses); }
static void run_strfind_deep() { bench_strfind("strfind_deep", true,  125, s_find_all_misses); }
// The shallow search with INVARIANT arguments: measures hoisting a pure call.
static void run_strfind_invariant() {
    bench_strfind("strfind_invariant", false, 500, s_find_repeat_invariant);
}

// ---- array1d / loop_algebra / indirect_mem setups.
//
// EVERY LINE HERE MIRRORS bench/harness.phorm's arr1_setup / loopalg_setup /
// indir_setup. The harness compares checksums by exact equality, so the two
// sides must build byte-identical inputs; a divergence shows up as a checksum
// mismatch that reads like a codegen bug and is not one. If you resize one
// side, resize the other in the same commit.
static const int ARR1_N = 2048, ARR1_ITERS = 40;
// Small integers held as doubles: every product and partial sum is then exact,
// so an FMA-contracting engine and a non-contracting one agree bit for bit. See
// the .phorm module header.
// saxpy writes y in place, so it is restored before every rep (bench_restored, outside the
// timer), as the Phorm harness's arr1_restore_y prep does: otherwise the result depends on
// how many reps ran, which differs by engine and by run.
static void restore_arr1_y(double* y) {
    for (int i = 0; i < ARR1_N; ++i) y[i] = double((i % 5) + 1);
}
static void init_arr1(int* dst, int* src, double* x, double* y) {
    for (int i = 0; i < ARR1_N; ++i) {
        src[i] = (i % 7) + 1;
        dst[i] = 0;
        x[i] = double((i % 13) + 1);
    }
    restore_arr1_y(y);
}
static void run_array1d() {
    int* dst = (int*)malloc(size_t(ARR1_N) * sizeof(int));
    int* src = (int*)malloc(size_t(ARR1_N) * sizeof(int));
    double* x = (double*)malloc(size_t(ARR1_N) * sizeof(double));
    double* y = (double*)malloc(size_t(ARR1_N) * sizeof(double));
    // RE-INITIALIZED BEFORE EACH KERNEL, because saxpy writes y in place and dot
    // then reads it. bench/harness.phorm runs a fresh `arr1_setup` per @kernel,
    // so sharing one filled buffer across the three here would silently hand dot
    // a different input than Phorm's dot got -- and all three C++ engines
    // agreeing with each other and disagreeing with Phorm is the signature of
    // a harness difference rather than a codegen one.
    if (want("prefix_sum")) { init_arr1(dst, src, x, y); bench_scalar("prefix_sum", [&]{ return prefix_sum(dst, src, ARR1_N, ARR1_ITERS); }); }
    if (want("saxpy"))      { init_arr1(dst, src, x, y); long long acc = 0;
                              bench_restored("saxpy", [&]{ restore_arr1_y(y); }, [&]{ acc = saxpy(y, x, 2.0, ARR1_N, ARR1_ITERS); },
                                             [&]{ return acc; }); }
    if (want("dot"))        { init_arr1(dst, src, x, y); bench_scalar("dot",        [&]{ return dot(x, y, ARR1_N, ARR1_ITERS); }); }
    free(dst); free(src); free(x); free(y);
}

static void run_loop_algebra() {
    const int deg = 15, n = 256, reps = 64, iters = 200;
    int* coeff = (int*)malloc(size_t(deg + 1) * sizeof(int));
    for (int i = 0; i < deg + 1; ++i) coeff[i] = (i % 9) + 1;
    if (want("triangular_nest")) bench_scalar("triangular_nest", [&]{ return triangular_nest(n, iters); });
    if (want("poly_eval_iter"))  bench_scalar("poly_eval_iter",  [&]{ return poly_eval_iter(coeff, deg, 3, iters * 40); });
    if (want("iter_sum_n"))      bench_scalar("iter_sum_n",      [&]{ return iter_sum_n(n, iters * 40); });
    if (want("iter_gcd"))        bench_scalar("iter_gcd",        [&]{ return iter_gcd(reps, iters); });
    free(coeff);
}

static const int INDIR_N = 4096, INDIR_ITERS = 20;
// scatter_add writes `a` in place: restored before every rep, as saxpy's y is.
static void restore_indir_a(int* a) {
    for (int i = 0; i < INDIR_N; ++i) a[i] = i % 11;
}
static void init_indir(int* a, int* idx, int* data, int* bins) {
    int xs = 123459876;
    for (int i = 0; i < INDIR_N; ++i) {
        xs ^= (xs << 13);
        xs ^= (xs >> 17);
        xs ^= (xs << 5);
        // Mask rather than negate: -x is undefined for INT_MIN and would hand
        // back a negative index.
        int v = xs & 2147483647;
        idx[i] = v % INDIR_N;
        data[i] = v % 251;
    }
    restore_indir_a(a);
    for (int b = 0; b < 256; ++b) bins[b] = 0;
}
static void run_indirect_mem() {
    int* a    = (int*)malloc(size_t(INDIR_N) * sizeof(int));
    int* idx  = (int*)malloc(size_t(INDIR_N) * sizeof(int));
    int* data = (int*)malloc(size_t(INDIR_N) * sizeof(int));
    int* bins = (int*)malloc(size_t(256) * sizeof(int));
    // Re-initialized per kernel for the same reason as array1d above:
    // scatter_add writes `a` in place and gather_sum reads it. Parity must not
    // depend on gather running first.
    if (want("gather_sum"))   { init_indir(a, idx, data, bins); bench_scalar("gather_sum",   [&]{ return gather_sum(a, idx, INDIR_N, INDIR_ITERS); }); }
    if (want("scatter_add"))  { init_indir(a, idx, data, bins); long long acc = 0;
                                bench_restored("scatter_add", [&]{ restore_indir_a(a); }, [&]{ acc = scatter_add(a, idx, INDIR_N, INDIR_ITERS); },
                                               [&]{ return acc; }); }
    if (want("histogram_u8")) { init_indir(a, idx, data, bins); bench_scalar("histogram_u8", [&]{ return histogram_u8(bins, data, INDIR_N, INDIR_ITERS); }); }
    free(a); free(idx); free(data); free(bins);
}

// --- byte_scan: loops that LEAVE early ---------------------------------------
//
// SCAN_THR and SCAN_NEEDLE put the match in the last 32 bytes so the scan is
// nearly the whole buffer; without that these time loop setup. `a[i] = i` makes
// the threshold hit land at a known index, and the per-iteration `t % 8` walk
// keeps the answer changing so the call cannot be hoisted out of the timer.
static const int SCAN_N = 4096, SCAN_ITERS = 20;
static const int SCAN_THR = SCAN_N - 16;      // first a[i] > thr is at thr + 1
static const int SCAN_NEEDLE = 2;             // planted at SCAN_N - 1 - k
static void init_scan(int* a, unsigned char* b) {
    for (int i = 0; i < SCAN_N; ++i) {
        a[i] = i;
        b[i] = 1;                             // filler, never 0 and never a needle
    }
    // Eight distinct needles just below the terminator, so `SCAN_NEEDLE + t % 8`
    // finds a different late index every outer iteration. They sit BEFORE the
    // NUL and are all non-zero, so strlen_scalar walks straight past them.
    for (int k = 0; k < 8; ++k) b[SCAN_N - 2 - k] = (unsigned char)(SCAN_NEEDLE + k);
    b[SCAN_N - 1] = 0;                        // the only NUL, for strlen_scalar
}
// The short rows' inputs: strings of 0 to 15 bytes end to end behind one of 12, and 12-byte
// records with one needle each.
static const int SHORT_N = 4096, SHORT_M = 12, SHORT_ITERS = 200;
static void init_short_scan(unsigned char* text, unsigned char* recs) {
    for (int i = 0; i < SHORT_N; ++i) {
        text[i] = 1;
        recs[i] = 1;                          // filler, never a needle
    }
    text[12] = 0;
    int pos = 13;
    for (int k = 0;; ++k) {
        const int len = (k * 7 + 3) % 16;
        if (pos + len >= SHORT_N) break;
        text[pos + len] = 0;
        pos += len + 1;
    }
    text[SHORT_N - 1] = 0;
    for (int q = 0; (q + 1) * SHORT_M <= SHORT_N; ++q)
        recs[q * SHORT_M + q % SHORT_M] = (unsigned char)(SCAN_NEEDLE + q % 8);
}
// --- mem_shapes: chase / window / AoS vs SoA ---------------------------------
//
// Sizes and the link order MUST match bench/harness.phorm's mem_setup or the
// two sides time different amounts of work and the checksums diverge. The
// stride is coprime with MEM_LN so the chain visits every node exactly once.
static const int MEM_N = 4096, MEM_LN = 1024, MEM_ITERS = 10, MEM_LITERS = 40;
static void init_mem(Node* nodes, int* src, int* dst, Vec3* p, Vec3* q,
                     int* px, int* py, int* pz, int* qx, int* qy, int* qz) {
    for (int i = 0; i < MEM_N; ++i) {
        int v = i;
        src[i] = v % 17;
        dst[i] = 0;
        p[i].x = v % 7;  p[i].y = v % 5;  p[i].z = v % 3;
        q[i].x = v % 11; q[i].y = v % 13; q[i].z = v % 2;
        px[i] = v % 7;   py[i] = v % 5;   pz[i] = v % 3;
        qx[i] = v % 11;  qy[i] = v % 13;  qz[i] = v % 2;
    }
    for (int i = 0; i < MEM_LN; ++i) { nodes[i].val = i % 9; nodes[i].pad = 0; }
    int stride = 397, cur = 0;
    for (int k = 0; k < MEM_LN - 1; ++k) {
        int nxt = (cur + stride) % MEM_LN;
        nodes[cur].next = &nodes[nxt];
        cur = nxt;
    }
    nodes[cur].next = nullptr;
}
static void run_mem_shapes() {
    Node* nodes = (Node*)malloc(size_t(MEM_LN) * sizeof(Node));
    int* src = (int*)malloc(size_t(MEM_N) * sizeof(int));
    int* dst = (int*)malloc(size_t(MEM_N) * sizeof(int));
    Vec3* p = (Vec3*)malloc(size_t(MEM_N) * sizeof(Vec3));
    Vec3* q = (Vec3*)malloc(size_t(MEM_N) * sizeof(Vec3));
    int* px = (int*)malloc(size_t(MEM_N) * sizeof(int));
    int* py = (int*)malloc(size_t(MEM_N) * sizeof(int));
    int* pz = (int*)malloc(size_t(MEM_N) * sizeof(int));
    int* qx = (int*)malloc(size_t(MEM_N) * sizeof(int));
    int* qy = (int*)malloc(size_t(MEM_N) * sizeof(int));
    int* qz = (int*)malloc(size_t(MEM_N) * sizeof(int));
    // Re-initialized per kernel, as array1d and indirect_mem are: stencil_1d
    // writes dst, so a later kernel reading it would depend on run order.
    #define MEM_INIT() init_mem(nodes, src, dst, p, q, px, py, pz, qx, qy, qz)
    if (want("list_sum"))   { MEM_INIT(); bench_scalar("list_sum",   [&]{ return list_sum(&nodes[0], MEM_LITERS); }); }
    if (want("stencil_1d")) { MEM_INIT(); bench_scalar("stencil_1d", [&]{ return stencil_1d(dst, src, MEM_N, MEM_ITERS); }); }
    if (want("aos_dot"))    { MEM_INIT(); bench_scalar("aos_dot",    [&]{ return aos_dot(p, q, MEM_N, MEM_ITERS); }); }
    if (want("soa_dot"))    { MEM_INIT(); bench_scalar("soa_dot",    [&]{ return soa_dot(px, py, pz, qx, qy, qz, MEM_N, MEM_ITERS); }); }
    #undef MEM_INIT
    free(nodes); free(src); free(dst); free(p); free(q);
    free(px); free(py); free(pz); free(qx); free(qy); free(qz);
}

// --- branch_shapes: diamond / FSM / dispatch ---------------------------------
//
// Sizes, the xorshift seed and the ORDER the three buffers are filled in must
// match bench/harness.phorm's branch_setup exactly -- the stream is consumed
// keys, input, prog, so filling them in a different order gives a different
// program and a different checksum. Every kernel reads its data once per call
// (see branch_setup for why the data must not repeat).
static const int BR_N = 1024, BR_NK = 65536, BR_PN = 786432, BR_IN = 262144, BR_ITERS = 1;
static void init_branch(int* a, int* keys, unsigned char* input, unsigned char* prog) {
    for (int i = 0; i < BR_N; ++i) a[i] = i * 2;
    int x = 987654321;
    for (int k = 0; k < BR_NK; ++k) {
        x ^= (x << 13); x ^= (x >> 17); x ^= (x << 5);
        int v = x & 2147483647;
        keys[k] = v % (BR_N * 2);
    }
    for (int i = 0; i < BR_IN; ++i) {
        x ^= (x << 13); x ^= (x >> 17); x ^= (x << 5);
        input[i] = (unsigned char)((x & 2147483647) % 256);
    }
    for (int i = 0; i < BR_PN; ++i) {
        x ^= (x << 13); x ^= (x >> 17); x ^= (x << 5);
        prog[i] = (unsigned char)((x & 2147483647) % 256);
    }
}
static void run_branch_shapes() {
    int* a = (int*)malloc(size_t(BR_N) * sizeof(int));
    int* keys = (int*)malloc(size_t(BR_NK) * sizeof(int));
    unsigned char* input = (unsigned char*)malloc(size_t(BR_IN));
    unsigned char* prog = (unsigned char*)malloc(size_t(BR_PN));
    if (want("binary_search"))   { init_branch(a, keys, input, prog); bench_scalar("binary_search",   [&]{ return binary_search(a, BR_N, keys, BR_NK, BR_ITERS); }); }
    if (want("state_machine"))   { init_branch(a, keys, input, prog); bench_scalar("state_machine",   [&]{ return state_machine(input, BR_IN, BR_ITERS); }); }
    if (want("interp_dispatch")) { init_branch(a, keys, input, prog); bench_scalar("interp_dispatch", [&]{ return interp_dispatch(prog, BR_PN, BR_ITERS); }); }
    if (want("switch_const"))    { init_branch(a, keys, input, prog); bench_scalar("switch_const",    [&]{ return switch_const(prog, BR_PN, BR_ITERS); }); }
    if (want("switch_work"))     { init_branch(a, keys, input, prog); bench_scalar("switch_work",     [&]{ return switch_work(prog, BR_PN, BR_ITERS); }); }
    free(a); free(keys); free(input); free(prog);
}

static void run_byte_scan() {
    int* a = (int*)malloc(size_t(SCAN_N) * sizeof(int));
    unsigned char* b = (unsigned char*)malloc(size_t(SCAN_N));
    if (want("early_exit_scan")) { init_scan(a, b); bench_scalar("early_exit_scan", [&]{ return early_exit_scan(a, SCAN_N, SCAN_THR, SCAN_ITERS); }); }
    if (want("memchr_scalar"))   { init_scan(a, b); bench_scalar("memchr_scalar",   [&]{ return memchr_scalar(b, SCAN_N, SCAN_NEEDLE, SCAN_ITERS); }); }
    if (want("strlen_scalar"))   { init_scan(a, b); bench_scalar("strlen_scalar",   [&]{ return strlen_scalar(b, SCAN_ITERS); }); }
    free(a); free(b);
    // The short rows: sizes and layout MUST match bench/harness.phorm's short_scan_setup.
    unsigned char* text = (unsigned char*)malloc(size_t(SHORT_N));
    unsigned char* recs = (unsigned char*)malloc(size_t(SHORT_N));
    if (want("strlen_short"))    { init_short_scan(text, recs); bench_scalar("strlen_short",    [&]{ return strlen_short(text, SHORT_N, SHORT_ITERS); }); }
    if (want("memchr_short"))    { init_short_scan(text, recs); bench_scalar("memchr_short",    [&]{ return memchr_short(recs, SHORT_N, SHORT_M, SCAN_NEEDLE, SHORT_ITERS); }); }
    if (want("slen_call_short")) { init_short_scan(text, recs); bench_scalar("slen_call_short", [&]{ return slen_call_short(text, SHORT_N, SHORT_ITERS); }); }
    free(text); free(recs);
}

// One xorshift32 step returning the state's low 31 bits -- bench/harness.phorm's
// xs_next. Every setup below draws from it in the SAME ORDER as its Phorm
// counterpart; a different order is a different input and a different checksum.
static int xs_next(int* x) {
    *x ^= (*x << 13);
    *x ^= (*x >> 17);
    *x ^= (*x << 5);
    return *x & 2147483647;
}

// --- bytes_peep: bswap / pack / unpack written as shifts and masks -----------
static const int PEEP_N = 4096, PEEP_ITERS = 20;
static void run_bytes_peep() {
    unsigned int* words = (unsigned int*)malloc(size_t(PEEP_N) * 4);
    unsigned int* wout  = (unsigned int*)malloc(size_t(PEEP_N) * 4);
    unsigned char* bytes = (unsigned char*)malloc(size_t(PEEP_N) * 4);
    unsigned char* bout  = (unsigned char*)malloc(size_t(PEEP_N) * 4);
    int x = 246813579;
    for (int i = 0; i < PEEP_N; ++i) words[i] = (unsigned int)xs_next(&x);
    for (int i = 0; i < PEEP_N * 4; ++i) bytes[i] = (unsigned char)(xs_next(&x) % 256);
    if (want("bswap_buffer")) bench_scalar("bswap_buffer", [&]{ return bswap_buffer(wout, words, PEEP_N, PEEP_ITERS); });
    if (want("pack_bytes"))   bench_scalar("pack_bytes",   [&]{ return pack_bytes(wout, bytes, PEEP_N, PEEP_ITERS); });
    if (want("unpack_bytes")) bench_scalar("unpack_bytes", [&]{ return unpack_bytes(bout, words, PEEP_N, PEEP_ITERS); });
    free(words); free(wout); free(bytes); free(bout);
}

// --- parse_lite: decimal numbers and whitespace ------------------------------
//
// Digits about 60% of the time, otherwise one of four whitespace bytes; a run is
// cut at six digits so no number overflows an int (undefined here, defined wrap
// on the Phorm side -- the two must not be asked to differ). One 256 KiB pass: see
// parse_setup for why the input must not repeat.
static const int PARSE_LEN = 262144, PARSE_ITERS = 1;
static void run_parse_lite() {
    unsigned char* text = (unsigned char*)malloc(size_t(PARSE_LEN));
    int x = 135792468;
    int run = 0;
    for (int i = 0; i < PARSE_LEN; ++i) {
        int r = xs_next(&x);
        if (r % 10 < 6 && run < 6) {
            text[i] = (unsigned char)(48 + (r / 16) % 10);
            ++run;
        } else {
            int w = (r / 16) % 4;
            text[i] = (unsigned char)(w == 0 ? 32 : w == 1 ? 9 : w == 2 ? 10 : 13);
            run = 0;
        }
    }
    if (want("atoi_loop")) bench_scalar("atoi_loop", [&]{ return atoi_loop(text, PARSE_LEN, PARSE_ITERS); });
    if (want("ws_skip"))   bench_scalar("ws_skip",   [&]{ return ws_skip(text, PARSE_LEN, PARSE_ITERS); });
    free(text);
}

// --- sort_adjacent: insertion sort over blocks, iterative heapsort -----------
//
// Restored before every rep; the checksum weights each position so an unsorted
// result changes it (a plain sum is order-blind). Each call sorts SADJ_SETS
// independent arrays (see sortadj_setup for why one re-sorted array is not enough).
static const int SADJ_N = 4096, SADJ_BLK = 32, SADJ_SETS = 64;
static void run_sort_adjacent() {
    const int total = SADJ_N * SADJ_SETS;
    int* a    = (int*)malloc(size_t(total) * 4);
    int* seed = (int*)malloc(size_t(total) * 4);
    int x = 192837465;
    for (int i = 0; i < total; ++i) seed[i] = xs_next(&x) % 100000;
    auto restore  = [&]{ for (int i = 0; i < total; ++i) a[i] = seed[i]; };
    auto checksum = [&]{ long long ck = 0; for (int i = 0; i < total; ++i) ck += (long long)a[i] * (long long)(i % 16 + 1); return ck; };
    if (want("insertion_sort")) bench_restored("insertion_sort", restore, [&]{ for (int k = 0; k < SADJ_SETS; ++k) insertion_sort(a + k * SADJ_N, SADJ_N, SADJ_BLK); }, checksum);
    if (want("heapsort_iter"))  bench_restored("heapsort_iter",  restore, [&]{ for (int k = 0; k < SADJ_SETS; ++k) heapsort_iter(a + k * SADJ_N, SADJ_N); }, checksum);
    free(a); free(seed);
}

// --- filter_compact / select_arith: data-dependent keeps and selects ---------
// One 256K-element pass per call (see sel_setup for why).
static const int SEL_N = 262144, SEL_ITERS = 1;
// src and dst share one block, dst 2048 bytes past src's end, as sel_setup places them
// (see there: left to malloc vs our allocator, dst - src mod 4096 differed, 0 vs 64).
static void run_select() {
    char* blk = (char*)malloc(size_t(SEL_N) * 8 + 2048);
    int* src = (int*)blk;
    int* dst = (int*)(blk + size_t(SEL_N) * 4 + 2048);
    unsigned char* ua = (unsigned char*)malloc(size_t(SEL_N));
    unsigned char* ub = (unsigned char*)malloc(size_t(SEL_N));
    int x = 314159265;
    for (int i = 0; i < SEL_N; ++i) src[i] = xs_next(&x) % 256;
    for (int i = 0; i < SEL_N; ++i) {
        ua[i] = (unsigned char)(xs_next(&x) % 256);
        ub[i] = (unsigned char)(xs_next(&x) % 256);
    }
    if (want("filter_compact")) bench_scalar("filter_compact", [&]{ return filter_compact(dst, src, SEL_N, SEL_ITERS); });
    if (want("clamp_loop"))     bench_scalar("clamp_loop",     [&]{ return clamp_loop(dst, src, SEL_N, 64, 192, SEL_ITERS); });
    if (want("abs_diff_sum"))   bench_scalar("abs_diff_sum",   [&]{ return abs_diff_sum(ua, ub, SEL_N, SEL_ITERS); });
    if (want("count_if"))       bench_scalar("count_if",       [&]{ return count_if(src, SEL_N, SEL_ITERS); });
    if (want("count_lt_u8"))    bench_scalar("count_lt_u8",    [&]{ return count_lt_u8(ua, SEL_N, SEL_ITERS); });
    free(blk); free(ua); free(ub);
}

// --- polybench_lite: gesummv / atax at n = 64 --------------------------------
static const int POLY_N = 64, POLY_ITERS = 16;
static void run_polybench_lite() {
    double* A   = (double*)malloc(size_t(POLY_N) * POLY_N * 8);
    double* B   = (double*)malloc(size_t(POLY_N) * POLY_N * 8);
    double* x   = (double*)malloc(size_t(POLY_N) * 8);
    double* y   = (double*)malloc(size_t(POLY_N) * 8);
    double* tmp = (double*)malloc(size_t(POLY_N) * 8);
    for (int i = 0; i < POLY_N; ++i) {
        for (int j = 0; j < POLY_N; ++j) {
            A[i * POLY_N + j] = (double)((i * j + 1) % 7);
            B[i * POLY_N + j] = (double)((i + j) % 5);
        }
        x[i] = (double)(i % 3 + 1);
    }
    if (want("gesummv")) bench_scalar("gesummv", [&]{ return gesummv(A, B, x, y, tmp, POLY_N, POLY_ITERS); });
    if (want("atax"))    bench_scalar("atax",    [&]{ return atax(A, x, y, tmp, POLY_N, POLY_ITERS); });
    free(A); free(B); free(x); free(y); free(tmp);
}

// --- linalg_lite / vec_modes / matmul_arr ----------------------------------------
// Inputs are closed-form small integers, the same formulas as bench/harness.phorm's
// la_setup / vm_setup / ma_setup, so every FP result is exact and checksums agree.
static const long long LA_N = 67, LA_NB = 256;
static const int LA_ITERS = 8, LA_MM_ITERS = 16;
static void run_linalg_lite() {
    const long long n = LA_N, nn = LA_N * LA_N, nb = LA_NB;
    double* A  = (double*)malloc(size_t(nn) * 8);
    double* B  = (double*)malloc(size_t(nn) * 8);
    double* O  = (double*)malloc(size_t(nn) * 8);
    double* x  = (double*)malloc(size_t(n) * 8);
    double* y  = (double*)malloc(size_t(n) * 8);
    double* gy = (double*)malloc(size_t(n) * 8);   // gemv output; ger reads y as an input
    double* ma = (double*)malloc(size_t(nb) * 16 * 8);
    double* mb = (double*)malloc(size_t(nb) * 16 * 8);
    double* mc = (double*)malloc(size_t(nb) * 16 * 8);
    for (long long i = 0; i < n; ++i) {
        for (long long j = 0; j < n; ++j) { A[i * n + j] = (double)((i * j + 1) % 7); }
        x[i] = (double)(i % 3 + 1);
        y[i] = (double)(i % 4 + 1);
    }
    for (long long q = 0; q < nb * 16; ++q) {
        ma[q] = (double)((q * 7 + 1) % 5);
        mb[q] = (double)((q * 3 + 2) % 4);
    }
    if (want("gemv_row"))  bench_scalar("gemv_row",  [&]{ return gemv_row(A, x, gy, n, LA_ITERS); });
    if (want("gemv_col"))  bench_scalar("gemv_col",  [&]{ return gemv_col(A, x, gy, n, LA_ITERS); });
    if (want("ger"))       bench_scalar("ger",       [&]{ return ger(A, x, y, O, n, LA_ITERS); });
    if (want("transpose")) bench_scalar("transpose", [&]{ return transpose(A, B, n, LA_ITERS); });
    if (want("conv1d"))    bench_scalar("conv1d",    [&]{ return conv1d(A, O, nn, LA_ITERS); });
    if (want("mm4x4"))     bench_scalar("mm4x4",     [&]{ return mm4x4(ma, mb, mc, nb, LA_MM_ITERS); });
    free(A); free(B); free(O); free(x); free(y); free(gy); free(ma); free(mb); free(mc);
}

static const long long VM_N = 2051;
static const int VM_ITERS = 32;
static const long long VM_FMAX_N = 65536;
static const int VM_FMAX_ITERS = 4;
static void run_vec_modes() {
    const long long n = VM_N;
    float* xf = (float*)malloc(size_t(n) * 4);
    float* bf = (float*)malloc(size_t(n) * 4);
    float* yf = (float*)malloc(size_t(n) * 4);
    int* ia = (int*)malloc(size_t(n) * 4);
    long long* la = (long long*)malloc(size_t(n) * 8);
    double* xd = (double*)malloc(size_t(n) * 8);
    double* yd = (double*)malloc(size_t(n) * 8);
    double* ca = (double*)malloc(size_t(n) * 16);
    double* cb = (double*)malloc(size_t(n) * 16);
    double* co = (double*)malloc(size_t(n) * 16);
    for (long long i = 0; i < n; ++i) {
        xf[i] = (float)(i % 9);
        bf[i] = (float)(i % 5);
        ia[i] = (int)((i * 37) % 1000 - 500);
        la[i] = (i * 37) % 1000 - 500;
        xd[i] = (double)((i * 13) % 101);
    }
    // fmax's input: upward drift under xorshift noise, long enough that the predictor
    // cannot memorize it (see harness.phorm's vm_setup).
    const long long fn = VM_FMAX_N;
    double* fd = (double*)malloc(size_t(fn) * 8);
    int fx = 577215664;
    for (long long i = 0; i < fn; ++i) fd[i] = (double)(i + (long long)(xs_next(&fx) % 4));
    for (long long r = 0; r < 2 * n; ++r) {
        ca[r] = (double)(r % 7);
        cb[r] = (double)(r % 5);
    }
    if (want("saxpy_f32"))   bench_scalar("saxpy_f32",   [&]{ return saxpy_f32(xf, bf, yf, n, VM_ITERS); });
    if (want("isum_i32"))    bench_scalar("isum_i32",    [&]{ return isum_i32(ia, n, VM_ITERS); });
    if (want("isum_i64"))    bench_scalar("isum_i64",    [&]{ return isum_i64(la, n, VM_ITERS); });
    if (want("fmax_f64"))    bench_scalar("fmax_f64",    [&]{ return fmax_f64(fd, fn, VM_FMAX_ITERS); });
    if (want("cvt_i32_f64")) bench_scalar("cvt_i32_f64", [&]{ return cvt_i32_f64(ia, yd, n, VM_ITERS); });
    if (want("select_f64"))  bench_scalar("select_f64",  [&]{ return select_f64(xd, yd, n, VM_ITERS); });
    if (want("cmul_aos"))    bench_scalar("cmul_aos",    [&]{ return cmul_aos(ca, cb, co, n, VM_ITERS); });
    free(xf); free(bf); free(yf); free(ia); free(la); free(xd); free(yd); free(fd); free(ca); free(cb); free(co);
}

static const size_t MA_N = 67;
static void run_matmul_arr() {
    if (!want("matmul_arr")) return;
    std::vector<double> A(MA_N * MA_N), B(MA_N * MA_N), C(MA_N * MA_N);
    for (size_t q = 0; q < MA_N * MA_N; ++q) {
        A[q] = (double)(q % 7);
        B[q] = (double)((q * 3) % 5);
    }
    bench_scalar("matmul_arr", [&]{ return matmul_arr(A, B, C, MA_N); });
}

// --- The setups below: every one draws from xs_next in the SAME ORDER as its Phorm twin in
// bench/harness.phorm (iv_setup, memloop_setup, ...), and the sizes match exactly.
static void run_iv_shapes() {
    const int n = 49152, gn = 1000, gi = 200, cn = 4096, ci = 48, si = 8;
    int* a = (int*)malloc(size_t(n) * 4);
    int x = 271828182;
    for (int i = 0; i < n; ++i) a[i] = xs_next(&x) % 1000;
    if (want("geom_series"))  bench_scalar("geom_series",  [&]{ return geom_series(gn, gi); });
    if (want("countdown_iv")) bench_scalar("countdown_iv", [&]{ return countdown_iv(a, cn, ci); });
    if (want("strided_sum"))  bench_scalar("strided_sum",  [&]{ return strided_sum(a, n, si); });
    free(a);
}

static void run_mem_loops() {
    const int n = 4096, iters = 64;
    char* blk = (char*)malloc(size_t(n) * 8 + 2048);
    int* src = (int*)blk;
    int* dst = (int*)(blk + size_t(n) * 4 + 2048);
    int x = 161803398;
    for (int i = 0; i < n; ++i) src[i] = xs_next(&x);
    if (want("memcpy_loop")) bench_scalar("memcpy_loop", [&]{ return memcpy_loop(dst, src, n, iters); });
    if (want("memset_loop")) bench_scalar("memset_loop", [&]{ return memset_loop(dst, n, iters); });
    free(blk);
}

static void run_spmv() {
    const int rows = 16384, iters = 1;
    int* rowptr = (int*)malloc(size_t(rows + 1) * 4);
    int x = 141421356;
    int nnz = 0;
    rowptr[0] = 0;
    for (int r = 0; r < rows; ++r) {
        nnz += xs_next(&x) % 15 + 1;
        rowptr[r + 1] = nnz;
    }
    int* col = (int*)malloc(size_t(nnz) * 4);
    int* val = (int*)malloc(size_t(nnz) * 4);
    for (int k = 0; k < nnz; ++k) {
        col[k] = xs_next(&x) % rows;
        val[k] = xs_next(&x) % 100 - 50;
    }
    int* xv = (int*)malloc(size_t(rows) * 4);
    int* y  = (int*)malloc(size_t(rows) * 4);
    for (int r = 0; r < rows; ++r) xv[r] = xs_next(&x) % 100;
    if (want("sparse_spmv")) bench_scalar("sparse_spmv", [&]{ return sparse_spmv(rowptr, col, val, xv, y, rows, iters); });
    free(rowptr); free(col); free(val); free(xv); free(y);
}

// band_solve: harness.phorm's band section, the same inputs bit for bit; restored before every
// rep, the checksum (each element rounded to 1/1024) read after.
static double band_value(int* x) { return double(xs_next(x) % 2048) / 1024.0 - 1.0; }
static long long band_fixed_sum(const double* v, long long n) {
    long long s = 0;
    for (long long i = 0; i < n; ++i) s += (long long)std::floor(v[i] * 1024.0 + 0.5);
    return s;
}
static void run_band() {
    // gtsv and ptsv: one tridiagonal system of a million.
    {
        const long long n = 1000000;
        double* dl0 = (double*)malloc(size_t(n) * 8); double* d0 = (double*)malloc(size_t(n) * 8);
        double* du0 = (double*)malloc(size_t(n) * 8); double* e0 = (double*)malloc(size_t(n) * 8);
        double* b0 = (double*)malloc(size_t(n) * 8);
        double* dl = (double*)malloc(size_t(n) * 8); double* d = (double*)malloc(size_t(n) * 8);
        double* du = (double*)malloc(size_t(n) * 8); double* e = (double*)malloc(size_t(n) * 8);
        double* b = (double*)malloc(size_t(n) * 8);
        int x = 271828183;
        for (long long i = 0; i < n; ++i) {
            dl0[i] = band_value(&x);
            du0[i] = band_value(&x);
            d0[i] = 4.0 + band_value(&x);
            e0[i] = 0.5 * band_value(&x);
            b0[i] = band_value(&x);
        }
        int status = 0;
        if (want("band_gtsv")) bench_restored("band_gtsv",
            [&]{ memcpy(dl, dl0, size_t(n) * 8); memcpy(d, d0, size_t(n) * 8); memcpy(du, du0, size_t(n) * 8);
                 memcpy(b, b0, size_t(n) * 8); },
            [&]{ status = gtsv_solve(dl, d, du, b, int(n)); },
            [&]{ return band_fixed_sum(b, n) + status; });
        if (want("band_ptsv")) bench_restored("band_ptsv",
            [&]{ memcpy(d, d0, size_t(n) * 8); memcpy(e, e0, size_t(n) * 8); memcpy(b, b0, size_t(n) * 8); },
            [&]{ status = ptsv_solve(d, e, b, int(n)); },
            [&]{ return band_fixed_sum(b, n) + status; });
        free(dl0); free(d0); free(du0); free(e0); free(b0); free(dl); free(d); free(du); free(e); free(b);
    }
    // gbtrf and gbsv: a band of 200000, kl = 2, ku = 3, factoring storage (ldd = n).
    {
        const long long n = 200000, kl = 2, ku = 3, rows = 2 * kl + ku + 1, kv = kl + ku;
        double* ab0 = (double*)calloc(size_t(rows * n), 8);
        double* ab = (double*)malloc(size_t(rows * n) * 8);
        long long* ipiv = (long long*)malloc(size_t(n) * 8);
        double* b0 = (double*)malloc(size_t(n) * 8);
        double* b = (double*)malloc(size_t(n) * 8);
        int x = 314159265;
        for (long long i = 0; i < n; ++i) {
            const long long lo = i - kl > 0 ? i - kl : 0;
            const long long hi = i + ku < n - 1 ? i + ku : n - 1;
            for (long long j = lo; j <= hi; ++j) ab0[(kv - (j - i)) * n + i] = (i == j ? 8.0 : 0.0) + band_value(&x);
            b0[i] = band_value(&x);
        }
        int status = 0;
        if (want("band_gbtrf")) bench_restored("band_gbtrf",
            [&]{ memcpy(ab, ab0, size_t(rows * n) * 8); memcpy(b, b0, size_t(n) * 8); },
            [&]{ status = gbtrf_factor(ab, ipiv, int(n), int(kl), int(ku)); },
            [&]{
                long long p = 0;
                for (long long i = 0; i < n; ++i) p += ipiv[i];
                return band_fixed_sum(ab + kv * n, n) + p + status;
            });
        if (want("band_gbsv")) bench_restored("band_gbsv",
            [&]{ memcpy(ab, ab0, size_t(rows * n) * 8); memcpy(b, b0, size_t(n) * 8); },
            [&]{ status = gbsv_solve(ab, ipiv, b, int(n), int(kl), int(ku)); },
            [&]{ return band_fixed_sum(b, n) + status; });
        free(ab0); free(ab); free(ipiv); free(b0); free(b);
    }
    // ptsv_batch: 256 interleaved SPD systems of 1024.
    {
        const long long n = 1024, m = 256, k = n * m;
        double* d0 = (double*)malloc(size_t(k) * 8); double* e0 = (double*)malloc(size_t(k) * 8);
        double* b0 = (double*)malloc(size_t(k) * 8);
        double* d = (double*)malloc(size_t(k) * 8); double* e = (double*)malloc(size_t(k) * 8);
        double* b = (double*)malloc(size_t(k) * 8);
        long long* info = (long long*)malloc(size_t(m) * 8);
        int x = 161803398;
        for (long long q = 0; q < k; ++q) {
            d0[q] = 4.0 + band_value(&x);
            e0[q] = 0.5 * band_value(&x);
            b0[q] = band_value(&x);
        }
        int status = 0;
        if (want("band_ptsv_batch")) bench_restored("band_ptsv_batch",
            [&]{ memcpy(d, d0, size_t(k) * 8); memcpy(e, e0, size_t(k) * 8); memcpy(b, b0, size_t(k) * 8); },
            [&]{ status = ptsv_batch_solve(d, e, b, info, int(n), int(m)); },
            [&]{ return band_fixed_sum(b, k) + status; });
        free(d0); free(e0); free(b0); free(d); free(e); free(b); free(info);
    }
}

// vec3_args: harness.phorm's vec3_args_setup, the same inputs bit for bit.
static void run_vec3_args() {
    const int n = 1024, nobj = 256, iters = 100;
    V3* p = (V3*)malloc(size_t(n) * sizeof(V3));
    Obj* objs = (Obj*)malloc(size_t(nobj) * sizeof(Obj));
    V3* dirs = (V3*)malloc(size_t(nobj) * sizeof(V3));
    int x = 314159265;
    for (int i = 0; i < n; ++i) {
        p[i].x = band_value(&x); p[i].y = band_value(&x); p[i].z = band_value(&x);
    }
    for (int i = 0; i < nobj; ++i) {
        for (int k = 0; k < 9; ++k) objs[i].mat.m[k] = band_value(&x);
        objs[i].pos.x = band_value(&x); objs[i].pos.y = band_value(&x); objs[i].pos.z = band_value(&x);
        for (int k = 0; k < 3; ++k) objs[i].size[k] = 1.0 + 0.5 * band_value(&x);
        dirs[i].x = band_value(&x); dirs[i].y = band_value(&x); dirs[i].z = band_value(&x);
    }
    if (want("vec3_forward")) bench_scalar("vec3_forward", [&]{ return vec3_forward(p, n, iters); });
    if (want("vec3_inline"))  bench_scalar("vec3_inline",  [&]{ return vec3_inline(p, n, iters); });
    if (want("vec3_support")) bench_scalar("vec3_support", [&]{ return vec3_support(objs, dirs, nobj, iters * 4); });
    free(p); free(objs); free(dirs);
}

// gjk_simplex: the 256 captured states live in the kernel file, the same bits on both sides.
static void run_gjk_simplex() {
    const int iters = 40;
    if (want("gjk_s1d")) bench_scalar("gjk_s1d", [&]{ return gjk_s1d(gjkStP, gjkStN, iters); });
    if (want("gjk_s2d")) bench_scalar("gjk_s2d", [&]{ return gjk_s2d(gjkStP, gjkStN, iters); });
    if (want("gjk_s3d")) bench_scalar("gjk_s3d", [&]{ return gjk_s3d(gjkStP, gjkStN, iters); });
}

// math_fn: harness.phorm's math_fn_setup, the same inputs bit for bit.
static void run_math_fn() {
    const int n = 4096, iters = 16;
    double* x  = (double*)malloc(size_t(n) * 8);
    double* y  = (double*)malloc(size_t(n) * 8);
    double* lx = (double*)malloc(size_t(n) * 8);
    float* xf  = (float*)malloc(size_t(n) * 4);
    float* yf  = (float*)malloc(size_t(n) * 4);
    float* lxf = (float*)malloc(size_t(n) * 4);
    for (int i = 0; i < n; ++i) {
        x[i] = double(i) * 0.0048828125 - 10.0;
        lx[i] = double(i) * 0.37 + 0.001;
    }
    // math_fn_setup's shuffle, the same swaps: x and lx by one Fisher-Yates on a 64-bit LCG.
    unsigned long long lcg = 0x9E3779B97F4A7C15ull;
    for (long long i = n - 1; i > 0; --i) {
        lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
        const long long j = (long long)((lcg >> 33) % (unsigned long long)(i + 1));
        std::swap(x[i], x[j]);
        std::swap(lx[i], lx[j]);
    }
    for (int i = 0; i < n; ++i) {
        xf[i] = float(x[i]);
        lxf[i] = float(lx[i]);
    }
    if (want("exp_f64")) bench_scalar("exp_f64", [&]{ return exp_f64(x, y, n, iters); });
    if (want("exp_f32")) bench_scalar("exp_f32", [&]{ return exp_f32(xf, yf, n, iters); });
    if (want("log_f64")) bench_scalar("log_f64", [&]{ return log_f64(lx, y, n, iters); });
    if (want("log_f32")) bench_scalar("log_f32", [&]{ return log_f32(lxf, yf, n, iters); });
    if (want("sin_f64"))   bench_scalar("sin_f64",   [&]{ return sin_f64(x, y, n, iters); });
    if (want("cos_f64"))   bench_scalar("cos_f64",   [&]{ return cos_f64(x, y, n, iters); });
    if (want("tan_f64"))   bench_scalar("tan_f64",   [&]{ return tan_f64(x, y, n, iters); });
    if (want("atan_f64"))  bench_scalar("atan_f64",  [&]{ return atan_f64(x, y, n, iters); });
    if (want("asin_f64"))  bench_scalar("asin_f64",  [&]{ return asin_f64(x, y, n, iters); });
    if (want("acos_f64"))  bench_scalar("acos_f64",  [&]{ return acos_f64(x, y, n, iters); });
    if (want("atan2_f64")) bench_scalar("atan2_f64", [&]{ return atan2_f64(x, y, n, iters); });
    if (want("sinh_f64"))  bench_scalar("sinh_f64",  [&]{ return sinh_f64(x, y, n, iters); });
    if (want("cosh_f64"))  bench_scalar("cosh_f64",  [&]{ return cosh_f64(x, y, n, iters); });
    if (want("tanh_f64"))  bench_scalar("tanh_f64",  [&]{ return tanh_f64(x, y, n, iters); });
    if (want("expm1_f64")) bench_scalar("expm1_f64", [&]{ return expm1_f64(x, y, n, iters); });
    if (want("log1p_f64")) bench_scalar("log1p_f64", [&]{ return log1p_f64(x, y, n, iters); });
    if (want("erf_f64"))   bench_scalar("erf_f64",   [&]{ return erf_f64(x, y, n, iters); });
    if (want("erfc_f64"))  bench_scalar("erfc_f64",  [&]{ return erfc_f64(x, y, n, iters); });
    if (want("log10_f64")) bench_scalar("log10_f64", [&]{ return log10_f64(lx, y, n, iters); });
    if (want("fmod_f64"))  bench_scalar("fmod_f64",  [&]{ return fmod_f64(x, y, n, iters); });
    if (want("pow_f64"))   bench_scalar("pow_f64",   [&]{ return pow_f64(lx, x, y, n, iters); });
    if (want("sin_f32"))   bench_scalar("sin_f32",   [&]{ return sin_f32(xf, yf, n, iters); });
    if (want("cos_f32"))   bench_scalar("cos_f32",   [&]{ return cos_f32(xf, yf, n, iters); });
    if (want("tan_f32"))   bench_scalar("tan_f32",   [&]{ return tan_f32(xf, yf, n, iters); });
    if (want("atan_f32"))  bench_scalar("atan_f32",  [&]{ return atan_f32(xf, yf, n, iters); });
    if (want("asin_f32"))  bench_scalar("asin_f32",  [&]{ return asin_f32(xf, yf, n, iters); });
    if (want("acos_f32"))  bench_scalar("acos_f32",  [&]{ return acos_f32(xf, yf, n, iters); });
    if (want("atan2_f32")) bench_scalar("atan2_f32", [&]{ return atan2_f32(xf, yf, n, iters); });
    if (want("sinh_f32"))  bench_scalar("sinh_f32",  [&]{ return sinh_f32(xf, yf, n, iters); });
    if (want("cosh_f32"))  bench_scalar("cosh_f32",  [&]{ return cosh_f32(xf, yf, n, iters); });
    if (want("tanh_f32"))  bench_scalar("tanh_f32",  [&]{ return tanh_f32(xf, yf, n, iters); });
    if (want("expm1_f32")) bench_scalar("expm1_f32", [&]{ return expm1_f32(xf, yf, n, iters); });
    if (want("log1p_f32")) bench_scalar("log1p_f32", [&]{ return log1p_f32(xf, yf, n, iters); });
    if (want("erf_f32"))   bench_scalar("erf_f32",   [&]{ return erf_f32(xf, yf, n, iters); });
    if (want("erfc_f32"))  bench_scalar("erfc_f32",  [&]{ return erfc_f32(xf, yf, n, iters); });
    if (want("log10_f32")) bench_scalar("log10_f32", [&]{ return log10_f32(lxf, yf, n, iters); });
    if (want("fmod_f32"))  bench_scalar("fmod_f32",  [&]{ return fmod_f32(xf, yf, n, iters); });
    if (want("pow_f32"))   bench_scalar("pow_f32",   [&]{ return pow_f32(lxf, xf, yf, n, iters); });
    free(x); free(y); free(lx); free(xf); free(yf); free(lxf);
}

static void run_call_shapes() {
    const int nodes = 65536, mn = 1000, mi = 256, ln = 20000, li = 8, ti = 1;
    int* left  = (int*)malloc(size_t(nodes) * 4);
    int* right = (int*)malloc(size_t(nodes) * 4);
    int* val   = (int*)malloc(size_t(nodes) * 4);
    int x = 173205080;
    for (int i = 0; i < nodes; ++i) {
        val[i] = xs_next(&x) % 1000000;
        left[i] = -1;
        right[i] = -1;
    }
    for (int i = 1; i < nodes; ++i) {
        int key = val[i];
        int cur = 0;
        bool placed = false;
        while (!placed) {
            if (key < val[cur]) {
                if (left[cur] < 0) { left[cur] = i; placed = true; } else { cur = left[cur]; }
            } else {
                if (right[cur] < 0) { right[cur] = i; placed = true; } else { cur = right[cur]; }
            }
        }
    }
    if (want("mutual_even_odd")) bench_scalar("mutual_even_odd", [&]{ return mutual_even_odd(mn, mi); });
    if (want("many_leaves"))     bench_scalar("many_leaves",     [&]{ return many_leaves(ln, li); });
    if (want("tree_sum_ptr"))    bench_scalar("tree_sum_ptr",    [&]{ return tree_sum_ptr(left, right, val, 0, ti); });
    free(left); free(right); free(val);
}

static void run_int_idioms() {
    const int n = 4096, mi = 64, di = 32;
    unsigned int* a = (unsigned int*)malloc(size_t(n) * 4);
    unsigned int* b = (unsigned int*)malloc(size_t(n) * 4);
    int* v = (int*)malloc(size_t(n) * 4);
    int x = 223606797;
    for (int i = 0; i < n; ++i) {
        unsigned int hi = (unsigned int)(xs_next(&x) & 1);
        unsigned int lo = (unsigned int)xs_next(&x);
        a[i] = lo | (hi << 31);
        hi = (unsigned int)(xs_next(&x) & 1);
        lo = (unsigned int)xs_next(&x);
        b[i] = lo | (hi << 31);
        v[i] = xs_next(&x) % 2000000 - 1000000;
    }
    if (want("mul_high_pattern")) bench_scalar("mul_high_pattern", [&]{ return mul_high_pattern(a, b, n, mi); });
    if (want("sdiv_const"))       bench_scalar("sdiv_const",       [&]{ return sdiv_const(v, n, di); });
    free(a); free(b); free(v);
}

static void run_parse_scan() {
    const int n = 262144, iters = 1;
    unsigned char* text = (unsigned char*)malloc(size_t(n));
    int x = 244948974;
    int i = 0;
    while (i < n) {
        int r = xs_next(&x);
        int cls = r % 100;
        int sub = (r / 128) % 64;
        if (cls < 70) {
            text[i] = (unsigned char)(97 + sub % 26);
            i += 1;
        } else if (cls < 82) {
            text[i] = (unsigned char)44;
            i += 1;
        } else if (cls < 85) {
            text[i] = (unsigned char)10;
            i += 1;
        } else if (cls < 93 && i + 1 < n) {
            text[i] = (unsigned char)195;
            text[i + 1] = (unsigned char)(128 + sub);
            i += 2;
        } else if (cls < 97 && i + 2 < n) {
            text[i] = (unsigned char)226;
            text[i + 1] = (unsigned char)130;
            text[i + 2] = (unsigned char)172;
            i += 3;
        } else {
            text[i] = (unsigned char)(128 + sub);
            i += 1;
        }
    }
    if (want("csv_split_count"))     bench_scalar("csv_split_count",     [&]{ return csv_split_count(text, n, iters); });
    if (want("line_hash"))           bench_scalar("line_hash",           [&]{ return line_hash(text, n, iters); });
    if (want("utf8_validate_ascii")) bench_scalar("utf8_validate_ascii", [&]{ return utf8_validate_ascii(text, n, iters); });
    free(text);
}

static void run_sort_more() {
    const int mn = 65536, cn = 65536, mi = 1, iters = 4;
    int* ma   = (int*)malloc(size_t(mn) * 4);
    int* mb   = (int*)malloc(size_t(mn) * 4);
    int* mout = (int*)malloc(size_t(mn) * 8);
    unsigned char* cin  = (unsigned char*)malloc(size_t(cn));
    unsigned char* cout = (unsigned char*)malloc(size_t(cn));
    int* count = (int*)malloc(256 * 4);
    int x = 264575131;
    int va = 0;
    int vb = 0;
    for (int i = 0; i < mn; ++i) {
        va += xs_next(&x) % 8;
        ma[i] = va;
        vb += xs_next(&x) % 8;
        mb[i] = vb;
    }
    for (int i = 0; i < cn; ++i) cin[i] = (unsigned char)(xs_next(&x) % 256);
    long long acc = 0;
    if (want("merge_pass"))
        bench_restored("merge_pass", []{}, [&]{ acc = merge_pass(ma, mn, mb, mn, mout, mi); },
                       [&]{ long long s = acc; for (int i = 0; i < mn * 2; ++i) s += (long long)mout[i] * (long long)(i % 16 + 1); return s; });
    if (want("counting_sort_u8"))
        bench_restored("counting_sort_u8", []{}, [&]{ acc = counting_sort_u8(cin, cn, cout, count, iters); },
                       [&]{ long long s = acc; for (int i = 0; i < cn; ++i) s += (long long)cout[i] * (long long)(i % 16 + 1); return s; });
    free(ma); free(mb); free(mout); free(cin); free(cout); free(count);
}

static void run_negative_controls() {
    const int n = 4096, vi = 64, fi = 32, di = 16;
    int* src = (int*)malloc(size_t(n) * 4);
    int* accp = (int*)malloc(4);
    double* fx = (double*)malloc(size_t(n) * 8);
    int* num = (int*)malloc(size_t(n) * 4);
    int* den = (int*)malloc(size_t(n) * 4);
    int x = 282842712;
    for (int i = 0; i < n; ++i) {
        src[i] = xs_next(&x) % 1000;
        fx[i] = (double)(xs_next(&x) % 1000);
        num[i] = xs_next(&x) % 2000000 - 1000000;
        den[i] = xs_next(&x) % 1000 + 1;
    }
    if (want("volatile_acc"))   bench_scalar("volatile_acc",   [&]{ return volatile_acc(src, accp, n, vi); });
    if (want("ordered_fp_sum")) bench_scalar("ordered_fp_sum", [&]{ return ordered_fp_sum(fx, n, fi); });
    if (want("opaque_div"))     bench_scalar("opaque_div",     [&]{ return opaque_div(num, den, n, di); });
    free(src); free(accp); free(fx); free(num); free(den);
}

int main(int argc, char** argv) {
    g_argc = argc; g_argv = argv;
    calibrate_tsc();
    // Entered on the prefix so `--kernels matmul_tiled_unroll4` reaches the
    // group; bench_variant then runs only the variant that was asked for.
    if (want_prefix("matmul")) run_matmul();
    if (want("sha1"))          run_sha1();
    if (want("fib"))           { bench_scalar("fib_rec", [&]{ return (long long)fib_rec(30); });
                                 bench_scalar("fib_iter", [&]{ return (long long)fib_iter(30); }); }
    // Recursion shapes. Repeat counts MUST match bench/harness.phorm's
    // run_tre_* bodies or the two sides time different amounts of work.
    // Gated per name (not one "recur" group) so the names match the Phorm
    // kernel names 1:1 -- the filter passes one argv entry per kernel.
    // VOLATILE, not literals. The Phorm harness loads these from its State
    // struct, so passing constants here lets clang constant-fold the whole
    // repeat loop while Phorm actually runs it -- that measured as a 287x
    // "win" on tre_sum, which was folding, not tail-recursion elimination.
    static volatile int g_tre_n = 1000;
    static volatile int g_gcd_a = 1836311903;
    static volatile int g_gcd_b = 1134903170;
    static volatile int g_tre_small = 22;
    static int rbuf[64];
    if (want("tre_sum"))    bench_scalar("tre_sum",    [&]{ int a = 0; for (int k = 0; k < 256;  ++k) a += tre_sum(g_tre_n - (k & 7), 0); return (long long)a; });
    // `- (k & 7)` is load-bearing, not decoration. These callees are pure, so a
    // repeat loop passing an INVARIANT argument is one a compiler may legally
    // collapse to a SINGLE call -- gcc and clang both infer purity, and on the
    // Phorm side post-unroll CSE folds the copies and reports an exact
    // 1 - 1/U speedup for making N/U calls where the kernel claims N. The
    // checksum cannot catch it: a pure callee folded is still bit-identical.
    // Same defect as strfind's. Eight distinct arguments beats the widest
    // unroll factor either side picks; g_tre_n is 1000, so the work moves
    // under 1%. Must stay IDENTICAL to bench/harness.phorm's run_tre_* -- the
    // columns are comparable only if both call the same thing N times.
    if (want("tre_gcd"))    bench_scalar("tre_gcd",    [&]{ int a = 0; for (int k = 0; k < 4096; ++k) a += tre_gcd(g_gcd_a - (k & 7), g_gcd_b); return (long long)a; });
    if (want("tre_fact"))   bench_scalar("tre_fact",   [&]{ unsigned long long a = 0; for (int k = 0; k < 64; ++k) a += tre_fact(g_tre_n - (k & 7)); return (long long)a; });
    if (want("tre_horner")) bench_scalar("tre_horner", [&]{ unsigned long long a = 0; for (int k = 0; k < 64; ++k) a += tre_horner(g_tre_n - (k & 7)); return (long long)a; });
    // tre_walk increments rbuf in place: zeroed before every rep (recur_zero_buf in Phorm).
    if (want("tre_walk"))   bench_restored("tre_walk", [&]{ memset(rbuf, 0, sizeof(rbuf)); },
                                           [&]{ for (int k = 0; k < 1024; ++k) tre_walk(rbuf, 0, 64); },
                                           [&]{ return (long long)rbuf[0]; });
    if (want("tre_fp"))     bench_scalar("tre_fp",     [&]{ return (long long)tre_fp(g_tre_small); });
    if (want("tre_sub"))    bench_scalar("tre_sub",    [&]{ return (long long)tre_sub(g_tre_small); });
    if (want("tre_escape")) bench_scalar("tre_escape", [&]{ int a = 0; for (int k = 0; k < 64; ++k) a += tre_escape(g_tre_n, rbuf); return (long long)a; });
    if (want("int_alu_mix"))   bench_scalar("int_alu_mix",  [&]{ return mix(20000000); });
    if (want("inline_leaves")) bench_scalar("inline_leaves",[&]{ return bench(20000000); });
    // Fewer iterations than inline_leaves: every one is a real call/return, not
    // a few strength-reduced ALU ops, so matching the count would make this the
    // slowest row in the table by an order of magnitude. Must match the Phorm
    // harness's count or the two columns are not comparable.
    if (want("call_overhead")) bench_scalar("call_overhead",[&]{ return call_overhead(5000000); });
    // callpress: iters/n VOLATILE, matching the tre_* rationale above -- passing
    // literals lets clang fold the whole nest and report a fictional win.
    static volatile int g_cp_iters = 4000;
    static volatile int g_cp_n     = 1000;
    if (want("callpress"))     bench_scalar("callpress",    [&]{ return cp_run(g_cp_iters, g_cp_n); });
    // Same sizing and the same volatile inputs as callpress, so the two rows are
    // directly comparable; the kernels differ only in the call's arguments.
    if (want("callpress_norec")) bench_scalar("callpress_norec", [&]{ return cp_run_nr(g_cp_iters, g_cp_n); });
    if (want("single_call"))   bench_scalar("single_call",  [&]{ return single_call(20000000); });
    if (want("shuffle"))       bench_scalar("shuffle",      [&]{ return rot8(20000000); });
    if (want("nested_rt"))     bench_scalar("nested_rt",    [&]{ return nested_rt(2000000); });
    if (want("nested_ct"))     bench_scalar("nested_ct",    [&]{ return nested_ct(2000000); });
    if (want("nested_fp"))     bench_scalar("nested_fp",    [&]{ return nested_fp(500000); });
    if (want("qsort_int"))     run_sort();
    if (want("hmap_mixed"))    run_hmap();
    if (want("hmap_u_mixed"))  run_hmap_u();
    if (want("strfind"))       run_strfind();
    if (want("strfind_deep"))  run_strfind_deep();
    if (want("strfind_invariant")) run_strfind_invariant();
    // These three allocate a shared input set and then gate each kernel inside,
    // so the buffers are built once whichever subset --kernels selected.
    run_array1d();
    run_loop_algebra();
    run_indirect_mem();
    run_byte_scan();
    run_mem_shapes();
    run_branch_shapes();
    run_bytes_peep();
    run_parse_lite();
    run_sort_adjacent();
    run_select();
    run_polybench_lite();
    run_linalg_lite();
    run_vec_modes();
    run_matmul_arr();
    run_iv_shapes();
    run_mem_loops();
    run_spmv();
    run_band();
    run_vec3_args();
    run_gjk_simplex();
    run_math_fn();
    run_call_shapes();
    run_int_idioms();
    run_parse_scan();
    run_sort_more();
    run_negative_controls();
    return 0;
}
