#include <platphorm/profile_scope.h>

#include <transphorm/ast.h>                // Node — required by type_registry.h's unique_ptr<Node>
#include <transphorm/callable_registry.h>
#include <transphorm/compile_context.h>
#include <transphorm/ir_core.h>   // CompileContext (owns the registries the Lexer is built against)
#include <transphorm/ISymbol.h>
#include <transphorm/lexer.h>
#include <transphorm/lexer_simd.h>
#include <transphorm/type_registry.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>   // readRepoFile

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Lexer SIMD benchmark suite. Default-disabled via the leading `.` in the tag
// (same pattern as test_intern_bench / test_byteloop_bench). Opt in:
//
//   conphorm.exe "[.benchmark][lexer-simd]"
//
// Two layers:
//   * Microbenches — per-helper ns/byte over synthetic corpora matching the
//     real lexer's input shapes (identifier 3-16 chars, integer 1-10 digits,
//     hex literal, sigil suffix 0-6 chars, whitespace-run, string body).
//     Each bench reports the SCALAR reference and the lexer_simd.h SIMD
//     helper alongside, so the speedup column is a same-driver comparison.
//
//   * Macrobench -- pure lex pass over scripts/modules/ast.phorm, 5 cold runs,
//     min/median/CoV of total Lexer::nextToken() time.
//
// The bench is a refactor-tracking instrument, not a regression test. It
// asserts only that the corpora are non-empty and the timing is positive ;
// success/failure is in the numbers a developer reads from the output.
// ============================================================================

using namespace std::chrono;

// Stops the compiler from constant-folding the scan results away.
static volatile size_t g_sink = 0;

// ---------------------------------------------------------------------------
// Scalar reference implementations of the lexer's scans. Kept here (not
// pulled from lexer.cpp) so the bench documents the baseline shape
// independently and the comparison stays apples-to-apples with the SIMD
// helpers lexer.cpp calls.
// ---------------------------------------------------------------------------

inline size_t scalar_scan_ident_continue(const char* p, size_t n) {
    size_t i = 0;
    while (i < n && (std::isalnum(static_cast<unsigned char>(p[i])) || p[i] == '_')) ++i;
    return i;
}

inline size_t scalar_scan_digit(const char* p, size_t n) {
    size_t i = 0;
    while (i < n && std::isdigit(static_cast<unsigned char>(p[i]))) ++i;
    return i;
}

inline size_t scalar_scan_hex_digit(const char* p, size_t n) {
    size_t i = 0;
    while (i < n && std::isxdigit(static_cast<unsigned char>(p[i]))) ++i;
    return i;
}

inline size_t scalar_scan_alnum(const char* p, size_t n) {
    size_t i = 0;
    while (i < n && std::isalnum(static_cast<unsigned char>(p[i]))) ++i;
    return i;
}

inline size_t scalar_scan_ws_not_nl(const char* p, size_t n) {
    size_t i = 0;
    while (i < n && (p[i] == ' ' || p[i] == '\t' || p[i] == '\r')) ++i;
    return i;
}

inline size_t scalar_scan_until_string_break(const char* p, size_t n) {
    size_t i = 0;
    while (i < n && p[i] != '"' && p[i] != '\\' && p[i] != '\n') ++i;
    return i;
}

// ---------------------------------------------------------------------------
// Corpus generators. Each returns a flat byte buffer of total length ≥
// `min_bytes`, composed of contiguous spans of the relevant shape — i.e. for
// the ident corpus, "spans" are identifier runs separated by a single
// non-ident byte (so the scan returns at the boundary, modelling real input).
// Returned as (buffer, span_offsets) so the bench loop can re-scan each span.
// ---------------------------------------------------------------------------

struct Corpus {
    std::string buf;
    std::vector<size_t> spanStart;   // start offset of each scannable span
    std::vector<size_t> spanLen;     // length of the scannable run (excludes the terminator)
};

// Spans of `lenMin..lenMax` bytes, each byte drawn from `chars` (the first from `first`
// when given), each followed by `terminator`, until the corpus holds `min_bytes`. The
// terminator follows even an empty span.
template <size_t NFirst, size_t NChars>
Corpus make_span_corpus(size_t min_bytes, uint64_t seed, size_t lenMin, size_t lenMax,
                        const char (&first)[NFirst], const char (&chars)[NChars], char terminator) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> len_dist(lenMin, lenMax);
    Corpus c;
    c.buf.reserve(min_bytes + lenMax + 1);
    while (c.buf.size() < min_bytes) {
        size_t len = len_dist(rng);
        c.spanStart.push_back(c.buf.size());
        c.spanLen.push_back(len);
        for (size_t i = 0; i < len; ++i) {
            if (i == 0 && NFirst > 1) c.buf.push_back(first[rng() % (NFirst - 1)]);
            else c.buf.push_back(chars[rng() % (NChars - 1)]);
        }
        c.buf.push_back(terminator);
    }
    return c;
}

static constexpr char kNoFirst[] = "";
static constexpr char kIdentChars[] =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";

Corpus make_ident_corpus(size_t min_bytes, uint64_t seed) {
    static constexpr char alpha[] =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_";
    return make_span_corpus(min_bytes, seed, 3, 16, alpha, kIdentChars, ' ');
}

Corpus make_long_ident_corpus(size_t min_bytes, size_t len_min, size_t len_max, uint64_t seed) {
    return make_span_corpus(min_bytes, seed, len_min, len_max, kNoFirst, kIdentChars, ' ');
}

Corpus make_digit_corpus(size_t min_bytes, uint64_t seed) {
    return make_span_corpus(min_bytes, seed, 1, 10, kNoFirst, "0123456789", ' ');
}

Corpus make_hex_corpus(size_t min_bytes, uint64_t seed) {
    return make_span_corpus(min_bytes, seed, 2, 12, kNoFirst, "0123456789abcdefABCDEF", ' ');
}

Corpus make_sigil_suffix_corpus(size_t min_bytes, uint64_t seed) {
    // Most sigil suffixes are EMPTY (no suffix on backtick / regex). A few
    // carry 1-4 char suffix like /i, /gim, `.toString. Model the distribution.
    return make_span_corpus(min_bytes, seed, 0, 4, kNoFirst,
                            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", ' ');
}

Corpus make_ws_run_corpus(size_t min_bytes, uint64_t seed) {
    // Whitespace runs between tokens are usually 1 byte; runs of 4+ appear
    // between top-level decls and at indented line starts. 'x' is the non-WS terminator.
    return make_span_corpus(min_bytes, seed, 1, 8, kNoFirst, " \t \t  ", 'x');
}

Corpus make_string_body_corpus(size_t min_bytes, uint64_t seed) {
    // String bodies: ~20 chars avg, ~5% containing a backslash escape. Always
    // terminated by `"`. The scan stops at first `"`, `\\`, or `\n`.
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> len_dist(5, 40);
    Corpus c;
    c.buf.reserve(min_bytes + 64);
    while (c.buf.size() < min_bytes) {
        int len = len_dist(rng);
        c.spanStart.push_back(c.buf.size());
        // For ~5% of strings, insert a backslash partway through so the scan
        // stops early (models real string contents like "a\nb").
        size_t escAt = (rng() % 20 == 0) ? (rng() % len) : SIZE_MAX;
        size_t actual = 0;
        for (int i = 0; i < len; ++i) {
            if (static_cast<size_t>(i) == escAt) break;
            char ch = static_cast<char>(0x20 + (rng() % 0x5E));
            if (ch == '"' || ch == '\\' || ch == '\n') ch = ' ';
            c.buf.push_back(ch);
            ++actual;
        }
        c.spanLen.push_back(actual);
        c.buf.push_back('"');   // terminator
    }
    return c;
}

// ---------------------------------------------------------------------------
// Driver: run `fn` over every span in the corpus, repeating until a target
// total byte count is reached. Returns ns/byte (min-of-iters).
// ---------------------------------------------------------------------------

// Driver: each call to `fn` is inlined when `Fn` is a unique lambda type. Pass
// the helper as `[](const char* p, size_t n) { return foo(p, n); }` (NOT as a
// bare function name — that decays to a function pointer and forces an
// indirect call inside the tight loop, biasing the bench).
template <typename Fn>
double bench_scan(const Corpus& c, Fn&& fn,
                  size_t target_bytes_per_iter, int warmup, int iters) {
    size_t total_bytes = 0;
    for (size_t L : c.spanLen) total_bytes += L;
    if (total_bytes == 0) return 0.0;
    size_t passes = std::max<size_t>(1, target_bytes_per_iter / total_bytes);

    auto one_iter = [&]() -> double {
        size_t sunk = 0;
        auto t0 = high_resolution_clock::now();
        for (size_t pass = 0; pass < passes; ++pass) {
            for (size_t k = 0; k < c.spanStart.size(); ++k) {
                const char* p = c.buf.data() + c.spanStart[k];
                size_t n = c.spanLen[k];
                sunk += fn(p, n);
            }
        }
        auto t1 = high_resolution_clock::now();
        g_sink += sunk;
        double ns = static_cast<double>(duration_cast<nanoseconds>(t1 - t0).count());
        return ns / static_cast<double>(total_bytes * passes);
    };

    for (int i = 0; i < warmup; ++i) (void)one_iter();
    double best = 1e30;
    for (int i = 0; i < iters; ++i) {
        double v = one_iter();
        if (v < best) best = v;
    }
    return best;
}

// Macro: build a lambda whose body just forwards to the named helper. This
// gives each call site a UNIQUE lambda type so the compiler can inline through
// `Fn = lambda_type` in bench_scan.
#define LX(fn) ([](const char* p, size_t n) { return fn(p, n); })

// ---------------------------------------------------------------------------
// Macrobench: pure lex over a file. Construct CallableRegistry + Lexer per
// run so intern-pool warmth doesn't bleed across iterations.
// ---------------------------------------------------------------------------

// The source every macrobench lexes, relative to the repo root.
static constexpr const char* kAstSourcePath = "scripts/modules/ast.phorm";

static std::string read_ast_source() {
    std::string source = readRepoFile(kAstSourcePath);
    REQUIRE(!source.empty());
    return source;
}

// Stats helper (min, median, CoV across samples), in the samples' own unit -- ns for the
// breakdown variants, ms for lex_only_source.
struct Stat3 { double minNs, medNs, covPct; };
inline Stat3 stat3(const std::vector<double>& s) {
    auto sorted = s;
    std::sort(sorted.begin(), sorted.end());
    double mn = sorted.front();
    double med = sorted[sorted.size() / 2];
    double mean = 0.0;
    for (double v : sorted) mean += v;
    mean /= sorted.size();
    double var = 0.0;
    for (double v : sorted) var += (v - mean) * (v - mean);
    var /= sorted.size();
    double cov = (mean > 0.0) ? (100.0 * std::sqrt(var) / mean) : 0.0;
    return Stat3{ mn, med, cov };
}

// `once()` run `warmup` times untimed, then `iters` times; the ns each timed run returned.
template <typename Once>
std::vector<double> time_samples(int warmup, int iters, Once&& once) {
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < warmup + iters; ++i) {
        double ns = once();
        if (i >= warmup) samples.push_back(ns);
    }
    return samples;
}

struct MacroStats {
    double minMs, medianMs, covPct;
    size_t tokens;
    size_t sourceBytes;
};

// One real Lexer::nextToken pass over `source`, END_OF_FILE included, calling `onToken` on
// each token; the CompileContext + Lexer are built outside the timed region. Returns the
// elapsed ns and sets `*outTokens`.
template <typename OnToken>
uint64_t timed_lex(const std::string& source, size_t* outTokens, OnToken&& onToken) {
    CompileContext ctx;
    Lexer lex(source, ctx, /*sourceId*/ 0);
    size_t tokens = 0;
    auto t0 = high_resolution_clock::now();
    while (true) {
        Token tk = lex.nextToken();
        onToken(tk);
        ++tokens;
        if (tk.type == Token::Type::END_OF_FILE) break;
    }
    auto t1 = high_resolution_clock::now();
    *outTokens = tokens;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(t1 - t0).count());
}

MacroStats lex_only_source(const std::string& source, int iters) {
    size_t tokens = 0;
    const Stat3 s = stat3(time_samples(0, iters, [&] {
        const uint64_t ns = timed_lex(source, &tokens, [](const Token&) {});
        g_sink += tokens;
        return static_cast<double>(ns) / 1e6;
    }));
    return MacroStats{ s.minNs, s.medNs, s.covPct, tokens, source.size() };
}

constexpr size_t kCorpusBytes = 256 * 1024;   // 256 KiB per microbench
constexpr size_t kTargetBytesPerIter = 4 * 1024 * 1024;
constexpr int    kWarmup = 2;
constexpr int    kIters  = 5;

// ============================================================================
// Microbenches
// ============================================================================

// Helper: run the microbench twice (scalar reference + SIMD helper), print
// both with the speedup ratio for at-a-glance comparison. Both helpers must
// be passed via LX(...) so the call inlines.
template <typename ScalarFn, typename SimdFn>
void run_pair(const char* title, const Corpus& c,
              ScalarFn&& sfn, SimdFn&& vfn) {
    double scal = bench_scan(c, sfn, kTargetBytesPerIter, kWarmup, kIters);
    double simd = bench_scan(c, vfn, kTargetBytesPerIter, kWarmup, kIters);
    std::printf("\n=== %s (%zu corpus bytes) ===\n", title, c.buf.size());
    std::printf("%-32s %12s %10s\n", "variant", "ns/byte", "speedup");
    std::printf("%-32s %12.3f %10s\n", "scalar reference", scal, "-");
    std::printf("%-32s %12.3f %9.2fx\n", "simd (lexsimd::)", simd,
                (simd > 0.0) ? (scal / simd) : 0.0);
    REQUIRE(scal > 0.0);
    REQUIRE(simd > 0.0);
}

TEST_CASE("Lexer microbench — scan_ident_continue (3-16 char idents)",
          "[.benchmark][lexer-simd]") {
    Corpus c = make_ident_corpus(kCorpusBytes, 0xC0FFEEULL);
    run_pair("scan_ident_continue (3-16 ch)", c,
             LX(scalar_scan_ident_continue), LX(lexsimd::scan_ident_continue));
}

TEST_CASE("Lexer microbench — scan_ident_continue (32-64 char idents)",
          "[.benchmark][lexer-simd]") {
    Corpus c = make_long_ident_corpus(kCorpusBytes, 32, 64, 0xBEEF1234ULL);
    run_pair("scan_ident_continue (32-64 ch, asymptotic ceiling)", c,
             LX(scalar_scan_ident_continue), LX(lexsimd::scan_ident_continue));
}

TEST_CASE("Lexer microbench — scan_digit (1-10 digit ints)",
          "[.benchmark][lexer-simd]") {
    Corpus c = make_digit_corpus(kCorpusBytes, 0xDADA1111ULL);
    run_pair("scan_digit (1-10 ch)", c,
             LX(scalar_scan_digit), LX(lexsimd::scan_digit));
}

TEST_CASE("Lexer microbench — scan_hex_digit",
          "[.benchmark][lexer-simd]") {
    Corpus c = make_hex_corpus(kCorpusBytes, 0xABCD5555ULL);
    run_pair("scan_hex_digit", c,
             LX(scalar_scan_hex_digit), LX(lexsimd::scan_hex_digit));
}

TEST_CASE("Lexer microbench — scan_alnum (sigil suffix, 0-4 ch)",
          "[.benchmark][lexer-simd]") {
    Corpus c = make_sigil_suffix_corpus(kCorpusBytes, 0xFEED4242ULL);
    run_pair("scan_alnum (sigil suffix, 0-4 ch)", c,
             LX(scalar_scan_alnum), LX(lexsimd::scan_alnum));
}

TEST_CASE("Lexer microbench — scan_ws_not_nl (1-8 ch runs)",
          "[.benchmark][lexer-simd]") {
    Corpus c = make_ws_run_corpus(kCorpusBytes, 0x33337777ULL);
    run_pair("scan_ws_not_nl (1-8 ch runs)", c,
             LX(scalar_scan_ws_not_nl), LX(lexsimd::scan_ws_not_nl));
}

TEST_CASE("Lexer microbench — scan_until_string_break",
          "[.benchmark][lexer-simd]") {
    Corpus c = make_string_body_corpus(kCorpusBytes, 0x9999AAAAULL);
    run_pair("scan_until_string_break (5-40 ch bodies)", c,
             LX(scalar_scan_until_string_break),
             LX(lexsimd::scan_until_string_break));
}

// ============================================================================
// pshufb A/B/C variant comparison for scan_ident_continue. Compares the
// production SSE2 range-test helper (V1) against two pshufb-based variants
// (V2 = single-bit + supplementary mask, V3 = multi-bit OR). Run on both the
// realistic short-ident corpus (where Phorm sits) AND the asymptotic long-
// ident corpus (where SIMD overheads amortize). See lexer_simd.h for design.
// ============================================================================
static void run_pshufb_variants(const char* title, const Corpus& c) {
    double scal = bench_scan(c, LX(scalar_scan_ident_continue),
                             kTargetBytesPerIter, kWarmup, kIters);
    double v1   = bench_scan(c, LX(lexsimd::scan_ident_continue),
                             kTargetBytesPerIter, kWarmup, kIters);
#if LEXSIMD_X64
    double v2   = bench_scan(c, LX(lexsimd::scan_ident_continue_v2_pshufb_mask),
                             kTargetBytesPerIter, kWarmup, kIters);
    double v3   = bench_scan(c, LX(lexsimd::scan_ident_continue_v3_pshufb_multibit),
                             kTargetBytesPerIter, kWarmup, kIters);
#else
    double v2 = scal, v3 = scal;
#endif
    std::printf("\n=== scan_ident_continue pshufb variants (%s) ===\n", title);
    std::printf("%-40s %12s %10s\n", "variant", "ns/byte", "speedup");
    std::printf("%-40s %12.3f %10s\n", "scalar reference", scal, "-");
    std::printf("%-40s %12.3f %9.2fx\n", "v1 SSE2 range tests (production)",
                v1, scal / v1);
    std::printf("%-40s %12.3f %9.2fx\n", "v2 pshufb + supplementary mask",
                v2, scal / v2);
    std::printf("%-40s %12.3f %9.2fx\n", "v3 pshufb multi-bit OR (one pair)",
                v3, scal / v3);
    REQUIRE(scal > 0.0);
}

TEST_CASE("Lexer microbench — scan_ident_continue pshufb variants (3-16 ch)",
          "[.benchmark][lexer-simd][pshufb-variants]") {
    run_pshufb_variants("3-16 ch", make_ident_corpus(kCorpusBytes, 0xC0FFEEULL));
}

TEST_CASE("Lexer microbench — scan_ident_continue pshufb variants (32-64 ch)",
          "[.benchmark][lexer-simd][pshufb-variants]") {
    run_pshufb_variants("32-64 ch, asymptotic ceiling",
                        make_long_ident_corpus(kCorpusBytes, 32, 64, 0xBEEF1234ULL));
}

// ============================================================================
// Token-at-a-time byte-scan emulator. Walks `src` exactly like the current
// lexer's BYTE-SCAN STAGE does — alternates skipWhitespace / scan_ident /
// scan_digit / step-over-punctuation — but does NOT intern or build Tokens.
// Counts bytes processed for sanity. Returns total elapsed ns.
// ============================================================================

static inline bool is_ident_start(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

// Advance i past the current token. Identifier scan + digit scan use SIMD (a number is
// digits only, ignoring the . / e / f bits the lexer handles); punctuation / operator steps
// one byte, modelling the trySymbolicToken path -- the real path is more expensive, so this
// is a LOWER bound on the per-token-architecture cost. Returns new i.
static inline size_t advance_past_token(const char* src, size_t n, size_t i) {
    unsigned char c = static_cast<unsigned char>(src[i]);
    if (is_ident_start(c)) {
        return i + 1 + lexsimd::scan_ident_continue(src + i + 1, n - i - 1);
    }
    if (c >= '0' && c <= '9') {
        return i + lexsimd::scan_digit(src + i, n - i);
    }
    return i + 1;   // punctuation : single byte
}

// Time a token-at-a-time walk of `src`: skip whitespace (matching Lexer::skipWhitespace's
// inline WS), then `onToken(i, c)` -- c the token's first byte -- returns the index past it.
template <typename OnToken>
uint64_t timed_token_walk(const char* src, size_t n, size_t* outTokens, OnToken&& onToken) {
    size_t i = 0, tokens = 0;
    auto t0 = high_resolution_clock::now();
    while (i < n) {
        auto ws = lexsimd::scan_ws_with_nl_info(src + i, n - i);
        i += ws.bytes;
        if (i >= n) break;
        i = onToken(i, static_cast<unsigned char>(src[i]));
        ++tokens;
    }
    auto t1 = high_resolution_clock::now();
    *outTokens = tokens;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(t1 - t0).count());
}

inline uint64_t emulate_per_token_scan(const char* src, size_t n,
                                       size_t* outBytes, size_t* outTokens) {
    *outBytes = n;
    return timed_token_walk(src, n, outTokens,
                            [&](size_t i, unsigned char) { return advance_past_token(src, n, i); });
}

// ============================================================================
// Streaming tokenizer emulators. These walk the class mask produced by
// streaming_classify and recognize token boundaries — modelling what a
// simdjson-style streaming Lexer would do after the SIMD classify pass.
//
// "Token" here means: a (start, length, kind) triple representing one
// lexeme. NO `Token` struct is built (matches the byte-scan emulator and
// keeps the comparison apples-to-apples) ; the boundary scan PLUS the
// intern step (in the second variant) cover the meaningful per-token cost
// minus Token construction.
// ============================================================================

enum class TokKind : uint8_t { Ident, Number, Punct, EOS };

struct TokSpan {
    uint32_t start;
    uint32_t len;
    TokKind  kind;
};

// Class-bit masks matching lexer_simd.h's streaming_classify layout.
static constexpr uint8_t CLS_DIGIT     = 0x01;
static constexpr uint8_t CLS_IDENT     = 0x3F;   // digit | alpha A-O | P-Z | _ | a-o | p-z
static constexpr uint8_t CLS_IDENT_START= 0x3E;  // ident minus digit (so we recognize ident-start byte)
static constexpr uint8_t CLS_ANY_WS    = 0xC0;

// Walk the class mask sequentially, calling `onToken(span)` once per token: just boundary
// recognition. Whitespace / newline runs are skipped; a structural byte (punctuation /
// operator) is a single-byte token; an identifier runs while CLS_IDENT bits are set; a number
// while the DIGIT bit is set (the real lexer also handles . / e / f ; this is a lower-bound
// emulator). Anything else is unreachable for ASCII source with our class table and is
// treated as punct. Returns the elapsed ns.
template <typename OnToken>
uint64_t walk_streaming_tokens(const uint8_t* cls, size_t n, size_t* outCount,
                               OnToken&& onToken) {
    size_t i = 0, k = 0;
    auto t0 = high_resolution_clock::now();
    while (i < n) {
        uint8_t c = cls[i];
        if (c & CLS_ANY_WS) {
            do { ++i; } while (i < n && (cls[i] & CLS_ANY_WS));
            continue;
        }
        size_t s = i++;
        TokKind kind = TokKind::Punct;
        if (c != 0 && (c & CLS_IDENT_START)) {
            while (i < n && (cls[i] & CLS_IDENT)) ++i;
            kind = TokKind::Ident;
        } else if (c != 0 && (c & CLS_DIGIT)) {
            while (i < n && (cls[i] & CLS_DIGIT)) ++i;
            kind = TokKind::Number;
        }
        onToken(TokSpan{ (uint32_t)s, (uint32_t)(i - s), kind });
        ++k;
    }
    auto t1 = high_resolution_clock::now();
    *outCount = k;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(t1 - t0).count());
}

// One TokSpan per token, no intern, no Token struct. Caller pre-allocates `out` to hold up
// to one span per byte (or passes nullptr to count only).
inline uint64_t emulate_streaming_boundary_scan(
    const char* /*src*/, const uint8_t* cls, size_t n,
    TokSpan* out, size_t* outCount) {
    size_t k = 0;
    return walk_streaming_tokens(cls, n, outCount, [&](const TokSpan& t) {
        if (out) out[k] = t;
        ++k;
    });
}

// Streaming tokenize WITH intern : classify + walk + ISymbol::intern on every
// lexeme, punctuation included, like Lexer does for symbolic tokens. This is the closest
// apples-to-apples with the full Lexer (which also interns every IDENT and NUMBER lexeme),
// minus the Token struct construction. The intern call is the same code path Lexer
// uses, so any per-call intern overhead shows up identically.
inline uint64_t emulate_streaming_with_intern(
    const char* src, const uint8_t* cls, size_t n, size_t* outCount) {
    return walk_streaming_tokens(cls, n, outCount, [&](const TokSpan& t) {
        g_sink += static_cast<uint32_t>(ISymbol::intern(src + t.start, t.len).index());
    });
}

// ============================================================================
// Lex cost breakdown — incremental variants. Each variant adds one cost
// layer on top of the previous. The DELTA from one variant to the next
// pinpoints the cost of that specific layer ; the cumulative reveals how
// the layers compose. Use to identify the biggest remaining lever AND to
// verify the wall-clock impact of a proposed change (re-run the variant
// after a change ; the delta tells you what shifted).
//
// Layer stack (each builds on the previous) :
//   V0 byte walk only                — memory bandwidth floor
//   V1 MVT : skip WS + scan body     — minimum viable tokenizer (correct token count)
//   V2 + first-byte dispatch         — classify cost per token
//   V3 + ISymbol::intern             — intern cost
//   V4 + Token struct construction   — Token allocation / stamping cost
//   V5 real Lexer::nextToken         — full lexer (dispatch tables,
//                                       multi-char ops, string/char/sigil,
//                                       directives, sourceId stamp, ...)
//
// V5 - V4 is the "everything else" that the synthetic variants don't model
// — that's the cost of the dispatch architecture itself (CallableRegistry,
// PunctuationRegistry, multi-char op linear scan, sigil dispatch, etc.).
//
// All of V1..V5 advance past complete token bodies so they tokenize the same
// thing as the real lexer (same token count). V1 is the floor — you can't
// tokenize correctly without skipping WS and finding token ends, so its cost
// is the irreducible minimum.
// ============================================================================

// V0 : walk bytes, return count. Establishes the L1-bandwidth floor.
inline uint64_t lex_v0_byte_walk(const char* src, size_t n, size_t* outTokens) {
    auto t0 = high_resolution_clock::now();
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) sum += static_cast<unsigned char>(src[i]);
    auto t1 = high_resolution_clock::now();
    g_sink += static_cast<uint32_t>(sum);
    *outTokens = 0;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(t1 - t0).count());
}

// All variants advance past the FULL token (using scan_ident_continue /
// scan_digit when applicable) so the token count matches the real lexer
// (~6842 tokens for ast.phorm). Otherwise V1/V2 over-count by stepping one
// byte at a time, and the delta becomes meaningless.

// V1 : skip whitespace + advance past tokens. NO classification, NO intern,
// NO Token. Measures the pure WS-skip-per-token cost (with the scan-past
// advance as bookkeeping ; same advance is reused in V2/V3 so the delta
// between them is meaningful).
inline uint64_t lex_v1_skip_ws(const char* src, size_t n, size_t* outTokens) {
    return timed_token_walk(src, n, outTokens,
                            [&](size_t i, unsigned char) { return advance_past_token(src, n, i); });
}

// V2 : V1 + first-byte dispatch. Same advance pattern, additional cost is
// the 3-way classify branch and the kind variable maintenance.
inline uint64_t lex_v2_dispatch(const char* src, size_t n, size_t* outTokens) {
    uint32_t sumKind = 0;
    const uint64_t ns = timed_token_walk(src, n, outTokens, [&](size_t i, unsigned char c) {
        int kind = 0;
        if (is_ident_start(c)) kind = 1;
        else if (c >= '0' && c <= '9') kind = 2;
        else kind = 3;
        sumKind += static_cast<uint32_t>(kind);
        return advance_past_token(src, n, i);
    });
    g_sink += sumKind;
    return ns;
}

// V3 : + ISymbol::intern on every ident/number lexeme (matches the real
// lexer's intern pattern). Punctuation: also interned (single byte).
inline uint64_t lex_v3_intern(const char* src, size_t n, size_t* outTokens) {
    uint32_t sunkSym = 0;
    const uint64_t ns = timed_token_walk(src, n, outTokens, [&](size_t i, unsigned char) {
        const size_t next = advance_past_token(src, n, i);
        sunkSym ^= ISymbol::intern(src + i, next - i).index();
        return next;
    });
    g_sink += sunkSym;
    return ns;
}

// V4 : + Token struct construction (built, sunk via volatile, not stored).
// Mirrors what Lexer::nextToken does post-recognition : build a Token with
// type+lexeme+line+column+sourceId fields.
inline uint64_t lex_v4_token_construct(const char* src, size_t n, size_t* outTokens) {
    size_t i = 0, tokens = 0;
    int line = 1, col = 1;
    auto t0 = high_resolution_clock::now();
    while (i < n) {
        auto ws = lexsimd::scan_ws_with_nl_info(src + i, n - i);
        // Update line/col like the real skipWhitespace does.
        line += static_cast<int>(ws.newlines);
        if (ws.lastNl == SIZE_MAX) col += static_cast<int>(ws.bytes);
        else col = static_cast<int>(ws.bytes - ws.lastNl);
        i += ws.bytes;
        if (i >= n) break;
        unsigned char c = static_cast<unsigned char>(src[i]);
        int startCol = col;
        if (is_ident_start(c)) {
            size_t L = lexsimd::scan_ident_continue(src + i + 1, n - i - 1);
            ISymbol sym = ISymbol::intern(src + i, 1 + L);
            Token t(Token::Type::IDENTIFIER, sym, line, startCol);
            t.sourceId = 0;
            g_sink ^= static_cast<uint32_t>(t.lexeme.index()) ^ static_cast<uint32_t>(t.line);
            i += 1 + L;
            col += static_cast<int>(1 + L);
        } else if (c >= '0' && c <= '9') {
            size_t L = lexsimd::scan_digit(src + i, n - i);
            ISymbol sym = ISymbol::intern(src + i, L);
            Token t(Token::Type::INT_LITERAL, sym, line, startCol);
            t.sourceId = 0;
            g_sink ^= static_cast<uint32_t>(t.lexeme.index()) ^ static_cast<uint32_t>(t.line);
            i += L;
            col += static_cast<int>(L);
        } else {
            ISymbol sym = ISymbol::intern(src + i, 1);
            Token t(Token::Type::OPERATOR, sym, line, startCol);
            t.sourceId = 0;
            g_sink ^= static_cast<uint32_t>(t.lexeme.index()) ^ static_cast<uint32_t>(t.line);
            ++i;
            ++col;
        }
        ++tokens;
    }
    auto t1 = high_resolution_clock::now();
    *outTokens = tokens;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(t1 - t0).count());
}

// V5 : real Lexer::nextToken loop, time + token count for one pass.
inline uint64_t lex_v5_real(const std::string& source, size_t* outTokens) {
    return timed_lex(source, outTokens, [](const Token& tk) {
        g_sink ^= static_cast<uint32_t>(tk.lexeme.index());
    });
}

TEST_CASE("Lex breakdown — incremental cost layers",
          "[.benchmark][lexer-breakdown]") {
    const std::string source = read_ast_source();
    const size_t N = source.size();

    constexpr int WARMUP = 3;
    constexpr int ITERS  = 20;

    auto run = [&](auto fn) {
        size_t tokens = 0;
        const Stat3 s = stat3(time_samples(WARMUP, ITERS, [&] {
            return static_cast<double>(fn(&tokens));
        }));
        return std::pair<Stat3, size_t>(s, tokens);
    };

    auto [s0, n0] = run([&](size_t* t) { return lex_v0_byte_walk(source.data(), N, t); });
    auto [s1, n1] = run([&](size_t* t) { return lex_v1_skip_ws(source.data(), N, t); });
    auto [s2, n2] = run([&](size_t* t) { return lex_v2_dispatch(source.data(), N, t); });
    auto [s3, n3] = run([&](size_t* t) { return lex_v3_intern(source.data(), N, t); });
    auto [s4, n4] = run([&](size_t* t) { return lex_v4_token_construct(source.data(), N, t); });
    auto [s5, n5] = run([&](size_t* t) { return lex_v5_real(source, t); });

    auto fmt = [&](const char* label, const Stat3& s, double prev, size_t tk) {
        double mnUs = s.minNs / 1000.0;
        double prevUs = prev / 1000.0;
        double deltaUs = mnUs - prevUs;
        std::printf("%-40s %9.2f %9.2f %8.2f %10.2f %10.3f %12zu\n",
                    label, mnUs, s.medNs / 1000.0, s.covPct,
                    deltaUs,
                    (tk > 0) ? (s.minNs / (double)tk) : 0.0,
                    tk);
    };

    std::printf("\n=== Lex cost breakdown over ast.phorm (%zu bytes) ===\n", N);
    std::printf("%-40s %9s %9s %8s %10s %10s %12s\n",
                "variant", "min us", "med us", "CoV%%", "delta us", "ns/token", "tokens");
    fmt("V0  byte walk only",                  s0, 0,         n0);
    fmt("V1  MVT (WS skip + body scan)",       s1, s0.minNs,  n1);
    fmt("V2  + first-byte dispatch",           s2, s1.minNs,  n2);
    fmt("V3  + ISymbol::intern",               s3, s2.minNs,  n3);
    fmt("V4  + Token struct construct",        s4, s3.minNs,  n4);
    fmt("V5  real Lexer::nextToken",           s5, s4.minNs,  n5);

    std::printf("\n--- Cost layer (delta) breakdown : where the time goes ---\n");
    auto layer = [&](const char* lbl, double ns) {
        std::printf("  %-40s %10.2f us  (%5.1f%% of V5)\n",
                    lbl, ns / 1000.0, 100.0 * ns / s5.minNs);
    };
    layer("byte-walk floor (V0)",                s0.minNs);
    layer("MVT cost = WS skip + scan (V1-V0)",   s1.minNs - s0.minNs);
    layer("dispatch (V2-V1)",                    s2.minNs - s1.minNs);
    layer("intern (V3-V2)",                      s3.minNs - s2.minNs);
    layer("Token construct (V4-V3)",             s4.minNs - s3.minNs);
    layer("everything else (V5-V4)",             s5.minNs - s4.minNs);
    std::printf("\n\"Everything else\" = the real lexer's symbolic table\n"
                "lookups (PunctuationRegistry, CallableRegistry operators),\n"
                "multi-char op linear scan, string/char/sigil/directive\n"
                "handling — i.e. the dispatch architecture itself.\n");

    REQUIRE(s5.minNs > 0.0);
}

// ============================================================================
// Token-class distribution — counts the real Lexer's token output by type,
// so we know which token kinds dominate cost. A 5x speedup on rare tokens
// matters less than a 1.5x on the common ones.
// ============================================================================
TEST_CASE("Lex breakdown — token class distribution",
          "[.benchmark][lexer-breakdown]") {
    std::array<size_t, 64> counts{};
    size_t total = 0;
    (void)timed_lex(read_ast_source(), &total, [&](const Token& tk) {
        size_t idx = static_cast<size_t>(tk.type);
        if (idx < counts.size()) counts[idx]++;
    });

    std::printf("\n=== Token class distribution over ast.phorm (%zu tokens) ===\n",
                total);
    std::printf("%-22s %8s %8s\n", "kind", "count", "%%");
    for (size_t i = 0; i < counts.size(); ++i) {
        if (counts[i] == 0) continue;
        const char* name = Lexer::typeToString(static_cast<Token::Type>(i));
        std::printf("%-22s %8zu %8.2f\n",
                    name, counts[i], 100.0 * counts[i] / total);
    }
    REQUIRE(total > 0);
}

// ============================================================================
// Profile-driven breakdown — enable PROFILE_COMPILER, lex over ast.phorm,
// dump per-scope inclusive/self/count numbers. Complements the incremental
// variants : variants tell you what the floor LOOKS LIKE; this tells you
// what the REAL LEXER is doing inside its instrumented scopes.
// ============================================================================
TEST_CASE("Lex breakdown — PROFILE scope dump",
          "[.benchmark][lexer-breakdown][profile-dump]") {
    const std::string source = read_ast_source();

    profile_reset();
    profile_set_enabled(true);

    constexpr int ITERS = 50;
    size_t totalTokens = 0;
    for (int i = 0; i < ITERS; ++i) {
        size_t tk = 0;
        (void)timed_lex(source, &tk, [](const Token&) {});
        totalTokens += tk;
    }

    profile_set_enabled(false);
    std::printf("\n=== PROFILE scope dump (%d lex passes over ast.phorm, "
                "%zu tokens total) ===\n", ITERS, totalTokens);
    profile_dump();
    profile_reset();
    REQUIRE(totalTokens > 0);
}

// ============================================================================
// Macrobench
// ============================================================================

// ============================================================================
// Architecture comparison — token-at-a-time vs whole-buffer streaming. Tests
// the central question: would a simdjson-style streaming-classify-then-iterate
// architecture deliver dramatically more byte-scan throughput than the
// current per-token call pattern? This bench measures the BYTE-SCAN STAGE
// only (no intern, no Token construction) so the comparison is the SIMD
// ceiling difference, not contaminated by per-token overhead the streaming
// architecture would still have downstream.
// ============================================================================
TEST_CASE("Lexer architecture — token-at-a-time vs streaming classify",
          "[.benchmark][lexer-streaming]") {
    const std::string source = read_ast_source();
    const size_t N = source.size();

    // Output buffer for streaming_classify ; pad +16 so 16-byte-multiple
    // writes can't OOB.
    std::vector<uint8_t> classBuf(N + 16, 0);

    constexpr int WARMUP = 3;
    constexpr int ITERS  = 20;

    // Stats over timed passes of the source: a streaming classify when `classify`, then
    // `walk`, which sets the token count; that count is sunk so the pass is not folded away.
    auto timedPasses = [&](bool classify, size_t* outTokens, auto&& walk) {
        return stat3(time_samples(WARMUP, ITERS, [&] {
            auto t0 = high_resolution_clock::now();
            if (classify) lexsimd::streaming_classify(source.data(), N, classBuf.data());
            size_t k = 0;
            walk(&k);
            auto t1 = high_resolution_clock::now();
            g_sink += k;
            *outTokens = k;
            return static_cast<double>(duration_cast<nanoseconds>(t1 - t0).count());
        }));
    };

    // ---- Path A: token-at-a-time byte-scan emulator ----
    size_t tokensA = 0;
    const Stat3 a = timedPasses(false, &tokensA, [&](size_t* k) {
        size_t b;
        emulate_per_token_scan(source.data(), N, &b, k);
    });

    // ---- Path B1: whole-buffer SIMD streaming classify (no tokenize) ----
    size_t noTokens = 0;
    const Stat3 b1 = timedPasses(true, &noTokens, [&](size_t* k) {
        *k = classBuf[0] + classBuf[N / 2] + classBuf[N - 1];
    });

    // ---- Path B2: classify + boundary-scan (tokenize, no intern) ----
    std::vector<TokSpan> tokens(N + 16);   // upper bound: one token per byte
    size_t tokensB2 = 0;
    const Stat3 b2 = timedPasses(true, &tokensB2, [&](size_t* k) {
        emulate_streaming_boundary_scan(source.data(), classBuf.data(), N, tokens.data(), k);
    });

    // ---- Path B3: classify + boundary-scan + intern (full tokenize) ----
    size_t tokensB3 = 0;
    const Stat3 b3 = timedPasses(true, &tokensB3, [&](size_t* k) {
        emulate_streaming_with_intern(source.data(), classBuf.data(), N, k);
    });

    // ---- Reference: current full Lexer::nextToken (intern + Token build) ----
    MacroStats macro = lex_only_source(source, ITERS);

    const double minA = a.minNs, medA = a.medNs, covA = a.covPct;
    const double minB1 = b1.minNs, medB1 = b1.medNs, covB1 = b1.covPct;
    const double minB2 = b2.minNs, medB2 = b2.medNs, covB2 = b2.covPct;
    const double minB3 = b3.minNs, medB3 = b3.medNs, covB3 = b3.covPct;

    std::printf("\n=== Architecture comparison over %s (%zu bytes) ===\n",
                kAstSourcePath, N);
    std::printf("%-50s %10s %10s %8s\n",
                "stage", "min µs", "median µs", "CoV%%");
    std::printf("%-50s %10.2f %10.2f %8.2f\n",
                "A:  token-at-a-time byte scan (no intern)",
                minA / 1000.0, medA / 1000.0, covA);
    std::printf("%-50s %10.2f %10.2f %8.2f\n",
                "B1: streaming classify ONLY (no tokens)",
                minB1 / 1000.0, medB1 / 1000.0, covB1);
    std::printf("%-50s %10.2f %10.2f %8.2f\n",
                "B2: streaming classify + boundary scan",
                minB2 / 1000.0, medB2 / 1000.0, covB2);
    std::printf("%-50s %10.2f %10.2f %8.2f\n",
                "B3: streaming classify + boundary + intern",
                minB3 / 1000.0, medB3 / 1000.0, covB3);
    std::printf("%-50s %10.2f %10.2f %8.2f\n",
                "ref: current Lexer::nextToken (intern + Token)",
                macro.minMs * 1000.0, macro.medianMs * 1000.0, macro.covPct);

    std::printf("\nns / byte (min):\n");
    std::printf("  A  : %.3f   B1: %.3f   B2: %.3f   B3: %.3f   ref: %.3f\n",
                minA / (double)N, minB1 / (double)N,
                minB2 / (double)N, minB3 / (double)N,
                macro.minMs * 1e6 / (double)N);

    std::printf("\ntoken counts:\n");
    std::printf("  A  : %zu   B2: %zu   B3: %zu   ref: %zu\n",
                tokensA, tokensB2, tokensB3, macro.tokens);

    std::printf("\nProjected win for streaming architecture:\n"
                "  current ref total          = %.2f µs\n"
                "  B3 (streaming + intern)    = %.2f µs\n"
                "  delta                      = %.2f µs (%.1f%% win)\n",
                macro.minMs * 1000.0,
                minB3 / 1000.0,
                macro.minMs * 1000.0 - minB3 / 1000.0,
                (macro.minMs * 1000.0 - minB3 / 1000.0) / (macro.minMs * 1000.0) * 100.0);
    std::printf("  (B3 is missing Token struct construction ; reality would\n"
                "   land between B3 and ref. Token build is allocator-bound\n"
                "   so the realistic upper-bound win is closer to (ref-B3)/2.)\n");

    REQUIRE(minA > 0.0);
    REQUIRE(minB1 > 0.0);
    REQUIRE(minB2 > 0.0);
    REQUIRE(minB3 > 0.0);
    REQUIRE(tokensA > 0);
    REQUIRE(tokensB2 > 0);
    REQUIRE(tokensB3 > 0);
}

TEST_CASE("Lexer macrobench — lex scripts/modules/ast.phorm",
          "[.benchmark][lexer-simd]") {
    MacroStats s = lex_only_source(read_ast_source(), /*iters*/ 20);
    double ns_per_token = (s.tokens > 0)
        ? (s.minMs * 1e6 / static_cast<double>(s.tokens)) : 0.0;
    double ns_per_byte  = (s.sourceBytes > 0)
        ? (s.minMs * 1e6 / static_cast<double>(s.sourceBytes)) : 0.0;
    std::printf("\n=== Macrobench: lex-only over %s ===\n", kAstSourcePath);
    std::printf("source bytes:  %zu\n", s.sourceBytes);
    std::printf("tokens / pass: %zu  (%.2f bytes/token)\n",
                s.tokens, (double)s.sourceBytes / (double)s.tokens);
    std::printf("%-32s %12s %12s %12s\n", "metric", "min ms", "median ms", "CoV%%");
    std::printf("%-32s %12.3f %12.3f %12.2f\n",
                "Lexer::nextToken total", s.minMs, s.medianMs, s.covPct);
    std::printf("%-32s %12.2f\n", "ns / token (min)", ns_per_token);
    std::printf("%-32s %12.2f\n", "ns / byte  (min)", ns_per_byte);
    std::printf("\nMerge gate: post-SIMD min "
                "must be at least 30%% lower than baseline.\n");
    REQUIRE(s.minMs > 0.0);
}
