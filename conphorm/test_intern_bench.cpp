#include <transphorm/fast_hash.h>
#include <transphorm/ISymbol.h>      // Production: lock-free open addressing
#include <transphorm/ISymbolMtx.h>   // Legacy:     shared_mutex + std::unordered_map

#include <conphorm/catch.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Head-to-head benchmark: ISymbol (lock-free production) vs ISymbolMtx
// (legacy shared_mutex + std::unordered_map).
//
// Workloads model what the Phorm compiler actually does with the intern pool:
//   1) warm-hit    — small set of pre-interned strings, random lookup cycle.
//                    Models parser/lexer re-seeing the same identifiers.
//   2) cold-fill   — insert N never-before-seen strings. Models initial
//                    parse of a large source file.
//   3) mixed       — 90% hits against a warmed set, 10% new strings.
//                    Models steady-state parsing.
//   4) keyword-mix — bias strongly toward the ~30 most common identifiers
//                    (like keywords). Models the token stream of real code.
//
// For each workload, we report ns/call for both implementations so the
// comparison is apples-to-apples — neither impl is given a cache advantage
// the other doesn't have, and both run through the same driver loops.
// ============================================================================

namespace {

using namespace std::chrono;

// Prevent the compiler from optimizing away the benchmark loops.
volatile uint32_t g_sink = 0;

// Generate a deterministic corpus of `count` pseudo-identifier strings
// (length 3-16 chars, ASCII alnum + underscore). Stable across runs so
// both implementations see identical input.
std::vector<std::string> make_corpus(size_t count, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> len_dist(3, 16);
    // Alphabet biased toward lowercase identifier chars.
    static constexpr char alphabet[] =
        "abcdefghijklmnopqrstuvwxyz_abcdefghijklmnopqrstuvwxyz0123456789";
    constexpr size_t ASIZE = sizeof(alphabet) - 1;

    std::vector<std::string> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        int len = len_dist(rng);
        std::string s;
        s.resize(len);
        for (int j = 0; j < len; ++j) {
            s[j] = alphabet[rng() % ASIZE];
        }
        out.push_back(std::move(s));
    }
    return out;
}

// Common identifiers, roughly modeling a keyword/common-identifier distribution.
const char* const k_keywords[] = {
    "if", "else", "while", "for", "return", "int", "float", "double",
    "char", "bool", "void", "true", "false", "null", "struct", "enum",
    "function", "var", "let", "const", "auto", "break", "continue",
    "switch", "case", "default", "i", "j", "k", "x", "y", "n"
};
constexpr size_t k_num_keywords = sizeof(k_keywords) / sizeof(k_keywords[0]);

// Pre-generate a random access order so both impls follow the same schedule.
std::vector<uint32_t> make_access_order(size_t n, size_t pool_size, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<uint32_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint32_t>(rng() % pool_size);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Driver loops — one per implementation, identical structure.
// ---------------------------------------------------------------------------

// Template-style driver: parameterized on the ISymbol-like type (ISymbol
// or ISymbolMtx). Both implementations expose the same static `intern`
// API, so the loops are identical across T.
template<typename Sym>
double bench_lookup(const std::vector<std::string>& corpus,
                    const std::vector<uint32_t>& order,
                    int warmup, int iters) {
    // Warmup: ensures the pool is pre-populated (all corpus strings interned).
    for (int w = 0; w < warmup; ++w) {
        for (const auto& s : corpus) {
            Sym sym = Sym::intern(s.c_str(), s.size());
            g_sink ^= sym.index();
        }
    }
    auto t0 = high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (uint32_t idx : order) {
            const auto& s = corpus[idx];
            Sym sym = Sym::intern(s.c_str(), s.size());
            g_sink ^= sym.index();
        }
    }
    auto t1 = high_resolution_clock::now();
    double total_ns =
        (double)duration_cast<nanoseconds>(t1 - t0).count();
    return total_ns / (double)(iters * (int)order.size());
}

// Cold-fill: inserts strings from `corpus` in order, never warming the pool.
// Because the pool lives for process lifetime, subsequent runs of this same
// test case would hit — so we use a fresh unique prefix per invocation.
template<typename Sym>
double bench_fill(const std::vector<std::string>& corpus) {
    auto t0 = high_resolution_clock::now();
    for (const auto& s : corpus) {
        Sym sym = Sym::intern(s.c_str(), s.size());
        g_sink ^= sym.index();
    }
    auto t1 = high_resolution_clock::now();
    return (double)duration_cast<nanoseconds>(t1 - t0).count() /
           (double)corpus.size();
}

// Generate a unique-per-call corpus so cold-fill never becomes a hit run.
std::vector<std::string> make_unique_corpus(size_t count, const char* prefix) {
    std::vector<std::string> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        out.push_back(std::string(prefix) + std::to_string(i));
    }
    return out;
}

void print_header(const char* name) {
    std::cout << "\n=== " << name << " ===\n";
    std::cout << "  Implementation       ns/call    speedup\n";
    std::cout << "  -------------------  --------   -------\n";
}

void print_row(const char* label, double ns, double baseline_ns) {
    double speedup = baseline_ns / ns;
    std::printf("  %-20s %8.2f   %6.2fx\n", label, ns, speedup);
}

// ---------------------------------------------------------------------------
// Hash-only microbench: time FNV-1a vs the production fast_hash32 directly,
// with no table lookup involved, so the comparison isolates JUST the hash cost.
// fast_hash32 is the intern pool's own (fast_hash.h, inline), so both compile
// into this TU and the comparison is apples-to-apples.
// ---------------------------------------------------------------------------
namespace hash_bench {

inline uint32_t fnv1a_ref(const char* s, size_t len) {
    uint32_t h = 0x811C9DC5u;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint8_t>(s[i]);
        h *= 0x01000193u;
    }
    return h;
}

template <typename HashFn>
double bench_hash(const std::vector<std::string>& corpus,
                  HashFn&& fn, int warmup, int iters) {
    auto one_iter = [&]() -> double {
        uint32_t sunk = 0;
        auto t0 = high_resolution_clock::now();
        for (int it = 0; it < iters; ++it) {
            for (const auto& s : corpus) {
                sunk ^= fn(s.data(), s.size());
            }
        }
        auto t1 = high_resolution_clock::now();
        g_sink ^= sunk;
        return (double)duration_cast<nanoseconds>(t1 - t0).count() /
               (double)(iters * corpus.size());
    };
    for (int w = 0; w < warmup; ++w) (void)one_iter();
    double best = 1e30;
    for (int i = 0; i < 5; ++i) {
        double v = one_iter();
        if (v < best) best = v;
    }
    return best;
}

} // namespace hash_bench

} // namespace

// ============================================================================
// Benchmarks
// ============================================================================

TEST_CASE("Intern benchmark — warm hit (identifier mix)", "[.benchmark][intern]") {
    // A modest set of identifiers repeatedly looked up in random order.
    // Models a parser re-seeing the same variable names many times.
    constexpr size_t CORPUS_SIZE = 200;
    constexpr size_t ORDER_LEN = 100000;
    constexpr int WARMUP = 2;
    constexpr int ITERS = 5;

    auto corpus = make_corpus(CORPUS_SIZE, 0xC0FFEEULL);
    auto order = make_access_order(ORDER_LEN, CORPUS_SIZE, 0xABBA1234ULL);

    // Legacy is the baseline; production should show speedup > 1.
    double nsMtx = bench_lookup<ISymbolMtx>(corpus, order, WARMUP, ITERS);
    double nsLF  = bench_lookup<ISymbol>(corpus, order, WARMUP, ITERS);

    print_header("Warm hit (200 strings, 100k random lookups)");
    print_row("ISymbolMtx (legacy)", nsMtx, nsMtx);
    print_row("ISymbol (lock-free)", nsLF, nsMtx);

    REQUIRE(nsMtx > 0);
    REQUIRE(nsLF > 0);
}

TEST_CASE("Intern benchmark — keyword-biased hit", "[.benchmark][intern]") {
    // The 32 most common identifiers, looked up repeatedly. Models the
    // keyword/common-name portion of a real token stream (~60-80% of calls).
    std::vector<std::string> corpus;
    for (size_t i = 0; i < k_num_keywords; ++i) {
        corpus.emplace_back(k_keywords[i]);
    }
    auto order = make_access_order(500000, k_num_keywords, 0xFEEDBEEFULL);

    double nsMtx = bench_lookup<ISymbolMtx>(corpus, order, /*warmup*/2, /*iters*/5);
    double nsLF  = bench_lookup<ISymbol>(corpus, order, /*warmup*/2, /*iters*/5);

    print_header("Keyword hit (32 strings, 500k random lookups)");
    print_row("ISymbolMtx (legacy)", nsMtx, nsMtx);
    print_row("ISymbol (lock-free)", nsLF, nsMtx);

    REQUIRE(nsMtx > 0);
    REQUIRE(nsLF > 0);
}

TEST_CASE("Intern benchmark — cold fill (all misses)", "[.benchmark][intern]") {
    // Each impl inserts a fresh batch of unique strings. Uses disjoint
    // prefixes so the two runs don't collide in their respective pools.
    constexpr size_t N = 20000;
    auto corpusMtx = make_unique_corpus(N, "colM_");
    auto corpusLF  = make_unique_corpus(N, "colL_");

    double nsMtx = bench_fill<ISymbolMtx>(corpusMtx);
    double nsLF  = bench_fill<ISymbol>(corpusLF);

    print_header("Cold fill (20k unique strings — all misses)");
    print_row("ISymbolMtx (legacy)", nsMtx, nsMtx);
    print_row("ISymbol (lock-free)", nsLF, nsMtx);

    REQUIRE(nsMtx > 0);
    REQUIRE(nsLF > 0);
}

TEST_CASE("Intern benchmark — mixed 90% hit / 10% miss", "[.benchmark][intern]") {
    // Warm a hot set, then drive a schedule that mostly hits the warm set
    // with occasional unique strings interleaved. Steady-state parsing.
    constexpr size_t HOT_SIZE = 256;
    constexpr size_t TOTAL_CALLS = 100000;
    constexpr int MISS_PCT = 10;

    auto hot = make_corpus(HOT_SIZE, 0xDEADBEEFULL);

    // Two disjoint unique pools so each impl gets its own fresh misses.
    auto uniqMtx = make_unique_corpus(TOTAL_CALLS, "mxM_");
    auto uniqLF  = make_unique_corpus(TOTAL_CALLS, "mxL_");
    auto order = make_access_order(TOTAL_CALLS, HOT_SIZE, 0x5555AAAAULL);

    // Mark a deterministic set of positions as "miss" slots.
    std::vector<uint8_t> miss_flag(TOTAL_CALLS, 0);
    std::mt19937_64 mr(0x12345678ULL);
    for (size_t i = 0; i < TOTAL_CALLS; ++i) {
        if ((mr() % 100) < (uint64_t)MISS_PCT) miss_flag[i] = 1;
    }

    // Warm both pools with the hot set.
    for (const auto& s : hot) {
        g_sink ^= ISymbolMtx::intern(s.c_str(), s.size()).index();
        g_sink ^= ISymbol::intern(s.c_str(), s.size()).index();
    }

    // --- Legacy (ISymbolMtx) ---
    auto t0 = high_resolution_clock::now();
    for (size_t i = 0; i < TOTAL_CALLS; ++i) {
        if (miss_flag[i]) {
            const auto& s = uniqMtx[i];
            g_sink ^= ISymbolMtx::intern(s.c_str(), s.size()).index();
        } else {
            const auto& s = hot[order[i]];
            g_sink ^= ISymbolMtx::intern(s.c_str(), s.size()).index();
        }
    }
    auto t1 = high_resolution_clock::now();
    double nsMtx =
        (double)duration_cast<nanoseconds>(t1 - t0).count() / (double)TOTAL_CALLS;

    // --- Lock-free (ISymbol) ---
    auto t2 = high_resolution_clock::now();
    for (size_t i = 0; i < TOTAL_CALLS; ++i) {
        if (miss_flag[i]) {
            const auto& s = uniqLF[i];
            g_sink ^= ISymbol::intern(s.c_str(), s.size()).index();
        } else {
            const auto& s = hot[order[i]];
            g_sink ^= ISymbol::intern(s.c_str(), s.size()).index();
        }
    }
    auto t3 = high_resolution_clock::now();
    double nsLF =
        (double)duration_cast<nanoseconds>(t3 - t2).count() / (double)TOTAL_CALLS;

    print_header("Mixed 90% hit / 10% miss (100k calls)");
    print_row("ISymbolMtx (legacy)", nsMtx, nsMtx);
    print_row("ISymbol (lock-free)", nsLF, nsMtx);

    REQUIRE(nsMtx > 0);
    REQUIRE(nsLF > 0);
}

// ============================================================================
// Hash A/B -- FNV-1a vs fast_hash32 (no table involvement). Confirms whether
// the short-key hash actually beats FNV on the corpora the intern pool
// sees in practice.
// ============================================================================

// FNV-1a against fast_hash32 over `corpus`, `iters` timed passes each, printed under `title`
// per call and per byte.
static void compareHashes(const char* title, const std::vector<std::string>& corpus, int iters) {
    double fnv  = hash_bench::bench_hash(corpus, hash_bench::fnv1a_ref, /*warmup*/3, iters);
    double fast = hash_bench::bench_hash(corpus, fast_hash32, /*warmup*/3, iters);
    size_t bytes_total = 0;
    for (const auto& s : corpus) bytes_total += s.size();
    double avg_len = (double)bytes_total / (double)corpus.size();

    std::printf("\n=== Hash A/B (%s, avg len %.2f) ===\n", title, avg_len);
    std::printf("  %-20s %10s %10s\n", "hash", "ns/call", "ns/byte");
    std::printf("  %-20s %10.3f %10.3f\n", "FNV-1a (old)",  fnv,  fnv  / avg_len);
    std::printf("  %-20s %10.3f %10.3f  (%.2fx)\n", "fast_hash32 (new)",
                fast, fast / avg_len, fnv / fast);
    REQUIRE(fnv > 0);
    REQUIRE(fast > 0);
}

TEST_CASE("Hash benchmark — FNV-1a vs fast_hash32 (identifier mix)",
          "[.benchmark][intern][hash]") {
    compareHashes("identifier mix", make_corpus(/*count=*/2000, 0xDEADBEEFULL), 200);
}

TEST_CASE("Hash benchmark — FNV-1a vs fast_hash32 (keyword-biased)",
          "[.benchmark][intern][hash]") {
    std::vector<std::string> corpus;
    for (size_t i = 0; i < k_num_keywords; ++i) corpus.emplace_back(k_keywords[i]);
    compareHashes("keyword-biased", corpus, 2000);
}

TEST_CASE("Hash benchmark — FNV-1a vs fast_hash32 (long strings 32-64 ch)",
          "[.benchmark][intern][hash]") {
    std::mt19937_64 rng(0x9999ULL);
    std::uniform_int_distribution<int> len_dist(32, 64);
    static constexpr char alpha[] =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
    std::vector<std::string> corpus;
    for (int i = 0; i < 2000; ++i) {
        std::string s;
        int len = len_dist(rng);
        s.resize(len);
        for (int j = 0; j < len; ++j) s[j] = alpha[rng() % (sizeof(alpha) - 1)];
        corpus.push_back(std::move(s));
    }
    compareHashes("long strings", corpus, 200);
}
