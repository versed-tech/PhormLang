// lookupuset.cpp -- twin of lookupuset.phorm. See there for why this pair exists: the
// uset lookup rows of run_uset_tu, as named functions the comparison tools can address.
//
// Kept in lockstep with lookupuset.phorm AND with run_uset_tu's two rows: same
// constants, same set construction, same statements in each loop.
#include "timer.hpp"
#include "uset.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

// The lookups must stay functions for codegen_compare and the ladder to address them:
// with one caller each, gcc and clang both inline them into main. NOINLINE must hold on
// all three bench compilers, and clang defines _MSC_VER under clang-cl, so test __clang__
// first.
#if defined(_MSC_VER) && !defined(__clang__)
#  define NOINLINE __declspec(noinline)
#else
#  define NOINLINE __attribute__((noinline))
#endif

namespace {

constexpr size_t SET_LEN = 4096;
// Far outside the populated range, so every probe is a genuine miss.
constexpr int MISS_BASE = 1000000;

void build(pstd::uset<int>& s) {
    pstd::reserve(s, SET_LEN * 2);
    for (size_t i = 0; i < SET_LEN; ++i) pstd::add(s, static_cast<int>(i));
}

NOINLINE size_t lookup_hit(const pstd::uset<int>& s) {
    size_t hits = 0;
    for (size_t i = 0; i < SET_LEN; ++i) {
        if (pstd::contains(s, static_cast<int>(i))) ++hits;
    }
    return hits;
}

NOINLINE size_t lookup_miss(const pstd::uset<int>& s) {
    size_t misses = 0;
    for (size_t i = 0; i < SET_LEN; ++i) {
        if (!pstd::contains(s, MISS_BASE + static_cast<int>(i))) ++misses;
    }
    return misses;
}

using pbench::us_since;

}  // namespace

// argv[1] = iters.
int main(int argc, char** argv) {
    size_t iters = 200;
    if (argc > 1) { long v = std::strtol(argv[1], nullptr, 10); if (v > 0) iters = (size_t)v; }

    pstd::uset<int> s;
    build(s);

    size_t hits = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < iters; ++it) hits += lookup_hit(s);
    double usHit = us_since(t0);

    size_t misses = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < iters; ++it) misses += lookup_miss(s);
    double usMiss = us_since(t1);

    std::printf("hit %.1f us   miss %.1f us   (sums %zu %zu)\n", usHit, usMiss, hits, misses);
    return hits == misses ? 0 : 1;
}
