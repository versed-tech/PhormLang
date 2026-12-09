// walkoset.cpp -- twin of walkoset.phorm. See there for why this pair exists: the
// question is what gcc gains on the oset `while` form that it loses on the `for` form.
//
// Kept in lockstep with walkoset.phorm: same constants, same four functions in the
// same order, same statements inside them.
#include "oset.hpp"
#include "timer.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr size_t TREE_LEN = 4096;
// Coprime with TREE_LEN, so the build order is scrambled and splits go both ways.
constexpr size_t BUILD_STRIDE = 1237;

void build(pstd::oset<int>* s) {
    for (size_t i = 0; i < TREE_LEN; ++i) {
        pstd::add(*s, static_cast<int>((i * BUILD_STRIDE) % TREE_LEN));
    }
}

// while + sentinel hoisted. THE FAST ONE FOR GCC (47,563 us).
size_t walk_while(pstd::oset<int>* s) {
    size_t walked = 0;
    auto itr = pstd::begin(*s);
    auto stop = pstd::end(*s);
    while (itr != stop) {
        walked += static_cast<size_t>(pstd::elem(itr));
        pstd::advance(&itr);
    }
    return walked;
}

// while + sentinel in the condition.
size_t walk_while_cond(pstd::oset<int>* s) {
    size_t walked = 0;
    auto itr = pstd::begin(*s);
    while (itr != pstd::end(*s)) {
        walked += static_cast<size_t>(pstd::elem(itr));
        pstd::advance(&itr);
    }
    return walked;
}

// C-style for + sentinel hoisted. THE SLOW ONE FOR GCC (74,408 us).
size_t walk_for(pstd::oset<int>* s) {
    size_t walked = 0;
    auto stop = pstd::end(*s);
    for (auto itr = pstd::begin(*s); itr != stop; pstd::advance(&itr)) {
        walked += static_cast<size_t>(pstd::elem(itr));
    }
    return walked;
}

// C-style for + sentinel in the condition.
size_t walk_for_cond(pstd::oset<int>* s) {
    size_t walked = 0;
    for (auto itr = pstd::begin(*s); itr != pstd::end(*s); pstd::advance(&itr)) {
        walked += static_cast<size_t>(pstd::elem(itr));
    }
    return walked;
}

using pbench::us_since;

}  // namespace

// argv[1] = iters, argv[2] = order (0 = while first, 1 = for first). The ORDER knob
// is the point: the corpus runs these rows in a fixed sequence inside one process, so
// a difference between two identically-compiled loops could be ordering rather than
// code. Running both orders separates them.
int main(int argc, char** argv) {
    size_t iters = 200;
    int order = 0;
    if (argc > 1) { long v = std::strtol(argv[1], nullptr, 10); if (v > 0) iters = (size_t)v; }
    if (argc > 2) { order = (int)std::strtol(argv[2], nullptr, 10); }

    pstd::oset<int> s;
    build(&s);

    size_t a = 0, c = 0;
    double usWhile = 0, usFor = 0;

    if (order == 0) {
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < iters; ++i) a += walk_while(&s);
        usWhile = us_since(t0);
        auto t1 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < iters; ++i) c += walk_for(&s);
        usFor = us_since(t1);
    } else {
        auto t1 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < iters; ++i) c += walk_for(&s);
        usFor = us_since(t1);
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < iters; ++i) a += walk_while(&s);
        usWhile = us_since(t0);
    }

    std::printf("order=%d while %.1f us   for %.1f us   (sums %zu %zu)\n",
                order, usWhile, usFor, a, c);
    return a == c ? 0 : 1;
}
