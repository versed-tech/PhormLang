// walkcond.cpp -- twin of walkcond.phorm. See there for why this pair exists.
//
// Kept in lockstep with walkcond.phorm: same constants, same two functions in the
// same order, same statements inside them. The whole value of this pair is that
// the ONLY difference between the two functions is where the bound is evaluated,
// and the only difference between the two files is the language.
#include "omap.hpp"

#include <cstdio>

namespace {

constexpr size_t TREE_LEN = 4096;
// Coprime with TREE_LEN, so the build order is scrambled and splits go both ways.
constexpr size_t BUILD_STRIDE = 1237;

void build(pstd::omap<int, int>* m) {
    for (size_t i = 0; i < TREE_LEN; ++i) {
        int k = static_cast<int>((i * BUILD_STRIDE) % TREE_LEN);
        pstd::set(*m, k, k * 3);
    }
}

// Bound HOISTED into a local. Measured at 1.10x vs gcc -O2.
size_t walk_hoisted(pstd::omap<int, int>* m) {
    size_t walked = 0;
    auto itr = pstd::begin(*m);
    auto stop = pstd::end(*m);
    while (itr != stop) {
        walked += static_cast<size_t>(pstd::key(itr))
                + static_cast<size_t>(*pstd::value(itr));
        pstd::advance(&itr);
    }
    return walked;
}

// Bound left IN THE CONDITION. Measured at 7.42x vs gcc -O2.
size_t walk_cond(pstd::omap<int, int>* m) {
    size_t walked = 0;
    auto itr = pstd::begin(*m);
    while (itr != pstd::end(*m)) {
        walked += static_cast<size_t>(pstd::key(itr))
                + static_cast<size_t>(*pstd::value(itr));
        pstd::advance(&itr);
    }
    return walked;
}

}  // namespace

int main() {
    pstd::omap<int, int> m;
    build(&m);
    size_t a = walk_hoisted(&m);
    size_t b = walk_cond(&m);
    std::printf("hoisted %zu cond %zu\n", a, b);
    return a == b ? 0 : 1;
}
