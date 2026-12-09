// advinline.cpp -- twin of advinline.phorm. See there for why this pair exists: the one
// variable is the EXPLICIT INLINE REQUEST, varied on both sides, because oset.hpp marks
// `advance` inline and oset.phorm splits it instead.
//
// `adv_auto` is unmarked, so gcc judges it by max-inline-insns-auto (15); `adv_inline`
// carries the keyword, which moves it to max-inline-insns-single (70). Both bodies are
// oset.hpp's `advance`, unchanged.
//
// TWO CALL SITES PER VARIANT because -finline-functions-called-once (on from -O1)
// inlines a once-called function whatever the budget says, which would make the `auto`
// arm measure nothing. The decoy has a different body so -fipa-icf cannot alias it onto
// the walk.
//
// Kept in lockstep with advinline.phorm: same constants, same functions in the same
// order, same statements inside them.
#include "oset.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr size_t TREE_LEN = 4096;
constexpr size_t BUILD_STRIDE = 1237;

void adv_auto(pstd::OSetIter<int>* it) {
    size_t d = it->depth - 1;
    pstd::OSetNode<int>* node = it->stack[d];
    size_t idx = it->indices[d];
    if (node->is_leaf == 0) {
        it->indices[d] = idx + 1;
        pstd::OSetNode<int>* child = node->children[idx + 1];
        while (true) {
            it->stack[it->depth] = child;
            it->indices[it->depth] = 0;
            it->depth = it->depth + 1;
            if (child->is_leaf != 0) { break; }
            child = child->children[0];
        }
        return;
    }
    ++idx;
    if (idx < node->num_keys) { it->indices[d] = idx; return; }
    it->depth = it->depth - 1;
    while (it->depth > 0) {
        d = it->depth - 1;
        node = it->stack[d];
        idx = it->indices[d];
        if (idx < node->num_keys) { return; }
        it->depth = it->depth - 1;
    }
}

inline void adv_inline(pstd::OSetIter<int>* it) {
    size_t d = it->depth - 1;
    pstd::OSetNode<int>* node = it->stack[d];
    size_t idx = it->indices[d];
    if (node->is_leaf == 0) {
        it->indices[d] = idx + 1;
        pstd::OSetNode<int>* child = node->children[idx + 1];
        while (true) {
            it->stack[it->depth] = child;
            it->indices[it->depth] = 0;
            it->depth = it->depth + 1;
            if (child->is_leaf != 0) { break; }
            child = child->children[0];
        }
        return;
    }
    ++idx;
    if (idx < node->num_keys) { it->indices[d] = idx; return; }
    it->depth = it->depth - 1;
    while (it->depth > 0) {
        d = it->depth - 1;
        node = it->stack[d];
        idx = it->indices[d];
        if (idx < node->num_keys) { return; }
        it->depth = it->depth - 1;
    }
}

size_t walk_auto(pstd::oset<int>* s) {
    size_t walked = 0;
    pstd::OSetIter<int> itr = pstd::begin(*s);
    while (itr.depth != 0) {
        // Reads through the STACK, not `elem` -- see advinline.phorm for the full note:
        // these hand-written advance copies maintain stack/indices/depth only, while `elem`
        // reads oset.hpp's denormalised `{node, pos}`, and using it reported a checksum of
        // 0 on both sides.
        size_t d = itr.depth - 1;
        walked += static_cast<size_t>(itr.stack[d]->keys[itr.indices[d]]);
        adv_auto(&itr);
    }
    return walked;
}

size_t walk_inline(pstd::oset<int>* s) {
    size_t walked = 0;
    pstd::OSetIter<int> itr = pstd::begin(*s);
    while (itr.depth != 0) {
        // Reads through the STACK, not `elem` -- see advinline.phorm for the full note:
        // these hand-written advance copies maintain stack/indices/depth only, while `elem`
        // reads oset.hpp's denormalised `{node, pos}`, and using it reported a checksum of
        // 0 on both sides.
        size_t d = itr.depth - 1;
        walked += static_cast<size_t>(itr.stack[d]->keys[itr.indices[d]]);
        adv_inline(&itr);
    }
    return walked;
}

size_t decoy_auto(pstd::oset<int>* s, size_t k) {
    size_t acc = 1;
    size_t n = 0;
    pstd::OSetIter<int> itr = pstd::begin(*s);
    while (itr.depth != 0 && n < k) {
        size_t d = itr.depth - 1;
        acc = acc * 3 + static_cast<size_t>(itr.stack[d]->keys[itr.indices[d]]);
        adv_auto(&itr);
        n += 1;
    }
    return acc;
}

size_t decoy_inline(pstd::oset<int>* s, size_t k) {
    size_t acc = 1;
    size_t n = 0;
    pstd::OSetIter<int> itr = pstd::begin(*s);
    while (itr.depth != 0 && n < k) {
        size_t d = itr.depth - 1;
        acc = acc * 3 + static_cast<size_t>(itr.stack[d]->keys[itr.indices[d]]);
        adv_inline(&itr);
        n += 1;
    }
    return acc;
}

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

} // namespace

int main(int argc, char** argv) {
    size_t iters = 4000;
    int rounds = 10;
    if (argc > 1) { int v = std::atoi(argv[1]); if (v > 0) iters = static_cast<size_t>(v); }
    if (argc > 2) { int v = std::atoi(argv[2]); if (v > 0) rounds = v; }

    pstd::oset<int> s;
    for (size_t i = 0; i < TREE_LEN; ++i)
        pstd::add(s, static_cast<int>((i * BUILD_STRIDE) % TREE_LEN));

    size_t ca = walk_auto(&s);
    size_t ci = walk_inline(&s);
    std::printf("CHECKSUM auto %zu\n", ca);
    std::printf("CHECKSUM inline %zu\n", ci);

    double bestA = 0.0;
    double bestI = 0.0;
    size_t sink = 0;
    for (int rd = 0; rd < rounds; ++rd) {
        double t0 = now_us();
        for (size_t i = 0; i < iters; ++i) sink += walk_auto(&s);
        double a = now_us() - t0;
        double t1 = now_us();
        for (size_t i = 0; i < iters; ++i) sink += walk_inline(&s);
        double b = now_us() - t1;
        if (rd == 0 || a < bestA) bestA = a;
        if (rd == 0 || b < bestI) bestI = b;
    }
    sink += decoy_auto(&s, 3) + decoy_inline(&s, 3);

    std::printf("BENCHRESULT auto %.1f\n", bestA);
    std::printf("BENCHRESULT inline %.1f\n", bestI);
    std::printf("[advinline] inline vs auto: %.4f %%  (sink %zu)\n",
                (bestI - bestA) / bestA * 100.0, sink);
    return 0;
}
