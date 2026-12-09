// exercise_omap.hpp -- the ONE C++ omap exerciser body, the twin of exercise_omap.phorm.
//
// TAKES THE KEYS AS AN ARRAY plus two value exemplars: K needs ordering and need not support
// arithmetic, while V needs nothing at all, so the two are supplied differently. Members are
// keys[0..63]; keys[64] is the ABSENT one, which `get` then inserts.
//
// IT EXERCISES lower_bound, which is the operation an ordered map exists for and the one oset
// has no counterpart to. Counting the entries from `lower_bound(keys[32])` to the end is an
// ordinary count, so it stays an oracle term.
//
// THE SEQUENCE IS BUILT TO BE PREDICTABLE IN CLOSED FORM. Every term is a length, a flag or a
// count -- never a node count or tree depth, which are shape artifacts. With 64 members the
// body must return
//
//     exercise_omap(keys, v1, v2) == 686
//
// for EVERY K and V, derived in README.md.
//
// Kept in lockstep with exercise_omap.phorm: same operations, same order.

#pragma once

#include "omap.hpp"

#include <cstddef>

namespace pbench {

// 64 members against an order-10 B-tree is several levels deep, so splits happen and the
// delete pass drives borrowing and merging rather than just leaf shifts.
inline constexpr size_t OMAP_N = 64;
// Coprime with 64, so the scrambled insert order visits every key exactly once.
inline constexpr size_t OMAP_STRIDE = 23;
// Where the lower_bound probe starts; the tail from here is OMAP_N - OMAP_MID + 1 entries
// once the absent key has been inserted.
inline constexpr size_t OMAP_MID = 32;

template <class K, class V>
size_t exercise_omap(const pstd::Array<K>& keys, V v1, V v2) {
    size_t acc = 0;

    pstd::omap<K, V> m;
    acc += pstd::len(m);                                   // 0
    if (pstd::empty(m)) { acc += 1; }                      // +1

    for (size_t i = 0; i < OMAP_N; ++i) {
        pstd::set(m, keys.ptr[(i * OMAP_STRIDE) % OMAP_N], v1);
    }
    acc += pstd::len(m);                                   // +64

    // Re-setting an existing key updates in place: the count must NOT move.
    pstd::set(m, keys.ptr[0], v2);
    acc += pstd::len(m);                                   // +64

    if (pstd::contains(m, keys.ptr[0])) { acc += 1; }              // +1
    if (!pstd::contains(m, keys.ptr[OMAP_N])) { acc += 1; }        // +1

    V out{};
    if (pstd::try_get(m, keys.ptr[0], &out)) { acc += 1; }             // +1
    if (!pstd::try_get(m, keys.ptr[OMAP_N], &out)) { acc += 1; }       // +1

    // `get` on a miss INSERTS a default, which is why try_get exists for query-only access.
    V* g = pstd::get(m, keys.ptr[OMAP_N]);
    (void)g;
    acc += pstd::len(m);                                   // +65

    // The ordered walk IS the B-tree's correctness property, so both its length and its
    // orderedness are folded in.
    size_t seen = 0;
    size_t in_order = 0;
    bool have_prev = false;
    K prev{};
    // `stop` is HOISTED into a named local, matching exercise_omap.phorm. The shape is not
    // cosmetic: end() in the condition hands the optimizer a fresh dead temporary per
    // iteration, which it scalarizes and folds the comparison against, while a named local is
    // an addressable object it must first prove invariant. Measured on gcc, the two forms get
    // different codegen, so the in-condition version would compare C++'s easier problem
    // against Phorm's harder one. run_omap_tu measures BOTH shapes on both sides on purpose;
    // here, where the row is lifecycle and not codegen evidence, only fidelity is wanted.
    auto it = pstd::begin(m);
    auto stop = pstd::end(m);
    while (it != stop) {
        K k = pstd::key(it);
        if (have_prev && prev < k) { in_order += 1; }
        prev = k;
        have_prev = true;
        seen += 1;
        pstd::advance(&it);
    }
    acc += seen;                                           // +65
    acc += in_order;                                       // +64

    acc += pstd::len(pstd::keys(m));                       // +65
    acc += pstd::len(pstd::values(m));                     // +65

    pstd::omap<K, V> cp = m;                               // deep copy of the whole tree
    acc += pstd::len(cp);                                  // +65

    // The ordered query oset cannot do: everything from keys[32] upward, which after the
    // absent key's insertion is 33 entries.
    size_t tail = 0;
    // Reuses the `stop` above rather than calling end() again, which is what
    // exercise_omap.phorm does.
    auto lb = pstd::lower_bound(m, keys.ptr[OMAP_MID]);
    while (lb != stop) {
        tail += 1;
        pstd::advance(&lb);
    }
    acc += tail;                                           // +33

    // Remove every even-indexed member. At this size that drives borrowing and merging.
    size_t removed = 0;
    for (size_t i = 0; i < OMAP_N; i += 2) {
        if (pstd::remove(m, keys.ptr[i])) { removed += 1; }
    }
    acc += removed;                                        // +32
    acc += pstd::len(m);                                   // +33

    // The copy must be untouched by the removals.
    acc += pstd::len(cp);                                  // +65

    pstd::clear(m);
    if (pstd::empty(m)) { acc += 1; }                      // +1
    acc += pstd::len(m);                                   // +0

    return acc;                                            // 686
}

}  // namespace pbench
