// exercise_umap.hpp -- the ONE C++ umap exerciser body, the twin of exercise_umap.phorm.
// Same contract as exercise.hpp, exercise_deque.hpp, exercise_small_array.hpp and
// exercise_bitset.hpp.
//
// WHY AN EXERCISER AT ALL: a C++ header instantiates nothing on its own, so the C++ side has
// to reach the same API surface for the same type arguments or the comparison is parsing
// against instantiation. Every entry point is called for that reason, not for coverage.
//
// THE RUNGS ARE KEY/VALUE PAIRS, which is what this container adds to the corpus. The other
// four vary one element type (or, for bitset, N); a map has two independent type parameters,
// and the interesting axis is their COMBINATION -- a scalar value, a trivial aggregate, and
// an owning value all behave differently in the bucket array, and the key type independently
// selects a `hash` overload.
//
// K IS RESTRICTED TO INTEGER TYPES, and that is a property of the port rather than of the
// container: hash.hpp has no string overload, so a string key cannot be exercised on either
// side. Keys are generated as
// `k0 + K(i)` from the caller's key exemplar for that reason.
//
// THE SEQUENCE IS BUILT TO BE PREDICTABLE IN CLOSED FORM. Every term folded into `acc` is a
// length, a flag or a count -- never a bucket-array capacity, which is a growth-policy
// artifact, and never anything address-derived. With N = 64 the body must return
//
//     exercise_umap<K, V>() == 396
//
// for EVERY K and V, derived in README.md. Two runs agreeing proves the two ports match each
// other; only the predicted value proves either is right.
//
// Kept in lockstep with exercise_umap.phorm: same operations, same order.

#pragma once

#include "umap.hpp"

#include <cstddef>

namespace pbench {

// 64 entries is enough to force several growths (min capacity 16, 75% load factor) and so to
// exercise rehash and Robin Hood displacement, while staying small enough that the whole
// sequence is countable by hand.
inline constexpr size_t UMAP_N = 64;
// Outside 0..UMAP_N-1, and ODD so the even-key removal pass below leaves it in place.
inline constexpr size_t UMAP_ABSENT = 1001;

// TAKES A KEY EXEMPLAR `k0` rather than naming K explicitly, matching `exercise` and
// `exercise_deque`, which take value exemplars. Keys are `k0 + K(i)`, so the exemplar fixes
// where the key range starts.
//
// Keeping the same signature on both sides is what makes them twins. The exemplar is kept
// for consistency with the other exercisers, not out of necessity.
template <class K, class V>
size_t exercise_umap(K k0, V v1, V v2) {
    size_t acc = 0;

    pstd::umap<K, V> m;
    acc += pstd::len(m);                                   // 0
    if (pstd::empty(m)) { acc += 1; }                      // +1

    for (size_t i = 0; i < UMAP_N; ++i) {
        pstd::set(m, static_cast<K>(k0 + static_cast<K>(i)), v1);
    }
    acc += pstd::len(m);                                   // +64

    if (pstd::contains(m, k0)) { acc += 1; }                                  // +1
    if (!pstd::contains(m, static_cast<K>(k0 + static_cast<K>(UMAP_ABSENT)))) { acc += 1; }  // +1

    // Overwrite an existing key: the count must NOT move.
    pstd::set(m, k0, v2);
    acc += pstd::len(m);                                   // +64

    V out{};
    if (pstd::try_get(m, k0, &out)) { acc += 1; }                             // +1
    if (!pstd::try_get(m, static_cast<K>(k0 + static_cast<K>(UMAP_ABSENT)), &out)) { acc += 1; }  // +1

    // `get` on a miss INSERTS a default, which is the documented STL-like behaviour and the
    // reason try_get exists for query-only access.
    V* g = pstd::get(m, static_cast<K>(k0 + static_cast<K>(UMAP_ABSENT)));
    (void)g;
    acc += pstd::len(m);                                   // +65

    // Remove every even key. Backward-shift deletion has to keep every surviving probe path
    // intact, which the reads after this depend on.
    size_t removed = 0;
    for (size_t i = 0; i < UMAP_N; i += 2) {
        if (pstd::remove(m, static_cast<K>(k0 + static_cast<K>(i)))) { removed += 1; }
    }
    acc += removed;                                        // +32
    acc += pstd::len(m);                                   // +33

    acc += pstd::len(pstd::keys(m));                       // +33
    acc += pstd::len(pstd::values(m));                     // +33

    pstd::umap<K, V> cp = m;                               // deep copy, layout preserved
    acc += pstd::len(cp);                                  // +33

    size_t seen = 0;
    // `stop` HOISTED, matching exercise_umap.phorm -- see exercise_omap.hpp for why the two
    // loop shapes are not interchangeable to an optimizer.
    auto it = pstd::begin(m);
    auto stop = pstd::end(m);
    while (it != stop) { seen += 1; pstd::advance(&it); }
    acc += seen;                                           // +33

    pstd::clear(m);
    if (pstd::empty(m)) { acc += 1; }                      // +1
    acc += pstd::len(m);                                   // +0

    return acc;                                            // 396
}

}  // namespace pbench
