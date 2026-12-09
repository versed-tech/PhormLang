// pair.hpp -- a C++ port of scripts/modules/pair.phorm, for compile-time and codegen
// comparison. Dependency of umap/omap; ported for that reason.
//
// Port of the PHORM SOURCE SHAPE: free `makePair`, fields named `first`/`second` (not
// key/value) so a Pair is usable beyond maps. See README.md for the fidelity rule.
//
// DIVERGENCE 12 (README.md): ONLY THE TYPE IS PORTED, NOT THE `{}` MAP-LITERAL SIGIL.
// pair.phorm's second half is a `#literal {}` handler -- a compile-time macro that re-splits
// a brace body into top-level entries and key/value halves (respecting bracket nesting,
// string/char/backtick literals and ternary `? :` pairing) and emits a buffer of `makePair`
// calls for a umap/omap converting constructor to lift.
//
// That is COMPILE-TIME SYNTAX MACHINERY, not container code, and C++ has no user-extensible
// equivalent: the nearest thing, `std::initializer_list`, is a language feature rather than
// something a library writes. There is nothing to port it TO, so porting it would mean
// inventing a C++-side design the Phorm source does not have -- the opposite of the fidelity
// rule.
//
// The consequence for the corpus is stated so it is not mistaken for an oversight: the umap
// exercisers build their maps with `set()` calls on BOTH sides rather than from a literal, so
// the two languages do the same work. A Phorm-only map literal would charge the Phorm column
// for a macro expansion the C++ column never pays, which would be measuring the sigil, not
// the container.

#pragma once

namespace pstd {

// A general-purpose two-element tuple.
template <class K, class V>
struct Pair {
    K first;
    V second;
};

// Construct a Pair, inferring K and V from the arguments.
//
// The Phorm source guards each field with `#if (is_pointer<...>())`, choosing `=@` (rebind
// the pointer slot) over `=` (which auto-derefs on a pointer lvalue and would write THROUGH
// it). C++ assignment to a pointer member is already a rebind, so the guard collapses to one
// line -- the same `#if` -> single-form collapse recorded for small_array's `push`
// (divergence 7), and a translated idiom rather than a behavioural difference.
template <class K, class V>
Pair<K, V> makePair(K k, V v) {
    Pair<K, V> result;
    result.first = k;
    result.second = v;
    return result;
}

}  // namespace pstd
