// bitset.hpp -- C++ port of scripts/modules/bitset.phorm, for COMPILE-TIME comparison.
//
// The first container whose rungs are not element types. A
// bitset has no element type: its only axis is N, and in the fixed-size half N SELECTS THE
// STORAGE TYPE, so each rung instantiates a structurally different struct rather than the
// same struct over a different T. That is the compile-time shape this port adds.
//
// FIDELITY RULE (README): port the PHORM SOURCE SHAPE. So both halves of the module are here
// -- the growing, heap-backed set and the fixed-size inline one -- because a Phorm TU that
// says `import bitset;` pays to parse and typecheck both, and a header that carried only one
// would make the C++ side cheaper for a reason that has nothing to do with the compiler.
//
// THREE DIVERGENCES, none of them optional:
//
// 1. THE NAMES. Phorm has `bitset` and `bitset<N>` as two independent types, overloaded on
//    whether type arguments are present. C++ cannot: a class and a class template cannot
//    share a name in one namespace. The growing set keeps the plain name (it is what the
//    `bitset()` constructors build, so call sites read unchanged) and the fixed one becomes
//    `bitset_n<N>`.
//
// 2. THE STORAGE SELECTION. Phorm writes `#if (N <= 8) u8<1> words; using word = u8;` inside
//    the struct body -- a conditional MEMBER plus a conditional scoped alias. C++17's
//    `if constexpr` cannot do that (it is a statement, not a member declaration), so this is
//    a `std::conditional_t` chain. Same four storage widths, same alias name.
//
// 3. POPCOUNT AND CTZ. Phorm's `bits` module implements both as `#asm` blocks over POPCNT and
//    TZCNT, which has no C++ spelling at all. `<bit>`'s std::popcount and std::countr_zero
//    are the same operations, and critically `countr_zero(uint64_t{0})` is 64 -- the same
//    operand-width answer TZCNT gives, which find_next depends on to step to the next word
//    without a branch. This is why the corpus builds with -std=c++20; see the note
//    in bench/cpp_std_compile.phorm.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include "array.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace pstd {

// One bit per element, so 64 to a word. `idx >> 6` selects the word and `idx & 63` the bit,
// which both compilers turn into a shift and an and rather than a divide.
inline constexpr size_t BITSET_WORD_BITS = 64;
inline constexpr size_t BITSET_SHIFT = 6;
inline constexpr size_t BITSET_MASK = 63;

// "No such bit", matching array's NPOS convention rather than a second sentinel.
inline constexpr size_t BITSET_NPOS = static_cast<size_t>(0) - 1;

// Divergence 3. `countr_zero(0) == 64` is load-bearing, not incidental: a zero word yields the
// operand width, which steps the scans to the next word with no branch of their own.
size_t _bs_popcount(uint64_t x) { return static_cast<size_t>(std::popcount(x)); }
size_t _bs_ctz(uint64_t x) { return static_cast<size_t>(std::countr_zero(x)); }

// =============================================================================================
// bitset -- the growing, heap-backed set
// =============================================================================================

struct bitset {
    // Managed field, so Array's own cleanup frees the block: this type needs no destructor,
    // and copying it deep-copies the words.
    Array<uint64_t> words;
    // The set accepts any index >= bias and stores it at `index - bias`. A compiler's dense
    // ranges rarely start at zero -- vreg numbers, block ids, instruction indices -- and
    // without a bias a set over [10000, 10064) allocates 10064 bits to hold 64.
    size_t bias = 0;

    // Phorm's constructors are free functions named after the type; the lowering is the same
    // hidden receiver, so they become members here (README, "Translated").
    bitset() = default;
    // NOT explicit: Phorm's single-argument constructors are converting constructors, and
    // marking this one explicit would be a C++ safety habit rather than a port of the source.
    bitset(size_t b) : bias(b) {}
};

// --- internals ---

// Words needed to hold `n` bits.
size_t _bs_words_for(size_t n) { return (n + BITSET_MASK) >> BITSET_SHIFT; }

// Grow so word `wi` exists. New words are zero (Array's _grow zero-fills), so a freshly
// reachable index reads as absent, which is the whole contract.
void _bs_ensure_word(bitset* b, size_t wi) {
    if (wi < len(b->words)) { return; }
    size_t need = wi + 1;
    reserve(b->words, need);
    _set_size(b->words, need);
}

// Phorm's `panic` has no C++ equivalent that keeps the contract -- no exceptions, and no
// sensible in-band value -- so this is the same fprintf + abort array.hpp's _bounds_check uses.
[[noreturn]] void _bs_panic(const char* msg) {
    std::fprintf(stderr, "%s\n", msg);
    std::abort();
}

// --- membership ---

bool contains(const bitset* b, size_t idx) {
    if (idx < b->bias) { return false; }
    size_t off = idx - b->bias;
    size_t wi = off >> BITSET_SHIFT;
    if (wi >= len(b->words)) { return false; }
    return ((b->words.ptr[wi] >> (off & BITSET_MASK)) & uint64_t(1)) != 0;
}

// Returns whether the set CHANGED. A fixpoint loop -- which is most of what a bitset is for --
// needs that answer and would otherwise recompute it with a contains call per insertion.
bool add(bitset* b, size_t idx) {
    if (idx < b->bias) { _bs_panic("bitset add: index below the set's bias"); }
    size_t off = idx - b->bias;
    size_t wi = off >> BITSET_SHIFT;
    _bs_ensure_word(b, wi);
    uint64_t bit = uint64_t(1) << (off & BITSET_MASK);
    uint64_t old = b->words.ptr[wi];
    if ((old & bit) != 0) { return false; }
    b->words.ptr[wi] = old | bit;
    return true;
}

bool remove(bitset* b, size_t idx) {
    if (idx < b->bias) { return false; }
    size_t off = idx - b->bias;
    size_t wi = off >> BITSET_SHIFT;
    if (wi >= len(b->words)) { return false; }
    uint64_t bit = uint64_t(1) << (off & BITSET_MASK);
    uint64_t old = b->words.ptr[wi];
    if ((old & bit) == 0) { return false; }
    b->words.ptr[wi] = old & (~bit);
    return true;
}

// Toggle, returning the NEW state -- the useful half, since a caller flipping a bit almost
// always wants to know which way it went.
bool flip(bitset* b, size_t idx) {
    if (idx < b->bias) { _bs_panic("bitset flip: index below the set's bias"); }
    size_t off = idx - b->bias;
    size_t wi = off >> BITSET_SHIFT;
    _bs_ensure_word(b, wi);
    uint64_t bit = uint64_t(1) << (off & BITSET_MASK);
    uint64_t nw = b->words.ptr[wi] ^ bit;
    b->words.ptr[wi] = nw;
    return (nw & bit) != 0;
}

// --- size ---

// The number of MEMBERS, not the bit capacity (that is capacity_bits). One POPCNT per word
// rather than a loop over bits.
size_t len(const bitset* b) {
    size_t n = len(b->words);
    size_t total = 0;
    for (size_t i = 0; i < n; ++i) { total += _bs_popcount(b->words.ptr[i]); }
    return total;
}

bool empty(const bitset* b) {
    size_t n = len(b->words);
    for (size_t i = 0; i < n; ++i) {
        if (b->words.ptr[i] != 0) { return false; }
    }
    return true;
}

// How many bits are addressable without growing. Distinct from len, and named so the two
// cannot be confused at a call site.
size_t capacity_bits(const bitset* b) { return len(b->words) * BITSET_WORD_BITS; }

size_t bias_of(const bitset* b) { return b->bias; }

// Empties the set, keeping the block. Zeroing the words is what makes this O(words) rather
// than O(members).
void clear(bitset* b) {
    size_t n = len(b->words);
    for (size_t i = 0; i < n; ++i) { b->words.ptr[i] = uint64_t(0); }
}

// Make `idx` storable without adding it, for a caller that knows the range up front and would
// rather not grow inside its loop.
void reserve_bits(bitset* b, size_t bit_count) {
    if (bit_count == 0) { return; }
    _bs_ensure_word(b, _bs_words_for(bit_count) - 1);
}

// --- scanning ---
//
// The reason to reach for this type over a hash set. Both walk WORDS: a zero word is 64
// absentees skipped by one compare, and a non-zero one resolves to its lowest member by a
// single TZCNT.

size_t find_first(const bitset* b) {
    size_t n = len(b->words);
    for (size_t i = 0; i < n; ++i) {
        uint64_t w = b->words.ptr[i];
        if (w != 0) { return b->bias + (i << BITSET_SHIFT) + _bs_ctz(w); }
    }
    return BITSET_NPOS;
}

// The smallest member strictly greater than `after`. Takes the PREVIOUS index rather than a
// start position, so the loop reads
//   i = find_first(&s); while (i != BITSET_NPOS) { ...; i = find_next(&s, i); }
// with no off-by-one at the call site.
size_t find_next(const bitset* b, size_t after) {
    size_t n = len(b->words);
    if (n == 0) { return BITSET_NPOS; }

    size_t start = 0;
    if (after >= b->bias) { start = (after - b->bias) + 1; }
    size_t wi = start >> BITSET_SHIFT;
    if (wi >= n) { return BITSET_NPOS; }

    // Shift off the bits at or below `after` in its own word, so the first word is handled by
    // the same code as the rest.
    uint64_t first = b->words.ptr[wi] >> (start & BITSET_MASK);
    if (first != 0) { return b->bias + start + _bs_ctz(first); }
    for (size_t i = wi + 1; i < n; ++i) {
        uint64_t w = b->words.ptr[i];
        if (w != 0) { return b->bias + (i << BITSET_SHIFT) + _bs_ctz(w); }
    }
    return BITSET_NPOS;
}

// --- rank ---
//
// How many members are BELOW `idx`, not counting `idx`. This is the rank of succinct data
// structures: a bitset plus a compact parallel array is a sparse map, where the mask answers
// "is this key present" in one test and the rank answers "which slot holds it" in one popcount
// per word. `len` is this with no bound, so the two share their shape and their cost model.
size_t rank(const bitset* b, size_t idx) {
    if (idx <= b->bias) { return 0; }
    size_t off = idx - b->bias;
    size_t n = len(b->words);
    size_t full = off >> BITSET_SHIFT;
    if (full > n) { full = n; }
    size_t total = 0;
    for (size_t i = 0; i < full; ++i) { total += _bs_popcount(b->words.ptr[i]); }
    size_t rest = off & BITSET_MASK;
    if (rest != 0 && full < n) {
        uint64_t mask = (uint64_t(1) << rest) - 1;
        total += _bs_popcount(b->words.ptr[full] & mask);
    }
    return total;
}

// --- set algebra ---
//
// Each returns whether the receiver CHANGED, which is what a dataflow fixpoint tests to decide
// whether to iterate again; computing it separately would cost a second pass over the words.
//
// Both operands must share a bias: with different biases the same index sits at different
// offsets, so a word-wise operation would silently combine unrelated members.

void _bs_require_same_bias(const bitset* a, const bitset* b) {
    if (a->bias != b->bias) {
        _bs_panic("bitset: set operations require both sets to share a bias");
    }
}

bool union_with(bitset* a, const bitset* b) {
    _bs_require_same_bias(a, b);
    size_t bn = len(b->words);
    if (bn == 0) { return false; }
    _bs_ensure_word(a, bn - 1);
    bool changed = false;
    for (size_t i = 0; i < bn; ++i) {
        uint64_t old = a->words.ptr[i];
        uint64_t nw = old | b->words.ptr[i];
        if (nw != old) { a->words.ptr[i] = nw; changed = true; }
    }
    return changed;
}

bool intersect_with(bitset* a, const bitset* b) {
    _bs_require_same_bias(a, b);
    size_t an = len(a->words);
    size_t bn = len(b->words);
    bool changed = false;
    for (size_t i = 0; i < an; ++i) {
        // Past b's end every bit is absent, so the intersection is empty there.
        uint64_t other = 0;
        if (i < bn) { other = b->words.ptr[i]; }
        uint64_t old = a->words.ptr[i];
        uint64_t nw = old & other;
        if (nw != old) { a->words.ptr[i] = nw; changed = true; }
    }
    return changed;
}

bool subtract(bitset* a, const bitset* b) {
    _bs_require_same_bias(a, b);
    size_t an = len(a->words);
    size_t bn = len(b->words);
    size_t upto = an < bn ? an : bn;
    bool changed = false;
    for (size_t i = 0; i < upto; ++i) {
        uint64_t old = a->words.ptr[i];
        uint64_t nw = old & (~b->words.ptr[i]);
        if (nw != old) { a->words.ptr[i] = nw; changed = true; }
    }
    return changed;
}

// Whether the two sets share any member, stopping at the first overlapping word rather than
// materialising an intersection.
bool intersects(const bitset* a, const bitset* b) {
    _bs_require_same_bias(a, b);
    size_t an = len(a->words);
    size_t bn = len(b->words);
    size_t upto = an < bn ? an : bn;
    for (size_t i = 0; i < upto; ++i) {
        if ((a->words.ptr[i] & b->words.ptr[i]) != 0) { return true; }
    }
    return false;
}

// The comparison as a named function, which both operators call. Compared word-wise over the
// LONGER of the two: a set that grew and then had its high bits removed is equal to one that
// never grew, so trailing zero words must not make them differ.
bool bitset_equal(const bitset* a, const bitset* b) {
    if (a->bias != b->bias) { return false; }
    size_t an = len(a->words);
    size_t bn = len(b->words);
    size_t upto = an > bn ? an : bn;
    for (size_t i = 0; i < upto; ++i) {
        uint64_t x = i < an ? a->words.ptr[i] : uint64_t(0);
        uint64_t y = i < bn ? b->words.ptr[i] : uint64_t(0);
        if (x != y) { return false; }
    }
    return true;
}

bool operator==(const bitset& a, const bitset& b) { return bitset_equal(&a, &b); }
bool operator!=(const bitset& a, const bitset& b) { return !bitset_equal(&a, &b); }

// =============================================================================================
// bitset_n<N> -- the stack-allocated sibling (Phorm's `bitset<N>`; see divergence 1)
// =============================================================================================
//
// N bits held inline, no heap block. Only N > 32 is multi-word, and there the word IS a u64,
// so the shift and mask need no per-specialization value and every operation below reads
// unchanged except for naming its word type.

template <size_t N>
struct bitset_n {
    // Divergence 2: Phorm selects the member and the alias with `#if` inside the struct body.
    using word = std::conditional_t<(N <= 8), uint8_t,
                 std::conditional_t<(N <= 16), uint16_t,
                 std::conditional_t<(N <= 32), uint32_t, uint64_t>>>;
    static constexpr size_t kWords = (N <= 32) ? size_t(1) : ((N + 63) / 64);
    // `= {}` because Phorm zero-initializes every local under its universal initialization
    // model, and a C++ member array of scalars would otherwise be indeterminate.
    word words[kWords] = {};
};

// --- membership ---

template <size_t N>
bool contains(const bitset_n<N>* b, size_t idx) {
    if (idx >= N) { return false; }
    using word = typename bitset_n<N>::word;
    word bit = static_cast<word>(size_t(1) << (idx & BITSET_MASK));
    return (b->words[idx >> BITSET_SHIFT] & bit) != word(0);
}

template <size_t N>
bool add(bitset_n<N>* b, size_t idx) {
    if (idx >= N) { _bs_panic("bitset_n add: index is outside the set's fixed range"); }
    using word = typename bitset_n<N>::word;
    size_t wi = idx >> BITSET_SHIFT;
    word bit = static_cast<word>(size_t(1) << (idx & BITSET_MASK));
    word old = b->words[wi];
    if ((old & bit) != word(0)) { return false; }
    b->words[wi] = static_cast<word>(old | bit);
    return true;
}

template <size_t N>
bool remove(bitset_n<N>* b, size_t idx) {
    if (idx >= N) { return false; }
    using word = typename bitset_n<N>::word;
    size_t wi = idx >> BITSET_SHIFT;
    word bit = static_cast<word>(size_t(1) << (idx & BITSET_MASK));
    word old = b->words[wi];
    if ((old & bit) == word(0)) { return false; }
    b->words[wi] = static_cast<word>(old & ~bit);
    return true;
}

template <size_t N>
bool flip(bitset_n<N>* b, size_t idx) {
    if (idx >= N) { _bs_panic("bitset_n flip: index is outside the set's fixed range"); }
    using word = typename bitset_n<N>::word;
    size_t wi = idx >> BITSET_SHIFT;
    word bit = static_cast<word>(size_t(1) << (idx & BITSET_MASK));
    word nw = static_cast<word>(b->words[wi] ^ bit);
    b->words[wi] = nw;
    return (nw & bit) != word(0);
}

// --- size ---

template <size_t N>
size_t len(const bitset_n<N>* b) {
    size_t total = 0;
    for (size_t i = 0; i < bitset_n<N>::kWords; ++i) { total += _bs_popcount(b->words[i]); }
    return total;
}

template <size_t N>
bool empty(const bitset_n<N>* b) {
    using word = typename bitset_n<N>::word;
    for (size_t i = 0; i < bitset_n<N>::kWords; ++i) {
        if (b->words[i] != word(0)) { return false; }
    }
    return true;
}

// N, by construction. Kept despite being a constant so a caller can ask the same question of
// either bitset without knowing which it holds.
template <size_t N>
size_t capacity_bits(const bitset_n<N>*) { return N; }

template <size_t N>
void clear(bitset_n<N>* b) {
    using word = typename bitset_n<N>::word;
    for (size_t i = 0; i < bitset_n<N>::kWords; ++i) { b->words[i] = word(0); }
}

// --- scanning ---
//
// The scans read a word into a uint64_t deliberately: countr_zero is applied at 64 bits, a
// narrower word zero-extends into it, and the trailing-zero count of a zero-extended value is
// the same count. Nothing is stored back, so no narrowing cast is needed.

template <size_t N>
size_t find_first(const bitset_n<N>* b) {
    for (size_t i = 0; i < bitset_n<N>::kWords; ++i) {
        uint64_t w = b->words[i];
        if (w != uint64_t(0)) { return (i << BITSET_SHIFT) + _bs_ctz(w); }
    }
    return BITSET_NPOS;
}

template <size_t N>
size_t find_next(const bitset_n<N>* b, size_t after) {
    size_t n = bitset_n<N>::kWords;
    size_t start = after + size_t(1);
    if (after >= BITSET_NPOS - size_t(1) || start >= N) { return BITSET_NPOS; }
    size_t wi = start >> BITSET_SHIFT;
    uint64_t first = static_cast<uint64_t>(b->words[wi]) >> (start & BITSET_MASK);
    if (first != uint64_t(0)) { return start + _bs_ctz(first); }
    for (size_t i = wi + size_t(1); i < n; ++i) {
        uint64_t w = b->words[i];
        if (w != uint64_t(0)) { return (i << BITSET_SHIFT) + _bs_ctz(w); }
    }
    return BITSET_NPOS;
}

// --- rank ---
//
// Members BELOW `idx`. The window is [0, N) so there is no bias to reject, and an idx past the
// end counts the whole set, which keeps rank(b, N) == len(b).
template <size_t N>
size_t rank(const bitset_n<N>* b, size_t idx) {
    size_t stop = idx > N ? N : idx;
    size_t total = 0;
    size_t full = stop >> BITSET_SHIFT;
    for (size_t i = 0; i < full; ++i) { total += _bs_popcount(b->words[i]); }
    size_t rest = stop & BITSET_MASK;
    // `full < kWords` is not a redundant guard: when N is a whole number of words and stop is
    // N, full IS the word count and there is no partial word.
    if (rest != 0 && full < bitset_n<N>::kWords) {
        uint64_t mask = (uint64_t(1) << rest) - 1;
        total += _bs_popcount(static_cast<uint64_t>(b->words[full]) & mask);
    }
    return total;
}

// --- set algebra ---
//
// SAME-WIDTH ONLY, this type's version of the growing set's shared-bias rule. Two different N
// are two different types, so the restriction is stated by the signature and needs no runtime
// check.

template <size_t N>
bool union_with(bitset_n<N>* a, const bitset_n<N>* b) {
    using word = typename bitset_n<N>::word;
    bool changed = false;
    for (size_t i = 0; i < bitset_n<N>::kWords; ++i) {
        word old = a->words[i];
        word nw = static_cast<word>(old | b->words[i]);
        if (nw != old) { a->words[i] = nw; changed = true; }
    }
    return changed;
}

template <size_t N>
bool intersect_with(bitset_n<N>* a, const bitset_n<N>* b) {
    using word = typename bitset_n<N>::word;
    bool changed = false;
    for (size_t i = 0; i < bitset_n<N>::kWords; ++i) {
        word old = a->words[i];
        word nw = static_cast<word>(old & b->words[i]);
        if (nw != old) { a->words[i] = nw; changed = true; }
    }
    return changed;
}

template <size_t N>
bool subtract(bitset_n<N>* a, const bitset_n<N>* b) {
    using word = typename bitset_n<N>::word;
    bool changed = false;
    for (size_t i = 0; i < bitset_n<N>::kWords; ++i) {
        word old = a->words[i];
        word nw = static_cast<word>(old & ~b->words[i]);
        if (nw != old) { a->words[i] = nw; changed = true; }
    }
    return changed;
}

template <size_t N>
bool intersects(const bitset_n<N>* a, const bitset_n<N>* b) {
    using word = typename bitset_n<N>::word;
    for (size_t i = 0; i < bitset_n<N>::kWords; ++i) {
        if ((a->words[i] & b->words[i]) != word(0)) { return true; }
    }
    return false;
}

// --- equality ---

template <size_t N>
bool bitset_equal(const bitset_n<N>* a, const bitset_n<N>* b) {
    for (size_t i = 0; i < bitset_n<N>::kWords; ++i) {
        if (a->words[i] != b->words[i]) { return false; }
    }
    return true;
}

template <size_t N>
bool operator==(const bitset_n<N>& a, const bitset_n<N>& b) { return bitset_equal(&a, &b); }
template <size_t N>
bool operator!=(const bitset_n<N>& a, const bitset_n<N>& b) { return !bitset_equal(&a, &b); }

}  // namespace pstd
