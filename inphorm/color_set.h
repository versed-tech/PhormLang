#pragma once

// ============================================================================
// inphorm/color_set.h -- a set of one register file's allocator COLOURS
// ============================================================================
//
// The colourer numbers a file's registers in COLOUR order
// (caller-saved first: GPR colour 3 is R8 on Win64), not by hardware index, so its masks are
// not PhysRegSets: a PhysRegSet is converted at the colourer's boundary (x64_regs.h's
// gprColorsOf / vecColorsOf). One file's colours fit 32 bits; every colour is range-checked,
// so a colour past 31 throws where a 16-bit mask once dropped it silently.
//
// Not an aggregate and with no integer conversion: a colour set cannot be mixed with a
// physical-register mask, or with a count, without saying so (fromBits / `bits`).

#include <bit>
#include <cstdint>

// A colour outside 0..31, or a class of more than 32 colours. Out of line: it throws.
[[noreturn]] void colorSetOutOfRange(int64_t c);

struct ColorSet {
    // The most colours one class can have: the size of a per-colour array.
    static constexpr int kCapacity = 32;

    uint32_t bits = 0;   // bit c is colour c

    constexpr ColorSet() = default;

    // Colours 0..k-1: a k-colour class's whole palette.
    static constexpr ColorSet below(uint32_t k) {
        if (k > static_cast<uint32_t>(kCapacity)) colorSetOutOfRange(k);
        return fromBits(k == static_cast<uint32_t>(kCapacity) ? 0xFFFFFFFFu : ((uint32_t{1} << k) - 1u));
    }
    // The set whose colour c is bit c of `b`.
    static constexpr ColorSet fromBits(uint32_t b) { ColorSet s; s.bits = b; return s; }

    constexpr bool contains(int c) const { return ((bits >> checked(c)) & 1u) != 0; }
    constexpr ColorSet& add(int c) { bits |= uint32_t{1} << checked(c); return *this; }
    constexpr ColorSet& remove(int c) { bits &= ~(uint32_t{1} << checked(c)); return *this; }

    constexpr bool empty() const { return bits == 0; }
    constexpr int count() const { return std::popcount(bits); }
    constexpr bool intersects(ColorSet o) const { return (bits & o.bits) != 0; }
    // The lowest colour in the set, -1 when it is empty.
    constexpr int lowest() const { return bits == 0 ? -1 : std::countr_zero(bits); }

    // Each colour in the set, lowest first.
    template <typename F> constexpr void forEach(F&& f) const {
        for (uint32_t w = bits; w != 0; w &= w - 1) f(std::countr_zero(w));
    }

    constexpr ColorSet& operator|=(ColorSet o) { bits |= o.bits; return *this; }
    constexpr ColorSet& operator&=(ColorSet o) { bits &= o.bits; return *this; }
    constexpr ColorSet& operator-=(ColorSet o) { bits &= ~o.bits; return *this; }

    static constexpr int checked(int c) {
        if (c < 0 || c >= kCapacity) colorSetOutOfRange(c);
        return c;
    }
};

constexpr ColorSet operator|(ColorSet a, ColorSet b) { return a |= b; }
constexpr ColorSet operator&(ColorSet a, ColorSet b) { return a &= b; }
constexpr ColorSet operator-(ColorSet a, ColorSet b) { return a -= b; }
constexpr bool operator==(ColorSet a, ColorSet b) { return a.bits == b.bits; }
