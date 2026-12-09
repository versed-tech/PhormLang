#pragma once

// ============================================================================
// inphorm/phys_reg_set.h -- a set of physical registers
// ============================================================================
//
// One bit per physical register NUMBER (vreg.h's
// numbering: GPR 0..31, vector 32..63, mask 64..71), so a set covers every file
// at once and a register is in it or not whatever its file. It replaces the
// per-file 16-bit masks, which could not name a register above 15 and dropped
// one silently.
//
// Not an aggregate (it has a constructor): a positional `0` in an initializer
// list does not compile, rather than filling one of the words and shifting
// every field after it.

#include <inphorm/vreg.h>

#include <bit>
#include <cstdint>
#include <initializer_list>

struct PhysRegSet {
    uint64_t lo = 0;   // register numbers 0..63
    uint64_t hi = 0;   // register numbers 64..127

    constexpr PhysRegSet() = default;
    // The physical registers listed; a virtual register throws.
    constexpr PhysRegSet(std::initializer_list<VReg> regs) {
        for (VReg r : regs) add(r);
    }

    // The registers of file `c` whose hardware indices are the bits of `hwMask`. A bit past
    // the file's size throws.
    static constexpr PhysRegSet ofFile(RegCls c, uint32_t hwMask);

    constexpr bool contains(VReg r) const {
        const uint32_t n = physNumber(r);
        return ((n < 64 ? lo >> n : hi >> (n - 64)) & 1u) != 0;
    }
    constexpr PhysRegSet& add(VReg r) {
        const uint32_t n = physNumber(r);
        if (n < 64) lo |= uint64_t{1} << n; else hi |= uint64_t{1} << (n - 64);
        return *this;
    }
    constexpr PhysRegSet& remove(VReg r) {
        const uint32_t n = physNumber(r);
        if (n < 64) lo &= ~(uint64_t{1} << n); else hi &= ~(uint64_t{1} << (n - 64));
        return *this;
    }

    // File `c`'s registers in the set, as bits by hardware index.
    constexpr uint32_t fileMask(RegCls c) const;
    // The set's registers of file `c` alone.
    constexpr PhysRegSet onlyFile(RegCls c) const { return ofFile(c, fileMask(c)); }

    // MIGRATION ONLY: whether the set holds a GPR or a vector register with physical register
    // `r`'s HARDWARE INDEX, either file -- the union the passes took while the two files shared
    // numbers 0..15. Since numbers name files (R0.4b) the exact question is contains(r); the
    // passes still asking this keep their code identical until that change is made on its own.
    constexpr bool sharesIndexWith(VReg r) const;
    // MIGRATION ONLY, with sameIndexGpr below: whether `r` is a physical register (any file) and
    // the GPR with its hardware index is in the set -- a 16-bit GPR mask tested at `r`.
    constexpr bool hasIndexGpr(VReg r) const;

    constexpr bool empty() const { return lo == 0 && hi == 0; }
    constexpr int count() const { return std::popcount(lo) + std::popcount(hi); }
    constexpr bool intersects(PhysRegSet o) const { return (lo & o.lo) != 0 || (hi & o.hi) != 0; }

    // Each register in the set, in number order (so by file, then hardware index).
    template <typename F> void forEach(F&& f) const {
        for (uint64_t w = lo; w != 0; w &= w - 1) f(physByNumber(static_cast<uint32_t>(std::countr_zero(w))));
        for (uint64_t w = hi; w != 0; w &= w - 1) f(physByNumber(64u + static_cast<uint32_t>(std::countr_zero(w))));
    }

    constexpr PhysRegSet& operator|=(PhysRegSet o) { lo |= o.lo; hi |= o.hi; return *this; }
    constexpr PhysRegSet& operator&=(PhysRegSet o) { lo &= o.lo; hi &= o.hi; return *this; }
    constexpr PhysRegSet& operator-=(PhysRegSet o) { lo &= ~o.lo; hi &= ~o.hi; return *this; }

    // The register number of a physical register; a virtual one throws (hwIndex's error).
    static constexpr uint32_t physNumber(VReg r) {
        const uint32_t n = r.num();
        if (n >= kFirstVirtualNum) vregNotPhysical(n);
        return n;
    }
};

constexpr PhysRegSet operator|(PhysRegSet a, PhysRegSet b) { return a |= b; }
constexpr PhysRegSet operator&(PhysRegSet a, PhysRegSet b) { return a &= b; }
constexpr PhysRegSet operator-(PhysRegSet a, PhysRegSet b) { return a -= b; }
constexpr bool operator==(PhysRegSet a, PhysRegSet b) { return a.lo == b.lo && a.hi == b.hi; }

// A hardware-index mask too wide for its file. Out of line: it throws.
[[noreturn]] void physRegSetMaskTooWide(RegCls c, uint32_t hwMask);

constexpr PhysRegSet PhysRegSet::ofFile(RegCls c, uint32_t hwMask) {
    const uint32_t size = regFileSize(c);
    if (size < 32 && (hwMask >> size) != 0) physRegSetMaskTooWide(c, hwMask);
    PhysRegSet s;
    const uint32_t base = regFileBase(c);
    if (base < 64) s.lo = uint64_t{hwMask} << base;
    else           s.hi = uint64_t{hwMask} << (base - 64);
    return s;
}

constexpr uint32_t PhysRegSet::fileMask(RegCls c) const {
    const uint32_t base = regFileBase(c);
    const uint64_t w = base < 64 ? lo >> base : hi >> (base - 64);
    const uint32_t size = regFileSize(c);
    return static_cast<uint32_t>(size < 32 ? (w & ((uint64_t{1} << size) - 1)) : (w & 0xFFFFFFFFu));
}

constexpr bool PhysRegSet::sharesIndexWith(VReg r) const {
    return (((fileMask(RegCls::Gpr) | fileMask(RegCls::Vec)) >> hwIndex(r)) & 1u) != 0;
}

// MIGRATION ONLY, sharesIndexWith's twin: the GPR with physical register `r`'s hardware index,
// whatever `r`'s file -- what a 16-bit GPR mask recorded for `r` when x64::isPhysicalIndex (any
// file) was its only test, so an xmm3 operand read as RBX. The GPR-liveness passes still asking
// that keep their code identical through this until the exact question is made on its own.
constexpr VReg sameIndexGpr(VReg r) { return physGpr(hwIndex(r)); }

constexpr bool PhysRegSet::hasIndexGpr(VReg r) const {
    return r.num() < kFirstVirtualNum && contains(sameIndexGpr(r));
}

