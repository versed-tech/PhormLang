#pragma once

#include <transphorm/cfg/bitvector.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// A set of virtual-register ids over a COMPACT universe: bit i stands for the i-th vreg of
// `index` that can be a member at all, not for vreg i. A block's live sets can only hold
// vregs upward-exposed in some block, a small part of the function's vregs, and a dense bit
// per vreg would make every liveness run blocks x vregs. The read interface is BitVector's where
// its readers use one -- test, size (the vreg universe), count -- with test false for any
// vreg outside the compact universe or past the end, as there.
struct CompactVRegSet {
    BitVector bits;                                     // indexed by compact id
    std::shared_ptr<const std::vector<int32_t>> index;  // vreg -> compact id, -1 for none
    size_t universe = 0;                                // the vreg universe

    size_t size() const { return universe; }
    size_t count() const { return bits.count(); }
    bool test(size_t vreg) const {
        if (vreg >= universe || !index) return false;
        const int32_t c = (*index)[vreg];
        return c >= 0 && bits.test(static_cast<size_t>(c));
    }
};
