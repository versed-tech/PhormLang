#pragma once

#include <transphorm/cfg/bitvector.h>   // BitVectorView, returned by value

#include <cstddef>
#include <cstdint>
#include <vector>

// One set of `rowBits` bits per row, all in ONE buffer: a dataflow's set per block. A
// BitVector per block is an allocation per block and per set, nearly all of a word or two.
struct BitMatrix {
    std::vector<uint64_t> words;
    size_t numRows = 0;
    size_t rowBits = 0;
    size_t rowWords = 0;

    // `rows` sets of `bits` bits, all clear. Keeps the buffer when it is large enough.
    void reset(size_t rows, size_t bits);

    uint64_t* row(size_t r) { return words.data() + r * rowWords; }
    const uint64_t* row(size_t r) const { return words.data() + r * rowWords; }
    BitVectorView view(size_t r) const { return BitVectorView(row(r), rowBits); }
    bool test(size_t r, size_t bit) const { return view(r).test(bit); }

    void set(size_t r, size_t bit);
    void setRange(size_t r, size_t begin, size_t end);   // bits [begin, end)
};
