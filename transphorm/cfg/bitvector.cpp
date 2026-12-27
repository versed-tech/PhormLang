#include <transphorm/cfg/bitvector.h>

#include <algorithm>

BitVector& BitVector::operator|=(const BitVectorView& other) {
    const size_t shared = std::min(bits_.size(), other.wordCount());
    for (size_t w = 0; w < shared; ++w) bits_[w] |= other.words()[w];
    return *this;
}

void setBitRange(uint64_t* words, size_t begin, size_t end) {
    if (begin >= end) return;
    const size_t bitsPerWord = BitVector::bitsPerWord();
    const size_t lastWord = (end - 1) / bitsPerWord;
    for (size_t w = begin / bitsPerWord; w <= lastWord; ++w) {
        uint64_t mask = ~0ULL;
        if (w == begin / bitsPerWord) mask &= ~0ULL << (begin % bitsPerWord);
        if (w == lastWord && end % bitsPerWord != 0) mask &= (1ULL << (end % bitsPerWord)) - 1;
        words[w] |= mask;
    }
}
