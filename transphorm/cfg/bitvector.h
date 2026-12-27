#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>
#include <algorithm>
#if defined(_MSC_VER)
#include <intrin.h>   // _BitScanForward64
#endif

// f(base + b) for each set bit b of `word`, lowest first: the word scan every set-bit walk
// below shares. Clearing the lowest set bit each step (BLSR) visits only the set bits.
template <typename F>
inline void forEachSetBitOfWord(uint64_t word, size_t base, F&& f) {
    while (word) {
#if defined(_MSC_VER)
        unsigned long b;
        _BitScanForward64(&b, word);
#else
        unsigned b = static_cast<unsigned>(__builtin_ctzll(word));
#endif
        f(base + static_cast<size_t>(b));
        word &= word - 1;  // clear lowest set bit (BLSR)
    }
}

// f(b) for each set bit b in [begin, end) of `words`, ascending: a word scan of that range.
template <typename F>
inline void forEachSetBitInRange(const uint64_t* words, size_t begin, size_t end, F&& f) {
    constexpr size_t bitsPerWord = 64;
    if (begin >= end) return;
    const size_t lastWord = (end - 1) / bitsPerWord;
    for (size_t w = begin / bitsPerWord; w <= lastWord; ++w) {
        uint64_t word = words[w];
        if (w == begin / bitsPerWord) word &= ~0ULL << (begin % bitsPerWord);
        if (w == lastWord && end % bitsPerWord != 0) word &= (1ULL << (end % bitsPerWord)) - 1;
        forEachSetBitOfWord(word, w * bitsPerWord, f);
    }
}

// Sets every bit in [begin, end) of `words`: a word at a time.
void setBitRange(uint64_t* words, size_t begin, size_t end);

// ============================================================================
// BitVector - Efficient bit vector for dataflow analyses
// ============================================================================
//
// Supports O(n/64) set operations (union, intersection, difference)

class BitVectorView;

class BitVector {
    std::vector<uint64_t> bits_;
    size_t numBits_;

    static constexpr size_t BITS_PER_WORD = 64;

    static size_t wordIndex(size_t idx) { return idx / BITS_PER_WORD; }
    static uint64_t bitMask(size_t idx) { return 1ULL << (idx % BITS_PER_WORD); }
    static size_t numWords(size_t numBits) {
        return (numBits + BITS_PER_WORD - 1) / BITS_PER_WORD;
    }

public:
    BitVector() : numBits_(0) {}

    explicit BitVector(size_t numBits)
        : bits_(numWords(numBits), 0), numBits_(numBits) {}

    ~BitVector() = default;

    // Copy and move
    BitVector(const BitVector&) = default;
    BitVector& operator=(const BitVector&) = default;
    BitVector(BitVector&&) noexcept = default;
    BitVector& operator=(BitVector&&) noexcept = default;

    // Size
    size_t size() const { return numBits_; }
    bool empty() const { return numBits_ == 0; }

    // Resize (new bits are zero)
    void resize(size_t newSize) {
        size_t newWords = numWords(newSize);
        bits_.resize(newWords, 0);
        numBits_ = newSize;

        // Clear any bits beyond the new size in the last word
        if (newSize > 0 && (newSize % BITS_PER_WORD) != 0) {
            uint64_t mask = (1ULL << (newSize % BITS_PER_WORD)) - 1;
            bits_.back() &= mask;
        }
    }

    // Single bit operations
    void set(size_t idx) {
        if (idx < numBits_) {
            bits_[wordIndex(idx)] |= bitMask(idx);
        }
    }

    void clear(size_t idx) {
        if (idx < numBits_) {
            bits_[wordIndex(idx)] &= ~bitMask(idx);
        }
    }

    void flip(size_t idx) {
        if (idx < numBits_) {
            bits_[wordIndex(idx)] ^= bitMask(idx);
        }
    }

    bool test(size_t idx) const {
        if (idx >= numBits_) return false;
        return (bits_[wordIndex(idx)] & bitMask(idx)) != 0;
    }

    bool operator[](size_t idx) const { return test(idx); }

    // Bulk operations
    void setAll() {
        std::fill(bits_.begin(), bits_.end(), ~0ULL);
        // Clear bits beyond numBits_ in last word
        if (numBits_ > 0 && (numBits_ % BITS_PER_WORD) != 0) {
            uint64_t mask = (1ULL << (numBits_ % BITS_PER_WORD)) - 1;
            bits_.back() &= mask;
        }
    }

    void clearAll() {
        std::fill(bits_.begin(), bits_.end(), 0);
    }

    // Set operations (in-place)
    // Union: this = this | other
    BitVector& operator|=(const BitVector& other) {
        size_t minWords = std::min(bits_.size(), other.bits_.size());
        for (size_t i = 0; i < minWords; ++i) {
            bits_[i] |= other.bits_[i];
        }
        return *this;
    }

    BitVector& operator|=(const BitVectorView& other);

    // Intersection: this = this & other
    BitVector& operator&=(const BitVector& other) {
        size_t minWords = std::min(bits_.size(), other.bits_.size());
        for (size_t i = 0; i < minWords; ++i) {
            bits_[i] &= other.bits_[i];
        }
        // Clear words beyond other's size
        for (size_t i = minWords; i < bits_.size(); ++i) {
            bits_[i] = 0;
        }
        return *this;
    }

    // Difference: this = this - other (this & ~other)
    BitVector& operator-=(const BitVector& other) {
        size_t minWords = std::min(bits_.size(), other.bits_.size());
        for (size_t i = 0; i < minWords; ++i) {
            bits_[i] &= ~other.bits_[i];
        }
        return *this;
    }

    // XOR: this = this ^ other
    BitVector& operator^=(const BitVector& other) {
        size_t minWords = std::min(bits_.size(), other.bits_.size());
        for (size_t i = 0; i < minWords; ++i) {
            bits_[i] ^= other.bits_[i];
        }
        return *this;
    }

    // Comparison
    bool operator==(const BitVector& other) const {
        if (numBits_ != other.numBits_) return false;
        return bits_ == other.bits_;
    }

    bool operator!=(const BitVector& other) const {
        return !(*this == other);
    }

    // Check if any bit is set
    bool any() const {
        for (uint64_t word : bits_) {
            if (word != 0) return true;
        }
        return false;
    }

    // Check if no bits are set
    bool none() const { return !any(); }

    // Count set bits (population count)
    size_t count() const {
        size_t result = 0;
        for (uint64_t word : bits_) {
#if defined(_MSC_VER)
            result += __popcnt64(word);
#else
            result += __builtin_popcountll(word);
#endif
        }
        return result;
    }

    // Find first set bit (-1 if none)
    int findFirst() const {
        for (size_t i = 0; i < bits_.size(); ++i) {
            if (bits_[i] != 0) {
#if defined(_MSC_VER)
                unsigned long idx;
                _BitScanForward64(&idx, bits_[i]);
                return static_cast<int>(i * BITS_PER_WORD + idx);
#else
                return static_cast<int>(i * BITS_PER_WORD + __builtin_ctzll(bits_[i]));
#endif
            }
        }
        return -1;
    }

    // Iterator over set bits
    class SetBitIterator {
        const BitVector* bv_;
        size_t idx_;

        void advance() {
            ++idx_;
            while (idx_ < bv_->numBits_ && !bv_->test(idx_)) {
                ++idx_;
            }
        }

    public:
        ~SetBitIterator() = default;

        SetBitIterator(const BitVector* bv, size_t start)
            : bv_(bv), idx_(start) {
            // Find first set bit from start
            while (idx_ < bv_->numBits_ && !bv_->test(idx_)) {
                ++idx_;
            }
        }

        size_t operator*() const { return idx_; }

        SetBitIterator& operator++() {
            advance();
            return *this;
        }

        bool operator!=(const SetBitIterator& other) const {
            return idx_ != other.idx_;
        }
    };

    SetBitIterator begin() const { return SetBitIterator(this, 0); }
    SetBitIterator end() const { return SetBitIterator(this, numBits_); }

    // Apply `f(index)` to each SET bit in ascending order, via word-scan
    // (ctz + BLSR) — O(number of set bits), NOT O(numBits). Prefer this over
    // `for (i = 0; i < n; ++i) if (bv.test(i))` on hot paths where the set is
    // sparse relative to the universe (e.g. per-program-point liveness, where
    // ~10-30 of 1000+ vregs are live). The
    // SetBitIterator above still advances bit-by-bit; this is the fast path.
    // Bits beyond numBits_ in the final word are never set (set/resize mask
    // them), so no out-of-range index is emitted.
    template <typename F>
    void forEachSetBit(F&& f) const {
        for (size_t w = 0; w < bits_.size(); ++w) forEachSetBitOfWord(bits_[w], w * BITS_PER_WORD, f);
    }

    // forEachSetBit over the bits in [begin, end) only: a word scan of that range.
    template <typename F>
    void forEachSetBitIn(size_t begin, size_t end, F&& f) const {
        forEachSetBitInRange(bits_.data(), begin, std::min(end, numBits_), f);
    }

    // Sets every bit in [begin, end): a word at a time.
    void setRange(size_t begin, size_t end) {
        setBitRange(bits_.data(), begin, std::min(end, numBits_));
    }

    // Raw word access — for copying a computed set into a flat backing buffer
    // (e.g. the flattened per-program-point liveness store; see BitVectorView).
    const uint64_t* words() const { return bits_.data(); }
    size_t wordCount() const { return bits_.size(); }
    static constexpr size_t bitsPerWord() { return BITS_PER_WORD; }
};

// ============================================================================
// BitVectorView — a non-owning read-only view over a span of bit-words.
// ============================================================================
//
// Lets per-program-point liveness store all its bitsets in ONE contiguous
// buffer (rows × wordsPerRow uint64_t) and hand out O(1) views instead of
// allocating a BitVector per program point. The read API mirrors BitVector's
// hot-path subset (test / count / any / forEachSetBit / ==). Construct from a
// pointer into the backing buffer + the logical bit width.
class BitVectorView {
    const uint64_t* words_ = nullptr;
    size_t numBits_ = 0;
    size_t numWords_ = 0;

    static constexpr size_t BITS_PER_WORD = 64;

public:
    BitVectorView() = default;
    BitVectorView(const uint64_t* words, size_t numBits)
        : words_(words), numBits_(numBits),
          numWords_((numBits + BITS_PER_WORD - 1) / BITS_PER_WORD) {}

    size_t size() const { return numBits_; }
    bool empty() const { return numBits_ == 0; }
    const uint64_t* words() const { return words_; }
    size_t wordCount() const { return numWords_; }

    bool test(size_t idx) const {
        if (idx >= numBits_) return false;
        return (words_[idx / BITS_PER_WORD] >> (idx % BITS_PER_WORD)) & 1ULL;
    }

    size_t count() const {
        size_t r = 0;
        for (size_t w = 0; w < numWords_; ++w)
#if defined(_MSC_VER)
            r += __popcnt64(words_[w]);
#else
            r += __builtin_popcountll(words_[w]);
#endif
        return r;
    }

    bool any() const {
        for (size_t w = 0; w < numWords_; ++w)
            if (words_[w]) return true;
        return false;
    }

    template <typename F>
    void forEachSetBit(F&& f) const {
        for (size_t w = 0; w < numWords_; ++w) forEachSetBitOfWord(words_[w], w * BITS_PER_WORD, f);
    }

    // forEachSetBit over the bits in [begin, end) only.
    template <typename F>
    void forEachSetBitIn(size_t begin, size_t end, F&& f) const {
        forEachSetBitInRange(words_, begin, std::min(end, numBits_), f);
    }

    bool operator==(const BitVectorView& o) const {
        if (numBits_ != o.numBits_) return false;
        for (size_t w = 0; w < numWords_; ++w)
            if (words_[w] != o.words_[w]) return false;
        return true;
    }
    bool operator!=(const BitVectorView& o) const { return !(*this == o); }
};

// Non-member operators for creating new BitVectors
inline BitVector operator|(BitVector lhs, const BitVector& rhs) {
    lhs |= rhs;
    return lhs;
}

inline BitVector operator&(BitVector lhs, const BitVector& rhs) {
    lhs &= rhs;
    return lhs;
}

inline BitVector operator-(BitVector lhs, const BitVector& rhs) {
    lhs -= rhs;
    return lhs;
}

inline BitVector operator^(BitVector lhs, const BitVector& rhs) {
    lhs ^= rhs;
    return lhs;
}

