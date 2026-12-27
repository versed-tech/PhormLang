#pragma once

#include <platphorm/phorm_asan.h>   // PHORM_ASAN_POISON / _UNPOISON: a dead entry's value

#include <emmintrin.h>  // the tag compare

#include <bit>          // std::bit_width, std::countr_zero
#include <cstddef>
#include <cstdint>
#include <cstring>      // std::memset
#include <initializer_list>
#include <iterator>     // std::forward_iterator_tag
#include <new>
#include <stdexcept>
#include <tuple>        // std::forward_as_tuple
#include <type_traits>
#include <utility>

// FlatMap / FlatSet: hash containers for the compiler's many short-lived tables, with
// std::unordered_map's interface and its promise that a reference to an entry stays valid until
// that entry is erased.
//
// Entries lie in insertion order in chunks that never move (8, then 8, 16, 32, ...), and iteration
// follows that order, so it depends on neither the hash, the platform nor an address. An erased
// entry's place is taken by the next insertion. An empty container owns no memory; up to 8 entries
// are found by comparing their tags, kept in the container, all at once; past that an
// open-addressing index of (tag, entry number) words finds them.

// The 32 bits a key is known by: `exact` when no two keys share them, so equal tags need no look
// at the entry. The index multiplies a tag, so its low bits need not tell keys apart.
template <typename K>
struct FlatHash;
template <>
struct FlatHash<uint32_t> {
    static constexpr bool exact = true;
    static uint32_t tag(uint32_t k) { return k; }
};
template <>
struct FlatHash<uint64_t> {
    static constexpr bool exact = false;
    static uint32_t tag(uint64_t k) { return static_cast<uint32_t>((k * 0x9E3779B97F4A7C15ull) >> 32); }
};
template <>
struct FlatHash<int32_t> {
    static constexpr bool exact = true;
    static uint32_t tag(int32_t k) { return static_cast<uint32_t>(k); }
};
template <>
struct FlatHash<int64_t> {
    static constexpr bool exact = false;
    static uint32_t tag(int64_t k) { return FlatHash<uint64_t>::tag(static_cast<uint64_t>(k)); }
};
template <typename T>
struct FlatHash<T*> {
    static constexpr bool exact = false;
    static uint32_t tag(const T* k) { return FlatHash<uint64_t>::tag(reinterpret_cast<uintptr_t>(k)); }
};

// What FlatMap and FlatSet share. `Traits` names the stored type and how to read its key.
template <typename Traits>
class FlatTable {
public:
    using key_type = typename Traits::Key;
    using value_type = typename Traits::Stored;
    using size_type = size_t;

private:
    static constexpr uint32_t kFirstChunk = 8;
    static constexpr uint32_t kMaxChunks = 28;
    static constexpr uint32_t kMinIndex = 32;
    static constexpr uint32_t kNone = 0xFFFFFFFFu;   // no entry; also the end of the free list
    static constexpr uint32_t kLive = 0xFFFFFFFEu;

    struct Entry {
        uint32_t state;   // kLive, else the next free entry
        union { value_type value; };
        Entry() = delete;
        ~Entry() = delete;
    };

    Entry* first_ = nullptr;
    Entry** more_ = nullptr;      // the later chunks: more_[c] holds 8 << c entries
    uint64_t* index_ = nullptr;   // tag << 32 | entry + 1; 0 is empty
    uint32_t indexSize_ = 0;      // a power of two
    uint32_t used_ = 0;           // entries handed out, live or free
    uint32_t size_ = 0;
    uint32_t free_ = kNone;
    uint32_t indexShift_ = 0;     // 32 - log2(indexSize_)
    // While there is no index: the first chunk's tags, and which of its entries are live.
    uint32_t live_ = 0;
    uint32_t tags_[kFirstChunk] = {};

    using Hash = FlatHash<key_type>;
    static const key_type& keyOf(const Entry& e) { return Traits::key(e.value); }
    uint32_t homeOf(uint32_t tag) const { return (tag * 0x9E3779B1u) >> indexShift_; }
    bool holds(uint32_t i, const key_type& k) const {
        if constexpr (Hash::exact) return true;
        else return keyOf(at_(i)) == k;
    }

    Entry& at_(uint32_t i) const {
        if (i < kFirstChunk) return first_[i];
        const uint32_t c = static_cast<uint32_t>(std::bit_width(i / kFirstChunk)) - 1;
        return more_[c][i - (kFirstChunk << c)];
    }
    static Entry* newChunk(uint32_t entries) {
        static_assert(alignof(Entry) <= 16, "operator new aligns a chunk to 16");
        return static_cast<Entry*>(::operator new(sizeof(Entry) * entries));
    }
    // Entry number used_, its chunk allocated.
    void growTo(uint32_t i) {
        if (i < kFirstChunk) {
            if (!first_) first_ = newChunk(kFirstChunk);
            return;
        }
        const uint32_t c = static_cast<uint32_t>(std::bit_width(i / kFirstChunk)) - 1;
        if (c >= kMaxChunks) throw std::length_error("FlatTable: too many entries");
        if (!more_) more_ = new Entry*[kMaxChunks]();
        if (!more_[c]) more_[c] = newChunk(kFirstChunk << c);
    }

    void placeInIndex(uint32_t tag, uint32_t i) {
        uint32_t s = homeOf(tag);
        while (index_[s]) s = (s + 1) & (indexSize_ - 1);
        index_[s] = (static_cast<uint64_t>(tag) << 32) | (i + 1);
    }
    void buildIndex(uint32_t slots) {
        delete[] index_;
        index_ = nullptr;
        index_ = new uint64_t[slots]();
        indexSize_ = slots;
        indexShift_ = 33 - static_cast<uint32_t>(std::bit_width(slots));
        for (uint32_t i = 0; i < used_; ++i)
            if (at_(i).state == kLive) placeInIndex(Hash::tag(keyOf(at_(i))), i);
    }
    // Room in the index for `n` entries, at most three quarters full.
    void indexFor(size_t n) {
        if (n <= kFirstChunk && !index_) return;
        size_t slots = indexSize_ ? indexSize_ : kMinIndex;
        while (n * 4 > slots * 3) slots *= 2;
        if (slots != indexSize_) buildIndex(static_cast<uint32_t>(slots));
    }
    void removeFromIndex(uint32_t i) {
        const uint32_t mask = indexSize_ - 1;
        uint32_t s = homeOf(Hash::tag(keyOf(at_(i))));
        while (static_cast<uint32_t>(index_[s]) != i + 1) s = (s + 1) & mask;
        // Close the gap: each later word of the run that may move back to it does.
        for (uint32_t t = (s + 1) & mask; index_[t]; t = (t + 1) & mask) {
            const uint32_t home = homeOf(static_cast<uint32_t>(index_[t] >> 32));
            if (((t - home) & mask) >= ((t - s) & mask)) {
                index_[s] = index_[t];
                s = t;
            }
        }
        index_[s] = 0;
    }
    // The value is gone and its memory kept, so an ASan build marks it: a reference still held to
    // it is reported, as one to a freed node would be.
    static void destroyValue(Entry& e) {
        e.value.~value_type();
        PHORM_ASAN_POISON(&e.value, sizeof(value_type));
    }
    void destroyValues() {
#ifdef PHORM_ASAN_BUILD
        constexpr bool toDo = true;
#else
        constexpr bool toDo = !std::is_trivially_destructible_v<value_type>;
#endif
        if constexpr (toDo)
            for (uint32_t i = 0; i < used_; ++i)
                if (at_(i).state == kLive) destroyValue(at_(i));
    }

protected:
    uint32_t lookup(const key_type& k) const {
        const uint32_t tag = Hash::tag(k);
        if (!index_) {
            const __m128i want = _mm_set1_epi32(static_cast<int>(tag));
            const __m128i low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tags_));
            const __m128i high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tags_ + 4));
            const __m128i same = _mm_packs_epi32(_mm_cmpeq_epi32(low, want), _mm_cmpeq_epi32(high, want));
            uint32_t hits = static_cast<uint32_t>(_mm_movemask_epi8(_mm_packs_epi16(same, same))) & live_;
            for (; hits; hits &= hits - 1) {
                const uint32_t i = static_cast<uint32_t>(std::countr_zero(hits));
                if (holds(i, k)) return i;
            }
            return kNone;
        }
        for (uint32_t s = homeOf(tag);; s = (s + 1) & (indexSize_ - 1)) {
            const uint64_t word = index_[s];
            if (!word) return kNone;
            if (static_cast<uint32_t>(word >> 32) == tag) {
                const uint32_t i = static_cast<uint32_t>(word) - 1;
                if (holds(i, k)) return i;
            }
        }
    }
    // A new entry built from `args`, whose key the container does not hold.
    template <typename... Args>
    uint32_t add(Args&&... args) {
        indexFor(size_t{size_} + 1);
        const uint32_t i = free_ != kNone ? free_ : used_;
        if (i == used_) growTo(i);
        Entry& e = at_(i);
        PHORM_ASAN_UNPOISON(&e.value, sizeof(value_type));
        ::new (static_cast<void*>(&e.value)) value_type(std::forward<Args>(args)...);
        if (i == used_) ++used_;
        else free_ = e.state;
        e.state = kLive;
        ++size_;
        const uint32_t tag = Hash::tag(keyOf(e));
        if (index_) {
            placeInIndex(tag, i);
        } else {
            tags_[i] = tag;
            live_ |= 1u << i;
        }
        return i;
    }
    value_type& valueAt(uint32_t i) const { return at_(i).value; }
    static constexpr uint32_t npos = kNone;

    template <bool Const>
    class Iter {
        const FlatTable* table_ = nullptr;
        uint32_t i_ = kNone;
        friend class FlatTable;

    public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = typename Traits::Stored;
        using difference_type = std::ptrdiff_t;
        using reference = std::conditional_t<Const, const value_type&, value_type&>;
        using pointer = std::conditional_t<Const, const value_type*, value_type*>;

        Iter() = default;
        Iter(const FlatTable* t, uint32_t i) : table_(t), i_(i) {}
        operator Iter<true>() const requires(!Const) { return Iter<true>(table_, i_); }
        reference operator*() const { return table_->valueAt(i_); }
        pointer operator->() const { return &table_->valueAt(i_); }
        Iter& operator++() { i_ = table_->liveFrom(i_ + 1); return *this; }
        Iter operator++(int) { Iter was = *this; ++*this; return was; }
        friend bool operator==(const Iter& a, const Iter& b) { return a.i_ == b.i_; }
    };
    uint32_t liveFrom(uint32_t i) const {
        while (i < used_ && at_(i).state != kLive) ++i;
        return i < used_ ? i : kNone;
    }

public:
    using const_iterator = Iter<true>;
    using iterator = Iter<Traits::kConstOnly>;

    FlatTable() = default;
    FlatTable(const FlatTable& o) { copyFrom(o); }
    FlatTable(FlatTable&& o) noexcept { swap(o); }
    FlatTable& operator=(const FlatTable& o) {
        if (this != &o) { clear(); copyFrom(o); }
        return *this;
    }
    FlatTable& operator=(FlatTable&& o) noexcept {
        if (this != &o) { FlatTable gone(std::move(*this)); swap(o); }
        return *this;
    }
    ~FlatTable() {
        destroyValues();
        ::operator delete(first_);
        if (more_) {
            for (uint32_t c = 0; c < kMaxChunks && more_[c]; ++c) ::operator delete(more_[c]);
            delete[] more_;
        }
        delete[] index_;
    }

    void swap(FlatTable& o) noexcept {
        std::swap(first_, o.first_);
        std::swap(more_, o.more_);
        std::swap(index_, o.index_);
        std::swap(indexSize_, o.indexSize_);
        std::swap(used_, o.used_);
        std::swap(size_, o.size_);
        std::swap(free_, o.free_);
        std::swap(indexShift_, o.indexShift_);
        std::swap(live_, o.live_);
        std::swap(tags_, o.tags_);
    }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    void reserve(size_t n) { indexFor(n); }
    // Every entry gone, the memory kept for the next ones.
    void clear() {
        if (used_ == 0) return;
        destroyValues();
        if (index_) std::memset(index_, 0, sizeof(uint64_t) * indexSize_);
        used_ = 0;
        size_ = 0;
        free_ = kNone;
        live_ = 0;
    }

    iterator begin() { return iterator(this, liveFrom(0)); }
    iterator end() { return iterator(this, kNone); }
    const_iterator begin() const { return const_iterator(this, liveFrom(0)); }
    const_iterator end() const { return const_iterator(this, kNone); }
    const_iterator cbegin() const { return begin(); }
    const_iterator cend() const { return end(); }

    iterator find(const key_type& k) { return iterator(this, lookup(k)); }
    const_iterator find(const key_type& k) const { return const_iterator(this, lookup(k)); }
    bool contains(const key_type& k) const { return lookup(k) != kNone; }
    size_t count(const key_type& k) const { return contains(k) ? 1 : 0; }

    std::pair<iterator, bool> insert(const value_type& v) {
        const uint32_t i = lookup(Traits::key(v));
        return i != kNone ? std::pair(iterator(this, i), false) : std::pair(iterator(this, add(v)), true);
    }
    std::pair<iterator, bool> insert(value_type&& v) {
        const uint32_t i = lookup(Traits::key(v));
        return i != kNone ? std::pair(iterator(this, i), false)
                          : std::pair(iterator(this, add(std::move(v))), true);
    }
    template <typename It>
    void insert(It from, It to) {
        for (; from != to; ++from) insert(value_type(*from));
    }
    void insert(std::initializer_list<value_type> values) { insert(values.begin(), values.end()); }
    template <typename... Args>
    std::pair<iterator, bool> emplace(Args&&... args) {
        return insert(value_type(std::forward<Args>(args)...));
    }

    // The entry after `it`. No other entry moves.
    template <bool Const>
    iterator erase(Iter<Const> it) {
        const uint32_t i = it.i_;
        Entry& e = at_(i);
        if (index_) removeFromIndex(i);
        else live_ &= ~(1u << i);
        destroyValue(e);
        e.state = free_;
        free_ = i;
        if (--size_ == 0) {
            used_ = 0;
            free_ = kNone;
            return end();
        }
        return iterator(this, liveFrom(i + 1));
    }
    size_t erase(const key_type& k) {
        const uint32_t i = lookup(k);
        if (i == kNone) return 0;
        erase(const_iterator(this, i));
        return 1;
    }

private:
    void copyFrom(const FlatTable& o) {
        indexFor(o.size_);
        for (const value_type& v : o) add(v);
    }
};

template <typename K, typename V>
struct FlatMapTraits {
    using Key = K;
    using Stored = std::pair<const K, V>;
    static constexpr bool kConstOnly = false;
    static const K& key(const Stored& s) { return s.first; }
};
template <typename K>
struct FlatSetTraits {
    using Key = K;
    using Stored = K;
    static constexpr bool kConstOnly = true;
    static const K& key(const K& s) { return s; }
};

template <typename K, typename V>
class FlatMap : public FlatTable<FlatMapTraits<K, V>> {
    using Table = FlatTable<FlatMapTraits<K, V>>;

public:
    using mapped_type = V;
    using typename Table::iterator;
    using typename Table::value_type;

    FlatMap() = default;
    FlatMap(std::initializer_list<value_type> values) { this->insert(values); }
    template <typename It>
    FlatMap(It from, It to) { this->insert(from, to); }

    template <typename... Args>
    std::pair<iterator, bool> try_emplace(const K& k, Args&&... args) {
        const uint32_t i = this->lookup(k);
        if (i != Table::npos) return {iterator(this, i), false};
        return {iterator(this, this->add(std::piecewise_construct, std::forward_as_tuple(k),
                                         std::forward_as_tuple(std::forward<Args>(args)...))), true};
    }
    template <typename T>
    std::pair<iterator, bool> insert_or_assign(const K& k, T&& v) {
        auto done = try_emplace(k, std::forward<T>(v));
        if (!done.second) done.first->second = std::forward<T>(v);
        return done;
    }
    V& operator[](const K& k) { return try_emplace(k).first->second; }
    V& at(const K& k) { return const_cast<V&>(std::as_const(*this).at(k)); }
    const V& at(const K& k) const {
        const uint32_t i = this->lookup(k);
        if (i == Table::npos) throw std::out_of_range("FlatMap::at: no such key");
        return this->valueAt(i).second;
    }

    // The same keys with equal values, in any order.
    friend bool operator==(const FlatMap& a, const FlatMap& b) {
        if (a.size() != b.size()) return false;
        for (const auto& [k, v] : a) {
            const auto it = b.find(k);
            if (it == b.end() || !(it->second == v)) return false;
        }
        return true;
    }
};

template <typename K>
class FlatSet : public FlatTable<FlatSetTraits<K>> {
public:
    FlatSet() = default;
    FlatSet(std::initializer_list<K> values) { this->insert(values); }
    template <typename It>
    FlatSet(It from, It to) { this->insert(from, to); }

    // The same members, in any order.
    friend bool operator==(const FlatSet& a, const FlatSet& b) {
        if (a.size() != b.size()) return false;
        for (const K& k : a)
            if (!b.contains(k)) return false;
        return true;
    }
};

// std::erase_if for them: how many entries matched and are gone.
template <typename Traits, typename Pred>
size_t eraseIf(FlatTable<Traits>& t, Pred matches) {
    const size_t before = t.size();
    for (auto it = t.begin(); it != t.end();)
        if (matches(*it)) it = t.erase(it);
        else ++it;
    return before - t.size();
}
