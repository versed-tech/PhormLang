#pragma once

#include <transphorm/map_subscript.h>

#include <bit>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <utility>
#include <stdexcept>
#include <new>

namespace phorm {

/**
 * Templated HashMap using Robin Hood Hashing
 *
 * Template Parameters:
 *   K - Key type
 *   V - Value type
 *   Hash - Hash functor (default: std::hash<K>)
 *   Equal - Equality functor (default: std::equal_to<K>)
 *
 * Features:
 *   - Robin Hood hashing for predictable performance
 *   - Power-of-2 capacity for fast modulo (bitwise AND)
 *   - Backward shift deletion (no tombstones)
 *   - Load factor: 0.875 (7/8) before resize
 *   - Exception-safe operations
 *
 * Performance:
 *   - Average case: O(1) insert, lookup, erase
 *   - Worst case: O(log n) due to Robin Hood balancing
 */
template<
    typename K,
    typename V,
    typename Hash = std::hash<K>,
    typename Equal = std::equal_to<K>
>
class HashMap {
public:
    // Bucket structure
    struct Bucket {
        uint64_t hash;  // 0 = empty, non-zero = occupied (stored as hash | 1)
        K key;
        V value;

        Bucket() : hash(0), key(), value() {}
    };

private:
    Bucket* buckets_;
    size_t capacity_;
    size_t size_;
    Hash hasher_;
    Equal equal_;

    static constexpr size_t INITIAL_CAPACITY = 16;
    static constexpr size_t LOAD_FACTOR_NUM = 7;
    static constexpr size_t LOAD_FACTOR_DEN = 8;

    // Insert or update: one body for the copy and the move forms (KArg / VArg are exactly
    // `const K&` / `const V&` or `K` / `V`, as the public overloads pass them).
    template <typename KArg, typename VArg>
    void insertImpl(KArg&& key, VArg&& value) {
        // Check if resize needed
        if (size_ * LOAD_FACTOR_DEN >= capacity_ * LOAD_FACTOR_NUM) {
            resize(capacity_ * 2);
        }

        // Compute hash (clear low bit first, then set it to mark as occupied)
        uint64_t hash = static_cast<uint64_t>(hasher_(key)) & ~1ULL;
        uint64_t encoded_hash = hash | 1;
        size_t idx = hash & (capacity_ - 1);

        // Create entry to insert
        Bucket entry;
        entry.hash = encoded_hash;
        entry.key = std::forward<KArg>(key);
        entry.value = std::forward<VArg>(value);

        // Robin Hood insertion
        while (true) {
            Bucket* slot = &buckets_[idx];

            // Empty slot - insert here
            if (slot->hash == 0) {
                *slot = std::move(entry);
                size_++;
                return;
            }

            // Key exists - update value
            if (slot->hash == encoded_hash && equal_(slot->key, entry.key)) {
                slot->value = std::move(entry.value);
                return;
            }

            // Robin Hood: steal from the rich
            size_t entry_dib = probe_distance(entry.hash, idx);
            size_t slot_dib = probe_distance(slot->hash, idx);

            if (entry_dib > slot_dib) {
                // Swap and continue inserting the displaced entry
                std::swap(entry, *slot);
            }

            // Move to next slot
            idx = (idx + 1) & (capacity_ - 1);
        }
    }

    // Distance from initial bucket (DIB - Distance to Initial Bucket)
    size_t probe_distance(uint64_t hash, size_t bucket_index) const {
        // Clear the low bit first (it's used to mark occupied slots)
        hash = hash & ~1ULL;
        size_t ideal = hash & (capacity_ - 1);
        if (bucket_index >= ideal)
            return bucket_index - ideal;
        else
            return capacity_ + bucket_index - ideal;
    }

    // Resize and rehash
    void resize(size_t new_capacity) {
        Bucket* old_buckets = buckets_;
        size_t old_capacity = capacity_;

        // Allocate new bucket array
        capacity_ = new_capacity;
        buckets_ = new Bucket[capacity_];
        size_ = 0;

        // Rehash all entries
        if (old_buckets) {
            for (size_t i = 0; i < old_capacity; ++i) {
                if (old_buckets[i].hash != 0) {
                    insert(std::move(old_buckets[i].key), std::move(old_buckets[i].value));
                }
            }
            delete[] old_buckets;
        }
    }

public:
    // Constructor
    explicit HashMap(size_t initial_capacity = INITIAL_CAPACITY)
        : buckets_(nullptr)
        , capacity_(0)
        , size_(0)
        , hasher_()
        , equal_()
    {
        capacity_ = std::bit_ceil(initial_capacity);
        buckets_ = new Bucket[capacity_];
    }

    // Destructor
    ~HashMap() {
        delete[] buckets_;
    }

    // Copy constructor
    HashMap(const HashMap& other)
        : buckets_(nullptr)
        , capacity_(other.capacity_)
        , size_(0)
        , hasher_(other.hasher_)
        , equal_(other.equal_)
    {
        buckets_ = new Bucket[capacity_];
        for (size_t i = 0; i < other.capacity_; ++i) {
            if (other.buckets_[i].hash != 0) {
                insert(other.buckets_[i].key, other.buckets_[i].value);
            }
        }
    }

    // Move constructor
    HashMap(HashMap&& other) noexcept
        : buckets_(other.buckets_)
        , capacity_(other.capacity_)
        , size_(other.size_)
        , hasher_(std::move(other.hasher_))
        , equal_(std::move(other.equal_))
    {
        other.buckets_ = nullptr;
        other.capacity_ = 0;
        other.size_ = 0;
    }

    // Copy assignment
    HashMap& operator=(const HashMap& other) {
        if (this != &other) {
            HashMap temp(other);
            swap(temp);
        }
        return *this;
    }

    // Move assignment
    HashMap& operator=(HashMap&& other) noexcept {
        if (this != &other) {
            delete[] buckets_;
            buckets_ = other.buckets_;
            capacity_ = other.capacity_;
            size_ = other.size_;
            hasher_ = std::move(other.hasher_);
            equal_ = std::move(other.equal_);

            other.buckets_ = nullptr;
            other.capacity_ = 0;
            other.size_ = 0;
        }
        return *this;
    }

    // Swap
    void swap(HashMap& other) noexcept {
        std::swap(buckets_, other.buckets_);
        std::swap(capacity_, other.capacity_);
        std::swap(size_, other.size_);
        std::swap(hasher_, other.hasher_);
        std::swap(equal_, other.equal_);
    }

    // Insert or update
    void insert(const K& key, const V& value) { insertImpl(key, value); }

    // Move insert
    void insert(K&& key, V&& value) { insertImpl(std::move(key), std::move(value)); }

    // Lookup
    V* find(const K& key) {
        if (!buckets_) return nullptr;

        uint64_t hash = static_cast<uint64_t>(hasher_(key)) & ~1ULL;
        uint64_t encoded_hash = hash | 1;
        size_t idx = hash & (capacity_ - 1);

        while (true) {
            Bucket* slot = &buckets_[idx];

            if (slot->hash == 0) return nullptr;  // Empty slot
            if (slot->hash == encoded_hash && equal_(slot->key, key)) return &slot->value;

            idx = (idx + 1) & (capacity_ - 1);
        }
    }

    const V* find(const K& key) const {
        return const_cast<HashMap*>(this)->find(key);
    }

    // Erase
    bool erase(const K& key) {
        if (!buckets_) return false;

        uint64_t hash = static_cast<uint64_t>(hasher_(key)) & ~1ULL;
        uint64_t encoded_hash = hash | 1;
        size_t idx = hash & (capacity_ - 1);
        size_t start_idx = idx;  // Track starting position to detect full loop

        // Find the entry
        while (true) {
            Bucket* slot = &buckets_[idx];

            if (slot->hash == 0) return false;  // Not found

            if (slot->hash == encoded_hash && equal_(slot->key, key)) {
                // Found - perform backward shift deletion
                size_t curr = idx;
                size_t shift_count = 0;

                while (true) {
                    size_t next = (curr + 1) & (capacity_ - 1);
                    Bucket* next_slot = &buckets_[next];

                    // Infinite loop protection
                    if (shift_count >= capacity_) {
                        // This should never happen if load factor is respected
                        // Just clear the current slot and stop
                        buckets_[curr].hash = 0;
                        buckets_[curr].key = K();
                        buckets_[curr].value = V();
                        break;
                    }

                    // Stop ONLY if next slot is empty OR next entry is at ideal position
                    // Entries at ideal position (DIB=0) are not part of the probe chain
                    if (next_slot->hash == 0 || probe_distance(next_slot->hash, next) == 0) {
                        buckets_[curr].hash = 0;
                        buckets_[curr].key = K();
                        buckets_[curr].value = V();
                        break;
                    }

                    // Shift back (only entries with DIB > 0)
                    buckets_[curr] = std::move(*next_slot);
                    curr = next;
                    shift_count++;
                }

                size_--;
                return true;
            }

            idx = (idx + 1) & (capacity_ - 1);

            // Infinite loop protection (searched entire table)
            if (idx == start_idx) return false;
        }
    }

    // Size and capacity
    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }
    bool empty() const { return size_ == 0; }

    // Clear
    void clear() {
        if (buckets_) {
            for (size_t i = 0; i < capacity_; ++i) {
                buckets_[i].hash = 0;
                buckets_[i].key = K();
                buckets_[i].value = V();
            }
        }
        size_ = 0;
    }

    // Subscript operator
    V& operator[](const K& key) {
        // Insert default value when absent
        return subscriptOrInsert(*this, key);
    }
};

} // namespace phorm
