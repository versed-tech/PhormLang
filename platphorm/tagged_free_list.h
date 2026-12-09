#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

// A lock-free LIFO of raw blocks (a Treiber stack). A parked block holds the next pointer
// in its own bytes, at `nextOffset` (a fiber stack keeps it just past its guard page, which
// is not accessible), and the head carries a tag bumped on every change, so a CAS never
// succeeds against a head that was popped and pushed back in between (ABA).
//
// The tagged head is 16 bytes -> CMPXCHG16B on x86-64. Even where
// std::atomic<T>::is_always_lock_free is false the implementation still uses the 128-bit
// CAS instruction on architectures that support it.
class TaggedFreeList {
    struct alignas(16) TaggedPtr {
        uint8_t* ptr;
        uint64_t tag;
    };
    std::atomic<TaggedPtr> head_{TaggedPtr{nullptr, 0}};
    const size_t nextOffset_;

public:
    // Whether the tagged head's 128-bit CAS is a lock-free instruction here.
    static constexpr bool kHeadLockFree = std::atomic<TaggedPtr>::is_always_lock_free;

    explicit TaggedFreeList(size_t nextOffset) : nextOffset_(nextOffset) {}

    // The block parked after `s`, or nullptr at the end.
    uint8_t* next(uint8_t* s) const {
        uint8_t* n;
        std::memcpy(&n, s + nextOffset_, sizeof(n));
        return n;
    }

    // The most recently parked block, or nullptr when the list is empty.
    uint8_t* pop() {
        TaggedPtr cur = head_.load(std::memory_order_acquire);
        while (cur.ptr) {
            TaggedPtr newHead{next(cur.ptr), cur.tag + 1};
            if (head_.compare_exchange_weak(cur, newHead,
                                             std::memory_order_acquire,
                                             std::memory_order_acquire)) {
                return cur.ptr;
            }
        }
        return nullptr;
    }

    void push(uint8_t* s) {
        TaggedPtr cur = head_.load(std::memory_order_relaxed);
        for (;;) {
            std::memcpy(s + nextOffset_, &cur.ptr, sizeof(cur.ptr));
            TaggedPtr newHead{s, cur.tag + 1};
            if (head_.compare_exchange_weak(cur, newHead,
                                             std::memory_order_release,
                                             std::memory_order_relaxed)) {
                return;
            }
        }
    }

    // Every parked block, detached and the list left empty; walk it with next(). Only
    // after the last possible concurrent pop / push.
    uint8_t* takeAll() {
        TaggedPtr cur = head_.load(std::memory_order_acquire);
        head_.store(TaggedPtr{nullptr, cur.tag + 1}, std::memory_order_release);
        return cur.ptr;
    }
};
