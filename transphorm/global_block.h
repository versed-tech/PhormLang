#pragma once

// A run's global block (program_image.h, initialGlobalBlock): bytes starting on a cache line, so
// a global placed on a line of its segment (startsOnCacheLine) is on one in memory.

#include <transphorm/line_align.h>

#include <cstddef>
#include <new>
#include <vector>

template <typename T>
struct LineAllocator {
    using value_type = T;
    LineAllocator() = default;
    template <typename U>
    LineAllocator(const LineAllocator<U>&) {}
    T* allocate(size_t n) {
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(kCacheLineBytes)));
    }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(kCacheLineBytes)); }
};
template <typename T, typename U>
bool operator==(const LineAllocator<T>&, const LineAllocator<U>&) { return true; }
template <typename T, typename U>
bool operator!=(const LineAllocator<T>&, const LineAllocator<U>&) { return false; }

using GlobalBlock = std::vector<char, LineAllocator<char>>;
