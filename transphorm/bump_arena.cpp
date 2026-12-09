#include <transphorm/bump_arena.h>

#include <new>

size_t BumpArena::compute_next_slab_size() const noexcept {
    // LLVM-style growth : double the slab size every kSlabGrowthDelay slabs,
    // capped at kMaxSlabSize. The delay damps the cost of "many small allocs
    // pay many small slab-mallocs" without blowing total memory on workloads
    // that finish at a moderate size.
    size_t doublings = slabs_.size() / kSlabGrowthDelay;
    if (doublings > 20) doublings = 20;  // cap shift to keep within size_t
    size_t size = initial_slab_size_ << doublings;
    if (size > kMaxSlabSize) size = kMaxSlabSize;
    if (size < initial_slab_size_) size = initial_slab_size_;  // overflow guard
    return size;
}

void BumpArena::start_new_slab(size_t min_payload_bytes) {
    size_t size = compute_next_slab_size();
    // Ensure the new slab can hold at least the failing allocation. The
    // caller has already routed huge allocations to the custom-slab path,
    // so this only fires when an allocation is between half a slab and a
    // full slab AND the current slab is too full to hold it.
    if (size < min_payload_bytes) size = min_payload_bytes;

    void* base = ::operator new(size);
    slabs_.push_back(Slab{base, size});
    slab_base_ = static_cast<char*>(base);
    cur_       = slab_base_ + size;   // bump-down starts at the top
}

void* BumpArena::allocate_slow(size_t size, size_t align) {
    if (size == 0) return nullptr;

    // Huge allocation : > half the would-be next slab size. Allocate a
    // dedicated buffer in custom_slabs_ ; the current slab is untouched so
    // subsequent small allocations don't lose its remaining tail.
    size_t prospective_slab_size = compute_next_slab_size();
    if (size > prospective_slab_size / 2) {
        // Round up `size` to `align` so the returned pointer is naturally
        // aligned. ::operator new returns max_align_t-aligned (16) ; we
        // need higher only if the caller asked for it.
        size_t needed = size + (align > alignof(std::max_align_t)
                                ? (align - alignof(std::max_align_t))
                                : 0);
        void* base = ::operator new(needed);
        // Hand back the aligned pointer ; the bookkeeping Slab stores the
        // raw base so release() can free it.
        uintptr_t b = reinterpret_cast<uintptr_t>(base);
        uintptr_t aligned = (b + (align - 1u)) & ~(static_cast<uintptr_t>(align) - 1u);
        custom_slabs_.push_back(Slab{base, needed});
        bytes_used_ += size;
        return reinterpret_cast<void*>(aligned);
    }

    // Regular slab overflow : start a new slab sized for the request +
    // alignment headroom, then re-drive the fast path.
    start_new_slab(size + align);
    return allocate(size, align);
}

void BumpArena::reset() noexcept {
    // Free every custom slab (huge allocations are one-shot ; nothing carries
    // across a reset).
    for (Slab& s : custom_slabs_) ::operator delete(s.ptr, s.bytes);
    custom_slabs_.clear();

    if (slabs_.empty()) {
        cur_ = nullptr;
        slab_base_ = nullptr;
        bytes_used_ = 0;
        return;
    }

    // Retain the most recently allocated slab (typically the largest after
    // LLVM-style growth) ; free the others. The retained slab becomes the
    // current, rewound to its top -- next allocation starts hot, no malloc.
    Slab last = slabs_.back();
    for (size_t i = 0; i + 1 < slabs_.size(); ++i) {
        ::operator delete(slabs_[i].ptr, slabs_[i].bytes);
    }
    slabs_.clear();
    slabs_.push_back(last);
    slab_base_ = static_cast<char*>(last.ptr);
    cur_       = slab_base_ + last.bytes;
    bytes_used_ = 0;
}

void BumpArena::release() noexcept {
    for (Slab& s : slabs_)        ::operator delete(s.ptr, s.bytes);
    for (Slab& s : custom_slabs_) ::operator delete(s.ptr, s.bytes);
    slabs_.clear();
    custom_slabs_.clear();
    cur_ = nullptr;
    slab_base_ = nullptr;
    bytes_used_ = 0;
}

