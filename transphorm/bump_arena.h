#pragma once

// ============================================================================
// BumpArena -- general-purpose chunked bump-pointer arena
// ============================================================================
//
// Allocate-only memory arena. Individual deallocations are unsupported ;
// reclaim is bulk-only (`reset()` retains the current slab, `release()`
// frees everything, the destructor frees everything). Use this when the
// workload has a clear scope boundary at which all the memory can go away
// at once : per-compile AST or IR scratch, parse-time temporaries, comptime
// value capture, etc.
//
// Design choices :
//
//   - **Bump DOWNWARD.** Saves one branch (no alignment-overflow check ; the
//     alignment round is an AND, not an add+AND) and a couple of instructions
//     per allocation. See Fitzgen, "Always Bump Downwards" :
//     https://fitzgen.com/2019/11/01/always-bump-downwards.html
//
//   - **Chunked slabs.** When the current slab overflows, allocate a new one
//     and switch to it. The old slab's tail-end (the still-available bytes
//     below cur_) is forfeited -- bounded waste, no fragmentation tracking.
//     This mirrors LLVM's BumpPtrAllocator and AsmJit's Zone. Matches
//     `std::pmr::monotonic_buffer_resource` shape.
//
//   - **Growing slab size.** Initial slab is 64 KB ; size doubles every
//     `kSlabGrowthDelay` slabs (LLVM-style, mitigates "many small allocs
//     pay many small slab-mallocs" without exploding total memory). Capped
//     at 16 MB.
//
//   - **Custom slabs for huge allocations.** Anything larger than half the
//     current slab size gets its own dedicated `::operator new` allocation
//     (kept in `custom_slabs_` for bulk-free at reset/release). The current
//     slab's remaining space is preserved for subsequent small allocations.
//
//   - **reset() retains the last slab.** A common workload : parse a file,
//     reset, parse another file. After growth the last slab is typically
//     largest ; retaining it on reset avoids re-allocating from scratch
//     next round. Custom slabs are always freed on reset.
//
// Not thread-safe. Matches every other allocator in Phorm (PhormAllocator,
// FreezeArena, SyntaxArena) -- compilation is single-threaded.
//
// Does NOT call destructors. If you allocate `T` from the arena, calling
// `~T()` is the caller's responsibility (or use a type that doesn't need
// destruction). The arena reclaims BYTES, not objects.

#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <vector>

// Bookkeeping record for a single heap-backed slab. `ptr` is the
// `::operator new` base ; `bytes` is the size handed to it (passed
// back to `::operator delete` for C++14 sized-delete). Public so
// diagnostics and future iteration helpers can read it ; the slab
// vectors themselves stay private to BumpArena.
struct Slab {
    void*  ptr;
    size_t bytes;
};

// Heap-allocated list of slab records. Typedef'd so the storage shape
// is replaceable in one place (e.g. swapping for a SmallVector to elide
// the bookkeeping heap allocation itself on cold-start arenas).
using SlabList = std::vector<Slab>;

class BumpArena {
public:
    BumpArena() noexcept = default;
    explicit BumpArena(size_t initial_slab_size) noexcept
        : initial_slab_size_(initial_slab_size) {}
    ~BumpArena() { release(); }

    BumpArena(const BumpArena&) = delete;
    BumpArena& operator=(const BumpArena&) = delete;

    BumpArena(BumpArena&& other) noexcept
        : cur_(other.cur_), slab_base_(other.slab_base_),
          slabs_(std::move(other.slabs_)),
          custom_slabs_(std::move(other.custom_slabs_)),
          initial_slab_size_(other.initial_slab_size_),
          bytes_used_(other.bytes_used_) {
        other.cur_ = nullptr;
        other.slab_base_ = nullptr;
        other.bytes_used_ = 0;
    }

    BumpArena& operator=(BumpArena&& other) noexcept {
        if (this != &other) {
            release();
            cur_ = other.cur_;
            slab_base_ = other.slab_base_;
            slabs_ = std::move(other.slabs_);
            custom_slabs_ = std::move(other.custom_slabs_);
            initial_slab_size_ = other.initial_slab_size_;
            bytes_used_ = other.bytes_used_;
            other.cur_ = nullptr;
            other.slab_base_ = nullptr;
            other.bytes_used_ = 0;
        }
        return *this;
    }

    // -----------------------------------------------------------------------
    // Allocation
    // -----------------------------------------------------------------------

    // Allocate `size` bytes aligned to `align` (must be a power of two).
    // Returns a pointer to uninitialised memory. Lifetime : until the next
    // reset()/release()/destructor. Returns nullptr for size == 0.
    //
    // FAST PATH (this header, inlined) : two predictable branches, ~5 x86
    // instructions on the hot path. Slow path (new slab / huge allocation)
    // is out-of-line in bump_arena.cpp.
    void* allocate(size_t size, size_t align) {
        // Bump-DOWN. The trick that saves a branch vs bumping up :
        //   aligned = (cur - size) & ~(align - 1)
        // is one subtraction + one AND. Round-down via AND can't overflow
        // (vs round-up which adds align-1 first and can wrap). Fitzgen's
        // "Always Bump Downwards" measures this as a 19 % throughput win.
        uintptr_t cur  = reinterpret_cast<uintptr_t>(cur_);
        uintptr_t base = reinterpret_cast<uintptr_t>(slab_base_);

        // Combined capacity + underflow guard. `cur - base` is safe because
        // cur_ >= slab_base_ is an invariant ; if `size > cur - base` we
        // would underflow the subtraction below, so route to slow path.
        // size == 0 with empty arena (cur == base == 0) hits this and
        // returns nullptr via the slow path's size==0 short-circuit.
        if (size <= cur - base) {
            uintptr_t aligned = (cur - size) & ~(static_cast<uintptr_t>(align) - 1u);
            // Second check : large `align` near the slab base can round the
            // result below `slab_base_`. Rare ; predictably not taken for
            // typical 8/16-byte alignments inside a multi-KB slab.
            if (aligned >= base) {
                cur_ = reinterpret_cast<char*>(aligned);
                bytes_used_ += size;
                return cur_;
            }
        }
        return allocate_slow(size, align);
    }

    // Allocate uninitialised storage for one T (does NOT construct).
    template<typename T>
    T* allocate_one() {
        return static_cast<T*>(allocate(sizeof(T), alignof(T)));
    }

    // Allocate uninitialised storage for N T's (does NOT construct). Returns
    // nullptr if n == 0.
    template<typename T>
    T* allocate_n(size_t n) {
        if (n == 0) return nullptr;
        return static_cast<T*>(allocate(sizeof(T) * n, alignof(T)));
    }

    // -----------------------------------------------------------------------
    // Bulk reclaim
    // -----------------------------------------------------------------------

    // Invalidate every prior allocation. Frees all custom slabs (huge
    // allocations don't survive a reset) and all but the most-recently-
    // allocated regular slab ; that slab is retained as the new current,
    // rewound to the top. The retained slab is typically the largest,
    // so the next round of allocations runs at the post-growth size
    // without a re-allocate cycle.
    void reset() noexcept;

    // Free every slab back to the system.
    void release() noexcept;

    // -----------------------------------------------------------------------
    // Diagnostics
    // -----------------------------------------------------------------------

    // Sum of bytes returned to callers (excludes slab overhead, alignment
    // padding, and wasted slab tails). Approximates the "useful" memory
    // pressure put through the arena.
    size_t bytes_used() const noexcept { return bytes_used_; }

    // Total bytes reserved across all slabs (regular + custom). Useful for
    // gauging slab-growth headroom and end-of-scope memory pressure.
    size_t bytes_reserved() const noexcept {
        size_t total = 0;
        for (const Slab& s : slabs_)        total += s.bytes;
        for (const Slab& s : custom_slabs_) total += s.bytes;
        return total;
    }

    // Number of regular slabs currently held (for testing / diagnostics).
    size_t slab_count() const noexcept { return slabs_.size(); }
    size_t custom_slab_count() const noexcept { return custom_slabs_.size(); }

private:
    // Tunables. Initial slab is 64 KB ; size doubles every kSlabGrowthDelay
    // slabs, capped at kMaxSlabSize. Custom-sized slabs are emitted when an
    // allocation's size exceeds half the current slab size.
    static constexpr size_t kInitialSlabSize = 64u * 1024u;
    static constexpr size_t kSlabGrowthDelay = 16;
    static constexpr size_t kMaxSlabSize     = 16u * 1024u * 1024u;

    char* cur_       = nullptr;     // bump cursor (DECREASES toward slab_base_)
    char* slab_base_ = nullptr;     // start of current slab (lower bound)
    SlabList slabs_;                // regular slabs (chunked, growing)
    SlabList custom_slabs_;         // one-shot slabs for huge allocations
    size_t initial_slab_size_ = kInitialSlabSize;
    size_t bytes_used_ = 0;

    void* allocate_slow(size_t size, size_t align);
    void  start_new_slab(size_t min_payload_bytes);
    size_t compute_next_slab_size() const noexcept;
};


// ============================================================================
// ArenaScope -- RAII reset at scope exit
// ============================================================================
//
// At scope exit, calls arena.reset() : retains the last (largest) slab,
// invalidates every allocation made within the scope, frees huge slabs.
// Use this at the per-call boundary that owns the arena's lifecycle so
// the per-call scratch dies deterministically without depending on the
// arena itself going out of scope.
//
//   void Parser::parse() {
//       ArenaScope scope(parseArena_);      // ← reset at function return
//       /* allocations into parseArena_ ... */
//   }                                        // ← scope dtor runs ; arena.reset()

class ArenaScope {
    BumpArena& arena_;
public:
    explicit ArenaScope(BumpArena& a) noexcept : arena_(a) {}
    ~ArenaScope() { arena_.reset(); }
    ArenaScope(const ArenaScope&)            = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;
    ArenaScope(ArenaScope&&)                 = delete;
    ArenaScope& operator=(ArenaScope&&)      = delete;
};


// ============================================================================
// BumpAlloc<T, HasFallback> -- arena-backed allocator
// ============================================================================
//
// Stateful allocator usable as the `Allocator` template parameter of any
// stdlib container : `std::vector<T, BumpAlloc<T>>`,
// `std::unordered_map<K, V, Hash, Eq, BumpAlloc<std::pair<const K, V>>>`,
// etc. Two policy modes via the `HasFallback` template parameter:
//
//   HasFallback = true  (default)
//     -- Stores a BumpArena* ; default-constructible (arena_ = nullptr) ;
//        allocate falls back to ::operator new when arena_ is null.
//     -- A default-constructed container (`VRegSet s;`) works with no
//        arena ; a scope owner can supply one
//        (`VRegSet s{BumpAlloc<VReg>{arena}};`).
//
//   HasFallback = false (strict mode)
//     -- Stores a BumpArena& ; NOT default-constructible (compile error
//        at every site that forgets to supply an arena) ;
//        allocate unconditionally hits the arena. Zero-overhead, no
//        branch, type-system-enforced.
//     -- Cross-policy conversions are intentionally absent ; a typedef
//        uses one mode for its whole allocator family.
//
// Stateful-allocator propagation : on copy-assignment, move-assignment,
// and swap the allocator state propagates with the container (default is
// false → element-by-element copy on cross-allocator move). Correct
// because deallocate is a no-op on the arena ; same-arena moves can
// safely steal pointers. `is_always_equal` stays false : two BumpAllocs
// pointing at DIFFERENT arenas must compare unequal so a cross-arena move
// falls back to copy.

template<typename T, bool HasFallback = true>
class BumpAlloc {
    using ArenaStore = std::conditional_t<HasFallback, BumpArena*, BumpArena&>;
    ArenaStore arena_;

public:
    using value_type = T;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap            = std::true_type;
    using is_always_equal                        = std::false_type;

    // Explicit rebind : the default `_Replace_first_parameter` machinery
    // can't infer which parameter to substitute when the allocator template
    // takes more than one type parameter. Preserves HasFallback policy
    // across the rebind, as required by the per-typedef policy model.
    template<typename U>
    struct rebind { using other = BumpAlloc<U, HasFallback>; };

    // Default constructor : fallback-mode only. Strict mode requires an
    // arena reference at construction (compile error if defaulted).
    template<bool HF = HasFallback, std::enable_if_t<HF, int> = 0>
    BumpAlloc() noexcept : arena_(nullptr) {}

    explicit BumpAlloc(BumpArena& a) noexcept : arena_(arena_init(a)) {}

    // Rebind copy : same HasFallback only. The cross-policy form is
    // intentionally absent ; a typedef cannot mix the two modes in a
    // single container's allocator family.
    template<typename U>
    BumpAlloc(const BumpAlloc<U, HasFallback>& other) noexcept
        : arena_(arena_copy_init(other)) {}

    T* allocate(size_t n) {
        if constexpr (HasFallback) {
            return arena_
                ? static_cast<T*>(arena_->allocate(n * sizeof(T), alignof(T)))
                : static_cast<T*>(::operator new(n * sizeof(T)));
        } else {
            return static_cast<T*>(arena_.allocate(n * sizeof(T), alignof(T)));
        }
    }

    void deallocate(T* p, size_t /*n*/) noexcept {
        if constexpr (HasFallback) {
            if (!arena_) ::operator delete(p);
        }
        // strict mode : no-op (arena reclaim is bulk via reset/release)
    }

    template<typename U, bool HF> friend class BumpAlloc;

    template<typename U>
    bool operator==(const BumpAlloc<U, HasFallback>& o) const noexcept {
        if constexpr (HasFallback) return arena_ == o.arena_;
        else                       return &arena_ == &o.arena_;
    }
    template<typename U>
    bool operator!=(const BumpAlloc<U, HasFallback>& o) const noexcept {
        return !(*this == o);
    }

private:
    // Initializers : in fallback mode store the address ; in strict mode
    // bind to the reference. Selected via if constexpr at the ctor body.
    static ArenaStore arena_init(BumpArena& a) noexcept {
        if constexpr (HasFallback) return &a;
        else                       return a;
    }
    template<typename U>
    static ArenaStore arena_copy_init(const BumpAlloc<U, HasFallback>& other) noexcept {
        if constexpr (HasFallback) return other.arena_;
        else                       return other.arena_;   // copies the reference binding
    }
};

