#include <platphorm/allocator.h>

#include <platphorm/phorm_asan.h>   // PHORM_ASAN_POISON / _UNPOISON: the pages it maps
#include <platphorm/steady_ms.h>

#include <algorithm>  // min: placeResidue's spread choice
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>         // VirtualAlloc / VirtualFree: reserve, commit, decommit
#else
#include <sys/mman.h>        // mmap / mprotect / madvise / munmap
#endif

#ifdef _MSC_VER
#define PHORM_NOINLINE __declspec(noinline)
#else
#define PHORM_NOINLINE __attribute__((noinline))
#endif

// ============================================================================
// PhormAllocator -- Per-Thread Heaps of Spans in Aligned Segments
// ============================================================================
//
// Memory comes from SEGMENTS: 32 MB regions reserved from the OS at 32 MB
// alignment and cut into 512 SLICES of 64 KB (mimalloc's segment shape). A
// segment's first slice holds its own metadata (the Segment struct); every
// block is a SPAN of the remaining slices:
//
// 1. SLAB blocks (slot_size <= 128 KB) :
//      Size classes of 8-byte steps to 256 B, then four per power of two
//      (classIndex / classSize). A block is a 1-slice span for a class that
//      fits MIN_SLAB_SLOTS in 64 KB, a 16-slice (1 MB) span otherwise, laid out
//      as [BlockHeader | slots]. A freed slot goes on the block's intrusive
//      free list (the slot holds the next pointer); a never-used slot comes
//      from a bump cursor. No index arithmetic: allocation pops a pointer,
//      free pushes one.
//
// 2. LARGE blocks (> 128 KB, <= LARGE_MAX) : one object in a span of just
//      enough slices, the user pointer at offset HEADER_BYTES.
//
// 3. HUGE blocks (> LARGE_MAX) : a segment of their own, aligned the same way,
//      the object after its metadata slice.
//
// Finding a pointer's block is a mask and a load (mimalloc's _mi_ptr_segment
// and _mi_segment_page_of): the segment is the pointer rounded down to 32 MB,
// and the segment's span_of[] gives the first slice of the span holding it,
// where the BlockHeader is. One bit per 32 MB of address space
// (g_segmentBits, mimalloc's segment map) records which are ours, so a
// pointer the allocator never handed out is caught before anything is read
// through it.
//
// Spans: allocation takes, for a LARGE block, the most recently freed span if
// long enough (still cache-warm), else the first free span long enough from
// the request's bin upward (bins of four per power of two in slice count,
// mimalloc's mi_slice_bin), splitting off the rest; a freed span COALESCES
// with free neighbours on both sides.
//
// Delayed release: a freed slice keeps its pages committed and records when it
// was freed. Once idle for the release delay (phorm_allocator_set_release_
// after_ms) it is decommitted -- its pages go back to the OS, its addresses
// stay reserved -- and recommitted if a span using it is allocated again. A
// segment entirely free and decommitted is released, except a heap's last.
// The check runs on span frees, at most every quarter delay.
//
// Fast paths (mimalloc's discipline: the common case is a few instructions and
// everything else is out of line, so the fast path saves no registers):
//
//      alloc(n <= FAST_MAX):  class = g_smallClass[(n + 7) >> 3]
//                             pop the class's first block's free list, else
//                             bump its cursor, else allocSlow
//      free(p):               seg = p & ~SEGMENT_MASK; b = header of span_of[slice]
//                             if b is a SLAB block of this thread's heap on its
//                             class's list: push p on its free list; else freeSlow
//
// THREADS (mimalloc's heap-per-thread shape). Every thread allocates from its
// own ThreadHeap -- its own segments, spans and size classes -- so allocation
// and a free on the allocating thread take no lock and no atomic. A segment
// belongs to the heap that created it. A free from any other thread pushes the
// pointer onto that heap's remote-free stack (a lock-free Treiber stack whose
// link lives in the freed slot itself); the owner drains it on its slow path.
// A block is released only when it is empty, and a pending remote free keeps
// it non-empty, so a block is never released under a free in flight.
//
// A thread that exits ABANDONS its heap: marks it, drains its stack, and
// parks it on a global list under g_heapsMutex. A free into an abandoned heap
// pushes as usual and then drains under that mutex itself. The next thread to
// need a heap adopts an abandoned one rather than creating another, so heaps
// do not accumulate with thread churn. A heap object is never deleted: its
// segments name it.
//
// Currently consumed only by AST node `operator new` in Debug builds
// (transphorm/ast.h gates the override on _DEBUG). Bump-mode toggle exists
// to support arena-allocate-then-reset patterns (no individual frees) ;
// not wired in production today, present for future per-compile arena
// adoption.
//
// ============================================================================

class ThreadHeap;

// The slice: the unit of spans and commits.
constexpr size_t CHUNK              = 64u * 1024u;
constexpr size_t SLICES_PER_SEGMENT = 512;
constexpr size_t SEGMENT_SIZE       = CHUNK * SLICES_PER_SEGMENT;   // 32 MB
constexpr uintptr_t SEGMENT_MASK    = SEGMENT_SIZE - 1;
constexpr unsigned SEGMENT_BITS     = 25;                            // log2(SEGMENT_SIZE)
constexpr unsigned CHUNK_BITS       = 16;                            // log2(CHUNK)
constexpr unsigned ADDRESS_BITS     = 47;                            // user address space
constexpr size_t MEDIUM_SLICES      = 16;                            // a 1 MB slab block
constexpr size_t COMMIT_SLICES      = 16;                            // committed at once, if free
constexpr size_t LARGE_MAX          = SEGMENT_SIZE / 2;              // mimalloc's large limit

// ----------------------------------------------------------------------------
// OS memory: reserve address space at an alignment, commit and decommit pages in it,
// release it. Under ASan the shadow of these pages is ours to keep (phorm_asan.h): a commit
// makes them addressable whatever an earlier owner of the addresses left there, a decommit
// poisons them, and a release makes the whole range addressable for whoever maps it next.
// ----------------------------------------------------------------------------

#ifdef _WIN32
// Windows cannot trim a reservation, so reserve size + align, note the aligned address
// inside, release, and reserve exactly there (mimalloc's _mi_os_alloc_aligned). Another
// thread can take the range in between; retry.
void* os_reserve_aligned(size_t bytes, size_t align) {
    for (int attempt = 0; attempt < 16; ++attempt) {
        void* raw = VirtualAlloc(nullptr, bytes + align, MEM_RESERVE, PAGE_NOACCESS);
        if (!raw) return nullptr;
        const uintptr_t aligned = (reinterpret_cast<uintptr_t>(raw) + align - 1) & ~(align - 1);
        VirtualFree(raw, 0, MEM_RELEASE);
        void* p = VirtualAlloc(reinterpret_cast<void*>(aligned), bytes, MEM_RESERVE, PAGE_NOACCESS);
        if (p == reinterpret_cast<void*>(aligned)) return p;
        if (p) VirtualFree(p, 0, MEM_RELEASE);
    }
    return nullptr;
}
bool os_commit(void* p, size_t bytes) {
    if (!VirtualAlloc(p, bytes, MEM_COMMIT, PAGE_READWRITE)) return false;
    PHORM_ASAN_UNPOISON(p, bytes);
    return true;
}
void os_decommit(void* p, size_t bytes) {
    PHORM_ASAN_POISON(p, bytes);
    VirtualFree(p, bytes, MEM_DECOMMIT);
}
void os_release(void* p, size_t bytes) {
    PHORM_ASAN_UNPOISON(p, bytes);
    VirtualFree(p, 0, MEM_RELEASE);
}
#else
void* os_reserve_aligned(size_t bytes, size_t align) {
    // mmap aligns to the page only: over-reserve by the alignment and trim both ends.
    void* raw = mmap(nullptr, bytes + align, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                     -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t start = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned = (start + align - 1) & ~uintptr_t(align - 1);
    if (aligned > start) munmap(raw, aligned - start);
    const uintptr_t tail = start + bytes + align - (aligned + bytes);
    if (tail) munmap(reinterpret_cast<void*>(aligned + bytes), tail);
    return reinterpret_cast<void*>(aligned);
}
bool os_commit(void* p, size_t bytes) {
    if (mprotect(p, bytes, PROT_READ | PROT_WRITE) != 0) return false;
    PHORM_ASAN_UNPOISON(p, bytes);
    return true;
}
void os_decommit(void* p, size_t bytes) {
    PHORM_ASAN_POISON(p, bytes);
    madvise(p, bytes, MADV_DONTNEED);
    mprotect(p, bytes, PROT_NONE);
}
void os_release(void* p, size_t bytes) {
    PHORM_ASAN_UNPOISON(p, bytes);
    munmap(p, bytes);
}
#endif

struct SizeClass;

enum class BlockKind : uint8_t { SLAB, LARGE, HUGE };

// Block header sits at offset 0 of every block. Everything the fast paths read is in the
// first cache line.
struct alignas(64) BlockHeader {
    static constexpr uint32_t MAGIC = 0xD15CA110u;  // "DISCALLO" -- magic to detect
                                                     // stray dealloc of foreign pointers.

    uint32_t  magic;
    BlockKind kind;
    bool      in_avail;        // SLAB: on its class's avail list
    uint8_t   _pad[2];

    // SLAB fields :
    uint32_t   slot_size;      // bytes per slot
    uint32_t   used;           // slots handed out and not yet freed (locally)
    uint32_t   class_pos;      // index in owner->all_blocks, so a release removes it in O(1)
    uint32_t   first_slice;    // its span's first slice in its segment
    void*      free_list;      // freed slots; each holds the next one's address
    uint8_t*   bump;           // next never-used slot
    uint8_t*   bump_end;       // one past the last slot
    uint8_t*   data;           // SLAB: the first slot; LARGE / HUGE: the user pointer
    SizeClass* owner;          // SizeClass this block belongs to
    BlockHeader* next_available;  // intrusive avail list within its SizeClass (doubly
    BlockHeader* prev_available;  //   linked, so a released block unlinks in O(1))

    // All kinds :
    size_t     total_bytes;    // the block's size: its span's slices, or its HUGE region

    // LARGE / HUGE fields :
    size_t     requested;      // bytes the caller asked for: what a realloc must copy
    BlockHeader* list_prev;    // the heap's live LARGE / HUGE blocks, so reset() can find them
    BlockHeader* list_next;
};

static_assert(sizeof(BlockHeader) <= 128,
              "BlockHeader is meant to be small ; check field packing if this fires");
static_assert(offsetof(BlockHeader, owner) < 64, "the fast paths' fields share a cache line");

// Header occupies the first bytes of the block. Round up to 64 bytes so the
// slots are cache-aligned.
constexpr size_t HEADER_BYTES = (sizeof(BlockHeader) + 63u) & ~size_t(63);

// A slab is worthwhile when at least MIN_SLAB_SLOTS fit in a block. A class
// that fits them in one slice takes 1-slice blocks; a larger one takes
// MEDIUM_SLICES-slice blocks.
constexpr size_t MIN_SLAB_SLOTS = 4;
constexpr size_t slabCapacity(size_t blockBytes) {
    return (blockBytes - HEADER_BYTES) / MIN_SLAB_SLOTS;
}

// The allocator's own bookkeeping is on the CRT heap: an executable may route operator new here
// (phorm/main.cpp), and a heap growing its block list through itself would recurse.
template <typename T>
struct CrtAllocator {
    using value_type = T;
    CrtAllocator() = default;
    template <typename U> CrtAllocator(const CrtAllocator<U>&) {}
    T* allocate(size_t n) {
        void* p = std::malloc(n * sizeof(T));
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t) { std::free(p); }
    template <typename U> bool operator==(const CrtAllocator<U>&) const { return true; }
};
template <typename T>
using CrtVector = std::vector<T, CrtAllocator<T>>;

struct SizeClass {
    CrtVector<BlockHeader*> all_blocks;   // owns every block in this class
    BlockHeader* available_head{ nullptr }; // intrusive avail list head
};

// Size classes: 8-byte steps up to 256 B, then four per power of two (mimalloc's mi_bin
// shape), so rounding a request up to its class wastes at most 25% of a slot and ~12.5% on
// average. The last class is 128 KB; a larger request is LARGE or HUGE.
constexpr size_t SMALL_MAX     = 256;
constexpr size_t SMALL_STEP    = 8;
constexpr size_t SMALL_CLASSES = SMALL_MAX / SMALL_STEP;
constexpr unsigned FIRST_GEOMETRIC_LOG2 = 8;   // log2(SMALL_MAX)
constexpr size_t NUM_CLASSES = SMALL_CLASSES + 4 * 9;   // 256 B .. 128 KB: nine doublings

constexpr size_t classIndex(size_t n) {
    if (n <= SMALL_MAX) return (n + SMALL_STEP - 1) / SMALL_STEP - 1;
    const size_t w = n - 1;
    const unsigned b = static_cast<unsigned>(std::bit_width(w)) - 1;   // floor(log2(w))
    return SMALL_CLASSES + ((b - FIRST_GEOMETRIC_LOG2) << 2) + ((w >> (b - 2)) & 3u);
}

constexpr size_t classSize(size_t index) {
    if (index < SMALL_CLASSES) return (index + 1) * SMALL_STEP;
    const size_t k = index - SMALL_CLASSES;
    const unsigned b = FIRST_GEOMETRIC_LOG2 + static_cast<unsigned>(k >> 2);
    return (size_t(1) << b) + ((k & 3u) + 1) * (size_t(1) << (b - 2));
}

constexpr size_t MAX_SLAB_SLOT = classSize(NUM_CLASSES - 1);
static_assert(MAX_SLAB_SLOT == 128u * 1024u, "the size classes end at 128 KB");
static_assert(MAX_SLAB_SLOT <= slabCapacity(MEDIUM_SLICES * CHUNK),
              "a medium slab block must hold MIN_SLAB_SLOTS of the largest class");

// The fast path's class lookup: (n + 7) / 8 -> class, for every n up to FAST_MAX
// (mimalloc's pages_free_direct). Above it, classIndex.
constexpr size_t FAST_MAX = 1024;
constexpr auto g_smallClass = [] {
    std::array<uint8_t, FAST_MAX / SMALL_STEP + 1> t{};
    for (size_t w = 1; w < t.size(); ++w) t[w] = static_cast<uint8_t>(classIndex(w * SMALL_STEP));
    return t;
}();
static_assert(NUM_CLASSES <= 256, "g_smallClass holds a class in a byte");

// Free-span bins by slice count: one per count up to 8, then four per power of two
// (mimalloc's mi_slice_bin), so a bin's spans differ by at most 25%.
constexpr size_t spanBin(size_t slices) {
    if (slices <= 8) return slices - 1;
    const size_t w = slices - 1;
    const unsigned b = static_cast<unsigned>(std::bit_width(w)) - 1;   // >= 3
    return 8 + ((b - 3) << 2) + ((w >> (b - 2)) & 3u);
}
constexpr size_t NUM_SPAN_BINS = spanBin(SLICES_PER_SEGMENT) + 1;

constexpr int64_t DEFAULT_RELEASE_AFTER_MS = 1000;
std::atomic<int64_t> g_releaseAfterMs{DEFAULT_RELEASE_AFTER_MS};
std::atomic<bool>    g_bumpMode{false};

// CACHE-INDEX PLACEMENT of blocks of 64 KB and up. Every LARGE / HUGE block starts on a
// 64 KB slice with its data at the same offset, and a large slab slot sits at that offset
// too, so two arrays indexed in lockstep (struct-of-arrays, power-of-two capacities) are a
// multiple of every cache level's span apart and share a set at each `i`. Two blocks share a
// set only when their distance is a multiple of 4096 (no level's span is smaller), so it is
// enough that their offsets mod 4096 differ. A new LARGE / HUGE block keeps its natural
// offset unless one of the last 8 large blocks holds it, and then takes a free 64-byte residue
// (the farthest from the taken ones, see SPREAD): moving every block regardless was measured to lose as often as it won
// (hmap_mixed +1.89%, but three of four matmul variants -0.6 to -1.2%). Deterministic (no
// RNG), so a benchmark's layout is reproducible. Races on the ring are benign: a stale read
// costs a worse residue, never a wrong pointer. Neither mimalloc nor jemalloc does this
// (jemalloc issue #13, "cache index randomization", 2013, never implemented); glibc avoids
// the collision only because its inline chunk headers push pointers off the boundary.
constexpr size_t PLACED_MIN = size_t(64) * 1024;
std::atomic<bool>     g_largePlacement{true};
std::atomic<uint64_t> g_recentResidues{~uint64_t(0)};   // 8 x u8, 0xFF = empty

unsigned residueOf(const void* p) {
    return static_cast<unsigned>((reinterpret_cast<uintptr_t>(p) & 4095u) >> 6);
}
void noteResidue(unsigned residue) {
    const uint64_t ring = g_recentResidues.load(std::memory_order_relaxed);
    g_recentResidues.store((ring << 8) | residue, std::memory_order_relaxed);
}
// SPREAD (g_placementSpread): a moved block takes the free residue FARTHEST from every taken one
// on the ring of 64, not the lowest free. The lowest free put matmul's three arrays at
// consecutive residues (A=128, B=0, C=64 bytes mod 4096): a store to C[j] then matches the
// low 12 bits of the load of B[j+8] eight doubles later -- 4K aliasing, the load waiting on an
// unrelated store. Far apart, the matching load is about 2 KB of the loop later instead.
// Measured: every matmul variant 2.8-8.7% faster
// than the lowest free, the hmap kernels keeping placement's win over no placement. The heap
// sets it from `alloc-place-spread` (default on); the static default is the lowest free.
std::atomic<bool>     g_placementSpread{false};

// The residue for a new block whose data would naturally sit at `natural`.
unsigned placeResidue(unsigned natural) {
    const uint64_t ring = g_recentResidues.load(std::memory_order_relaxed);
    uint64_t taken = 0;
    for (int i = 0; i < 8; ++i) {
        const uint8_t r = uint8_t((ring >> (8 * i)) & 0xFFu);
        if (r != 0xFFu) taken |= uint64_t(1) << (r & 63u);
    }
    if (!(taken & (uint64_t(1) << natural))) return natural;
    if (g_placementSpread.load(std::memory_order_relaxed)) {
        unsigned best = natural;
        unsigned bestGap = 0;
        for (unsigned r = 0; r < 64; ++r) {
            if (taken & (uint64_t(1) << r)) continue;
            unsigned gap = 64;
            for (unsigned t = 0; t < 64; ++t) {
                if (!(taken & (uint64_t(1) << t))) continue;
                const unsigned d = (r - t) & 63u;
                gap = std::min(gap, std::min(d, 64u - d));
            }
            if (gap > bestGap) { bestGap = gap; best = r; }
        }
        return best;
    }
    for (unsigned r = 0; r < 64; ++r)
        if (!(taken & (uint64_t(1) << r))) return r;
    return natural;   // all 64 taken cannot happen with 8 entries
}

// Per-slice state of a segment. A free span's length is on its first slice and its start on
// its last, so a freed span finds both neighbours in O(1). free / committed / freed_at are
// kept on every slice: coalescing never loses when a slice was freed, so release stays
// exact.
struct SliceMeta {
    uint32_t   count;      // on a free span's first slice: its length
    uint32_t   first;      // on a free span's last slice: its first slice
    bool       free;
    bool       committed;  // its pages are committed
    int64_t    freed_at;   // when it became free (meaningful while free)
    SliceMeta* bin_prev;   // a free span's first slice is on its heap's span bin
    SliceMeta* bin_next;
};

enum class SegmentKind : uint8_t { NORMAL, HUGE };

// A segment's metadata, at the segment's own (32 MB-aligned) base, in its first slice.
struct Segment {
    static constexpr uint32_t MAGIC = 0x5E6A110Cu;

    uint32_t    magic;
    SegmentKind kind;
    ThreadHeap* heap;            // the heap that owns every block in it
    Segment*    prev;            // the heap's NORMAL segments
    Segment*    next;
    size_t      free_slices;
    size_t      region_bytes;    // reserved bytes: SEGMENT_SIZE, or a HUGE object's region
    // For every slice of an allocated span, the span's first slice (where its BlockHeader is);
    // 0 for a free slice. Slice 0 is this metadata, so 0 never names a span.
    uint16_t    span_of[SLICES_PER_SEGMENT];
    SliceMeta   slices[SLICES_PER_SEGMENT];

    uint8_t* base() { return reinterpret_cast<uint8_t*>(this); }
    uint8_t* addressOf(size_t slice) { return base() + slice * CHUNK; }
    size_t indexOf(const SliceMeta* s) const { return static_cast<size_t>(s - slices); }
};
static_assert(sizeof(Segment) <= CHUNK, "a segment's metadata fits its first slice");

Segment* segmentOfSlice(const SliceMeta* s) {
    return reinterpret_cast<Segment*>(reinterpret_cast<uintptr_t>(s) & ~SEGMENT_MASK);
}

// One bit per 32 MB of the 47-bit address space: set while that region is one of our
// segments (mimalloc's segment map). What lets a pointer be masked to its segment safely.
std::atomic<uint64_t> g_segmentBits[(size_t(1) << (ADDRESS_BITS - SEGMENT_BITS)) / 64] = {};

void markSegment(const void* base, bool on) {
    const size_t i = reinterpret_cast<uintptr_t>(base) >> SEGMENT_BITS;
    const uint64_t bit = uint64_t(1) << (i & 63);
    if (on) g_segmentBits[i >> 6].fetch_or(bit, std::memory_order_release);
    else    g_segmentBits[i >> 6].fetch_and(~bit, std::memory_order_release);
}

// The segment holding `p`, or nullptr when `p` is not in one of ours.
inline Segment* segmentOf(const void* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if (a >> ADDRESS_BITS) return nullptr;
    const size_t i = a >> SEGMENT_BITS;
    if (!((g_segmentBits[i >> 6].load(std::memory_order_acquire) >> (i & 63)) & 1)) return nullptr;
    return reinterpret_cast<Segment*>(a & ~SEGMENT_MASK);
}

// The block holding `p`, or nullptr.
inline BlockHeader* blockIn(Segment* seg, const void* p) {
    if (seg->kind == SegmentKind::HUGE) return reinterpret_cast<BlockHeader*>(seg->addressOf(1));
    const size_t first = seg->span_of[(reinterpret_cast<uintptr_t>(p) & SEGMENT_MASK) >> CHUNK_BITS];
    return first ? reinterpret_cast<BlockHeader*>(seg->addressOf(first)) : nullptr;
}

// The block holding `p`; throws for a pointer the allocator did not hand out.
BlockHeader* blockOf(const void* p) {
    Segment* seg = segmentOf(p);
    BlockHeader* b = seg && seg->magic == Segment::MAGIC ? blockIn(seg, p) : nullptr;
    if (!b || b->magic != BlockHeader::MAGIC)
        throw std::runtime_error("PhormAllocator: pointer does not belong to the allocator");
    return b;
}

ThreadHeap* heapOf(const void* p) {
    return reinterpret_cast<Segment*>(reinterpret_cast<uintptr_t>(p) & ~SEGMENT_MASK)->heap;
}

// Bytes usable at a block's pointer: its slot, or a LARGE / HUGE block's region after the
// header. Both are fixed at the block's creation, so any thread may read them.
size_t usableSize(const BlockHeader* b) {
    if (b->kind == BlockKind::SLAB) return b->slot_size;
    return b->total_bytes - static_cast<size_t>(b->data - reinterpret_cast<const uint8_t*>(b));
}

// The heap's live LARGE / HUGE blocks, through list_prev / list_next.
struct BlockList {
    BlockHeader* head = nullptr;

    void push(BlockHeader* b) noexcept {
        b->list_prev = nullptr;
        b->list_next = head;
        if (head) head->list_prev = b;
        head = b;
    }
    void unlink(BlockHeader* b) noexcept {
        if (b->list_prev) b->list_prev->list_next = b->list_next; else head = b->list_next;
        if (b->list_next) b->list_next->list_prev = b->list_prev;
        b->list_prev = b->list_next = nullptr;
    }
};

// The slot of a pending remote free: the pointer's own first bytes hold the link.
struct RemoteFree { RemoteFree* next; };

// Heaps whose thread exited, waiting to be adopted. Guards each abandoned heap's state too.
std::mutex g_heapsMutex;
CrtVector<ThreadHeap*>& abandonedHeaps() {
    // Never destroyed: frees run late.
    static auto* heaps = new (std::malloc(sizeof(CrtVector<ThreadHeap*>))) CrtVector<ThreadHeap*>();
    return *heaps;
}

class ThreadHeap {
public:
    SizeClass classes[NUM_CLASSES];

private:
    PhormAllocatorStats stats_{};

    Segment*   segments_ = nullptr;
    size_t     segment_count_ = 0;
    SliceMeta* bins_[NUM_SPAN_BINS] = {};
    // The most recently freed span (after coalescing), or the remainder split off it: the
    // memory most likely still in the CPU cache, tried first for a LARGE block. Always the
    // first slice of a free span, or null.
    SliceMeta* recent_ = nullptr;
    int64_t    last_purge_ms_ = 0;
    BlockList  large_live_;   // LARGE and HUGE blocks in use

    // Frees from other threads, waiting for this heap to apply them.
    std::atomic<RemoteFree*> remote_{nullptr};
    // Set when the owning thread exits; cleared when another thread adopts the heap. Written
    // under g_heapsMutex.
    std::atomic<bool> abandoned_{false};

    // ---- span bins ----------------------------------------------------------------------

    void binPush(SliceMeta* s) noexcept {
        SliceMeta*& head = bins_[spanBin(s->count)];
        s->bin_prev = nullptr;
        s->bin_next = head;
        if (head) head->bin_prev = s;
        head = s;
    }
    void binUnlink(SliceMeta* s) noexcept {
        SliceMeta*& head = bins_[spanBin(s->count)];
        if (s->bin_prev) s->bin_prev->bin_next = s->bin_next; else head = s->bin_next;
        if (s->bin_next) s->bin_next->bin_prev = s->bin_prev;
        s->bin_prev = s->bin_next = nullptr;
    }

    // Record [first, first+count) as one free span: its length on the first slice, its start
    // on the last.
    static void setSpan(Segment& seg, size_t first, size_t count) noexcept {
        seg.slices[first].count = static_cast<uint32_t>(count);
        seg.slices[first + count - 1].first = static_cast<uint32_t>(first);
    }

    // A new segment: reserved at 32 MB alignment, its first slice committed for the metadata.
    // `bytes` is SEGMENT_SIZE for a NORMAL segment, a HUGE object's whole region otherwise.
    Segment* reserveSegment(size_t bytes, SegmentKind kind) {
        void* base = os_reserve_aligned(bytes, SEGMENT_SIZE);
        if (!base) throw std::bad_alloc();
        if (!os_commit(base, CHUNK)) { os_release(base, bytes); throw std::bad_alloc(); }
        auto* seg = new (base) Segment();
        seg->magic = Segment::MAGIC;
        seg->kind = kind;
        seg->heap = this;
        seg->region_bytes = bytes;
        markSegment(seg, true);
        return seg;
    }

    void releaseRegion(Segment* seg) {
        markSegment(seg, false);
        seg->magic = 0;
        os_release(seg, seg->region_bytes);
    }

    Segment& newSegment() {
        Segment* seg = reserveSegment(SEGMENT_SIZE, SegmentKind::NORMAL);
        seg->free_slices = SLICES_PER_SEGMENT - 1;
        const int64_t now = steadyNowMs();
        seg->slices[0].committed = true;   // the metadata
        for (size_t i = 1; i < SLICES_PER_SEGMENT; ++i) {
            seg->slices[i].free = true;
            seg->slices[i].freed_at = now;
        }
        setSpan(*seg, 1, SLICES_PER_SEGMENT - 1);
        seg->next = segments_;
        if (segments_) segments_->prev = seg;
        segments_ = seg;
        ++segment_count_;
        binPush(&seg->slices[1]);
        ++stats_.segmentsReserved;
        return *seg;
    }

    void releaseSegment(Segment& seg) {
        if (recent_ && segmentOfSlice(recent_) == &seg) recent_ = nullptr;
        binUnlink(&seg.slices[1]);   // an entirely free segment is one free span
        if (seg.prev) seg.prev->next = seg.next; else segments_ = seg.next;
        if (seg.next) seg.next->prev = seg.prev;
        --segment_count_;
        releaseRegion(&seg);
        ++stats_.segmentsReleased;
    }

    // For a LARGE block, the most recently freed span if it is long enough -- still
    // cache-warm. Otherwise, and always for a slab block, from the span's bin upward the
    // first free span long enough (mimalloc's mi_segments_page_find_and_allocate; a free
    // pushes at the head, so within a bin also the most recent): a slab block can live for
    // the program, so it goes to the smallest space that fits rather than into the middle of
    // the warm span. Splits off the remainder; a new segment when no span is long enough.
    // Commits any slice a purge decommitted.
    BlockHeader* allocSpan(size_t count, BlockKind kind) {
        SliceMeta* found =
            kind == BlockKind::LARGE && recent_ && recent_->count >= count ? recent_ : nullptr;
        for (size_t bin = spanBin(count); bin < NUM_SPAN_BINS && !found; ++bin)
            for (SliceMeta* s = bins_[bin]; s; s = s->bin_next)
                if (s->count >= count) { found = s; break; }
        if (!found) found = &newSegment().slices[1];
        Segment& seg = *segmentOfSlice(found);
        const size_t first = seg.indexOf(found);
        const size_t have = found->count;
        binUnlink(found);
        if (found == recent_) recent_ = nullptr;
        if (have > count) {   // the remainder stays free, keeping its slices' freed_at
            setSpan(seg, first + count, have - count);
            binPush(&seg.slices[first + count]);
            if (!recent_) recent_ = &seg.slices[first + count];   // the warm span's rest
        }
        for (size_t i = first; i < first + count;) {   // commit decommitted runs
            if (seg.slices[i].committed) { ++i; continue; }
            size_t end = i;
            while (end < first + count && !seg.slices[end].committed) ++end;
            // With the last run, the free slices after it: a commit takes the process's lock on
            // its address space, so threads making one for every small block wait on each other.
            // Those not used are decommitted like any others, once idle for the release delay.
            if (end == first + count) {
                const size_t ahead = std::min(i + COMMIT_SLICES, SLICES_PER_SEGMENT);
                const int64_t now = steadyNowMs();
                for (; end < ahead && seg.slices[end].free && !seg.slices[end].committed; ++end)
                    seg.slices[end].freed_at = now;
            }
            if (!os_commit(seg.addressOf(i), (end - i) * CHUNK)) throw std::bad_alloc();
            for (; i < end; ++i) seg.slices[i].committed = true;
        }
        for (size_t i = first; i < first + count; ++i) seg.slices[i].free = false;
        for (size_t i = first; i < first + count; ++i) seg.span_of[i] = static_cast<uint16_t>(first);
        seg.free_slices -= count;

        auto* h = reinterpret_cast<BlockHeader*>(seg.addressOf(first));
        std::memset(h, 0, sizeof(BlockHeader));
        h->magic       = BlockHeader::MAGIC;
        h->kind        = kind;
        h->total_bytes = count * CHUNK;
        h->first_slice = static_cast<uint32_t>(first);
        return h;
    }

    // Free a span and coalesce it with free neighbours; its slices remember when they were
    // freed, for the release delay.
    void freeSpan(BlockHeader* h) {
        Segment& seg = *reinterpret_cast<Segment*>(reinterpret_cast<uintptr_t>(h) & ~SEGMENT_MASK);
        size_t first = h->first_slice;
        size_t count = h->total_bytes / CHUNK;
        h->magic = 0xDEADu;   // poison so a stale pointer fails loudly
        const int64_t now = steadyNowMs();
        for (size_t i = first; i < first + count; ++i) {
            seg.span_of[i] = 0;
            seg.slices[i].free = true;
            seg.slices[i].freed_at = now;
        }
        seg.free_slices += count;

        const size_t next = first + count;
        if (next < SLICES_PER_SEGMENT && seg.slices[next].free) {
            SliceMeta* n = &seg.slices[next];
            binUnlink(n);
            count += n->count;
        }
        if (first > 1 && seg.slices[first - 1].free) {
            SliceMeta* p = &seg.slices[seg.slices[first - 1].first];
            binUnlink(p);
            count += p->count;
            first = seg.indexOf(p);
        }
        setSpan(seg, first, count);
        binPush(&seg.slices[first]);
        recent_ = &seg.slices[first];
        purgeIdle(now, false);
    }

    // Decommit free slices idle for the release delay, and release a segment that is
    // entirely free and decommitted (keeping the heap's last). At most every quarter delay,
    // unless `force` (an explicit collect).
    void purgeIdle(int64_t now, bool force) {
        const int64_t delay = g_releaseAfterMs.load(std::memory_order_relaxed);
        if (!force && delay > 0 && now - last_purge_ms_ < delay / 4) return;
        last_purge_ms_ = now;
        for (Segment* seg = segments_; seg;) {
            Segment* next = seg->next;
            bool anyCommitted = false;
            for (size_t i = 1; i < SLICES_PER_SEGMENT;) {
                SliceMeta& s = seg->slices[i];
                if (!(s.free && s.committed && now - s.freed_at >= delay)) {
                    anyCommitted = anyCommitted || s.committed;
                    ++i;
                    continue;
                }
                size_t end = i;
                while (end < SLICES_PER_SEGMENT && seg->slices[end].free &&
                       seg->slices[end].committed && now - seg->slices[end].freed_at >= delay)
                    ++end;
                os_decommit(seg->addressOf(i), (end - i) * CHUNK);
                stats_.bytesDecommitted += (end - i) * CHUNK;
                for (; i < end; ++i) seg->slices[i].committed = false;
            }
            if (!anyCommitted && seg->free_slices == SLICES_PER_SEGMENT - 1 && segment_count_ > 1)
                releaseSegment(*seg);
            seg = next;
        }
    }

    // ---- slab blocks --------------------------------------------------------------------

    BlockHeader* createSlab(size_t index) {
        const size_t slot_size = classSize(index);
        const size_t slices = slot_size <= slabCapacity(CHUNK) ? 1 : MEDIUM_SLICES;
        BlockHeader* h = allocSpan(slices, BlockKind::SLAB);
        auto* base = reinterpret_cast<uint8_t*>(h);
        h->slot_size = static_cast<uint32_t>(slot_size);
        h->data      = base + HEADER_BYTES;   // 64-aligned, so every slot is 16-aligned
        h->bump      = h->data;
        h->bump_end  = h->data + (slices * CHUNK - HEADER_BYTES) / slot_size * slot_size;
        SizeClass& sc = classes[index];
        h->owner = &sc;
        h->class_pos = static_cast<uint32_t>(sc.all_blocks.size());
        sc.all_blocks.push_back(h);
        availPush(sc, h);
        ++stats_.slabFresh;
        return h;
    }

    // Avail list (doubly linked through next_available / prev_available): the blocks of a
    // class that may have a free slot. An exhausted block leaves it lazily, when an
    // allocation finds it so (mimalloc moves a full page the same way).
    static void availPush(SizeClass& sc, BlockHeader* b) noexcept {
        b->prev_available = nullptr;
        b->next_available = sc.available_head;
        if (sc.available_head) sc.available_head->prev_available = b;
        sc.available_head = b;
        b->in_avail = true;
    }
    static void availUnlink(SizeClass& sc, BlockHeader* b) noexcept {
        if (b->prev_available) b->prev_available->next_available = b->next_available;
        else                   sc.available_head = b->next_available;
        if (b->next_available) b->next_available->prev_available = b->prev_available;
        b->next_available = b->prev_available = nullptr;
        b->in_avail = false;
    }

    // An empty SLAB block's span goes back to its segment -- unless it is its class's only
    // block, which stays: a class that allocates and frees one object at a time would
    // otherwise free and re-take a span on every call. The span's pages stay committed for
    // the release delay, so reusing them soon costs nothing.
    void releaseSlab(BlockHeader* b) {
        SizeClass& sc = *b->owner;
        if (keptWhenEmpty(b)) return;
        if (b->in_avail) availUnlink(sc, b);
        BlockHeader* moved = sc.all_blocks.back();
        sc.all_blocks[b->class_pos] = moved;
        moved->class_pos = b->class_pos;
        sc.all_blocks.pop_back();
        freeSpan(b);
        ++stats_.slabReleased;
    }

    // ---- LARGE / HUGE blocks ------------------------------------------------------------

    BlockHeader* allocateLarge(size_t bytes) {
        // The data's offset past the header: 0, or a shift to a residue no recent large
        // block holds (g_largePlacement).
        size_t shift = 0;
        if (g_largePlacement.load(std::memory_order_relaxed)) {
            constexpr unsigned natural = (HEADER_BYTES & 4095u) >> 6;
            const unsigned r = placeResidue(natural);
            noteResidue(r);
            shift = size_t((r - natural) & 63u) * 64;
        }
        BlockHeader* h;
        if (bytes <= LARGE_MAX) {
            const size_t total = (HEADER_BYTES + shift + bytes + (CHUNK - 1)) & ~(CHUNK - 1);
            h = allocSpan(total / CHUNK, BlockKind::LARGE);
            ++stats_.largeAllocs;
        } else {
            // A segment of its own: the metadata slice, then the object.
            const size_t total = (HEADER_BYTES + shift + bytes + (CHUNK - 1)) & ~(CHUNK - 1);
            Segment* seg = reserveSegment(CHUNK + total, SegmentKind::HUGE);
            if (!os_commit(seg->addressOf(1), total)) {
                releaseRegion(seg);
                throw std::bad_alloc();
            }
            h = reinterpret_cast<BlockHeader*>(seg->addressOf(1));
            std::memset(h, 0, sizeof(BlockHeader));
            h->magic       = BlockHeader::MAGIC;
            h->kind        = BlockKind::HUGE;
            h->total_bytes = total;
            ++stats_.hugeAllocs;
        }
        h->data = reinterpret_cast<uint8_t*>(h) + HEADER_BYTES + shift;
        h->requested = bytes;
        large_live_.push(h);
        return h;
    }

    void freeLarge(BlockHeader* b) {
        large_live_.unlink(b);
        if (b->kind == BlockKind::LARGE) {
            freeSpan(b);
            return;
        }
        b->magic = 0xDEADu;
        releaseRegion(reinterpret_cast<Segment*>(reinterpret_cast<uintptr_t>(b) & ~SEGMENT_MASK));
    }

    // Apply every pending remote free. Called by the owner thread, or under g_heapsMutex for
    // an abandoned heap -- never by two threads at once.
    void drainRemote() {
        RemoteFree* f = remote_.exchange(nullptr, std::memory_order_acquire);
        while (f) {
            RemoteFree* next = f->next;
            freeLocal(f, blockOf(f));
            ++stats_.remoteFreesApplied;
            f = next;
        }
    }

public:
    // No block is made ahead of its first use: each costs a commit and a page fault, and a thread
    // often uses a few classes only.
    ThreadHeap() = default;

    // The whole of an allocation that the fast path did not finish.
    PHORM_NOINLINE void* allocate(size_t size) {
        if (size == 0) return nullptr;
        if (remote_.load(std::memory_order_relaxed)) drainRemote();

        // ---- LARGE / HUGE path : a span, or a segment of its own. ----
        if (size > MAX_SLAB_SLOT) return allocateLarge(size)->data;

        // ---- SLAB path : the class's first block with a free slot, dropping exhausted ones.
        const size_t index = classIndex(size);
        SizeClass& sc = classes[index];
        BlockHeader* b = sc.available_head;
        while (b && !b->free_list && b->bump == b->bump_end) {
            availUnlink(sc, b);
            b = sc.available_head;
        }
        if (!b) b = createSlab(index);
        void* p = b->free_list;
        if (p) b->free_list = *static_cast<void**>(p);
        else { p = b->bump; b->bump += b->slot_size; }
        ++b->used;
        // A large slot cannot move, but a LARGE block placed after it must avoid it.
        if (size >= PLACED_MIN && g_largePlacement.load(std::memory_order_relaxed))
            noteResidue(residueOf(p));
        return p;
    }

    // A free of `p` (whose block is `b`, or nullptr to look it up) on the thread that owns
    // this heap, or under g_heapsMutex for an abandoned one.
    void freeLocal(void* p, BlockHeader* b) {
        if (!b) b = blockOf(p);
        if (b->kind != BlockKind::SLAB) {
            freeLarge(b);
            return;
        }
        *static_cast<void**>(p) = b->free_list;
        b->free_list = p;
        if (!b->in_avail) availPush(*b->owner, b);
        if (--b->used == 0) releaseSlab(b);
    }

    PHORM_NOINLINE void slabEmptied(BlockHeader* b) { releaseSlab(b); }
    // An empty block that stays (releaseSlab): its class's only one.
    static bool keptWhenEmpty(const BlockHeader* b) noexcept { return b->owner->all_blocks.size() == 1; }

    // A free of `p` from a thread that does not own this heap. Seq_cst push then seq_cst
    // check, against abandon()'s seq_cst mark then drain: whichever runs second sees the
    // other, so a free that lands after the exiting thread's last drain is drained here.
    void freeRemote(void* p) {
        auto* f = static_cast<RemoteFree*>(p);
        RemoteFree* head = remote_.load(std::memory_order_relaxed);
        do {
            f->next = head;
        } while (!remote_.compare_exchange_weak(head, f, std::memory_order_seq_cst,
                                                std::memory_order_relaxed));
        if (abandoned_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(g_heapsMutex);
            if (abandoned_.load(std::memory_order_relaxed)) drainRemote();
        }
    }

    // The owning thread is exiting: no more local allocations or frees. Its blocks stay, and
    // frees into them are applied under g_heapsMutex until a thread adopts the heap.
    void abandon() {
        std::lock_guard<std::mutex> lk(g_heapsMutex);
        abandoned_.store(true, std::memory_order_seq_cst);
        drainRemote();
        abandonedHeaps().push_back(this);
    }

    // Called under g_heapsMutex by the thread taking this heap over.
    void adopt() {
        abandoned_.store(false, std::memory_order_seq_cst);
        drainRemote();
    }

    void reallocInPlace(BlockHeader* b, size_t size) {
        if (b->kind != BlockKind::SLAB) b->requested = size;
        ++stats_.reallocInPlace;
    }
    void noteMoved(size_t copied) {
        ++stats_.reallocMoved;
        stats_.reallocBytesCopied += copied;
    }

    PhormAllocatorStats stats() const { return stats_; }

    // Apply pending remote frees and release what has been idle for the release delay, now.
    void collect() {
        drainRemote();
        purgeIdle(steadyNowMs(), true);
    }

    // Bump-mode reset : mark every SLAB slot as free (empty free list, cursor
    // back to the first slot) and free every LARGE / HUGE block. Each class
    // keeps one block for reuse on the next allocation cycle; the rest go back
    // to their segments.
    void reset() {
        drainRemote();
        for (auto& sc : classes) {
            sc.available_head = nullptr;
            // Walk in reverse so the avail-list head ends up at the first
            // block (matching the original ordering convention).
            for (auto it = sc.all_blocks.rbegin();
                 it != sc.all_blocks.rend(); ++it) {
                BlockHeader* b = *it;
                b->free_list = nullptr;
                b->bump = b->data;
                b->used = 0;
                availPush(sc, b);
            }
        }
        // Every block is empty now. A copy of the list, since a release removes from it.
        for (auto& sc : classes) {
            const CrtVector<BlockHeader*> blocks = sc.all_blocks;
            for (BlockHeader* b : blocks) releaseSlab(b);
        }
        while (BlockHeader* b = large_live_.head) freeLarge(b);
    }
};

// This thread's heap, read by the fast paths: a plain pointer, so a read is a TLS load with
// no initialization check. HeapExit carries the destructor that abandons it at thread exit;
// it is touched only when the heap is created, which is what registers that destructor.
thread_local ThreadHeap* t_heap = nullptr;
struct HeapExit {
    bool armed = false;
    ~HeapExit() {
        if (!t_heap) return;
        ThreadHeap* h = t_heap;
        // Cleared first: a free that runs later on this thread (a static destructor, after
        // the main thread's thread_locals) must take the abandoned-heap path, not free as
        // the owner.
        t_heap = nullptr;
        h->abandon();
    }
};
thread_local HeapExit t_heapExit;

// Adopted from an abandoned heap if any, else new.
PHORM_NOINLINE ThreadHeap& createHeap() {
    t_heapExit.armed = true;
    {
        std::lock_guard<std::mutex> lk(g_heapsMutex);
        auto& parked = abandonedHeaps();
        if (!parked.empty()) {
            t_heap = parked.back();
            parked.pop_back();
            t_heap->adopt();
        }
    }
    if (!t_heap) {   // never deleted: its segments name it
        void* mem = std::malloc(sizeof(ThreadHeap));
        if (!mem) throw std::bad_alloc();
        t_heap = new (mem) ThreadHeap();
    }
    return *t_heap;
}

inline ThreadHeap& currentHeap() { return t_heap ? *t_heap : createHeap(); }

// The whole of a free that the fast path did not finish: a pointer to check, bump mode, a
// block of another heap, a LARGE / HUGE block, or a block off its class's avail list.
PHORM_NOINLINE void freeSlow(void* p) {
    if (g_bumpMode.load(std::memory_order_relaxed)) return;  // reset() reclaims everything.
    BlockHeader* b = blockOf(p);
    ThreadHeap* owner = heapOf(p);
    if (owner == t_heap) owner->freeLocal(p, b);
    else                 owner->freeRemote(p);
}

// In place when the block already holds `size` bytes and belongs to this thread's heap (a
// slot rounded up to its class, or a span / region rounded up to CHUNK); otherwise a new
// block, a copy of the old contents, and a free. A LARGE / HUGE block copies what was asked
// for, not its whole region.
void* reallocAnywhere(void* p, size_t size) {
    // realloc(null, n) is malloc(n): through its entry, whose inline free-list / bump path a fresh
    // string or array buffer (reserve -> _grow -> realloc of null) otherwise always bypassed.
    if (!p) return phorm_allocator_alloc(size);
    ThreadHeap& heap = currentHeap();
    if (size == 0) { phorm_allocator_free(p); return nullptr; }
    BlockHeader* b = blockOf(p);
    if (heapOf(p) == &heap && size <= usableSize(b)) {
        heap.reallocInPlace(b, size);
        return p;
    }
    // Another heap's block: its `requested` is that heap's to write, and it was last written
    // before the program handed `p` to this thread, so reading it here is ordered.
    const size_t content = b->kind == BlockKind::SLAB ? b->slot_size : b->requested;
    void* q = heap.allocate(size);
    std::memcpy(q, p, content < size ? content : size);
    heap.noteMoved(content < size ? content : size);
    phorm_allocator_free(p);
    return q;
}

// ============================================================================
// Public C-style API (consumed by ast.h's Node::operator new in Debug)
// ============================================================================

// Fast path: a slot from the class's first block -- its free list, else its bump cursor.
void* phorm_allocator_alloc(size_t n) {
    ThreadHeap* h = t_heap;
    if (h && n - 1 < FAST_MAX) {   // 1 <= n <= FAST_MAX (n == 0 wraps past it)
        BlockHeader* b = h->classes[g_smallClass[(n + SMALL_STEP - 1) / SMALL_STEP]].available_head;
        if (b) {
            if (void* p = b->free_list) {
                b->free_list = *static_cast<void**>(p);
                ++b->used;
                return p;
            }
            if (b->bump != b->bump_end) {
                void* p = b->bump;
                b->bump += b->slot_size;
                ++b->used;
                return p;
            }
        }
    }
    return currentHeap().allocate(n);
}

// Fast path: a SLAB block of this thread's heap on its class's avail list takes the slot
// back on its free list.
void phorm_allocator_free(void* p) {
    if (!p) return;
    if (Segment* seg = segmentOf(p)) {
        if (seg->kind == SegmentKind::NORMAL && seg->heap == t_heap &&
            !g_bumpMode.load(std::memory_order_relaxed)) {
            const size_t first = seg->span_of[(reinterpret_cast<uintptr_t>(p) & SEGMENT_MASK) >> CHUNK_BITS];
            auto* b = reinterpret_cast<BlockHeader*>(seg->addressOf(first));
            if (first && b->kind == BlockKind::SLAB && b->in_avail) {
                *static_cast<void**>(p) = b->free_list;
                b->free_list = p;
                // The steady state of a class allocating one object at a time keeps its only
                // block: asked here, not behind slabEmptied's call on every free that empties it.
                if (--b->used == 0 && !ThreadHeap::keptWhenEmpty(b)) t_heap->slabEmptied(b);
                return;
            }
        }
    }
    freeSlow(p);
}

void* phorm_allocator_realloc(void* p, size_t n) { return reallocAnywhere(p, n); }
size_t phorm_allocator_usable_size(void* p)      { return usableSize(blockOf(p)); }
PhormAllocatorStats phorm_allocator_stats()      { return currentHeap().stats(); }
void  phorm_allocator_collect()                  { currentHeap().collect(); }
bool  phorm_allocator_owns_region(const void* base) {
    return segmentOf(base) == base;
}
bool  phorm_allocator_owns(const void* p) {
    return segmentOf(p) != nullptr;
}
void  phorm_allocator_set_release_after_ms(int64_t ms) {
    if (ms < 0) throw std::invalid_argument("PhormAllocator: negative release delay");
    g_releaseAfterMs.store(ms, std::memory_order_relaxed);
}
void  phorm_allocator_set_large_placement(bool on) {
    g_largePlacement.store(on, std::memory_order_relaxed);
}
void  phorm_allocator_set_placement_spread(bool on) {
    g_placementSpread.store(on, std::memory_order_relaxed);
}
void  phorm_allocator_reset()                    { currentHeap().reset(); }
void  phorm_allocator_set_bump_mode(bool on)     { g_bumpMode.store(on, std::memory_order_relaxed); }
bool  phorm_allocator_is_bump_mode()             { return g_bumpMode.load(std::memory_order_relaxed); }
