// PhormAllocator (transphorm/allocator.cpp) correctness, through its public API: size-class
// rounding, realloc in place and by copy, spans that split and coalesce, release of idle
// memory, and reset.

#include <platphorm/allocator.h>
#include <platphorm/phorm_asan.h>   // PHORM_ASAN_BUILD; the poison queries

#include <transphorm/code_image.h>  // StableSlotArray

#include <conphorm/catch.hpp>

#include <cstdint>
#include <cstring>
#include <future>
#include <thread>
#include <utility>
#include <vector>

// Above 128 KB a request is LARGE: one object in a span of segment slices. Above 16 MB it is
// HUGE: its own OS region.
constexpr size_t kLarge = 200000;
constexpr size_t kHuge  = 20u * 1024u * 1024u;

TEST_CASE("PhormAllocator: every size gets a class that holds it, wasting at most 25%",
          "[phorm_allocator]") {
    for (size_t n = 1; n <= 140000; ++n) {
        void* p = phorm_allocator_alloc(n);
        const size_t usable = phorm_allocator_usable_size(p);
        INFO("n = " << n << ", usable = " << usable);
        REQUIRE(usable >= n);
        if (n <= 256) REQUIRE(usable - n < 8);               // 8-byte steps
        else if (n <= 131072) REQUIRE(usable * 4 <= n * 5);  // four classes per power of two
        phorm_allocator_free(p);
    }
}

TEST_CASE("PhormAllocator: realloc grows in place within the block, copies past it",
          "[phorm_allocator]") {
    char* p = static_cast<char*>(phorm_allocator_alloc(300));
    const size_t usable = phorm_allocator_usable_size(p);
    for (size_t i = 0; i < 300; ++i) p[i] = static_cast<char>(i);

    REQUIRE(phorm_allocator_realloc(p, usable) == p);       // still fits the class

    char* q = static_cast<char*>(phorm_allocator_realloc(p, usable + 1));
    REQUIRE(q != p);
    for (size_t i = 0; i < 300; ++i) REQUIRE(q[i] == static_cast<char>(i));

    // Into a medium slab, a LARGE span, a longer span, then a HUGE region: contents survive.
    char* r = static_cast<char*>(phorm_allocator_realloc(q, 40000));
    for (size_t i = 0; i < 300; ++i) REQUIRE(r[i] == static_cast<char>(i));
    r[39999] = 7;
    char* s = static_cast<char*>(phorm_allocator_realloc(r, kLarge));
    REQUIRE(s[39999] == 7);
    for (size_t i = 0; i < 300; ++i) REQUIRE(s[i] == static_cast<char>(i));
    s[kLarge - 1] = 9;
    char* t = static_cast<char*>(phorm_allocator_realloc(s, 4 * kLarge));
    REQUIRE(t[39999] == 7);
    REQUIRE(t[kLarge - 1] == 9);
    char* u = static_cast<char*>(phorm_allocator_realloc(t, kHuge));
    REQUIRE(u[39999] == 7);
    REQUIRE(u[kLarge - 1] == 9);

    REQUIRE(phorm_allocator_realloc(nullptr, 64) != nullptr);   // realloc(null) allocates
    REQUIRE(phorm_allocator_realloc(u, 0) == nullptr);          // realloc(p, 0) frees
}

TEST_CASE("PhormAllocator: a pointer anywhere in a multi-slice block finds its block",
          "[phorm_allocator]") {
    // Medium slots sit past the first 64 KB of their 1 MB span, where masking a pointer to
    // 64 KB would land on user data; the block map must still find the header.
    std::vector<void*> slots;
    for (int i = 0; i < 12; ++i) slots.push_back(phorm_allocator_alloc(100000));
    for (void* p : slots) REQUIRE(phorm_allocator_usable_size(p) >= 100000);
    for (void* p : slots) phorm_allocator_free(p);
    void* huge = phorm_allocator_alloc(kHuge);
    REQUIRE(phorm_allocator_usable_size(huge) >= kHuge);
    phorm_allocator_free(huge);
}

TEST_CASE("PhormAllocator: a new thread makes only the blocks it uses", "[phorm_allocator]") {
    // A thread takes over a heap an earlier one left, if there is any, and that one has blocks.
    // So each thread here holds its heap until one of them gets a new one.
    constexpr int kThreads = 256;
    std::promise<void> over;
    const std::shared_future<void> ended = over.get_future().share();
    std::vector<std::thread> threads;
    bool found = false;
    size_t after = 0;
    while (!found && threads.size() < kThreads) {
        std::promise<std::pair<size_t, size_t>> made;   // before the first allocation, and after
        std::future<std::pair<size_t, size_t>> counts = made.get_future();
        threads.emplace_back([made = std::move(made), ended]() mutable {
            const size_t before = phorm_allocator_stats().slabFresh;
            void* p = phorm_allocator_alloc(40);
            const size_t now = phorm_allocator_stats().slabFresh;
            phorm_allocator_free(p);
            made.set_value({before, now});
            ended.wait();
        });
        const std::pair<size_t, size_t> c = counts.get();
        found = c.first == 0;
        after = c.second;
    }
    over.set_value();
    for (std::thread& t : threads) t.join();
    REQUIRE(found);
    REQUIRE(after == 1);
}

// Turns large-block placement off for a test of span reuse, which compares addresses:
// placed, a reused span's data can sit at a different offset into it.
struct NoPlacement {
    NoPlacement() { phorm_allocator_set_large_placement(false); }
    ~NoPlacement() { phorm_allocator_set_large_placement(true); }
};

TEST_CASE("PhormAllocator: freed space coalesces and is reused at the same address",
          "[phorm_allocator]") {
    NoPlacement unplaced;
    void* a = phorm_allocator_alloc(3 * kLarge);
    phorm_allocator_free(a);
    void* b = phorm_allocator_alloc(3 * kLarge);
    REQUIRE(b == a);             // the span just freed
    phorm_allocator_free(b);

    // A smaller request is served from free space, not a new segment. (Which span it takes
    // depends on what earlier frees left in the smaller bins: it takes the first that fits,
    // from its own bin up, rather than splitting a larger one.)
    void* big = phorm_allocator_alloc(4 * 1024 * 1024);
    phorm_allocator_free(big);
    const PhormAllocatorStats before = phorm_allocator_stats();
    void* small = phorm_allocator_alloc(kLarge);
    REQUIRE(phorm_allocator_stats().segmentsReserved == before.segmentsReserved);
    phorm_allocator_free(small);

    // Neighbours freed in either order merge back into one span.
    void* x = phorm_allocator_alloc(kLarge);
    void* y = phorm_allocator_alloc(kLarge);
    void* z = phorm_allocator_alloc(kLarge);
    phorm_allocator_free(x);
    phorm_allocator_free(z);
    phorm_allocator_free(y);
    void* whole = phorm_allocator_alloc(3 * kLarge);
    REQUIRE(whole == x);
    phorm_allocator_free(whole);
}

// Restores the default release delay however the test exits.
struct ReleaseDelay {
    explicit ReleaseDelay(int64_t ms) { phorm_allocator_set_release_after_ms(ms); }
    ~ReleaseDelay() { phorm_allocator_set_release_after_ms(1000); }
};

TEST_CASE("PhormAllocator: freed memory is reused while recent, released once idle",
          "[phorm_allocator]") {
    constexpr size_t kSize = 50000;   // a medium class: a handful of slots per 1 MB span
    constexpr int kObjects = 200;     // so many spans

    auto fill = [] {
        std::vector<void*> v;
        for (int i = 0; i < kObjects; ++i) v.push_back(phorm_allocator_alloc(kSize));
        return v;
    };
    auto drain = [](std::vector<void*>& v) { for (void* p : v) phorm_allocator_free(p); };

    {
        ReleaseDelay keep(60'000);   // nothing gets old enough to release during the test
        std::vector<void*> first = fill();
        drain(first);
        const PhormAllocatorStats a = phorm_allocator_stats();
        std::vector<void*> second = fill();   // served by the freed, still-committed spans
        const PhormAllocatorStats b = phorm_allocator_stats();
        REQUIRE(b.segmentsReserved == a.segmentsReserved);
        REQUIRE(b.bytesDecommitted == a.bytesDecommitted);
        drain(second);
    }
    {
        ReleaseDelay now(0);         // free pages go back to the OS at the next free
        std::vector<void*> objs = fill();
        const PhormAllocatorStats a = phorm_allocator_stats();
        drain(objs);
        const PhormAllocatorStats b = phorm_allocator_stats();
        REQUIRE(b.bytesDecommitted > a.bytesDecommitted);
        // Decommitted space is recommitted when used again, and still serves.
        std::vector<void*> again = fill();
        for (void* p : again) std::memset(p, 0x5A, kSize);
        drain(again);
    }
}

TEST_CASE("PhormAllocator: an entirely free, idle segment goes back to the OS",
          "[phorm_allocator]") {
    ReleaseDelay now(0);
    // A 16 MB object takes half a segment: three of them need at least two segments.
    std::vector<void*> big;
    for (int i = 0; i < 3; ++i) big.push_back(phorm_allocator_alloc(16u * 1024u * 1024u - 4096));
    const PhormAllocatorStats a = phorm_allocator_stats();
    for (void* p : big) phorm_allocator_free(p);
    phorm_allocator_free(phorm_allocator_alloc(kLarge));   // one more free runs the release check
    const PhormAllocatorStats b = phorm_allocator_stats();
    REQUIRE(b.segmentsReleased > a.segmentsReleased);
}

#ifdef PHORM_ASAN_BUILD
// ASan keeps no shadow for memory mapped by hand, so whoever maps it owns its shadow. A range
// that goes back to the OS goes back addressable: its next owner can be the Windows heap, which
// never sets shadow, and poison left there is a use-after-poison in code that did nothing wrong
// (seen inside a driver's DLL at process exit).
TEST_CASE("PhormAllocator: memory released to the OS is not left poisoned", "[phorm_allocator]") {
    uint8_t* huge = static_cast<uint8_t*>(phorm_allocator_alloc(kHuge));
    phorm_allocator_free(huge);
    REQUIRE(__asan_region_is_poisoned(huge, kHuge) == nullptr);
}

TEST_CASE("StableSlotArray: memory released to the OS is not left poisoned", "[phorm_allocator]") {
    void** slots = nullptr;
    size_t bytes = 0;
    {
        StableSlotArray table;
        table.resize(3, nullptr);
        slots = table.data();
        bytes = table.committedBytes_;
        // While the table lives, a write past its logical end is caught.
        REQUIRE(__asan_address_is_poisoned(slots + 3));
    }
    REQUIRE(__asan_region_is_poisoned(slots, bytes) == nullptr);
}

// An owner that leaves poison behind is still possible (code outside this tree), and the next
// mapping at those addresses inherits it: the allocator must mark what it commits addressable, or its
// first write to it is a use-after-poison (inside allocSpan). A HUGE block is its own OS region, released at its free, and the next one of
// the same size is placed in the hole it left -- which is poisoned here as an earlier owner
// would have left it.
TEST_CASE("PhormAllocator: memory an earlier owner poisoned is addressable when handed out",
          "[phorm_allocator]") {
    uint8_t* first = static_cast<uint8_t*>(phorm_allocator_alloc(kHuge));
    phorm_allocator_free(first);
    __asan_poison_memory_region(first, kHuge);
    uint8_t* again = static_cast<uint8_t*>(phorm_allocator_alloc(kHuge));
    if (!(again < first + kHuge && first < again + kHuge)) {
        __asan_unpoison_memory_region(first, kHuge);
        FAIL("the second HUGE block was not placed where the first was: nothing was tested");
    }
    REQUIRE(__asan_region_is_poisoned(again, kHuge) == nullptr);
    std::memset(again, 0x5A, kHuge);
    phorm_allocator_free(again);
}
#endif

TEST_CASE("PhormAllocator: large blocks used together get different cache-set offsets",
          "[phorm_allocator]") {
    // Three same-size arrays, the struct-of-arrays shape: each starts on a 64 KB slice, so
    // at the same data offset they would share a set at every index on every cache level.
    std::vector<uint8_t*> arrays;
    for (int i = 0; i < 3; ++i)
        arrays.push_back(static_cast<uint8_t*>(phorm_allocator_alloc(512 * 1024)));
    auto residue = [](const void* p) { return reinterpret_cast<uintptr_t>(p) & 4095u; };
    CHECK(residue(arrays[0]) != residue(arrays[1]));
    CHECK(residue(arrays[0]) != residue(arrays[2]));
    CHECK(residue(arrays[1]) != residue(arrays[2]));
    for (uint8_t* a : arrays) {
        CHECK(reinterpret_cast<uintptr_t>(a) % 64 == 0);           // cache-line aligned
        CHECK(phorm_allocator_usable_size(a) >= 512 * 1024);       // the shift is not taken
        std::memset(a, 0x5A, 512 * 1024);                          //   out of the request
    }
    // A shifted block grows in place and frees like any other.
    uint8_t* grown = static_cast<uint8_t*>(
        phorm_allocator_realloc(arrays[1], phorm_allocator_usable_size(arrays[1])));
    CHECK(grown == arrays[1]);
    CHECK(grown[512 * 1024 - 1] == 0x5A);
    for (uint8_t* a : arrays) phorm_allocator_free(a);
}

TEST_CASE("PhormAllocator: spread placement keeps moved large blocks far apart",
          "[phorm_allocator]") {
    // The lowest free residue put matmul's arrays 64 bytes apart mod 4096, so a store to one
    // matched the low 12 bits of a load from another eight doubles later (4K aliasing). With
    // spread, a moved block takes the free residue farthest from the recent ones: 8 recent
    // residues leave a gap of at least 8 slots on the ring of 64, so every pair of these three
    // is at least 4 slots (256 bytes) apart, circularly.
    phorm_allocator_set_placement_spread(true);
    std::vector<uint8_t*> arrays;
    for (int i = 0; i < 3; ++i)
        arrays.push_back(static_cast<uint8_t*>(phorm_allocator_alloc(512 * 1024)));
    auto residue = [](const void* p) { return static_cast<unsigned>(reinterpret_cast<uintptr_t>(p) & 4095u); };
    auto apart = [&](const void* x, const void* y) {
        const unsigned d = (residue(x) - residue(y)) & 4095u;
        return d < 4096 - d ? d : 4096 - d;
    };
    CHECK(apart(arrays[0], arrays[1]) >= 256);
    CHECK(apart(arrays[0], arrays[2]) >= 256);
    CHECK(apart(arrays[1], arrays[2]) >= 256);
    for (uint8_t* a : arrays) phorm_allocator_free(a);
}

TEST_CASE("PhormAllocator: many live LARGE blocks free in any order", "[phorm_allocator]") {
    std::vector<void*> blocks;
    for (int i = 0; i < 200; ++i) {
        auto* p = static_cast<uint32_t*>(phorm_allocator_alloc(kLarge + size_t(i) * 4096));
        p[0] = uint32_t(i);
        blocks.push_back(p);
    }
    for (size_t i = 0; i < blocks.size(); i += 2) {    // every other one, then the rest
        REQUIRE(static_cast<uint32_t*>(blocks[i])[0] == uint32_t(i));
        phorm_allocator_free(blocks[i]);
    }
    for (size_t i = 1; i < blocks.size(); i += 2) {
        REQUIRE(static_cast<uint32_t*>(blocks[i])[0] == uint32_t(i));
        phorm_allocator_free(blocks[i]);
    }
}
