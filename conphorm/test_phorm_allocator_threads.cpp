// PhormAllocator across threads (transphorm/allocator.cpp): a free on a thread that does not
// own the block, a free into the heap of a thread that has exited, and many threads
// allocating and freeing each other's blocks at once.

#include <platphorm/allocator.h>

#include <conphorm/catch.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

// A block filled with a byte pattern derived from its size and a tag, checked before it is
// freed, so a slot handed out twice or corrupted by a stray write shows up as a mismatch.
struct Marked { uint8_t* p; size_t size; uint8_t tag; };

Marked allocMarked(size_t size, uint8_t tag) {
    auto* p = static_cast<uint8_t*>(phorm_allocator_alloc(size));
    std::memset(p, tag, size);
    return {p, size, tag};
}

bool intact(const Marked& m) {
    for (size_t i = 0; i < m.size; i += 61) if (m.p[i] != m.tag) return false;
    return m.p[m.size - 1] == m.tag;
}

std::vector<size_t> mixedSizes(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> kind(0, 9);
    std::uniform_int_distribution<size_t> small(1, 512), medium(513, 128 * 1024),
        huge(128 * 1024 + 1, 600 * 1024);
    std::vector<size_t> out(count);
    for (size_t& s : out) {
        const int k = kind(rng);
        s = k < 7 ? small(rng) : k < 9 ? medium(rng) : huge(rng);
    }
    return out;
}

}  // namespace

TEST_CASE("PhormAllocator: a block freed on another thread goes back to its owner's heap",
          "[phorm_allocator][threads]") {
    const std::vector<size_t> sizes = mixedSizes(2000, 11);
    std::vector<Marked> blocks;
    std::mutex m;
    std::condition_variable cv;
    bool handedOver = false, freedByMain = false;
    PhormAllocatorStats afterDrain{};

    std::thread owner([&] {
        for (size_t i = 0; i < sizes.size(); ++i)
            blocks.push_back(allocMarked(sizes[i], uint8_t(i)));
        const PhormAllocatorStats before = phorm_allocator_stats();
        {
            std::lock_guard<std::mutex> lk(m);
            handedOver = true;
        }
        cv.notify_all();
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return freedByMain; });
        lk.unlock();
        phorm_allocator_collect();   // the owner applies the frees made on the main thread
        afterDrain = phorm_allocator_stats();
        afterDrain.remoteFreesApplied -= before.remoteFreesApplied;
    });

    {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return handedOver; });
    }
    for (const Marked& b : blocks) REQUIRE(intact(b));
    for (const Marked& b : blocks) phorm_allocator_free(b.p);
    {
        std::lock_guard<std::mutex> lk(m);
        freedByMain = true;
    }
    cv.notify_all();
    owner.join();
    REQUIRE(afterDrain.remoteFreesApplied == sizes.size());
}

TEST_CASE("PhormAllocator: blocks outlive the thread that allocated them",
          "[phorm_allocator][threads]") {
    std::vector<Marked> orphans;
    std::thread([&] {
        const std::vector<size_t> sizes = mixedSizes(1000, 12);
        for (size_t i = 0; i < sizes.size(); ++i)
            orphans.push_back(allocMarked(sizes[i], uint8_t(i * 7)));
    }).join();
    // The owner has exited and abandoned its heap: these frees go through the abandoned path.
    for (const Marked& b : orphans) REQUIRE(intact(b));
    for (const Marked& b : orphans) phorm_allocator_free(b.p);

    // Threads that start afterwards adopt abandoned heaps and allocate normally.
    for (int t = 0; t < 8; ++t) {
        std::thread([&] {
            Marked a = allocMarked(100, 5), b = allocMarked(70000, 6), c = allocMarked(300000, 7);
            REQUIRE((intact(a) && intact(b) && intact(c)));
            phorm_allocator_free(a.p);
            phorm_allocator_free(b.p);
            phorm_allocator_free(c.p);
        }).join();
    }
}

TEST_CASE("PhormAllocator: threads allocating and freeing each other's blocks",
          "[phorm_allocator][threads]") {
    constexpr int kThreads = 4;
    constexpr int kOpsPerThread = 60'000;
    std::mutex qm;
    std::deque<Marked> queue;          // blocks waiting for some other thread to free them
    std::atomic<int> corrupt{0};

    auto worker = [&](int id) {
        const std::vector<size_t> sizes = mixedSizes(kOpsPerThread, 100 + uint32_t(id));
        std::vector<Marked> mine;
        for (int i = 0; i < kOpsPerThread; ++i) {
            Marked b = allocMarked(sizes[size_t(i)], uint8_t(id * 31 + i));
            if (i % 3 == 0) {
                mine.push_back(b);                     // freed locally later
            } else {
                std::lock_guard<std::mutex> lk(qm);
                queue.push_back(b);                    // freed by whoever pops it
            }
            Marked other{};
            bool got = false;
            {
                std::lock_guard<std::mutex> lk(qm);
                if (queue.size() > 64) {
                    other = queue.front();
                    queue.pop_front();
                    got = true;
                }
            }
            if (got) {
                if (!intact(other)) ++corrupt;
                phorm_allocator_free(other.p);
            }
            if (mine.size() > 32) {
                if (!intact(mine.front())) ++corrupt;
                phorm_allocator_free(mine.front().p);
                mine.erase(mine.begin());
            }
        }
        for (const Marked& b : mine) {
            if (!intact(b)) ++corrupt;
            phorm_allocator_free(b.p);
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) threads.emplace_back(worker, t);
    for (std::thread& t : threads) t.join();
    for (const Marked& b : queue) {
        if (!intact(b)) ++corrupt;
        phorm_allocator_free(b.p);
    }
    REQUIRE(corrupt.load() == 0);
}
