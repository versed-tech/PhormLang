#include <transphorm/hashmap.h>

#include <conphorm/catch.hpp>
#include <conphorm/map_reference_check.h>

#include <cstdio>
#include <unordered_map>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <string>

using namespace phorm;

// Helper to generate random data
class RandomDataGenerator_HM {
public:
    RandomDataGenerator_HM(uint32_t seed = 42) : rng(seed), dist(0, 1000000) {}

    int64_t next() {
        return dist(rng);
    }

    std::vector<int64_t> generate_keys(size_t count) {
        std::vector<int64_t> keys;
        keys.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            keys.push_back(next());
        }
        return keys;
    }

private:
    std::mt19937 rng;
    std::uniform_int_distribution<int64_t> dist;
};

// Timer for performance measurements
class Timer_HM {
public:
    void start() {
        start_time = std::chrono::high_resolution_clock::now();
    }

    double elapsed_ms() {
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
            end_time - start_time);
        return duration.count() / 1000.0;
    }

private:
    std::chrono::high_resolution_clock::time_point start_time;
};

/**
 * Core Functionality Tests
 */

TEST_CASE("HashMap: Create and destroy", "[hashmap][core]") {
    HashMap<int, int> map;
    REQUIRE(map.size() == 0);
    REQUIRE(map.empty());
    REQUIRE(map.capacity() >= 16);
}

TEST_CASE("HashMap: Create with custom capacity", "[hashmap][core]") {
    HashMap<int, int> map(128);
    REQUIRE(map.size() == 0);
    REQUIRE(map.capacity() >= 128);
}

TEST_CASE("HashMap: Single insertion and lookup", "[hashmap][core]") {
    HashMap<int, int> map;

    map.insert(42, 100);
    REQUIRE(map.size() == 1);

    int* value = map.find(42);
    REQUIRE(value != nullptr);
    REQUIRE(*value == 100);

    REQUIRE(map.find(99) == nullptr);
}

TEST_CASE("HashMap: Update existing key", "[hashmap][core]") {
    HashMap<int, int> map;

    map.insert(42, 100);
    REQUIRE(map.size() == 1);

    map.insert(42, 200);
    REQUIRE(map.size() == 1);

    int* value = map.find(42);
    REQUIRE(value != nullptr);
    REQUIRE(*value == 200);
}

TEST_CASE("HashMap: Erase key", "[hashmap][core]") {
    HashMap<int, int> map;

    map.insert(42, 100);
    REQUIRE(map.size() == 1);

    bool erased = map.erase(42);
    REQUIRE(erased == true);
    REQUIRE(map.size() == 0);
    REQUIRE(map.find(42) == nullptr);

    erased = map.erase(99);
    REQUIRE(erased == false);
}

TEST_CASE("HashMap: Clear", "[hashmap][core]") {
    HashMap<int, int> map;

    for (int i = 0; i < 10; ++i)
        map.insert(i, i * 10);
    REQUIRE(map.size() == 10);

    size_t cap_before = map.capacity();
    map.clear();
    REQUIRE(map.size() == 0);
    REQUIRE(map.empty());
    REQUIRE(map.capacity() == cap_before);

    bool all_gone = true;
    for (int i = 0; i < 10; ++i)
        if (map.find(i) != nullptr) all_gone = false;
    REQUIRE(all_gone);
}

TEST_CASE("HashMap: Subscript operator", "[hashmap][core]") {
    HashMap<int, int> map;

    map[10] = 100;
    REQUIRE(map.size() == 1);
    REQUIRE(map[10] == 100);

    map[10] = 200;
    REQUIRE(map.size() == 1);
    REQUIRE(map[10] == 200);

    int& ref = map[99];
    REQUIRE(ref == 0);
    REQUIRE(map.size() == 2);
    ref = 999;
    REQUIRE(map[99] == 999);
}

/**
 * Resize / Rehash Tests
 */

TEST_CASE("HashMap: Automatic resize", "[hashmap][resize]") {
    HashMap<int, int> map;

    size_t initial_capacity = map.capacity();
    size_t trigger_size = (initial_capacity * 7) / 8 + 1;

    for (size_t i = 0; i < trigger_size; ++i)
        map.insert(static_cast<int>(i), static_cast<int>(i * 10));

    REQUIRE(map.capacity() > initial_capacity);

    bool all_accessible = true;
    for (size_t i = 0; i < trigger_size; ++i) {
        int* value = map.find(static_cast<int>(i));
        if (!value || *value != static_cast<int>(i * 10))
            all_accessible = false;
    }
    REQUIRE(all_accessible);
}

TEST_CASE("HashMap: Pre-sized capacity avoids resize", "[hashmap][resize]") {
    HashMap<int, int> map(256);
    size_t cap = map.capacity();
    REQUIRE(cap >= 256);

    for (int i = 0; i < 50; ++i)
        map.insert(i, i);
    REQUIRE(map.capacity() == cap);
}

/**
 * Correctness Comparison with std::unordered_map
 */

TEST_CASE("HashMap: Correctness vs std::unordered_map - Random insertions", "[hashmap][correctness]") {
    HashMap<int64_t, int64_t> map;
    std::unordered_map<int64_t, int64_t> reference;

    RandomDataGenerator_HM gen(12345);

    const size_t COUNT = 1000;
    for (size_t i = 0; i < COUNT; ++i) {
        int64_t key = gen.next();
        int64_t value = gen.next();
        map.insert(key, value);
        reference[key] = value;
    }

    requireMapMatchesReference(map, reference);
}

TEST_CASE("HashMap: Correctness vs std::unordered_map - Mixed operations", "[hashmap][correctness]") {
    HashMap<int64_t, int64_t> map;
    std::unordered_map<int64_t, int64_t> reference;

    RandomDataGenerator_HM gen(67890);
    requireMixedOpsMatchReference(map, reference, 500, [&]() { return gen.next(); });
}

/**
 * Copy and Move Semantics
 */

TEST_CASE("HashMap: Copy constructor", "[hashmap][semantics]") {
    HashMap<int, int> original;
    for (int i = 0; i < 20; ++i)
        original.insert(i, i * 100);

    HashMap<int, int> copy(original);
    REQUIRE(copy.size() == original.size());

    bool all_match = true;
    for (int i = 0; i < 20; ++i) {
        int* val = copy.find(i);
        if (!val || *val != i * 100)
            all_match = false;
    }
    REQUIRE(all_match);

    copy.insert(100, 999);
    REQUIRE(copy.size() == 21);
    REQUIRE(original.size() == 20);
    REQUIRE(original.find(100) == nullptr);
}

TEST_CASE("HashMap: Copy assignment", "[hashmap][semantics]") {
    HashMap<int, int> original;
    for (int i = 0; i < 10; ++i)
        original.insert(i, i * 10);

    HashMap<int, int> copy;
    copy.insert(999, 1);
    copy = original;

    REQUIRE(copy.size() == 10);
    REQUIRE(copy.find(999) == nullptr);

    bool all_match = true;
    for (int i = 0; i < 10; ++i) {
        int* val = copy.find(i);
        if (!val || *val != i * 10)
            all_match = false;
    }
    REQUIRE(all_match);
}

TEST_CASE("HashMap: Move constructor", "[hashmap][semantics]") {
    HashMap<int, int> original;
    for (int i = 0; i < 20; ++i)
        original.insert(i, i * 100);

    HashMap<int, int> moved(std::move(original));
    REQUIRE(moved.size() == 20);
    REQUIRE(original.size() == 0); // NOLINT

    bool all_match = true;
    for (int i = 0; i < 20; ++i) {
        int* val = moved.find(i);
        if (!val || *val != i * 100)
            all_match = false;
    }
    REQUIRE(all_match);
}

TEST_CASE("HashMap: Move assignment", "[hashmap][semantics]") {
    HashMap<int, int> original;
    for (int i = 0; i < 10; ++i)
        original.insert(i, i);

    HashMap<int, int> target;
    target.insert(999, 1);
    target = std::move(original);

    REQUIRE(target.size() == 10);
    REQUIRE(target.find(999) == nullptr);
    REQUIRE(original.size() == 0); // NOLINT
}

TEST_CASE("HashMap: Swap", "[hashmap][semantics]") {
    HashMap<int, int> a;
    a.insert(1, 10);
    a.insert(2, 20);

    HashMap<int, int> b;
    b.insert(3, 30);

    a.swap(b);

    REQUIRE(a.size() == 1);
    REQUIRE(a.find(3) != nullptr);
    REQUIRE(*a.find(3) == 30);

    REQUIRE(b.size() == 2);
    REQUIRE(b.find(1) != nullptr);
    REQUIRE(*b.find(1) == 10);
}

/**
 * String Keys and Values
 */

TEST_CASE("HashMap: String keys", "[hashmap][strings]") {
    HashMap<std::string, int> map;

    map.insert("hello", 1);
    map.insert("world", 2);
    map.insert("test", 3);

    REQUIRE(map.size() == 3);
    REQUIRE(*map.find("hello") == 1);
    REQUIRE(*map.find("world") == 2);
    REQUIRE(*map.find("test") == 3);
    REQUIRE(map.find("missing") == nullptr);
}

TEST_CASE("HashMap: String keys and values", "[hashmap][strings]") {
    HashMap<std::string, std::string> map;

    map.insert("key1", "value1");
    map.insert("key2", "value2");

    REQUIRE(*map.find("key1") == "value1");
    REQUIRE(*map.find("key2") == "value2");

    map.insert("key1", "updated");
    REQUIRE(*map.find("key1") == "updated");

    map.erase("key2");
    REQUIRE(map.find("key2") == nullptr);
    REQUIRE(map.size() == 1);
}

TEST_CASE("HashMap: String subscript", "[hashmap][strings]") {
    HashMap<std::string, std::string> map;
    map["greeting"] = "hello";
    REQUIRE(map["greeting"] == "hello");
    REQUIRE(map.size() == 1);
}

/**
 * Edge Cases
 */

TEST_CASE("HashMap: Zero and negative keys", "[hashmap][edge]") {
    HashMap<int64_t, int64_t> map;

    map.insert(0, 100);
    map.insert(-1, 200);
    map.insert(-1000, 300);
    map.insert(INT64_MIN, 400);
    map.insert(INT64_MAX, 500);

    REQUIRE(*map.find(0) == 100);
    REQUIRE(*map.find(-1) == 200);
    REQUIRE(*map.find(-1000) == 300);
    REQUIRE(*map.find(INT64_MIN) == 400);
    REQUIRE(*map.find(INT64_MAX) == 500);
    REQUIRE(map.size() == 5);
}

TEST_CASE("HashMap: Delete and re-insert", "[hashmap][edge]") {
    HashMap<int, int> map;

    for (int i = 0; i < 50; ++i)
        map.insert(i, i * 10);

    bool all_erased = true;
    for (int i = 0; i < 50; ++i) {
        if (!map.erase(i)) all_erased = false;
    }
    REQUIRE(all_erased);
    REQUIRE(map.size() == 0);

    for (int i = 0; i < 50; ++i)
        map.insert(i, i * 20);
    REQUIRE(map.size() == 50);

    bool all_correct = true;
    for (int i = 0; i < 50; ++i) {
        int* value = map.find(i);
        if (!value || *value != i * 20)
            all_correct = false;
    }
    REQUIRE(all_correct);
}

TEST_CASE("HashMap: Single element", "[hashmap][edge]") {
    HashMap<int, int> map;
    map.insert(42, 99);
    REQUIRE(map.size() == 1);
    REQUIRE(!map.empty());
    REQUIRE(*map.find(42) == 99);

    map.erase(42);
    REQUIRE(map.size() == 0);
    REQUIRE(map.empty());
    REQUIRE(map.find(42) == nullptr);
}

TEST_CASE("HashMap: Duplicate inserts", "[hashmap][edge]") {
    HashMap<int, int> map;

    for (int v = 0; v < 100; ++v)
        map.insert(7, v);

    REQUIRE(map.size() == 1);
    REQUIRE(*map.find(7) == 99);
}

TEST_CASE("HashMap: Large number of entries", "[hashmap][edge]") {
    HashMap<int, int> map;

    const int N = 10000;
    for (int i = 0; i < N; ++i)
        map.insert(i, i * 3);
    REQUIRE(map.size() == static_cast<size_t>(N));

    bool all_found = true;
    for (int i = 0; i < N; ++i) {
        int* val = map.find(i);
        if (!val || *val != i * 3)
            all_found = false;
    }
    REQUIRE(all_found);

    bool all_even_erased = true;
    for (int i = 0; i < N; i += 2) {
        if (!map.erase(i)) all_even_erased = false;
    }
    REQUIRE(all_even_erased);
    REQUIRE(map.size() == static_cast<size_t>(N / 2));

    bool post_erase_ok = true;
    for (int i = 0; i < N; ++i) {
        if (i % 2 == 0) {
            if (map.find(i) != nullptr) post_erase_ok = false;
        } else {
            int* val = map.find(i);
            if (!val || *val != i * 3) post_erase_ok = false;
        }
    }
    REQUIRE(post_erase_ok);
}

TEST_CASE("HashMap: Clear and reuse", "[hashmap][edge]") {
    HashMap<int, int> map;

    bool all_rounds_ok = true;
    for (int round = 0; round < 5; ++round) {
        for (int i = 0; i < 100; ++i)
            map.insert(i + round * 1000, i);
        if (map.size() != 100) all_rounds_ok = false;
        map.clear();
        if (map.size() != 0) all_rounds_ok = false;
    }
    REQUIRE(all_rounds_ok);
}

TEST_CASE("HashMap: Find on empty map", "[hashmap][edge]") {
    HashMap<int, int> map;
    REQUIRE(map.find(0) == nullptr);
    REQUIRE(map.find(42) == nullptr);
    REQUIRE(map.find(-1) == nullptr);
}

TEST_CASE("HashMap: Erase on empty map", "[hashmap][edge]") {
    HashMap<int, int> map;
    REQUIRE(map.erase(0) == false);
    REQUIRE(map.erase(42) == false);
}

/**
 * Performance Benchmarks (hidden by default)
 */

// `count` random keys, then `count` random values, from a generator seeded with `seed`.
struct PerfInput_HM {
    std::vector<int64_t> keys;
    std::vector<int64_t> values;
    PerfInput_HM(size_t count, uint32_t seed) {
        RandomDataGenerator_HM gen(seed);
        keys = gen.generate_keys(count);
        values = gen.generate_keys(count);
    }
    // Every (key, value) pair into `map` / `reference`.
    void fill(HashMap<int64_t, int64_t>& map) const {
        for (size_t i = 0; i < keys.size(); ++i) map.insert(keys[i], values[i]);
    }
    void fill(std::unordered_map<int64_t, int64_t>& reference) const {
        for (size_t i = 0; i < keys.size(); ++i) reference[keys[i]] = values[i];
    }
};

// Prints a timing pair under `title`, with the ratio.
static void printVsStd(const std::string& title, double hashmap_time, double std_time) {
    printf("\n=== %s ===\n", title.c_str());
    printf("HashMap:             %.2f ms\n", hashmap_time);
    printf("std::unordered_map:  %.2f ms\n", std_time);
    printf("Ratio (HashMap/std): %.2fx\n\n", hashmap_time / std_time);
}

// HashMap within `releaseFactor` of std (a Debug build within 15x).
static void requireWithinStd(double hashmap_time, double std_time, double releaseFactor) {
#ifdef _DEBUG
    (void)releaseFactor;
    REQUIRE(hashmap_time < std_time * 15.0);
#else
    REQUIRE(hashmap_time < std_time * releaseFactor);
#endif
}

TEST_CASE("HashMap: Performance vs std::unordered_map - Insertions", "[.benchmark][hashmap][performance]") {
    const size_t COUNT = 100000;
    const PerfInput_HM in(COUNT, 11111);

    Timer_HM timer;

    timer.start();
    HashMap<int64_t, int64_t> map;
    in.fill(map);
    double hashmap_time = timer.elapsed_ms();

    timer.start();
    std::unordered_map<int64_t, int64_t> reference;
    in.fill(reference);
    double std_time = timer.elapsed_ms();

    printVsStd("INSERT " + std::to_string(COUNT) + " entries", hashmap_time, std_time);
    requireWithinStd(hashmap_time, std_time, 5.0);
}

TEST_CASE("HashMap: Performance vs std::unordered_map - Lookups", "[.benchmark][hashmap][performance]") {
    const size_t COUNT = 100000;
    const PerfInput_HM in(COUNT, 22222);
    const std::vector<int64_t>& keys = in.keys;

    HashMap<int64_t, int64_t> map;
    std::unordered_map<int64_t, int64_t> reference;
    in.fill(map);
    in.fill(reference);

    Timer_HM timer;

    timer.start();
    int64_t hashmap_sum = 0;
    for (size_t i = 0; i < COUNT; ++i) {
        int64_t* value = map.find(keys[i]);
        if (value) hashmap_sum += *value;
    }
    double hashmap_time = timer.elapsed_ms();

    timer.start();
    int64_t std_sum = 0;
    for (size_t i = 0; i < COUNT; ++i) {
        auto it = reference.find(keys[i]);
        if (it != reference.end()) std_sum += it->second;
    }
    double std_time = timer.elapsed_ms();

    printVsStd("LOOKUP " + std::to_string(COUNT) + " entries", hashmap_time, std_time);

    REQUIRE(hashmap_sum == std_sum);
    REQUIRE(hashmap_time < std_time * 2.5);
}

TEST_CASE("HashMap: Performance vs std::unordered_map - Deletions", "[.benchmark][hashmap][performance]") {
    const size_t COUNT = 50000;
    const PerfInput_HM in(COUNT, 33333);
    const std::vector<int64_t>& keys = in.keys;

    Timer_HM timer;

    HashMap<int64_t, int64_t> map;
    in.fill(map);
    timer.start();
    for (size_t i = 0; i < COUNT / 2; ++i)
        map.erase(keys[i]);
    double hashmap_time = timer.elapsed_ms();

    std::unordered_map<int64_t, int64_t> reference;
    in.fill(reference);
    timer.start();
    for (size_t i = 0; i < COUNT / 2; ++i)
        reference.erase(keys[i]);
    double std_time = timer.elapsed_ms();

    printVsStd("DELETE " + std::to_string(COUNT / 2) + " entries", hashmap_time, std_time);
    requireWithinStd(hashmap_time, std_time, 3.0);
}

TEST_CASE("HashMap: Performance vs std::unordered_map - Mixed workload", "[.benchmark][hashmap][performance]") {
    const size_t COUNT = 50000;
    const PerfInput_HM in(COUNT, 44444);
    const std::vector<int64_t>& keys = in.keys;
    const std::vector<int64_t>& values = in.values;

    Timer_HM timer;

    timer.start();
    HashMap<int64_t, int64_t> map;
    in.fill(map);
    for (size_t i = 0; i < COUNT / 2; ++i) {
        int64_t* val = map.find(keys[i]);
        (void)val;
    }
    for (size_t i = 0; i < COUNT / 4; ++i)
        map.erase(keys[i]);
    for (size_t i = COUNT / 4; i < COUNT / 2; ++i)
        map.insert(keys[i], values[i] * 2);
    double hashmap_time = timer.elapsed_ms();

    timer.start();
    std::unordered_map<int64_t, int64_t> reference;
    in.fill(reference);
    for (size_t i = 0; i < COUNT / 2; ++i) {
        auto it = reference.find(keys[i]);
        (void)it;
    }
    for (size_t i = 0; i < COUNT / 4; ++i)
        reference.erase(keys[i]);
    for (size_t i = COUNT / 4; i < COUNT / 2; ++i)
        reference[keys[i]] = values[i] * 2;
    double std_time = timer.elapsed_ms();

    printVsStd("MIXED WORKLOAD (" + std::to_string(COUNT * 2) + " ops)", hashmap_time, std_time);
    requireWithinStd(hashmap_time, std_time, 3.0);
}
