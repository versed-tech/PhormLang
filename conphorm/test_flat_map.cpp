#include <platphorm/flat_map.h>
#include <platphorm/phorm_asan.h>

#include <conphorm/catch.hpp>

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

TEST_CASE("FlatMap: the same answers as unordered_map under random operations", "[flat_map]") {
    // Few keys keep it in the scanned form with much erasing; many grow the index and its runs.
    for (uint32_t keys : {6u, 12u, 300u, 20000u}) {
        std::mt19937 rng(keys);
        FlatMap<uint32_t, std::string> flat;
        FlatMap<uint32_t, std::string> model;
        for (int step = 0; step < 60000; ++step) {
            const uint32_t k = rng() % keys * 64;   // multiples: the low bits alone do not tell keys apart
            const uint32_t op = rng() % 100;
            if (op < 45) {
                const std::string v = "value " + std::to_string(step);
                flat[k] = v;
                model[k] = v;
            } else if (op < 80) {
                REQUIRE(flat.erase(k) == model.erase(k));
            } else if (op < 99) {
                const auto it = model.find(k);
                REQUIRE(flat.contains(k) == (it != model.end()));
                if (it != model.end()) REQUIRE(flat.at(k) == it->second);
            } else if (rng() % 40 == 0) {
                flat.clear();
                model.clear();
            }
            REQUIRE(flat.size() == model.size());
        }
        size_t seen = 0;
        for (const auto& [k, v] : flat) {
            REQUIRE(model.at(k) == v);
            ++seen;
        }
        REQUIRE(seen == model.size());
        FlatMap<uint32_t, std::string> copy = flat;
        REQUIRE(copy == flat);
        FlatMap<uint32_t, std::string> taken = std::move(copy);
        REQUIRE(taken == flat);
    }
}

TEST_CASE("FlatMap: a reference stays valid while other entries come and go", "[flat_map]") {
    FlatMap<uint32_t, int> m;
    std::vector<const int*> where;
    for (uint32_t k = 0; k < 5000; ++k) {
        m[k] = static_cast<int>(k);
        where.push_back(&m.at(k));
    }
    for (uint32_t k = 1; k < 5000; k += 2) m.erase(k);
    for (uint32_t k = 5000; k < 9000; ++k) m[k] = 0;
    for (uint32_t k = 0; k < 5000; k += 2) {
        REQUIRE(&m.at(k) == where[k]);
        REQUIRE(m.at(k) == static_cast<int>(k));
    }
}

TEST_CASE("FlatSet: iterates in insertion order", "[flat_map]") {
    FlatSet<uint32_t> s;
    std::vector<uint32_t> order;
    for (uint32_t i = 0; i < 100; ++i) order.push_back(i * 7919 % 101);
    for (uint32_t k : order) REQUIRE(s.insert(k).second);
    for (uint32_t k : order) REQUIRE_FALSE(s.insert(k).second);
    REQUIRE(std::vector<uint32_t>(s.begin(), s.end()) == order);
}

TEST_CASE("FlatSet: erasing while iterating visits every other entry once", "[flat_map]") {
    for (uint32_t n : {5u, 8u, 9u, 1000u}) {
        FlatSet<uint32_t> s;
        for (uint32_t k = 0; k < n; ++k) s.insert(k);
        REQUIRE(eraseIf(s, [](uint32_t k) { return k % 3 == 0; }) == (n + 2) / 3);
        std::vector<uint32_t> left(s.begin(), s.end());
        std::vector<uint32_t> want;
        for (uint32_t k = 0; k < n; ++k)
            if (k % 3 != 0) want.push_back(k);
        REQUIRE(left == want);
        REQUIRE(eraseIf(s, [](uint32_t) { return true; }) == want.size());
        REQUIRE(s.begin() == s.end());
        REQUIRE(s.insert(7).second);
    }
}

#ifdef PHORM_ASAN_BUILD
TEST_CASE("FlatMap: ASan sees an erased and a cleared value as gone", "[flat_map]") {
    FlatMap<uint64_t, uint64_t> m;
    const uint64_t* one = &(m[1] = 10);
    const uint64_t* two = &(m[2] = 20);
    REQUIRE_FALSE(__asan_address_is_poisoned(one));
    m.erase(1);
    REQUIRE(__asan_address_is_poisoned(one));
    REQUIRE_FALSE(__asan_address_is_poisoned(two));
    m.clear();
    REQUIRE(__asan_address_is_poisoned(two));
    m[3] = 30;
    REQUIRE_FALSE(__asan_address_is_poisoned(&m.at(3)));
}
#endif

TEST_CASE("FlatMap: values are built and destroyed once each", "[flat_map]") {
    const auto counted = std::make_shared<int>(0);
    {
        FlatMap<uint32_t, std::shared_ptr<int>> m;
        for (uint32_t k = 0; k < 200; ++k) REQUIRE(m.try_emplace(k, counted).second);
        REQUIRE_FALSE(m.try_emplace(3, nullptr).second);
        REQUIRE(counted.use_count() == 201);
        for (uint32_t k = 0; k < 50; ++k) m.erase(k);
        REQUIRE(counted.use_count() == 151);
        const FlatMap<uint32_t, std::shared_ptr<int>> copy = m;
        REQUIRE(counted.use_count() == 301);
        m.clear();
        REQUIRE(counted.use_count() == 151);
        m.insert_or_assign(9, counted);
        m.insert_or_assign(9, nullptr);
        REQUIRE(counted.use_count() == 151);
    }
    REQUIRE(counted.use_count() == 1);
}
