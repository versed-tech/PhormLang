#include <platphorm/thin_vector.h>

#include <conphorm/catch.hpp>

#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Long enough that every element owns an allocation: a missed destroy or a double one shows
// under ASan.
static std::string longText(uint32_t n) {
    return "an element too long for the string's own storage " + std::to_string(n);
}

static bool sameElements(const ThinVector<std::string>& thin, const std::vector<std::string>& model) {
    if (thin.size() != model.size() || thin.empty() != model.empty()) return false;
    for (size_t i = 0; i < model.size(); ++i)
        if (thin[i] != model[i] || thin.at(i) != model[i]) return false;
    return true;
}

TEST_CASE("ThinVector: the same answers as std::vector under random operations", "[thin_vector]") {
    std::mt19937 rng(7);
    ThinVector<std::string> thin;
    std::vector<std::string> model;
    for (uint32_t step = 0; step < 20000; ++step) {
        const size_t at = model.empty() ? 0 : rng() % model.size();
        const std::string v = longText(step);
        switch (rng() % 10) {
        case 0: case 1: case 2:
            thin.push_back(v);
            model.push_back(v);
            break;
        case 3:
            thin.insert(thin.begin() + at, v);
            model.insert(model.begin() + static_cast<std::ptrdiff_t>(at), v);
            break;
        case 4: {
            const std::vector<std::string> more = {v, v + "b", v + "c"};
            thin.insert(thin.begin() + at, more.begin(), more.end());
            model.insert(model.begin() + static_cast<std::ptrdiff_t>(at), more.begin(), more.end());
            break;
        }
        case 5: case 6:
            if (model.empty()) break;
            thin.erase(thin.begin() + at);
            model.erase(model.begin() + static_cast<std::ptrdiff_t>(at));
            break;
        case 7: {
            const size_t n = rng() % 40;
            thin.resize(n);
            model.resize(n);
            break;
        }
        case 8:
            if (model.empty()) break;
            // the argument lies in the vector it goes to, which may grow
            thin.push_back(thin[at]);
            model.push_back(model[at]);
            break;
        case 9:
            if (rng() % 20 != 0) break;
            thin.clear();
            model.clear();
            break;
        default:
            throw std::logic_error("no such operation");
        }
        REQUIRE(sameElements(thin, model));
    }
}

TEST_CASE("ThinVector: constructors, copies and moves", "[thin_vector]") {
    const std::vector<std::string> model = {longText(1), longText(2), longText(3)};
    const ThinVector<std::string> fromList = {longText(1), longText(2), longText(3)};
    const ThinVector<std::string> fromRange(model.begin(), model.end());
    REQUIRE(sameElements(fromList, model));
    REQUIRE(fromList == fromRange);

    ThinVector<std::string> copy = fromList;
    copy[0] = "changed";
    REQUIRE(sameElements(fromList, model));   // the copy has its own elements
    REQUIRE_FALSE(copy == fromList);

    ThinVector<std::string> moved = std::move(copy);
    REQUIRE(moved[0] == "changed");
    REQUIRE(copy.empty());
    moved = fromList;
    REQUIRE(moved == fromList);
    moved = std::move(copy);
    REQUIRE(moved.empty());

    const ThinVector<std::string> filled(4, longText(9));
    REQUIRE(sameElements(filled, std::vector<std::string>(4, longText(9))));
    REQUIRE_THROWS_AS(filled.at(4), std::out_of_range);
    REQUIRE_THROWS_AS(ThinVector<std::string>().at(0), std::out_of_range);
}

TEST_CASE("ThinVector: one that never grew allocates nothing", "[thin_vector]") {
    static_assert(sizeof(ThinVector<std::string>) == sizeof(void*));
    ThinVector<std::string> v;
    v.clear();
    v.assign(v.begin(), v.end());
    const ThinVector<std::string> copy = v;
    REQUIRE(v.data() == nullptr);
    REQUIRE(copy.data() == nullptr);
    REQUIRE(copy == v);
}
