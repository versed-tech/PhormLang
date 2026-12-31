#include <transphorm/cfg/transforms/lane_logic.h>

#include <algorithm>
#include <stdexcept>

// See lane_logic.h for the contract.

// Test i's truth table within one word, for the six tests a word's 64 entries tell apart.
constexpr uint64_t kWordOfTest[6] = {0xAAAAAAAAAAAAAAAAull, 0xCCCCCCCCCCCCCCCCull, 0xF0F0F0F0F0F0F0F0ull,
                                     0xFF00FF00FF00FF00ull, 0xFFFF0000FFFF0000ull, 0xFFFFFFFF00000000ull};

LaneFn LaneFn::always() { return ~LaneFn{}; }

LaneFn LaneFn::test(int i) {
    if (i < 0 || i >= kMaxLaneTests) throw std::runtime_error("LaneFn::test: no such test");
    LaneFn f;
    for (int k = 0; k < 4; ++k)
        f.w[k] = i < 6 ? kWordOfTest[i] : (k >> (i - 6)) & 1 ? ~0ull : 0;
    return f;
}

LaneFn LaneFn::operator&(const LaneFn& o) const {
    LaneFn f;
    for (int k = 0; k < 4; ++k) f.w[k] = w[k] & o.w[k];
    return f;
}

LaneFn LaneFn::operator|(const LaneFn& o) const {
    LaneFn f;
    for (int k = 0; k < 4; ++k) f.w[k] = w[k] | o.w[k];
    return f;
}

LaneFn LaneFn::operator~() const {
    LaneFn f;
    for (int k = 0; k < 4; ++k) f.w[k] = ~w[k];
    return f;
}

bool LaneFn::operator==(const LaneFn& o) const { return std::equal(w, w + 4, o.w); }

bool LaneFn::never() const { return *this == LaneFn{}; }

LaneFn LaneFn::where(int i, bool holds) const {
    const LaneFn kept = *this & (holds ? test(i) : ~test(i));
    LaneFn f;
    for (int k = 0; k < 4; ++k) {
        if (i < 6) {
            const int by = 1 << i;
            f.w[k] = kept.w[k] | (holds ? kept.w[k] >> by : kept.w[k] << by);
        } else {
            f.w[k] = kept.w[k] | kept.w[k ^ (1 << (i - 6))];
        }
    }
    return f;
}

bool LaneFn::dependsOn(int i) const { return !(where(i, false) == where(i, true)); }

LaneFn irredundantSum(const LaneFn& atLeast, const LaneFn& atMost, LaneSum& out) {
    if (atLeast.never()) return LaneFn{};
    if (atMost == LaneFn::always()) {
        out.push_back(LaneProduct{});
        return LaneFn::always();
    }
    int i = 0;
    while (i < kMaxLaneTests && !atLeast.dependsOn(i) && !atMost.dependsOn(i)) ++i;
    if (i == kMaxLaneTests) throw std::runtime_error("irredundantSum: the bounds cross");
    const LaneFn least0 = atLeast.where(i, false), least1 = atLeast.where(i, true);
    const LaneFn most0 = atMost.where(i, false), most1 = atMost.where(i, true);
    // What only a product naming the test can cover, on either side, then the rest without it.
    const size_t from0 = out.size();
    const LaneFn sum0 = irredundantSum(least0 & ~most1, most0, out);
    const size_t from1 = out.size();
    const LaneFn sum1 = irredundantSum(least1 & ~most0, most1, out);
    const uint8_t bit = static_cast<uint8_t>(1u << i);
    for (size_t k = from0; k < from1; ++k) out[k].no |= bit;
    for (size_t k = from1; k < out.size(); ++k) out[k].yes |= bit;
    const LaneFn sum = irredundantSum((least0 & ~sum0) | (least1 & ~sum1), most0 & most1, out);
    return (~LaneFn::test(i) & sum0) | (LaneFn::test(i) & sum1) | sum;
}

int LaneLogic::add(const LaneFn& f, const LaneFn& cannotHappen, size_t mostProducts) {
    LaneSum sum;
    irredundantSum(f & ~cannotHappen, f | cannotHappen, sum);
    const bool constant = sum.empty() || sum[0] == LaneProduct{};
    if (constant || sum.size() > mostProducts) return -1;
    return addSum(sum);
}

int LaneLogic::addNode(const LaneNode& n) {
    const auto at = std::find(nodes.begin(), nodes.end(), n);
    if (at != nodes.end()) return static_cast<int>(at - nodes.begin());
    nodes.push_back(n);
    return static_cast<int>(nodes.size()) - 1;
}

int LaneLogic::addProduct(const LaneProduct& p) {
    int all = -1;
    for (int i = 0; i < kMaxLaneTests; ++i) {
        const bool yes = (p.yes >> i) & 1, no = (p.no >> i) & 1;
        if (!yes && !no) continue;
        const int one = addNode(LaneNode{LaneNode::Kind::Test, no, i, 0});
        all = all < 0 ? one : addNode(LaneNode{LaneNode::Kind::And, false, all, one});
    }
    if (all < 0) throw std::runtime_error("LaneLogic::addProduct: a product of no tests");
    return all;
}

int LaneLogic::addSum(const LaneSum& sum) {
    if (sum.empty()) throw std::runtime_error("LaneLogic::addSum: a sum of nothing");
    // The test, or complement, most products share comes out in front of them.
    LaneProduct shared;
    std::ptrdiff_t most = 1;
    for (int k = 0; k < 2 * kMaxLaneTests && sum.size() > 1; ++k) {
        const uint8_t bit = static_cast<uint8_t>(1u << (k % kMaxLaneTests));
        const LaneProduct one = k < kMaxLaneTests ? LaneProduct{bit, 0} : LaneProduct{0, bit};
        const std::ptrdiff_t n = std::count_if(sum.begin(), sum.end(), [&](const LaneProduct& p) {
            return (p.yes & one.yes) != 0 || (p.no & one.no) != 0;
        });
        if (n > most) { most = n; shared = one; }
    }
    if (most == 1) {
        int any = -1;
        for (const LaneProduct& p : sum) {
            const int one = addProduct(p);
            any = any < 0 ? one : addNode(LaneNode{LaneNode::Kind::Or, false, any, one});
        }
        return any;
    }
    LaneSum with, without;
    for (const LaneProduct& p : sum) {
        if ((p.yes & shared.yes) != 0 || (p.no & shared.no) != 0)
            with.push_back(LaneProduct{static_cast<uint8_t>(p.yes & ~shared.yes), static_cast<uint8_t>(p.no & ~shared.no)});
        else
            without.push_back(p);
    }
    const int front = addProduct(shared);
    const int both = addNode(LaneNode{LaneNode::Kind::And, false, front, addSum(with)});
    return without.empty() ? both : addNode(LaneNode{LaneNode::Kind::Or, false, both, addSum(without)});
}
