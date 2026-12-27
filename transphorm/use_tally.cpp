#include <transphorm/use_tally.h>

#include <transphorm/phorm_flags.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

struct Entry {
    const void* owner;
    ISymbol group;
    ISymbol name;
    uint8_t kind;
    int64_t size;
    bool used;
};

constexpr int kTallies = 3;

struct TallyInfo {
    const char* title;
    const char* unit;
    std::vector<const char*> kinds;
};

const TallyInfo& info(UseTally t) {
    static const TallyInfo kInfo[kTallies] = {
        {"imported-ast", "nodes",
         {"type template", "generic ctor", "generic dtor", "generic fn", "concrete inline"}},
        {"store-ir", "instrs", {"built", "fresh-loaded"}},
        {"derived-op", "bytes", {"pointer op", "callable op"}},
    };
    return kInfo[static_cast<int>(t)];
}

std::mutex g_mu;
std::unordered_map<const void*, Entry>& entries(UseTally t) {
    static auto* m = new std::unordered_map<const void*, Entry>[kTallies];
    return m[static_cast<int>(t)];
}

struct Sum { int64_t n = 0, size = 0, usedN = 0, usedSize = 0; };

void add(Sum& s, const Entry& e) {
    ++s.n; s.size += e.size;
    if (e.used) { ++s.usedN; s.usedSize += e.size; }
}

void line(const char* label, const Sum& s, const char* unit) {
    std::fprintf(stderr, "[import-use]   %-28s recorded %7lld (%10lld %s)  used %6lld (%9lld, %5.1f%%)\n",
        label, (long long)s.n, (long long)s.size, unit, (long long)s.usedN, (long long)s.usedSize,
        s.size ? 100.0 * (double)s.usedSize / (double)s.size : 0.0);
}

void report(UseTally t) {
    const TallyInfo& ti = info(t);
    const auto& m = entries(t);
    if (m.empty()) return;
    Sum total;
    std::vector<Sum> byKind(ti.kinds.size());
    std::map<std::string, Sum> byGroup;
    std::map<const void*, Sum> byOwner;
    // Distinct items across all consumers: (group, name, kind) -> (size, used anywhere).
    std::map<std::tuple<std::string, std::string, int>, std::pair<int64_t, bool>> distinct;
    for (const auto& [key, e] : m) {
        add(total, e);
        if (e.kind < byKind.size()) add(byKind[e.kind], e);
        add(byGroup[e.group.c_str()], e);
        add(byOwner[e.owner], e);
        auto& d = distinct[{e.group.c_str(), e.name.c_str(), static_cast<int>(e.kind)}];
        d.first = std::max(d.first, e.size);
        d.second = d.second || e.used;
    }
    std::fprintf(stderr, "[import-use] %s: %zu consumers\n", ti.title, byOwner.size());
    line("TOTAL", total, ti.unit);
    for (size_t k = 0; k < ti.kinds.size(); ++k) line(ti.kinds[k], byKind[k], ti.unit);
    int64_t dN = 0, dSize = 0, dUsed = 0, dUsedSize = 0;
    for (const auto& [key, v] : distinct) {
        ++dN; dSize += v.first;
        if (v.second) { ++dUsed; dUsedSize += v.first; }
    }
    std::fprintf(stderr, "[import-use]   DISTINCT %lld (%lld %s); used by any consumer %lld (%lld %s)\n",
        (long long)dN, (long long)dSize, ti.unit, (long long)dUsed, (long long)dUsedSize, ti.unit);
    int64_t ownersNone = 0;
    for (const auto& [owner, s] : byOwner) if (s.usedN == 0) ++ownersNone;
    std::fprintf(stderr, "[import-use]   consumers that use nothing they hold: %lld of %zu\n",
        (long long)ownersNone, byOwner.size());
    std::vector<std::pair<std::string, Sum>> groups(byGroup.begin(), byGroup.end());
    std::sort(groups.begin(), groups.end(),
              [](const auto& a, const auto& b) { return a.second.size > b.second.size; });
    for (size_t i = 0; i < groups.size() && i < 20; ++i)
        line(groups[i].first.c_str(), groups[i].second, ti.unit);
}

} // namespace

bool useTallyOn() {
    static const bool on = kImportUse.asBool();
    return on;
}

void useTallyRecord(UseTally tally, const void* key, const void* owner, ISymbol group,
                    ISymbol name, uint8_t kind, int64_t size) {
    if (!useTallyOn() || !key) return;
    std::lock_guard<std::mutex> lk(g_mu);
    entries(tally)[key] = Entry{owner, group, name, kind, size, false};
}

void useTallyMarkUsed(UseTally tally, const void* key) {
    if (!useTallyOn() || !key) return;
    std::lock_guard<std::mutex> lk(g_mu);
    auto& m = entries(tally);
    auto it = m.find(key);
    if (it != m.end()) it->second.used = true;
}

void useTallyForget(UseTally tally, const void* key) {
    if (!useTallyOn() || !key) return;
    std::lock_guard<std::mutex> lk(g_mu);
    entries(tally).erase(key);
}

void useTallyReport() {
    if (!useTallyOn()) return;
    std::lock_guard<std::mutex> lk(g_mu);
    for (int t = 0; t < kTallies; ++t) report(static_cast<UseTally>(t));
}
