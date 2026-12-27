#include <platphorm/alloc_sites.h>

#include <platphorm/symbol_resolve.h>   // formatSymbol, getSourceLine

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

std::atomic<bool> g_allocSitesActive{false};
static int g_rate = 0;

// A recording or a lookup allocates (the maps), and that allocation re-enters
// operator new; the guard keeps the tracker from tracking itself.
static thread_local bool tl_inside = false;
static thread_local uint32_t tl_count = 0;

static constexpr int kFrames = 24;   // deep enough that the inclusive view reaches Runtime::run

// Allocations by requested size: class c holds the sizes of c significant bits, 2^(c-1) to 2^c - 1.
static constexpr int kSizeClasses = 65;
// Lines the by-line report prints: far more than the stacks, since one analysis's lines are
// read out of it by file name.
static constexpr int kLinesReported = 400;

struct AllocSite {
    void* frames[kFrames];
    int depth;
    size_t liveBytes;
    size_t liveCount;
    // Every allocation made here, freed or not: the churn a compile pays the allocator for,
    // which the live totals cannot show (a block freed a moment later leaves them unchanged).
    size_t allocCount;
    size_t allocBytes;
    size_t bySizeClass[kSizeClasses];
    size_t largest;
};

// `size` and a site's live totals are WEIGHTED: a sampled small block stands for g_rate blocks,
// a large one (always recorded, since count sampling would miss most of them) for itself.
struct LiveRecord {
    uint32_t site;
    size_t size;
    size_t weight;
};
static constexpr size_t kAlwaysRecordBytes = 64 * 1024;

// Sharded by pointer so a delete on one compile thread does not serialize every
// other thread's deletes behind one lock.
static constexpr int kShards = 64;
struct Shard {
    std::mutex mu;
    std::unordered_map<void*, LiveRecord> live;
};

// Never destroyed: deletes keep arriving during static destruction.
struct AllocSiteState {
    Shard shards[kShards];
    std::mutex sitesMu;
    std::vector<AllocSite> sites;
    std::unordered_map<uint64_t, uint32_t> siteByHash;
};
static AllocSiteState& state() {
    static AllocSiteState* s = new AllocSiteState();
    return *s;
}

static Shard& shardFor(void* p) {
    return state().shards[(reinterpret_cast<uintptr_t>(p) >> 4) % kShards];
}

#ifdef _WIN32
// Site capture is Windows-only (RtlCaptureStackBackTrace), and so is its only caller.
static uint64_t hashFrames(void* const* frames, int depth) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < depth; ++i) {
        h ^= reinterpret_cast<uintptr_t>(frames[i]);
        h *= 1099511628211ULL;
    }
    return h;
}
#endif

void phorm_alloc_sites_enable(int rate) {
    if (rate <= 0) return;
    g_rate = rate;
    tl_inside = true;
    (void)state();
    tl_inside = false;
    g_allocSitesActive.store(true, std::memory_order_release);
}

void phorm_alloc_site_record(void* p, size_t size) {
    if (tl_inside || !p) return;
    const bool large = size >= kAlwaysRecordBytes;
    if (!large && ++tl_count % static_cast<uint32_t>(g_rate) != 0) return;
#ifdef _WIN32
    const size_t weight = large ? 1 : static_cast<size_t>(g_rate);
    tl_inside = true;
    void* frames[kFrames];
    // Skip this function and operator new.
    int depth = RtlCaptureStackBackTrace(2, kFrames, frames, nullptr);
    uint64_t h = hashFrames(frames, depth);
    AllocSiteState& s = state();
    uint32_t site;
    {
        std::lock_guard<std::mutex> lk(s.sitesMu);
        auto it = s.siteByHash.find(h);
        if (it == s.siteByHash.end()) {
            AllocSite rec{};
            std::memcpy(rec.frames, frames, sizeof(void*) * static_cast<size_t>(depth));
            rec.depth = depth;
            site = static_cast<uint32_t>(s.sites.size());
            s.sites.push_back(rec);
            s.siteByHash.emplace(h, site);
        } else {
            site = it->second;
        }
        s.sites[site].liveBytes += size * weight;
        s.sites[site].liveCount += weight;
        s.sites[site].allocBytes += size * weight;
        s.sites[site].allocCount += weight;
        s.sites[site].bySizeClass[std::bit_width(size)] += weight;
        s.sites[site].largest = std::max(s.sites[site].largest, size);
    }
    {
        Shard& sh = shardFor(p);
        std::lock_guard<std::mutex> lk(sh.mu);
        sh.live[p] = LiveRecord{site, size * weight, weight};
    }
    tl_inside = false;
#else
    (void)size;
#endif
}

void phorm_alloc_site_forget(void* p) {
    if (tl_inside || !p) return;
    tl_inside = true;
    LiveRecord rec{};
    bool found = false;
    {
        Shard& sh = shardFor(p);
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.live.find(p);
        if (it != sh.live.end()) {
            rec = it->second;
            sh.live.erase(it);
            found = true;
        }
    }
    if (found) {
        AllocSiteState& s = state();
        std::lock_guard<std::mutex> lk(s.sitesMu);
        s.sites[rec.site].liveBytes -= rec.size;
        s.sites[rec.site].liveCount -= rec.weight;
    }
    tl_inside = false;
}

// A frame worth naming: not the allocator or the standard library underneath it.
static bool isAllocatorFrame(const char* sym) {
    static const char* const kSkip[] = {
        "operator new", "std::", "malloc", "_malloc_base", "Strng::",
    };
    for (const char* skip : kSkip) {
        if (std::strstr(sym, skip)) return true;
    }
    return false;
}

static double toMB(size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

// The `top` stacks highest in `metric`, each with `numbers` (its figures, formatted) and up to
// `frameLimit` frames that are not the allocator's.
template <class Numbers>
static void printTopStacks(const std::vector<AllocSite>& snapshot, size_t AllocSite::*metric, int top,
                           int frameLimit, Numbers numbers) {
    std::vector<uint32_t> order(snapshot.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return snapshot[a].*metric > snapshot[b].*metric;
    });
    for (int i = 0; i < top && static_cast<size_t>(i) < order.size(); ++i) {
        const AllocSite& site = snapshot[order[i]];
        if (site.*metric == 0) break;
        std::string frames;
        int named = 0;
        for (int f = 0; f < site.depth && named < frameLimit; ++f) {
            char sym[256];
            formatSymbol(site.frames[f], sym, sizeof(sym));
            if (isAllocatorFrame(sym)) continue;
            if (named) frames += " < ";
            frames += sym;
            ++named;
        }
        std::fprintf(stderr, "[alloc-sites] %s  %s\n", numbers(site).c_str(), frames.c_str());
    }
}

// INCLUSIVE by function: each site's `metric` counted once for each distinct function on its
// stack, so a subsystem (importDependency, IRGen::generate, a pass) gets one total however many
// distinct stacks it allocated through. Offsets are stripped; symbols cached per address.
template <class Format>
static void printInclusive(const std::vector<AllocSite>& snapshot, size_t AllocSite::*metric, int top,
                           const char* what, Format format) {
    std::unordered_map<void*, std::string> nameOf;
    std::unordered_map<std::string, size_t> inclusive;
    for (const AllocSite& site : snapshot) {
        if (site.*metric == 0) continue;
        std::vector<const std::string*> seen;
        for (int f = 0; f < site.depth; ++f) {
            auto it = nameOf.find(site.frames[f]);
            if (it == nameOf.end()) {
                char sym[256];
                formatSymbol(site.frames[f], sym, sizeof(sym));
                std::string name(sym);
                size_t plus = name.find("+0x");
                if (plus != std::string::npos) name.resize(plus);
                it = nameOf.emplace(site.frames[f], std::move(name)).first;
            }
            if (isAllocatorFrame(it->second.c_str())) continue;
            if (std::find(seen.begin(), seen.end(), &it->second) != seen.end()) continue;
            seen.push_back(&it->second);
        }
        std::vector<std::string> distinct;
        for (const std::string* n : seen)
            if (std::find(distinct.begin(), distinct.end(), *n) == distinct.end()) distinct.push_back(*n);
        for (const std::string& n : distinct) inclusive[n] += site.*metric;
    }
    std::vector<std::pair<std::string, size_t>> byFn(inclusive.begin(), inclusive.end());
    std::sort(byFn.begin(), byFn.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::fprintf(stderr, "[alloc-sites] %s inclusive by function (counted once per function on its stack):\n", what);
    for (int i = 0; i < top && static_cast<size_t>(i) < byFn.size(); ++i)
        std::fprintf(stderr, "[alloc-sites]   %s  %s\n", format(byFn[i].second).c_str(), byFn[i].first.c_str());
}

// One frame's place in the source, its file without the directories.
struct FrameLine {
    std::string function;
    std::string file;
    int line = 0;
    bool allocator = false;   // the allocator's or the standard library's
    bool callback = false;    // a std::function's call, the callback's own code inlined in it
    bool header = false;
};

static FrameLine frameLineOf(void* returnAddress) {
    // The call, not the instruction after it, which can belong to the next line.
    void* call = static_cast<char*>(returnAddress) - 1;
    FrameLine r;
    char sym[256];
    formatSymbol(call, sym, sizeof(sym));
    r.allocator = isAllocatorFrame(sym);
    r.callback = std::strstr(sym, "std::_Func_impl") != nullptr;
    r.function = sym;
    r.function.resize(std::min(r.function.find("+0x"), r.function.size()));
    char path[512];
    if (getSourceLine(call, path, sizeof(path), &r.line)) {
        r.file = path;
        const size_t slash = r.file.find_last_of("/\\");
        if (slash != std::string::npos) r.file.erase(0, slash + 1);
        r.header = r.file.ends_with(".h");
    }
    return r;
}

// Allocations made, by SOURCE LINE: the innermost line of a .cpp file on the stack, with the
// header function it allocated through, if any (a container of ours called from many lines).
// A callback passed as a std::function has no line of its own there: the line is the one that
// called it, with the line that passed it on, likely the callback's owner.
// Beside the count, the sizes asked for: whether storage inside the object would do instead.
static void printLines(const std::vector<AllocSite>& snapshot, int top, size_t allocCount) {
    struct LineTotals {
        size_t count = 0, bytes = 0, largest = 0;
        size_t bySizeClass[kSizeClasses] = {};
    };
    std::unordered_map<void*, FrameLine> lineOf;
    std::unordered_map<std::string, LineTotals> byLine;
    for (const AllocSite& site : snapshot) {
        std::string via, where;
        bool callback = false;
        for (int f = 0; f < site.depth; ++f) {
            auto it = lineOf.find(site.frames[f]);
            if (it == lineOf.end()) it = lineOf.emplace(site.frames[f], frameLineOf(site.frames[f])).first;
            const FrameLine& at = it->second;
            if (where.empty()) callback = callback || at.callback;
            if (at.allocator || at.file.empty()) continue;
            const std::string text = at.file + ":" + std::to_string(at.line) + " " + at.function;
            if (at.header) {
                if (via.empty() && where.empty()) via = "  via " + text;
                continue;
            }
            where += where.empty() ? text : "  callback from " + text;
            if (!callback) break;
            callback = false;
        }
        if (where.empty()) where = "(no source line)";
        LineTotals& t = byLine[where + via];
        t.count += site.allocCount;
        t.bytes += site.allocBytes;
        t.largest = std::max(t.largest, site.largest);
        for (int c = 0; c < kSizeClasses; ++c) t.bySizeClass[c] += site.bySizeClass[c];
    }
    std::vector<std::pair<std::string, LineTotals>> lines(byLine.begin(), byLine.end());
    std::sort(lines.begin(), lines.end(), [](const auto& a, const auto& b) {
        return a.second.count != b.second.count ? a.second.count > b.second.count : a.first < b.first;
    });
    std::fprintf(stderr, "[alloc-lines] allocations made, by source line: count, share, half are under, largest\n");
    for (int i = 0; i < top && static_cast<size_t>(i) < lines.size(); ++i) {
        const LineTotals& t = lines[i].second;
        size_t below = 0;
        int c = 0;
        while (c < kSizeClasses - 1 && (below += t.bySizeClass[c]) * 2 < t.count) ++c;
        std::fprintf(stderr, "[alloc-lines] %9zu %5.1f%% %7.0f B %9zu B  %s\n", t.count,
                     100.0 * static_cast<double>(t.count) / static_cast<double>(allocCount),
                     std::ldexp(1.0, c), t.largest, lines[i].first.c_str());
    }
}

void phorm_alloc_sites_report(int top, int frameLimit) {
    if (!phorm_alloc_sites_active()) return;
    tl_inside = true;
    AllocSiteState& s = state();
    std::vector<AllocSite> snapshot;
    {
        std::lock_guard<std::mutex> lk(s.sitesMu);
        snapshot = s.sites;
    }
    size_t liveBytes = 0;
    size_t allocCount = 0;
    size_t allocBytes = 0;
    for (const AllocSite& site : snapshot) {
        liveBytes += site.liveBytes;
        allocCount += site.allocCount;
        allocBytes += site.allocBytes;
    }
    auto fmt = [](const char* f, double v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), f, v);
        return std::string(buf);
    };
    std::fprintf(stderr, "[alloc-sites] 1-in-%d sampled below %zu KB, every block at or above; live ~%zu MB across %zu stacks\n",
        g_rate, kAlwaysRecordBytes / 1024, liveBytes / (1024 * 1024), snapshot.size());
    printTopStacks(snapshot, &AllocSite::liveBytes, top, frameLimit, [&](const AllocSite& site) {
        return fmt("%7.1f MB", toMB(site.liveBytes)) + fmt(" %9.0f", static_cast<double>(site.liveCount));
    });
    printInclusive(snapshot, &AllocSite::liveBytes, top, "live bytes",
                   [&](size_t v) { return fmt("%7.1f MB", toMB(v)); });

    // CHURN: every allocation, freed or not. What the allocator's time follows.
    std::fprintf(stderr, "[alloc-sites] allocations made: ~%zu (~%.1f MB)\n", allocCount, toMB(allocBytes));
    printTopStacks(snapshot, &AllocSite::allocCount, top, frameLimit, [&](const AllocSite& site) {
        return fmt("%9.0f allocs", static_cast<double>(site.allocCount)) + fmt(" %7.1f MB", toMB(site.allocBytes));
    });
    printInclusive(snapshot, &AllocSite::allocCount, top, "allocations",
                   [&](size_t v) { return fmt("%9.0f", static_cast<double>(v)); });
    if (allocCount > 0) printLines(snapshot, kLinesReported, allocCount);
    tl_inside = false;
}
