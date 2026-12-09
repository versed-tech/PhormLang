#include <platphorm/alloc_sites.h>

#include <platphorm/symbol_resolve.h>   // formatSymbol

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

static std::atomic<bool> g_active{false};
static int g_rate = 0;

// A recording or a lookup allocates (the maps), and that allocation re-enters
// operator new; the guard keeps the tracker from tracking itself.
static thread_local bool tl_inside = false;
static thread_local uint32_t tl_count = 0;

static constexpr int kFrames = 24;   // deep enough that the inclusive view reaches Runtime::run

struct AllocSite {
    void* frames[kFrames];
    int depth;
    size_t liveBytes;
    size_t liveCount;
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

bool phorm_alloc_sites_active() {
    return g_active.load(std::memory_order_relaxed);
}

void phorm_alloc_sites_enable(int rate) {
    if (rate <= 0) return;
    g_rate = rate;
    tl_inside = true;
    (void)state();
    tl_inside = false;
    g_active.store(true, std::memory_order_release);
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

void phorm_alloc_sites_report(int top, int frameLimit) {
    if (!phorm_alloc_sites_active()) return;
    tl_inside = true;
    AllocSiteState& s = state();
    std::vector<AllocSite> snapshot;
    {
        std::lock_guard<std::mutex> lk(s.sitesMu);
        snapshot = s.sites;
    }
    std::vector<uint32_t> order(snapshot.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return snapshot[a].liveBytes > snapshot[b].liveBytes;
    });
    size_t totalBytes = 0;
    for (const AllocSite& site : snapshot) totalBytes += site.liveBytes;
    std::fprintf(stderr, "[alloc-sites] 1-in-%d sampled below %zu KB, every block at or above; live ~%zu MB across %zu stacks\n",
        g_rate, kAlwaysRecordBytes / 1024, totalBytes / (1024 * 1024), snapshot.size());
    for (int i = 0; i < top && static_cast<size_t>(i) < order.size(); ++i) {
        const AllocSite& site = snapshot[order[i]];
        if (site.liveBytes == 0) break;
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
        std::fprintf(stderr, "[alloc-sites] %7.1f MB %9zu  %s\n",
            static_cast<double>(site.liveBytes) / (1024.0 * 1024.0),
            site.liveCount, frames.c_str());
    }

    // INCLUSIVE by function: every live byte counted once for each distinct function on its
    // stack, so a subsystem (importDependency, IRGen::generate) gets one total however many
    // distinct stacks it allocated through. Offsets are stripped; symbols cached per address.
    std::unordered_map<void*, std::string> nameOf;
    std::unordered_map<std::string, size_t> inclusive;
    for (const AllocSite& site : snapshot) {
        if (site.liveBytes == 0) continue;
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
        for (const std::string& n : distinct) inclusive[n] += site.liveBytes;
    }
    std::vector<std::pair<std::string, size_t>> byFn(inclusive.begin(), inclusive.end());
    std::sort(byFn.begin(), byFn.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::fprintf(stderr, "[alloc-sites] inclusive by function (a byte counts once per function on its stack):\n");
    for (int i = 0; i < top && static_cast<size_t>(i) < byFn.size(); ++i)
        std::fprintf(stderr, "[alloc-sites]   %7.1f MB  %s\n",
                     static_cast<double>(byFn[i].second) / (1024.0 * 1024.0), byFn[i].first.c_str());
    tl_inside = false;
}
