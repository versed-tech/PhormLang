#include <platphorm/foreign_bind.h>

#include <platphorm/image_run.h>         // phorm_image_bind_foreign_sites
#include <platphorm/runtime_helpers.h>   // the dispatch table the slots publish into

#include <cstdio>
#include <cstdlib>

uint32_t foreignBind(ForeignBindSlots& slots, uint32_t siteFuncId, void* addr) {
    std::lock_guard<std::mutex> guard(slots.bindMutex);
    if (!slots.isNativeSite(siteFuncId)) return siteFuncId;

    // A null address is a real outcome, not an error: wglGetProcAddress answers null for an
    // absent extension. Keep it on the SITE, so the slot holds the trap; minting per failed
    // lookup would allocate for every miss.
    if (!addr) {
        slots.bindAddress(siteFuncId, nullptr);
        return siteFuncId;
    }
    void* current = slots.boundAddress(siteFuncId);
    if (current == nullptr) {                   // first bind: the reserved slot
        slots.bindAddress(siteFuncId, addr);
        slots.binds[siteFuncId][addr] = siteFuncId;
        return siteFuncId;
    }
    if (current == addr) return siteFuncId;     // same address again

    auto& bySite = slots.binds[siteFuncId];
    auto it = bySite.find(addr);
    if (it != bySite.end()) return it->second;
    uint32_t minted = slots.mintSlot(siteFuncId, bySite.size());
    if (minted == UINT32_MAX) {
        std::fprintf(stderr,
            "[FFI] fatal: no dispatch slot for another distinct address bound through one "
            "F(addr) cast site (funcId %u, %zu bound already). An ahead-of-time image holds "
            "a fixed number of spare slots for these.\n",
            siteFuncId, bySite.size());
        std::fflush(stderr);
        std::abort();
    }
    slots.bindAddress(minted, addr);
    bySite[addr] = minted;
    return minted;
}

bool ImageCallableSlots::isNativeSite(uint32_t funcId) {
    return funcId < nativeSite.size() && nativeSite[funcId] != 0;
}

void* ImageCallableSlots::boundAddress(uint32_t funcId) {
    return funcId < bound.size() ? bound[funcId] : nullptr;
}

void ImageCallableSlots::bindAddress(uint32_t funcId, void* addr) {
    if (funcId >= bound.size()) return;
    bound[funcId] = addr;
    phorm_bind_jit_dispatch_entry(
        funcId, addr ? addr : reinterpret_cast<void*>(&phorm_unbound_foreign_trap));
}

uint32_t ImageCallableSlots::mintSlot(uint32_t siteFuncId, size_t ordinal) {
    (void)siteFuncId;
    (void)ordinal;
    uint32_t id = static_cast<uint32_t>(bound.size());
    nativeSite.push_back(1);
    bound.push_back(nullptr);
    // Grow BEFORE the bind that follows: the bind is bounds-checked against the published count.
    if (!phorm_grow_jit_dispatch_table(static_cast<uint32_t>(bound.size()))) {
        nativeSite.pop_back();
        bound.pop_back();
        return UINT32_MAX;
    }
    return id;
}

static ForeignBindSlots* g_foreignBindSlots = nullptr;

void phorm_set_foreign_bind_target(ForeignBindSlots* slots) {
    g_foreignBindSlots = slots;
}

// An AOT image's foreign-pointer slots and its dispatch table's fixed capacity. One per process:
// only an AOT image's own run publishes an image table (a JIT run brings its own).
static ImageCallableSlots g_imageForeignSlots;
static void** g_imageDispatch = nullptr;
static uint32_t g_imageDispatchCapacity = 0;

// The table cannot move (its base is baked into the code), so growing republishes a larger count
// over the spare slots and stops at the capacity; the binder then reports the exhaustion.
static void growImageDispatch(uint32_t newCount) {
    if (newCount <= g_imageDispatchCapacity) phorm_set_jit_dispatch_table(g_imageDispatch, newCount);
}

extern "C" void phorm_image_bind_foreign_sites(const PhormImageEntries* entries) {
    const PhormImageEntries& e = *entries;
    // Each F(addr) site traps until the program binds it; binds land in these slots.
    g_imageForeignSlots.nativeSite.assign(static_cast<size_t>(e.dispatchCount), 0);
    g_imageForeignSlots.bound.assign(static_cast<size_t>(e.dispatchCount), nullptr);
    for (uint64_t i = 0; i < e.foreignSiteCount; ++i) {
        const uint64_t id = e.foreignSites[i];
        g_imageForeignSlots.nativeSite[id] = 1;
        e.dispatch[id] = reinterpret_cast<void*>(&phorm_unbound_foreign_trap);
    }
    g_imageDispatch = e.dispatch;
    g_imageDispatchCapacity = static_cast<uint32_t>(e.dispatchCapacity);
    phorm_set_jit_dispatch_grower(&growImageDispatch);
    phorm_set_foreign_bind_target(&g_imageForeignSlots);
}

ForeignBindSlots* phorm_foreign_bind_target() {
    return g_foreignBindSlots;
}

static std::function<void()> g_nativeEntryBuilder;

void phorm_set_native_entry_builder(std::function<void()> builder) {
    g_nativeEntryBuilder = std::move(builder);
}

extern "C" int64_t phorm_bind_foreign_ptr(int64_t funcId, void* addr) {
    if (!g_foreignBindSlots) return funcId;
    return foreignBind(*g_foreignBindSlots, static_cast<uint32_t>(funcId), addr);
}

// Deliberately NOT a cast: a funcId genuinely is not an address, so there is nothing to reinterpret. What makes this
// work is that the dispatch entry ALREADY is a C-callable address -- real native code for a
// compiled function, or a trampoline into the interpreter for one the JIT skipped. Both follow
// the platform ABI. Null when there is no entry, which a caller checks the way it would check
// GetProcAddress.
extern "C" void* phorm_c_callback(int64_t funcId) {
    void* entry = phorm_get_jit_dispatch_entry(static_cast<uint32_t>(funcId));
    if (!entry && g_nativeEntryBuilder) {
        g_nativeEntryBuilder();
        entry = phorm_get_jit_dispatch_entry(static_cast<uint32_t>(funcId));
    }
    return entry;
}
