// The runtime symbols (runtime_helpers.h): each runtime object registers the functions it defines
// through a static RuntimeSymbolList, and the allocation tracker names a leak site with them.
// An object of its own so that registering links nothing else.

#include <platphorm/runtime_helpers.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <vector>

// Registered by each runtime file's static RuntimeSymbolList as it is linked. Never destroyed:
// the leak report reads it at exit.
struct RuntimeSymbolRegistry {
    std::mutex                 mutex;
    std::vector<RuntimeSymbol> symbols;   // sorted by address once lookups begin
    bool                       sorted = false;
};
static RuntimeSymbolRegistry& runtimeSymbolRegistry() {
    static auto* r = new RuntimeSymbolRegistry();
    return *r;
}

RuntimeSymbolList::RuntimeSymbolList(const RuntimeSymbol* symbols, size_t count) {
    RuntimeSymbolRegistry& r = runtimeSymbolRegistry();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.symbols.insert(r.symbols.end(), symbols, symbols + count);
    r.sorted = false;
}

// Runtime-symbol lookup over the registry (runtimeSymbolRegistry). Used to turn a
// `_ReturnAddress()`-captured leak site inside phorm.exe into a readable
// `phorm_xxx+0xOFFSET` line. Range lookup: for a site S, pick the registered entry E with
// largest E.addr <= S -- that's the function S returns into. The offset (S - E.addr) is printed
// raw; we don't know each function's exact length so a stray offset into the *next* function is
// possible but rare in practice. Registration happens at static initialization, so by the time
// anything looks a site up the list is complete and the returned pointer stays valid.
const RuntimeSymbol* lookupRuntimeSymbol(void* site) {
    RuntimeSymbolRegistry& r = runtimeSymbolRegistry();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.sorted) {
        std::sort(r.symbols.begin(), r.symbols.end(),
                  [](const RuntimeSymbol& a, const RuntimeSymbol& b) { return a.addr < b.addr; });
        r.sorted = true;
    }
    if (r.symbols.empty()) return nullptr;
    // Binary search for the largest entry with addr <= site.
    auto it = std::upper_bound(
        r.symbols.begin(), r.symbols.end(), site,
        [](void* s, const RuntimeSymbol& e) { return s < e.addr; });
    if (it == r.symbols.begin()) return nullptr;
    --it;
    // Sanity cap: runtime helpers are tiny (typically < 4KB each).
    // A large offset means the site is inside some C++ function we
    // didn't register, not inside this "nearest below" function.
    auto diff = reinterpret_cast<uintptr_t>(site)
              - reinterpret_cast<uintptr_t>(it->addr);
    if (diff > (16 * 1024)) return nullptr;
    return &*it;
}
