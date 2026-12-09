#include <transphorm/ISymbol.h>

#include <platphorm/profile_scope.h>

#include <transphorm/fast_hash.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================================
// Lock-free string interning pool
// ============================================================================
//
// Open-addressing hash table with linear probing. Fast path is fully
// lock-free: on x86, acquire loads compile to plain movs, so a cache-hit
// lookup is just hash → load slot → load ptr/len → memcmp → return.
//
//   Slots table:     atomic<uint32_t>[TABLE_CAP], 0 = empty
//   String indices:  atomic<const char*>[MAX_STRINGS] + atomic<uint32_t>[...]
//   String storage:  chunked bump arena, thread-local fast path
//
// Insertions use CAS on the slot; losers of a CAS race detect whether the
// winning entry has their string (shared by another thread interning the
// same identifier) and reuse the winner's index, wasting at most one
// pre-reserved index slot per race.
//
// Memory footprint (static, lazy-committed by the OS):
//   TABLE_CAP × 4 bytes     (slots)
//   MAX_STRINGS × 12 bytes  (ptr+len arrays)
//   plus 64KB chunks for string bytes as needed.
//
// The pool lives for process lifetime — never resized, never freed.

namespace {

constexpr size_t TABLE_BITS = 18;
constexpr size_t TABLE_CAP  = size_t(1) << TABLE_BITS;  // 262,144 slots
constexpr size_t TABLE_MASK = TABLE_CAP - 1;
constexpr size_t MAX_STRINGS = size_t(1) << 18;         // up to 256K unique symbols
//
// Sizing rationale: Phorm's test suite interns at most a few hundred
// thousand unique strings across the whole run. A 256K-slot table keeps
// load factor under 0.5 comfortably. The three arrays total ~4 MB of
// .bss, which MSVC can compile without blowing its internal heap
// (1M-entry arrays overflow the compiler's heap during codegen).

// Each array on its own cache line to avoid false sharing with neighbors.
alignas(64) std::atomic<uint32_t>      g_slots[TABLE_CAP];
alignas(64) std::atomic<const char*>   g_string_ptrs[MAX_STRINGS];
alignas(64) std::atomic<uint32_t>      g_string_lens[MAX_STRINGS];
alignas(64) std::atomic<uint32_t>      g_next_index{1};  // 0 reserved for empty

// ---------------------------------------------------------------------------
// Chunked string storage (thread-local fast path, global mutex for refill)
// ---------------------------------------------------------------------------

constexpr size_t CHUNK_SIZE = 64 * 1024;

struct Chunk {
    char data[CHUNK_SIZE];
};

// Meyer's singletons avoid static-init-order issues vs callers that intern
// during other globals' static initialization.
std::mutex& chunk_mutex() {
    static std::mutex m;
    return m;
}

std::vector<std::unique_ptr<Chunk>>& all_chunks() {
    static std::vector<std::unique_ptr<Chunk>> v;
    return v;
}

// Per-thread bump pointer. On cache hit, we never touch these; only the
// copy_string slow path (new unique strings) uses TLS.
thread_local char*  tl_chunk_cur = nullptr;
thread_local size_t tl_chunk_remaining = 0;

// Allocate a fresh 64KB chunk under the global mutex and return its base.
char* refill_chunk() {
    std::lock_guard<std::mutex> lk(chunk_mutex());
    auto ch = std::make_unique<Chunk>();
    char* base = ch->data;
    all_chunks().push_back(std::move(ch));
    return base;
}

// Copy `s[0..len)` into stable storage and return a pointer.
// Short strings bump-allocate from the thread-local chunk; oversized
// strings take a dedicated heap allocation (extremely rare).
const char* copy_string(const char* s, size_t len) {
    const size_t needed = len + 1;  // +1 for null terminator

    if (needed > CHUNK_SIZE / 2) {
        // Oversized — dedicated heap allocation.
        char* dest = new char[needed];
        std::memcpy(dest, s, len);
        dest[len] = '\0';
        return dest;
    }

    if (tl_chunk_remaining < needed) {
        tl_chunk_cur = refill_chunk();
        tl_chunk_remaining = CHUNK_SIZE;
    }

    char* dest = tl_chunk_cur;
    std::memcpy(dest, s, len);
    dest[len] = '\0';
    tl_chunk_cur += needed;
    tl_chunk_remaining -= needed;
    return dest;
}

// ---------------------------------------------------------------------------
// Core intern routine
// ---------------------------------------------------------------------------

uint32_t intern_impl(const char* str, size_t len) {
    if (!str || len == 0) return 0;

    const uint32_t h = fast_hash32(str, len);
    size_t probe = h & TABLE_MASK;

    // Bounded probe count. With 1M slots and a realistic working set of a
    // few hundred thousand strings, the load factor stays well below 0.5
    // and probing rarely exceeds a handful of steps.
    for (size_t attempts = 0; attempts < TABLE_CAP; ++attempts) {
        // Acquire-load the slot. On x86 this compiles to a plain mov.
        uint32_t idx = g_slots[probe].load(std::memory_order_acquire);

        if (idx != 0) {
            // Slot is occupied — compare the stored string.
            uint32_t other_len =
                g_string_lens[idx].load(std::memory_order_relaxed);
            if (other_len == static_cast<uint32_t>(len)) {
                const char* other_ptr =
                    g_string_ptrs[idx].load(std::memory_order_acquire);
                if (other_ptr && std::memcmp(other_ptr, str, len) == 0) {
                    return idx;  // HIT — fast path
                }
            }
            // Different string in this slot — continue probing.
            probe = (probe + 1) & TABLE_MASK;
            continue;
        }

        // Slot is empty — allocate storage, reserve a new index,
        // publish the entry, then CAS the slot.
        const char* owned = copy_string(str, len);
        uint32_t new_idx =
            g_next_index.fetch_add(1, std::memory_order_relaxed);
        if (new_idx >= MAX_STRINGS) {
            throw std::runtime_error(
                "the symbol pool is full: " + std::to_string(MAX_STRINGS)
                + " distinct strings (identifiers and literals) interned in this process");
        }
        g_string_lens[new_idx].store(static_cast<uint32_t>(len),
                                     std::memory_order_relaxed);
        // Release ensures the length store is visible before the ptr store,
        // and the ptr store is visible before the slot CAS release below.
        g_string_ptrs[new_idx].store(owned, std::memory_order_release);

        uint32_t expected = 0;
        if (g_slots[probe].compare_exchange_strong(
                expected, new_idx,
                std::memory_order_release,
                std::memory_order_acquire)) {
            return new_idx;  // We claimed the slot.
        }

        // CAS failed. Another thread raced us and wrote `expected` here.
        // If the winning entry turns out to be the same string we were
        // trying to insert, return the winner's index. Otherwise this is
        // a collision with a different string — keep probing.
        uint32_t existing_len =
            g_string_lens[expected].load(std::memory_order_relaxed);
        if (existing_len == static_cast<uint32_t>(len)) {
            const char* existing_ptr =
                g_string_ptrs[expected].load(std::memory_order_acquire);
            if (existing_ptr && std::memcmp(existing_ptr, str, len) == 0) {
                // Race-lost but semantically-identical. Our reserved
                // new_idx is orphaned (string_ptrs[new_idx] still points
                // into a chunk — the bytes are just unreachable through
                // the hash table). Acceptable minor leak under contention.
                return expected;
            }
        }
        // Different string — continue probing past this slot.
        probe = (probe + 1) & TABLE_MASK;
    }

    throw std::runtime_error("the symbol pool's hash table has no free slot ("
                             + std::to_string(TABLE_CAP) + " probed)");
}

} // namespace

// ============================================================================
// ISymbol public API
// ============================================================================

ISymbol ISymbol::intern(const char* str, size_t len) {
    // No PROFILE() here -- intern is called ~300k times on a cold
    // stdlib compile, and the ProfileScope ctor/dtor (two RDTSC + a
    // thread-local stack push/pop + depth bookkeeping) is heavier per
    // call than intern_impl itself: with it the cold compile is ~30 ms
    // slower, the scope measuring its own overhead.
    return ISymbol::fromIndex(intern_impl(str, len));
}

ISymbol ISymbol::intern(const char* str) {
    return intern(str, str ? std::strlen(str) : 0);
}

const char* ISymbol::c_str() const noexcept {
    if (index_ == 0) return "";
    const char* p = g_string_ptrs[index_].load(std::memory_order_acquire);
    return p ? p : "";
}

size_t ISymbol::size() const noexcept {
    if (index_ == 0) return 0;
    return g_string_lens[index_].load(std::memory_order_relaxed);
}

const char* moduleQualifierDot(const char* s) {
    // Mangle shape (callable_registry.cpp): "module.name[$T1$T2...]@P1@P2...".
    // The type region begins at the first '$' (bound type-arg suffix) or '@'
    // (param separator); everything before it is the `module.funcname` prefix,
    // and the last dot there is the module boundary. Dotted module-qualified
    // TYPE names ("http_proto.HttpRequest") and function_ptr spellings (with
    // their '(' and "->") only ever appear INSIDE the '$'/'@' regions, so they
    // never fool the prefix scan. Crucially the delimiter set excludes '-':
    // DLL-name modules carry a hyphen ("pcre2-8._pcre2_compile@...") that sits
    // BEFORE the qualifier dot, so treating '-' as a boundary loses the split.
    //
    // A synthesized glue name carries its type arguments IN the name, with no '@' or
    // '$' before them: "umap.__dtor_umap<u32,function_ptr(...)->gl_kit.MsgResult>".
    // Scanning on into those would take the dot in `gl_kit.MsgResult` as the
    // boundary and look the callee up as module "umap.__dtor_umap<...->gl_kit",
    // name "MsgResult>". '<' and '(' end the prefix too; a module
    // name contains neither, and an unqualified operator ("<@int@int") still has no
    // dot before its '<'.
    const char* sigStart = s;
    while (*sigStart && *sigStart != '@' && *sigStart != '$' &&
           *sigStart != '<' && *sigStart != '(')
        ++sigStart;
    const char* dot = nullptr;
    for (const char* p = s; p < sigStart; ++p)
        if (*p == '.') dot = p;
    return dot;
}

bool splitModuleQualified(ISymbol name, ISymbol& module, ISymbol& unqualified) {
    const char* str = name.c_str();
    const char* dot = moduleQualifierDot(str);
    if (!dot) return false;
    module = ISymbol::intern(str, static_cast<size_t>(dot - str));
    unqualified = ISymbol::intern(dot + 1);
    return true;
}

ISymbol mangledOfCallName(ISymbol name) {
    ISymbol module, mangled;
    return splitModuleQualified(name, module, mangled) ? mangled : name;
}
