#include <transphorm/scope_set.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <new>
#include <utility>

// The ids follow the header in the same allocation.
struct ScopeSetRep {
    mutable std::atomic<uint32_t> refs;
    uint32_t count;

    const int* begin() const { return reinterpret_cast<const int*>(this + 1); }
    const int* end() const { return begin() + count; }
};
static_assert(sizeof(ScopeSetRep) % alignof(int) == 0, "the ids start right after the header");

static void retain(const ScopeSetRep* rep) {
    if (rep) rep->refs.fetch_add(1, std::memory_order_relaxed);
}

static void release(const ScopeSetRep* rep) {
    if (!rep || rep->refs.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    rep->~ScopeSetRep();
    ::operator delete(const_cast<ScopeSetRep*>(rep));
}

ScopeSet::ScopeSet() : rep(nullptr) {}

ScopeSet::ScopeSet(const ScopeSet& other) : rep(other.rep) { retain(rep); }

ScopeSet::ScopeSet(ScopeSet&& other) noexcept : rep(other.rep) { other.rep = nullptr; }

ScopeSet& ScopeSet::operator=(const ScopeSet& other) {
    retain(other.rep);   // before the release: `other` may be this set
    release(rep);
    rep = other.rep;
    return *this;
}

ScopeSet& ScopeSet::operator=(ScopeSet&& other) noexcept {
    std::swap(rep, other.rep);
    return *this;
}

ScopeSet::~ScopeSet() { release(rep); }

bool ScopeSet::empty() const { return rep == nullptr; }

size_t ScopeSet::size() const { return rep ? rep->count : 0; }

ScopeSet ScopeSet::with(int id) const {
    const int* first = rep ? rep->begin() : nullptr;
    const int* last = rep ? rep->end() : nullptr;
    const int* at = std::lower_bound(first, last, id);
    if (at != last && *at == id) return *this;

    const uint32_t count = static_cast<uint32_t>(size()) + 1;
    void* memory = ::operator new(sizeof(ScopeSetRep) + count * sizeof(int));
    ScopeSetRep* made = new (memory) ScopeSetRep{1, count};
    int* out = std::copy(first, at, reinterpret_cast<int*>(made + 1));
    *out = id;
    std::copy(at, last, out + 1);

    ScopeSet result;
    result.rep = made;
    return result;
}

bool ScopeSet::isSubsetOf(const ScopeSet& other) const {
    if (!rep || rep == other.rep) return true;
    if (!other.rep) return false;
    return std::includes(other.rep->begin(), other.rep->end(), rep->begin(), rep->end());
}

bool ScopeSet::operator==(const ScopeSet& other) const {
    if (rep == other.rep) return true;
    if (!rep || !other.rep) return false;
    return std::equal(rep->begin(), rep->end(), other.rep->begin(), other.rep->end());
}
