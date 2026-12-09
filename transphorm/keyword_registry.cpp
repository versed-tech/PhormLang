#include <transphorm/keyword_registry.h>

#include <transphorm/symbols.h>

#include <array>
#include <cstdint>
#include <vector>

namespace KeywordRegistry {

namespace {

// Open-addressing hash table over ISymbol::index() values. The keywords below
// are interned at static init via the sym::KW_* constants in symbols.h, so by
// the time anyone calls lookup() they all have stable non-zero indices.
//
// Sizing: 44-ish keywords today, table sized to a power of 2 ≥ 4x load. 256
// slots gives load factor < 0.2 ; lookup is essentially one cache-line load
// + one cmp on the common (no-collision) path.
//
// Storage: each slot is a 32-bit index. 0 means empty (ISymbol uses 0 for
// the "empty" sentinel, which is never a real keyword). 256 × 4 = 1 KiB,
// one cache line of which is hot per lookup.
constexpr size_t kTableSlots = 256;
constexpr size_t kTableMask  = kTableSlots - 1;

struct KeywordTable {
    std::array<uint32_t, kTableSlots> slots{};

    void insert(ISymbol sym) {
        uint32_t idx = sym.index();
        // Empty sym = 0 = sentinel ; can't be a keyword. Guard against
        // misconfigured constants rather than corrupting the table.
        if (idx == 0) return;
        size_t h = idx & kTableMask;
        while (slots[h] != 0) {
            if (slots[h] == idx) return;        // already present, idempotent
            h = (h + 1) & kTableMask;
        }
        slots[h] = idx;
    }

    bool contains(ISymbol sym) const {
        uint32_t idx = sym.index();
        if (idx == 0) return false;
        size_t h = idx & kTableMask;
        // Linear probe until we hit either a match or an empty slot. Load
        // factor is < 0.2 so the average chain is essentially 1.
        while (true) {
            uint32_t v = slots[h];
            if (v == idx) return true;
            if (v == 0)   return false;
            h = (h + 1) & kTableMask;
        }
    }
};

const KeywordTable& table() {
    // Meyer's singleton -- built on first call, from all().
    static const KeywordTable t = []{
        KeywordTable kt;
        for (ISymbol kw : all()) kt.insert(kw);
        return kt;
    }();
    return t;
}

} // namespace

bool lookup(ISymbol sym) {
    return table().contains(sym);
}

bool lookup(std::string_view kw) {
    return lookup(ISymbol::intern(kw));
}

const std::vector<ISymbol>& all() {
    // Built on first call, after the sym::KW_* constants have been interned. KW_CLONE stays
    // reserved, out of the list (symbols.h).
    static const std::vector<ISymbol> keywords = {
        sym::KW_CONST, sym::KW_THREADLOCAL, sym::KW_TRUE, sym::KW_FALSE, sym::KW_NULL,
        sym::KW_STRUCT, sym::KW_ENUM, sym::KW_UNION, sym::KW_OPERATOR, sym::KW_FUNCTION,
        sym::KW_FUNCTION_PTR, sym::KW_LAMBDA, sym::KW_AUTO, sym::KW_EXTERN, sym::KW_IF,
        sym::KW_UNLESS, sym::KW_ELSE, sym::KW_WHILE, sym::KW_UNTIL, sym::KW_DO, sym::KW_FOR,
        sym::KW_BREAK, sym::KW_CONTINUE, sym::KW_WITH, sym::KW_RETURN, sym::KW_SWITCH,
        sym::KW_CASE, sym::KW_DEFAULT, sym::KW_FALLTHROUGH, sym::KW_COROUTINE, sym::KW_YIELD,
        sym::KW_RECEIVES, sym::KW_CLOSURE, sym::KW_ACTOR, sym::KW_SPAWN, sym::KW_MOVE,
        sym::KW_SELF, sym::KW_THIS, sym::KW_DESTRUCTOR, sym::KW_EXPORT, sym::KW_IMPORT,
        sym::KW_AS, sym::KW_USING,
    };
    return keywords;
}

const std::vector<ISymbol>& contextual() {
    static const std::vector<ISymbol> words = { sym::KW_NOINIT, sym::KW_DELETE };
    return words;
}

} // namespace KeywordRegistry
