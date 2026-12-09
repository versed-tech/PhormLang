#include <transphorm/keyword_registry.h>

#include <transphorm/symbols.h>

#include <array>
#include <cstdint>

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
    // Meyer's singleton -- built on first call, after the sym::KW_* constants
    // have been interned and assigned stable indices. KW_CLONE remains reserved
    // (commented out).
    static const KeywordTable t = []{
        KeywordTable kt;
        kt.insert(sym::KW_CONST);
        kt.insert(sym::KW_THREADLOCAL);
        kt.insert(sym::KW_TRUE);
        kt.insert(sym::KW_FALSE);
        kt.insert(sym::KW_NULL);
        kt.insert(sym::KW_STRUCT);
        kt.insert(sym::KW_ENUM);
        kt.insert(sym::KW_UNION);
        kt.insert(sym::KW_OPERATOR);
        kt.insert(sym::KW_FUNCTION);
        kt.insert(sym::KW_FUNCTION_PTR);
        kt.insert(sym::KW_LAMBDA);
        kt.insert(sym::KW_AUTO);
        kt.insert(sym::KW_EXTERN);
        kt.insert(sym::KW_IF);
        kt.insert(sym::KW_UNLESS);
        kt.insert(sym::KW_ELSE);
        kt.insert(sym::KW_WHILE);
        kt.insert(sym::KW_UNTIL);
        kt.insert(sym::KW_DO);
        kt.insert(sym::KW_FOR);
        kt.insert(sym::KW_BREAK);
        kt.insert(sym::KW_CONTINUE);
        kt.insert(sym::KW_WITH);
        kt.insert(sym::KW_RETURN);
        kt.insert(sym::KW_SWITCH);
        kt.insert(sym::KW_CASE);
        kt.insert(sym::KW_DEFAULT);
        kt.insert(sym::KW_FALLTHROUGH);
        kt.insert(sym::KW_COROUTINE);
        kt.insert(sym::KW_YIELD);
        kt.insert(sym::KW_RECEIVES);
        kt.insert(sym::KW_CLOSURE);
        kt.insert(sym::KW_ACTOR);
        kt.insert(sym::KW_SPAWN);
        kt.insert(sym::KW_MOVE);
        kt.insert(sym::KW_SELF);
        kt.insert(sym::KW_THIS);
        kt.insert(sym::KW_DESTRUCTOR);
        // kt.insert(sym::KW_CLONE);  // Reserved — see note above.
        kt.insert(sym::KW_EXPORT);
        kt.insert(sym::KW_IMPORT);
        kt.insert(sym::KW_AS);
        kt.insert(sym::KW_USING);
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

} // namespace KeywordRegistry
