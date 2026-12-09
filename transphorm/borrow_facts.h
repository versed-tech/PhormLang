#pragma once

#include <transphorm/ISymbol.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// What a function's result and stores may point into, in terms of its parameters.
// Inferred from the body (borrow_infer.cpp); for a body the
// compiler cannot see (an extern), ASSUMED from the signature, and every reference that rests
// on an assumption says so, so a diagnostic built on it can be a warning rather than an error.

// Which part of a parameter a fact's end names: the OBJECT bound to it (a by-value argument
// with a destructor is the caller's object, borrowed), the objects its value points at
// DIRECTLY, or what those hold, transitively (DEEP).
enum class BorrowEnd : uint8_t { Object = 0, Direct = 1, Deep = 2 };

struct BorrowRef {
    uint16_t param = 0;
    BorrowEnd end = BorrowEnd::Object;
    bool assumed = false;

    bool operator==(const BorrowRef& o) const {
        return param == o.param && end == o.end && assumed == o.assumed;
    }
    // Order by end, then visible before assumed, so a normalized list keeps the visible one.
    bool operator<(const BorrowRef& o) const {
        if (param != o.param) return param < o.param;
        if (end != o.end) return end < o.end;
        return assumed < o.assumed;
    }
};

// A reference's pmod form (SECTION_BORROW_FACTS): param << 3 | end << 1 | assumed.
inline uint16_t encodeBorrowRef(const BorrowRef& r) {
    if (r.param >= (1u << 13)) throw std::logic_error("encodeBorrowRef: parameter index out of range");
    return static_cast<uint16_t>((r.param << 3) | (static_cast<unsigned>(r.end) << 1) |
                                 (r.assumed ? 1u : 0u));
}
inline BorrowRef decodeBorrowRef(uint16_t v) {
    BorrowRef r;
    r.param = static_cast<uint16_t>(v >> 3);
    const unsigned end = (v >> 1) & 3u;
    if (end > static_cast<unsigned>(BorrowEnd::Deep))
        throw std::logic_error("decodeBorrowRef: no such end");
    r.end = static_cast<BorrowEnd>(end);
    r.assumed = (v & 1u) != 0;
    return r;
}

// The body stores a value pointing into `from` into `into`.
struct BorrowStore {
    BorrowRef into;
    BorrowRef from;

    bool operator==(const BorrowStore& o) const { return into == o.into && from == o.from; }
    bool operator<(const BorrowStore& o) const {
        if (!(into == o.into)) return into < o.into;
        return from < o.from;
    }
};

// What `ref` names -- the whole of it, or, when `part` is set, only that field's storage
// (`push(s.b, 1)` on a `Two* s`: t0, part b).
//
// As a FREE: the body may free or move that storage (`push`, `+=`, an assignment).
// `ref.assumed` there means MAY: the parameter might not be the object the storage belongs to.
//
// As a RESULT: the result may point into it. With a part, into that field's storage
// (`at(t.items, 0)`: t0, part items), which a free of the same part ends at the caller; without
// one, into what `ref` names, which for an object managing its storage is that storage.
struct BorrowPartRef {
    BorrowRef ref;
    ISymbol part;   // empty: the whole object

    bool operator==(const BorrowPartRef& o) const { return ref == o.ref && part == o.part; }
    // By parameter, end and part, sure before may, so a normalized list keeps the sure one. A
    // part by NAME: an ISymbol's index is interning order, which differs between processes,
    // and the order is written into the pmod.
    bool operator<(const BorrowPartRef& o) const {
        if (ref.param != o.ref.param) return ref.param < o.ref.param;
        if (ref.end != o.ref.end) return ref.end < o.ref.end;
        if (part != o.part) return std::strcmp(part.c_str(), o.part.c_str()) < 0;
        return ref.assumed < o.ref.assumed;
    }
};

struct BorrowFacts {
    std::vector<BorrowPartRef> result;
    std::vector<BorrowStore> stores;
    std::vector<BorrowPartRef> frees;
    // Inferred, imported or assumed. A call to a FUNCTION whose facts are not known is a
    // compiler bug (a body nobody inferred), refused rather than read as "borrows nothing".
    bool known = false;

    bool operator==(const BorrowFacts& o) const {
        return known == o.known && result == o.result && stores == o.stores && frees == o.frees;
    }
};
