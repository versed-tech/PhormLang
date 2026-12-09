#pragma once

#include <transphorm/mix_hash.h>

#include <cstdint>
#include <cstddef>
#include <string_view>
#include <functional>

// ISymbolMtx: Interned symbol for compiler identifiers
//
// Based on Rust's rustc Symbol design: a u32 index into an intern pool.
// - O(1) equality via index comparison
// - O(1) hashing via index
// - 4 bytes per symbol (vs 16 for pointer-based)
// - Thread-safe interning with shared_mutex
//
// References:
// - Rust Symbol: https://github.com/rust-lang/rust/blob/master/compiler/rustc_span/src/symbol.rs
// - Fast Rust Interner: https://matklad.github.io/2020/03/22/fast-simple-rust-interner.html

class ISymbolMtx {
public:
    // Default: empty symbol
    constexpr ISymbolMtx() noexcept : index_(0) {}

    // Intern a string (thread-safe, deduplicates)
    static ISymbolMtx intern(const char* str, size_t len);
    static ISymbolMtx intern(const char* str);
    static ISymbolMtx intern(std::string_view sv) { return intern(sv.data(), sv.size()); }

    // Access the underlying string (requires pool lookup)
    const char* c_str() const noexcept;
    size_t size() const noexcept;
    bool empty() const noexcept { return index_ == 0; }

    // Conversion to string_view
    operator std::string_view() const noexcept { return {c_str(), size()}; }

    // O(1) index equality
    bool operator==(ISymbolMtx other) const noexcept { return index_ == other.index_; }
    bool operator!=(ISymbolMtx other) const noexcept { return index_ != other.index_; }

    // String comparison (for convenience when sym:: constant not available)
    //bool operator==(const char* s) const noexcept;
    //bool operator!=(const char* s) const noexcept { return !(*this == s); }
    //bool operator==(std::string_view sv) const noexcept;
    //bool operator!=(std::string_view sv) const noexcept { return !(*this == sv); }

    // Ordered comparison (arbitrary but stable)
    bool operator<(ISymbolMtx other) const noexcept { return index_ < other.index_; }
    bool operator<=(ISymbolMtx other) const noexcept { return index_ <= other.index_; }
    bool operator>(ISymbolMtx other) const noexcept { return index_ > other.index_; }
    bool operator>=(ISymbolMtx other) const noexcept { return index_ >= other.index_; }

    // Hash value (index with bit mixing for good distribution)
    size_t hash() const noexcept { return mix_hash(index_); }

    // Raw index access (for serialization/debugging)
    uint32_t index() const noexcept { return index_; }

    // Reconstruct from index (for deserialization)
    static ISymbolMtx fromIndex(uint32_t idx) noexcept { return ISymbolMtx(idx); }

private:
    uint32_t index_;  // 0 = empty, 1+ = valid index into pool

    explicit constexpr ISymbolMtx(uint32_t idx) noexcept : index_(idx) {}
};

// Macro for interning string literals (benchmark-only; production code
// uses the ISYM macro from ISymbol.h)
#define ISYM_MTX(lit) ISymbolMtx::intern(lit, strlen(lit))

// std::hash specialization
namespace std {
    template<>
    struct hash<ISymbolMtx> {
        size_t operator()(ISymbolMtx s) const noexcept {
            return s.hash();
        }
    };
}

// ostream support
#include <ostream>
inline std::ostream& operator<<(std::ostream& os, ISymbolMtx s) {
    return os << s.c_str();
}
