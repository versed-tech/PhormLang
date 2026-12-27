#pragma once

#include <platphorm/flat_map.h>   // FlatHash

#include <transphorm/mix_hash.h>

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstring>       // strlen -- used by the ISYM() macro below
#include <string_view>
#include <functional>
#include <vector>

// ISymbol: Interned symbol for compiler identifiers
//
// Based on Rust's rustc Symbol design: a u32 index into an intern pool.
// - O(1) equality via index comparison
// - O(1) hashing via index
// - 4 bytes per symbol (vs 16 for pointer-based)
// - Lock-free thread-safe interning (see ISymbol.cpp)
//
// References:
// - Rust Symbol: https://github.com/rust-lang/rust/blob/master/compiler/rustc_span/src/symbol.rs
// - Fast Rust Interner: https://matklad.github.io/2020/03/22/fast-simple-rust-interner.html
//
// A shared_mutex + std::unordered_map implementation is kept
// as ISymbolMtx (ISymbolMtx.h/.cpp) so the benchmark in
// conphorm/test_intern_bench.cpp can drive both head-to-head.

class ISymbol {
public:
    // Default: empty symbol
    constexpr ISymbol() noexcept : index_(0) {}

    // Intern a string (thread-safe, deduplicates)
    static ISymbol intern(const char* str, size_t len);
    static ISymbol intern(const char* str);
    static ISymbol intern(std::string_view sv) { return intern(sv.data(), sv.size()); }

    // Access the underlying string (requires pool lookup)
    const char* c_str() const noexcept;
    size_t size() const noexcept;
    bool empty() const noexcept { return index_ == 0; }

    // Conversion to string_view
    operator std::string_view() const noexcept { return {c_str(), size()}; }

    // O(1) index equality
    bool operator==(ISymbol other) const noexcept { return index_ == other.index_; }
    bool operator!=(ISymbol other) const noexcept { return index_ != other.index_; }

    // String comparison (for convenience when sym:: constant not available)
    //bool operator==(const char* s) const noexcept;
    //bool operator!=(const char* s) const noexcept { return !(*this == s); }
    //bool operator==(std::string_view sv) const noexcept;
    //bool operator!=(std::string_view sv) const noexcept { return !(*this == sv); }

    // Ordered comparison (arbitrary but stable)
    bool operator<(ISymbol other) const noexcept { return index_ < other.index_; }
    bool operator<=(ISymbol other) const noexcept { return index_ <= other.index_; }
    bool operator>(ISymbol other) const noexcept { return index_ > other.index_; }
    bool operator>=(ISymbol other) const noexcept { return index_ >= other.index_; }

    // Hash value (index with bit mixing for good distribution)
    size_t hash() const noexcept { return mix_hash(index_); }

    // Raw index access (for serialization/debugging)
    uint32_t index() const noexcept { return index_; }

    // Reconstruct from index (for deserialization)
    static ISymbol fromIndex(uint32_t idx) noexcept { return ISymbol(idx); }

private:
    uint32_t index_;  // 0 = empty, 1+ = valid index into pool

    explicit constexpr ISymbol(uint32_t idx) noexcept : index_(idx) {}
};

// Macro for interning string literals
#define ISYM(lit) ISymbol::intern(lit, strlen(lit))

// Module boundary in a qualified callee name `module.funcname<signature>`.
// The module qualifier may itself contain dots (an extern's DLL name, e.g.
// "msvcrt.dll"), and the signature (`@`-separated params, function_ptr `(...)`,
// `->` return) can embed module-qualified TYPE names ("http_proto.HttpRequest")
// whose dots must NOT be mistaken for the boundary, as can a glue name's own type
// arguments ("umap.__dtor_umap<...->gl_kit.MsgResult>"). Scans only the
// `module.funcname` prefix -- up to the first of '@', '$', '<', '(' -- and returns
// its LAST dot (nullptr when the name is unqualified). Neither a first-dot
// (strchr) nor a last-dot (strrchr) split is correct on its own: strchr
// mis-parses DLL-name modules ("msvcrt" + "dll._c_sqrt2@double"), strrchr
// mis-parses signatures carrying `module.Type` names.
const char* moduleQualifierDot(const char* s);

// `module.funcname<signature>` split at moduleQualifierDot into its two halves.
// False, with both outputs untouched, when the name is unqualified.
bool splitModuleQualified(ISymbol name, ISymbol& module, ISymbol& unqualified);
// A canonical call name's mangled half: the unqualified part, or the name itself when it has
// no module qualifier (a script's function).
ISymbol mangledOfCallName(ISymbol name);

// Order by SPELLING. An ISymbol's index -- and so its hash, and an unordered
// container's iteration order -- depends on what the process interned first, so
// anything serialized from a symbol set is ordered with these to stay a function
// of the source alone.
inline bool symbolNameLess(ISymbol a, ISymbol b) {
    return std::strcmp(a.c_str(), b.c_str()) < 0;
}
template<typename Symbols>
std::vector<ISymbol> sortedByName(const Symbols& symbols) {
    std::vector<ISymbol> v(symbols.begin(), symbols.end());
    std::sort(v.begin(), v.end(), symbolNameLess);
    return v;
}

// std::hash specialization
namespace std {
    template<>
    struct hash<ISymbol> {
        size_t operator()(ISymbol s) const noexcept {
            return s.hash();
        }
    };
}

template <>
struct FlatHash<ISymbol> {
    static constexpr bool exact = true;   // two symbols are equal when their indices are
    static uint32_t tag(ISymbol s) { return s.index(); }
};

// ostream support
#include <ostream>
inline std::ostream& operator<<(std::ostream& os, ISymbol s) {
    return os << s.c_str();
}
