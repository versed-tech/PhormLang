#pragma once
// `--flag import-use`: how much of what a compile brings in is ever used.
//
// Each tally records items -- a key, the consumer that holds it, a group (the module it
// came from), a name, a kind and a size -- and marks the ones some consumer uses. The
// report, printed at the `backend` mark while every consumer is still alive, says per
// kind and per group how much was recorded and how much was used, and how many DISTINCT
// items the records are copies of. Keyed by address: a recorded item that is freed
// before the report must be forgotten, or a later item at the same address inherits it.
#include <transphorm/ISymbol.h>

#include <cstdint>

enum class UseTally : uint8_t {
    IMPORTED_AST,   // template ASTs a consumer imports from a pmod (size: AST nodes)
    STORE_IR,       // functions published to the spec store (size: IR instructions; a fresh
                    // load's image reference, not decoded: its record's bytes)
    DERIVED_OP,     // operator entries registered for a pointer / function-pointer type (size: bytes)
};

// Kinds, one enum per tally, in the order use_tally.cpp names them.
enum class ImportedAstKind : uint8_t { TYPE_TEMPLATE, CTOR, DTOR, GENERIC_FN, CONCRETE_INLINE };
enum class StoreIrKind : uint8_t { BUILT, FRESH_LOADED };
enum class DerivedOpKind : uint8_t { POINTER_OP, FNPTR_OP };

bool useTallyOn();
void useTallyRecord(UseTally tally, const void* key, const void* owner, ISymbol group,
                    ISymbol name, uint8_t kind, int64_t size);
// Typed wrappers, so a kind cannot be recorded under the wrong tally.
inline void useTallyRecord(const void* key, const void* owner, ISymbol group, ISymbol name,
                           ImportedAstKind kind, int64_t size) {
    useTallyRecord(UseTally::IMPORTED_AST, key, owner, group, name, static_cast<uint8_t>(kind), size);
}
inline void useTallyRecord(const void* key, const void* owner, ISymbol group, ISymbol name,
                           StoreIrKind kind, int64_t size) {
    useTallyRecord(UseTally::STORE_IR, key, owner, group, name, static_cast<uint8_t>(kind), size);
}
inline void useTallyRecord(const void* key, const void* owner, ISymbol group, ISymbol name,
                           DerivedOpKind kind, int64_t size) {
    useTallyRecord(UseTally::DERIVED_OP, key, owner, group, name, static_cast<uint8_t>(kind), size);
}
void useTallyMarkUsed(UseTally tally, const void* key);
void useTallyForget(UseTally tally, const void* key);
void useTallyReport();
