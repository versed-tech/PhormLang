#pragma once
#include <transphorm/type_info.h>

#include <unordered_set>
#include <vector>

class TypeRegistry;

// Compile-time validator queue for the zero-safe-destructor contract.
//
// Every struct/enum with a user destructor goes through `registerDtorType`
// at classification time (type_checker → CallableRegistry::populateDtorCaches).
// At the end of IRGen the queue is flushed: each registered type T gets a
// synthetic `{ T _v; }` block fed to the comptime interpreter, which
// zero-inits the slot and runs T's destructor on the all-zero bytes at
// scope exit. If the destructor isn't zero-safe (deref of a non-checked
// pointer field, etc.) the compiler crashes — loudly, with the most
// recent registration's type name on stderr.
//
// `NEEDS_INIT` types are filtered out: they cannot be bare-declared by
// language rule, so the all-zero path is unreachable for them and
// validation would just blow up trying to compile `T _v;`.
class ValidationRegistry {
public:
    // Idempotent record. `types` is consulted to filter NEEDS_INIT.
    void registerDtorType(TypeInfo::ConstPointer t, const TypeRegistry& types);

    // Insertion-ordered list of types to validate. IRGen iterates this at
    // end-of-pass.
    const std::vector<TypeInfo::ConstPointer>& dtorTypes() const { return dtorTypes_; }

private:
    std::vector<TypeInfo::ConstPointer> dtorTypes_;
    std::unordered_set<TypeInfo::ConstPointer> seen_;
};
