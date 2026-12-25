#pragma once
// A trait that follows from the functions a type has:
//
//     #trait<T> "HASHABLE" requires operator ==(T, T) -> bool, hash(T) -> size_t;
//
// A type has the trait when every function listed is registered for it. A trait may be declared
// so more than once, by one module or several: any one declaration that is met is enough.
//
// The registered callables are looked at when the trait is asked for
// (CallableRegistry::typeHasTrait). A yes is kept, since nothing unregisters a function; a no is
// not, since the missing one may still come: from the rest of the file, or in a module that
// imports both the type's and the function's.
#include <transphorm/ISymbol.h>
#include <transphorm/signature_pattern.h>

#include <cstdint>
#include <vector>

struct TraitRequirements {
    ISymbol trait;
    std::vector<SignaturePattern> functions;
    ISymbol sourceModule;               // with declSequenceIndex, the declaration's identity
    uint32_t declSequenceIndex = 0;     // (a re-import is the same declaration)
    bool ownUnit = false;               // declared by the unit being compiled
};
