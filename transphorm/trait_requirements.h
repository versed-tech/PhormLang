#pragma once
// A trait that follows from the functions a type has:
//
//     #trait<T> "HASHABLE" requires operator ==(T, T) -> bool, hash(T) -> size_t;
//
// A type has the trait when every function listed is registered for it. A trait may be declared
// so more than once, by one module or several: any one declaration that is met is enough.
//
// The registered callables are looked at when the trait is asked for
// (CallableRegistry::typeHasTrait), and only those the asking code could call count: a generic
// body sees its own module's world and its type arguments' modules, so what the program that
// specializes it defines elsewhere is no answer to its question. Nothing is kept: the next asker
// may see other functions, and a missing one may still come from the rest of the file.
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
