#pragma once
// Registry hooks: `#on_register<T> SIGNATURE { ... }`, code a library runs at compile time for
// each registered function or operator SIGNATURE matches. A trait that only asks for functions
// to exist needs none: `#trait<T> "NAME" requires ...` (trait_requirements.h) runs no code.
//
// A hook runs when its result can be seen: when a trait is asked of a type the match binds
// (CallableRegistry::typeHasTrait), or at the end of the check of the unit that declares the
// function. Running each match at the registration itself would evaluate a handler for every
// `==` of every import, nearly all of them on types nobody asks about.
#include <transphorm/ISymbol.h>
#include <transphorm/signature_pattern.h>
#include <transphorm/type_info.h>

#include <cstdint>
#include <vector>

struct CallableInfo;

struct RegistryHook {
    SignaturePattern pattern;
    ISymbol handlerName;                // the synthesized function holding the body
    ISymbol sourceModule;               // with declSequenceIndex, the hook's identity
    uint32_t declSequenceIndex = 0;     // (a re-import is the same hook)
    bool ownUnit = false;               // declared by the unit being compiled
    size_t scanned = 0;                 // how many of the name's overloads it has met
};

// One hook to run for one registered callable, `types` its type parameters' bindings in order.
struct HookRun {
    const RegistryHook* hook = nullptr;
    const CallableInfo* registered = nullptr;
    std::vector<TypeInfo::ConstPointer> types;
};
