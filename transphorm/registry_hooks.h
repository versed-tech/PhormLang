#pragma once
// Registry hooks: `#on_register<T> SIGNATURE { ... }`, code a library runs at compile time for
// each registered function or operator SIGNATURE matches. The `hash` module derives HASHABLE
// with one, `btree` ORDERED and EQUATABLE.
//
// A hook runs when its result can be seen: when a trait is asked of a type the match binds
// (CallableRegistry::typeHasTrait), or at the end of the check of the unit that declares the
// function. Running each match at the registration itself would evaluate a handler for every
// `==` of every import, nearly all of them on types nobody asks about.
#include <transphorm/ISymbol.h>
#include <transphorm/operator_fixity.h>
#include <transphorm/type_info.h>
#include <cstdint>
#include <vector>

struct CallableInfo;

struct RegistryHook {
    ISymbol name;                                     // the function's name, or the operator's lexeme
    bool isOperator = false;
    Fixity fixity = Fixity::INFIX;                    // an operator's
    std::vector<TypeInfo::ConstPointer> typeParams;   // $0, $1, ... as the signature spells them
    TypeInfo::Signature signature;                    // [return, params...]
    ISymbol handlerName;                              // the synthesized function holding the body
    ISymbol sourceModule;                             // with declSequenceIndex, the hook's identity
    uint32_t declSequenceIndex = 0;                   // (a re-import is the same hook)
    bool ownUnit = false;                             // declared by the unit being compiled
    size_t scanned = 0;                               // how many of the name's overloads it has met
};

// One hook to run for one registered callable, `types` its type parameters' bindings in order.
struct HookRun {
    const RegistryHook* hook = nullptr;
    const CallableInfo* registered = nullptr;
    std::vector<TypeInfo::ConstPointer> types;
};

// Whether `callable` has the hook's name and shape; `types` then holds what each type parameter
// is bound to. A by-value parameter's own `const` is no part of the match: `==` on
// `const string` binds `string`.
bool matchRegistryHook(const RegistryHook& hook, const CallableInfo& callable,
                       std::vector<TypeInfo::ConstPointer>& types);
