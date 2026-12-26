#pragma once
// A function's or operator's signature over type parameters, `operator ==(T, T) -> bool`: what
// `#on_register` (registry_hooks.h) and a trait's `requires` (trait_requirements.h) look for
// among the registered callables.
#include <transphorm/ISymbol.h>
#include <transphorm/operator_fixity.h>
#include <transphorm/type_info.h>

#include <string>
#include <vector>

struct CallableInfo;

struct SignaturePattern {
    ISymbol name;                                     // the function's name, or the operator's lexeme
    bool isOperator = false;
    Fixity fixity = Fixity::INFIX;                    // an operator's
    std::vector<TypeInfo::ConstPointer> typeParams;   // $0, $1, ... as the signature spells them
    TypeInfo::Signature signature;                    // [return, params...]
};

// Whether `callable` has the pattern's name and shape; `types` then holds what each type
// parameter is bound to, for a template a type over the template's own parameters. A by-value
// parameter's own `const` is no part of the match: `==` on `const string` binds `string`.
bool matchSignaturePattern(const SignaturePattern& pattern, const CallableInfo& callable,
                           std::vector<TypeInfo::ConstPointer>& types);

// The pattern as source, with `type` for its one type parameter: `hash(Point) -> size_t`.
std::string describeSignaturePattern(const SignaturePattern& pattern, TypeInfo::ConstPointer type);
