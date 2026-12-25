// Matching a registered callable against a signature over type parameters (signature_pattern.h).
#include <transphorm/signature_pattern.h>

#include <transphorm/callable_registry.h>
#include <transphorm/type_registry.h>

#include <unordered_map>

bool matchSignaturePattern(const SignaturePattern& pattern, const CallableInfo& callable,
                           std::vector<TypeInfo::ConstPointer>& types) {
    types.clear();
    if (callable.name != pattern.name || callable.isOperator() != pattern.isOperator) return false;
    if (pattern.isOperator && callable.fixity != pattern.fixity) return false;
    const TypeInfo::Signature& sig = callable.signature;
    if (sig.size() != pattern.signature.size() || sig.empty() || !sig[0]) return false;
    std::unordered_map<ISymbol, TypeInfo::ConstPointer> bindings;
    if (!TypeRegistry::matchTypePattern(pattern.signature[0], sig[0], bindings)) return false;
    for (size_t i = 1; i < sig.size(); ++i)
        if (!sig[i] || !TypeRegistry::matchTypePattern(pattern.signature[i]->unwrap(), sig[i]->unwrap(), bindings))
            return false;
    for (TypeInfo::ConstPointer param : pattern.typeParams) {
        const auto bound = bindings.find(param->name);
        if (bound == bindings.end()) return false;
        types.push_back(bound->second);
    }
    return true;
}

std::string describeSignaturePattern(const SignaturePattern& pattern, TypeInfo::ConstPointer type) {
    const std::string param = pattern.typeParams.at(0)->name.c_str();
    // The parameter's name is `$0`, which no other type's name holds.
    const auto spelled = [&](TypeInfo::ConstPointer t) {
        std::string text = t->name.c_str();
        for (size_t at = text.find(param); at != std::string::npos; at = text.find(param, at + type->name.size()))
            text.replace(at, param.size(), type->name.c_str());
        return text;
    };
    std::string out = pattern.isOperator ? "operator " : "";
    out += pattern.name.c_str();
    out += '(';
    for (size_t i = 1; i < pattern.signature.size(); ++i) {
        if (i > 1) out += ", ";
        out += spelled(pattern.signature[i]);
    }
    return out + ") -> " + spelled(pattern.signature[0]);
}
