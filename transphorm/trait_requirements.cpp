// Traits declared by the functions they need (trait_requirements.h): the registry's side.
#include <transphorm/trait_requirements.h>

#include <transphorm/callable_registry.h>
#include <transphorm/type_registry.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

void CallableRegistry::registerTraitRequirements(TraitRequirements requirements) {
    types_.registerTrait(requirements.trait);
    const uint64_t bit = types_.traitBit(requirements.trait);
    if (bit == 0)
        throw std::runtime_error(std::string("#trait: no bit is left for trait '") + requirements.trait.c_str() + "'");
    types_.setTraitDerived(bit);
    placeDirective(traitRequirements_, std::move(requirements));
}

// Whether a function registered for `bound` is one for `type`: the type itself, or a template
// that covers it (`hash<T>(Box<T>)` serves `Box<int>`, `show<T>(T)` every type). The answer may
// not wait for the specialization: that is registered only once something calls it.
static bool servesType(TypeInfo::ConstPointer bound, TypeInfo::ConstPointer type) {
    if (bound == type) return true;
    std::unordered_map<ISymbol, TypeInfo::ConstPointer> bindings;
    return bound->hasUnresolvedTypeParams() && TypeRegistry::matchTypePattern(bound, type, bindings);
}

bool CallableRegistry::hasFunctionFor(const SignaturePattern& pattern, TypeInfo::ConstPointer type) const {
    std::vector<TypeInfo::ConstPointer> bound;
    const std::vector<CallableInfo*>& overloads = getOverloads(pattern.name);
    return std::any_of(overloads.begin(), overloads.end(), [&](const CallableInfo* ci) {
        return !ci->deleted && matchSignaturePattern(pattern, *ci, bound) && servesType(bound[0], type);
    });
}

bool CallableRegistry::meetsTraitRequirements(TypeInfo::ConstPointer type, ISymbol trait) const {
    return std::any_of(traitRequirements_.begin(), traitRequirements_.end(), [&](const auto& declared) {
        return declared->trait == trait &&
            std::all_of(declared->functions.begin(), declared->functions.end(),
                        [&](const SignaturePattern& f) { return hasFunctionFor(f, type); });
    });
}

std::string CallableRegistry::missingForTrait(TypeInfo::ConstPointer type, ISymbol trait) const {
    type = type->unwrap();
    // Of several declarations, the one nearest to being met.
    std::vector<const SignaturePattern*> fewest;
    for (const auto& declared : traitRequirements_) {
        if (declared->trait != trait) continue;
        std::vector<const SignaturePattern*> missing;
        for (const SignaturePattern& f : declared->functions)
            if (!hasFunctionFor(f, type)) missing.push_back(&f);
        if (missing.empty()) return {};
        if (fewest.empty() || missing.size() < fewest.size()) fewest = std::move(missing);
    }
    if (fewest.empty()) return {};
    std::string out = std::string("'") + type->name.c_str() + "' is not " + trait.c_str() + ": it has no ";
    for (size_t i = 0; i < fewest.size(); ++i) {
        if (i > 0) out += " and no ";
        out += "`" + describeSignaturePattern(*fewest[i], type) + "`";
    }
    return out;
}
