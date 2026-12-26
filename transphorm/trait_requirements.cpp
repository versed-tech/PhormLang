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

const CallableInfo* CallableRegistry::functionFor(const SignaturePattern& pattern, TypeInfo::ConstPointer type,
                                                  const VisibleSet* from) const {
    std::vector<TypeInfo::ConstPointer> bound;
    for (const CallableInfo* ci : getOverloads(pattern.name))
        if (!ci->deleted && (!from || visibleFrom(ci, *from)) && matchSignaturePattern(pattern, *ci, bound) &&
            servesType(bound[0], type))
            return ci;
    return nullptr;
}

bool CallableRegistry::meetsTraitRequirements(TypeInfo::ConstPointer type, ISymbol trait,
                                              const VisibleSet& from) const {
    return std::any_of(traitRequirements_.begin(), traitRequirements_.end(), [&](const auto& declared) {
        return declared->trait == trait &&
            std::all_of(declared->functions.begin(), declared->functions.end(),
                        [&](const SignaturePattern& f) { return functionFor(f, type, &from) != nullptr; });
    });
}

static std::string describeModule(ISymbol module) {
    return module.empty() ? std::string("the program") : std::string("module '") + module.c_str() + "'";
}

std::string CallableRegistry::missingForTrait(TypeInfo::ConstPointer type, ISymbol trait,
                                              const VisibleSet& from) const {
    type = type->unwrap();
    // Of several declarations, the one nearest to being met.
    std::vector<const SignaturePattern*> fewest;
    for (const auto& declared : traitRequirements_) {
        if (declared->trait != trait) continue;
        std::vector<const SignaturePattern*> missing;
        for (const SignaturePattern& f : declared->functions)
            if (!functionFor(f, type, &from)) missing.push_back(&f);
        if (missing.empty()) return {};
        if (fewest.empty() || missing.size() < fewest.size()) fewest = std::move(missing);
    }
    if (fewest.empty()) return {};
    std::string out = std::string("'") + type->name.c_str() + "' is not " + trait.c_str() + ": it has no ";
    for (size_t i = 0; i < fewest.size(); ++i) {
        if (i > 0) out += " and no ";
        out += "`" + describeSignaturePattern(*fewest[i], type) + "`";
    }
    // Those that are written, only out of the asking code's sight: by whom, and where they belong.
    std::string definers;
    for (const SignaturePattern* f : fewest)
        if (const CallableInfo* hidden = functionFor(*f, type, nullptr)) {
            const std::string definer = describeModule(hidden->module);
            if (definers.find(definer) == std::string::npos) definers += (definers.empty() ? "" : " and ") + definer;
        }
    if (definers.empty()) return out;
    out += ". Defined in " + definers + ", out of sight of " + describeModule(from.unit) + ": it must be in ";
    if (type->module == sym::BUILTIN) out += "a module imported there";
    else if (type->module.empty()) out += "the program, with the type";
    else out += "the type's module ('" + std::string(type->module.c_str()) + "') and exported";
    return out;
}
