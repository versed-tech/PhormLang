#include <transphorm/validation_registry.h>

#include <transphorm/type_registry.h>

void ValidationRegistry::registerDtorType(TypeInfo::ConstPointer t,
                                            const TypeRegistry& types) {
    if (!t) return;
    if (!seen_.insert(t).second) return;
    if (types.needsInit(t)) return;  // NEEDS_INIT types can't take bare `T v;`
    dtorTypes_.push_back(t);
}
