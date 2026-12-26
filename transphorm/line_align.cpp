#include <transphorm/line_align.h>

#include <transphorm/type_info.h>

bool startsOnCacheLine(const TypeInfo* t) {
    if (!t) return false;
    t = t->unwrap();
    if (t->size < kCacheLineBytes) return false;
    if (t->isBuffer()) {
        const TypeInfo* element = t->base;
        while (element && element->isBuffer()) element = element->unwrap()->base;
        if (!element) return false;
        return element->size >= 4 || t->size >= 256;
    }
    if (!t->isStruct()) return false;
    for (TypeInfo::ConstPointer field : t->fields.types)
        if (startsOnCacheLine(field)) return true;
    return false;
}
