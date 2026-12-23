#include <transphorm/field_tag.h>

#include <cstdio>

static constexpr uint32_t kWidthBits = 3;
static constexpr uint32_t kFieldBits = 11;
static constexpr uint32_t kStructShift = kWidthBits + kFieldBits;
static constexpr uint32_t kWidthMask = (1u << kWidthBits) - 1;
static constexpr uint32_t kFieldMask = (1u << kFieldBits) - 1;

uint32_t makeFieldTag(const char* structName, size_t field) {
    if (field + 1 > kFieldMask) return 0;
    uint32_t h = 2166136261u;   // FNV-1a
    for (const char* c = structName; *c; ++c) h = (h ^ static_cast<unsigned char>(*c)) * 16777619u;
    h ^= h >> 18;               // the high bits into the ones kept
    return (h << kStructShift) | (static_cast<uint32_t>(field + 1) << kWidthBits);
}

uint32_t fieldTagOfWidth(uint32_t tag, size_t bytes) {
    if (tag == 0) return 0;
    for (uint32_t w = 0; w <= 6; ++w)
        if (bytes == (size_t{1} << w)) return (tag & ~kWidthMask) | w;
    return 0;
}

size_t fieldTagBytes(uint32_t tag) {
    return tag == 0 ? 0 : size_t{1} << (tag & kWidthMask);
}

bool differentFieldsOfOneStruct(uint32_t a, uint32_t b) {
    if (a == 0 || b == 0) return false;
    const uint32_t fa = a >> kWidthBits, fb = b >> kWidthBits;
    return (fa >> kFieldBits) == (fb >> kFieldBits) && fa != fb;
}

std::string describeFieldTag(uint32_t tag) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%x.%u", tag >> kStructShift, ((tag >> kWidthBits) & kFieldMask) - 1);
    return buf;
}
