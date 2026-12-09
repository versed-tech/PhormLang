#include <transphorm/asm_name.h>

#include <cstring>

static char asciiLower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool asmNameIs(const char* s, const char* lowerLit) {
    if (!s) return false;
    for (; *s && *lowerLit; ++s, ++lowerLit) {
        if (asciiLower(*s) != *lowerLit) return false;
    }
    return *s == 0 && *lowerLit == 0;
}

std::string asmNameLower(const char* s) {
    std::string out;
    if (!s) return out;
    for (; *s; ++s) out += asciiLower(*s);
    return out;
}

static const AsmEvexLaneAlias kEvexLaneAliases[] = {
    {"vmovdqa32", "vmovdqa", 4}, {"vmovdqa64", "vmovdqa", 8},
    {"vmovdqu32", "vmovdqu", 4}, {"vmovdqu64", "vmovdqu", 8},
};

const AsmEvexLaneAlias* asmEvexLaneAlias(const char* lower) {
    if (!lower) return nullptr;
    for (const AsmEvexLaneAlias& a : kEvexLaneAliases)
        if (std::strcmp(a.evex, lower) == 0) return &a;
    return nullptr;
}
