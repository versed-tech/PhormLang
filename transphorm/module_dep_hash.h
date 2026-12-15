#pragma once

#include <transphorm/ISymbol.h>

#include <cstdint>

// One dependency a module image records (SECTION_DEPENDENCIES): the dependency's source hash, its
// interface hash at the image's build, and the facts hash of the interface the image consumed
// (0 = it consumed none, so no later facts can make it wrong).
struct ModuleDepHash {
    ISymbol name;
    uint64_t hash = 0;
    uint64_t interfaceHash = 0;
    uint64_t factsHash = 0;
};
