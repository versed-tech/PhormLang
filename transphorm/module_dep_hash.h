#pragma once

#include <transphorm/ISymbol.h>

#include <cstdint>

// One dependency a module image records (SECTION_DEPENDENCIES): the dependency's source hash, its
// interface hash at the image's build, and the facts hash of the interface the image consumed
// (0 = it consumed none, so no later facts can make it wrong), and whether the image's comptime ran
// the module's code: then its source hash, `hash`, gates the image too, since a #graft generator's
// or a #literal handler's output follows its body, which no interface hash covers. A module whose
// code ran only through another's is recorded as well, though the image does not import it.
struct ModuleDepHash {
    ISymbol name;
    uint64_t hash = 0;
    uint64_t interfaceHash = 0;
    uint64_t factsHash = 0;
    bool ranAtComptime = false;
};
