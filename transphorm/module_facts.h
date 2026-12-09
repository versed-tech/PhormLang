#pragma once

#include <transphorm/ISymbol.h>

#include <cstdint>
#include <utility>
#include <vector>

// The backend facts a module image records (SECTION_FUNCTION_FACTS): each exported function's
// FN_FACT_BITS by mangled name, and the facts hash the image's header carries (0 for none).
// ModuleWriter reports what it wrote; the in-process module store hands it to a dependent
// compiled before the image existed, so that dependent consumes what loading the image would
// give it.
struct ModuleFacts {
    std::vector<std::pair<ISymbol, uint16_t>> bits;
    uint64_t hash = 0;
};
