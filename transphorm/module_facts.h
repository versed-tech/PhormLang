#pragma once

#include <transphorm/ISymbol.h>
#include <transphorm/stack_summary.h>   // StackSummary (held by value)

#include <cstdint>
#include <utility>
#include <vector>

// The backend facts a module image records: each exported function's FN_FACT_BITS
// (SECTION_FUNCTION_FACTS) and stack summary (SECTION_STACK_FACTS) by mangled name, and the facts
// hash the image's header carries (0 for none). ModuleWriter reports what it wrote; the in-process
// module store hands it to a dependent compiled before the image existed, so that dependent
// consumes what loading the image would give it.
struct ModuleFacts {
    std::vector<std::pair<ISymbol, uint16_t>> bits;
    std::vector<std::pair<ISymbol, StackSummary>> stack;
    uint64_t hash = 0;
};
