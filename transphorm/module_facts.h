#pragma once

#include <transphorm/ISymbol.h>
#include <transphorm/stack_summary.h>   // StackSummary (held by value)

#include <cstdint>
#include <vector>

// The backend facts a module image records: each exported function's FN_FACT_BITS
// (SECTION_FUNCTION_FACTS) and stack summary (SECTION_STACK_FACTS), and the facts hash the image's
// header carries (0 for none). ModuleWriter reports what it wrote; the in-process module store
// hands it to a dependent compiled before the image existed, so that dependent consumes what
// loading the image would give it. `bits` therefore names every exported function, those without a
// fact too: the interface published before the backend ran may give one a fact that the final body
// does not have, and a load of the image would not.
//
// Each is known by its home and mangled name. The home is not always the recording module: an
// image also lists the specializations it holds of other modules' templates (`string` lists
// `reserve@ThinArray<char>`, homed at `thin_array`).
struct ModuleFacts {
    struct Bits {
        ISymbol home;
        ISymbol mangledName;
        uint16_t bits;
    };
    struct Stack {
        ISymbol home;
        ISymbol mangledName;
        StackSummary summary;
    };
    std::vector<Bits> bits;
    std::vector<Stack> stack;
    uint64_t hash = 0;
};
