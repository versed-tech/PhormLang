#pragma once

#include <cstdint>

// The deepest stack a function's calls reach from its entry, its own frame included, as the actor
// stack analysis measured it at the end of its module's backend (summarizeFunctionStacks). A
// dependent module's analysis prices a call into the function at this, where it cannot follow the
// body. Recorded in the module image (SECTION_STACK_FACTS) for each exported function.
struct StackSummary {
    bool known = false;
    bool unbounded = false;   // a recursion is reachable from it: no static bound
    uint32_t bytes = 0;
};
