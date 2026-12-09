#include <platphorm/runtime_callbacks.h>

// The storage lives on the RUNTIME side because null is the runtime's own default:
// a JIT-only or AOT image registers nothing and every consumer here already tests for
// null. Only registration belongs to the interpreter, which calls setRuntimeCallbacks
// at startup.
static const RuntimeCallbacks* g_runtimeCallbacks = nullptr;

void setRuntimeCallbacks(const RuntimeCallbacks* callbacks) {
    g_runtimeCallbacks = callbacks;
}

const RuntimeCallbacks* getRuntimeCallbacks() {
    return g_runtimeCallbacks;
}
