#pragma once

// ============================================================================
// Builtin Enum Definitions
// ============================================================================
//
// X-macro definitions for builtin enum types. This ensures variant names and
// tag indices stay in sync between TypeRegistry registration and intrinsic
// implementations.
//
// Each macro takes an X(name, tag) callback.
//
// File and FileRW are defined by the fs module, Socket, SocketRW and IoCompletion by net
// (scripts/modules). The platform is the host-injected `PLATFORM`
// comptime define (`#if (PLATFORM == "Windows")`; comptime_defines.h).

#include <transphorm/symbols.h>

#include <vector>

// ============================================================================
// Signal Enum (shared definition in platphorm/signal_defs.h)
// ============================================================================

#include <platphorm/signal_defs.h>

inline std::vector<ISymbol> getSignalVariantNames() {
    return {
        #define X(name, tag) ISymbol::intern(#name),
        SIGNAL_VARIANTS(X)
        #undef X
    };
}
