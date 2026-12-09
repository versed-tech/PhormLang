#pragma once

#include <transphorm/phorm_flags.h>   // kTypesDebug / kCallablesDebug / ... (the *_DEBUG gates)

#include <iostream>

// Runtime-configurable debug output for type/callable registration, ctor/dtor
// resolution, drop elaboration, actors, var scope, FFI, frees.
// Enable with PHORM_TYPES_DEBUG=1, PHORM_CALLABLES_DEBUG=1, ... (or --flag
// types-debug). Each gate reads the flag directly -- the flag IS the cached
// value (parsed once at FlagRegistry::init), so no wrapper / local cache.

#define TYPES_LOG(x) \
    do { if (kTypesDebug) { std::cerr << "[TYPES] " << x << std::endl << std::flush; } } while(0)

#define CALLABLES_LOG(x) \
    do { if (kCallablesDebug) { std::cerr << "[CALLABLES] " << x << std::endl << std::flush; } } while(0)

// Overload resolution, SUCCESSES INCLUDED, because a call that
// resolves emits no diagnostic, so two sites with identical source text and
// different outcomes cannot be compared, and the no-matching-overload error can
// only ever describe the half that failed.
#define OVERLOAD_LOG(x) \
    do { if (kOverloadDebug) { std::cerr << "[OVERLOAD] " << x << std::endl << std::flush; } } while(0)

#define CTORDTOR_LOG(x) \
    do { if (kCtordtorDebug) { std::cerr << "[CTORDTOR] " << x << std::endl << std::flush; } } while(0)

// drop / actor / varscope / ffi / free gates are read directly at their call
// sites as kDropDebug / kActorDebug / kVarscopeDebug / kFfiDebug / kFreeDebug.
