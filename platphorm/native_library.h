#pragma once

// Binding a `#from "..."` extern: loading its library and finding its symbol. One path for a
// JIT run (CallableRegistry::resolveExtern) and an AOT image's startup (phorm_run_image).

// The library `path` names, as the OS loader resolves it (LoadLibraryA / dlopen RTLD_NOW |
// RTLD_GLOBAL; a path with a directory loads with LOAD_WITH_ALTERED_SEARCH_PATH on Windows, so
// its own dependencies come from beside it). Null when it does not load, which is reported on
// stderr with the OS error. A JIT run hands it the library beside the declaring module when
// one is there (CallableRegistry::externLibraryPath); an AOT image hands it the name.
void* phorm_load_native_library(const char* path);

// `name` in `library`, or null when it does not export it. A miss is not reported: a `from`
// block may declare more than the installed library exports, and only a call to a missing
// symbol is an error (the trap below). PHORM_FFI_DEBUG prints misses.
void* phorm_native_library_symbol(void* library, const char* name);

// The dispatch entry of an extern whose symbol did not resolve on this platform: a call fails
// with a diagnostic instead of jumping to address 0. Never returns, so the ABI it is called
// under does not matter.
extern "C" void phorm_unresolved_extern_trap();
