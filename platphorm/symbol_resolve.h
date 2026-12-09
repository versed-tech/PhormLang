#pragma once

// symbol_resolve — resolve a return address / code pointer to a human-readable
// symbol. Shared by transphorm (IRGen debug instrumentation) and platphorm (actor
// crash handler, trace formatting). Thin wrapper around Win32 DbgHelp on
// Windows; falls back to raw hex on other platforms. Lazy one-time init of
// DbgHelp — no cost until first call.
//
// Usage:
//   char sym[256];
//   formatSymbol(returnAddr, sym, sizeof(sym));
//   // sym is now "mangled_name+0xOFFSET" or "module+RVA" or "? (0x...)"
//
//   char file[260]; int line = 0;
//   if (getSourceLine(returnAddr, file, sizeof(file), &line)) {
//       // file is source file path, line is line number
//   }

#include <cstddef>

// Format an address as "symbol+0xOFFSET" / "module.dll+0xRVA" / "? (0x...)"
// into `out`. Always null-terminates. Safe from SEH handlers (no allocation).
void formatSymbol(void* addr, char* out, size_t outLen);

// Resolve source-file and line for an address. Returns true on success,
// filling `fileOut` (path, null-terminated) and `*lineOut`. Returns false if
// no line info is available; `fileOut` set to empty string, `*lineOut` to 0.
bool getSourceLine(void* addr, char* fileOut, size_t fileLen, int* lineOut);

// "<module>+0xRVA" for an address, or false (empty `out`) if it is in no loaded module.
// NO DbgHelp, so it is safe where formatSymbol is not: inside an exception handler
// running on a small fiber stack, where DbgHelp's first symbol load runs off the end.
bool formatModuleRva(void* addr, char* out, size_t outLen);

// The return addresses of the calls the CALLER of this function is inside, innermost first,
// at most `maxFrames`: through JIT frames too (their unwind tables are registered). Returns
// how many it wrote. Allocates nothing.
int captureNativeStack(void** frames, int maxFrames);

// The base of the loaded image holding `addr` (an executable or a library), or null for
// none (JIT code, the heap).
void* moduleBaseOf(void* addr);
