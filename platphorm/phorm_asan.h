#pragma once

// ============================================================================
// PHORM_ASAN_BUILD -- "this translation unit is compiled under AddressSanitizer".
// ============================================================================
//
// ONE definition, because two things have to stand aside for ASan and a
// second copy of the detection is how they would drift apart:
//
//   * PhormAllocator as the Phorm heap (runtime_helpers.cpp) -- an allocator ASan
//     does not own hides its redzones, so a clean run would mean nothing.
//   * our DbgHelp symbol handler (symbol_resolve.cpp) -- ASan initialises its
//     OWN symbolizer lazily, the first time it prints a report, and it cannot if
//     we already hold DbgHelp.
//
// Both spellings are needed: MSVC defines __SANITIZE_ADDRESS__ under
// /fsanitize=address, but clang does not, and answers
// __has_feature(address_sanitizer) instead. Testing the first alone would leave
// a clang ASan build on its own allocator, reporting a clean run while ASan was
// blind.
//
// MSVC lacks __has_feature entirely, so give it a 0-returning fallback to keep
// the expression well-formed. Clang provides it as a builtin, which the #ifndef
// leaves untouched.

#ifndef __has_feature
#  define __has_feature(x) 0
#endif

#if defined(__SANITIZE_ADDRESS__) || __has_feature(address_sanitizer)
#  define PHORM_ASAN_BUILD 1
#endif

// Memory we map ourselves (VirtualAlloc / mmap) has shadow ASan never maintains, so its
// owner marks it: addressable when committed, poisoned while it is decommitted or past the
// owner's logical end, and addressable again BEFORE the range goes back to the OS. The next
// owner of those addresses may be code that knows nothing of this rule (the Windows heap, a
// driver's runtime), and ASan checks its writes too: poison left on a released range is
// reported there as use-after-poison. Unpoisoning first, not after, because another thread
// can map the range the moment it is released.
#ifdef PHORM_ASAN_BUILD
#  include <sanitizer/asan_interface.h>
#  define PHORM_ASAN_POISON(addr, size)   __asan_poison_memory_region((addr), (size))
#  define PHORM_ASAN_UNPOISON(addr, size) __asan_unpoison_memory_region((addr), (size))
#else
#  define PHORM_ASAN_POISON(addr, size)   ((void)(addr), (void)(size))
#  define PHORM_ASAN_UNPOISON(addr, size) ((void)(addr), (void)(size))
#endif

// A function whose memory reads ASan must not check: the interpreter's emulation of a
// packed vector load, which reads the bytes a page-safe aligned window reads (see
// loadPacked in interpreter_execution.cpp).
#if defined(PHORM_ASAN_BUILD) && defined(_MSC_VER)
#  define PHORM_NO_SANITIZE_ADDRESS __declspec(no_sanitize_address)
#elif defined(PHORM_ASAN_BUILD)
#  define PHORM_NO_SANITIZE_ADDRESS __attribute__((no_sanitize_address))
#else
#  define PHORM_NO_SANITIZE_ADDRESS
#endif
