#pragma once

// ============================================================================
// Compiler attributes shared across the compiler.
// ============================================================================
//
// PHORM_NOINLINE -- keep a function OUT of its caller's frame.
//
// This is a stack-depth tool, not a code-size one. MSVC allocates the UNION of
// every inlined callee's locals in the enclosing frame, so a recursive function
// that inlines N helpers pays all N frames at every level of the recursion even
// though only one is live at a time. Two recursions in this compiler have blown
// the 1 MB stack that way on ordinary source -- `TypeChecker::checkExpr` (a
// 3,080-line switch, 13,872-byte frame) and `ScalarEvolution::build` (2,608
// bytes, almost all of it inlined Scev/intern temporaries).
//
// Keep the marked functions noinline: letting one be inlined back silently
// restores its share of the union and walks the depth limit down again, with no
// diagnostic -- the failure mode is a stack overflow, which this compiler's
// crash reporter cannot report (it has no stack left to run in).
//
// MSVC spells it __declspec(noinline), GCC/Clang __attribute__((noinline));
// the compiler builds on both (the Linux build goes through CMake, see
// tools/build_linux.sh), so it cannot be MSVC-only.

#ifdef _MSC_VER
#define PHORM_NOINLINE __declspec(noinline)
#else
#define PHORM_NOINLINE __attribute__((noinline))
#endif
