#pragma once

// Walking a stack through unwind data that may be bad, on Windows, where a read can fault by
// design: a crash report or a stack capture unwinds frames whose data it cannot trust, and a
// fault there says which frame's data is the bad one.
//
// MSVC's __try would catch the fault, but no MinGW compiler has it: gcc refuses the syntax, and
// clang targeting MinGW compiles the block with no handler at all. So one mechanism serves every
// compiler: a vectored exception handler that resumes the faulting thread at a recovery point
// taken before the read.

#ifdef _WIN32

struct _CONTEXT;
struct _EXCEPTION_POINTERS;

// Unwind `context` by one frame: through `runtimeFunction`, the RUNTIME_FUNCTION that
// RtlLookupFunctionEntry found for its RIP at `imageBase`, or as a leaf (the return address at
// [RSP]) when that is null. False when a read faulted, leaving `context` as it was.
bool unwindFrameCatchingFault(_CONTEXT* context, const void* runtimeFunction,
                              unsigned long long imageBase);

// For the process's own vectored handlers, asked first: when the fault is a bad read inside
// unwindFrameCatchingFault on this thread, resume it at its recovery point and answer true.
bool resumeCaughtFault(_EXCEPTION_POINTERS* info);

#endif
