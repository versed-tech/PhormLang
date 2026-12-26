#pragma once

// ============================================================================
// Large local arrays on cache lines.
// ============================================================================
//
// The frame is 16-byte aligned (the ABI's call rule), so where a local array falls against a
// cache line depends on the call depth. IRGen gives each local that wants a line
// (startsOnCacheLine) a frame offset that is a multiple of 64 and kLineSlack spare bytes below
// it (allocStack). This pass then moves those locals down onto a line: with
//
//     base = address of one of them, rounded down to 64
//
// every other lies at a constant distance from `base`, because their offsets differ by
// multiples of 64, and the move is at most kLineSlack bytes, into the spare ones. Each slot
// address of such a local becomes an address off `base`; the frame's own layout, its pushes,
// parameters and unwind description are untouched, which realigning RSP would not leave.
//
// Last before the register allocator: alias analysis, SRA and dead-store elimination know a local
// by its slot, which this removes. Only where it can pay, since `base` takes a register: a local
// accessed 32 bytes at a time, or whose address is taken in a function with such an access or a
// call (the callee may be the vector loop).

#include <cstddef>

struct CFG;

// The most bytes a local can move down to reach a line: a frame is 8-byte aligned at least (16
// wherever it makes a call).
constexpr int kLineSlack = 56;

// Returns the number of locals moved. Off-switch: `align-locals=0`.
size_t alignLocals(CFG& cfg);
