#pragma once

// ============================================================================
// Ssa::ArgSlotForm -- a stack-passed aggregate parameter read and written in slot form,
// and the bytes of it nothing writes
// ============================================================================
//
// A SysV MEMORY-class aggregate parameter reaches the body as a vreg holding the address
// of its incoming slot, which cc_lowering defines only after allocation (an `lea` of the
// StackParam slot). Until then every access through it is `[vIn + d]`, and vIn is a value
// the allocator must keep in a register, or spill, for as long as the body reads the
// parameter. Each such access whose address is the parameter plus a constant becomes the
// slot-form access `[slot + d]`, which FrameFinalize resolves to the frame register, so
// vIn keeps only the uses a slot cannot express (an index, a copy of the address, a call
// argument). gcc and clang address an incoming stack argument off the frame register the
// same way.
//
// Then, on that IR, the bytes of each such parameter nothing writes (InvariantArgSlots):
// a load of them is a remat root, so the spiller recomputes it where it would spill it.
// The writes are MemorySSA's: every Def, by the alias rule MemorySSA itself links with,
// and every call, by its call reach, so this fact is exactly as sound as the memory
// graph the mid-end already trusts.
//
// Runs last before allocation (`remat-invariant-arg-loads`), at -O1 and up.

#include <cstddef>

struct CFG;
class AnalysisManager;
struct InvariantArgSlots;

// Rewrites the accesses and fills `facts` (cleared first; left empty when the flag is off
// or the function has no such parameter). Returns the number of accesses rewritten.
size_t argSlotForm(CFG& cfg, AnalysisManager& am, InvariantArgSlots& facts);

// `arg-remat-trace`: the [ArgRemat] lines, per function, of the rewrite, the fact and the
// allocator's use of it.
bool argRematTraceOn();
