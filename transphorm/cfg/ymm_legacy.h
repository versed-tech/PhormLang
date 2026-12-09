#pragma once

#include <cstddef>

struct CFG;
struct Function;
struct Instruction;

// Whether `in` (of `fn`) stays legacy-SSE in a function holding a 32-byte value: an XMM
// op the ymm finalize cannot give a VEX form (it rewrites every register copy and the
// moves with a VEX twin), or an #asm block holding one, so it pays the AVX/SSE transition
// if the upper halves are dirty when it runs.
bool staysLegacyInYmmFunction(const Function& fn, const Instruction& in);

// The first op of `cfg` that stays legacy-SSE, or nullptr. A function with none can run
// 256-bit code anywhere -- a vector loop's exit needs no VZEROUPPER, and an invariant may
// stay in a ymm register across the rest of the function -- leaving only the finalize's
// own VZEROUPPER, before each call and return, as LLVM's X86VZeroUpper places it.
const Instruction* firstStayingLegacyInYmm(const CFG& cfg);

// Before allocation, in a function holding a 32-byte value: a VZEROUPPER before each op
// that stays legacy-SSE where the upper halves may be dirty (the allocator spills a 32-byte
// value live across it, as at a call). Returns how many it placed; ymm-clean-before-legacy.
size_t cleanBeforeLegacyInYmm(CFG& cfg);
