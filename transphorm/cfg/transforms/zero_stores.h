#pragma once

#include <transphorm/ir_instruction.h>   // InstrVec, VReg

#include <cstddef>
#include <cstdint>

// The scalar tier of a zero fill: `tmp` (a GPR) zeroed once, then stores of 8, 4, 2 and 1
// bytes, largest first, covering [dst + disp, dst + disp + n). MEM_ZERO's own lowering
// emits it at disp 0; dead-store elimination emits it for the live bytes of a fill that
// later stores have partly overwritten, at the offset where those bytes begin.
void appendScalarZeroStores(InstrVec& out, VReg dst, int32_t disp, size_t n, VReg tmp);
