#pragma once

// The VEX twin of a legacy SSE instruction, as the backend rewrites it (YmmFinalize's scalar
// forms, vexHighRegisterOps for a register 16..31) and as a listing shows an instruction that
// will be emitted so.

#include <inphorm/ir_ops.h>

#include <cstdint>

struct Instruction;

// The width of a scalar load, store or GPR <-> xmm move, which its VEX twin carries; 0 for any
// other op.
uint8_t scalarMoveWidth(Op op);

// `in` as its VEX twin (vexTwinOf), rewritten in place with the operands the twin reads; false
// when it has none. The operands and the address are the legacy op's except where the twin's
// shape differs: the zero idiom, the merging ops, the sign masks.
bool toVexTwin(Instruction& in);
