#pragma once

#include <vector>

struct Instruction;

// Remove every NOP from a block's instruction list. A NOP is a deleted
// instruction (a rename, a fused-away primitive) with no meaning of its own:
// the JIT emitter skips it, but the interpreter dispatches each one. Run it
// before anything records a position in a block (return points are built at a
// body's first dispatch).
void eraseNops(std::vector<Instruction>& instrs);
