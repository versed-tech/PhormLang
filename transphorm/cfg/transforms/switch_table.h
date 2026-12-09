#pragma once

// ============================================================================
// Switch of constants -- a dense switch whose arms only pick a constant.
// ============================================================================
//
//     switch (op) { case 0: v = 11; case 1: v = 23; ... case 7: v = 89; default: v = 3; }
//
// As a compare chain this is a branch per case, and on opcodes that vary it mispredicts
// about once an element: switch_const ran 22.5x behind clang, whose code is a table load.
// When the cases are dense and each arm does nothing but name the constant the merge's phi
// takes from it, the constants are a table indexed by `op - lowest case`, and a small one
// needs no memory at all: `bits` each, packed into one 64-bit immediate,
//
//     v = lowest value + ((K >> ((op - lowest case) * bits)) & mask)
//
// The arms either JOIN (`case k: v = c;`: each loads its constant and jumps to one merge,
// whose one phi takes it) or are TAILS (`case k: return c;`: each runs the same register-only
// code to the function's end on its constant, and the lookup block runs that code once),
//
// behind one range check that sends everything else to the default (LLVM's
// SwitchLookupTable, the bitmap kind; gcc's switch conversion builds an array in rodata,
// which a per-function pass here has no way to add to). The range check goes when the
// scrutinee is `x & m` with every value of it a case.
//
// Declined: fewer than four cases; a case range times the bits a value needs over 64; an
// arm that does more than load constants, has another predecessor, or goes elsewhere; a
// merge phi fed anything but a constant; a hole in the cases with no constant default to
// fill it. A 1- or 2-byte scrutinee (a char, an enum's tag) is indexed zero-extended, and
// only with every case in its non-negative half, where signed and unsigned agree.
//
// Off-switch: `switch-const-table=0`.

struct CFG;
struct CFGBlock;
class VRegMinter;

// Replace the SWITCH_BR ending `S` with the lookup. True when it did; the CFG's edges are
// rebuilt and the arms it emptied are cleared. Strict-SSA input.
bool lowerSwitchOfConstants(CFG& cfg, CFGBlock* S, VRegMinter& minter);
