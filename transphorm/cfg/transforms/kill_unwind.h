#pragma once

// A killed actor's unwind edges (actor-kill-unwind; docs/plans/actor_kill_cleanup.md (A)), built by
// drop elaboration (a frame owning something: edges with its drops) and Ssa::ReductionCost (a frame
// owning nothing: its checks' edges to a landing that only returns). Defined in drop_elaboration.cpp.

#include <vector>

class VRegMinter;
struct BasicBlock;
struct CFG;
struct Function;
struct Instruction;

// Whether `fn`, actor code, gets unwind edges: actor-kill-unwind, and its name contains
// actor-kill-unwind-only's text (bisection; empty = every function).
bool killUnwindsIn(const Function& fn);

// The epilogue a return block of the function ends with, from the first instruction tearing the
// frame down to its X86_RET / RETURN. Empty when no block returns (an actor body looping forever).
std::vector<Instruction> killUnwindEpilogue(const CFG& cfg);

// The kill test ending `bb`: `ACTOR_SLOT_LOAD r, PHORM_PREEMPT_FRAMES ; cmp r, 0 ; jne unwind
// (unlikely) ; jmp cont`.
void appendKillTest(BasicBlock& bb, VRegMinter& minter, BasicBlock* unwind, BasicBlock* cont);
