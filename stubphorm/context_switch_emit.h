#pragma once

// ============================================================================
// stubphorm/context_switch_emit.h -- the source of the context-switch bytes
// ============================================================================
//
// Emits the phorm_context_switch stub into `mb`. Emits only: it allocates no
// executable memory, installs no pointer, and does not finalize the buffer.
//
// The ABI is an argument rather than the host's x64::PARAM_REG, so that ONE
// host can emit both ABIs' blobs: it picks the registers the two
// SwitchContext pointers arrive in (RCX/RDX on Win64, RDI/RSI on Sys-V) and
// the callee-saved set the switch preserves.
//
// This translation unit is deliberately NOT part of platphorm.lib. Keeping it
// out is what leaves the runtime with no reference to emit_synth / MachBuffer,
// so a link that only switches fibers pulls in neither inphorm nor cophorm --
// including a debug link, where /OPT:REF is not there to drop an unreferenced
// emitter.

#include <inphorm/mach_buffer.h>

#include <cstdint>
#include <vector>

// The two ABIs the stub is frozen for. They differ in the pair of argument
// registers the context pointers arrive in and in the callee-saved set the
// switch preserves (Win64 adds RDI, RSI and XMM6-15).
enum class StubAbi { Win64, SysV };

void emitContextSwitchStub(StubAbi abi, MachBuffer& mb);

// Emit and finalize one ABI's blob -- the bytes the generator commits and the
// drift test compares against. Both callers come through here so the ABI ->
// register-pair mapping is stated once.
std::vector<uint8_t> contextSwitchBlob(StubAbi abi);

// The REGISTER-PRESERVING THUNK, the second frozen stub: calls the function whose address is in RAX with R10 and R11 as its two integer
// arguments, and returns with every other GPR and the whole vector file as it was: sixteen YMMs
// at x86-64-v3 (`level` 3), thirty-two ZMMs at v4 (the mask registers join it with their first
// user). An inline
// preemption check's cold path reaches the C runtime through it without the allocator
// ever seeing a call. The CALLER saves RAX, R10, R11 and the register it calls the thunk
// through (it loads them to get here); the thunk saves the rest, aligns its own frame and
// supplies its own shadow space, so it is callable from a frameless leaf at any stack
// alignment. `argReg` / `arg2Reg` are the host ABI's first two integer parameter registers
// (RCX / RDX on Win64, RDI / RSI on Sys-V).
void emitPreserveThunk(int argReg, int arg2Reg, int level, MachBuffer& mb);
std::vector<uint8_t> preserveThunkBlob(StubAbi abi, int level);
