#pragma once

#include <cstdint>

struct Instruction;
class TypeRegistry;

// Bit i set: callArgs[i] of a call not yet lowered points at an object that travels by
// value in the outgoing area (classifyCallArgs's `stackSlots > 0`). IRGen::stageMemoryArgs
// has copied its bytes there and lowerCall drops the pointer, so the callee never receives
// it: it is neither an escape of what it points to nor a read of it. Zero on Win64, and
// for a call whose positions cannot be matched to the classification (lowered, its
// overflow arguments pre-trimmed, or with a closure's hidden env pointer). Defined in
// cc_lowering.cpp, beside classifyCallArgs, whose answer it is.
uint64_t stackStagedArgMask(const Instruction& call, TypeRegistry& types);
