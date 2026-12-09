#pragma once

// The interpreter's pun checker (`check-pun`): a shadow
// recording, per heap byte, the class of the last TAGGED store to it (FLAG_TBAA_INT /
// FLAG_TBAA_FP), and a thrown report when a tagged load reads a byte last stored as the
// other class -- exactly the punning `strict-aliasing` assumes never happens. LLVM's
// TypeSanitizer, reduced to the two classes. Debug only; process-wide, locked.

#include <cstddef>
#include <cstdint>

struct Instruction;

// The bytes [addr, addr+bytes) are fresh: an allocation returned them, so whatever they
// held before has no type now.
void punCheckClear(uintptr_t addr, size_t bytes);

// A tagged access of `bytes` at `addr`: a store records its class, a load is checked
// against what the bytes were last stored as. `fn` names the function, for the report.
void punCheckAccess(const Instruction& in, uintptr_t addr, size_t bytes, bool isFp,
                    bool isStore, const char* fn);
