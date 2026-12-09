#pragma once

// ============================================================================
// JIT Self-Emitter -- IR to native machine bytes
// ============================================================================
//
// The production JIT emit path. Walks a post-pipeline Function and emits
// native x86-64 bytes via inphorm's encoder dispatcher (`inphorm/
// encode_row.cpp`) into a MachBuffer. No FASM dependency.
//
// `JitSelfEmitter::emit` is the sole emit path `jit_compiler.cpp`
// invokes ; isEligible() consults `canEmit` as the single eligibility
// authority, and `placeEmitted` `std::abort()`s on a canEmit/emit
// disagreement (no silent fallback).

#include <inphorm/ir_ops.h>
#include <inphorm/mach_buffer.h>

#include <transphorm/fixup.h>
#include <transphorm/ir_instruction.h>

#include <string>
#include <vector>
#include <cstdint>

struct Function;
struct JitFunctionTable;
class  CallableRegistry;
struct JitEmitContext;     // declared in jit_emitter.h

// emit_synth / emit_instr are declared in `inphorm/encode_dispatch.h`
// now that they live alongside the encoder dispatcher. jit_compiler.cpp
// includes that header directly ; nothing in this header forwards them.

// Result from the self-emitter : the bytes and any code-cache-time
// relocations (intrinsic addrs, trampolines).
struct JitSelfEmitResult {
    MachBuffer            bytes;
    bool                  ok = false;       // false on any UNSUPPORTED Op
    std::string           bailReason;       // for diagnostics when !ok

    // FINAL assembly listing (filled only when JitEmitContext::captureListing).
    // The symmetric text output to `bytes`: same emit() traversal, one renders
    // the byte encoding, the other the mnemonic. Block labels + symbolic jump
    // targets included. Empty on the normal compile path.
    std::string           listing;

    // Where each listing line starts, paired with the byte offset of the code it renders:
    // what lets a rewrite made after emit (compileAll's Pass 4) be carried into the text.
    struct ListingMark { size_t textPos; uint32_t byteOffset; bool label; };
    std::vector<ListingMark> listingMarks;

    // Every field whose value is where something landed (fixup.h), always recorded. The
    // bytes hold zero there; the JIT resolves each at placement (applyJitFixups), and binds a
    // RelocCallee -- a direct `call` / `jmp rel32` -- in Pass 4 once every callee is placed.
    // A call-site OpndTableEntry is also Pass 4's candidate for the indirect->direct rewrite.
    std::vector<Fixup> fixups;
};

class JitSelfEmitter {
public:
    // Emit native bytes for `func` into a MachBuffer. Returns ok=false
    // if any Op isn't self-emittable. With JIT eligibility derived from
    // canEmit() (below) and no FASM fallback, ok=false is an invariant
    // violation, not an expected path.
    static JitSelfEmitResult emit(const Function& func,
                                  const JitEmitContext& ctx);

    // True iff the self-emitter can produce bytes for `op`. This is the
    // single authority the JIT-eligibility check consults in self-emit
    // mode -- derived from inphorm's SelfEmitKind plus this emitter's
    // runtime-op registry, NOT a hand-maintained parallel list, which can
    // drift and judge emittable ops ineligible. An op is emittable when it
    // is a consumer-registered runtime op (CALL / FUNC_ADDR / DROP / ...) or its static
    // SelfEmitKind is a real encode kind (or SKIP, a no-codegen pseudo-op).
    // BAIL (pending self-emit) and unregistered INVARIANT_VIOLATION
    // (must-not-appear super-instructions) are NOT emittable.
    static bool canEmit(Op op);
};
