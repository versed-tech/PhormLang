#pragma once

// ============================================================================
// JIT emit context
// ============================================================================
//
// `JitEmitContext` carries the external data (dispatch table, global/rodata
// bases, direct-call eligibility, listing-capture flag) the JIT self-emitter
// (jit_emitter_self.*) needs to lower a post-pipeline IR Function to native
// bytes.

#include <transphorm/ISymbol.h>   // base[module] key type + hash

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <unordered_map>
#include <utility>

// Forward declarations
struct JitFunctionTable;
class CallableRegistry;

// Context passed to the emitter with all external data needed for code generation.
class BumpArena;   // transphorm/bump_arena.h ; pointer field only below

struct JitEmitContext {
    const JitFunctionTable* funcTable = nullptr;
    void* globalBase = nullptr;
    void* rodataBase = nullptr;
    // base[globalModule] resolution for a MODULE-LOCAL GLOBAL_ADDR disp.
    // A dep's block base lives in the per-store accumulator (depBlockBase, keyed by dep qualifier); the
    // program's OWN block sits after all dep blocks at ownGlobalBase (= accumulator total size). So the
    // sentinel resolver bakes `globalBase + (depBlockBase[gmod] if a dep, else ownGlobalBase) + disp`.
    // depBlockBase is non-owning (points at the accumulator's map); null/absent key falls to ownGlobalBase.
    const std::unordered_map<ISymbol, size_t>* depBlockBase = nullptr;
    size_t ownGlobalBase = 0;

    // The same pair for the per-thread TLS block.
    // Non-owning, same lookup rule: a dep's TLS segment base by qualifier,
    // else this program's own segment base. Unlike the globals pair there is no
    // buffer address to add -- the base address is read from the TCB slot at
    // run time, so only the offset within the block is baked.
    const std::unordered_map<ISymbol, size_t>* tlsBlockBase = nullptr;
    size_t ownTlsBase = 0;
    uintptr_t tableBase = 0;             // Dispatch table base (entries vector data pointer)
    uintptr_t actorIdsBase = 0;          // funcId -> charging funcId map (FLAG_ACTOR_DISPATCH)
    // The extents of the three bases above: what PHORM_VERIFY reads to catch an 8-byte
    // immediate that is an address inside one of them but carries no fixup (fixup.h).
    size_t globalBytes = 0;
    size_t rodataBytes = 0;
    size_t tableSlots = 0;
    CallableRegistry* callables = nullptr; // For destructor lookup (contains TypeRegistry ref)
    bool trace = false;                   // Emit trace output calls (for instruction tracing)
    // Code for an AOT image (aot_image.cpp), linked before the process runs: nothing only
    // the running process knows (the TLS slot's displacement) may be baked into it.
    bool imageCode = false;
    // Code for a static library, which implies imageCode: compiled
    // before the program that numbers its functions, so a funcId is a link-time constant the
    // final image defines. On ELF that constant is reached by a GOT load the linker relaxes.
    bool libraryCode = false;
    // Code for a shared library, which implies imageCode: its TCB slot is the library's own
    // thread-local -- on SysV possibly in dynamic TLS at a per-thread offset, on Win64 because a
    // host may have no TlsAlloc slot below 64 left -- so a threadlocal access asks the library's
    // TLS block entry (OpndTlsBlockFn) instead of reading seg:[disp].
    bool tlsThroughEntry = false;

    // When true, the self-emitter ALSO renders each emitted instruction as text
    // into JitSelfEmitResult::listing -- a byte-faithful assembly listing of the
    // FINAL stream (post emit_prepare normalization, post fall-through elision).
    // A code dump (`dump-code`) sets this; the normal compile path leaves it
    // false (zero text work).
    bool captureListing = false;

    // Direct-call eligibility. When non-null, a CALL whose target funcId
    // is in this set is an in-module Phorm function that receives a final
    // JIT setEntry in THIS compileAll (Pass 2) -- so lower_call_direct emits
    // a 5-byte `E8 rel32` direct call instead of the 16-byte indirect
    // dispatch. Null disables direct calls entirely (every call stays indirect): set
    // only on real-address compiles whose bytes are NOT shared across
    // interpreter instances (i.e. not a template-cached imported function),
    // and cleared when PHORM_NO_DIRECT_CALL forces the all-indirect path.
    // Keyed by funcId (the dispatch-table index), unambiguous across
    // modules. Non-owning ; the set lives on JitCompiler for the compileAll.
    // An AOT object (aot_image.cpp) sets it to every callee the linker resolves: the
    // object's own functions and the intrinsics' natives.
    const std::unordered_set<uint32_t>* jitDirectCallFuncIds = nullptr;

    // Per-function emit-scratch arena. The self-
    // emitter's lookup/scratch containers (reachability set, block index, label
    // + FP-const maps) allocate from here instead of the global allocator, so
    // parallel emit (Loop B) doesn't contend on the heap. Null -> global fallback.
    BumpArena* emitArena = nullptr;
};
