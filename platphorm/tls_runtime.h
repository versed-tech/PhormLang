#pragma once

// ============================================================================
// Thread-local storage runtime — the per-thread Phorm TLS block
// ============================================================================
//
// One reserved per-thread slot (the "TCB slot")
// holds a pointer to this thread's Phorm TLS block; a `threadlocal` global is
// (block pointer + tlsBase[owning module] + module-local offset).
//
// The slot is reached WITHOUT a function call, because JIT-emitted code reads
// it inline with a segment-override load. `phorm_tls_slot_disp()` hands the JIT the
// displacement to bake.
//
//   Win64 : gs:[0x1480 + 8*idx], idx from a one-time TlsAlloc. The TEB slot
//           needs no loader participation, which initial-exec would -- and the
//           PE loader does not process a TLS directory for JIT-emitted code.
//   SysV  : fs:[offset], offset measured once against the thread pointer for
//           an ordinary initial-exec/local-exec thread_local in the executable.
//
// BOTH platforms verify the displacement empirically at startup rather than
// trusting a constant: write a magic through the platform API, read it back
// through the segment-relative form, and throw on mismatch. The Win64 TEB
// offset is stable but undocumented, and the SysV offset is link-time; a
// startup self-check is the same discipline the encoder applies to its bytes.
//
// The block is calloc'd, so zero-initialized threadlocals need no per-thread
// init pass; the rest have guarded lazy constructors and a destructor table.

#include <platphorm/noinline.h>

#include <cstddef>
#include <cstdint>

extern "C" {

// Reserve the TCB slot and give the MAIN thread its block. Idempotent; safe to
// call before any block size is known (pass 0 and re-arm later via
// phorm_tls_set_block_size). Throws std::runtime_error if the platform hands
// back a slot this design cannot address (Win64 idx >= 64 lives in the
// expansion array behind a pointer -- a different addressing shape that would
// silently need the base-register form) or if the self-check disagrees.
void phorm_tls_init_process(size_t blockSize);

// Publish the program's total TLS block size (sum of every module's TLS
// segment). Called once the compile knows it; re-arms the main thread's block
// if it was created smaller. A program with no threadlocals never grows past 0
// and pays a null block, which no TLS_ADDR can reach because none is emitted.
void phorm_tls_set_block_size(size_t blockSize);

// Give the CALLING thread a block / release it. Every thread that runs Phorm
// calls these at entry and exit: actor workers and spawn_thread. The compile
// pool does not (it runs C++ backend jobs only) and the crash watchdog does not
// (detached, never joined, never runs Phorm).
void phorm_tls_thread_enter();
void phorm_tls_thread_exit();

// Register one module's `__tls_dtor` and the base of that module's slice of
// the per-thread block. Called once per module at program setup, in the same
// leaves-first order the block was laid out; thread exit walks the list in
// REVERSE, matching every other RAII teardown in the language.
//
// A synthesized PHORM function rather than a C++ walk over a slot table,
// because TLS destructors ARE Phorm code and need a live execution context to
// run on -- which is also why the walk happens on the thread itself, BEFORE
// the fiber machinery it runs on is torn down. That ordering is forced, not
// chosen.
void phorm_tls_register_dtor(unsigned int funcId, size_t base);

// Forget the previous program's registrations: called at the start of each real
// run, before it registers its own. One process can run several programs, and a
// funcId names a function only in the dispatch table of the program that
// registered it -- a stale one has no entry in the next program's table.
void phorm_tls_clear_dtors();

// This thread's block. The interpreter's TLS_ADDR handler reads it; JIT code
// does not call this, it reads the slot inline.
void* phorm_tls_block();

// Frees `block`, a thread's per-thread block, WITHOUT running its threadlocal destructors: a
// shared library's after its shutdown, when no Phorm code may run (image_library.cpp). Clears
// this thread's slot when the block is this thread's.
void phorm_tls_release_block(void* block);

// The segment-relative displacement the JIT bakes: gs:[disp] on Win64,
// fs:[disp] on SysV. Valid only after phorm_tls_init_process, and only where
// phorm_tls_slot_offset_is_constant.
int32_t phorm_tls_slot_disp();

// The PREEMPTION slots: two more TCB slots beside the
// block pointer's, reserved and self-checked the same way, holding VALUES rather than a
// pointer -- the running actor's remaining reduction budget and the lowest stack address it may
// reach before its overflow is reported. JIT code reads and writes them in place
// (`sub qword gs:[budget], cost`), so a check needs no register; the scheduler loads them at
// every switch-in and stores the budget back at every switch-out. A thread running no actor
// holds a large budget and a zero limit; one that never set them reads zero, and the first
// check it runs re-arms the budget from the slow path.
// The accessors are declared below the extern "C" block: C++ calls them (the runtime, the
// interpreter), and they throw on a broken invariant, which C linkage forbids.

// Called by a shared library at init: its slots are its own thread-locals (phorm_tls_block_slot,
// phorm_preempt_slots), reached through the library's TLS entries, so phorm_tls_slot_disp has no
// one answer there.
void phorm_tls_slot_offset_varies();
// False after phorm_tls_slot_offset_varies: no code may then bake the slot's displacement.
bool phorm_tls_slot_offset_is_constant();

// The same displacement as a variable, for code linked before the process ran: an AOT
// image's TLS_ADDR loads it (OpndTlsDisp) and reads gs:[that] rather than baking a disp32.
// Set when the slot is reserved, which the image's startup does before any of its code runs.
extern int64_t phorm_tls_slot_disp_value;

// PHORM_PREEMPT_FRAMES: nonzero while the running actor is killed and unwinding (actor-kill-unwind):
// what its compiled unwind edges test.
enum PhormPreemptSlot : int {
    PHORM_PREEMPT_BUDGET = 0, PHORM_PREEMPT_STACK_LIMIT = 1, PHORM_PREEMPT_FRAMES = 2, PHORM_PREEMPT_SLOTS = 3
};

// The preemption slots' displacements as variables (indexed by PhormPreemptSlot), for the same
// reason: an AOT image's inline preemption check (PREEMPT_CHECK) reads them. Set when the slots
// are reserved (phorm_preempt_slots_reserve), which the image's startup does first.
extern int64_t phorm_preempt_slot_disp_value[PHORM_PREEMPT_SLOTS];

// Total block size, for the interpreter's bounds check.
size_t phorm_tls_block_size();

}  // extern "C"

// The displacement JIT code bakes for one preemption slot; reserves the slots on first use.
int32_t phorm_preempt_slot_disp(int slot);
// This thread's value of a preemption slot. Reserving the slots is the first caller's job:
// phorm_preempt_slots_reserve, which the actor runtime's start and phorm_preempt_slot_disp call.
// Never inlined: callers use them after a fiber switch, when the code may run on another thread
// than before it (noinline.h).
PHORM_NOINLINE int64_t phorm_preempt_slot_read(int slot);
PHORM_NOINLINE void phorm_preempt_slot_write(int slot, int64_t value);
// This thread's slot itself, for a caller that reads and writes it several times while staying
// on this thread (the worker's frame around a run, a charge with no switch inside): one call
// rather than one per access. The address belongs to the calling thread; never keep it across
// a fiber switch.
PHORM_NOINLINE int64_t* phorm_preempt_slot_addr(int slot);
void phorm_preempt_slots_reserve();
// The block slot and the preemption slots reserved now, together: by a process's first Runtime,
// before it compiles or binds anything. On Win64 each must be among the first 64 TLS indices
// (gs:[disp32] reaches no further), and the libraries a program's externs load when they are
// bound can take the rest: under Nsight Compute, CUDA and cuBLASLt left index 75 to slots reserved
// at the actor runtime's start (2026-12-10). Idempotent; in a shared library, whose slots are its
// own thread-locals, it reserves nothing.
void phorm_tls_reserve_slots();
