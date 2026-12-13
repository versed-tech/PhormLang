// "Am I on an actor", and what code outside the scheduler does about it: the current actor's
// state, the reduction charge for bulk memory traffic, and the profile module's per-actor slot.
// Apart from actor_runtime.cpp so that asking links no scheduler:
// a panic hook or a memcpy that is never on an actor must not bring the workers, the I/O backend
// and the context switch into an image that spawns none.

#include <platphorm/actor_runtime.h>
#include <platphorm/flag_registry.h>  // kActorChargeCached
#include <platphorm/noinline.h>
#include <platphorm/runtime_flags.h>   // kReductionBytesPerUnit, kActorReductionBudget
#include <platphorm/runtime_helpers.h> // phorm_actor_profile_get / _set
#include <platphorm/tls_runtime.h>     // the preemption slots

#include <cstddef>
#include <cstdint>
#include <iterator>   // std::size

thread_local ActorState* g_currentActorState = nullptr;

PHORM_NOINLINE ActorState* currentActorStateNow() { return g_currentActorState; }

// User-side profile module hooks (scripts/modules/profile.phorm). The
// runtime owns a per-actor `void* profileProducer` scratch slot
// on ActorState (see actor_runtime.h) and swaps it implicitly via
// g_currentActorState on context switch. Phorm reads/writes the
// slot through these two extern "C" functions; the runtime never
// dereferences the pointer. Returns / accepts nullptr when called
// outside an actor context (pre-actor main thread, non-actor
// code) -- the profile module falls back to a process-global
// producer in that case.
extern "C" void* phorm_actor_profile_get() {
    auto* st = g_currentActorState;
    return st ? st->profileProducer : nullptr;
}

extern "C" void phorm_actor_profile_set(void* p) {
    auto* st = g_currentActorState;
    if (st) { st->profileProducer = p; }
}

// Runtime reduction bump for work whose cost is an ARGUMENT, not a property of
// the code. A 256KB memcpy and a 16-byte one are the same instruction to every
// static model, so no loop-body cost can tell them apart -- the size is only
// known here. This is BEAM's BUMP_REDS / enif_consume_timeslice, and it is the
// one mechanism that reaches the bulk-primitive case at all.
//
// Deliberately does NOT yield. We are inside a primitive with the caller's
// invariants in flight, so switching stacks here would be reentrant into
// arbitrary runtime code. Driving the counter negative is enough: the next
// __check_preempt at a loop head sees `<= 0` and preempts there, which is a
// point the compiler already proved safe. That is exactly BEAM's split between
// bumping and yielding.
//
// Free outside an actor -- one null test on the hot path of every memcpy.
// Bulk-byte entry point. The actor test comes FIRST and everything expensive
// sits behind it, because this is on the path of every phorm_memcpy in the
// process -- including the compiler's own and every explicit memcpy() in
// non-actor Phorm code. Outside an actor the whole thing is one load and a
// predicted branch.
//
// In particular the flag read is NOT cheap (Flag::asInt checks the registry
// singleton and does a variant holds_alternative every call), and neither is
// the division; both would otherwise be charged to code that can never be
// preempted. The static caches the flag after the first in-actor call, by
// which point FlagRegistry::init() has certainly run -- reading it at static
// init time would throw READ-BEFORE-INIT.
extern "C" void phorm_actor_bump_bytes(size_t n) {
    if (!g_currentActorState) return;
    static const int perUnit = kReductionBytesPerUnit.asInt();
    if (perUnit <= 0 || n < static_cast<size_t>(perUnit)) return;
    phorm_actor_bump_reductions(static_cast<int64_t>(n / static_cast<size_t>(perUnit)));
}

// A/B switch for step M2 (docs/plans/actor_io_linux.md): charge through the run's slot pointer.
Flag kActorChargeCached{"actor-charge-cached", FlagTier::Debug, CacheImpact::RuntimeOnly, true,
    "charge a running actor's reductions through its run's budget-slot pointer, not a slot lookup per charge"};

// Subtract `units` (> 0) from `state`'s running budget. Saturated rather than wrapped: a single
// huge copy could otherwise underflow the counter and hand the actor an effectively unbounded
// budget -- the precise opposite of what charging it is for. A running actor's budget is in its
// worker's slot (tls_runtime.h), not in `state`: through the pointer its run set, or the slot of
// the thread charging.
static inline void chargeRunning(ActorState* state, int64_t units) {
    static const bool cached = kActorChargeCached.asBool();
    if (units > static_cast<int64_t>(actorReductionBudget()))
        units = static_cast<int64_t>(actorReductionBudget());
    int64_t* slot = cached && state->runBudget ? state->runBudget : phorm_preempt_slot_addr(PHORM_PREEMPT_BUDGET);
    *slot -= units;
}

extern "C" void phorm_actor_bump_reductions(int64_t units) {
    ActorState* state = g_currentActorState;
    if (!state || units <= 0) return;
    chargeRunning(state, units);
}

int actorReductionBudget() {
    static const int budget = kActorReductionBudget.asInt();
    return budget;
}

void actorChargeIoNow(ActorState* state, size_t bytes) {
    static const int perUnit = kReductionBytesPerUnit.asInt();
    static const int64_t perCall = actorReductionBudget() / 100;
    int64_t units = perCall;
    if (perUnit > 0) units += static_cast<int64_t>(bytes / static_cast<size_t>(perUnit));
    if (units > 0) chargeRunning(state, units);
}

bool actorKillUnwinds() {
    static const bool unwinds = kActorKillUnwind.asBool();
    return unwinds;
}

bool actorKilledNow(ActorState* state) {
    if (!state->killRequested.load(std::memory_order_acquire)) return false;
    phorm_preempt_slot_write(PHORM_PREEMPT_FRAMES, 1);
    return true;
}

static const RuntimeSymbol kActorStateSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_actor_profile_get),
    PHORM_RUNTIME_SYMBOL(phorm_actor_profile_set),
};
static RuntimeSymbolList s_actorStateSymbols(kActorStateSymbols, std::size(kActorStateSymbols));
