#pragma once

// Whom a body calls: what the call-graph questions asked of a whole linked program (actor
// reachability, may-suspend, which functions actor code shares) need of each function. Asked again
// after every round of generated versions, over every imported body, so a pipelined body's answer
// is kept on its Function and its instructions are read once.

#include <cstdint>
#include <memory>
#include <vector>

struct CallableInfo;
class CallableRegistry;
struct Function;

struct BodyCalls {
    static constexpr uint8_t kPlainDispatch = 1, kActorDispatch = 2;
    std::vector<const CallableInfo*> calls{};       // each CALL's target, once, in the order first called
    std::vector<const CallableInfo*> addressed{};   // each FUNC_ADDR's target, likewise
    uint8_t indirect = 0;   // its CALL_INDIRECTs: without FLAG_ACTOR_DISPATCH, with it, or both
    bool cycle = false;     // hasReachableCycle; asked of a pipelined body only
};

// `f`'s calls: the kept answer when it is pipelined, made on the first request. A body still to be
// pipelined changes (its calls are retargeted), so its answer is made per request and lives only as
// long as the returned pointer: name it before looping over what it holds (a range-for over
// `bodyCalls(...)->calls` reads it after it is freed).
std::shared_ptr<const BodyCalls> bodyCalls(Function& f, const CallableRegistry& callables);

// reductionCostWouldCharge(f), reading no instruction of a pipelined body again.
bool wouldCharge(const Function& f, const BodyCalls& calls);
