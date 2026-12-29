#include <transphorm/body_calls.h>

#include <transphorm/callable_registry.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <stdexcept>
#include <string>
#include <unordered_set>

// `complete`: every address taken resolved. One that did not may later, so it is not kept.
static BodyCalls readBodyCalls(const Function& f, const CallableRegistry& callables, bool& complete) {
    BodyCalls out;
    complete = true;
    std::unordered_set<const CallableInfo*> called, taken;
    for (const auto& blk : f.blocks) {
        if (!blk) continue;
        for (const Instruction& in : blk->instructions) {
            if (in.op == OpRegistry::CALL) {
                if (in.callTarget() && called.insert(in.callTarget()).second) out.calls.push_back(in.callTarget());
                else if (!in.callTarget()) complete = false;
            } else if (in.op == OpRegistry::FUNC_ADDR) {
                const CallableInfo* target = callTargetOf(in, callables);
                if (!target) complete = false;
                else if (taken.insert(target).second) out.addressed.push_back(target);
            } else if (in.op == OpRegistry::CALL_INDIRECT) {
                out.indirect |= in.hasFlag(FLAG_ACTOR_DISPATCH) ? BodyCalls::kActorDispatch : BodyCalls::kPlainDispatch;
            }
        }
    }
    if (f.isPipelined()) out.cycle = hasReachableCycle(f);
    return out;
}

std::shared_ptr<const BodyCalls> bodyCalls(Function& f, const CallableRegistry& callables) {
    static const bool verify = kVerify.asBool();
    bool complete = false;
    if (!f.isPipelined()) return std::make_shared<const BodyCalls>(readBodyCalls(f, callables, complete));
    std::shared_ptr<const BodyCalls> kept = f.keptCalls.load();
    if (!kept) {
        kept = std::make_shared<const BodyCalls>(readBodyCalls(f, callables, complete));
        if (complete) f.keptCalls.store(kept);
        return kept;
    }
    if (verify) {
        const BodyCalls now = readBodyCalls(f, callables, complete);
        if (now.calls != kept->calls || now.addressed != kept->addressed || now.indirect != kept->indirect ||
            now.cycle != kept->cycle)
            throw std::logic_error(std::string("bodyCalls: '") + f.name.c_str() +
                                   "' changed after it was pipelined: its kept calls no longer describe it");
    }
    return kept;
}

bool wouldCharge(const Function& f, const BodyCalls& calls) {
    if (!f.isPipelined()) return reductionCostWouldCharge(f);
    return chargesEntryInPlace(f) || (chargesLoopHeadsInPlace(f) && calls.cycle);
}
