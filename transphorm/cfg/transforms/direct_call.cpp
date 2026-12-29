#include <transphorm/cfg/transforms/direct_call.h>

#include <transphorm/callable_registry.h>   // CallableInfo, linkedFunction, qualifiedCallName
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/memory_location.h>     // ownedRegisterResultType
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/loop_invariance.h>   // DefInstrMap, defThroughCopies

size_t directKnownCalls(CFG& cfg, TypeRegistry& types) {
    // Built at the first indirect call: most functions have none.
    DefInstrMap defIns;
    bool haveDefs = false;
    size_t rewritten = 0;
    for (auto& bptr : cfg.blocks) {
        if (!bptr->irBlock) continue;
        for (Instruction& in : bptr->irBlock->instructions) {
            if (in.op != OpRegistry::CALL_INDIRECT) continue;
            if (!haveDefs) {
                defIns = buildDefInstrMap(cfg);
                haveDefs = true;
            }
            const Instruction* def = defThroughCopies(in.rs1, defIns, false);
            if (!def || def->op != OpRegistry::FUNC_ADDR || !def->callTarget()) continue;
            const CallableInfo* target = def->callTarget();
            if (in.hasFlag(FLAG_ACTOR_DISPATCH) && target->actorCharging) target = target->actorCharging;
            if (!linkedFunction(target)) continue;
            if (ownedRegisterResultType(in, types)) continue;
            in.op = OpRegistry::CALL;
            in.setFuncName(qualifiedCallName(target));
            in.setCallTarget(target);
            in.rs1 = NO_REG;
            in.clearFlag(FLAG_ACTOR_DISPATCH);
            ++rewritten;
        }
    }
    return rewritten;
}
