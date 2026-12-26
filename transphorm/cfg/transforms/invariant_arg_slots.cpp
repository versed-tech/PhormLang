#include <transphorm/cfg/transforms/invariant_arg_slots.h>

#include <inphorm/mem_access.h>   // isMemLoad, isVecGather
#include <inphorm/x64_regs.h>     // isVirtualReg

#include <transphorm/ir_access.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>

#include <optional>

bool isInvariantArgLoad(const InvariantArgSlots& facts, const Instruction& d) {
    if (facts.params.empty()) return false;
    // A plain load: it defines its register from the bytes and reads nothing else. A masked
    // load keeps the lanes its mask leaves, and a gather reads through an index vector.
    if (!isMemLoad(d.op) || isVecGather(d.op) || d.mask != NO_REG) return false;
    const VReg def = InstrAccess::getDef(d);
    if (def == NO_REG || !x64::isVirtualReg(def)) return false;
    const std::optional<SlotAddr> s = slotAddress(d);
    if (!s) return false;
    for (const InvariantArgSlots::Param& p : facts.params) {
        if (p.slot != s->slot) continue;
        if (p.anyByte) return false;
        for (const InvariantArgSlots::Written& w : p.written)
            if (bytesOverlap(s->offset, d.size, w.lo, w.hi - w.lo)) return false;
        return true;
    }
    return false;
}
