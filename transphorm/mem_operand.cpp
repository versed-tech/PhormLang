#include <transphorm/mem_operand.h>

#include <transphorm/ir_access.h>          // InstrAccess::isNoDef
#include <transphorm/ir_instruction.h>     // FLAG_TBAA_*
#include <transphorm/op_registry.h>        // OpRegistry::GLOBAL_ADDR / MEM_COPY ..., renderInstr

#include <stdexcept>
#include <string>

[[noreturn]] static void throwMemOperand(const char* fn, const Instruction& in,
                                         const char* why) {
    throw std::runtime_error(std::string(fn) + ": " + why + ": " + renderInstr(in));
}

VReg memBaseReg(const Instruction& in)            { return memBaseReg(in.core()); }
VReg memIndexReg(const Instruction& in)           { return memIndexReg(in.core()); }
void setMemBaseReg(Instruction& in, VReg reg)     { setMemBaseReg(in.core(), reg); }
void setMemIndexReg(Instruction& in, VReg reg)    { setMemIndexReg(in.core(), reg); }

// A slot address needs an op with a memory operand to hold it.
static void requireSlotExpressible(const char* fn, const Instruction& in) {
    if (memBasePos(in.op) == MemBasePos::None)
        throwMemOperand(fn, in, "a slot address on an op with no memory operand");
}

bool hasMemOperand(Op op) {
    return memBasePos(op) != MemBasePos::None || op == OpRegistry::GLOBAL_ADDR ||
           op == OpRegistry::TLS_ADDR || op == OpRegistry::RODATA_ADDR;
}

std::optional<SlotAddr> slotAddress(const Instruction& in) {
    if (!hasMemOperand(in.op)) {
        if (std::holds_alternative<OpndSlot>(in.operand))
            throwMemOperand("slotAddress", in, "a slot operand on an op with no memory operand");
        return std::nullopt;
    }
    const MemOperand addr = memOperand(in);
    if (const SlotAddr* s = std::get_if<SlotAddr>(&addr)) return *s;
    return std::nullopt;
}

MemOperand memOperand(const Instruction& in) {
    if (in.op == OpRegistry::GLOBAL_ADDR) {
        const OpndGlobal& g = operandAs<OpndGlobal>(in, "a global address");
        return GlobalAddr{g.module, g.offset};
    }
    if (in.op == OpRegistry::TLS_ADDR) {
        const OpndTls& t = operandAs<OpndTls>(in, "a TLS address");
        return TlsAddr{t.module, t.offset};
    }
    if (in.op == OpRegistry::RODATA_ADDR)
        return RodataAddr{operandAs<OpndRodata>(in, "a rodata offset").offset};
    if (memBasePos(in.op) == MemBasePos::None)
        throwMemOperand("memOperand", in, "no memory operand");
    if (const OpndSlot* s = std::get_if<OpndSlot>(&in.operand)) {
        requireSlotExpressible("memOperand", in);
        if (memBaseReg(in) != NO_REG || memIndexReg(in) != NO_REG)
            throwMemOperand("memOperand", in, "a slot-form access with a base or index register");
        return SlotAddr{s->slot, s->offset};
    }
    const OpndAddr& a = operandAs<OpndAddr>(in, "a register address");
    return RegAddr{memBaseReg(in), memIndexReg(in), a.scale, a.disp, a.seg};
}

void setMemOperand(Instruction& in, const MemOperand& addr) {
    if (const auto* g = std::get_if<GlobalAddr>(&addr)) {
        if (in.op != OpRegistry::GLOBAL_ADDR)
            throwMemOperand("setMemOperand", in, "a global address on another op");
        in.operand = OpndGlobal{g->module, g->offset};
        return;
    }
    if (const auto* t = std::get_if<TlsAddr>(&addr)) {
        if (in.op != OpRegistry::TLS_ADDR)
            throwMemOperand("setMemOperand", in, "a TLS address on another op");
        in.operand = OpndTls{t->module, t->offset};
        return;
    }
    if (const auto* r = std::get_if<RodataAddr>(&addr)) {
        if (in.op != OpRegistry::RODATA_ADDR)
            throwMemOperand("setMemOperand", in, "a rodata address on another op");
        in.operand = OpndRodata{r->offset};
        return;
    }
    if (memBasePos(in.op) == MemBasePos::None)
        throwMemOperand("setMemOperand", in, "no memory operand");
    if (const auto* s = std::get_if<SlotAddr>(&addr)) {
        requireSlotExpressible("setMemOperand", in);
        setMemBaseReg(in, NO_REG);
        setMemIndexReg(in, NO_REG);
        in.operand = OpndSlot{s->slot, s->offset};
        return;
    }
    const RegAddr& r = std::get<RegAddr>(addr);
    setMemBaseReg(in, r.base);
    setMemIndexReg(in, r.index);
    in.operand = OpndAddr{r.disp, r.scale, r.seg};
}

void adoptLoadOperand(Instruction& to, const Instruction& load) {
    setMemOperand(to, memOperand(load));
    constexpr InstrFlagBits kTbaa = FLAG_TBAA_INT | FLAG_TBAA_FP;
    to.flags = (to.flags & ~kTbaa) | (load.flags & kTbaa);
    to.fieldTag = load.fieldTag;
}

void dropMemOperand(Instruction& in) {
    in.operand = OpndAddr{};
}

bool bytesOverlap(int64_t o1, int64_t s1, int64_t o2, int64_t s2) {
    if (s1 <= 0 || s2 <= 0)
        throw std::runtime_error("bytesOverlap: a non-positive width (" +
                                 std::to_string(s1) + ", " + std::to_string(s2) + ")");
    return o1 < o2 + s2 && o2 < o1 + s1;
}

// Where two operands sit against ONE shared base. `Same` fills both start bytes in a
// common coordinate; `Disjoint` means distinct objects; `Unknown` means no relation
// can be read off the operands.
enum class BaseRelation { Same, Disjoint, Unknown };

static BaseRelation relateBases(const MemOperand& a, const MemOperand& b,
                                int64_t& startA, int64_t& startB) {
    if (a.index() != b.index()) {
        // A register address can point anywhere, a slot's included; every other mixed
        // pair is two different regions (the frame, a module's globals, its TLS block,
        // rodata).
        if (std::holds_alternative<RegAddr>(a) || std::holds_alternative<RegAddr>(b))
            return BaseRelation::Unknown;
        return BaseRelation::Disjoint;
    }
    if (const auto* ra = std::get_if<RegAddr>(&a)) {
        const RegAddr& rb = std::get<RegAddr>(b);
        if (ra->base != rb.base || ra->index != rb.index || ra->seg != rb.seg)
            return BaseRelation::Unknown;
        if (ra->index != NO_REG && ra->scale != rb.scale) return BaseRelation::Unknown;
        startA = ra->disp; startB = rb.disp;
        return BaseRelation::Same;
    }
    if (const auto* sa = std::get_if<SlotAddr>(&a)) {
        const SlotAddr& sb = std::get<SlotAddr>(b);
        if (isLocalFrameSlot(sa->slot) && isLocalFrameSlot(sb.slot)) {
            startA = localFrameSlotByte(sa->slot) + sa->offset;
            startB = localFrameSlotByte(sb.slot) + sb.offset;
            return BaseRelation::Same;
        }
        if (sa->slot != sb.slot) return BaseRelation::Disjoint;
        startA = sa->offset; startB = sb.offset;
        return BaseRelation::Same;
    }
    if (const auto* ga = std::get_if<GlobalAddr>(&a)) {
        const GlobalAddr& gb = std::get<GlobalAddr>(b);
        if (ga->module != gb.module) return BaseRelation::Disjoint;
        startA = ga->offset; startB = gb.offset;
        return BaseRelation::Same;
    }
    if (const auto* ta = std::get_if<TlsAddr>(&a)) {
        const TlsAddr& tb = std::get<TlsAddr>(b);
        if (ta->module != tb.module) return BaseRelation::Disjoint;
        startA = ta->offset; startB = tb.offset;
        return BaseRelation::Same;
    }
    startA = std::get<RodataAddr>(a).offset;
    startB = std::get<RodataAddr>(b).offset;
    return BaseRelation::Same;
}

Overlap mayOverlap(const MemOperand& a, uint8_t sizeA, const MemOperand& b, uint8_t sizeB) {
    int64_t startA = 0, startB = 0;
    switch (relateBases(a, b, startA, startB)) {
        case BaseRelation::Disjoint: return Overlap::No;
        case BaseRelation::Unknown:  return Overlap::May;
        case BaseRelation::Same:
            return bytesOverlap(startA, sizeA, startB, sizeB) ? Overlap::Must : Overlap::No;
    }
    throw std::runtime_error("mayOverlap: unhandled BaseRelation");
}

bool sameAddress(const MemOperand& a, uint8_t sizeA, const MemOperand& b, uint8_t sizeB) {
    if (mayOverlap(a, sizeA, b, sizeB) != Overlap::Must || sizeA != sizeB) return false;
    int64_t startA = 0, startB = 0;
    relateBases(a, b, startA, startB);   // Must implies Same
    return startA == startB;
}

bool writesMemory(Op op) {
    return isMemStore(op) && !InstrAccess::isNoDef(op);
}

bool isMaskedStore(Op op) {
    return op == Op::VMASKMOVPD_MR || op == Op::VMASKMOVPS_MR || op == Op::VPMASKMOVD_MR ||
           op == Op::VPMASKMOVQ_MR;
}

bool isAggregateMemOp(Op op) {
    // Named rather than table-derived, for the reason the header gives: these
    // descriptors carry MemBasePos::None, so no table query can reach them.
    return isAggregateCopy(op) || isAggregateFill(op);
}

bool isAggregateCopy(Op op) {
    return op == OpRegistry::MEM_COPY || op == OpRegistry::MEM_COPY_N;
}

int64_t aggregateExtent(const Instruction& in) {
    if (in.op == OpRegistry::MEM_COPY || in.op == OpRegistry::MEM_ZERO) return in.imm;
    if (in.op == OpRegistry::MEM_FILL || in.op == OpRegistry::MEM_COPY_N) return -1;
    throw std::logic_error("aggregateExtent: not an aggregate op: " + renderInstr(in));
}

bool isAggregateFill(Op op) {
    return op == OpRegistry::MEM_ZERO || op == OpRegistry::MEM_FILL;
}

bool mayClobberMemory(Op op) {
    return isMemStore(op) || isAggregateMemOp(op) || InstrAccess::entersOtherCode(op) ||
           op == Op::ASM_BLOCK;
}
