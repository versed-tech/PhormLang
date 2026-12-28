#include <inphorm/mem_access.h>

#include <inphorm/instr_table.h>   // opFacts, desc

#include <stdexcept>
#include <string>

// A FOURTH memory-base family is exactly the event that silently breaks every
// consumer reading a fixed operand slot (a pass that handles the stores and
// misses every fused load). It must not compile until
// accessesMemory / memBaseReg / memIndexReg and the passes behind them have been
// audited. conphorm's [mem_class] tests assert the predicate relationships; this
// asserts the table shape they rest on.
static_assert(static_cast<int>(MemBasePos::Rs2) == 3,
              "a MemBasePos family was added or reordered: audit "
              "accessesMemory, memBaseReg/memIndexReg, and every "
              "pass that reads a memory operand slot directly "
              "(see conphorm/test_mem_access_class.cpp)");

[[noreturn]] static void throwBadPos(const char* fn, MemBasePos pos) {
    throw std::runtime_error(std::string(fn) + ": unexpected MemBasePos " +
                             std::to_string(static_cast<int>(pos)));
}

MemBasePos memBasePos(Op op) {
    return static_cast<MemBasePos>(opFacts(op) >> kOpMemBaseShift);
}

// The index sits one operand slot past the base: base rs1 (loads / LEA) or rd
// (stores) -> index rs2; base rs2 (ARITH_RM, VEX 3-op mem) -> index rs3.
//
// Hard-wiring the VEX auto-SIB index slot to rs3 (the Rs2 semantic) would
// silently drop the index for 2-op VMOVDQU_RM `[base + index]`: `[rcx + rdx]`
// would read from rcx alone. One mapping, asked by everyone, keeps the slots
// consistent.
VReg memIndexReg(MemBasePos pos, const InstrCore& in) {
    switch (pos) {
        case MemBasePos::Rs1:  return in.rs2;
        case MemBasePos::Rd:   return in.rs2;
        case MemBasePos::Rs2:  return in.rs3;
        case MemBasePos::None: return NO_REG;
    }
    throwBadPos("memIndexReg", pos);
}

VReg memBaseReg(MemBasePos pos, const InstrCore& in) {
    switch (pos) {
        case MemBasePos::Rs1:  return in.rs1;
        case MemBasePos::Rd:   return in.rd;
        case MemBasePos::Rs2:  return in.rs2;
        case MemBasePos::None: return NO_REG;
    }
    throwBadPos("memBaseReg", pos);
}

VReg memBaseReg(const InstrCore& in) {
    return memBaseReg(memBasePos(in.op), in);
}

VReg memIndexReg(const InstrCore& in) {
    return memIndexReg(memBasePos(in.op), in);
}

void setMemBaseReg(InstrCore& in, VReg reg) {
    const MemBasePos pos = memBasePos(in.op);
    switch (pos) {
        case MemBasePos::Rs1:  in.rs1 = reg; return;
        case MemBasePos::Rd:   in.rd  = reg; return;
        case MemBasePos::Rs2:  in.rs2 = reg; return;
        case MemBasePos::None: return;
    }
    throwBadPos("setMemBaseReg", pos);
}

void setMemIndexReg(InstrCore& in, VReg reg) {
    const MemBasePos pos = memBasePos(in.op);
    switch (pos) {
        case MemBasePos::Rs1:  in.rs2 = reg; return;
        case MemBasePos::Rd:   in.rs2 = reg; return;
        case MemBasePos::Rs2:  in.rs3 = reg; return;
        case MemBasePos::None: return;
    }
    throwBadPos("setMemIndexReg", pos);
}

bool accessesMemory(Op op) {
    // Any op with a memory-base operand position, minus the pure one (LEA_R,
    // which computes an address rather than dereferencing it). This deliberately
    // includes MemBasePos::Rs2 -- the ARITH_RM family -- which isMemLoad and
    // isMemStore both answer false for.
    return memBasePos(op) != MemBasePos::None && (opFacts(op) & kOpPure) == 0;
}

bool readsConstantPool(Op op) { return desc(op).self_emit_kind == SelfEmitKind::SSE_RM_FP_CONST; }

bool isMemLoad(Op op) {
    // A memory read holds its base in rs1 and is impure (the loaded bytes
    // can change between executions). LEA_R also holds its base in rs1 but
    // is PURE -- it computes an address without touching memory -- so
    // purity cleanly separates the two. Stores (rd base) and the ARITH_RM
    // read-modify-write family (rs2 base) are excluded by MemBasePos.
    return memBasePos(op) == MemBasePos::Rs1 && (opFacts(op) & kOpPure) == 0;
}

bool isMemStore(Op op) {
    // Only memory stores carry their base address in rd.
    return memBasePos(op) == MemBasePos::Rd;
}

bool isVecGather(Op op) {
    return op == Op::VGATHERDPS_RM || op == Op::VGATHERDPD_RM || op == Op::VGATHERQPD_RM ||
           op == Op::VPGATHERDD_RM || isVecGatherK(op);
}

bool isVecGatherK(Op op) {
    return op == Op::VGATHERDPS_K || op == Op::VGATHERDPD_K || op == Op::VGATHERQPD_K || op == Op::VPGATHERDD_K;
}
