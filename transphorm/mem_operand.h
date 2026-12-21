#pragma once

// ============================================================================
// MemOperand -- the ADDRESS an instruction names, one alternative per meaning
// ============================================================================
//
// The instruction STORES its operand as an InstrOperand (ir_instruction.h), one
// alternative per meaning; this is the address view of it, with the base and index
// registers attached. Reading one meaning as another cannot be written here: asking for
// the displacement of a slot access, or the slot of a register one. The opcode-dependent register layout (base in
// rs1/rd/rs2, index in rs2/rs3) lives only in memOperand / setMemOperand, on top of the
// encoder's memBaseReg / memIndexReg (inphorm/mem_access.h).
//
// This is the COMPILER's view of an address, before emission: a frame slot not yet
// placed, a global or TLS offset in a module, rodata -- the encoder never sees those,
// which is why it lives here and the register-position half lives in inphorm. It is a
// fact about an Instruction, not about the CFG: IRGen rebases a cloned body's offsets
// and the module loader relocates them through it, as well as the CFG passes.

#include <inphorm/mem_access.h>   // MemBasePos, memBaseReg / memIndexReg

#include <transphorm/frame_slot.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ISymbol.h>

#include <cstdint>
#include <optional>
#include <variant>

// `[base + index*scale + disp]`, with the instruction's segment override. `scale`
// means nothing without an index. `base` NO_REG is the absolute form.
struct RegAddr {
    VReg    base  = NO_REG;
    VReg    index = NO_REG;
    int8_t  scale = 0;
    int32_t disp  = 0;
    uint8_t seg   = 0;
};

// `offset` bytes into a stack object not yet placed in the frame. NO INDEX: an indexed
// access to a stack buffer is `lea` of the slot, then a RegAddr.
struct SlotAddr {
    FrameSlotId slot;
    int32_t     offset = 0;
};

// A segment offset -- one alternative per segment, since a TLS or rodata offset is not
// a global plus a displacement.
struct GlobalAddr { ISymbol module; int32_t offset = 0; };   // GLOBAL_ADDR
struct TlsAddr    { ISymbol module; int32_t offset = 0; };   // TLS_ADDR
struct RodataAddr { int32_t offset = 0; };                   // RODATA_ADDR

using MemOperand = std::variant<RegAddr, SlotAddr, GlobalAddr, TlsAddr, RodataAddr>;

// Do two accesses touch a common byte? `Must` is a proof they do, `No` a proof they do
// not, `May` neither.
enum class Overlap { No, May, Must };

// mem_access.h's base / index register accessors, for a compiler Instruction. An
// Instruction does not convert to an InstrCore implicitly (ir_instruction.h: it must
// not be read without its address), so these pass its core() explicitly.
VReg memBaseReg(const Instruction& in);
VReg memIndexReg(const Instruction& in);
void setMemBaseReg(Instruction& in, VReg reg);
void setMemIndexReg(Instruction& in, VReg reg);

// The address this instruction names (see MemOperand above). Throws for an op with
// no single memory operand -- a register op, MEM_COPY / MEM_ZERO -- for a slot-form
// access with a base or an index register (not expressible as a SlotAddr: decoding it
// anyway would drop one meaning), and when the stored alternative is not the op's.
MemOperand memOperand(const Instruction& in);

// Does memOperand have an answer for this op -- a memory-base op, or one of the
// three segment ops? (Not whether it ACCESSES memory: LEA and the segment ops only
// name an address.)
bool hasMemOperand(Op op);

// The slot a slot-form address names, or nothing -- asked of ANY instruction, so a
// pass walking every one need not check first. Throws for a slot operand on an op
// with no memory operand: nothing would resolve it.
std::optional<SlotAddr> slotAddress(const Instruction& in);

// Write `addr` into `in`, which must take that alternative: a RegAddr or SlotAddr
// into a memory op, each segment alternative into its own op. Throws, like
// memOperand, for anything not expressible.
void setMemOperand(Instruction& in, const MemOperand& addr);

// A load folded into `to` (load-op fusion): `to` takes the load's address AND its
// type-based alias tag (FLAG_TBAA_*), since it now performs that read.
void adoptLoadOperand(Instruction& to, const Instruction& load);

// `in` is being rewritten out of memory form (into a register move or copy):
// reset the operand to the zero address, so no address rides along into an op
// that would read it as something else.
void dropMemOperand(Instruction& in);

// Do `[o1, o1+s1)` and `[o2, o2+s2)` share a byte? Sizes must be positive.
bool bytesOverlap(int64_t o1, int64_t s1, int64_t o2, int64_t s2);

// THE overlap question, answered from the operands alone. Two slots are distinct
// objects unless both are Locals, which compare in the RBP byte coordinate (see
// isLocalFrameSlot); two register addresses are comparable only with the same base,
// index, scale and segment; different segments, and a segment against a slot, are
// disjoint; a register address against anything else is `May`.
//
// SYNTACTIC: two RegAddrs naming one register compare as one base, which holds only
// when that register has one value at both points -- in SSA, or with no redefinition
// between. The caller owns that, exactly as with traceAddrOrigin. Sizes must be
// positive: a width of 0 is a question the caller has to settle first.
Overlap mayOverlap(const MemOperand& a, uint8_t sizeA, const MemOperand& b, uint8_t sizeB);

// The same bytes: a proven overlap that starts at the same byte and has the same
// width. Written ON mayOverlap, so `sameAddress` implies `Must` by construction.
bool sameAddress(const MemOperand& a, uint8_t sizeA, const MemOperand& b, uint8_t sizeB);

// Actually writes memory: store-shaped (isMemStore, mem_access.h) and not a flag-only
// compare.
bool writesMemory(Op op);

// A masked store (VMASKMOVPD / VMASKMOVPS / VPMASKMOVD / VPMASKMOVQ): writes only the lanes
// its mask selects, so it MAY write any byte of its range and overwrites none for certain.
bool isMaskedStore(Op op);

// The AGGREGATE memory ops -- MEM_COPY / MEM_ZERO.
//
// Every predicate in mem_access.h is table-derived from MemBasePos, and these two are
// invisible to all of them. They are runtime-registered OpRegistry ops whose
// descriptor declares no base position, and their base would not fit the
// table's convention anyway: a store's base is `rd` and a load's is `rs1`,
// while these carry a scratch DEF in `rd` and their DESTINATION in `rs1`. So
// `memBasePos` reports None and `accessesMemory` answers FALSE for two ops
// whose whole purpose is writing memory.
//
// A consumer that means "touches memory" therefore has to ask this as well.
//
// Operand roles: rs1 = destination address (USE) in all four. MEM_COPY / MEM_ZERO:
// rd = scratch temp (DEF), rs2 = source address (USE, MEM_COPY only -- MEM_ZERO
// leaves it NO_REG), imm = byte count. MEM_FILL: no def, rs2 = element COUNT and
// rs3 = the value (neither an address), size = element width. MEM_COPY_N: no def,
// rs2 = source address (USE), rs3 = the byte COUNT (not an address).
bool isAggregateMemOp(Op op);

// The aggregate ops that READ memory: MEM_COPY and MEM_COPY_N, from the range at rs2.
bool isAggregateCopy(Op op);

// The bytes an aggregate op writes at rs1 (and a copy reads at rs2), or -1 when only the
// run time knows: MEM_FILL's count and MEM_COPY_N's are registers. The imm of those two is
// not an extent. Every consumer reads the extent here rather than from imm.
int64_t aggregateExtent(const Instruction& in);

// The aggregate ops that WRITE their destination and READ NO memory: MEM_ZERO and
// MEM_FILL. One memory-SSA location (rooted at rs1) describes either completely, and a
// dead-store scan may walk past either without treating it as a read.
bool isAggregateFill(Op op);

// Could this op change memory a load reads? A store (store-SHAPED, so a flag-only compare
// counts -- the conservative side), an aggregate op, code entered through a call, DROP or
// CORO_YIELD (entersOtherCode), or an asm block. The barrier a pass with no alias analysis
// must not move a load across. One list, because a pass keeping its own can leave a writer
// out: one missing the aggregate ops moves a field read past an unrolled copy's MEM_COPY,
// and the read sees the next copy's struct.
bool mayClobberMemory(Op op);
