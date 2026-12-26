#pragma once

// ============================================================================
// Memory access -- where an op keeps its address registers, and whether it
// touches memory
// ============================================================================
//
// Everything here is derived from the instruction table (each op's
// `mem_base_pos` and `is_pure` columns) and reads only InstrCore's register
// fields, so it lives with the encoder, and the encoder, the interpreter and
// every compiler pass ask the same functions: separate copies (emit path,
// listing formatter, InstrAccess, interpreter) that drift apart drop the index
// from `[base + index]` loads.
//
// The compiler's view of an address before emission -- frame slots, globals,
// overlap -- is transphorm/cfg/mem_operand.h, built on this.

#include <inphorm/encoder_instruction.h>   // InstrCore, VReg, NO_REG, Op

#include <cstdint>

// Memory-base operand position for `[base + ... + disp]` ops.
// Loads / LEA hold the base in rs1 ; stores hold it in rd ; ARITH_RM
// (rd = rs1 OP [rs2 + rs3*scale + disp]) holds it in rs2. Each op's value is
// the `mem_base_pos` column of the instruction table (instr_table.h).
// Non-memory ops carry MemBasePos::None.
enum class MemBasePos : uint8_t { None, Rs1, Rd, Rs2 };

// The op's declared base position, `desc(op).mem_base_pos`.
MemBasePos memBasePos(Op op);

// The BASE register (the GPR whose value points into memory) and the SIB INDEX
// register of a `[base + index*scale + disp]` op laid out per `pos`:
//   Rs1 (loads: MOV_RM, LEA_R, MOVSD_RM, VMOVDQU_RM, VMOVAPD_RM, VBROADCASTSS_RM)
//       base rs1, index rs2
//   Rd  (stores: MOV_MR, MOVSD_MR, VMOVDQU_MR)
//       base rd, index rs2 (rs1 holds the value being stored; rs3 stays NO_REG)
//   Rs2 (ARITH_RM, VEX 3-op mem: VFMADD213SS_RM_MEM et al.)
//       base rs2, index rs3 (rs1 is the other source / the VEX.vvvv source)
// NO_REG for None, and for an op with no index. The `pos` forms are for a caller
// whose layout is not the op's declared one -- the encoder's self-check re-encodes
// each probe in the layout it was recorded in (prephorm's ProbeRecord::base_pos).
//
// None is NO_REG with no fallback: the self-check passes each probe's recorded
// position, so a None reaching here means a non-memory op, and an index or base
// it does not have is NO_REG.
VReg memBaseReg(MemBasePos pos, const InstrCore& in);
VReg memIndexReg(MemBasePos pos, const InstrCore& in);

// The same, at the op's declared position.
VReg memBaseReg(const InstrCore& in);
VReg memIndexReg(const InstrCore& in);

// Write the base / index register at the op's declared position -- for a pass
// that re-points a memory op (foldAddressModes rewriting `[base + (iv+k)*s]` as
// `[base + iv*s + k*s]`, frame finalization resolving a slot base). Non-memory
// ops: no-op.
void setMemBaseReg(InstrCore& in, VReg reg);
void setMemIndexReg(InstrCore& in, VReg reg);

// ------------------------------------------------------------------
// Memory-access classification -- THE single source of truth for
// "does this op read / write memory". Table-derived (MemBasePos +
// purity), so a new load/store op (e.g. MOVX_RM) is classified
// automatically ; passes MUST use these instead of re-enumerating
// `op == MOV_RM || ...` inline. The compiler's runtime-registered
// aggregate ops (MEM_COPY / MEM_ZERO / MEM_FILL) declare no base position
// and are invisible to all three: see isAggregateMemOp (mem_operand.h).
// ------------------------------------------------------------------

// Does this op TOUCH MEMORY at all -- loads, stores, and the ARITH_RM
// read-modify-write family whose base sits in rs2?
//
// `isMemLoad || isMemStore` is NOT that question. Those two cover
// MemBasePos::Rs1 and ::Rd; ARITH_RM is ::Rs2 and answers false to both, so
// `add eax, [mem]` reads memory while looking like a register op. An address
// query gated on the pair misses every fused load-op, leaving those reads
// INVISIBLE to a hazard check that only inspects pairs involving a store.
//
// LEA_R is excluded because it is pure: it computes an address without
// accessing anything.
bool accessesMemory(Op op);

// Is the memory operand a floating-point constant, its bits in `imm` and its place the constant
// pool (VMOVSD_RC, VADDSD_RC)? The pool is never written, so the value is as fixed as an
// immediate: such an op reads nothing a program can change.
bool readsConstantPool(Op op);

// Reads memory : base in rs1 AND impure. Covers MOV_RM, MOVX_RM,
// MOVSD/MOVSS_RM, the packed/AVX `*_RM` loads, gathers, broadcasts.
// Excludes LEA_R (also rs1-base, but pure address arithmetic -- no
// memory access) and the ARITH_RM read-modify-write family (rs2-base).
bool isMemLoad(Op op);

// Store-SHAPED : base in rd. The MOV_MR / MOVSD_MR / ... store family, but also
// CMP_MR / BT_MR, which put the base there and write only FLAGS.
bool isMemStore(Op op);

// A VSIB gather (VGATHERDPS / VGATHERDPD / VGATHERQPD / VPGATHERDD): its mask, which it zeroes, is
// rs1 (a vector, AVX2) or the k write mask (the EVEX forms, isVecGatherK).
bool isVecGather(Op op);
bool isVecGatherK(Op op);
