#pragma once
#include <transphorm/ir_instruction.h>   // Instruction, InstrVec

// ============================================================================
// emit_passes -- the five free functions that prepare JIT IR for byte emit.
// ============================================================================
//
// One free function per pass, each with a single clearly-delineated job.
// Called in order from jit_compiler.cpp between the per-function snapshot
// and JitSelfEmitter::emit, all on a snapshot of the canonical IR (restored
// after byte emit so the interpreter / pmod cache see pristine IR).
//
//   1. emitLowerRuntimeOps      -- DROP / CORO_YIELD / CALL / GLOBAL_ADDR /
//                                  RODATA_ADDR / FUNC_ADDR / CALL_INDIRECT /
//                                  SWITCH_BR  ->  primitive IR. Also drops
//                                  self-MOVs (`mov rN, rN`) as the earliest
//                                  possible cleanup.
//   2. emitCursorIndepRewrites  -- substitutions that don't change instr
//                                  count : MOV_RI 0 -> XOR self ;
//                                  SUB_RI 1 -> DEC ; ADD_RI 1 -> INC.
//   2b. emitElideLeafFrame      -- drop the prologue SUB / epilogue ADD of a
//                                  call-free leaf with an empty frame. After
//                                  pass 1 because that pass is what turns DROP
//                                  and friends INTO calls (so "is this a leaf"
//                                  is only answerable afterwards) ; after pass 2
//                                  because the ADD it deletes is pass 2's
//                                  flag-clobber witness.
//   3. emit2AddrConvert         -- 3-addr (rd = rs1 OP rs2) -> 2-addr
//                                  (rd = rd OP src) for x86's destructive
//                                  shape. May insert prefix MOVs.
//   4. emitSlotNormalize        -- PUSH_R / CMP_RR / TEST_RR / ARITH_RM
//                                  operand-slot conventions the byte
//                                  encoder expects (rd=dest, rs1=src1,
//                                  rs2=src2 or mem index).
//   (rel8/rel32 selection is NOT a pass -- the relaxation fixpoint in
//    JitSelfEmitter::emit owns it.)
//
// After these passes the IR contains only primitive ops (no runtime
// ops) so the byte emitter shrinks to `SelfEmitKind` dispatch +
// `encode_dispatch`. No more consumer-side byte handlers.
//
// Pass ordering is locked : lowering must come first so subsequent passes
// see all primitives ; cursor-independent rewrites must come before 2-addr
// because XOR_RR rd,rd,rd is 3-addr that needs collapsing ; jcc shortening
// must be last because it integrates over all prior size changes.

#include <inphorm/ir_ops.h>  // Op enum, NO_REG, VReg

#include <cstdint>
#include <string>
#include <vector>

struct Function;
struct BasicBlock;
struct Instruction;
struct JitEmitContext;
class  ISymbol;

// ============================================================================
// Lowering context : everything a `lower_X` needs to expand a runtime op
// into primitive IR. Mirrors `SelfEmitDispatchCtx` (the byte-emit side
// equivalent) ; method helpers below let lowering code stay readable.
// ============================================================================
struct LowerCtx {
    Function&              func;          // for adding/removing blocks
    BasicBlock&            currentBlock;  // block holding the runtime op
    size_t                 instrIndex;    // position of the runtime op
    const Instruction&     instr;         // the runtime op being lowered (read-only)
    const JitEmitContext&  emitCtx;       // tableBase, callables, etc.

    // Insert a brand-new block into func.blocks immediately after `anchor`.
    // Returns the inserted block. Caller fills its `instructions`. The new
    // block has no predecessors/successors set -- emit_rewrite-style passes
    // don't depend on CFG analysis (the byte emitter walks the linear block
    // list and resolves Jcc/JMP targets by label).
    BasicBlock* insertBlockAfter(BasicBlock* anchor, ISymbol name);

    // Replace the runtime op at `instrIndex` in `currentBlock.instructions`
    // with the given sequence. Equivalent to erase-then-insert ; preserves
    // the relative order of surrounding instructions.
    void replaceInstrWith(InstrVec&& newInstrs);

    // Split `currentBlock` at `instrIndex`. The original runtime op is
    // REMOVED. Returns the new "tail" block containing the instructions
    // that were after the runtime op (instructions from
    // currentBlock[instrIndex+1] onward), inserted into func.blocks
    // immediately after currentBlock. Caller is responsible for emitting
    // the conditional branch (X86_JE / X86_JNE / ...) into currentBlock
    // and for any intermediate "body" block(s) it wants between
    // currentBlock and the returned tail.
    BasicBlock* splitTail(ISymbol tailName);

    // What the lowering produced, recorded by the three helpers above, for marking it
    // FLAG_LOWERED and checking its registers (lowering_clobber_check.h). Either a
    // sequence in place of the op, or, after splitTail, currentBlock from instrIndex on,
    // the inserted blocks, and whatever the lowering put ahead of the tail's own
    // instructions (the tail's growth past tailOwnSize).
    size_t                   replacedCount = 0;
    bool                     replaced = false;
    BasicBlock*              tail = nullptr;
    size_t                   tailOwnSize = 0;
    std::vector<BasicBlock*> insertedBlocks{};
};

// Lowering function signature : write the IR primitive expansion for one
// runtime-op instruction. Registered via `registerRuntimeOp` alongside the
// listing renderer.
using RuntimeOpLowering = void (*)(LowerCtx& ctx);

// ============================================================================
// The five passes.
// ============================================================================

// Pass 1. Walks every block in `func` and dispatches each runtime op
// (DROP / CORO_YIELD / CALL / ...) to its registered `lower_X`. Also drops
// self-MOVs (`mov rN, rN`) as a pre-step -- they cost an instruction
// position the later passes have to account for, and they're trivial to
// remove unconditionally.
//
// On output : `func` contains NO runtime ops with registered lowerings.
// Unregistered runtime ops (if any) pass through untouched.
void emitLowerRuntimeOps(Function& func,
                         const JitEmitContext& emitCtx);

// Pass 2b (declared here, next to pass 1, because it lives in that pass's .cpp
// and is the reason that pass's ordering matters). Delete the prologue
// `sub rsp` / epilogue `add rsp` of a call-free leaf with an empty frame
// (stackSize == 0) -- the frameless +8 parity pad only exists to align RSP
// ahead of an outgoing call, so a function that makes none pays two
// instructions for nothing.
//
// Both ordering constraints are load-bearing rather than incidental:
//   after pass 1  -- lowering is what turns DROP / MEM_COPY / MEM_ZERO /
//                    SWITCH_BR into calls, so only once it has run does "does
//                    this function call anything" have a correct answer. Asked
//                    earlier, it would mis-classify every DROP-heavy function
//                    as a leaf and emit calls into a misaligned frame with no
//                    shadow space.
//   after pass 2  -- the deleted ADD/SUB are EFLAGS writers, and pass 2 uses
//                    such a writer as its witness that flags are dead. Deleting
//                    first would cost the `mov eax,0` -> `xor eax,eax` rewrite.
// Passes 3 and 4 deliberately follow it: pass 3 can LEA-fold a SUB_RI, so the
// prologue SUB must be found before it runs.
//
// Sets `Function::emitElidedFrameAlloc` for the unwind registration, which
// cannot observe the mutation itself (the emit snapshot is restored first).
// Gated on `leaf-no-frame`, default off.
void emitElideLeafFrame(Function& func);

// Pass 2. Substitutions that don't change instruction count or block
// structure :
//   MOV_RI rd, 0   ->  XOR_RR rd, rd, rd     (3 bytes vs 7, when flags dead)
//   SUB_RI rd, 1   ->  DEC_R  rd             (3 bytes vs 4, when CF dead)
//   ADD_RI rd, 1   ->  INC_R  rd             (same)
//
// Each rewrite has its own flag-deadness gate (cross-block worklist for the
// dec/inc CF check ; in-block scan for the XOR flag check). Run after
// lowering so the rewrites also fire on instructions the lowerings
// produced.
void emitCursorIndependentRewrites(Function& func);

// Pass 3. 3-addr (rd = rs1 OP rs2) -> 2-addr (rd = rd OP src). x86 is
// mostly 2-address ; this pass inserts the MOV that materializes rd <- rs1
// when regalloc didn't coalesce them. Commutative ops commute (rd==rs2 ->
// swap rs1/rs2). ADD_RR / ADD_RI / SUB_RI use a LEA-fold instead of MOV+op
// when rd!=rs1.
//
// Runs after `emitCursorIndependentRewrites` because that pass produces
// 3-addr ops (XOR_RR rd, rd, rd) that this pass must collapse to 2-addr
// before the byte encoder sees them.
void emit2AddrConvert(Function& func);

// Pass 4. Operand-slot normalization. Phorm IR uses different operand
// conventions per Op (PUSH_R puts the register in rs1 ; CMP_RR compares
// rs1+rs2 with rd unused ; ARITH_RM puts the memory base in rs2 and index
// in rs3). The byte dispatcher expects ONE convention -- this pass
// massages every instruction so the encoder's slot reads (rd=dest,
// rs1=first source, rs2=second source or memory index) are uniform.
void emitSlotNormalize(Function& func);

// (rel8 vs rel32 is decided by the relaxation fixpoint inside
//  JitSelfEmitter::emit, which re-emits with the real encoder to convergence
//  so the laid-out sizes are the emitted bytes.)

// Per-instruction primitive used by `emit2AddrConvert`'s SSE-arith branch.
// 3-addr (`rd = rs1 OP rs2`) -> 2-addr (`rd = rd OP src`) :
//   - `rd == rs1` : route rs2 into the rs1 slot, rs2 := NO_REG.
//   - `rd == rs2` : just rs2 := NO_REG (already in 2-addr shape).
//   - all distinct : push a `MOVAPD rd, rs1` prefix into `prefix_out`,
//                    then rs1 := rs2, rs2 := NO_REG.
// `gpr_lea_fold` enables the 3-addr LEA fold (`ADD_RR rd, rs1, rs2`
// -> `LEA_R rd, [rs1 + rs2]`) when all 3 operands are distinct GPRs.
// Defined at file scope in emit_prepare.cpp and also consumed by the
// ASM_BLOCK byte-emit case in jit_emitter_self.cpp, so the asm payload's
// RMW inner instructions are normalized through THE SAME function as the
// regular pipeline's emit2AddrConvert.
void normalize_commutative_rr(Instruction& instr,
                              InstrVec& prefix_out,
                              bool gpr_lea_fold);

// The no-def register ops (PUSH_R; CMP / TEST / BT and the (V)UCOMIS*
// compares, RR and RI): Phorm IR carries their registers in rs1 / rs2
// (rd is NO_REG); the encoder's dispatcher reads rd first (the FASM
// r/m,reg swap form, reg=rs1, rm=rd), so rd=NO_REG silently degenerates
// to 0=RAX -- a `cmp rcx, rdx` byte-emits as `cmp rax, rcx`. Shifts the
// registers into the dispatcher's slots. ONE function for emit_prepare
// and the ASM_BLOCK byte-emit in jit_emitter_self.cpp, so the two cannot
// disagree about the op list. Memory forms are not
// here: the regular pipeline normalizes CMP_RM / TEST_RM itself, and an
// asm payload's go through the encoder's MemBasePos canonicalization.
void normalize_reg_slots(Instruction& instr);
