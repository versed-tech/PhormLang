#pragma once

// ============================================================================
// IR Instruction - Compact Register-Based Instruction for IRGen
// ============================================================================
//
// Clean register-based instruction encoding for x86-64.
// Unified register fields (rd/rs1/rs2) work for both GPR and FP registers.
// Flags byte indicates register type (GPR vs XMM/YMM).

#include <inphorm/color_set.h>             // VRegToColors
#include <inphorm/encoder_instruction.h>   // VReg, NO_REG, InstrFlagBits, EncoderInstruction
#include <inphorm/ir_ops.h>
#include <inphorm/vreg_map.h>              // VRegToVReg

#include <platphorm/small_vector.h>        // VRegList
#include <platphorm/thin_vector.h>         // VRegArgs

#include <transphorm/frame_slot.h>
#include <transphorm/ISymbol.h>

#include <vector>
#include <cstdint>
#include <cstring>
#include <new>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>

// ============================================================================
// VReg-keyed container typedefs (shared across the IR and the CFG pipeline)
// ============================================================================
//
// Single source of truth for the heap-allocated container shapes that recur
// throughout regalloc + analyses + transforms. Lives with the instruction because
// they are shapes of a VReg, which every IR-touching file -- CFG or not -- already
// pulls in through this header.
//
// Naming is TYPE-DESCRIPTIVE, not role-descriptive : a `VRegToInt` could be
// a color map, a slot index, a priority, a next-use distance, etc. Use-site
// comments carry the semantic meaning ; the typedef carries the shape. This
// keeps mass renames mechanically safe -- nothing gets named `ColorMap` only
// to find half the uses are slot indices.
//
// Dense representations (BitVector / dense vector indexed by VReg) are much
// faster on the regalloc hot paths, so the VReg-keyed map typedefs below are
// std::vector<T> indexed by VReg: call sites use direct subscript +
// sentinel comparison (-1 / 0 for value typedefs, BitVector for VRegSet).
// VRegMap and VRegSet (inphorm/vreg_map.h) are the hash forms, for a few arbitrary
// vregs with no universe size known up front ; the colorer's dense BitVector sets
// are typed as BitVector explicitly.

// A short list of registers, almost always an instruction's operands: inline up to 8, so the
// per-instruction lists the passes build (getUses and its kin) do not allocate. Measured
// 2026-12-13: as a std::vector, getUses' lists alone were 1.8M of a -O2 compile's 23.9M
// allocations.
using VRegList       = SmallVector<VReg, 8>;
using VRegToInt      = std::vector<int>;       // index = VReg ; -1 = unset
using VRegToU32      = std::vector<uint32_t>;  // index = VReg ;  0 = unset
using VRegToColors   = std::vector<ColorSet>;  // index = VReg ; empty = unset
using VRegToVReg     = VRegMap<VReg>;  // NO_REG sentinel doesn't fit a default-zero vector cleanly
// A vector of vectors, not of VRegList: one per register, so inline storage would only bloat it.
using VRegToVRegList = std::vector<std::vector<VReg>>;  // index = VReg ; empty = unset

struct TypeInfo;
class TypeRegistry;
class CallableRegistry;
struct CallableInfo;

// Forward declarations
struct BasicBlock;
struct Function;
enum class AvxPred : uint8_t;   // inphorm/avx_predicate.h

// ReturnPoint - where to resume after a CALL. PURE STATIC IR metadata: the function,
// the block + instruction index after the call, and the static stack-cleanup byte count
// (all derived from the instruction's fixed position and static flags). It is therefore
// IDENTICAL across every execution, so it is computed ONCE at function finalization and
// stored in Function::returnPoints (program lifetime), NOT re-derived per ExecutionContext.
// Instruction::returnPoint below caches a pointer into that storage; the interpreter pushes
// it at CALL and pops it at RET. Living program-lifetime is what
// lets concurrent interpreters read the same immutable field without mutating shared IR.
struct ReturnPoint {
    Function* func = nullptr;    // Function to return to
    BasicBlock* block = nullptr; // Block containing the instruction after CALL
    size_t instrIdx = 0;         // Instruction index to resume at
    int32_t stackCleanup = 0;    // Shadow space + overflow cleanup bytes (0 if a separate ADD_RI manages it)
};

// ============================================================================
// Instruction Flags
// ============================================================================

// Storage type for the per-instruction flag bitset. Defined in
// inphorm/encoder_instruction.h as uint32_t (the low 8 bits are the
// encoder-visible region, bits 8+ are compiler-only). This file's
// `InstrFlags` enum extends the same bitset.
//   using InstrFlagBits = uint32_t;  // inphorm/encoder_instruction.h

enum InstrFlags : InstrFlagBits {
    FLAG_RESULT_FP      = 1 << 2,  // callResult/retValue is FP
    FLAG_TAIL_CALL      = 1 << 3,  // CALL can reuse current frame (TCO)

    // On a scalar load or store: the bytes it touches lie inside ONE element of a fixed
    // buffer `T<N>`, which IRGen indexed to form the address. An index outside `[0, N)` is
    // undefined behaviour (reference ch03, "Index range"), so wherever folding moves the
    // address's constants, the access stays inside some buffer of its object, and alias
    // analysis may separate it from that object's fields outside every buffer it could fit
    // (MemoryLocation::inBuffer). Opt-in like the TBAA tags: a pass that rebuilds an access
    // without it loses precision, never correctness.
    FLAG_IN_BUFFER      = 1 << 4,

    // Shadow space management
    FLAG_CALL_MANAGES_SHADOW = 1 << 5,  // CALL does SUB/ADD RSP for shadow space

    // Variadic calling convention (float args mirrored to GPR)
    FLAG_CALL_VARIADIC       = 1 << 6,

    // FLAG_SIGNED (bit 7) is defined in inphorm/encoder_instruction.h --
    // the encoder consumes it (predicate_matches picks MOVSX vs MOVZX
    // based on this bit). Mentioned here for the bit-allocation map
    // ONLY ; do NOT redeclare it -- a transphorm-side enumerator with the
    // same name shadows the inphorm constant and risks bit drift.
    //   // bit 7  : FLAG_SIGNED -- inphorm/encoder_instruction.h

    // COPY/MOV_RR only: this instruction is one member of a *parallel
    // copy* — a set of moves that execute "simultaneously" (phi-edge
    // copies and CSSA isolation copies emitted by SSA destruction; also
    // CC-lowering's param/arg register shuffles). copy_elim's
    // resolveAndEmit must sequence a run of these so that no move clobbers
    // a value another still needs (and break register cycles via a
    // scratch). Plain sequential IRGen COPYs do NOT carry this flag and
    // are emitted in order as written.
    FLAG_PARALLEL_COPY       = 1 << 8,
    // COPY/MOV_RR only: this instruction is the LAST member of its
    // parallel-move group. Used by copy_elim / copy_elim_ssa to break a
    // run between adjacent but independent PM groups (e.g., CC-lowering
    // param-marshal at function entry IMMEDIATELY followed by CC-
    // lowering arg-marshal before a CALL — without this marker, the run-
    // collector merges them into a fake cycle and the resolver mangles
    // the result by saving "garbage" register values to scratch). Every
    // emission site that produces a parallel-copy group (CssaIsolate,
    // PhiDestruct, CC-lowering's two halves) must set this on the last
    // copy of each group.
    FLAG_PM_LAST             = 1 << 9,
    // COPY only: this copy has already been placed in its final sequential
    // position by an earlier CopyEliminationSsa run (ssa_pipeline step 7b,
    // which resolves the SSA-destruction edge copies before CC-lowering adds
    // the call marshals). The shared post-pipeline CopyEliminationSsa run
    // must NOT re-collect it into a fresh parallel-move group: a resolved
    // accumulator move whose destination is an XMM param register (xmm0-3)
    // would otherwise be mistaken for a CC arg-marshal by the param-reg
    // heuristic and re-broken, corrupting the value and adding a phantom
    // spill slot.
    FLAG_PM_DONE             = 1 << 10,
    // CALL / CALL_INDIRECT only: this call's overflow arguments (5th+) have
    // already been lowered to outgoing-stack stores by the SSA pipeline's
    // pre-coloring pass (lowerCallOverflowArgsSsa). callArgs is trimmed to the
    // <=4 register args and numStackArgs is set. The post-pipeline CCLowering
    // must therefore NOT re-emit the overflow stores or recompute numStackArgs
    // (it would clobber it to 0); it only emits the register-arg COPYs. This
    // pre-lowering keeps a high-arity call from presenting an N-wide arg clique
    // to the chordal colourer (only <=4 register operands remain live at the
    // CALL).
    FLAG_CALL_OVERFLOW_LOWERED = 1 << 11,

    // #asm PAYLOAD instructions only (EncoderInstruction): the memory
    // operand names an #asm `local`, an `[rbp + offset]` that
    // rebaseAsmFrameLocal re-expresses against RSP in a frameless
    // function and then clears. A compiler Instruction never carries
    // it: its slot-form accesses say so with an OpndSlot operand, and
    // fromEncoder refuses a payload instruction still flagged.
    FLAG_FRAME_SLOT          = 1 << 12,

    // Marks a MOV_MR / MOVSD_MR / MOVSS_MR emitted by the SSA pipeline's
    // emitCalleeSavedSaveRestore as a prologue callee-save store. CC-
    // lowering's "skip past prologue saves" loop tests this flag to
    // place the param COPY *after* every legitimate save instead of
    // testing "rs1 is a callee-saved physreg" — that test false-
    // positives on a spilled-param store whose color happens to
    // be RBX/RSI/R12/.../XMM6+, leaving the COPY *after* the spill
    // (which then stores garbage). The matching restores in the
    // epilogue do NOT carry the flag — cc_lowering only walks the
    // prologue. Set in `emitCalleeSavedSaveRestore`; cleared nowhere
    // (it survives to interpreter/JIT but is ignored there).
    FLAG_PROLOGUE_SAVE       = 1 << 13,

    // MOV_MR / MOVSD_MR / MOVSS_MR only: a CC-lowering param-marshal home
    // store (spilled register param `MOV_MR [home], arrivalReg`, or a spilled
    // hidden-ret-ptr store). It is a SINK member of the entry param-marshal
    // parallel copy: it READS an arrival register and writes memory. copy_elim
    // collects it into the marshal's parallel-copy group (instead of flushing
    // the group) and emits it BEFORE the in-group register COPYs, so a register
    // param whose colour lands on a later param's arrival register cannot
    // clobber that register before this store reads it. A store writes only memory -- never a register -- so
    // it is never a source for any copy and ordering it ahead of the copies is
    // always safe (no cycle interaction). Set in cc_lowering's
    // lowerFunctionEntry; survives to interpreter/JIT but is ignored there.
    FLAG_PM_STORE            = 1 << 14,

    // MOV_RI only: this constant load was introduced by reverseLoops as the
    // per-outer-iteration IV reset of a reversed (count-down) inner loop.
    // It lives in the inner preheader and MUST execute on every outer
    // iteration. hoistRematChains would otherwise treat it as a
    // rematerializable root, hoist it to the outer preheader, and the IV
    // would only be reset once per outer-loop invocation -- breaking the
    // nested-counted shape (the second outer iter enters the inner with
    // the previous iter's leftover countdown, an infinite loop). Skipped
    // by remat's `isRematerializable` (and so by all rematerialization /
    // hoist consumers).
    FLAG_NO_HOIST            = 1 << 15,

    // MEMBER of a calling-convention / #asm marshal parallel-copy group, whose
    // final member carries FLAG_PM_LAST. Purely a GROUPING marker for the copy
    // resolver: it records where a group BEGINS, which FLAG_PM_LAST alone
    // cannot, so nothing has to infer the extent from register colours or by
    // scanning forward for a terminator. Either guess can sweep preceding
    // ordinary copies into the group, which are then resolved with
    // read-the-old-value semantics that invert a def-use chain into
    // `mov r9, r8; mov r8, rdx`.
    //
    // Deliberately NOT FLAG_PARALLEL_COPY, which additionally carries
    // INTERFERENCE meaning (ifrules::participatesInDeadDefEdges, the liveness
    // run scans). Reusing that flag here would suppress dead-def edges for the
    // #asm input marshal and let the allocator coalesce two values that must
    // stay distinct.
    FLAG_PM_MEMBER           = 1 << 16,

    // Loads only: LICM store promotion's PRELOAD, the load that seeds the
    // promoted register with the location's value before the loop.
    //
    // It sits at NCD(header, exits) precisely so it dominates the exit WRITEBACK
    // as well as the header -- otherwise a 0-iteration path reaches the writeback
    // with the register undefined and clobbers the location with garbage.
    // Dominating the exits means it must run even when the location was never
    // written before the loop, so it can legitimately read an UNINITIALISED frame
    // slot. That is sound: reading a stack slot cannot trap, and on the 0-trip
    // path the writeback stores back the very bytes the preload read, leaving the
    // location unchanged.
    //
    // The uninit-slot verifier reports exactly that shape as `uninit-slot-read`
    // (e.g. a preload that is the ONLY access left to its slot, its register
    // overwritten by the first instruction of the loop body). This flag marks the
    // read as deliberate so the check can skip it WITHOUT being weakened for
    // anything else. Set in doPromote; ignored by the interpreter and the JIT.
    // Bit 21, NOT 17: bit 17 is FLAG_CALL_DIRECT_REL32's, which inphorm's size predictor
    // reads as "a 5-byte direct call".
    FLAG_PROMO_PRELOAD       = 1u << 21,

    // CALL_R only : this is a direct call. emit_lower_runtime_ops's lower_call_direct emits a single CALL_R carrying the
    // callee's dispatch-table funcId in `imm` and this flag instead of the
    // 16-byte movabs/mov/call indirect trio. The JIT byte emitter
    // (jit_emitter_self.cpp) intercepts it BEFORE the encoder switch and
    // emits a 5-byte `E8 <rel32-placeholder>` direct call, recording a
    // JitSelfEmitResult::CallReloc{kind=Direct}. Pass 4 of compileAll
    // (patchDirectCalls) stamps the per-instance rel32 once every setEntry
    // is final. instr_emit_size (inphorm) hard-codes this bit to predict
    // 5 bytes so the pre-emit size passes (block_layout) agree. Set ONLY on
    // eligible (in-module, JIT-compiled-this-compileAll, in-rel32-range) targets.
    FLAG_CALL_DIRECT_REL32   = 1u << 17,

    // CALL_INDIRECT only: actor code. The funcId is
    // mapped to its charging version first -- the callable's `actorCharging`, or the JIT's /
    // image's id map built from it -- so a pointer, which holds the plain id, reaches the version
    // that charges reductions. Survives `.pmod` serialization with the flags word.
    FLAG_ACTOR_DISPATCH      = 1u << 18,

    // A CALL that expandDropsToCalls emitted in place of a DROP: the drop site in the
    // explicit form. A destructor CALL IRGen emitted itself (field teardown) is a
    // call, not a drop site, and does not carry it.
    // Bit 22, NOT 21: 21 is FLAG_PROMO_PRELOAD's.
    FLAG_DROP_CALL           = 1u << 22,

    // A conditional jump the transform that built it knows is rarely (UNLIKELY) or
    // usually (LIKELY) TAKEN: wide-scan's page check, which fails once per page per load.
    // Static prediction cannot see it (both edges stay in the loop, so no heuristic fires
    // and the branch rates 50/50, laying the rare path in line); BranchProbability honors
    // the mark first, as gcc honors __builtin_expect (PRED_BUILTIN_EXPECT) and the edge
    // probabilities its own transforms set. Two bits because a mark names the taken edge
    // and inverting a branch swaps which edge that is: invertJccInPlace swaps them.
    FLAG_BRANCH_UNLIKELY     = 1u << 23,
    FLAG_BRANCH_LIKELY       = 1u << 24,

    // On a SPILL: BeladySpill's store right after the value's def. A phi whose result is
    // stored this way is a MEMORY phi, which SpilledPhiLower routes through its slot. A
    // store without it is where a value leaves its register, and a phi stored only that
    // way stays a register phi -- however SSA reconstruction later renames or re-merges
    // it, which is why this is a mark and not a position.
    FLAG_STORE_AFTER_DEF     = 1u << 25,

    // On a scalar load or store: the source type IRGen accessed, for the type-based
    // alias rule (`strict-aliasing`). INT = a non-byte
    // integer or a pointer, FP = a float or double. OPT-IN: only a site that knows the
    // access is a value of that type tags it, so an untagged access (a struct copy, an
    // enum payload, a byte, a spill) may alias anything, and a pass that rebuilds an
    // access without carrying the tag loses an optimization, never correctness.
    FLAG_TBAA_INT            = 1u << 26,
    FLAG_TBAA_FP             = 1u << 27,

    // On an FMA_/FMS_ *_RRR pseudo: its addend (rs1) or first multiplicand (rs2) is a
    // single-use load placed immediately before it, so after allocation that register
    // dies here and emit2AddrConvert folds the load into the VFMADD/VFMSUB memory form.
    // (Pre-allocation the fused op cannot hold it: an indexed memory operand plus three
    // XMM sources is one register slot more than an Instruction has.)
    FLAG_FMA_LOAD_ADDEND     = 1u << 28,
    FLAG_FMA_LOAD_MUL        = 1u << 29,

    // On a load: it reads a const global's own bytes (the global, or an element of a const
    // buffer global; never memory reached through a pointer it holds, since const is shallow).
    // Nothing in its function writes those: every pointer to them is a pointer to const, and
    // only the lifecycle bodies write one, which mark no load (IRGen's writesConstGlobals_).
    // So no store or call aliases it (`const-globals-unwritten`). IRGen sets it where it knows the object; like the TBAA
    // tags it is opt-in, and a pass that rebuilds the load without it loses an optimization.
    FLAG_READS_CONST         = 1u << 31,

    // Produced by emitLowerRuntimeOps, which checks each lowering's registers itself
    // (lowering_clobber_check.h): the emitter's clobber audit leaves these to it, since a
    // lowering may write a register and restore it.
    FLAG_LOWERED             = 1u << 30,

    // On an FP add or subtract: Ssa::FpRecurrenceMark found it on a loop-carried chain of a
    // loop with too few chains to hide an FMA's latency, so FpContract leaves it unfused.
    // Decided once, on the loop as written, and carried by every copy and packed form of the
    // add, so a peeled, unrolled or vectorized copy rounds as the scalar one does.
    FLAG_FP_UNFUSED          = 1u << 0,

    // On a frame-slot `lea P,[rsp+C]`: LeaBaseFold found every read of P to be a mem op's
    // base or a MEM_COPY / MEM_ZERO address, which it cannot rebase until emitLowerRuntimeOps
    // expands them into moves. The emitter folds the lea after that expansion, and only on
    // this mark, so the fold keeps the opt level the pipeline ran it at.
    FLAG_FOLD_AFTER_LOWERING = 1u << 1,

    // Free: none.

    // FLAG_LOCK (bit 19) and FLAG_SETCC_BYTE (bit 20) are defined in
    // inphorm/encoder_instruction.h -- the encoder consumes them (encode_row emits the
    // 0xF0 LOCK prefix ahead of every other prefix; a SETcc with the second is emitted
    // without its widening MOVZX). Mentioned here for the bit-allocation map ONLY ;
    // do NOT redeclare them, for the same reason FLAG_SIGNED is not: a
    // transphorm-side enumerator with the same name shadows the inphorm
    // constant and risks bit drift.
    //   // bit 19 : FLAG_LOCK       -- inphorm/encoder_instruction.h
    //   // bit 20 : FLAG_SETCC_BYTE -- inphorm/encoder_instruction.h
};

// EVERY flag is one bit, and no two share it. The two sides allocate from one word by
// convention alone, so the map is checked where it is written. The list is by hand: a flag
// added above and not listed here is unchecked.
constexpr bool flagBitsAreDistinct() {
    constexpr InstrFlagBits all[] = {
        FLAG_RESULT_FP, FLAG_TAIL_CALL, FLAG_IN_BUFFER,
        FLAG_CALL_MANAGES_SHADOW, FLAG_CALL_VARIADIC, FLAG_SIGNED, FLAG_PARALLEL_COPY,
        FLAG_PM_LAST, FLAG_PM_DONE, FLAG_CALL_OVERFLOW_LOWERED, FLAG_FRAME_SLOT,
        FLAG_PROLOGUE_SAVE, FLAG_PM_STORE, FLAG_NO_HOIST, FLAG_PM_MEMBER,
        FLAG_PROMO_PRELOAD, FLAG_CALL_DIRECT_REL32, FLAG_LOCK, FLAG_SETCC_BYTE,
        FLAG_ACTOR_DISPATCH, FLAG_DROP_CALL, FLAG_BRANCH_UNLIKELY,
        FLAG_BRANCH_LIKELY, FLAG_STORE_AFTER_DEF, FLAG_TBAA_INT, FLAG_TBAA_FP,
        FLAG_FMA_LOAD_ADDEND, FLAG_FMA_LOAD_MUL, FLAG_READS_CONST, FLAG_LOWERED, FLAG_FP_UNFUSED,
        FLAG_FOLD_AFTER_LOWERING};
    InstrFlagBits seen = 0;
    for (InstrFlagBits f : all) {
        if (f == 0 || (f & (f - 1)) != 0 || (seen & f) != 0) return false;
        seen |= f;
    }
    return true;
}
static_assert(flagBitsAreDistinct(), "two instruction flags share a bit (see InstrFlags)");

// ============================================================================
// IR Instruction
// ============================================================================

// One entry in a SWITCH_BR's case table : a (caseValue, target-block) pair.
// IRGen-time constants for the dispatch tag are int64_t (the enum tag's
// underlying integer, or a constant from the source switch). The target is
// the case-body block reached when the tag equals caseValue.
struct SwitchCaseEntry {
    int64_t      caseValue;
    BasicBlock*  target;
};
using SwitchCaseVec = std::vector<SwitchCaseEntry>;

// A SWITCH_BR's targets: the default block and the per-value cases.
struct InstrSwitchData {
    BasicBlock*   defaultTarget = nullptr;
    SwitchCaseVec cases;
};

// An instruction's register list: a CALL's arguments, a PHI's inputs. One pointer wide.
using VRegArgs = ThinVector<VReg>;

using CallArgTypes = std::vector<const TypeInfo*>;

// What an op that names or makes a call carries beyond its registers (CALL, CALL_INDIRECT,
// TAIL_JMP, FUNC_ADDR, the calls they lower to), and a STACK_ALLOC's type and scope. One
// allocation the instruction owns: few instructions are calls, and inline these fields made
// every instruction carry them.
struct InstrCallData {
    // Resolved callable, filled once at load rather than per execution:
    // CALL / TAIL_JMP use it for direct dispatch, FUNC_ADDR for its funcId.
    // Populated by the Interpreter's clone-path resolution loop; deliberately
    // NOT serialized, so an op that arrives by another route falls back to
    // resolving by name.
    const CallableInfo* target = nullptr;
    const TypeInfo* returnType = nullptr;  // Return type of CALL (for DropElaboration)
    ReturnPoint* returnPoint = nullptr;    // The CALL's entry in Function::returnPoints
    int64_t allocScopeId = -1;             // Scope ID for allocation CALLs (for DropElaboration)
    CallArgTypes argTypes;                 // Type info (for intrinsics)
    ISymbol name;                          // the callee's qualified name
    VReg result = NO_REG;                  // virtual reg for call result
    uint32_t numStackArgs = 0;             // 8-byte stack-argument slots CC lowering placed (a by-value object takes several)
};

// ============================================================================
// The stored operand: the meanings behind the encoder's one `disp` field
// ============================================================================
// Each meaning is its own alternative, so reading one the instruction does not carry
// fails instead of reinterpreting the bits (a slot id read as a displacement).
// Base and index REGISTERS are not here: they stay in rd / rs1 / rs2 / rs3, which the
// allocator and every def/use walker rewrite uniformly.
//
// OpndAddr comes first and its zeros are the default: a memory op built without an
// explicit displacement means `[base]`, and `op` already says whether the instruction
// has a memory operand at all, so a separate "none" would only be a second spelling of
// the zero address.
struct OpndAddr {           // a register address: `seg:[base + index*scale + disp]`
    int32_t disp  = 0;
    int8_t  scale = 0;
    uint8_t seg   = 0;      // 0, or the segment-override prefix byte (0x64 FS, 0x65 GS)
    bool operator==(const OpndAddr&) const = default;
};
// A frame slot and a byte offset within it, with the base / index registers NO_REG.
// FrameFinalize (the last CFG transform) resolves each to a concrete [base + disp]
// OpndAddr per its FrameSlotKind, so the interpreter and the emitter never see one. Until
// then the slot is not an additive offset: an address fold works on the SlotAddr
// memOperand gives, never on the raw id.
struct OpndSlot {
    FrameSlotId slot;
    int32_t     offset = 0;
    bool operator==(const OpndSlot&) const = default;
};
struct OpndGlobal {         // GLOBAL_ADDR: the owning module and the module-local offset
    ISymbol module;         // sym::NO_MODULE for a script-local global
    int32_t offset = 0;
    bool operator==(const OpndGlobal&) const = default;
};
struct OpndTls {            // TLS_ADDR: the owning module and the offset in its TLS slice
    ISymbol module;
    int32_t offset = 0;
    bool operator==(const OpndTls&) const = default;
};
struct OpndRodata {         // RODATA_ADDR: offset in the rodata block, rebased at link
    int32_t offset = 0;
    bool operator==(const OpndRodata&) const = default;
};
struct OpndSpillSlot {      // SPILL, RELOAD
    int32_t slot = 0;
    bool operator==(const OpndSpillSlot&) const = default;
};
struct OpndDropType {       // DROP
    uint32_t typeId = 0;
    bool operator==(const OpndDropType&) const = default;
};
struct OpndMarker {         // STACK_ALLOC, CONSUME_SLOT: the owned slot's frame offset
    int32_t offset = 0;
    bool operator==(const OpndMarker&) const = default;
};
struct OpndFusedCmp {       // fused CMP_RI_Jcc: the compare immediate (imm is the target)
    int32_t imm = 0;
    bool operator==(const OpndFusedCmp&) const = default;
};
// ADDRESS FIXUPS. After emitLowerRuntimeOps, an instruction whose immediate or displacement
// is an address carries what it addresses as its operand, and the value bytes are a
// placeholder the emitter writes as zero and records as a fixup (fixup.h) -- the JIT
// resolves it at placement, an object writer turns it into a relocation. A MOV_RI may also
// carry OpndGlobal / OpndRodata, which then mean "the immediate is that global's / that
// rodata offset's address".
struct OpndTableEntry {     // MOV_RI imm64: &dispatch[funcId]
    uint32_t funcId = 0;
    // The leading movabs of the 16-byte indirect CALL sequence (mov r10, &table[id];
    // mov r10, [r10]; call r10), which the JIT's Pass 4 may rewrite to `call rel32`.
    // False for the tail-jmp and coroutine-yield sequences, which it must not.
    bool callSite = false;
    bool operator==(const OpndTableEntry&) const = default;
};
struct OpndTableBase {      // MOV_RI imm64: &dispatch[0]
    bool operator==(const OpndTableBase&) const = default;
};
struct OpndTlsSlot {        // MOV_RM seg:[disp32]: the TCB slot holding the TLS block pointer
    uint8_t seg = 0;        // the segment override (GS on Win64, FS on SysV)
    bool operator==(const OpndTlsSlot&) const = default;
};
// MOV_RI imm64: &phorm_tls_slot_disp_value, the runtime variable holding the TCB slot's
// displacement. An AOT image's TLS_ADDR loads the displacement through it, since the slot
// is reserved when the process runs, after the image's code was linked (tls_runtime.h).
// With `preempt` a PhormPreemptSlot, &phorm_preempt_slot_disp_value[preempt] instead: the
// image form of PREEMPT_CHECK reads its two slots' displacements the same way.
struct OpndTlsDisp {
    int8_t preempt = -1;
    bool operator==(const OpndTlsDisp&) const = default;
};
// MOV_RI imm32: the function's dispatch-table id (FUNC_ADDR's value). Not an address, but
// fixed only where the table is laid out: by the JIT at placement and the image by its own
// registry, while a static library's ids are settled at the final link.
struct OpndFuncId {
    uint32_t funcId = 0;
    bool operator==(const OpndFuncId&) const = default;
};
// MOV_RI imm64 / RIP LEA: &actorIds[0], the funcId -> charging-version funcId map an actor's
// CALL_INDIRECT indexes before the dispatch table (FLAG_ACTOR_DISPATCH).
struct OpndActorIds {
    bool operator==(const OpndActorIds&) const = default;
};
// RIP LEA: the entry that answers this thread's per-thread block in RAX, preserving every
// other register -- a shared library's, which reaches its TCB slot as a thread-local of its own
// (lower_tls_addr). With `preemptSlots`,
// the entry answering the address of this thread's preemption slots instead (PREEMPT_CHECK's
// shared-library form; tls_runtime.h's phorm_preempt_slots).
struct OpndTlsBlockFn {
    bool preemptSlots = false;
    bool operator==(const OpndTlsBlockFn&) const = default;
};
using InstrOperand = std::variant<OpndAddr, OpndSlot, OpndGlobal, OpndTls, OpndRodata,
                                  OpndSpillSlot, OpndDropType, OpndMarker, OpndFusedCmp,
                                  OpndTableEntry, OpndTableBase, OpndTlsSlot, OpndTlsDisp,
                                  OpndFuncId, OpndActorIds, OpndTlsBlockFn>;

// An Instruction holds the operand as its bytes and its alternative's index (InstrCore's
// operandKind) apart, since the variant's own index would cost it four bytes: InstrOperand is
// the form an operand is passed around in. Index 0 with zero bytes is the default OpndAddr.
constexpr size_t kOperandBytes = 8;
template <class T>
inline constexpr uint8_t kOperandKind = static_cast<uint8_t>(InstrOperand(std::in_place_type<T>).index());

// The last arm of an `if constexpr` chain in a std::visit: names every alternative, and an
// alternative added to the variant without an arm is a compile error, not a fallthrough.
template <class> inline constexpr bool kUnhandledAlternative = false;

// The value mask for an operand of `bytes` bytes (1..8): its low 8*bytes bits.
inline uint64_t lowBytesMask(int bytes) {
    return bytes >= 8 ? ~uint64_t(0) : (uint64_t(1) << (8 * bytes)) - 1;
}

// What an instruction's 8-byte detail slot holds. The ops divide into kinds that need at most
// one of these: a jump its block, a call its record, a load or store its field tag. From Call
// on, the slot is a record the instruction owns.
enum class InstrDetail : uint8_t {
    None, Block, RetValue, FieldTag, AsmPayload, DropType, Call, Switch
};
union InstrDetailSlot {
    uint64_t         bits = 0;
    BasicBlock*      block;
    VReg             retValue;
    uint32_t         fieldTag;
    int              asmPayload;
    const TypeInfo*  dropType;
    InstrCallData*   call;
    InstrSwitchData* switchData;
};

// PROTECTED inheritance, a sanctioned access-control exception: an Instruction must not
// convert implicitly to an InstrCore, or a function taking one could be handed a compiler
// instruction and read it without its address. The core's fields are re-exposed by name
// below, so `instr.rd` reads directly; a query that
// genuinely wants only the registers asks for `core()` explicitly, and the encoder gets an
// instruction only through toEncoder().
struct Instruction : protected InstrCore {
    using InstrCore::op;
    using InstrCore::rd;
    using InstrCore::rs1;
    using InstrCore::rs2;
    using InstrCore::rs3;
    using InstrCore::mask;
    using InstrCore::flags;
    using InstrCore::size;
    using InstrCore::evexBits;
    using InstrCore::imm;
    using InstrCore::xmmArgMask;
    using InstrCore::hasFlag;
    using InstrCore::setFlag;
    using InstrCore::clearFlag;

    // The operation width in bytes: an unset `size` is the full 8.
    uint8_t operandBytes() const { return size ? size : 8; }
    // A MOVX_RR's SOURCE width in bytes: its `size` names the source, and unset is 4.
    uint8_t extendSourceBytes() const { return size ? size : 4; }

    // The register-level view, for a query that reads only registers (operand
    // constraints, implicit operands).
    const InstrCore& core() const { return *this; }
    // The same, writable, for a rewrite that changes only registers -- re-pointing a
    // memory op's base or index (setMemBaseReg / setMemIndexReg). As explicit as the
    // read: the address stays behind the protected base either way.
    InstrCore& core();

    // What the encoder's disp / scale / segOverride spell, one alternative per meaning
    // (see InstrOperand). Read through memOperand and the named accessors
    // below; the few layout owners that touch it directly switch on the alternative.
    InstrOperand operand() const;
    void setOperand(const InstrOperand& o);
    template <class T>
    void setOperand(const T& v) {
        static_assert(sizeof(T) <= kOperandBytes && std::is_trivially_copyable_v<T>);
        std::memset(operandStorage_, 0, kOperandBytes);
        new (operandStorage_) T(v);
        operandKind = kOperandKind<T>;
    }
    // The operand as alternative T, null when it is another one.
    template <class T>
    const T* operandIf() const {
        return operandKind == kOperandKind<T> ? reinterpret_cast<const T*>(operandStorage_) : nullptr;
    }
    template <class T>
    T* operandIf() {
        return operandKind == kOperandKind<T> ? reinterpret_cast<T*>(operandStorage_) : nullptr;
    }
    template <class T>
    bool holdsOperand() const { return operandKind == kOperandKind<T>; }

    // =========================================================================
    // The detail slot: mutually-exclusive data, one kind per op
    // =========================================================================
    // Each getter answers its field's default when the slot holds another kind. A setter gives
    // the slot its kind, and THROWS when it already holds another: no op needs two, and one
    // that came to would lose the first silently. Setting a field to its default where the
    // slot does not hold it changes nothing.
    // (The encoder's `imm` lives in the base class ; this is a separate
    // 8-byte slot the compiler uses for branch/call destinations, so imm
    // never aliases these pointer types.)
    // A GLOBAL_ADDR's / TLS_ADDR's owning module is not here: it is half of the
    // address, so it lives in OpndGlobal / OpndTls beside the offset: one op reading
    // another op's member is then a throw rather than a wrong module.
    InstrDetail detail() const { return static_cast<InstrDetail>(detailKind); }

    // JMP, Jcc, BR; and a SWITCH_BR's DEFAULT block.
    BasicBlock* targetBlock() const {
        return detail() == InstrDetail::Block    ? slot_.block
               : detail() == InstrDetail::Switch ? slot_.switchData->defaultTarget
                                                 : nullptr;
    }
    void setTargetBlock(BasicBlock* target);

    // Multi-target dispatch table for SWITCH_BR (single-instruction switch
    // terminator). `targetBlock` holds the DEFAULT block ; switchCases holds
    // the per-value cases. Empty for every non-SWITCH_BR instruction.
    std::span<const SwitchCaseEntry> switchCases() const {
        if (detail() != InstrDetail::Switch) return {};
        return slot_.switchData->cases;
    }
    std::span<SwitchCaseEntry> switchCases() {
        if (detail() != InstrDetail::Switch) return {};
        return slot_.switchData->cases;
    }
    void setSwitchCases(SwitchCaseVec cases);

    // Virtual reg for a RETURN's value. The slot is null where there is none, for a pass that
    // rewrites registers in place.
    VReg retValue() const { return detail() == InstrDetail::RetValue ? slot_.retValue : NO_REG; }
    VReg* retValueSlot() { return detail() == InstrDetail::RetValue ? &slot_.retValue : nullptr; }
    const VReg* retValueSlot() const { return detail() == InstrDetail::RetValue ? &slot_.retValue : nullptr; }
    void setRetValue(VReg value);

    // On a load or store: which struct fields its bytes lie in (field_tag.h), 0 unknown.
    uint32_t fieldTag() const { return detail() == InstrDetail::FieldTag ? slot_.fieldTag : 0; }
    void setFieldTag(uint32_t tag);

    // For ASM_BLOCK only : index into the host Function's `asmBlockPayloads`
    // vector. -1 for every other op.
    int asmBlockPayloadIdx() const { return detail() == InstrDetail::AsmPayload ? slot_.asmPayload : -1; }
    void setAsmBlockPayloadIdx(int index);

    // The call record (InstrCallData says what each field is), null on an instruction without
    // one; needCallData gives it one.
    const InstrCallData* callData() const { return detail() == InstrDetail::Call ? slot_.call : nullptr; }
    InstrCallData& needCallData();

    const CallableInfo* callTarget() const { return callData() ? slot_.call->target : nullptr; }
    void setCallTarget(const CallableInfo* target);
    ISymbol funcName() const { return callData() ? slot_.call->name : ISymbol(); }
    void setFuncName(ISymbol name);
    const CallArgTypes& callArgTypes() const;
    void setCallArgTypes(CallArgTypes types);
    VReg callResult() const { return callData() ? slot_.call->result : NO_REG; }
    VReg* callResultSlot() { return callData() ? &slot_.call->result : nullptr; }
    void setCallResult(VReg result);
    uint32_t numStackArgs() const { return callData() ? slot_.call->numStackArgs : 0; }
    void setNumStackArgs(uint32_t count);
    int64_t allocScopeId() const { return callData() ? slot_.call->allocScopeId : -1; }
    void setAllocScopeId(int64_t scopeId);
    ReturnPoint* returnPoint() const { return callData() ? slot_.call->returnPoint : nullptr; }
    void setReturnPoint(ReturnPoint* point);
    // A call's return type; for a DROP, the type it drops (dropType, which throws when missing).
    const TypeInfo* callReturnType() const {
        return callData() ? slot_.call->returnType
               : detail() == InstrDetail::DropType ? slot_.dropType : nullptr;
    }
    void setCallReturnType(const TypeInfo* type);

    // The heap bytes behind this instruction: its argument list and its owned record.
    size_t heapBytes() const;

    // =========================================================================
    // Storage. Eight bytes each, through the accessors above except `callArgs`.
    // =========================================================================
    alignas(4) unsigned char operandStorage_[kOperandBytes] = {};
    InstrDetailSlot slot_;
    VRegArgs callArgs;              // Virtual registers for call arguments, a PHI's inputs

    // Total overflow bytes on stack including alignment pad.
    // Odd overflow PUSHes misalign RSP; CC lowering emits an extra PUSH to fix it.
    int64_t overflowBytes() const {
        int64_t pad = (numStackArgs() % 2) ? 8 : 0;
        return static_cast<int64_t>(numStackArgs()) * 8 + pad;
    }

    // Convenience accessors
    // Whether rd / rs1 is an XMM: what the op fixes (opshape::fixedRdClass / fixedRs1Class),
    // else the register's own file -- a COPY, a registry op. An op rewritten to an FP one
    // (MOV_MR -> MOVSS_MR) is then an FP one, with nothing to forget.
    bool isRdFP() const;
    bool isRsFP() const;
    bool isResultFP() const { return hasFlag(FLAG_RESULT_FP); }
    bool isTailCall() const { return hasFlag(FLAG_TAIL_CALL); }

    // FP operation if either dest or source uses FP registers
    bool isFPOp() const { return isRdFP() || isRsFP(); }

    // =========================================================================
    // Instruction Category Checks
    // =========================================================================

    // Predicates that enumerate a LIST of ops do NOT belong here: they live in
    // op_registry.h as free functions on the Op (isJumpOp / isCondJumpOp /
    // isBlockTerminator / endsBlockUnconditionally / isFusedJcc / ...), so each
    // list has one copy. The members here are the ones that cannot drift: a
    // single comparison (isReturn) or a flag read.

    bool isReturn() const {
        return op == Op::X86_RET;
    }

    // =========================================================================
    // The NON-ADDRESS operands
    // =========================================================================
    // Each has its own InstrOperand alternative. An accessor THROWS for an op that does
    // not carry that meaning, and a getter also for an operand holding another
    // alternative: reading one meaning as another (a slot id read as a displacement) is
    // the bug class they prevent.
    int32_t  spillSlot() const;                 // SPILL, RELOAD: the spill-slot number
    void     setSpillSlot(int32_t slot);
    uint32_t dropTypeId() const;                // DROP: the dropped value's type id
    void     setDropTypeId(uint32_t typeId);
    // DROP: the dropped type, which `Instr::drop` records. A DROP never reaches serialization
    // (expandDropsToCalls replaces every one before the backend), so none arrives with only
    // the id; throws when the type is missing.
    const TypeInfo* dropType() const;
    void     setDropType(const TypeInfo* type);
    int32_t  markerSlotOffset() const;          // STACK_ALLOC, CONSUME_SLOT: the owned slot
    void     setMarkerSlotOffset(int32_t offset);
    int32_t  fusedCmpImm() const;               // fused CMP_RI_Jcc: the compare immediate
    void     setFusedCmpImm(int32_t imm);

    // =========================================================================
    // Constructors
    // =========================================================================

    Instruction() = default;            // base initializes op=UNINIT, imm=0
    explicit Instruction(Op op_) {
        op = op_;                       // base member
    }
    // The core copied, with no memory operand -- fromEncoder's first step.
    explicit Instruction(const InstrCore& c) : InstrCore(c) {
        operandKind = 0;                // tags of what the core's owner held, not of ours
        detailKind = 0;
    }

    // A copy has its own record; a move takes it. The rest of a moved-from instruction reads as
    // it did, except its record and its argument list, which are gone.
    Instruction(const Instruction& other);
    Instruction(Instruction&& other) noexcept
        : InstrCore(other), slot_(other.slot_), callArgs(std::move(other.callArgs)) {
        std::memcpy(operandStorage_, other.operandStorage_, kOperandBytes);
        if (other.ownsRecord()) other.forgetRecord();
    }
    Instruction& operator=(const Instruction& other);
    Instruction& operator=(Instruction&& other) noexcept;
    ~Instruction() {
        if (ownsRecord()) deleteRecord();
    }
    bool ownsRecord() const { return detailKind >= static_cast<uint8_t>(InstrDetail::Call); }
    void forgetRecord() {
        slot_.bits = 0;
        detailKind = 0;
    }
    void deleteRecord();
};

// The layout every object must agree on, as InstrCore's (inphorm/encoder_instruction.h: why).
// Stated by size: a change to Instruction's own fields that moves one without changing the size
// must bump the string's revision by hand.
static_assert(sizeof(Instruction) == 64,
              "Instruction's layout changed: update its size AND its detect_mismatch string below");
#if defined(_MSC_VER)
#pragma detect_mismatch("phorm_layout_Instruction", "64 r1")
#endif

// Instruction storage for a block (BasicBlock::instructions) and any code that
// shuttles instruction lists. Plain std::vector ; kept as one typedef so a
// switch to an arena-backed allocator is a one-line change here plus whatever
// the compiler then flags, not an edit of every call site.
using InstrVec = std::vector<Instruction>;

// Drops every ins[i] whose dead[i] is set, keeping the rest in order: one pass. A pass
// that removes instructions marks them and calls this once per block; an `erase` per
// removal moves the block's tail each time, quadratic in a long block.
void eraseMarked(InstrVec& ins, const std::vector<char>& dead);

// Instructions to insert, each with the position it goes before.
using InstrInsertions = std::vector<std::pair<size_t, Instruction>>;

// Inserts each item before ins[pos] (pos == ins.size(): at the end), positions taken in the
// block as it was: one merge pass, where an `insert` per item is quadratic in a long block.
// Items come in non-decreasing pos; ones sharing a pos land in the order given. Throws on
// a pos past the end or out of order. With no items the block is left alone, storage included.
void insertAtPositions(InstrVec& ins, InstrInsertions& items);

// A 64-bit digest of an operand: its alternative and every field. For hashes only (payload
// keys, body hashes); equality compares the operands themselves.
uint64_t operandDigest(const InstrOperand& o);

// The operand as dump text (`disp=8 scale=4`, `slot=Local#3`, `spill=2`, ...). Never
// throws: the dumps and diagnostics that print it must not fail on the instruction they
// are reporting.
std::string operandText(const Instruction& in);

// The stored operand as alternative T. Holding another alternative THROWS, naming the
// instruction and `want` (what the caller expected it to carry).
[[noreturn]] void throwOperandMismatch(const Instruction& in, const char* want);
template <class T>
const T& operandAs(const Instruction& in, const char* want) {
    if (const T* p = in.operandIf<T>()) return *p;
    throwOperandMismatch(in, want);
}

// THE bridge from a compiler instruction to the encoder's: the core copied, the memory
// operand resolved to its physical displacement / scale / segment. Every emission, size
// prediction and encoder listing of a compiler instruction goes through here.
EncoderInstruction toEncoder(const Instruction& in);

// The encoder form of `core` with its memory operand unresolved: op, registers and width.
// Enough to pick a row by op and width (row_for_fixup) and read what the op decides alone
// (VEX or legacy, the default VEX.L), which IR still holding frame slots can ask too.
// toEncoder starts from it.
EncoderInstruction opAndWidthOf(const InstrCore& core);

// The reverse, for an #asm payload instruction (built at the encoder's level from user
// assembly) that the interpreter executes or a pass classifies with compiler machinery.
// A frame-local operand must already be rebased (rebaseAsmFrameLocal): the result is a
// plain register address.
Instruction fromEncoder(const EncoderInstruction& e);

// Does this instruction name a callable -- a CALL, a TAIL_JMP or a FUNC_ADDR? The ops
// callTargetOf reads; every scan for what a function references asks this first.
bool namesCallable(const Instruction& instr);

// The callable a CALL / TAIL_JMP / FUNC_ADDR names: callTarget where load or link set
// it, else its canonical name read back through resolveCallName. Null when neither does.
const CallableInfo* callTargetOf(const Instruction& instr, const CallableRegistry& callables);

// ============================================================================
// Instruction Factory Functions (Instr namespace)
// ============================================================================

namespace Instr {

    // === GPR Data Movement ===

    Instruction mov_rr(VReg rd, VReg rs);
    Instruction move_ownership(VReg rd, VReg rs);
    Instruction mov_ri(VReg rd, int64_t imm);

    // Qword load (8 bytes). The other overload below covers narrower
    // sized loads with optional sign-extension via the FLAG_SIGNED bit.
    Instruction mov_rm(VReg rd, VReg base, int32_t disp);

    // Qword load with SIB index : rd = [base + index*scale + disp].
    // `scale` must be 1, 2, 4, or 8. Used by the self-emitter to
    // decompose CALL_INDIRECT's dispatch-table lookup into table-driven
    // primitives.
    Instruction mov_rm(VReg rd, VReg base, VReg index,
                       uint8_t scale, int32_t disp);

    // Sized VALUE load: rd = extend([base + disp]) to 64 bits. size is 1, 2,
    // 4, or 8 ; isSigned selects sign- vs zero-extension. This is the smart
    // constructor for a typed sized load -- it builds the CORRECT x86
    // instruction for (size, isSigned), which is a pure function of those:
    //   size 1/2, or SIGNED size 4  -> MOVX_RM   (movzx / movsx / movsxd)
    //   UNSIGNED size 4, or size 8  -> MOV_RM    (mov r32 zero-extends ; mov
    //                                             r64 is the natural full load)
    // Named `load_rm` (not `mov_rm`) precisely because it can build EITHER op
    // -- the 3-arg `mov_rm` overloads below are the honest plain `MOV_RM`
    // qword constructor. This is the one chokepoint that decides plain-vs-
    // extend for normal codegen's sized loads ; a raw `#asm MOV al,[mem]`
    // (partial-register plain load) goes through a different path and stays
    // MOV_RM.
    Instruction load_rm(VReg rd, VReg base, int32_t disp,
                        uint8_t size, bool isSigned);

    // Qword store (8 bytes). For other widths use the sized overload.
    Instruction mov_mr(VReg base, int32_t disp, VReg src);

    // Sized store: [base + disp] = src. size must be 1, 2, 4, or 8.
    // No FLAG_SIGNED -- stores truncate the source to `size` bytes
    // regardless of signedness. For arbitrary widths use
    // IRGen::emitStore() which decomposes odd sizes into power-of-2
    // chunks.
    Instruction mov_mr(VReg base, int32_t disp, VReg src, uint8_t size);

    // Slot-variant factories: produce loads/stores/LEA that
    // refer to an abstract FrameSlotId rather than a concrete
    // `[base+disp]`. The base reg in the relevant operand position is
    // NO_REG and the operand is the OpndSlot until FrameFinalize
    // rewrites it. Definitions live in
    // `transphorm/frame_slot.cpp`.
    // Sized VALUE load from a frame slot -- the slot-form of load_rm : builds
    // MOVX_RM (extend) or MOV_RM (plain) per (size, isSigned), see load_rm.
    Instruction load_rm_slot(VReg rd, FrameSlotId slot, uint8_t size, bool isSigned);
    Instruction mov_mr_slot(FrameSlotId slot, VReg src, uint8_t size);
    // Store into a slot at a byte offset within it, with NO base register --
    // for filling a multi-eightbyte home from arrival registers before any
    // pointer to it exists. See the definition.
    Instruction mov_mr_slot_at(FrameSlotId slot, VReg src, uint8_t size,
                               int32_t byteOffset);
    // The LOAD mirror of the above: read from a byte offset WITHIN a slot with no base
    // register. Needed wherever one FIELD of a stack object is accessed without
    // materialising a pointer to the object -- LICM's store promotion preloads exactly
    // that shape. See the definition.
    Instruction load_rm_slot_at(VReg rd, FrameSlotId slot, uint8_t size, bool isSigned,
                                int32_t byteOffset);

    // === GPR Arithmetic ===
    //
    // 3-address SSA shape: rd is destination (def-only), rs1 is the first
    // source, rs2 is the second source for RR ops. For RI/unary ops the
    // single source is rs1. IRGen sets rs1 = rd at emission time so that
    // post-coalescing, the JIT can emit a 2-address x86 instruction; when
    // rd != rs1 (e.g. after register allocation splits a live range), the
    // JIT emits a MOV (or LEA for ADD) before the op.

    Instruction add_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction add_ri(VReg rd, VReg rs1, int64_t imm);
    Instruction sub_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction sub_ri(VReg rd, VReg rs1, int64_t imm);
    Instruction imul_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction imul_ri(VReg rd, VReg rs1, int64_t imm);
    Instruction idiv_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction imod_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction udiv_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction umod_rr(VReg rd, VReg rs1, VReg rs2);
    // rd = the high 64 bits of rs1 * rs2, signed / unsigned (size 8).
    Instruction smulh_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction umulh_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction neg_r(VReg rd, VReg rs1);
    Instruction inc_r(VReg rd, VReg rs1);
    Instruction dec_r(VReg rd, VReg rs1);

    // === Bitwise Operations ===

    Instruction and_ri(VReg rd, VReg rs1, int64_t imm);
    Instruction or_ri(VReg rd, VReg rs1, int64_t imm);
    Instruction and_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction or_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction xor_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction xor_ri(VReg rd, VReg rs1, int64_t imm);
    Instruction not_r(VReg rd, VReg rs1);
    Instruction shl_rr(VReg rd, VReg rs1, VReg rs2);
    // rd = src with bits from index[7:0] up cleared (BMI2 BZHI, 64-bit).
    Instruction bzhi_rr(VReg rd, VReg src, VReg index);
    Instruction shl_ri(VReg rd, VReg rs1, uint8_t imm);
    Instruction shr_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction shr_ri(VReg rd, VReg rs1, uint8_t imm);
    Instruction sar_rr(VReg rd, VReg rs1, VReg rs2);
    Instruction sar_ri(VReg rd, VReg rs1, uint8_t imm);

    // === Comparison ===

    Instruction cmp_rr(VReg rs1, VReg rs2);
    Instruction cmp_ri(VReg rs1, int64_t imm);
    Instruction test_rr(VReg rs1, VReg rs2);
    Instruction bt_rr(VReg base, VReg bit);   // 64-bit bit test: CF = bit `bit` of `base`
    Instruction bswap_r(VReg rd, VReg rs, uint8_t size);   // reverse the low `size` (4 or 8) bytes

    // === Set on Condition (SETcc) ===

    // SETcc semantics : write a single byte to the destination's low byte.
    // The IR `size = 1` tag is load-bearing for the inphorm encoder's
    // `build_rex` force-REX path : without it, a destination register whose
    // low3 bits land in [4,7] (RSP/RBP/RSI/RDI -> SPL/BPL/SIL/DIL) silently
    // mis-encodes as the legacy AH/CH/DH/BH high-byte form (no REX, same
    // opcode + ModRM rm field). The encoder table gates the force-REX check
    // on `i.size == 1` (see inphorm/encode_row.cpp), so these factories set it.
    Instruction sete_r(VReg rd);
    Instruction setne_r(VReg rd);
    Instruction setl_r(VReg rd);
    Instruction setle_r(VReg rd);
    Instruction setg_r(VReg rd);
    Instruction setge_r(VReg rd);
    Instruction setb_r(VReg rd);
    Instruction setbe_r(VReg rd);
    Instruction seta_r(VReg rd);
    Instruction setae_r(VReg rd);

    // === Address Computation ===

    Instruction lea_r(VReg rd, VReg base, int32_t disp);

    // The full SIB form, `rd = base + index*scale + disp`. LEA_R's operand
    // shape already declares rs2 as a GPR use plus a scale and a disp, and the
    // encoder reads the index out of rs2 (MemBasePos::Rs1), so this is the
    // same row.
    //
    // Reached as ARITHMETIC rather than addressing: it is how a reassociated
    // `base + t*4 + 6` becomes ONE instruction instead of shl + add + add.
    // Callers must check `scale` is 1/2/4/8 and that the flags LEA does not
    // set are dead, since the adds it replaces DO set them.
    Instruction lea_r_indexed(VReg rd, VReg base, VReg index,
                              int8_t scale, int32_t disp);

    // Slot-variant LEA: computes the address of a FrameSlotId
    // into rd; FrameFinalize rewrites to `lea rd, [resolved_base +
    // resolved_disp]`. Definition in `transphorm/frame_slot.cpp`.
    Instruction lea_r_slot(VReg rd, FrameSlotId slot);

    // globalModule is MANDATORY -- the resolver places a module-local disp with
    // base[globalModule], so a GLOBAL_ADDR without an owning identity resolves against the wrong block (the
    // consumer's own base) -> OOB / wrong global. Requiring it here makes "forgot the module" a compile
    // error, not a silent runtime fault. Own globals pass the compiling module's name (moduleName_); a dep
    // global its dep qualifier. A script/program's own globals pass an empty ISymbol (== NO_MODULE own base).
    Instruction global_addr(VReg rd, int32_t offset, ISymbol globalModule);

    // Address of a threadlocal in the CALLING thread's block. Mirrors
    // global_addr: tlsModule is mandatory for the same reason (the disp is
    // module-local, so an owner-less TLS_ADDR resolves against the wrong
    // module's slice of the block).
    Instruction tls_addr(VReg rd, int32_t offset, ISymbol tlsModule);

    Instruction rodata_addr(VReg rd, int32_t offset);

    // === XMM/FP Data Movement ===

    Instruction movsd_rr(VReg xd, VReg xs);
    Instruction movsd_rm(VReg xd, VReg base, int32_t disp);
    Instruction movsd_mr(VReg base, int32_t disp, VReg xs);
    Instruction movss_rr(VReg xd, VReg xs);

    // Dependency-breaking zero idiom `xorps xd, xd`. Both operands XMM; the
    // caller passes the same reg for xd and xs so the result is all-zero bits
    // (type-neutral: valid 0.0 as float or double). Inserted before a scalar
    // convert / sqrtsd whose low-lane write would otherwise carry a false dep
    // on the destination's prior value.
    Instruction xorps_rr(VReg xd, VReg xs);
    // Its VEX.128 twin `vxorps xd, xd, xd`, for code that must stay VEX-encoded.
    Instruction vxorps_zero(VReg xd);
    // The zero idiom before regalloc (fpZeroIdioms): a pure def of xd with rs1 (and rs2) unset,
    // so no pass sees a use of the register it defines; RegRewrite binds them to xd once xd is
    // physical. `vex` in a function holding 32-byte values, where it must clear the upper half.
    // InstrAccess::isUnboundFpZero recognizes it.
    Instruction fp_zero(VReg xd, bool vex);
    // An FP value's bits from a GPR: movq for 8 bytes, movd for 4 (an FP constant's lift).
    Instruction lift_xr(VReg xd, VReg gpr, uint8_t bytes);

    Instruction movss_rm(VReg xd, VReg base, int32_t disp);
    Instruction movss_mr(VReg base, int32_t disp, VReg xs);

    // All 128 bits, at a 16-byte-aligned address (faults otherwise): the
    // callee-saved XMM save / restore.
    Instruction movaps_rm(VReg xd, VReg base, int32_t disp);
    Instruction movaps_mr(VReg base, int32_t disp, VReg xs);
    // A callee-saved XMM restore (from a MOVAPS load factory, base or slot form)
    // as VEX.128 VMOVAPS when `vex`, unchanged otherwise. A function holding a
    // ymm value passes true: its restore runs ahead of the exit's vzeroupper,
    // where a legacy-SSE MOVAPS pays the SSE/AVX transition. Saves stay legacy:
    // they run clean, and the unwind verifier reads their encoding.
    Instruction xmm_csr_move(Instruction move, bool vex);

    // FP slot-variant factories. Same pattern as the GPR
    // load_rm_slot / mov_mr_slot: NO_REG base, an OpndSlot operand.
    // Definitions in `transphorm/frame_slot.cpp`.
    Instruction movsd_rm_slot(VReg xd, FrameSlotId slot);
    Instruction movss_rm_slot(VReg xd, FrameSlotId slot);
    Instruction movsd_mr_slot(FrameSlotId slot, VReg xs);
    Instruction movss_mr_slot(FrameSlotId slot, VReg xs);
    // A mask's reload from and spill to its 8-byte slot (KMOVQ k, m64 / m64, k).
    Instruction kmovq_rm_slot(VReg kd, FrameSlotId slot);
    Instruction kmovq_mr_slot(FrameSlotId slot, VReg ks);
    // A double (`bytes` 8) or float (4) at a byte offset WITHIN a slot, no base register:
    // the FP mirrors of load_rm_slot_at / mov_mr_slot_at. See the definition.
    Instruction fp_rm_slot_at(VReg xd, FrameSlotId slot, uint8_t bytes, int32_t byteOffset);
    Instruction fp_mr_slot_at(FrameSlotId slot, VReg xs, uint8_t bytes, int32_t byteOffset);
    Instruction movaps_rm_slot(VReg xd, FrameSlotId slot);
    Instruction movaps_mr_slot(FrameSlotId slot, VReg xs);
    // A vector value's spill / reload, unaligned: VMOVDQU at `bytes` 16 (VEX.128)
    // or 32 (VEX.256). Anything else throws.
    Instruction vec_rm_slot(VReg xd, FrameSlotId slot, uint8_t bytes);
    Instruction vec_mr_slot(FrameSlotId slot, VReg xs, uint8_t bytes);

    // === XMM/FP Arithmetic ===
    // 3-address SSA shape (same convention as GPR ops): rd is the
    // destination, rs1/rs2 are the two sources. IRGen emits with rs1 = xd.
    // The op is ADD/SUB/MUL/DIV, SD or SS.

    Instruction sse_rr(Op op, VReg xd, VReg xs1, VReg xs2);

    // SSE scalar (ADDSD_RM.. / ADDSS_RM..) with an immediate FP-constant operand,
    // lowered to a RIP-relative memory operand: `xd = xs1 OP imm`. The constant's
    // bit-pattern rides in `imm` (a float's zero-extended); there is NO source register for
    // it and NO base register (rs2 = NO_REG), so it costs ZERO registers in
    // either file. The JIT emits the constant as labeled data after the
    // function's code and references it `op xd, [Lc]` (RIP-relative,
    // co-located ⇒ always in range — clang folds FP constants exactly this
    // way); the interpreter reads `imm` directly. 3-address SSA shape: rd =
    // result, rs1 = the XMM first source; after coalescing rd == rs1 →
    // `addsd rd, [Lc]`. Both rd and rs1 are XMM. SUB/DIV: the constant is the
    // subtrahend/divisor.
    Instruction sse_fp_const_rm(Op op, VReg xd, VReg xs1, int64_t constBits);
    // xd = a `size`-byte vector of the pool constant `constBits` (a double's, or a float's in
    // the low 32 when !isDouble): VBROADCASTSD_RC / VBROADCASTSS_RC.
    Instruction vbroadcast_rc(bool isDouble, VReg xd, int64_t constBits, uint8_t size);
    // xd = the scalar pool constant `constBits` (a float's in the low 32 when !isDouble), the
    // upper lanes zero: VMOVSD_RC / VMOVSS_RC.
    Instruction fp_const_load(bool isDouble, VReg xd, int64_t constBits);

    // === XMM/FP Comparison ===

    Instruction ucomisd_rr(VReg xs1, VReg xs2);
    Instruction ucomiss_rr(VReg xs1, VReg xs2);
    // VCMPSD (isDouble) / VCMPSS: xd = the mask of `xs1 <pred> xs2`.
    Instruction vcmp_rrri(bool isDouble, VReg xd, VReg xs1, VReg xs2, AvxPred pred);
    // VBLENDVPD / VBLENDVPS: xd = mask ? xs2 : xs1 per lane (sign bit of each mask
    // lane); `size` 16 = VEX.128.
    Instruction vblendv_rr(Op op, VReg xd, VReg xs1, VReg xs2, VReg mask, uint8_t size);

    // === Conversion ===

    Instruction cvtsi2sd(VReg xd, VReg rs);
    Instruction cvtsi2ss(VReg xd, VReg rs);

    // 32-bit source variants. No REX.W on the CVT, so the source is
    // read as a 32-bit signed integer -- caller must ensure the value is
    // already in the low 32 bits with signed interpretation. Safe for
    // signed int32 sources (skips the MOVSXD that the r64 variant needs)
    // and for unsigned sources < 2^31 ; UNSAFE for u32 values >= 2^31 (the
    // high bit would be read as a sign bit). See genExprCastCore in
    // irgen_exprs.cpp for the routing.
    Instruction cvtsi2ss_r32(VReg xd, VReg rs);
    Instruction cvtsi2sd_r32(VReg xd, VReg rs);

    Instruction cvttsd2si(VReg rd, VReg xs);
    Instruction cvttss2si(VReg rd, VReg xs);
    Instruction cvtss2sd(VReg xd, VReg xs);
    Instruction cvtsd2ss(VReg xd, VReg xs);

    // === GPR <-> XMM Bitcast ===

    Instruction movd_xr(VReg xd, VReg rs);
    Instruction movd_rx(VReg rd, VReg xs);
    Instruction movq_xr(VReg xd, VReg rs);
    Instruction movq_rx(VReg rd, VReg xs);

    // === Opmask moves (KMOVQ, all 64 bits) ===

    Instruction kmovq_kr(VReg kd, VReg rs);
    Instruction kmovq_rk(VReg rd, VReg ks);
    Instruction kmovq_kk(VReg kd, VReg ks);
    // Mask logic (KANDQ / KANDNQ / KORQ / KXORQ; KNOTQ with rs2 NO_REG).
    Instruction k_rrr(Op op, VReg kd, VReg ks1, VReg ks2);
    // A mask shifted by `count` bits (KSHIFTRQ when `right`, KSHIFTLQ), zeros shifted in.
    Instruction kshiftq(bool right, VReg kd, VReg ks, int count);
    // The test of two masks' OR over `lanes` lanes (8: KORTESTB, 16: KORTESTW).
    Instruction kortest(int lanes, VReg ks1, VReg ks2);

    // === Conditional Jumps ===

    Instruction je(BasicBlock* target);
    Instruction jne(BasicBlock* target);
    Instruction jl(BasicBlock* target);
    Instruction jle(BasicBlock* target);
    Instruction jg(BasicBlock* target);
    Instruction jge(BasicBlock* target);
    Instruction jb(BasicBlock* target);
    Instruction jbe(BasicBlock* target);
    Instruction ja(BasicBlock* target);
    Instruction jae(BasicBlock* target);

    // === Control Flow ===

    Instruction jmp(BasicBlock* target);

    Instruction call(const CallableInfo* callable, VRegArgs args,
                     std::vector<const TypeInfo*> argTypes,
                     VReg result, bool resultIsFP, int64_t scopeId,
                     const TypeInfo* returnTypeOverride);

    // Call through function pointer (CALL_INDIRECT)
    // funcPtrReg: register containing the function pointer
    // args: virtual registers containing arguments
    // argTypes: type info for arguments
    // result: virtual register for result (NO_REG if void)
    // returnType: the callee's return type, as a direct call's callable gives it (a
    // SysV register-pair struct return defines a second register, which only it shows)
    Instruction call_indirect(VReg funcPtrReg, VRegArgs args,
                              std::vector<const TypeInfo*> argTypes,
                              VReg result, bool resultIsFP, const TypeInfo* returnType);

    // Call through register (CALL_R): `call rd`. The self-emitter uses
    // this to decompose CALL/CALL_INDIRECT into table-driven primitives.
    Instruction call_r(VReg target);

    // Indirect jump through register (JMP_R): `jmp rd` (FF /4). The CALL_R
    // sibling; the TCO tail-call lowering uses it for the indirect transfer
    // `mov r10,[table+id*8] ; jmp r10`.
    Instruction jmp_r(VReg target);

    // Get address of a named function (FUNC_ADDR)
    // funcName: name of the function (or mangled name for overloaded functions)
    // rd: destination register to store the function address
    // The callable's funcId as a value: its canonical name (qualifiedCallName) and the
    // callable itself as callTarget, as a CALL carries them.
    Instruction func_addr(const CallableInfo* callable, VReg rd);

    Instruction ret();
    Instruction ret(VReg value, bool isFP);

    // === SSA phi (transient) ===
    //
    // `inputs[i]` is the value flowing in from `block->predecessors[i]`.
    // Caller is responsible for keeping `inputs.size() ==
    // block->predecessors.size()` and for re-ordering when predecessors
    // are reordered. OpRegistry::PHI must NOT survive to module serialization;
    // ir_serialization asserts this.
    Instruction phi(VReg rd, VRegArgs inputs);

    // === SSA spill / reload (transient, in-process only) ===
    //
    // SPILL writes the live value in `rs` to abstract spill slot `slot`.
    // RELOAD reads abstract spill slot `slot` into `rd`. SpillLower lowers
    // both into MOV_MR / MOV_RM with concrete RBP-relative offsets after the
    // full frame layout is fixed. ir_serialization asserts that neither
    // survives to a module write.
    //
    // `slot` is just an integer ID assigned by the spiller; the mapping
    // slot-ID -> byte-offset isn't fixed until the spill region is stitched
    // into the final frame layout.
    // The register's own file decides whether SpillLower emits MOVSD_MR / MOVSD_RM
    // or the GPR MOV_MR / MOV_RM; RegRewrite keeps it when the operand becomes physical.
    // `size` is left 0: SpillLower emits both the store and the load at a flat
    // 8 bytes. It cannot simply be narrowed to the value's real width: slot
    // COLORING later overlays unrelated values onto one slot, so the slot's width
    // is the max over its occupants and comes back to 8.
    Instruction spill(VReg rs, int32_t slot);
    Instruction reload(VReg rd, int32_t slot);

    // === Special ===

    Instruction alloc_locals(size_t stackSize);
    Instruction copy(VReg rd, VReg rs);
    // A lowered register move: an XMM move stays a COPY, a GPR one is MOV_RR.
    Instruction reg_move(VReg rd, VReg rs, bool isXmm);
    // A compile-time-sized byte copy, `bytes` from [src] to [dst], lowered inline by tier.
    // `scratch` is the tier's temp (copyTierScratchBytes; NO_REG for none), GPR or XMM.
    Instruction mem_copy(VReg scratch, VReg dst, VReg src, size_t bytes);
    // A compile-time-sized zero fill of `bytes` at [dst]; `scratch` as mem_copy's
    // (zeroTierScratchBytes).
    Instruction mem_zero(VReg scratch, VReg dst, size_t bytes);
    Instruction nop();


    // === Super-Instructions (emitted by super_instr_fuse on the interpreter
    // === dispatch path). The Op values are runtime-registered -- the
    // === factories read `OpRegistry` static members populated by
    // === `initOpRegistry()` at Runtime construction. Each call evaluates a
    // === runtime load; not constexpr-eligible.
    Instruction enter_frame();
    Instruction leave_frame();

    Instruction cmp_ri_jcc(Op fusedOp, VReg rs1, int32_t imm, BasicBlock* target);
    Instruction test_rr_jcc(Op fusedOp, VReg rs1, VReg rs2, BasicBlock* target);
    // DROP of the value of `type` in `reg` (a handle's value, or a composite's address).
    // `traceSlot` is the owning slot for the runtime drop trace, 0 when there is none.
    Instruction drop(VReg reg, const TypeInfo* type, int64_t traceSlot);

    // Mark a stack slot as needing DROP at scope exit (for structs with destructors).
    // DE creates a TrackedAllocation from this; the interpreter never executes it.
    Instruction stack_alloc(int32_t stackOffset, int64_t scopeId, const TypeInfo* type);

    // Mark a STACK_ALLOC'd slot as consumed. Drop elaboration will NOT emit
    // a DROP for this slot at scope exit. Use this at any site where IRGen
    // transfers ownership of a tracked slot's contents to another owner
    // (memcpy into an enclosing struct field, into an enum payload, into a
    // caller via hidden-return pointer, etc.) so DE no longer has to infer
    // transfers from memcpy patterns. Never executed by the interpreter.
    Instruction consume_slot(int32_t stackOffset);
    Instruction scope_begin(int64_t scopeId);
    Instruction scope_end(int64_t scopeId);

    // === Coroutine Instructions ===

    Instruction coro_yield(VReg rs);

    // === Stack Operations ===

    Instruction push_r(VReg rs);
    Instruction pop_r(VReg rd);

    // === Debug: Bounds Check ===
    // Checks that index (rs1) < count (imm). Traps if out of bounds.
    Instruction debug_bounds_check(VReg indexReg, int64_t count);

} // namespace Instr
