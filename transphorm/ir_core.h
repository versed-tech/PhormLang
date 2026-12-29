#pragma once

// ============================================================================
// IR Core Structures - BasicBlock and Function
// ============================================================================
//
// This file contains the core IR structures:
// - BasicBlock: A sequence of instructions with control flow edges
// - Function: A callable with parameters, blocks, and frame layout
// - IR: The complete program representation
//
// Both IRGen and IRGen use these structures.

#include <inphorm/abi_arg.h>    // x64::AbiArgPlacement (Function::paramArrivals, by value)
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg_map.h>

#include <platphorm/flat_map.h>

#include <transphorm/basic_block.h>
#include <transphorm/frame_slot.h>
#include <transphorm/freeze_reloc.h>   // FreezeReloc — shared with irgen.h / callable_registry.h
#include <transphorm/ir_instruction.h>
#include <transphorm/ISymbol.h>
#include <transphorm/node_list.h>

#include <atomic>   // Function::returnPointsBuilt publishes stamps across threads
#include <memory>
#include <vector>
#include <deque>
#include <unordered_set>
#include <utility>

// Forward declarations
struct BodyCalls;         // body_calls.h -- a Function keeps its final body's
struct CallableInfo;
struct TypeInfo;        // type_info.h -- held only by pointer
class TypeRegistry;
class CallableRegistry;
struct CompileContext;    // compile_context.h -- IR holds it by reference
struct ConstRowBuilder;   // const_row_builder.h -- IR owns them
struct PurityBodySummary; // purity_analysis.cpp -- a Function keeps its final body's

// ============================================================================
// FunctionKind - bitmask classifying a Function's role
// ============================================================================
//
// Bitmask so kinds compose: a coroutine literal is both Coroutine and
// Closure (captures via __env). Use the bitwise operators below to
// combine and test.
// `Regular` is the absence of any flag (kind == Regular means "plain
// function" — no special body kind).
//
// Add new flags as more body kinds need distinct treatment.

enum class FunctionKind : uint16_t {
    Regular   = 0,
    Actor     = 1 << 0,  // actor foo() { ... }
    Coroutine = 1 << 1,  // coroutine() { ... } literal
    // 1 << 2 is unused.
    Lambda    = 1 << 3,  // lambda() -> T { ... } literal
    Closure   = 1 << 4,  // closure() -> T { ... } literal (captures via __env)
    FrameDtor = 1 << 5,  // synthesized __frame_dtor_<body>
};

constexpr FunctionKind operator|(FunctionKind a, FunctionKind b) {
    return static_cast<FunctionKind>(
        static_cast<uint16_t>(a) | static_cast<uint16_t>(b));
}

constexpr FunctionKind operator&(FunctionKind a, FunctionKind b) {
    return static_cast<FunctionKind>(
        static_cast<uint16_t>(a) & static_cast<uint16_t>(b));
}

constexpr FunctionKind& operator|=(FunctionKind& a, FunctionKind b) {
    a = a | b;
    return a;
}

constexpr bool hasKind(FunctionKind kind, FunctionKind flag) {
    return (kind & flag) != FunctionKind::Regular;
}

// ============================================================================
// Inline-asm payload. One per ASM_BLOCK IR
// instruction, stored on the host Function's `asmBlockPayloads` side
// table and referenced by `instr.asmBlockPayloadIdx`. It holds the
// constraint bookkeeping (per-class def/use masks, parallel vreg / phys
// arrays for marshal-MOV synthesis) + the pre-decoded inner instructions
// the emitter walks.
//
// `inputVregs*` / `inputPhys*` are parallel arrays : `inputVregsGPR[i]`
// is the vreg whose allocated physreg the marshal MOVs into `inputPhysGPR[i]`
// before the block. Same shape for outputs in reverse. XMM-class
// inputs / outputs go in the matching *XMM vectors.
//
// `clobberMask{GPR,XMM}` is the EFFECTIVE clobber set : user-declared
// clobbers union the derived ones. `inputMask` / `outputMask`
// are the bit-positions of phys regs surfaced as constraints. Liveness
// reads (inputMask union outputMask union clobberMask) as the block's
// def set ; regalloc forces spills for any other vreg colored to a bit
// in that set across the block.

struct Function;
struct Instruction;

// Compute a function's program-lifetime CALL return points ONCE and stamp each CALL's
// instr.returnPoint into Function::returnPoints. Idempotent (no-op if returnPointsBuilt).
// Called at the end of pipelineOneFunction (single-threaded for this body, before publish),
// so by the time the body is shared no execution needs to write returnPoint on it. Defined
// in interpreter.cpp (needs the CALL opcode + call-flag helpers).
void buildFunctionReturnPoints(Function& func);

// ASM_BLOCK's byte size = sum of its inner instructions' sizes.
// `inphorm::instr_emit_size(EncoderInstruction)` can't reach this
// (layered below transphorm, only sees a bare EncoderInstruction), so
// inphorm throws for ASM_BLOCK and its consumers (jit_emitter_self.cpp
// kTraceInstrSize, emit_jcc_shorten.cpp x3, block_layout.cpp) detect
// ASM_BLOCK first and route through this helper.
size_t asmBlockEmitSize(const Function& fn, const Instruction& instr);

// Predicted byte length of one compiler instruction: 0 for a SKIP pseudo-op (its operand
// -- a spill slot, a drop type, a slot marker -- has no encoder form and none is built),
// the payload sum for an ASM_BLOCK, else the encoder's prediction for its toEncoder form.
size_t irEmitSize(const Function& fn, const Instruction& instr);

// Per-block-local-label 32-byte-align budgets for loops written INSIDE an #asm
// block. BlockLayout aligns CFG loop headers (block->alignLoopHeader), but a
// loop hand-written inside an #asm block is invisible to it -- the whole block
// is one opaque ASM_BLOCK CFG node -- so its back-edge target never gets padded
// (rust/LLVM aligns the same loop head). A block-local label that is defined at
// an earlier payload position than a jump referencing it is a back-edge target
// (loop head). Returns a vector indexed by block-local label index : 0 = not a
// loop head ; else the `mb.align(32, budget)` pad allowance (size-gated adaptive
// budget, mirroring the CFG loop-align schedule). Empty / all-zero when
// kLoopAlign is off. Used by BOTH the JIT emitter (to apply the pad at emit
// time, so it fires for pmod-loaded modules) AND asmBlockEmitSize (to over-count
// the pad so the outer jcc-shortener stays conservative). `fn` is needed for the
// frameless `local`-slot rebase that affects inner-instruction byte sizes.
struct AsmBlockPayload;   // defined below
std::vector<uint8_t> asmLoopAlignBudgets(const Function& fn, const AsmBlockPayload& pl);

// #asm `local` frame-slot rebase, shared by asmBlockEmitSize (size
// prediction) and the JIT emitter (byte emission) so both agree on the
// resolved slot form. IRGen bakes a `local` slot as `[rbp + offset]` with
// FLAG_FRAME_SLOT set -- correct for the interpreter and for framed JIT
// functions. When `fn` omits the frame pointer (O1+ frameless) RBP is an
// ordinary allocatable register, so this rewrites the baked base to
// `[rsp + stackSize + offset]`, mirroring FrameFinalize::rewriteRbpRelative
// for the normal (non-#asm) slots that pass through the CFG. Framed
// functions keep `[rbp + offset]`. Either way FLAG_FRAME_SLOT is cleared,
// so the call is idempotent. Operates on a caller-owned copy -- the payload
// instruction itself stays baked-RBP for the interpreter.
void rebaseAsmFrameLocal(EncoderInstruction& e, const Function& fn);

// One memread / memwrite range declared on an `#asm` block.
// baseVreg is the IR vreg holding the base pointer (materialized by
// genAsmBlock via genExpr on the AST-side valueExpr) ; byteCount is
// the declared width in bytes. MemorySSA reads these to synthesize
// precise Def / Use records for the block instead of the opaque
// wildcard-clobber fallback.
struct AsmMemRange {
    int     baseVreg = -1;
    int64_t byteCount = 0;
};

struct AsmBlockPayload {
    // The registers the block's in() / out() / clobber() constraints name, of every file.
    PhysRegSet inputs{};
    PhysRegSet outputs{};
    PhysRegSet clobbers{};
    bool     clobberFlags     = false;   // RFLAGS
    // `#asm pin ...` was used. Enables a post-copy-elim verifier that
    // walks the marshal COPYs around each pin-mode block and throws
    // if any survived -- giving the user the "0 marshal MOVs at the
    // boundary OR clean error" contract instead of the shim-mode
    // best-effort coalesce.
    bool     isPinMode        = false;
    // `clobber(memory)`: the block may read and write any memory. MemorySSA makes it a wildcard
    // Def whatever its instructions or declared ranges say, so no access is moved, merged or
    // forwarded across it -- the compiler half of an ordered atomic (the hardware half is the
    // instruction in the body, or nothing at all for an x86 acquire load).
    bool     clobbersMemory   = false;

    std::vector<int>     inputVregsGPR;
    std::vector<uint8_t> inputPhysGPR;     // 0..15
    std::vector<int>     inputVregsXMM;
    std::vector<uint8_t> inputPhysXMM;
    std::vector<int>     outputVregsGPR;
    std::vector<uint8_t> outputPhysGPR;
    // DECLARED WIDTH of each GPR output's named register, in bytes: `out(dl, r)` is 1, `out(eax,
    // n)` is 4, `out(rax, p)` is 8. Load-bearing, not informational. The marshal-out move reads
    // the named register, and reading the 64-bit PARENT of a narrow output is a miscompile: `setc
    // dl` writes ONE byte and leaves the upper 56 bits of RDX holding whatever was there before
    // the block, so a full-width read returns that stale value with the flag ORed into bit 0.
    // E.g. regex_native's `bit_test` (`out(dl, r)`) inlined into a class-scan loop can have the
    // BITMAP POINTER live in RDX immediately before the block, so the bool reads back as
    // permanently true and every character class matches every byte. See emitOutputCopy in
    // irgen_stmts.cpp for the widening this drives.
    std::vector<uint8_t> outputWidthGPR;
    std::vector<int>     outputVregsXMM;
    std::vector<uint8_t> outputPhysXMM;

    // The registers the block takes from every value live across it: its in / out / clobber
    // pins. One expression for the colourer's forbid, the spiller's budgets and the
    // loop-rotation pressure count.
    PhysRegSet pinned() const { return inputs | outputs | clobbers; }
    // The registers the block writes: its outputs and clobbers.
    PhysRegSet written() const { return outputs | clobbers; }

    // PHORM_VERIFY only (phorm_verify::captureAsmEqualInputs, on the SSA the allocator
    // receives): the input-pin pairs whose marshalled values have ONE SSA origin -- `f(x, x)`,
    // or one constant's copies after inlining. Two pins holding one value after allocation is
    // a miscompile only when they held two values before it; these pairs legitimately do.
    // Serialized, so a .pmod's final-IR check agrees. Each entry is
    // (isXmm << 16) | (phys_a << 8) | phys_b with phys_a < phys_b.
    std::vector<uint32_t> equalInputPinPairs;

    // Declared memory-access ranges. Empty vectors keep the
    // wildcard-clobber behavior (see memory_ssa.cpp isAsmBlockOpaque).
    std::vector<AsmMemRange> memReadRanges;
    std::vector<AsmMemRange> memWriteRanges;

    // Pre-decoded inner instructions for the emit walk. EncoderInstruction
    // is the lean inphorm-side view (op + reg fields + size + flags) that
    // emit_synth consumes. Built by IRGen from the AST's AsmInstr list.
    std::vector<EncoderInstruction> instructions;

    // The functions the block names (`CALL f` / `JMP f`), by NAME: the inner instruction's index
    // and the callee's qualifiedCallName. IRGen also writes the callee's dispatch id into that
    // instruction's `imm`, a number that means something only in the registry it came from: a
    // body linked into another Runtime rebinds `imm` from the name (IRGen::cloneAndLink), and
    // every reference walk finds the callee here (namedCallees), so a module-internal callee's
    // body is written and served like any other call's.
    std::vector<std::pair<uint32_t, ISymbol>> callees;
};

// Process-wide live count of IR Functions, for `mem-report`. A member rather than
// code in Function's constructors, so every way a Function comes to exist (the
// constructor, clone, a copy) counts without each path having to remember to.
struct LiveFunctionTally {
    LiveFunctionTally();
    LiveFunctionTally(const LiveFunctionTally&);
    LiveFunctionTally& operator=(const LiveFunctionTally&) { return *this; }
    ~LiveFunctionTally();
    static int64_t live();
};

// The key a Function's backend job is registered, stolen and awaited under
// (WorkStealingPool::registerKeyed / stealJobFor, a SpecEntry's producerKey): unique for the
// process, and fresh for every Function however it comes to exist, a copy included (a copy is
// another function). Not the Function's ADDRESS, which a later function reuses once the
// first is freed: a steal for the new function's key would find the old function's finished
// job, wait on it and return with the new body never built -- "function body not linked".
struct FunctionJobKey {
    uint64_t value;
    FunctionJobKey();
    FunctionJobKey(const FunctionJobKey&);
    FunctionJobKey& operator=(const FunctionJobKey&) { return *this; }
};

// ============================================================================
// Function - A callable with parameters, blocks, and frame layout
// ============================================================================

struct Function {
    LiveFunctionTally liveTally_;
    FunctionJobKey jobKey;
    ISymbol name;
    // The name the source declared it by (a constructor's is its type's base name).
    // Empty for a body the compiler synthesized with no declaration.
    ISymbol declaredName;
    const TypeInfo* returnType;
    std::vector<std::pair<ISymbol, const TypeInfo*>> params;
    std::vector<std::unique_ptr<BasicBlock>> blocks;
    BasicBlock* entryBlock = nullptr;
    // The entry: `entryBlock` when set, else blocks[0].
    BasicBlock* entryOrFirst() const;

    // A destructor's body expanded once for this function's DROP sites,
    // keyed by the destructor a DROP calls. IRGen builds it; expandDropsToCalls splices a
    // renamed copy in place of the CALL and then clears the map. Never in `blocks`, so no
    // pass sees it. blocks[0] is the entry, `tail` is unterminated, `thisReg` the receiver.
    // `loopOnly`: priced as the inliner prices a hot-only callee, so spliced only at a DROP
    // inside a loop.
    struct DropTemplate {
        std::vector<std::unique_ptr<BasicBlock>> blocks;
        BasicBlock* tail = nullptr;
        VReg thisReg = NO_REG;
        bool loopOnly = false;
    };
    FlatMap<const CallableInfo*, DropTemplate> dropTemplates;
    // The callable a DROP in this body calls, keyed by the destructor it would otherwise call
    // (TypeInfo::destructor_). The actor split records it for actor code, whose drops call a
    // destructor's charging version as its calls do; expandDropsToCalls reads it. A destructor
    // with no entry is called as itself.
    FlatMap<const CallableInfo*, CallableInfo*> dropCallees;

    // Link to unified callable metadata (operators + functions)
    CallableInfo* callable = nullptr;

    // Link this body to `ci` and name it by it: a linked function's name is
    // qualifiedCallName(ci), the one spelling the IR, pmods and every table use.
    void bindCallable(CallableInfo* ci);
    // The mangled half of the (module, mangled) identity: the callable's; for an unlinked
    // body, its canonical name read back (a lifecycle function's is already bare).
    ISymbol mangledName() const;

    // Frame layout information (for interpreter and code generation)
    size_t frameNumRegisters = 0;
    size_t stackSize = 0;        // Local variable stack space

    // The high-water mark of minted vreg names: ONE PAST the last id handed out.
    //
    // THE ONLY `private:` IN THIS CODEBASE, and deliberate: the house rule is no access
    // control, but a convention cannot stop this misuse. A site spelling
    // `frameMaxValueId + 1` and using the result as a fresh NAME emits `mov rsp, 4096`:
    // the field reads 0 for a leaf whose parameters already sit at vregs 16/17, so the
    // "fresh" name comes out as 4, and virtuals share ONE INDEX SPACE with physregs --
    // vreg 4 IS RSP.
    //
    // So the WRITE is unreachable except through the mint (`takeVReg`, and the seed of
    // `VRegMinter`), and the field
    // cannot be read as a bare number at all. That is what LLVM has structurally -- MRI
    // owns the numbering, so there is no second field to keep in step.
    //
    // `friend` rather than a public setter: a setter would be exactly the spellable
    // wrong thing again.
private:
    size_t frameMaxValueId_ = 0;   // one past the last minted id
    // Whether frameMaxValueId_ is one past EVERY name the function holds (its instructions in
    // any block, reachable or not, and its per-name tables), so that a minter seeds from it
    // without scanning the function. The first VRegMinter over the function counts once and
    // sets it; every later mint keeps it, since only a minter creates a name. Under
    // PHORM_VERIFY each minter counts again and throws on a name above it.
    bool vregWatermarkExact_ = false;
    // The type of every virtual register the function holds, as the mint recorded it: entry i
    // is register kFirstVirtualReg + i, so the table ends exactly at the watermark (the two
    // move together, which is why it is in here). Replaces the XMM-membership set and the
    // width map that could disagree.
    std::vector<VReg> vregTypes_;
    // The entry of virtual register `v`; throws for a physical register or a number nothing minted.
    VReg& typeEntry(VReg v);
    // Raises the watermark to `n` (a register number one past the highest held), giving each
    // newly covered number an entry of unknown type: a name found in the IR, not minted.
    void raiseWatermark(size_t n);
    // The next number, its table entry made: what every mint below builds on.
    VReg takeVReg();
    friend class VRegMinter;

public:
    // Per-vreg array length, for `region_map` / `vreg_audit` sizing their universe.
    // Deliberately `+ 1`: that is the slack those readers have always allocated, and
    // this must not silently change it.
    [[nodiscard]] size_t vregTableSize() const { return frameMaxValueId_ + 1; }

    // For traces and for the minter's own seed comparison. Named so that using it to
    // DERIVE a name is a visible, greppable act rather than an accident.
    [[nodiscard]] size_t vregWatermark() const { return frameMaxValueId_; }

    // THE mints: the one place a register number is handed out,
    // the watermark advanced and the register's type recorded -- once, for good: a register's
    // type never changes after its mint, and each mint returns the register AS RECORDED, so
    // every operand built from it carries its type. VRegMinter mints through these after
    // seeding the watermark from a full count; a body built from scratch (a test) calls them
    // directly, minting every register it names. A body that names a register it did not
    // mint is caught by VRegMinter's count under PHORM_VERIFY.
    //
    // A new register of file `cls`, `bytes` wide (0 = unknown), recorded exactly as given:
    // the one mint the typed forms below build on (IRGen's raw XMM chunk uses it directly).
    [[nodiscard]] VReg mint(RegCls cls, uint8_t bytes, bool isSigned);
    // A new GPR value of `bytes` (1/2/4/8), sign-extended in the register when isSigned.
    // Normalized as IRGen always minted: only 1/2/4/8 are encodable (0 or above 8 is 8), and
    // at the full register width there is nothing above the value to sign-extend.
    [[nodiscard]] VReg mintGpr(uint8_t bytes, bool isSigned);
    // A new scalar FP value in the XMM file: 4 (float) or 8 (double) bytes.
    [[nodiscard]] VReg mintXmm(uint8_t bytes);
    // A new VECTOR value: XMM file, 16 (xmm) or 32 (ymm) bytes, anything else throws.
    // Raises `vectorBytes`, which is what makes the backend treat this function's XMM
    // registers as vectors -- an unknown-width XMM spill taking the full width, and at 32
    // the 256-bit copies and `vzeroupper`.
    [[nodiscard]] VReg mintVector(uint8_t bytes);
    // A new mask value (an AVX-512 opmask, k1..k7 once allocated): 8 bytes, the width its
    // moves, spills and reloads (KMOVQ) take.
    [[nodiscard]] VReg mintMask();
    // A fresh NAME for `orig`'s value: its file, width and signedness (LLVM's
    // `createVirtualRegister(MRI.getRegClass(oldReg))`: a rename inherits a class rather than
    // inventing one). Every fresh-name site in the CFG (SSA rename, Belady spill
    // reconstruction, LICM promotion) mints this way; one that did not would leave the
    // fresh name unknown-width, and SpillLower would spill it as a full qword.
    [[nodiscard]] VReg mintLike(VReg orig);
    // `orig`'s width and signedness in file `cls`: a phi-isolation copy takes its file from
    // the PHI RESULT, but its VALUE -- and so its width -- from the source.
    [[nodiscard]] VReg mintWidthOf(VReg orig, RegCls cls);

    // Outgoing args area size (for calls with more args than fit in registers)
    size_t outgoingArgsCount = 0;

    // Frame-pointer omission. When true, this function
    // uses RSP-relative slot addressing and omits the RBP frame pointer
    // (no `push rbp` / `lea rbp` / `pop rbp`); RBP becomes an allocatable
    // callee-saved GPR, and FrameFinalize resolves every slot RSP-relative
    // with a frameless `UNWIND_INFO` (no SET_FPREG). Set by the SSA
    // pipeline from a platform-gated policy (Windows-only, since the
    // SEH unwind tables are mandatory + emitted there; on Linux/macOS,
    // with no DWARF .eh_frame emitted, the RBP chain is the only way to
    // walk a JIT frame). Dev A/B override: PHORM_OMIT_FP.
    bool useRspAddressing = false;

    // Set by `emitElideLeafFrame` (emit pass 1b) when it deleted this
    // function's prologue `sub rsp` / epilogue `add rsp` because the function
    // turned out to be a call-free leaf with an empty frame. EMIT-LOCAL state,
    // deliberately not serialized to the pmod: the elision happens on the emit
    // snapshot, which is restored afterwards, so the canonical IR every other
    // consumer (interpreter, pmod writer, dumps) sees still carries the SUB.
    //
    // The unwind registration is the one consumer that needs the emit-time
    // answer, and it cannot recover it by reading `entryBlock` -- by then the
    // IR is restored. Hence a field rather than a re-scan. It survives template
    // -cache reuse for free because that cache is keyed by `Function*`: a reuse
    // hit means THIS object was emitted earlier in this process, so the flag
    // this pass wrote then is still the right answer for the bytes being
    // re-placed now.
    bool emitElidedFrameAlloc = false;

    // Physical registers this function CLOBBERS as seen by its CALLER, of every file.
    // Callee-saved registers are excluded by construction:
    // the prologue/epilogue restores them, so from the caller's view only caller-saved
    // registers can ever be clobbered, and the mask is intersected with that set.
    // A CALL inside the body contributes its own callee's mask (transitive); anything
    // unresolvable -- indirect, extern/FFI, DROP, a recursive cycle -- contributes the
    // full caller-saved set, so the mask is always a sound over-approximation.
    //
    // `clobberMaskComputed` distinguishes "computed, and happens to clobber nothing"
    // from "not computed yet". A consumer MUST treat !computed as the full caller-saved
    // set; a too-narrow mask is a silent wrong-value miscompile, not a crash.
    //
    // A "highest index used" scalar cannot express a clobber set: a function touching only
    // RAX and R11 has the same max as one touching every register in between.
    PhysRegSet clobberMask{};
    bool       clobberMaskComputed = false;

    // Index of this function's strongly-connected component in its module's callgraph,
    // assigned once before the backend flood (UINT32_MAX = not computed). Two functions in
    // the SAME component are mutually recursive, so one must never wait on the other's
    // backend job: the wait graph over sibling jobs is the callgraph, and waiting along a
    // cycle deadlocks (observed as threads parked in nested helpUntil on `done` latches that
    // never fire). Waiting only across DIFFERENT components keeps that graph acyclic, which
    // is exactly the "always a DAG dependency" precondition stealJobFor documents.
    uint32_t callSccId = UINT32_MAX;
    // That component is a cycle: more than one function, or one that calls itself.
    bool callSccCyclic = false;

    // Every direct callee of ANY member of this function's component that lies outside it,
    // assigned with callSccId (so, single-threaded, before any job runs). This -- not the
    // function's own direct callees -- is what its allocation may consult a mask of: a
    // component-mate's body can be inlined here, bringing its callees along, and reading
    // that mate's body at drive time would race the thread pipelining it. Empty for a
    // function created after the flood, which therefore drives nothing.
    std::vector<Function*> sccExternalCallees;

    // Register spilling support.
    int32_t spillSlotsSize = 0;       // Total spill slot space allocated (includes callee-saved register save slots — NOT a register-pressure metric)
    int32_t realSpillBytes = 0;       // Bytes used by intervals the linear scan failed to keep in registers (regalloc-pressure metric, excludes callee-saved saves)

    // GPR callee-saved slot map, LEGACY-REGALLOC ONLY: the SSA/production
    // path PUSHes its GPR callee-saves (`frameBuilder.gprCsr`), while legacy
    // `reg_alloc.cpp::emitCalleeSavedPrologueEpilogue` MOV-saves them to these
    // RBP slots, which `registerJitFunc` describes with UWOP_SAVE_NONVOL. XMM
    // callee-saves have no flat map: both allocators publish them on
    // `frameBuilder.xmmCsr`.
    std::vector<std::pair<int8_t, int32_t>> gprSaveSlots;

    // ------------------------------------------------------------------
    // Late-binding frame layout
    // ------------------------------------------------------------------
    // FrameLayoutBuilder owns the per-kind slot tables. cc_lowering, IRGen,
    // BeladySpill, and RegAlloc call into this builder to claim slot IDs
    // when they need a stack address. The FrameFinalize pass walks the IR
    // and resolves slot IDs to concrete `[base+disp]` addressing.
    struct SlotInfo {
        uint32_t sizeBytes = 8;
        uint32_t align     = 8;
        // ParamHome only: the RBP-relative displacement, fixed when the slot is
        // claimed. Recorded rather than derived at FrameFinalize time because
        // the claimer is the only one that knows where the locals area ended
        // when it reserved the space -- deriving it later from
        // localsEndBytes/spillSlotsSize reads values the SSA pipeline has since
        // moved, and the home would alias the spill area.
        int32_t  rbpDisp   = 0;
    };

    struct FrameLayoutBuilder {
        std::vector<SlotInfo> local;       // IRGen-allocated locals
        std::vector<SlotInfo> spill;       // RegAlloc-allocated spills
        std::vector<SlotInfo> paramHome;   // BeladySpill param-home slots
        std::vector<int8_t>   gprCsr;      // GPR callee-saves (PUSHed; push order)
        // Callee-saved GPRs that CopyEliminationSsa "borrowed" as
        // cycle-break scratch when all caller-saved were live at the parallel-
        // move boundary (the shuffle/rot8 / pressure(>7) class). Side channel
        // because copy_elim_ssa runs INSIDE ssa_pipeline (step 7b) BEFORE
        // emitCalleeSavedSaveRestore populates `gprCsr` ; copy_elim records
        // here, emit unions this into its usedCalleeGpr set so the
        // prologue/epilogue PUSH_R/POP_R is emitted uniformly with every
        // other CSR (single source of order + alignment + JIT-unwind).
        std::unordered_set<int8_t> gprCsrBorrowedByCopyElim;
        // XMM callee-saves: (physreg, RBP-relative byte offset) pairs. The
        // symmetric counterpart of `gprCsr` — GPR CSRs are pushed (no
        // offset), XMM CSRs are MOVAPS'd to a fixed 16-byte slot (x86-64 has
        // no `push xmm`), so each carries its concrete negative offset. Both
        // allocators fill this and `registerJitFunc` reads it for the
        // UWOP_SAVE_XMM128 unwind codes.
        std::vector<std::pair<int8_t, int32_t>> xmmCsr;
        // Callee-saved XMMs that CopyEliminationSsa "borrowed" as
        // XMM cycle-break scratch when all caller-saved XMM (XMM0-5) were
        // live at the parallel-move boundary. Mirror of
        // `gprCsrBorrowedByCopyElim` for the XMM file. Side channel
        // because copy_elim_ssa runs INSIDE ssa_pipeline (step 7b) BEFORE
        // emitCalleeSavedSaveRestore allocates slots and populates
        // `xmmCsr` ; emit unions this into its usedCalleeXmm set so the
        // MOVSD save/restore (and the cursor/slot allocation) is emitted
        // uniformly with every other XMM CSR.
        std::unordered_set<int8_t> xmmCsrBorrowedByCopyElim;
        size_t maxOutgoingArgs = 0;        // max overflow-arg count across call sites

        // Claim a new local slot. Returns the FrameSlotId; the index is
        // the position in `local[]`.
        FrameSlotId addLocal(uint32_t sizeBytes, uint32_t align) {
            uint32_t idx = static_cast<uint32_t>(local.size());
            local.push_back({sizeBytes, align});
            return makeFrameSlot(FrameSlotKind::Local, idx);
        }
        FrameSlotId addSpill() {
            uint32_t idx = static_cast<uint32_t>(spill.size());
            spill.push_back({8, 8});
            return makeFrameSlot(FrameSlotKind::Spill, idx);
        }
        // Record a callee-saved XMM at a resolved RBP-relative offset.
        // Not slot-form (see FrameSlotKind comment) — the MOVAPS save/
        // restore already carry concrete offsets; this just publishes the
        // (reg, offset) pair for unwind-metadata generation.
        void pushXmmCsr(int8_t reg, int32_t rbpOffset) {
            xmmCsr.emplace_back(reg, rbpOffset);
        }
        FrameSlotId addParamHome() {
            uint32_t idx = static_cast<uint32_t>(paramHome.size());
            paramHome.push_back({8, 8});
            return makeFrameSlot(FrameSlotKind::ParamHome, idx);
        }
        // Sized variant: a SysV aggregate parameter arrives in one or two
        // registers and needs a CONTIGUOUS home to be reassembled into, since
        // the function body addresses it as a single object. Two 8-byte homes
        // would not do -- nothing guarantees they are adjacent.
        FrameSlotId addParamHome(uint32_t size, uint32_t align, int32_t rbpDisp) {
            uint32_t idx = static_cast<uint32_t>(paramHome.size());
            paramHome.push_back({size, align, rbpDisp});
            return makeFrameSlot(FrameSlotKind::ParamHome, idx);
        }
        // STACK_PARAM and OUTGOING_ARG slots are implicit — their index
        // IS the stack-param / overflow-arg ordinal (no per-slot
        // metadata needed; size is always 8). These factories just pack
        // the id; they don't push to any vector.
        FrameSlotId stackParamSlot(uint32_t paramIndex) const {
            return makeFrameSlot(FrameSlotKind::StackParam, paramIndex);
        }
        FrameSlotId outgoingArgSlot(uint32_t argIndex) {
            if (argIndex + 1u > maxOutgoingArgs) maxOutgoingArgs = argIndex + 1u;
            return makeFrameSlot(FrameSlotKind::OutgoingArg, argIndex);
        }
        void pushCsr(int8_t reg) { gprCsr.push_back(reg); }

        // RBP (x64 reg id 5) is pushed as a GP callee-save ONLY under frame-
        // pointer omission (frameless), where it becomes an allocatable
        // register. When it is, its push STANDS IN FOR the omitted `push rbp`
        // -- it is the frame-pointer-equivalent push, NOT one of the "K CSRs
        // between push-rbp and SUB". So the frameless +8 alignment pad must be
        // suppressed and the +8*K inter-CSR geometry must exclude it, otherwise
        // every RSP-relative frame slot / stack-param is off by 8. Single
        // source of truth for that condition.
        bool rbpIsGprCsr() const;   // ir_core.cpp
        // GPR CSR pushes sitting BETWEEN the frame-pointer push and the SUB
        // (the "+8*K" geometry). Excludes RBP when RBP is itself the pushed
        // frame-pointer-equivalent (see rbpIsGprCsr).
        size_t interCsrPushCount() const {
            return gprCsr.size() - (rbpIsGprCsr() ? 1 : 0);
        }

        // Locals-area end relative to RBP, in absolute bytes (so the
        // locals occupy [RBP-localsEndBytes..RBP-1]). The spill area
        // starts at -(localsEndBytes + 1) and grows downward. Set by
        // the SSA pipeline before SpillLower runs, so FrameFinalize
        // can resolve `FrameSlotKind::Spill` slots without re-reading
        // the live `function->stackSize` (which has spills + saves
        // added on top by that point).
        uint32_t localsEndBytes = 0;
        // Bytes of the scalar spill area (8 per `Spill` slot), set by SpillLower.
        // The vector spill area (`VecSpill`, 32 per slot) starts right below it.
        uint32_t spillAreaBytes = 0;
    };
    FrameLayoutBuilder frameBuilder;

    // Colour attempts the register allocator had to repeat (a spill round, a retry with the
    // scarcity preference forced), over every colourer run on this function. 0 when the
    // spiller left every point colourable, as it is meant to.
    uint32_t colourRetries = 0;

    // STACK OBJECT LAYOUT: each composite local's frame offset mapped to its TYPE.
    // Published by drop elaboration from the `STACK_ALLOC` markers, because that pass
    // is the last thing to see them -- its `stripScopeMarkers` erases SCOPE_BEGIN /
    // SCOPE_END / STACK_ALLOC / CONSUME_SLOT at the end, well before the SSA pipeline.
    //
    // WHY PUBLISHED RATHER THAN READ FROM THE IR: alias analysis needs to know where
    // a stack object ENDS in order to bound an INDEXED access
    // (`MemoryLocation::maxSize`, gcc's `ao_ref::max_size`), and nothing else records
    // it -- a `Local` slot id is a byte ADDRESS, not an object number, so the frame
    // says only where objects start. Keeping the markers alive instead would hand
    // extra instructions to every later cost model that counts them (the inline and
    // unroll budgets both do), so the layout is copied out and the IR is left exactly
    // as it was.
    FlatMap<int32_t, const TypeInfo*> slotLayout;

    // How far below the frame's top alignLocals may move a local, or 0: bytes no slot address
    // names, which the trim of an unused locals area must keep.
    int32_t alignedLocalsReach = 0;

    // Byte offset from this function's frameBottom RSP to the ReturnPoint* / return
    // address the caller's CALL pushed. THE single source of truth for the prologue
    // stack geometry: the interp Phorm-call-stack walker (crash_diagnostics) and the
    // SEH prologue the JIT emits (platphorm/jit_unwind.cpp registerJitFunctionUnwind)
    // must agree. Uniform across FRAMED and FRAMELESS: framed adds the saved-rbp (8);
    // frameless's `sub rsp` is stackSize+8 (the 16-align parity flip for omitting
    // `push rbp`) -- both land at stackSize+8. GPR callee-saves are PUSHed above the
    // alloc region, so add gprCsr.size()*8. (XMM callee-saves live inside the sub-rsp
    // region -- already counted in stackSize -- so they add nothing here.)
    size_t returnAddrOffsetFromRsp() const {
        // The `+8` is the omitted-`push rbp` alignment compensation (framed:
        // the saved-rbp slot; frameless: the SUB's +8 parity flip). When RBP
        // is instead pushed as a GP CSR it is NOT omitted, so drop the +8 --
        // its 8 bytes are already counted in gprCsr.size()*8 below.
        const size_t ompad = frameBuilder.rbpIsGprCsr() ? 0 : 8;
        return stackSize + ompad + frameBuilder.gprCsr.size() * 8;
    }

    // Parameter-to-virtual-register mapping (populated by CC Lowering)
    // paramVirtRegs[i] = virtual register number for parameter i (-1 if not mapped)
    // Used by register allocator to enable homespace spilling for parameters
    //
    // NOT indexable by LANGUAGE parameter number: IRGen publishes the
    // ABI-flattened list here, and one language parameter can occupy several ABI
    // slots (a SysV aggregate classified into eightbytes). Use ownedParams below
    // when what you need is a specific parameter's register.
    std::vector<VReg> paramVirtRegs;

    // Parameters whose value THIS FUNCTION OWNS, and must therefore drop on every
    // exit path: paired with the type to drop.
    //
    // A `T&&` parameter, where the caller's MOVE_OWNERSHIP suppressed its own drop
    // precisely because the callee's parameter now owns the bytes. (An actor's owning
    // parameter is NOT here: its spawn heap cell owns it and the runtime drops it at
    // the actor's death.)
    //
    // Recorded by IRGen at declareVar time rather than recovered later from
    // paramVirtRegs, because that list is ABI-flattened (see above) and indexing
    // it by parameter number silently names the WRONG register as soon as an
    // earlier parameter is a split aggregate. Dropping the wrong register is a
    // worse failure than the leak this exists to fix.
    std::vector<std::pair<VReg, const TypeInfo*>> ownedParams;

    // The GPR each by-value parameter that ARRIVED WHOLE IN AN XMM register (an 8-byte
    // all-SSE aggregate, `{ double }` or `{ float, float }`) is moved to and held in. It is
    // one of this function's own parameters as surely as a paramVirtRegs entry, but not
    // that list's register: IRGen's field read (registerValueRoot) asks both.
    std::vector<VReg> xmmWholeParamValues;

    // Spilled-param slots, keyed by param/hidden-ret-ptr vreg.
    //
    // A value live-in to the function entry -- a param, the hidden return ptr,
    // the closure env ptr -- has no IR-level def to attach a spill STORE to,
    // and a store landing at entry would precede CC-lowering's post-pipeline
    // `COPY paramVreg, paramReg` and thus spill garbage. So the STORE goes
    // through CC-lowering: when BeladySpiller decides a param vreg's value
    // should live in a slot rather than a register, it records the slot here,
    // and CC-lowering emits `MOV_MR [slot], paramReg` (register-passed) or a
    // scratch-via-MOV_RM-then-MOV_MR sequence (stack-passed) at the function
    // entry instead of the placeholder `COPY paramVreg, paramReg`.
    //
    // Populated by BeladySpiller (inside the SSA allocator's IntegratedSpillColor)
    // for each of these vregs it spills, except one with a use that does not go
    // through a RELOAD: copyThenSpillResidentParams takes that one back out and
    // gives it an ordinary COPY + entry SPILL. CC-lowering emits the store; the
    // allocator and its verifier read the map too.
    //
    // The value is a `FrameSlotId(Spill, k)`: the spill slot BeladySpiller chose,
    // resolved to a byte offset by FrameFinalize like any other spill slot.
    // cc-lowering emits slot-form mov_mr_slot / load_rm_slot via the FrameSlotId
    // rather than baking a byte offset directly.
    VRegMap<FrameSlotId> spilledParamSlots;

    // A virtual register's TYPE (the private table vregTypes_, written by the mint): its
    // register file, and its NATURAL WIDTH in bytes, recorded when the vreg
    // is created and never inferred afterwards. This is the fact LLVM holds as
    // a vreg's REGISTER CLASS (fixed at createVirtualRegister; the spill size
    // comes from TargetRegisterInfo::getSpillSize of that class) and GCC holds
    // as a pseudo's NATURAL MODE ("each pseudo register is given a natural mode
    // and is accessed only in that mode" -- a different-mode access requires an
    // explicit subreg). NEITHER derives it from the instruction stream, and
    // ours cannot either: a MOV_RR's `size` is the width of the COPY, i.e. the
    // whole register, and a PHI carries no size at all: the narrow values that
    // spill are typically defined by a size-8 MOV_RR / MOV_RI or a size-0 PHI.
    // Hence it is recorded at creation.
    //
    // Consumer: SpillLower emits the spill store and the reload at this width
    // rather than a flat 8. Absent or 0 means unknown and keeps 8. A pass that
    // mints a fresh vreg standing for an existing value must carry the class
    // across, the way an LLVM rename keeps the register class.
    //
    // `isSigned` is the other half of the class and is NOT optional. This
    // compiler already relies on a narrow signed value being sign-extended
    // through the whole 64-bit register: a local `int`'s home slot is reloaded
    // with a SIGNED load (see the isSigned argument threaded into emitLoad at
    // every identifier site), and the interpreter compares a GPR at full width.
    // So a spill/reload has to reproduce the register, not just its low bytes:
    // spilling 4 bytes of a negative int and reloading with MOVZX would turn
    // -128 into 4294967168. The reload extends the way the class says. Meaningful up to
    // register allocation; a stored (post-regalloc) body does not carry it. Recorded by the
    // mints above, and nowhere else.

    // The widest vector value this function holds: 0 (none), 16, 32 or 64. Set only
    // by mintVector, so a function without vector values -- every function
    // before the vectorizer -- has 0 and its code is untouched.
    uint8_t vectorBytes = 0;
    // Whether this function holds a mask value (an AVX-512 opmask). Set only by a mint in the
    // mask file, so the allocator colours the mask class only where one exists.
    bool holdsMasks = false;
    // Whether a value of this function is wider than an xmm (widerThanXmm of vectorBytes):
    // the upper halves an ABI call destroys and VZEROUPPER clears.
    bool holdsWideVectors() const;

    // WHAT A VALUE IS -- its register file, natural width and signedness -- as ONE
    // answer, read from the table the mint wrote. `known` is false when no width was
    // recorded; `bytes` is then 8 and `isSigned` false, and each caller decides what an
    // unknown width means for it. A physical register, or a number past the table, has
    // no recorded type: GPR, width unknown. Meaningful up to register allocation.
    struct VRegType {
        bool    xmm = false;        // cls == RegCls::Vec
        RegCls  cls = RegCls::Gpr;  // the register file: GPR, vector, or mask (k)
        bool    known = false;      // a width was recorded
        uint8_t bytes = 8;
        bool    isSigned = false;
    };
    // typeOf(v).xmm alone: the register-file question the allocator and the access layer
    // ask per operand.
    [[nodiscard]] bool isXmm(VReg v) const;
    // Whether `v` was minted in the mask file (an AVX-512 opmask value).
    [[nodiscard]] bool isMask(VReg v) const;
    [[nodiscard]] VRegType typeOf(VReg v) const;

    // ONE PAST the highest vreg id any per-name table here CLAIMS -- the
    // high-water mark a fresh mint has to clear.
    //
    // Scanning the instruction stream is NOT enough. A name is claimed in two
    // places: by the OPERANDS that mention it, and by these side tables, which
    // record facts ABOUT a name (its register class, its natural width, its
    // spill slot). None of them is
    // pruned when the instructions mentioning a name are deleted, so a name
    // whose last use was DCE'd still owns its id's class -- and handing that id
    // to a fresh GPR value makes `isXmmVirtual` report the new value as XMM. It
    // is then coloured out of the XMM file, where colour 0 is XMM0, while post-RA
    // the two register files SHARE the index space and index 0 is also RAX: a
    // `mem_zero`'s destination address and its zeroed scratch temp can become
    // one register, `xor eax,eax ; mov [rax],rax`, a store through null.
    //
    // A new VReg-keyed member belongs in THIS function and nowhere else; that is
    // what keeps the answer from drifting as the struct grows.
    // The operand for a virtual register known only by its number (a dense
    // analysis's bitset or per-id table): the only way back from a VRegId to a
    // VReg, typed as the mint recorded it. A physical number
    // throws -- those are built with physGpr / physVec -- and so does a number nothing minted.
    [[nodiscard]] VReg vregOf(VRegId id) const;
    // Whether a mint handed out virtual number `id` (vregOf would answer rather than throw).
    [[nodiscard]] bool isMinted(VRegId id) const;

    // The register a number names, physical or virtual: physByNumber below the first
    // virtual number, vregOf above, NO_REG for NO_REG's number. For the dense analyses
    // whose rows hold both kinds.
    [[nodiscard]] VReg regOf(VRegId id) const;

    // A register NUMBER (VReg::num()), not a register.
    [[nodiscard]] uint32_t firstUnclaimedVReg() const {
        uint32_t next = 0;
        auto bump = [&next](VReg v) {
            if (v != NO_REG && v.num() + 1 > next)
                next = v.num() + 1;
        };
        for (VReg v : paramVirtRegs)          bump(v);
        for (VReg v : abiParamVRegs)          bump(v);
        for (const auto& p : ownedParams)     bump(p.first);
        for (const auto& p : spilledParamSlots) bump(p.first);
        bump(hiddenRetPtrVReg);
        bump(aggRetSlotVReg);
        // Already ONE PAST the last id minted, by the convention every minter
        // publishes under -- so it is compared directly, not bumped.
        if (static_cast<uint32_t>(frameMaxValueId_) > next)
            next = static_cast<uint32_t>(frameMaxValueId_);
        return next;
    }

    // What kind of function this is. Bitmask — body kinds compose
    // (coroutine literal = Coroutine | Closure, etc.). Drives
    // behavior in IRGen / CFG / runtime that needs to distinguish
    // body kinds from regular functions: drop-elab inserts per-
    // STACK_ALLOC checkpoints + pre-epilogue __set_suspend(-1)
    // clears for actor and coroutine bodies; the interpreter
    // creates a fiber context for actors; etc.
    FunctionKind kind = FunctionKind::Regular;

    // A `#run` / `#assert` body's `__run_N` wrapper (IRGen::buildRunWrapper), or the `__freeze_N` /
    // `__freeze_drop_N` that store and drop its result (buildFreezeWrappers): run at compile time
    // only, never by actor code, so a charging build gives it no version. Not serialized: it is
    // read only by the compile that built the wrapper.
    bool comptimeWrapper = false;

    [[nodiscard]] bool isActor()     const noexcept { return hasKind(kind, FunctionKind::Actor); }
    [[nodiscard]] bool isCoroutine() const noexcept { return hasKind(kind, FunctionKind::Coroutine); }
    [[nodiscard]] bool isLambda()    const noexcept { return hasKind(kind, FunctionKind::Lambda); }
    [[nodiscard]] bool isClosure()   const noexcept { return hasKind(kind, FunctionKind::Closure); }
    [[nodiscard]] bool isFrameDtor() const noexcept { return hasKind(kind, FunctionKind::FrameDtor); }

    // Marks a function already run through the CFG pipeline, and it is the PUBLICATION
    // SIGNAL for the whole body: the owning worker rewrites every block, then sets this,
    // and another thread that sees it true then reads those instructions -- serves them to
    // a consumer, skips its own backend, or stops waiting. So it needs the release/acquire
    // pairing `SpecEntry::pipelined` already uses for the identical job. A plain bool has
    // no happens-before edge, so a reader could see the flag set with the body's stores
    // not yet visible, and `while (!func->pipelined) yield();` would spin on a non-atomic
    // whose load the compiler may hoist out of the loop entirely.
    //
    // Accessors rather than raw load/store at the ~25 call sites, so the ordering is
    // stated once and cannot drift between them.
    std::atomic<bool> pipelined{false};
    // The pipeline threw on this body, leaving it partly rewritten: it is never pipelined again
    // (a second run reads a vector loop with its phis half built), and a later request fails
    // naming this one.
    std::atomic<bool> pipelineFailed{false};
    // The thread pipelining this body now (Runtime::pipelineOneFunction's claim), 0 when none: a
    // walk of the blocks from any other thread reads vectors that thread is reallocating.
    std::atomic<unsigned long> pipeliningThread{0};

    [[nodiscard]] bool isPipelined() const noexcept {
        return pipelined.load(std::memory_order_acquire);
    }
    void markPipelined() noexcept { pipelined.store(true, std::memory_order_release); }

    // What the purity inference needs of this body once it is pipelined: the effect of its own
    // instructions and the callables it calls. Made by the first inference over the pipelined
    // body and read by every later one, which then solves the call graph without reading the
    // instructions again. Atomic because inferences on two threads may both reach one body.
    std::atomic<std::shared_ptr<const PurityBodySummary>> puritySummary;
    // Whom this body calls, once it is pipelined (bodyCalls), kept the same way.
    std::atomic<std::shared_ptr<const BodyCalls>> keptCalls;

    // True when this function REFERENCES a body that has a stable home in another module's pmod
    // (a concrete dep function/member, or a cloned __phorm_init/fini/thaw) -- so the consumer must
    // NOT re-serialize it (module_writer) and MAY template-cache it (jit_compiler). A materialized
    // generic SPECIALIZATION is NOT `imported`: it is the consumer's OWN local code generation from
    // an imported template (the payload store is just a transport that saved a rebuild), homed at no
    // stable pmod, so it is serialized like any own function -- see consumeFunctionPayload.
    bool imported = false;

    // A specialization's body brought here only so that a body built here can be decided from it
    // (IRGen::settleDeferredSpecs): nothing this module's own source needs. A module lets go of it
    // once its functions are pipelined (IR::releaseBodiesReadForFacts).
    bool readForFacts = false;

    // Built by its home module from that module's OWN source declaration (or a lambda inside
    // one): the module's pmod always holds it, whoever serves it. Not a specialization, not a
    // compiler-synthesized body, not an inline function's on-demand body. Round-trips through
    // the pmod, so a served copy is classified the same way whichever module built it.
    // Default false: a missing stamp yields a redundant local copy, never a dangling import.
    bool homeSource = false;

    // A generic SPECIALIZATION's inline decision, made by the module that built this body,
    // stamped when IRGen finishes it and round-tripped through the pmod: a consumer that
    // meets this body before specializing the template itself takes it rather than losing
    // it (finalizeSpecialization). Always None for any other function, whose inline body
    // travels by the concrete transport instead.
    enum class InlineVerdict : uint8_t { None, HotOnly, Inline };
    InlineVerdict inlineVerdict = InlineVerdict::None;

    // Source module for this function (empty for script-local, module name for module-defined).
    // For generic specializations, this is the generic template's module.
    ISymbol module;

    // Hidden return pointer for large (>8 byte) return values
    // Per Windows x64 ABI, caller allocates space and passes address in RCX
    // All other params shift by one slot (RDX, R8, R9, stack...)
    VReg hiddenRetPtrVReg = NO_REG;  // Virtual register holding hidden ret ptr (-1 if not used)

    // SysV only: the address of a LOCAL slot holding an aggregate return of 16
    // bytes or less, which lowerReturn loads into RAX:RDX / XMM0:XMM1.
    //
    // Deliberately NOT hiddenRetPtrVReg, even though IRGen builds the return
    // value through it identically. That field means "a pointer PARAMETER
    // arrived in PARAM_REG[0]", and several passes rely on exactly that --
    // liveParams, the SSA arrival set, cc_lowering's sret slot. Overloading it
    // with a locally-defined value would leave those passes believing a value
    // that a FRAME_ADDR defines was instead live-in at entry, and the spill
    // placer would then emit reloads no spill dominates. Two meanings, two fields.
    VReg aggRetSlotVReg = NO_REG;

    // An actor body's smallest `spawn<N>` stack, in KB, among the spawns its own module's
    // compile made (0: none there). Set from that IR's actorSpawnStackKB at the backend tail
    // and carried in the pmod's function record, so the program's stack analysis knows the
    // budget of an actor a MODULE spawns: the program IR's own table holds only the program's
    // spawns, and a module's table is never merged into it.
    int32_t spawnStackKB = 0;
    // Some spawn in that compile named no size, so one instance runs on the default stack. A
    // fact rather than a size: the default is a run-time setting (PHORM_ACTOR_STACK_KB), and a
    // pmod must not bake in the one its build ran under.
    bool spawnedAtDefault = false;

    // Per-parameter home for a SysV aggregate that arrives in registers, one
    // entry per param (invalid id = not applicable). ALLOCATED BY IRGEN, so the
    // bytes are part of the locals area and the prologue's SUB actually covers
    // them; cc_lowering only fills it.
    //
    // cc_lowering cannot reserve this itself: it runs both before and after the
    // SSA pipeline, so growing stackSize there can land after register
    // allocation has already sized the prologue, leaving the home below RSP,
    // where the next call clobbers it.
    std::vector<FrameSlotId> aggParamHomes;

    // A SysV aggregate parameter that arrives by value on the stack is the callee's own copy
    // (IRGen::setupParamHomes), reached through the parameter vreg holding its address; cc_lowering
    // gives that vreg `LEA slot(StackParam, n)` only after the pipeline. Here, for the analyses:
    // each such vreg and its slot, so an address rooted at it resolves to a frame object that no
    // call reaches unless it escapes. Types with something to drop are not listed. Set by IRGen
    // and neither serialized nor cloned: a body without it resolves those addresses as opaque roots.
    std::vector<std::pair<VReg, FrameSlotId>> stackAggParams;

    // The ABI-visible parameter list, when it differs from `params`.
    //
    // A SysV aggregate parameter occupies TWO ABI slots (its eightbytes) while
    // remaining ONE language-level parameter. `params` stays the language view
    // -- the front end, name lookup and arity all depend on it -- and this is
    // what cc_lowering classifies instead. Empty means the two coincide, which
    // is every function on Windows and most on Linux.
    std::vector<std::pair<ISymbol, const TypeInfo*>> abiParams;
    std::vector<VReg> abiParamVRegs;

    // Where each ABI parameter ARRIVED, as cc_lowering classified it (the
    // `abiParams`-or-`params` list, one entry each; reg -1 = on the stack). The
    // entry-marshal verifier checks against this rather than re-deriving it:
    // by then `paramVirtRegs` holds physical colours -- where a parameter was
    // PUT, not where it came from, and with no register class left to classify
    // by. Empty when cc_lowering has not run on this body (a deserialised one).
    std::vector<x64::AbiArgPlacement> paramArrivals;

    // NRVO: when true, a local variable is aliased to the hidden return pointer
    bool hasNRVO = false;

    // actor-kill-unwind, decided by drop elaboration in this pipeline run: its checks and suspend
    // calls got their unwind edges there, with the drops (the function owns something). Otherwise
    // its checks get theirs from Ssa::ReductionCost, after unrolling and vectorizing, to a landing
    // that only returns. Not serialized: both halves run in the one pipeline.
    bool killEdgesPlaced = false;

    // Cached dispatch table funcId (set from callable's ImplData::funcId)
    uint32_t funcId = UINT32_MAX;

    // Program-lifetime CALL return points. buildFunctionReturnPoints() computes these
    // ONCE at function finalization (end of pipelineOneFunction, single-threaded for this
    // body, before it is ever published/served) and stamps each CALL's instr.returnPoint to
    // point in here. Because ReturnPoint is pure static IR metadata, this is valid for the
    // Function's whole lifetime and shared read-only across every ExecutionContext -- so no
    // execution ever writes returnPoint on shared IR (which would race concurrent consumers
    // cloning this body). deque: stable element addresses so instr.returnPoint stays valid as
    // more are appended. Empty + returnPointsBuilt=false for bodies built outside the backend
    // (comptime wrappers) until first dispatch, which builds them here rather than per-context.
    //
    // Per-context stamping is not safe even within one interpreter: every spawned thread runs
    // executeFunction, which makes a FRESH ExecutionContext with a fresh rpGen, so each thread
    // would re-stamp the SHARED instruction to point into its OWN short-lived deque, and
    // another thread's in-flight CALL would resume through a pointer that dangles once that
    // context dies -- an intermittent AV in doReturn.
    std::deque<ReturnPoint> returnPoints;

    // ATOMIC because it publishes the returnPoint writes above across threads: a reader that
    // sees `true` (acquire) must also see every instr.returnPoint store that preceded the
    // release-store here, or it reads a half-stamped body.
    std::atomic<bool> returnPointsBuilt{false};

    // Per-suspend-point liveness, populated by drop-elaboration. Each
    // entry describes one CORO_YIELD / __actor_receive(_tmo) site in
    // the function: the (scopeOffset, type) of every owned local that
    // is still alive at that point. Consumed by IRGen synthesis of
    // __frame_dtor_<bodyName>, which the runtime invokes when a
    // suspended coroutine/actor is destroyed without resumption — so
    // those locals get their destructors run instead of leaking.
    struct SuspendLiveSlot {
        int32_t stackOffset;            // RBP-relative offset of the slot
        const TypeInfo* type;    // Slot's type (drives destructor selection)
    };
    struct SuspendPoint {
        int32_t suspendId;              // Sequential within this function (>= 0)
        std::vector<SuspendLiveSlot> liveSlots;
    };
    std::vector<SuspendPoint> suspendPoints;

    // The frame slots named by `suspendPoints`, as FrameSlotId raws.
    //
    // These are EXTERNALLY OBSERVABLE and the optimizer cannot see why.
    // `__frame_dtor_<body>` reads them through a frame pointer handed to it by
    // the runtime, from outside this function, after the body has crashed or
    // been destroyed mid-suspend. Nothing in this function's IR reads them, so
    // by ordinary local-lifetime rules a store into one is dead at exit and DSE
    // is right to kill it -- which at -O2 leaves the frame destructor reading a
    // slot the handle never reached and strands a coroutine's 64 KB fiber stack.
    //
    // This is llvm.localescape: escaping a slot to another function is what
    // pins it in memory.
    FlatSet<uint32_t> suspendObservedSlots;

    // What the actor analysis knows of this function, one bit each.
    //
    // The MARKING (computeMaySuspendAttributes, before any pipeline; clearActorFacts resets it):
    //   Reachable         transitively called from an actor entry. The walk runs caller -> callee,
    //                     opposite to may-suspend: a loop moved into a helper must still charge, or
    //                     the actor is unpreemptable (measured: the same 2,000,000 iterations
    //                     preempt 4716 times inline and ZERO times one call away).
    //   OnCallCycle       reachable and on a cycle of the call graph (an indirect call is an edge to
    //                     every address-taken function): it can run unboundedly without a loop, so
    //                     Ssa::ReductionCost charges at its entry.
    //   PredictedCharge   the marking predicted ReductionCost charges this un-pipelined body
    //                     (reductionCostWouldCharge) and made it a suspend point on that word.
    //   MaySuspend        yields regardless of context: CORO_YIELD, __actor_receive(_tmo),
    //                     __check_preempt, or a callee that may suspend. Drop elaboration uses it
    //                     for indirect suspend points, e.g. an actor body calling net.io_read (a
    //                     wrapper) which calls _io_read (the intrinsic that yields the fiber).
    //   MaySuspendInActor additionally yields in actor context: the I/O intrinsics _accept,
    //                     _connect, _io_read, _io_write, which the actor runtime intercepts (in
    //                     coroutine / plain code they fall through to sync I/O).
    //
    // The PIPELINED answer, the same two read from the body its pipeline left (finishSuspendFacts):
    // what its builder writes into a served body's pmod / spec-store entry, and what a caller
    // outside its call cycle reads (calleeMaySuspend). The marking's stays what a caller inside the
    // cycle reads, whose order relative to this body's pipeline is not fixed.
    //   PipelinedHere / Served   where the pipelined answer came from: this compile's pipeline of
    //                     the body, or its builder (read with the body). Neither: not pipelined yet.
    //   PipelinedMaySuspend, PipelinedMaySuspendInActor   the answer.
    enum class ActorFact : uint16_t {
        Reachable                  = 1 << 0,
        OnCallCycle                = 1 << 1,
        PredictedCharge            = 1 << 2,
        MaySuspend                 = 1 << 3,
        MaySuspendInActor          = 1 << 4,
        PipelinedHere              = 1 << 5,
        Served                     = 1 << 6,
        PipelinedMaySuspend        = 1 << 7,
        PipelinedMaySuspendInActor = 1 << 8,
        // The pipelined body's charging version could not differ from it: no back edge, not on
        // a call cycle, no indirect call, no suspend point, and every callee inert too
        // (finishSuspendFacts). Actor code may call it plain (callPlainFromActor).
        InertForActors             = 1 << 9,
    };
    // What clearActorFacts resets; a charging version keeps Reachable, as a seed.
    static constexpr uint16_t kMarkingFacts = 0x1F;
    uint16_t actorFacts = 0;

    // Where this body came from, for spec-diverge-debug: "generated" (IRGen built it in this
    // process), "read" (deserialized from a pmod or a spec-store payload), "clone" (Function::clone).
    const char* bodyOrigin = "generated";
    bool has(ActorFact fact) const;
    void set(ActorFact fact, bool on);
    // The marking's facts; the pipelined answer is read through calleeMaySuspend.
    bool maySuspend() const;
    bool maySuspendInActor() const;
    bool actorReachable() const;
    // Actor code: an actor's body or a function an actor reaches -- what ReductionCost charges.
    bool isActorCode() const;
    bool onCallCycle() const;
    bool hasPipelinedSuspendFacts() const;

    // Inline-assembly side table. Each ASM_BLOCK IR instruction in this
    // function carries `asmBlockPayloadIdx` -> index into this vector.
    // One ASM_BLOCK IR op carries a payload of constraints + pre-decoded
    // inner instructions ; the allocator + verifier see a single opaque
    // instruction with explicit def-set (outputMask*) / use-set
    // (inputMask*) ; the emitter walks payload.instructions through emit_synth.
    std::vector<AsmBlockPayload> asmBlockPayloads;
    // The payload of `instr`; nullptr when it is not an ASM_BLOCK or its index is
    // outside this table.
    const AsmBlockPayload* asmPayloadOf(const Instruction& instr) const;
    // Every register any `#asm` block here pins (in / out / clobber), both files. A pin is
    // occupied from its marshal COPY to the block, so a value live across a
    // `COPY pin, v` must not sit in that pin.
    PhysRegSet asmPins() const;

    Function(ISymbol name, const TypeInfo* returnType)
        : name(name), returnType(returnType) {}

    // Deep clone this function (remaps all block pointers). Copies what a PIPELINED body carries:
    // IRGen-only state that lowering still reads (abiParams / abiParamVRegs, aggParamHomes,
    // aggRetSlotVReg, frameBuilder's locals, vregClass, ...) is not copied, so a clone of a body
    // not yet pipelined lowers wrongly (a SysV aggregate parameter's second register goes unread).
    std::unique_ptr<Function> clone() const;

    // This function's native code, set by the JIT for EVERY function it compiles --
    // including ones with no callable and no funcId (a program's own __phorm_init /
    // __phorm_fini), whose code has nowhere else to be recorded.
    // Cleared when the Interpreter that owns the code cache goes away. A clone has none.
    void* nativeCode = nullptr;

    // Set once the body has been released because the JIT emitted native code for it
    // (Interpreter::releaseNativeCompiledBodies). The Function itself stays -- its
    // name, callable and funcId are still read -- but it has nothing to interpret, so
    // a path that would step it must run its native code or fail.
    bool irReleased = false;
    // Free the body: the blocks and the per-body tables only the compiler and the
    // interpreter read. Keeps the signature, frame layout, save slots and suspend
    // points, from which the JIT already registered unwind and teardown.
    void releaseBody();
};

// Every callable `in` names, as `fn` holds it: the target of a CALL / TAIL_JMP / FUNC_ADDR
// (callTargetOf), and for an ASM_BLOCK each `CALL f` / `JMP f` in its payload, by name. The one
// question every reference walk asks -- what to write, serve, link or keep -- so an #asm call is
// invisible to none of them. A name this registry does not resolve is skipped.
void namedCallees(const Function& fn, const Instruction& in, const CallableRegistry& callables,
                  std::vector<const CallableInfo*>& out);

// Recompute every block's successor/predecessor list from the instruction stream alone.
// This is the CANONICAL edge order: clone() applies it, so a locally-built function that a
// consumer may instead receive as a clone must be normalized through it too -- otherwise the
// two copies hold identical edges and identical code in a different edge ORDER, and
// serialize to different bytes. Defined in ir_core.cpp.
void rebuildBlockEdgesFromInstructions(Function& f);

// A hash of a function's body over its STATIC fields -- stackSize, and each instruction's
// op / rd / rs1 / rs2 / imm / disp -- for the MACRO_LOG checks that catch one function
// built two ways (served bytes vs a local build). Debug-only, and deliberately raw: the
// opcode is mixed in, so a field whose meaning depends on the op is hashed under it.
uint64_t staticBodyHash(const Function& fn);

// ============================================================================
// Global Data Support
// ============================================================================
//
// Global data is organized into sections that mirror traditional executable
// formats (ELF, PE/COFF), enabling clean JIT/AOT compilation.
//
// Section Layout:
// +-----------------------------------------+
// | .rodata (read-only data)                |
// |   - String literal bytes (null-term)    |  <- "hello\0", "world\0"
// |   - POD array literal data              |  <- [1,2,3] as raw bytes
// |   - POD struct literal data             |  <- Point{x,y} as raw bytes
// +-----------------------------------------+
// | .data (initialized mutable data)        |
// |   - Global primitive variables          |  <- int g = 42
// |   - Global structs, at their own size   |  <- string g = "hello"; int[] g = [1,2,3]
// +-----------------------------------------+
// | .bss (zero-initialized data)            |
// |   - Uninitialized global variables      |  <- int g; (implicitly 0)
// +-----------------------------------------+
//
// Initialization Model:
//
// 1. Primitives: Direct store or memcpy from .rodata
//    g_count = 42;
//
// 2. Strings: Placement new with pointer to .rodata bytes
//    new(&g_name) Strng(rodata + str_offset, str_len);
//    - SSO strings (≤13 chars): copies into inline buffer, no heap
//    - Non-SSO strings (>13 chars): allocates heap, copies there
//
// 3. POD arrays/structs: memcpy from .rodata
//    memcpy(&g_point, rodata + point_offset, sizeof(Point));
//
// 4. Key-value containers: Allocate container, init keys/values in bucket slots
//    g_map = hmap_alloc(&key_type, &val_type);
//    // For each entry: init key/value directly in bucket memory
//
// All initialization happens in __phorm_init() before main().
// Global variables are NOT destroyed at program exit (OS reclaims memory).
//

// ============================================================================
// Read-Only Data Entry (.rodata)
// ============================================================================
//
// Represents a piece of read-only data used to initialize variables.
// This includes string literal bytes, POD array data, and POD struct data.

struct RodataEntry {
    ISymbol name;               // Unique identifier (e.g., "str_0", "arr_1")
    size_t offset;              // Byte offset in .rodata segment
    size_t size;                // Size in bytes
    // Bytes written after compile time (addUnshared: a frozen image __phorm_thaw patches in
    // place), so a compile-time reading of them -- a strlen fold -- is not their value.
    bool mutableBytes = false;
    // Data is stored in RodataSegment::data vector

    RodataEntry() : offset(0), size(0) {}
};

struct RodataSegment {
    std::vector<RodataEntry> entries;
    std::vector<char> data;     // Raw bytes (string chars, POD data)
    size_t totalSize = 0;

    size_t getStringOffset(const char* str, size_t len);
    size_t getDataOffset(const char* bytes, size_t len);
    // Append WITHOUT interning: a copy nothing else aliases, for bytes that get written
    // (an imported module's __phorm_thaw patches its frozen image in place).
    size_t addUnshared(const char* bytes, size_t len) {
        const size_t off = addBytes(bytes, len, false);
        entries.back().mutableBytes = true;
        return off;
    }
    // The NUL-terminated string starting at `offset`, as its length, when its bytes are
    // fixed at compile time: inside one entry that nothing patches later. False otherwise.
    bool constantCStrLen(uint32_t offset, size_t& len) const;
    // The entry holding byte `offset` -- its start or inside it (__phorm_thaw addresses slots
    // within a frozen #run image) -- or null.
    const RodataEntry* entryContaining(uint32_t offset) const;
    // A pmod's rodata as a segment: its bytes and its serialized (offset, size) entries, named
    // as getDataOffset names them, so a published body's references resolve PER ENTRY.
    static RodataSegment fromSerialized(std::vector<char> bytes,
                                        const std::vector<std::pair<uint32_t, uint32_t>>& entries);

private:
    size_t addBytes(const char* bytes, size_t len, bool nullTerminate);
};

// ============================================================================
// Global Variable (.data / .bss)
// ============================================================================

struct Node;  // Forward declaration (full definition in ast.h)

struct GlobalVariable {
    ISymbol name;
    ISymbol module;             // Module qualifier (empty for local globals)
    const TypeInfo* type;
    size_t offset;              // Byte offset in .data/.bss segment
    size_t size;                // Size in bytes
    bool isConst;               // Declared const (immutable after initialization)
    // One instance per OS thread, living in the per-thread TLS block at this
    // same module-local offset, rather than one instance in the module's
    // global segment. Threadlocals are held in a
    // SEPARATE segment, so within the compiler the segment already says this
    // -- the flag is what carries the distinction across a .pmod round-trip.
    bool isThreadlocal;
    // For a threadlocal WITH an initializer: the module-local offset, in the
    // same TLS segment, of this variable's per-thread guard byte. -1 when the
    // variable needs no lazy construction. C++11-style: the guard is per
    // VARIABLE and per THREAD, so first touch on each thread runs the
    // initializer exactly once.
    int32_t tlsGuardOffset = -1;

    // A function_ptr global initialized from a function: that function's canonical name
    // (qualifiedCallName), resolved at program start.
    ISymbol externInitName;

    // Cloned AST of initializer expression for runtime init.
    // null = statically initialized (value in initialData) or no init needed.
    std::unique_ptr<Node> initNode;

    // Decoded from a module's published layout: its own __phorm_init sets this global.
    // Says so where the init AST itself was not carried (an internal global read from
    // an interface-only publish).
    bool runtimeInit;

    // Its converting constructor reads a constant literal's bytes from rodata (genConvertSource).
    // It still runs in its own module's __phorm_init, and the module writers carry no init AST
    // for it: nothing an importer would do with one applies, and a 100,000-element literal was
    // 3.5 MB of a pmod around 400 KB of data, re-type-checked on every import.
    bool initFromData = false;

    GlobalVariable();
    ~GlobalVariable();
    GlobalVariable(GlobalVariable&&) noexcept;
    GlobalVariable& operator=(GlobalVariable&&) noexcept;

    // Returns true if this variable needs runtime initialization (__phorm_init), so its
    // initialData bytes are not its value.
    bool needsRuntimeInit() const { return initNode != nullptr || runtimeInit; }
};

// ============================================================================
// Global Data Segment (.data + .bss combined)
// ============================================================================

struct GlobalDataSegment {
    std::vector<GlobalVariable> variables;
    std::vector<char> initialData;  // Pre-computed .data content (primitives, zeros for others)
    size_t totalSize = 0;

    const GlobalVariable* find(ISymbol name) const;
    // The variable whose bytes [offset, offset + size) hold byte `offset`, or null (padding,
    // past the end).
    const GlobalVariable* containing(size_t offset) const;
    size_t addVariable(GlobalVariable gv);
    void clear() { variables.clear(); initialData.clear(); totalSize = 0; }
};

// ============================================================================
// IR - The complete program representation
// ============================================================================

struct IR {
    CompileContext& ctx;          // The shared compilation context this IR belongs to (its single home
                                  // for registries + segments). Lets a helper IRGen / ModuleReader
                                  // operating on an existing IR reach the context via `ir.ctx`.
    CallableRegistry& callables;  // = ctx.callables (For intrinsic dispatch at runtime)
    TypeRegistry& types;          // = ctx.types

    std::vector<std::unique_ptr<Function>> functions;
    // Moves each Function::readForFacts body out of `functions` and unlinks its callable, so what
    // follows (the glue, the exports, the stack summaries, the writer) sees what a module that was
    // served the callers finished sees. Kept, not freed: those callers' call lists name them.
    void releaseBodiesReadForFacts();
    std::vector<std::unique_ptr<Function>> bodiesReadForFacts;
    FlatMap<ISymbol, ISymbol> globalStrings;

    // Which build this IR is, for traces: "program", "module:<m>", or "charging:<m>" (a module's
    // charging build). Several builds name the same compiling module, so the module does not say.
    ISymbol buildUnit;

    // actor name -> smallest per-spawn fiber stack KB seen at any spawn site
    // (`spawn<N>(...)`); absent, or 0, means every site took the runtime
    // default. Consumed by the actor stack budget analysis.
    //
    // Recorded by IRGen rather than recovered later ON PURPOSE: the KB is a
    // MOV_RI feeding the spawn CALL's 6th argument, and by the time the
    // analysis runs (post-regalloc, where frame sizes are final) that vreg is
    // a physical register the allocator has since reused, so the constant is
    // no longer attributable to the site.
    //
    // MINIMUM, not last-wins: the spawn site is the binding contract, so if
    // one site says spawn<8> and another spawn<32>, the body still has to fit
    // in 8 KB.
    FlatMap<ISymbol, int> actorSpawnStackKB;
    // Copies this IR's table onto its own actor bodies (Function::spawnStackKB, the minimum), so
    // the budget travels with a module's actor into the program's IR and through its pmod.
    void stampSpawnStackBudgets();
    // The smallest stack any spawn gives `actor`, in KB: this IR's own spawns and the ones its
    // module made (Function::spawnStackKB, spawnedAtDefault), a spawn naming no size counting as
    // `defaultKb`. `defaultKb` when nothing spawns it here or in its module.
    int spawnStackKBOf(const Function* actor, int defaultKb) const;

    // Read-only data segment (.rodata) + global data segment (.data/.bss). NOT owned by the IR --
    // caller-owned and passed in by reference at construction, exactly like `callables`/`types`. A
    // Runtime owns one pair (in its CompileContext) and hands references to every LIVE IR it builds
    // (persistent, program, comptime evalIR) so they SHARE one segment -- a body's RODATA_ADDR/GLOBAL_ADDR
    // offsets resolve everywhere the segment is referenced (no per-IR copy, no offset divergence; this is
    // what the comptime evalIR needs to reuse the parent's bodies). A staging/serialization IR that must
    // NOT inherit the owner's accumulated globals/rodata simply passes a FRESH throwaway CompileContext
    // (its own empty builtin-seeded segments). Per-Runtime, not cross-Runtime.
    RodataSegment& rodata;
    GlobalDataSegment& globals;
    GlobalDataSegment& tlsGlobals;   // this module's OWN 0-based threadlocal segment

    // Optional init function for runtime-initialized globals (strings, arrays, hashmaps)
    Function* initFunction = nullptr;

    // Optional fini function: drops needsCleanup globals in reverse-declaration
    // order at program exit. Symmetric to initFunction. The interpreter calls
    // this after main() returns so process-lifetime allocations don't show up
    // as leaks under PHORM_TRACK_ALLOCS / ASan.
    Function* finiFunction = nullptr;

    Function* mainFunction = nullptr;
    bool mainAcceptsArgs = false;  // true when main(int argc, char** argv) signature

    // Comptime value materialization. FreezeReloc (a single
    // relocation within a frozen rodata image) is the shared struct in
    // freeze_reloc.h.
    // One per DISTINCT frozen #run image (deduped by imageRodataOff,
    // registered by genRunExpr). __phorm_thaw applies these relocs
    // over the rodata image exactly once at real-main entry — class-1
    // (kind 1) += image base, class-2 (kind 2) += rodata base. The image
    // is shared program data; relocating once is correct whether a
    // global or a local (at its #run site) reads it. Structurally
    // unreachable from the comptime child (never runs Interpreter::run).
    struct FreezeImage {
        size_t imageRodataOff;
        std::vector<FreezeReloc> relocs;
    };
    std::vector<FreezeImage> freezeImages;

    // One per #run **global** that took the freeze path: after all
    // images are relocated, __phorm_thaw copy-constructs the image root
    // into the target global. (Locals copy-construct from the relocated
    // image at their #run site instead — see genRunExpr.)
    struct FreezeThaw {
        size_t imageRodataOff;   // image base within rodata
        size_t rootOff;          // value-root offset in the image (0)
        size_t targetGlobalOff;  // global slot to fill
        const TypeInfo* type;    // T (for the copy-ctor / field copy)
    };
    std::vector<FreezeThaw> freezeThaws;
    Function* thawFunction = nullptr;

    // Dep-global init: instead of re-deriving imported globals' initializers
    // from ASTs (which carry the dep's per-Runtime TypeInfo* and don't survive
    // the cross-registry boundary), the consumer runs each imported module's
    // OWN compiled __phorm_init/__phorm_thaw/__phorm_fini (cloned + rebased into
    // this IR) against the carried rodata. Each module's init/thaw/fini touches
    // only its OWN globals, so running every module's
    // in dependency order (leaves-first for init/thaw; reverse for fini) inits
    // each global exactly once. Populated at import time (dep order); the
    // interpreter runs these before the program's own initFunction/thawFunction
    // and after its own finiFunction. Consumer-runtime only — not serialized.
    std::vector<Function*> depInitFunctions;   // leaves-first
    std::vector<Function*> depThawFunctions;   // leaves-first
    std::vector<Function*> depFiniFunctions;   // leaves-first (run in reverse for teardown)
    // The module each served dep hook above (and the entry/exit ones below) came from. An AOT
    // image runs a static library's hooks from its archive in that module's place,
    // and asks here which module a hook belongs to.
    FlatMap<const Function*, ISymbol> depHookModule;
    // Modules whose OWN __phorm_init was captured above. generate{Init,Fini}Function
    // skips any global belonging to one of these (its own module's init handles it),
    // decided by owning module, never by segment offset.
    FlatSet<ISymbol> depInitModules;

    // The other modules whose code ran at compile time to build this IR (a #run's callees, a
    // constant table's constructor): what it stored depends on their bodies, not only on their
    // interfaces, so the module's pmod records their source hashes. Not serialized as such.
    FlatSet<ISymbol> comptimeRanModules;

    // #on_entry / #on_exit hooks declared by THIS module, in declaration order.
    // Compile-time scratch: a pre-pass (before Pass 2) collects each annotated
    // function's CallableInfo, then generateEntryFunction / generateExitFunction
    // lower them into __phorm_entry / __phorm_exit (below). Not serialized.
    std::vector<const CallableInfo*> onEntryHooks;
    std::vector<const CallableInfo*> onExitHooks;

    // __phorm_entry / __phorm_exit — user lifecycle hooks (#on_entry / #on_exit),
    // DISTINCT from __phorm_init / __phorm_fini (global init/teardown). Kept
    // separate on purpose: init/fini run at comptime too (the comptime sandbox
    // executes __phorm_init to populate globals for a #run/macro), but user hooks
    // must fire at real program start/exit ONLY. They ride the real-run path in
    // Interpreter::run() (alongside __phorm_thaw), which the comptime child never
    // calls — so a hook is structurally unable to fire at comptime. entry runs
    // after init+thaw (before main); exit runs before fini (after main). Cross-
    // module: serveDepInitFunctions clones each imported module's entry/exit into
    // depEntryFunctions / depExitFunctions (leaves-first; exit runs reversed).
    Function* entryFunction = nullptr;
    Function* exitFunction = nullptr;

    // One of this module's lifecycle bodies (init / fini / thaw / entry / exit). They carry no
    // CallableInfo and no module -- a consumer takes them by ROLE, never by a call -- so the IR
    // holding them is the only record of whose they are (it homes their spec-store entries).
    bool isLifecycleFunction(const Function* f) const {
        return f && (f == initFunction || f == finiFunction || f == thawFunction
                     || f == entryFunction || f == exitFunction);
    }
    std::vector<Function*> depEntryFunctions;   // leaves-first
    std::vector<Function*> depExitFunctions;    // leaves-first (run in reverse for teardown)

    // This module's __tls_dtor -- its threadlocals' per-thread teardown -- when it has one. An
    // ordinary function (it has a CallableInfo), but one nothing CALLs: the runtime runs it by
    // funcId at thread exit (tlsDestructors). So it is recorded by role in the pmod's IR header,
    // as the lifecycle bodies are, and an importer serves it into depTlsDtorFunctions -- the
    // import closure, which follows calls, never would.
    Function* tlsDtorFunction = nullptr;
    std::vector<Function*> depTlsDtorFunctions;

    // No per-IR base[module]: a dep block's base lives authoritatively in the per-store accumulator
    // (ModuleGlobalData::blockBase); the own block's base is captured once at buffer assembly
    // (Interpreter::ownGlobalBase / JitEmitContext::ownGlobalBase). The resolver reads those directly.

    // ir.globals is this module's OWN 0-based segment; there is no dep prefix and thus no dep/own
    // boundary to record. Dep globals live in CompileContext::importedGlobals, and the resolver adds
    // base[module] at address time.

    // Macro kernel: quote-body templates referenced by this IR. Each
    // `quote { … }` lowered by this IRGen pass appends a cloned, type-
    // stripped copy of its body here (and registers in TemplateStore::
    // global() at the same time). At pmod write these get serialized in
    // a templates section so a cross-process load can register them
    // back into the loading process's TemplateStore — the hash baked
    // into the IR by `mov_ri tidReg, <hash>` is content-stable, so the
    // baked hash continues to resolve after load. See comptime_arena.h.
    NodeList templateBodies;

    // The constructors compiled to run at compile time for constant rows (IRGen::constRowBuilder).
    // Each one's interpreter runs `functions` and clears pointers in them as it dies, so this is
    // the last member: destroyed first, however the IR goes.
    FlatMap<const CallableInfo*, std::unique_ptr<ConstRowBuilder>> constRowBuilders;

    // Bind the four shared per-compilation resources from the CompileContext (defined below). The IR
    // OWNS none of them -- registries and segments alike are the caller's, exactly like every IRGen has
    // taken `callables` by reference. Sharing a segment across a module's IRs (persistent / program /
    // comptime evalIR) is just passing them the same CompileContext.
    // Out of line (ir_core.cpp), with the move constructor and destructor: each one
    // destroys `templateBodies` and `constRowBuilders` (a constructor does on unwinding), which
    // needs Node's and ConstRowBuilder's definitions, and this header does not include them.
    explicit IR(CompileContext& c);

    // Non-copyable due to reference member
    IR(const IR&) = delete;
    IR& operator=(const IR&) = delete;
    IR(IR&&);
    ~IR();
    IR& operator=(IR&&) = delete;

    Function* getFunction(ISymbol name);
    // Resolve by the unique funcId, NOT the mangled name. Name-based lookup is
    // unsound across modules: two modules that define a same-named type (e.g.
    // `re`/`regex_native` both exporting `Re`) synthesize byte-identical glue
    // names (`__dtor_Re`, `destructor@Re*`), so getFunction(name) silently
    // returns whichever body was inserted first -- binding one module's CI to
    // the other's body (a miscompile). funcId is globally unique; prefer it.
    Function* getFunctionById(uint32_t funcId);
    void mergeFrom(IR&& other);
};

// `ir`'s rodata laid out canonically, in place: its entries ordered by their bytes, identical
// immutable ones merged, each placed as RodataSegment::addBytes places a new one; every
// RODATA_ADDR of its functions and every frozen image's offset moved with it. A module compiled
// in the order this process happened to generate and serve its bodies placed its literals by
// that order, so a cold compile and one over warm images addressed them differently, and its
// pmod held one layout or the other. Run on a module's IR before it is written and linked
// (serializeModule); not on one carrying a static library, whose code is linked against the
// layout as it was.
void canonicalizeRodata(IR& ir);

// The frame destructor IRGen synthesizes for a suspendable body is `__frame_dtor_<mangled>`
// in the body's module; these name it and pair the two in either direction (null if absent).
ISymbol frameDtorMangledName(const Function& body);
Function* frameDtorOf(const Function& body, const CallableRegistry& callables);
Function* frameDtorBodyOf(const Function& dtor, const CallableRegistry& callables);

// Compute Function::maySuspend / Function::maySuspendInActor for every
// function in `ir` via fixed-point iteration over the call graph.
//
// Initialization (direct callers of yielding builtins):
//   - F.maySuspend         = F directly invokes OpRegistry::CORO_YIELD or CALLs
//                            __actor_receive / __actor_receive_tmo /
//                            __check_preempt, or one will be inserted into F
//                            (chargesLoopHeadsInPlace / chargesEntryInPlace):
//                            by Ssa::ReductionCost, or by drop elaboration under
//                            the legacy linear-scan allocator
//   - F.maySuspendInActor  = F.maySuspend OR F directly CALLs the I/O
//                            intrinsics _accept / _connect / _io_read /
//                            _io_write (which yield only when the actor
//                            runtime is intercepting them)
//
// Propagation (transitive): if F CALLs G, F inherits G's flags. Iterates
// to fixed point so chains of any length close. Run before per-function
// drop-elaboration so it can detect indirect suspends — e.g. an actor
// body calling net.io_read (a net module wrapper) which calls _io_read.
//
// The two flavors split the I/O case so coroutine bodies (which fall
// through to sync I/O) don't get false positives.
//
// This is the MARKING (Function::ActorFact), made before any pipeline: a body that
// arrived pipelined takes its pipelined answer instead, and propagation leaves it
// alone. A caller outside a callee's call cycle reads the callee's pipelined answer,
// not this (calleeMaySuspend), so the prediction above decides only for callers in
// the cycle.
void computeMaySuspendAttributes(IR& ir, CallableRegistry& callables);

// Whether a call to the builtin `c` suspends: always (receive, the preempt check), only in an actor
// (the I/O the actor runtime intercepts), or not at all.
enum class BuiltinSuspend { None, Always, InActorOnly };
BuiltinSuspend builtinSuspendKind(const CallableInfo* c, const CallableRegistry& callables);
// The coroutine body `instr` takes the address of (a FUNC_ADDR for __coro_create), or null.
const Function* coroutineBodyAddressed(const Instruction& instr);

// Sets f's pipelined suspend answer from the body its pipeline left: a suspend point it holds (a
// preempt check ReductionCost inserted among them), or a call to a callee that may suspend
// (calleeMaySuspend). Run at the end of each function's pipeline, after its callees outside its
// call cycle were pipelined (the drive). Under `verify`, throws when a caller inside f's call
// cycle may have read the marking's "does not suspend" and the body does.
void finishSuspendFacts(Function& f, const CallableRegistry& callables);

// Whether `callee` may suspend, as `caller` must read it (`inActor`: the caller is an actor body,
// so the actor-only I/O counts). The pipelined answer for a callee outside the caller's call cycle,
// which the drive pipelined first (throws if it was not), and for a body another compile pipelined;
// the marking's for a callee inside the cycle, whose pipeline may not have run yet.
bool calleeMaySuspend(const Function& caller, const Function& callee, bool inActor);

// Whether actor code is charged at all (`actor-module-charging`): off, no preemption check is
// emitted or inserted anywhere, and no charging version is built. Read live, so a test's
// FlagOverride reaches it.
bool actorChargingOn();
// Whether the backend flood runs callees before their callers (and so assigns call components):
// whenever a caller reads its callees' pipelined answers -- their clobber masks (`ipa-clobber`),
// or the suspend facts drop elaboration takes from a callee outside its cycle (actor charging).
bool backendFloodOrdered();
// `ci` is another module's charging version this compile's actor code calls
// (CallableInfo::chargingStub), read as an opaque external in every builder -- may-suspend, the ABI
// clobber set, no facts from its body -- so a body calling it is the same whoever builds it, and a
// build that holds only the callee's interface (a charging build) still guards the call.
bool opaqueChargingCallee(const CallableInfo* ci);
// Rule 1: actor code calls `plain` itself, not its charging version, since it is inert for actors
// (CallableInfo::inertForActors, the callable's fact, which an interface carries: never read off a
// body, which a compile may not have).
bool callPlainFromActor(const CallableInfo* plain);

// Whether Ssa::ReductionCost charges `f` itself (it is not an actor body, whose checks IRGen
// emits): at each loop head, and at entry when `f` is on a call cycle. Read from the marking
// computeMaySuspendAttributes makes, which also treats each charge as a suspend point.
bool chargesLoopHeadsInPlace(const Function& f);
bool chargesEntryInPlace(const Function& f);
// Either of those with somewhere to put the charge: a loop head, or an entry on a call cycle.
// Whether `f` would be charged if it were pipelined now -- for a body that already was (a
// specialization served from the spec store), whether it needs a charging version instead.
bool reductionCostWouldCharge(const Function& f);
// Whether control can loop in `f`: a cycle among the blocks reachable from its entry.
bool hasReachableCycle(const Function& f);

// `actor-reach-debug`: every decision the actor-charging chain makes, one line each on stderr.
// A function is named `name@address`, which tells apart the copies of one name that several
// compiles in the process hold.
bool actorChargeTraceOn();
void actorChargeTrace(const char* fmt, ...);

// Every callable whose address `ir` takes: a FUNC_ADDR's target (a closure takes its target's this
// way) and each function-pointer global's initializer, the imported modules' included. An indirect
// call may reach any of them. First-seen order, each once.
std::vector<const CallableInfo*> addressTakenCallables(const IR& ir, const CallableRegistry& callables);
// The initializers of the program's function-pointer globals, the imported modules' included, in
// declaration order (a target may repeat).
std::vector<const CallableInfo*> functionPointerGlobalTargets(const IR& ir, const CallableRegistry& callables);
