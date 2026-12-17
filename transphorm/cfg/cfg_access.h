#pragma once

// ============================================================================
// CFG access helpers -- the questions InstrAccess answers, asked of a whole block,
// function or loop
// ============================================================================
//
// InstrAccess (ir_access.h) classifies ONE instruction and knows nothing of the CFG.
// These walk the CFG on top of it: flag liveness across a block's end, renames and
// copy edges over every block, the vreg watermark, and the unroller's loop costing.

#include <transphorm/ir_access.h>
#include <transphorm/ir_instruction.h>   // VRegToVReg (CopyClasses)

#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct AsmBlockPayload;   // ir_core.h

// ------------------------------------------------------------------
// Uses and copies, function-wide
// ------------------------------------------------------------------

// SSA: replace every use of each key with its value, chasing chains (a survivor that
// was itself renamed). For a pass that deletes a redundant def and keeps the
// dominating one -- renaming instead of leaving `mov dup, survivor`, which nothing
// after the late CSEs propagates and the coalescer cannot merge while both live.
void applyUseRenames(CFG& cfg, const std::unordered_map<VReg, VReg>& rename);

// The virtuals defined with NO instruction: the parameters (they arrive in ABI registers), the
// hidden return pointer, and a spilled parameter's vreg (homed by cc_lowering's bare slot store).
// What a "has no def" check must not flag. One list for the strict-SSA verifier, SSA construction's
// undef-phi repair and the allocator's dangling-operand audit.
std::unordered_set<VReg> entryDefinedVRegs(const Function& fn);

// Every virtual with a definition: entryDefinedVRegs plus each reachable instruction's def.
std::unordered_set<VReg> definedVRegs(const CFG& cfg);

// How many definitions each virtual has: the reachable instructions that define it, an
// ASM_BLOCK counted once for each of its outputs (which getDef does not surface), and ONE for
// arriving defined at entry (entryDefinedVRegs), so a parameter the body assigns once counts
// two: it is two values. A virtual counted once is one value at every read its def dominates,
// as in SSA; one absent has no definition at all.
std::unordered_map<VReg, int> vregDefCounts(const CFG& cfg);

// Every virtual an instruction of the loop defines (a phi's result included).
std::unordered_set<VReg> loopVRegDefs(const LoopInfo* L);

// Whether the loop is a VECTOR loop: innermost, with an instruction doing vector work
// (InstrAccess::definesVector). The loops the passes treat first: the peeled remainder and
// IVOPTS ahead of the unroller.
bool isVectorLoop(const LoopInfo* L);

// Which loops a loop pass that runs in more than one slot takes: all of them; only the vector
// loops (its run ahead of the unroller, which must leave a loop a later slot still has to
// recognize -- a nest's outer loop, an early-exit loop -- in the shape that slot expects); or all
// BUT the vector loops (the later run, when the early one already took them).
enum class LoopScope : uint8_t { AllLoops, VectorLoops, NonVectorLoops };
bool inLoopScope(const LoopInfo* L, LoopScope scope);

// ------------------------------------------------------------------
// Phi operands by edge
// ------------------------------------------------------------------

// `pred`'s position among `blk`'s predecessors -- the phi operand its edge carries -- or -1.
inline int cfgPredSlot(const CFGBlock* blk, const CFGBlock* pred) {
    for (size_t p = 0; p < blk->predecessors.size(); ++p)
        if (blk->predecessors[p] == pred) return static_cast<int>(p);
    return -1;
}

// The value `phi` (an instruction of `blk`) takes on the edge from `pred`, or NO_REG when
// `pred` is not a predecessor or the phi has no operand for it.
inline VReg cfgPhiArgFrom(const Instruction& phi, const CFGBlock* blk, const CFGBlock* pred) {
    const int p = cfgPredSlot(blk, pred);
    return (p >= 0 && static_cast<size_t>(p) < phi.callArgs.size()) ? phi.callArgs[p] : NO_REG;
}

// Calls `f(dst, src)` for every VALUE copy in a reachable block whose destination and
// source are both virtual: dst is src -- InstrAccess::valueCopySource (a GPR COPY / 64-bit
// MOV_RR, never a zero-extending 32-bit one) or fpCopySource (an XMM move: a scalar's low
// lane is its value). The edge set a value-class union-find joins, the same "same value"
// steps traceSsaCopyOrigin / traceSsaFpOrigin walk.
template <typename F>
void forEachVirtualCopy(const CFG& cfg, F&& f) {
    const Function* fn = cfg.function;
    if (!fn) return;
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            VReg s = InstrAccess::valueCopySource(*fn, in);
            if (s == NO_REG) s = InstrAccess::fpCopySource(*fn, in);
            if (x64::isVirtualReg(in.rd) && x64::isVirtualReg(s)) f(in.rd, s);
        }
    }
}

// Value classes over copies: a union-find seeded with every forEachVirtualCopy edge, so two
// vregs in one class hold one value -- the move-related names the coalescer merges, which a
// "two names, one register" audit must not call a clobber. `unite` adds an equality a caller
// proves (a reload from the slot a value was stored to). A vreg never seen is its own class.
// One structure for the allocator's two value-flow audits.
struct CopyClasses {
    VRegToVReg parent;
    VReg find(VReg v);
    void unite(VReg a, VReg b);   // a's class joins b's
};
CopyClasses copyClassesOf(const CFG& cfg);

// Calls `visit(block, idx, payload)` for every ASM_BLOCK in a reachable block: the one walk
// the asm checks, the spiller's asm budgets and PHORM_VERIFY's asm capture share.
void forEachAsmBlock(const CFG& cfg, const std::function<void(CFGBlock&, size_t, const AsmBlockPayload&)>& visit);

// Calls `f(block, instr, uses)` for every instruction in a reachable block, `uses` its
// getUses list (NO_REG entries included).
template <typename F>
void forEachReachableInstrUses(const CFG& cfg, F&& f) {
    VRegList uses;
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            uses.clear();
            InstrAccess::getUses(in, uses);
            f(static_cast<const CFGBlock*>(blk.get()), in, static_cast<const VRegList&>(uses));
        }
    }
}

// Sweeps the reachable blocks with IR, in block order, until a whole sweep has
// `step(block)` return false (nothing changed) for every one of them.
template <typename Step>
void sweepToFixpoint(CFG& cfg, Step&& step) {
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto& bp : cfg.blocks) {
            CFGBlock* b = bp.get();
            if (!b->reachable || !b->irBlock) continue;
            if (step(b)) changed = true;
        }
    }
}

// Fill `cfg.function->slotLayout` from the STACK_ALLOC markers in `cfg`, so a
// consumer can ask which OBJECT a frame offset belongs to. Idempotent and
// cheap: it returns immediately once the map is populated.
//
// IT MUST BE CALLED BEFORE THE FIRST CONSUMER, WHICH IS NOT DROP ELABORATION:
// drop elaboration runs AFTER the SSA pipeline, while `boundIndexedAccess` asks
// during LICM. With no layout published every indexed access is unbounded and
// every fixed field of the same object may-aliases it.
void publishSlotLayout(CFG& cfg);

// ------------------------------------------------------------------
// The vreg watermark
// ------------------------------------------------------------------

// One past the highest VReg number used anywhere in the CFG -- i.e. the
// exclusive upper bound of the vreg space, which is exactly the length a
// dense vreg-indexed table needs.
uint32_t computeMaxVReg(const CFG& cfg);   // a register NUMBER (one past the highest), not a register

// Strict SSA over every reachable instruction: each vreg's def and its whole-function use
// count (InstrAccess::getUses, the canonical extractor -- rs1/rs2/callArgs/...). `visit`, when
// set, sees each instruction in the same walk, for a pass that counts something else too.
// The def pointers stay valid while the pass only rewrites instructions in place.
struct SsaDefUse {
    std::unordered_map<VReg, Instruction*> defOf;
    VRegToU32 useCount;   // count semantic: 0 = no uses; sized to the vreg watermark
    int uses(VReg r) const { return static_cast<int>(vrU32::get(useCount, r)); }
};
SsaDefUse buildSsaDefUse(CFG& cfg, const std::function<void(Instruction&, CFGBlock&)>& visit);

// The def of `v`, looking back through single-use FP register copies: the chain an
// inlined helper leaves between a value and its one reader (bit_cast's local, its return,
// its argument). `copies` receives each copy passed, all dead once the caller folds the
// def into that reader. Null when a link has another reader, `v` is not virtual, or the
// chain runs past eight copies.
Instruction* singleUseDefThroughFpCopies(const SsaDefUse& du, const Function& fn, VReg v,
                                         std::vector<Instruction*>& copies);

// Record that block `blockId` defines `v`, in a dense per-vreg table of def-block sets (the
// input SSA construction places phis from): grows the table to `v` and a fresh set to
// `numBlocks` bits as needed. An empty slot means "no defs".
void markDefBlock(std::vector<BitVector>& defBlocks, VReg v, size_t blockId, size_t numBlocks);

// ------------------------------------------------------------------
// Control flow and flags, per block
// ------------------------------------------------------------------

// Is `block`'s LAST instruction its only control-flow instruction? The
// precondition every "fold B into its predecessor A" transform needs:
// the merge atom pops only A's TRAILING terminator, so an earlier Jcc
// would survive and point at the block that just got cleared. Note a
// successor's `predecessors` list is DEDUPED, so `jne B ; ... ; jmp B`
// (both edges from one block) cannot be caught by a predecessor count --
// it has to be caught here.
bool endsWithSoleTerminator(const BasicBlock* block);

// InstrAccess::flagsDeadAfterInBlock, continued across the block's end: flags
// reaching it are dead when every successor overwrites them before reading any.
// Blocks are entered at their head, so a successor's first instructions are its
// whole view of them.
bool flagsDeadAfter(const CFGBlock& block, size_t at, const Function& fn);

// The same question at `block`'s head: does any path from its entry read the flags
// before overwriting them? An edge newly made INTO a block must set what it reads.
bool flagsDeadAtEntry(const CFGBlock& block, const Function& fn);

// Does the instruction at `at` set flags that something after it reads? Then it cannot
// be replaced by an instruction that sets none -- a constant (ConstProp), a copy or
// nothing at all (CSE) -- even when its VALUE is known: the abs lowering's
// `neg t, x ; cmovs` selects on the NEG's sign flag.
bool flagsReadAfter(const CFGBlock& block, size_t at, const Function& fn);

// ------------------------------------------------------------------
// Loop and body cost (per-instruction cost is InstrAccess::instrCost)
// ------------------------------------------------------------------

// A loop body containing ANY call is never charged less than this. The rule
// is structural rather than name-based: charging pure instruction counts
// makes a loop whose body is one 256KB memcpy charge ~11, so the actor
// preempts 10x LESS often (tail latency 42.6us -> 356.6us). That body's true
// cost wants a call weight near 5260 -- about 1000x what a trivial callee
// wants -- so no single weight serves both, and an opaque callee gets a floor.
//
// Call-FREE loops are unaffected and get the accurate low charge.
constexpr int kCallBodyFloor = 100;

// Static cost of running `blocks` once (CFGBlock* or unique_ptr<CFGBlock> elements), summing
// instrCost, with the call-body floor. See instrCost for why `checkCost` is the caller's.
template <class Blocks>
int blocksBodyCost(const Blocks& blocks, int checkCost) {
    int cost = 0;
    bool hasCall = false;
    for (const auto& B : blocks) {
        if (!B || !B->reachable || !B->irBlock) continue;
        for (const auto& in : B->irBlock->instructions) {
            if (InstrAccess::isOpaqueCall(in)) hasCall = true;
            cost += InstrAccess::instrCost(in, checkCost);
        }
    }
    if (hasCall && cost < kCallBodyFloor) cost = kCallBodyFloor;
    return cost;
}

// Static cost of one iteration of `L`.
int loopBodyCost(const LoopInfo* L, int checkCost);

// Loop body size AS IT WILL BE EMITTED -- the unroller's code-size budget.
//
// WHY THIS IS NOT loopBodyCost. The unroller runs BEFORE FoldAddrModes,
// FoldLoadIntoAlu and BSwapRecognize, so the IR it sees still holds every
// address term those passes are about to absorb into a SIB operand.
// Charging for them makes a body look several times larger than the code
// that will exist: sha1's W expansion counts 37 here and emits ~6 per
// element, so `cost * U <= budget` would refuse U=8 for a loop with ten
// spare registers.
//
// GCC's RTL unroller runs after cse1/fwprop1/cprop1/pre/cse_local, so
// `loop->ninsns` already counts near-final insns, and it then takes
// `min(max-unrolled-insns / ninsns, max-average-unrolled-insns / av_ninsns,
// max-unroll-times)` = min(200/n, 80/n_av, 8). The budget constant here is
// gcc's 200, so the count on the other side of the division has to be what
// gcc counts, not raw pre-fold IR.
//
// The FULL-unroll path discounts the same way (estimateFoldedCopySize).
//
// The estimate only ever SHRINKS a body, so an inaccurate answer unrolls
// somewhat too eagerly and never rejects a loop the plain count accepts.
// Call-bearing bodies keep kCallBodyFloor unchanged.
int loopBodyCostFolded(const LoopInfo* L);

// The defs in `L` whose defining instruction the address matcher will
// absorb into a SIB operand, so they cost no emitted instruction.
//
// Shared by BOTH unroll cost models -- loopBodyCostFolded (partial) and
// estimateFoldedCopySize (full) -- so neither counts address arithmetic that
// FoldAddrModes removes immediately afterwards. Computing it in one place keeps
// the two budgets commensurable; a second copy would drift and the two paths
// would disagree about the size of the same loop.
void collectAddressFoldedDefs(const LoopInfo* L, std::unordered_set<VReg>& out);
