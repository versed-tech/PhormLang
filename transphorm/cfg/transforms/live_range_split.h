#pragma once

// ============================================================================
// Live-range splitting helper
// ============================================================================
//
// The "split a vreg at a use point" primitive. Mirrors the standard
// production-allocator move: when an operand constraint says "this vreg
// must be in physreg P at this instruction" but the vreg has other uses
// elsewhere, the cleanest implementation is to split the live range —
// mint a fresh short-lived vreg whose only role is to satisfy the
// constraint, insert a COPY from the long-lived vreg to it just before
// the constraint point, and rewrite just THAT use. The colourer's biased
// coloring then tries to align the two vregs onto the same physreg via
// the COPY's bias edge; when it succeeds the COPY collapses to a self-
// move and gets dropped by RegRewrite. When it can't (the constraint
// forces a different physreg), the COPY stays as a real MOV — localized
// to the constraint point rather than spread across the live range.
//
// This is the regalloc2 `OperandConstraint::FixedReg` mechanism and the
// libFirm `arch_register_req_t` machinery the colourer's pre-pass uses,
// reduced to its bare primitive. The wrapping pre-pass (which decides
// WHERE to split based on `inphorm::operandConstraints`) lives with
// the consumer that needs it.

#include <inphorm/ir_ops.h>

#include <transphorm/ir_instruction.h>

#include <transphorm/cfg/cfg.h>

#include <vector>


// Identifies which operand slot of an instruction is being split.
enum class UseSlot : uint8_t {
    Rs1,    // instr.rs1
    Rs2,    // instr.rs2
    Rd,     // instr.rd — uses-of-rd, e.g. memory stores (MOV_MR) where rd
            // is actually the base-address operand. Rare; see InstrAccess
            // ::isRdUse for the precise predicate.
};

// Insert a `freshVReg = COPY vreg` immediately before instrs[idx], rewrite
// just the use of vreg at instrs[idx]'s operand `slot`, leave all other
// uses of vreg unchanged. The fresh vreg inherits the FP register-file
// classification from `vreg` (via Function::xmmVirtuals).
//
// Side effects:
//   - Mutates blk->irBlock->instructions (insert + operand rewrite).
//   - Bumps fn->frameMaxValueId if the minted vreg exceeds it.
//   - Adds the fresh vreg to fn->xmmVirtuals iff `vreg` is in there.
//
// Returns the freshly-minted VReg (which the caller can then attach
// constraints/hints to, e.g. via a `requiredColors` or `preferredColors`
// entry in the SsaPipeline). `idx` after the call refers to the SAME
// instruction; the inserted COPY is at `idx - 1` if the caller needs to
// reference it.
//
// PRECONDITIONS:
//   - blk->irBlock != nullptr and idx < blk->irBlock->instructions.size().
//   - The instruction at idx has `vreg` in the operand slot `slot`.
//   - cfg.function is non-null (we need it for frameMaxValueId / xmmVirtuals).
//
// POSTCONDITIONS:
//   - blk->irBlock->instructions.size() is +1.
//   - The instruction formerly at idx is now at idx+1 with its operand
//     slot rewritten to the returned vreg.
//   - No other operand or instruction is touched.
VReg splitAtUse(CFG& cfg, CFGBlock* blk, size_t& idx,
                VReg vreg, UseSlot slot);

// ============================================================================
// insertOnEdge -- place instructions ON a CFG edge, splitting it only if needed
// ============================================================================
//
// GCC's `insert_insn_on_edge` + `commit_edge_insertions`, which is how IRA
// places its region-border moves (`ira-emit.cc:1033`). Note IRA does NOT
// normalise the CFG for this -- it runs `loop_optimizer_init
// (AVOID_CFG_MODIFICATIONS)` and relies on the edge machinery to split ONE edge
// lazily when the insertion needs it. That is the opposite of LLVM, whose loop
// passes rely on `LoopSimplify` normalising the whole function up front.
//
// Three cases, the same as PhiDestruct's per-edge copy placement:
//
//   * CRITICAL edge (pred has >1 successor AND succ has >1 predecessor):
//     mint a block on the edge holding `instrs` + `JMP succ`, and retarget
//     pred's branches (including SWITCH_BR case targets) to it.
//   * pred has exactly ONE successor: insert at pred's tail, before its
//     terminator.
//   * otherwise (pred has several successors but the edge is not critical, so
//     succ has exactly this one predecessor): insert at succ's HEAD, after any
//     leading PHIs. Appending to pred here would land the code AFTER its
//     conditional branch -- i.e. on the FALL-THROUGH edge -- which is the wrong
//     edge whenever succ is the taken (Jcc) target.
//
// PHI SAFETY: when a split block is minted, succ gains a new predecessor in
// place of `pred`. `callArgs` are positional and parallel to `predecessors`, so
// this function snapshots every phi's inputs by predecessor BEFORE the edit (the
// rebuild re-orders every block's predecessor list, not only succ's) and rebuilds
// them afterwards, re-keying `pred`'s value onto the split block in succ. It
// rebuilds edges itself rather than batching, so no caller can observe a
// half-rewired CFG -- batching several edits before one rebuild would leave phis
// keyed to a stale predecessor order.
//
// Returns the block the instructions landed in (pred, succ, or the new split
// block), or nullptr if the edge is not usable. `*splitOut`, when given, reports
// whether a block was minted -- the caller then owes
// `am.invalidate(ChangeKind::Cfg)`; otherwise `ChangeKind::Instrs` suffices.
//
// `deferRebuild` is GCC's split between `insert_insn_on_edge` and
// `commit_edge_insertions`: pass true to batch many edges and rebuild ONCE
// yourself (PhiDestruct does this across a whole function). It is only legal
// when the function has NO PHIs -- the realign needs the post-rebuild predecessor
// ORDER, so it cannot be deferred, and a batched caller with phis would observe
// stale-snapshot corruption. That precondition is CHECKED, once per batch: the
// batch calls cfgRequirePhiFree before its first edge (per edge, the check would
// make a batch edges x function).
CFGBlock* insertOnEdge(CFG& cfg, CFGBlock* pred, CFGBlock* succ,
                       const std::vector<Instruction>& instrs,
                       const char* splitLabel, bool* splitOut,
                       bool deferRebuild);

// Throws, naming `who`, if any block of `cfg` still holds a PHI.
void cfgRequirePhiFree(const CFG& cfg, const char* who);

// insertOnEdge for many edges at once, phis or not: the same three cases per edge, with
// the whole-function work a critical edge needs -- snapshotting every phi, rebuilding
// the edges, realigning every phi -- done ONCE for all of them rather than once per
// edge. Per edge that work would make a pass placing code on N edges O(N x function)
// (294 ms for the spiller's coupling code on a function of 300 loops).
//
// A split takes its edge's place in pred's successor list and succ's predecessor list,
// so no split changes another edge's criticality, and every phi is re-keyed by
// predecessor exactly as one insertOnEdge would. Each (pred, succ) at most once.
// Returns, per edge in order, the block the instructions landed in (nullptr when the
// edge is not usable) and whether a block was minted.
struct EdgeInsertion { CFGBlock* pred; CFGBlock* succ; std::vector<Instruction> instrs; };
struct EdgeInsertResult { CFGBlock* at; bool split; };
std::vector<EdgeInsertResult> insertOnEdges(CFG& cfg, const std::vector<EdgeInsertion>& edges,
                                            const char* splitLabel);

// insertOnEdges for edges the caller has found CRITICAL, each of which must get a block of its
// own: the code is live on that edge only, or, with no instructions, the block itself is what is
// wanted (a loop's preheader). Returns the minted blocks in order; throws, naming `who`, for an
// edge that is not critical.
std::vector<CFGBlock*> insertOnSplitEdges(CFG& cfg, const std::vector<EdgeInsertion>& edges,
                                          const char* splitLabel, const char* who);

