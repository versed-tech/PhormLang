#include <transphorm/cfg/transforms/cfg_simplify.h>

#include <inphorm/instr_table.h>   // rflag
#include <inphorm/x64_regs.h>  // x64::isVirtualReg

#include <transphorm/cfg_pass_timer.h>   // per-sweep timing (PHORM_COMPILE_TIMINGS)
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>  // Instruction
#include <transphorm/op_registry.h>     // Op, OpRegistry, isFusedJcc
#include <transphorm/phorm_flags.h>           // kNoCfgSimplify, kNoTailMerge, kFoldConstBranch

#include <transphorm/cfg/analyses/affine_iv.h> // evalConstJcc / isSignedOrderedJump
#include <transphorm/cfg/analyses/available_exprs.h>   // exprKey -- the common-code hoist's identity
#include <transphorm/cfg/analyses/const_operand.h>     // ConstOperandResolver -- a constant branch's operands
#include <transphorm/cfg/analyses/dominance.h> // DominanceAnalysis -- foldDominatedBranches' idom walk
#include <transphorm/cfg/analyses/loops.h>     // LoopAnalysis -- the loop-entry decline
#include <transphorm/cfg/analyses/mention_index.h>   // a compare chain's escape check
#include <transphorm/cfg/analysis.h>           // AnalysisManager (am.invalidate)
#include <transphorm/cfg/cfg.h>                // CFG, BasicBlock, CFGBlock, Function
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>          // CFG_DEBUG_PRINT, cfgDebugActive
#include <transphorm/cfg/transforms/cfg_edit.h>              // phi snapshot / realign
#include <transphorm/cfg/transforms/dominating_condition.h>  // findGuardTail / decidedByDominatingGuard
#include <transphorm/cfg/transforms/licm.h>                  // isSpeculativeHoistOp -- the common-code hoist's speculation tier
#include <transphorm/cfg/transforms/loop_invariance.h>       // buildDefInstrMap
#include <transphorm/cfg/verify.h>                           // checkStrictSsa after each rule (PHORM_VERIFY)
#include <transphorm/cfg/vreg_minter.h>        // VRegMinter -- the range fold's offset value

#include <algorithm>
#include <functional>   // std::greater: the hoist's erase order
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ============================================================================
// CFGSimplify (Tier B, machine-level) -- moved verbatim from pipeline.cpp as the
// The transform functions stay
// file-static; only simplifyCfgMachine is exported (declared in the header).
// ============================================================================

// ============================================================================
// hoistIdenticalEdgeCopies -- collapse redundant phi.split critical-edge
// trampolines (#209).
//
// PhiDestruct creates a `phi.split` block per critical edge (pred -> succ
// where pred has >1 successor) to hold the phi-destruction copies on that
// edge only. After CopyElim coalesces what it can, what often remains for
// a return-value / exit phi is a sequence of phi.split blocks each
// containing IDENTICAL copies (e.g. `mov rax, r8 ; jmp end`) -- the same
// source physreg flowing into the same dst physreg from every pred. The
// per-edge split was a conservative choice ; when ALL edges carry the
// same copy(s), the copies could just as well live at the START of the
// target block, and the splits collapse via foldEmptyJumpBlocks.
//
// Algorithm : for each block T with > 1 predecessors, check if every pred
// is a "[K copies] + JMP T" trampoline AND all preds' copy sequences are
// IDENTICAL. If so, prepend those copies to T's first instruction and
// strip them from each trampoline (which then becomes a pure-JMP, eligible
// for the next foldEmptyJumpBlocks pass).
//
// Concrete on int_alu_mix : 3 phi.split blocks `mov rax, r8 ; jmp
// rangefor.end` collapse into a single `mov rax, r8` at rangefor.end's
// head. Costs a one-time MOV in the target (was N times anyway, one per
// edge -- same dynamic count) and trades it for N fewer branches (the
// extra JMPs that block_layout couldn't fall-through past).
//
// Safe : the prepended copies execute exactly once per entry to T (they
// were already running on each edge ; same dynamic count). All
// predecessors continue to land at T via the surviving JMPs, so control
// flow is preserved bit-for-bit.
// ============================================================================
static bool hoistIdenticalEdgeCopies(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn || fn->blocks.size() < 2) return false;

    // Recognize the trampoline shape : the block's instructions are a
    // (possibly-empty) sequence of "safe copy" ops followed by a single
    // X86_JMP to `expectedTarget`. Returns the count of copy ops on
    // success, or SIZE_MAX on mismatch.
    //
    // "Safe copy" : MOV_RR or MOV_RI between physregs (no flags-clobber
    // concern at this stage, no memory side-effect). We deliberately
    // exclude memory ops (MOV_RM/MOV_MR) -- hoisting a load could change
    // observable memory ordering on speculative paths.
    auto isSafeCopy = [](Op op) {
        return op == Op::MOV_RR || op == Op::MOV_RI;
    };
    auto countLeadingCopiesThenJmpTo =
        [&](BasicBlock* b, BasicBlock* expectedTarget) -> size_t {
            if (!b || b->instructions.empty()) return SIZE_MAX;
            size_t n = b->instructions.size();
            if (n < 1) return SIZE_MAX;
            // Last instr must be `JMP expectedTarget`.
            const Instruction& last = b->instructions[n - 1];
            if (last.op != Op::X86_JMP || last.targetBlock != expectedTarget)
                return SIZE_MAX;
            // All other instrs must be safe copies.
            for (size_t i = 0; i + 1 < n; ++i) {
                if (!isSafeCopy(b->instructions[i].op)) return SIZE_MAX;
            }
            return n - 1;  // number of copy instructions
        };

    // Two trampolines match if they have IDENTICAL copy sequences (op + rd
    // + rs1 + imm in order).
    auto copySeqsMatch = [&](BasicBlock* a, BasicBlock* b, size_t copyCount) {
        for (size_t i = 0; i < copyCount; ++i) {
            const Instruction& ia = a->instructions[i];
            const Instruction& ib = b->instructions[i];
            if (ia.op != ib.op) return false;
            if (ia.rd != ib.rd) return false;
            if (ia.rs1 != ib.rs1) return false;
            if (ia.op == Op::MOV_RI && ia.imm != ib.imm) return false;
        }
        return true;
    };

    bool changed = false;
    // Iterate blocks ; for each potential target T, examine its CFG-level
    // predecessors. We need cfg.blocks (CFGBlock) for the pred list since
    // BasicBlock only knows successors.
    for (auto& cb : cfg.blocks) {
        if (!cb || !cb->irBlock || !cb->reachable) continue;
        if (cb->predecessors.size() < 2) continue;
        CFGBlock* T = cb.get();

        // Step 1 : every pred must be a "K-copies + JMP T" trampoline.
        // Use the FIRST pred's copy count as the reference ; all others
        // must match.
        size_t refCount = SIZE_MAX;
        BasicBlock* refIr = nullptr;
        bool allMatch = true;
        std::string declineReason;   // COLOR_TRACE/CFG_DEBUG: why the fold was declined
        for (CFGBlock* p : T->predecessors) {
            if (!p || !p->irBlock) { allMatch = false; declineReason = "a predecessor is null"; break; }
            // A pred that fall-throughs (no terminator, or terminator !=
            // JMP-to-T) doesn't match this pattern.
            size_t c = countLeadingCopiesThenJmpTo(p->irBlock, T->irBlock);
            if (c == SIZE_MAX) {
                allMatch = false;
                declineReason = "pred " + blockId(p) +
                                " is not a [copies; JMP->T] trampoline";
                break;
            }
            // The pred MUST have T as its sole successor for this fold
            // to be safe -- otherwise the copies would have to execute
            // on a path that doesn't reach T, changing semantics.
            if (p->successors.size() != 1 || p->successors[0] != T) {
                allMatch = false;
                declineReason = "pred " + blockId(p) +
                                " has >1 successor (copies would run off-path)";
                break;
            }
            if (refCount == SIZE_MAX) {
                refCount = c;
                refIr = p->irBlock;
            } else {
                if (c != refCount) {
                    allMatch = false;
                    declineReason = "copy-count mismatch (" + std::to_string(c) +
                                    " vs ref " + std::to_string(refCount) + ")";
                    break;
                }
                if (!copySeqsMatch(refIr, p->irBlock, refCount)) {
                    allMatch = false;
                    // Detail the FIRST differing copy so the "one odd edge blocks
                    // the fold" case (e.g. strfind's `mov r11,r10` x3 + `mov r11,r3`)
                    // is visible: which register the odd pred carries vs the rest.
                    declineReason = "copy-seq mismatch: pred " + blockId(p) +
                        " copy0=(rd=v" +
                        std::to_string(p->irBlock->instructions[0].rd.num()) + ",rs1=v" +
                        std::to_string(p->irBlock->instructions[0].rs1.num()) + ") vs ref " +
                        refIr->label.c_str() + " copy0=(rd=v" +
                        std::to_string(refIr->instructions[0].rd.num()) + ",rs1=v" +
                        std::to_string(refIr->instructions[0].rs1.num()) + ")";
                    break;
                }
            }
        }
        if (!allMatch || refCount == 0 || refCount == SIZE_MAX) {
            // Only trace declines where at least one pred WAS a trampoline (a real
            // phi.split merge candidate) -- otherwise every ordinary join spams.
            if (cfgDebugActive() && refCount != SIZE_MAX &&
                T->predecessors.size() >= 2 && !declineReason.empty())
                CFG_DEBUG_PRINT("HoistEdgeCopies",
                    "%s: DECLINE fold into %s (%zu preds): %s\n",
                    fn->name.c_str(), blockId(T).c_str(),
                    T->predecessors.size(), declineReason.c_str());
            continue;
        }

        // Step 2 : prepend the copies to T (in their original order), then
        // strip them from each pred (leaving just the JMP, ready for
        // foldEmptyJumpBlocks).
        auto& tIns = T->irBlock->instructions;
        for (size_t i = 0; i < refCount; ++i) {
            tIns.insert(tIns.begin() + i, refIr->instructions[i]);
        }
        for (CFGBlock* p : T->predecessors) {
            auto& pIns = p->irBlock->instructions;
            // Erase the first `refCount` copies, leaving the trailing JMP.
            pIns.erase(pIns.begin(), pIns.begin() + refCount);
        }
        CFG_DEBUG_PRINT("HoistEdgeCopies",
            "%s: hoisted %zu identical copy(s) from %zu trampolines into %s\n",
            fn->name.c_str(), refCount, T->predecessors.size(),
            blockId(T).c_str());
        changed = true;
    }
    return changed;
}

// ============================================================================
static bool foldEmptyJumpBlocks(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn || fn->blocks.size() < 2) return false;
    BasicBlock* entry = fn->blocks.front().get();

    // `targetBlock` shares a union with imm/funcName/funcPtr, so it is only a
    // valid pointer on jump instructions -- hence the isJumpOp guards below.

    // A trampoline = exactly one instruction, an unconditional X86_JMP to some
    // OTHER block. Never the entry block (must stay first), never a self-jump.
    auto trampTarget = [&](BasicBlock* b) -> BasicBlock* {
        if (b == entry || b->instructions.size() != 1) return nullptr;
        const Instruction& in = b->instructions[0];
        if (in.op != Op::X86_JMP || !in.targetBlock || in.targetBlock == b)
            return nullptr;
        return in.targetBlock;
    };
    // Follow a chain of trampolines to the first non-trampoline block; a cycle
    // of all-trampolines (degenerate infinite loop) stops at its entry.
    auto resolve = [&](BasicBlock* t) -> BasicBlock* {
        std::unordered_set<BasicBlock*> seen;
        BasicBlock* cur = t;
        for (BasicBlock* nxt; (nxt = trampTarget(cur)) != nullptr; cur = nxt)
            if (!seen.insert(cur).second) break;
        return cur;
    };

    bool changed = false;
    for (auto& bb : fn->blocks)
        for (Instruction& in : bb->instructions) {
            if (isJumpOp(in.op) && in.targetBlock) {
                BasicBlock* r = resolve(in.targetBlock);
                if (r != in.targetBlock) { in.targetBlock = r; changed = true; }
            }
            // SWITCH_BR carries default in targetBlock + N case targets in
            // switchCases. Resolve all of them through trampolines too --
            // otherwise the trampoline cleanup below deletes a case body's
            // intermediate JMP block, leaving switchCases[k].target dangling.
            if (in.op == OpRegistry::SWITCH_BR) {
                if (in.targetBlock) {
                    BasicBlock* r = resolve(in.targetBlock);
                    if (r != in.targetBlock) { in.targetBlock = r; changed = true; }
                }
                for (auto& c : in.switchCases) {
                    if (!c.target) continue;
                    BasicBlock* r = resolve(c.target);
                    if (r != c.target) { c.target = r; changed = true; }
                }
            }
        }
    if (!changed) return false;

    // Anything still targeted (or the entry) must be kept; the rest of the
    // trampolines are now unreachable and can be dropped.
    std::unordered_set<BasicBlock*> referenced{entry};
    for (auto& bb : fn->blocks)
        for (Instruction& in : bb->instructions) {
            if (isJumpOp(in.op) && in.targetBlock) referenced.insert(in.targetBlock);
            if (in.op == OpRegistry::SWITCH_BR) {
                if (in.targetBlock) referenced.insert(in.targetBlock);
                for (const auto& c : in.switchCases)
                    if (c.target) referenced.insert(c.target);
            }
        }

    std::unordered_set<BasicBlock*> dead;
    for (auto& bb : fn->blocks)
        if (trampTarget(bb.get()) && !referenced.count(bb.get()))
            dead.insert(bb.get());

    if (!dead.empty()) cfgEraseBlocks(cfg, dead);
    else cfg.rebuildEdges();
    CFG_DEBUG_PRINT("BranchFold", "%s: folded %zu trampoline block(s)\n",
                    fn->name.c_str(), dead.size());
    return true;
}

// ============================================================================
// tailMergeBlocks -- merge whole blocks with IDENTICAL machine content
// (LLVM `BranchFolding::TailMergeBlocks`, whole-block subset).
//
// PhiDestruct splits every critical edge into its own `phi.split` trampoline;
// when two edges carry the same copies to the same successor (strfind's
// `mov r11,r10 ; jmp while.end` x2) they are byte-identical blocks that no
// existing pass collapses -- `hoistIdenticalEdgeCopies` is all-or-nothing per
// target (one differing edge or a branch-pred blocks the whole fold), and
// `foldEmptyJumpBlocks` only removes EMPTY trampolines (these carry a copy the
// coalescer didn't kill). Duplicated return epilogues (`mov eax,-1 ; ... ; ret`
// across two exits) are the same shape. This finds any group of identical
// blocks, keeps one, and redirects every branch/switch-case targeting the
// others to the survivor -- one fewer block + one fewer taken branch each.
//
// Sound at this stage (post-PhiDestruct, post-color, pre-layout): edges are
// EXPLICIT terminators (no implicit fall-through yet), so a block's behavior is
// fully determined by its instruction fields + branch targets. Two blocks with
// identical instructions AND identical targets are interchangeable; redirecting
// a predecessor from one to the other preserves control flow and data
// bit-for-bit. Restricted to blocks whose ops are FULLY field-captured (pure
// compute / mem load / mem store / branch / ret) -- CALL / SWITCH_BR / DROP /
// ASM_BLOCK / SCOPE / ALLOC carry uncompared side-channel state (funcName,
// switchCases, allocScopeId, asm payload) and make a block non-mergeable.
static bool tailMergeBlocks(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn || fn->blocks.size() < 3) return false;
    static const bool noTailMerge = kNoTailMerge.asBool();
    if (noTailMerge) return false;
    BasicBlock* entry = fn->blocks.front().get();

    // Jump-with-a-targetBlock (excludes RET/RETURN, which carry no target, and
    // SWITCH_BR, whose case targets each caller handles separately).
    // An op is mergeable iff its full behavior is captured by the fields
    // instrEq compares. The STATIC Op enum (op < NUM_OPS) is exactly the real
    // x86 machine instructions (mov/arith/cmp/lea/movx/push/pop/ret/jumps/sse)
    // -- all fully described by (op, regs, flags, size, scale, disp, imm |
    // targetBlock). The RUNTIME-registered ops (op >= NUM_OPS: CALL /
    // CALL_INDIRECT / DROP / SWITCH_BR / PHI / SPILL / RELOAD / SCOPE_* /
    // ALLOC_LOCALS / STACK_ALLOC / MEM_COPY / GLOBAL_ADDR / fused CMP_RI_J* /
    // TAIL_JMP / ...) carry uncompared side-channel state (funcName, switchCases,
    // allocScopeId, symbol ids) -- exclude the whole set with one bound check.
    // ASM_BLOCK is the sole static op with an opaque inner payload -> exclude.
    auto mergeSafeOp = [&](Op op) {
        return op < Op::NUM_OPS && op != Op::ASM_BLOCK;
    };
    // A NOP is a deleted instruction (CSE and LoadCSE leave one where they rename), with no
    // behavior: it neither vetoes a block nor makes two blocks differ. It is a runtime op,
    // so mergeSafeOp alone refused every block holding one -- memchr_scalar's seven
    // identical early exits stayed seven once SSA CSE renamed instead of copying.
    auto realInstrs = [&](BasicBlock* b) {
        std::vector<Instruction*> r;
        for (Instruction& in : b->instructions)
            if (in.op != OpRegistry::NOP) r.push_back(&in);
        return r;
    };
    auto blockMergeable = [&](BasicBlock* b) {
        if (b == entry) return false;
        const auto r = realInstrs(b);
        if (r.empty()) return false;
        for (const Instruction* in : r)
            if (!mergeSafeOp(in->op)) return false;
        Op last = r.back()->op;
        return isJumpOp(last) || last == Op::X86_RET;   // self-contained terminator
    };
    // blockMergeable admits encoder ops only (mergeSafeOp), the payload helper's domain.
    auto instrEq = [&](const Instruction& a, const Instruction& b) {
        return a.rd == b.rd && InstrAccess::payloadEqual(a, b);
    };
    auto blockEq = [&](BasicBlock* a, BasicBlock* b) {
        const auto ra = realInstrs(a), rb = realInstrs(b);
        if (ra.size() != rb.size()) return false;
        for (size_t i = 0; i < ra.size(); ++i)
            if (!instrEq(*ra[i], *rb[i])) return false;
        return true;
    };
    // Over exactly what blockEq compares (rd and the full payload, a jump's target included):
    // hashing only op / rd / rs1 / imm put every `jmp X` block in one bucket, and its
    // pairwise compare grew with the square of the bucket.
    auto hashBlock = [&](BasicBlock* b) -> size_t {
        const auto r = realInstrs(b);
        size_t h = 1469598103934665603ull ^ r.size();
        for (const Instruction* p : r) {
            const Instruction& in = *p;
            h = (h ^ static_cast<size_t>(in.rd.num())) * 1099511628211ull;
            h = (h ^ InstrAccess::payloadHash(in)) * 1099511628211ull;
        }
        return h;
    };

    // Bucket mergeable blocks by structural hash; within a bucket, map each
    // duplicate (victim) to the earliest identical block (survivor).
    std::unordered_map<size_t, std::vector<BasicBlock*>> buckets;
    for (auto& bb : fn->blocks)
        if (blockMergeable(bb.get())) buckets[hashBlock(bb.get())].push_back(bb.get());

    std::unordered_map<BasicBlock*, BasicBlock*> remap;   // victim -> survivor
    for (auto& [h, group] : buckets) {
        if (group.size() < 2) continue;
        for (size_t i = 0; i < group.size(); ++i) {
            if (remap.count(group[i])) continue;          // already a victim
            for (size_t j = i + 1; j < group.size(); ++j)
                if (!remap.count(group[j]) && blockEq(group[i], group[j])) {
                    remap[group[j]] = group[i];
                    // One access now stands for both: it names a field only if both did. (The
                    // registers may hold another field's address on the victim's paths.)
                    const auto kept = realInstrs(group[i]), gone = realInstrs(group[j]);
                    for (size_t k = 0; k < kept.size(); ++k)
                        if (kept[k]->fieldTag != gone[k]->fieldTag) kept[k]->fieldTag = 0;
                }
        }
    }
    if (remap.empty()) return false;

    // A survivor is never itself a victim (skipped above), so a one-level
    // resolve is sufficient -- no chains.
    auto resolve = [&](BasicBlock* t) -> BasicBlock* {
        auto it = remap.find(t);
        return it == remap.end() ? t : it->second;
    };
    for (auto& bb : fn->blocks)
        for (Instruction& in : bb->instructions) {
            if (isJumpOp(in.op) && in.targetBlock) in.targetBlock = resolve(in.targetBlock);
            if (in.op == OpRegistry::SWITCH_BR) {
                if (in.targetBlock) in.targetBlock = resolve(in.targetBlock);
                for (auto& c : in.switchCases)
                    if (c.target) c.target = resolve(c.target);
            }
        }

    // Remove the victims (the caller invalidates the analysis cache).
    std::unordered_set<BasicBlock*> dead;
    for (auto& [v, s] : remap) dead.insert(v);
    cfgEraseBlocks(cfg, dead);
    CFG_DEBUG_PRINT("TailMerge", "%s: merged %zu duplicate block(s)\n",
                    fn->name.c_str(), dead.size());
    return true;
}

// ============================================================================
// mergeBlockIntoPredecessor (LLVM SimplifyCFG `MergeBlockIntoPredecessor` /
// GCC `merge_blocks`). A block B with exactly ONE predecessor P, where P
// has exactly ONE successor (B) and ends in `jmp B`, is a straight-line
// continuation of P: splice B's instructions onto P (dropping the jmp) and drop
// B. Fuses the split `rangefor.advance`+`rangefor.latch` (and every trivial
// single-entry straight line) into one block -- shrinking the CFG toward clang's
// (18 -> fewer), which is what lets MBP findBestLoopTop's pattern-2 see a latch
// with >1 predecessors.
//
// Sound with NO op restriction (unlike tail-merge, which COMPARES blocks): P and
// B always execute in sequence, so concatenating their instruction streams is
// behaviour-preserving for any content. Since B has a single predecessor, no
// other block references it, so no retargeting is needed. Does all
// non-overlapping merges per call (a `touched` block joins at most one merge);
// the driver's fixpoint collapses longer chains over successive passes.
// The predecessor B merges into: B is reachable, not the entry, has exactly one predecessor
// P (not itself), and is P's only successor -- a single-entry straight-line continuation of P.
// Null otherwise.
static CFGBlock* straightLinePredecessor(CFGBlock* B, const BasicBlock* entry) {
    if (!B->irBlock || !B->reachable || B->irBlock == entry) return nullptr;
    if (B->predecessors.size() != 1) return nullptr;
    CFGBlock* P = B->predecessors[0];
    if (P == B || !P->irBlock) return nullptr;
    if (P->successors.size() != 1 || P->successors[0] != B) return nullptr;
    return P;
}

static bool mergeBlockIntoPredecessor(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn || fn->blocks.size() < 2) return false;
    BasicBlock* entry = fn->blocks.front().get();

    std::unordered_set<BasicBlock*> dead, touched;
    for (auto& cb : cfg.blocks) {
        CFGBlock* B = cb.get();
        CFGBlock* P = straightLinePredecessor(B, entry);
        if (!P) continue;
        if (touched.count(P->irBlock) || touched.count(B->irBlock)) continue;
        auto& pi = P->irBlock->instructions;
        if (pi.empty() || pi.back().op != Op::X86_JMP || pi.back().targetBlock != B->irBlock)
            continue;
        // P's trailing `jmp B` must be its ONLY control-flow instruction. A block
        // like `... ; je B ; jmp B` (both edges to B -- a foldBranchToCommonDest
        // shape) de-dupes to a single successor B, so the size==1 check above
        // passes; but dropping only the trailing jmp would leave the earlier
        // `je B` dangling at a deleted block. Require no earlier branch/ret/switch.
        if (!endsWithSoleTerminator(P->irBlock)) continue;
        pi.pop_back();                                   // drop `jmp B`
        pi.insert(pi.end(), B->irBlock->instructions.begin(),
                  B->irBlock->instructions.end());       // splice B onto P
        dead.insert(B->irBlock);
        touched.insert(P->irBlock);
        touched.insert(B->irBlock);
    }
    if (dead.empty()) return false;

    cfgEraseBlocks(cfg, dead);   // the caller invalidates the analysis cache
    CFG_DEBUG_PRINT("CfgSimplify", "%s: merged %zu block(s) into predecessor\n",
                    fn->name.c_str(), dead.size());
    return true;
}

// foldBranchToCommonDest -- a block ending in `<cond-branch> T ; jmp T` (both
// edges to the SAME block T; e.g. an if-diamond both of whose arms were folded
// to the merge, or the enum-copy `je copy.merge ; jmp copy.merge`) collapses to
// an unconditional `jmp T` by dropping the redundant conditional. Turns the block
// single-successor, which then lets mergeBlockIntoPredecessor fuse it. (LLVM
// SimplifyCFG FoldBranchToCommonDest / GCC's conditional-jump-to-same simplify.)
// The compare the branch read goes too when its flags are dead: this runs after
// allocation, where no DCE follows, so a compare left "for DCE" reached the final
// code (`test rax, rax ; test rdi, rdi` in string.ensure_capacity). Sound: both
// edges already went to T.
static bool foldBranchToCommonDest(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn) return false;
    std::unordered_set<const BasicBlock*> folded;
    for (auto& bb : fn->blocks) {
        auto& in = bb->instructions;
        size_t n = in.size();
        if (n < 2) continue;
        if (in[n - 1].op != Op::X86_JMP || !in[n - 1].targetBlock) continue;
        if (!isCondJumpOp(in[n - 2].op)) continue;
        if (in[n - 2].targetBlock != in[n - 1].targetBlock) continue;  // both -> T
        in.erase(in.begin() + static_cast<std::ptrdiff_t>(n - 2));      // drop the cond branch
        folded.insert(bb.get());
    }
    if (folded.empty()) return false;
    cfg.rebuildEdges();
    size_t compares = 0;
    for (auto& cb : cfg.blocks) {
        if (!cb->irBlock || !folded.count(cb->irBlock)) continue;
        auto& in = cb->irBlock->instructions;
        if (in.size() < 2) continue;
        const size_t at = in.size() - 2;
        if (!isFlagSettingCompare(in[at].op) || InstrAccess::getDef(in[at]) != NO_REG) continue;
        if (!flagsDeadAfter(*cb, at, *fn)) continue;
        CFG_DEBUG_PRINT("CfgSimplify", "%s: %s drops dead %s\n", fn->name.c_str(),
                        blockId(cb.get()).c_str(), renderInstr(in[at]).c_str());
        in.erase(in.begin() + static_cast<std::ptrdiff_t>(at));
        ++compares;
    }
    CFG_DEBUG_PRINT("CfgSimplify", "%s: folded %zu conditional(s) to common dest, %zu compare(s)\n",
                    fn->name.c_str(), folded.size(), compares);
    return true;
}


// foldConstantCondBranch -- a block ending `<cond-branch> T ; jmp F` whose CMP compares
// two KNOWN CONSTANTS has only one reachable successor, so the conditional is dead
// weight: keep the edge the condition selects and drop the other. The now-dead CMP is
// left for DCE, exactly as foldBranchToCommonDest leaves its own.
//
// Runs in the PRE-SSA worklist (pipeline.cpp, beside ConstProp), not in the drivers
// below: dropping the edge is what leaves ONE reaching def where a merge of an inlined
// body's return paths was, and only then can ConstProp fold it and StrengthReduce see a
// constant divisor. `deque`'s `_deque_block_cap<T>()` is the case -- it reduces to
// `4096/sizeof(T)` but kept all three returns merging, so `at` divided by a REGISTER and
// the traverse loop paid a real UDIV plus UMOD per element.
//
// NOT already covered by the siblings here. foldBranchToCommonDest needs both edges to
// go to ONE block; foldBranchOnKnownPhiInput needs the constant to arrive through a phi
// ARGUMENT, i.e. it threads a predecessor rather than deciding a branch that is constant
// on its own; removeUnreachable can only drop what is already unreachable, and the
// surviving conditional is exactly what keeps both arms reachable.
//
// WIDTH. The operands are read at `cmp.size`, and x86 CMP is sign-agnostic -- one
// EFLAGS, interpreted by the jump -- so they are extended the way the JUMP is about to
// read them (`isSignedOrderedJump`), not the way the CMP is written. Folding a narrow
// compare at 64 bits would decide `(int8)-1 < 200` the wrong way.

// The operands' constants come from ConstOperandResolver: above the compare in its block
// through copies, then a DOMINATING unique def. Dominance is what makes the second sound,
// and nothing weaker is: a whole-function "exactly one def" test is true of a value
// defined in a loop BODY and compared in the loop HEADER, where on the first iteration it
// does not hold that constant at all (tried, and it decided 12 self-tests to wrong VALUES).
// The block alone was the rule until an inlined `bool` parameter -- `mov v, 1` where the
// arguments are evaluated, the compare blocks later past an inlined call -- kept its
// branch, and loop unswitching cloned a loop around the constant guard. ConstProp
// resolves the same operands but folds only instructions with a result, so it never
// decided a compare.
bool decideConstantBranch(const CFGBlock& cb, const ConstOperandResolver& consts, bool& taken) {
    if (!cb.irBlock) return false;
    const auto& in = cb.irBlock->instructions;
    const size_t n = in.size();
    if (n < 3) return false;                                  // cmp ; jcc ; jmp
    if (in[n - 1].op != Op::X86_JMP || !in[n - 1].targetBlock) return false;
    const Op jcc = in[n - 2].op;
    if (!isCondJumpOp(jcc) || !in[n - 2].targetBlock) return false;
    if (in[n - 2].targetBlock == in[n - 1].targetBlock) return false;
    const Instruction& cmp = in[n - 3];
    int64_t a = 0, b = 0;
    if (cmp.op == Op::CMP_RI) {
        if (!consts.resolve(cb, n - 3, cmp.rs1, a, 0)) return false;
        b = cmp.imm;
    } else if (cmp.op == Op::CMP_RR) {
        if (!consts.resolve(cb, n - 3, cmp.rs1, a, 0)) return false;
        if (!consts.resolve(cb, n - 3, cmp.rs2, b, 0)) return false;
    } else {
        return false;
    }
    return evalConstCmpJcc(jcc, a, b, cmp.size, taken);
}

bool foldConstantCondBranch(CFG& cfg, AnalysisManager& am) {
    static const bool on = kFoldConstBranch.asBool();
    if (!on) return false;
    Function* fn = cfg.function;
    if (!fn) return false;

    // REQUESTED, not assumed. The loop-entry decline below reads `CFGBlock::loop`, and a
    // stale or never-computed loop set reads as "no loops" -- which would silently let
    // exactly the guard-folding this pass must not do back in.
    am.getResult<LoopAnalysis>(cfg);
    // The resolver's cross-block arm reads the dom tree. Folding below only drops edges, which
    // can only widen dominance, so a decision taken on the tree as built stays sound; erasing a
    // jcc moves only the block's final jmp, so no def the resolver points at moves.
    am.getResult<DominanceAnalysis>(cfg);
    ConstOperandResolver consts;
    consts.build(cfg);

    bool changed = false;
    for (auto& cb : cfg.blocks) {
        if (!cb->irBlock) continue;
        auto& in = cb->irBlock->instructions;
        const size_t n = in.size();
        if (n < 3) continue;                       // cmp ; jcc ; jmp
        if (in[n - 1].op != Op::X86_JMP || !in[n - 1].targetBlock) continue;
        const Op jcc = in[n - 2].op;
        if (!isCondJumpOp(jcc) || !in[n - 2].targetBlock) continue;
        // Both edges already to one block is foldBranchToCommonDest's case; leave it
        // there so only one of us ever rewrites that shape.
        if (in[n - 2].targetBlock == in[n - 1].targetBlock) continue;

        // NEVER TOUCH A LOOP-ENTRY BRANCH, however decidable it is. A `for 0..N` with a
        // constant N emits `cmp 0, N ; jge exit ; jmp preheader`, and deciding it is
        // correct in isolation -- the edit was verified against the IR -- but it removes
        // the loop GUARD, and the unroller reads that guard. Measured on
        // `bitset<32>`'s popcount loop: with the guard present Ssa::Unroll takes the
        // function 7 blocks -> 12 (main loop plus remainder); with it gone, 7 -> 6, and
        // `len` returned the accumulator's INIT value of 0 instead of 2.
        //
        // The ordering says whose job this is: `Ssa::LoopGuardElim` removes guards and
        // runs AFTER Ssa::Unroll, deliberately. A pre-SSA constant fold restructuring
        // loop entry ahead of both is doing that pass's work in the wrong place. So this
        // declines whenever the branch ENTERS a loop -- a successor inside a loop this
        // block is not itself in -- which leaves every straight-line and inlined-body
        // branch, the ones it exists for.
        // "In a loop" is the WRONG test and was tried: a guard's two successors are the
        // PREHEADER and the loop EXIT, and neither is inside the loop, so it declined
        // nothing and the 14 failures stood. What identifies the guard is that one arm
        // REACHES THE HEADER -- directly for a rotated loop, or through the preheader,
        // which exists precisely to sit between the guard and the header.
        // The header this branch would lead into, directly (a rotated loop) or through the
        // preheader, which exists precisely to sit between a guard and its header.
        auto headerReached = [&](CFGBlock* s) -> CFGBlock* {
            if (!s) return nullptr;
            if (s->isLoopHeader) return s;
            for (CFGBlock* t : s->successors)
                if (t && t->isLoopHeader) return t;
            return nullptr;
        };
        // DECLINE when the branch enters a loop this block is NOT ALREADY IN. Comparing
        // the loops is what makes this precise, and two cruder versions were both wrong:
        //
        //   "successor is inside a loop"      -- declined nothing. A guard's successors
        //                                        are the PREHEADER and the EXIT, and
        //                                        neither is in the loop.
        //   "block is outside ANY loop"       -- missed an INNER loop's guard, which sits
        //                                        inside the outer loop. That is the shape
        //                                        in for_loops_selftest: `mov v50, 0 ;
        //                                        cmp v50, 3 ; jge for.end` in the OUTER
        //                                        header is the inner guard, re-run each
        //                                        outer iteration, so the operands really
        //                                        are constant and the read was right --
        //                                        but folding it deletes the inner loop's
        //                                        exit edge from its header, leaving a phi
        //                                        arg with no definition and, eventually,
        //                                        `RegRewrite: uncolored virtual register`.
        //
        // What must survive is the guard of a loop being ENTERED here; a constant branch
        // inside the loop body is a different thing and still folds, which is what keeps
        // deque's inlined `at` working.
        CFGBlock* entered = nullptr;
        for (CFGBlock* s : cb->successors) {
            CFGBlock* h = headerReached(s);
            if (h && h->loop != cb->loop) { entered = h; break; }
        }
        if (entered) {
            // Traced, because a silent decline is indistinguishable from a branch this
            // never looked at -- the same reason the DECLINE lines in LICM exist.
            if (cfgDebugActive())
                CFG_DEBUG_PRINT("CfgSimplify",
                    "  %s: %s DECLINE(guards loop at %s)\n",
                    blockId(cb.get()).c_str(), renderInstr(in[n - 2]).c_str(),
                    blockId(entered).c_str());
            continue;
        }

        bool taken = false;
        if (!decideConstantBranch(*cb, consts, taken)) continue;

        if (cfgDebugActive())
            CFG_DEBUG_PRINT("CfgSimplify",
                "  %s: %s decided (size=%u) -> %s\n",
                blockId(cb.get()).c_str(), renderInstr(in[n - 2]).c_str(),
                (unsigned)in[n - 3].size, taken ? "always taken" : "never taken");

        if (taken) in[n - 1].targetBlock = in[n - 2].targetBlock;
        in.erase(in.begin() + static_cast<std::ptrdiff_t>(n - 2));
        changed = true;
    }
    if (changed) {
        cfg.rebuildEdges();
        // AND DROP WHAT THAT ORPHANED. Dropping the edge is what makes the dead arm
        // unreachable, and nothing else removes it this early: `removeUnreachable` runs
        // only in the two drivers below, the nearer of which is post-copy-elim. An
        // unreachable block left standing here is not merely dead bytes -- the colourer
        // skips unreachable blocks, so a vreg used ONLY there is never coloured, and the
        // failure surfaces much later as `RegRewrite: uncolored virtual register vN`, a
        // hard compile error in an unrelated function. Cost 10 self-tests that way.
        removeUnreachable(cfg);
        CFG_DEBUG_PRINT("CfgSimplify", "%s: folded constant conditional(s)\n",
                        fn->name.c_str());
    }
    return changed;
}

// removeUnreachable -- drop blocks with no path from entry (LLVM SimplifyCFG's
// removeUnreachableBlocks / GCC delete_unreachable_blocks). foldBranchToCommonDest
// (drops a conditional edge) and mergeBlockIntoPredecessor (fuses a straight line)
// can orphan a block whose only incoming edge was the one that went away; nothing
// else in the driver removes a NON-EMPTY orphan (foldEmptyJumpBlocks only drops
// empty, unreferenced trampolines). A surviving unreachable block is laid out into
// dead bytes and can confuse BlockLayout's loop/edge reasoning. BFS the reachable
// set from entry over the current successor edges (rebuilt by the sub-passes that
// ran before this one in the round), then erase the rest -- mirror the removal
// idiom (erase, renumber ids, drop CFG-resident analysis pointers; the caller
// invalidates the analysis cache). Sound: a block unreachable from entry never
// executes, so removing it and its edges preserves behaviour.
bool removeUnreachable(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn || fn->blocks.size() < 2 || !cfg.entry) return false;

    std::unordered_set<BasicBlock*> live;
    std::vector<CFGBlock*> work{cfg.entry};
    live.insert(cfg.entry->irBlock);
    while (!work.empty()) {
        CFGBlock* b = work.back();
        work.pop_back();
        for (CFGBlock* s : b->successors)
            if (s->irBlock && live.insert(s->irBlock).second) work.push_back(s);
    }

    std::unordered_set<BasicBlock*> dead;
    for (auto& cb : cfg.blocks)
        if (cb->irBlock && !live.count(cb->irBlock)) dead.insert(cb->irBlock);
    if (dead.empty()) return false;

    // Collect the labels BEFORE the erase below: fn->blocks owns the BasicBlock
    // unique_ptrs, so erasing DESTROYS every block in `dead` and the pointers in
    // that set dangle from then on. Reading d->label afterwards is a use-after-
    // free -- and because label is an ISymbol, the garbage index_ it reads back
    // then indexes g_string_ptrs out of bounds inside c_str(), so the crash
    // surfaces as an access violation in the symbol pool rather than here.
    std::string labels;
    if (cfgDebugActive())
        for (BasicBlock* d : dead) { labels += d->label.c_str(); labels += ' '; }

    cfgEraseBlocks(cfg, dead);
    if (cfgDebugActive())
        CFG_DEBUG_PRINT("CfgSimplify", "%s: removed %zu unreachable block(s): %s\n",
                        fn->name.c_str(), dead.size(), labels.c_str());
    return true;
}

// simplifyCfgMachine -- the machine-level CFGSimplify driver. Iterate
// the machine-level structural simplifications to a fixpoint: fold-branch-to-
// common-dest, merge-into-pred, remove-unreachable, tail-merge (identical
// blocks), hoist-identical-edge-copies, and empty-jump fold. Each sub-pass
// rebuilds edges; the loop repeats until a full round makes no change (bounded to
// guard a runaway). Off-switch PHORM_NO_CFG_SIMPLIFY.
bool simplifyCfgMachine(CFG& cfg, AnalysisManager& am) {
    static const bool noCfgSimplify = kNoCfgSimplify.asBool();
    if (noCfgSimplify) {
        // Off: preserve the pre-driver behaviour (the individual passes, once).
        bool ch = false;
        if (hoistIdenticalEdgeCopies(cfg)) ch = true;
        if (tailMergeBlocks(cfg)) { am.invalidate(); ch = true; }
        if (foldEmptyJumpBlocks(cfg)) { am.invalidate(); ch = true; }
        return ch;
    }
    bool any = false;
    const int kMaxRounds = 32;   // runaway guard; convergence is fast in practice
    int round = 0;
    for (; round < kMaxRounds; ++round) {
        bool changed = false;
        { CFG_PASS_TIME("CfgSimplify::HoistEdgeCopies"); if (hoistIdenticalEdgeCopies(cfg)) changed = true; }
        { CFG_PASS_TIME("CfgSimplify::FoldCommonDest"); if (foldBranchToCommonDest(cfg)) changed = true; }
        { CFG_PASS_TIME("CfgSimplify::MergeIntoPred"); if (mergeBlockIntoPredecessor(cfg)) changed = true; }
        { CFG_PASS_TIME("CfgSimplify::RemoveUnreachable"); if (removeUnreachable(cfg)) changed = true; }
        { CFG_PASS_TIME("CfgSimplify::TailMerge"); if (tailMergeBlocks(cfg)) changed = true; }
        { CFG_PASS_TIME("CfgSimplify::FoldEmptyJumps"); if (foldEmptyJumpBlocks(cfg)) changed = true; }
        // A count through the timing table: one "ms" per round.
        if (cfg_pass_timer::g_accum) (*cfg_pass_timer::g_accum)["CfgSimplify::Rounds(1ms=1)"] += 1000000;
        if (!changed) break;
        am.invalidate();   // blocks freed / edges changed this round
        any = true;
    }
    if (round == kMaxRounds)
        cfgReportCapExhausted("CfgSimplify", cfg.function ? cfg.function->name.c_str() : nullptr,
                              round, kMaxRounds);
    return any;
}

// ============================================================================
// SSA-level CFGSimplify.
// ----------------------------------------------------------------------------
// The Tier-B structural transforms, run PRE-phi_destruct where PHI nodes are
// still live, so they MAINTAIN phis. A PHI's args are POSITIONAL against
// block->predecessors, and any transform that renumbers blocks makes
// rebuildEdges reorder/drop predecessors -- misaligning the args. So we snapshot
// each phi's pred->arg map BEFORE the edits and realign every surviving phi to
// its rebuilt predecessor order AFTER (the threadCorrelatedMerges idiom). In
// well-formed SSA a single-predecessor block carries no phi (phis live only at
// >=2-pred joins), so merge-into-pred never has to eliminate one; the only extra
// care is renaming a merged block's identity (B->P) in successor-block phis.
//
// M0.5 is the GENERAL structural engine (validated broadly, strfind-neutral): it
// merges trivial straight-line chains -- e.g. it fuses s_find's `while.end` into
// `while.exit` to form the canonical `[PHI; cmp; jcc; jmp]` merge. The correlated
// known-value fold + dead-phi DCE that actually dissolve that merge are M3 (they
// need the M1/M2 per-exit exit value). Off-switch PHORM_CFG_SIMPLIFY_SSA.
// ============================================================================

namespace {
// Realign every snapshotted phi whose block survived the edit: the edits here may
// free CFGBlocks, so a snapshot entry is matched against the live set before use.
// Renamed-identity edges were re-keyed in the snapshot first.
void realignSsaPhis(CFG& cfg, const std::vector<PhiArgsByPred>& caps) {
    std::unordered_set<CFGBlock*> live;
    for (auto& b : cfg.blocks) live.insert(b.get());
    cfgRealignPhis(caps, [&](CFGBlock* b) { return live.count(b) != 0; });
}
} // namespace

// removeUnreachable renumbers, so the surviving phis are captured by predecessor first and
// realigned after, dropping the removed predecessors' inputs.
bool removeUnreachableSSA(CFG& cfg) {
    auto caps = cfgSnapshotPhis(cfg);
    const bool removed = removeUnreachable(cfg);
    if (removed) realignSsaPhis(cfg, caps);
    return removed;
}

// SSA merge-into-predecessor: phi-maintaining variant of mergeBlockIntoPredecessor.
// B (single pred P, and P's single successor, P ends `jmp B`) is spliced onto P.
// B carries no phi (1-pred block); B's SUCCESSOR phis have their incoming edge
// renamed B->P (applied to the snapshot before B is freed), then all phis realign.
bool mergeBlockIntoPredecessorSSA(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn || fn->blocks.size() < 2) return false;
    BasicBlock* entry = fn->blocks.front().get();
    const bool DBG = cfgDebugActive();
    auto caps = cfgSnapshotPhis(cfg);

    std::unordered_set<BasicBlock*> dead, touched;
    std::unordered_map<CFGBlock*, CFGBlock*> remap;   // merged B -> surviving P
    for (auto& cb : cfg.blocks) {
        CFGBlock* B = cb.get();
        CFGBlock* P = straightLinePredecessor(B, entry);
        if (!P) continue;
        // From here B is a single-entry straight-line continuation of P; trace the
        // remaining accept/skip decisions (producer side of the pass).
        if (touched.count(P->irBlock) || touched.count(B->irBlock)) {
            if (DBG) CFG_DEBUG_PRINT("CfgSimplifySSA", "  %s<-%s SKIP(touched)\n", blockId(P).c_str(), blockId(B).c_str());
            continue;
        }
        // A latch B that branches back to its header P fuses too: P becomes a single-block
        // loop, its phis reading their own block's values on the back edge -- the shape full
        // unrolling already makes. A fixed-width body's last lane then joins the others, which
        // an SLP tree, one block's, needs.
        bool bHasPhi = false;
        for (auto& in : B->irBlock->instructions)
            if (in.op == OpRegistry::PHI) { bHasPhi = true; break; }
        if (bHasPhi) {   // well-formed SSA: a 1-pred block has no phi
            if (DBG) CFG_DEBUG_PRINT("CfgSimplifySSA", "  %s<-%s SKIP(B has phi)\n", blockId(P).c_str(), blockId(B).c_str());
            continue;
        }
        auto& pi = P->irBlock->instructions;
        if (pi.empty() || pi.back().op != Op::X86_JMP || pi.back().targetBlock != B->irBlock)
            continue;
        // trailing `jmp B` must be P's ONLY control-flow instruction (see Tier B).
        bool cleanPred = true;
        for (size_t i = 0; i + 1 < pi.size(); ++i) {
            Op op = pi[i].op;
            if (op == Op::X86_JMP || op == Op::X86_RET || isFusedJcc(op) ||
                (op >= Op::X86_JE && op <= Op::X86_JNS) ||
                op == OpRegistry::SWITCH_BR || op == OpRegistry::RETURN ||
                op == OpRegistry::TAIL_JMP) { cleanPred = false; break; }
        }
        if (!cleanPred) {
            if (DBG) CFG_DEBUG_PRINT("CfgSimplifySSA", "  %s<-%s SKIP(P has earlier branch)\n", blockId(P).c_str(), blockId(B).c_str());
            continue;
        }
        if (DBG) CFG_DEBUG_PRINT("CfgSimplifySSA", "  %s<-%s MERGE (B succs=%zu)\n",
                                 blockId(P).c_str(), blockId(B).c_str(), B->successors.size());
        pi.pop_back();                                   // drop `jmp B`
        pi.insert(pi.end(), B->irBlock->instructions.begin(),
                  B->irBlock->instructions.end());       // splice B onto P
        remap[B] = P;
        dead.insert(B->irBlock);
        touched.insert(P->irBlock);
        touched.insert(B->irBlock);
    }
    if (dead.empty()) return false;

    // Rename each merged block's identity (B->P) in the phi snapshots BEFORE B is
    // freed, so a successor phi attributes B's incoming value to P after realign.
    cfgRekeyPhiPreds(caps, remap);

    cfgEraseBlocks(cfg, dead);
    realignSsaPhis(cfg, caps);
    CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: merged %zu block(s) into predecessor\n",
                    fn->name.c_str(), dead.size());
    return true;
}

// Fold-branch-on-known-phi-input. A block
// B = [ ... PHI v ... ; cmp v, C ; jcc T ; jmp F ] whose terminator tests a PHI
// against C by EQUALITY: on a predecessor edge whose PHI arg for v is syntactically
// C, the branch outcome is determined (v == C on that edge), so thread that
// predecessor straight to the determined target (je -> T, jne -> F) and drop its
// edge from B's phi. This is the consumer of M2's rewrite, which makes strfind's
// completion-edge arg == the bound `nlen` == the cmp's RHS. (LLVM SimplifyCFG
// FoldCondBranchOnValueKnownInPredecessor, the syntactic case; the dominating-
// condition / SCEV case -- threading the MISMATCH edge via `j < nlen` -- is M3b.)
static bool foldBranchOnKnownPhiInput(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn) return false;
    const bool DBG = cfgDebugActive();
    struct Thread { CFGBlock* pred; CFGBlock* B; CFGBlock* to; VReg arg; };
    std::vector<Thread> threads;
    // Vregs USED somewhere other than the block that defines them. Threading an edge
    // past B removes B from that path, so anything B defines and something else reads
    // is a def the threaded path never executes -- see the bypass guard below. Built
    // once for the function rather than per candidate: the scan is over every
    // instruction, and the producer loop would otherwise repeat it per merge block.
    std::unordered_set<VReg> usedOutsideDefBlock;
    {
        std::unordered_map<VReg, CFGBlock*> defIn;
        for (auto& cb : cfg.blocks) {
            if (!cb->irBlock || !cb->reachable) continue;
            for (const Instruction& in : cb->irBlock->instructions) {
                VReg d = InstrAccess::getDef(in);
                if (x64::isVirtualReg(d)) defIn.emplace(d, cb.get());
            }
        }
        VRegList uses;
        for (auto& cb : cfg.blocks) {
            if (!cb->irBlock || !cb->reachable) continue;
            for (const Instruction& in : cb->irBlock->instructions) {
                uses.clear();
                InstrAccess::getUses(in, uses);
                // A PHI's arguments are read on its INCOMING EDGES, not in the phi's
                // own block, so a phi in a successor of B reading a B-defined value is
                // a use outside B and must count as one.
                for (VReg u : in.callArgs)
                    if (in.op == OpRegistry::PHI && x64::isVirtualReg(u)) uses.push_back(u);
                for (VReg u : uses) {
                    if (!x64::isVirtualReg(u)) continue;
                    auto it = defIn.find(u);
                    if (it != defIn.end() && it->second != cb.get())
                        usedOutsideDefBlock.insert(u);
                }
            }
        }
    }
    for (auto& cb : cfg.blocks) {
        CFGBlock* B = cb.get();
        if (!B->irBlock || !B->reachable || B->predecessors.size() < 2) continue;
        auto& ins = B->irBlock->instructions;
        size_t n = ins.size();
        if (n < 3) continue;
        Instruction& jmp = ins[n - 1];
        Instruction& jcc = ins[n - 2];
        Instruction& cmp = ins[n - 3];
        if (jmp.op != Op::X86_JMP) continue;
        const bool isJe  = (jcc.op == Op::X86_JE);
        const bool isJne = (jcc.op == Op::X86_JNE);
        if (!isJe && !isJne) continue;             // equality test only (syntactic case)
        if (cmp.op != Op::CMP_RR) continue;        // C must be a vreg to match a phi arg
        VReg v = cmp.rs1, C = cmp.rs2;
        int phiIdx = -1;
        for (size_t i = 0; i < ins.size(); ++i)
            if (ins[i].op == OpRegistry::PHI && ins[i].rd == v) { phiIdx = (int)i; break; }
        if (phiIdx < 0) continue;
        CFGBlock* Tj = B->successorFor(jcc.targetBlock);
        CFGBlock* Fj = B->successorFor(jmp.targetBlock);
        if (!Tj || !Fj) continue;
        for (size_t p = 0; p < B->predecessors.size(); ++p) {
            VReg arg = (p < ins[phiIdx].callArgs.size()) ? ins[phiIdx].callArgs[p] : NO_REG;
            if (arg == NO_REG || arg != C) continue;   // v == C proven on this edge
            CFGBlock* to = isJe ? Tj : Fj;             // v==C: je taken, jne not-taken
            if (!to || to == B) continue;
            // Threading into a phi-carrying target needs incoming-value maintenance
            // for the new edge -- out of scope here (strfind's if.then/if.end have
            // none). Conservative skip otherwise.
            bool toHasPhi = false;
            if (to->irBlock)
                for (auto& in : to->irBlock->instructions)
                    if (in.op == OpRegistry::PHI) { toHasPhi = true; break; }
            if (toHasPhi) continue;
            // B IS BYPASSED ON THE THREADED EDGE, so every definition inside B stops
            // executing on that path -- while the uses those definitions feed are
            // still reached, because `to` and everything below it are unchanged. That
            // is a non-dominating use: invalid SSA handed to the next pass, and a read
            // of an undefined register after coloring.
            //
            // The guard above covers only phis in the TARGET, which is the other half
            // of the same question and was mistaken for all of it. Measured on
            // process::build_env_block: threading `while.body -> while.exit` to
            // `if.end` bypassed the while.exit block holding the phi that if.end then
            // read, and PHORM_VERIFY reported strict-ssa-nonstrict at Ssa::SimplifyCfg
            // followed by `RBX read while invalid` after cc_lowering.
            //
            // Conservative on purpose: a def whose uses are all unreachable from `to`
            // would be safe to bypass, but establishing that needs reachability from
            // the post-threading CFG, which does not exist yet at the decision point.
            // Refusing costs a threading opportunity; allowing it costs correctness.
            bool bDefLiveOut = false;
            for (const Instruction& in : ins) {
                VReg d = InstrAccess::getDef(in);
                if (x64::isVirtualReg(d) && usedOutsideDefBlock.count(d)) {
                    bDefLiveOut = true;
                    break;
                }
            }
            if (bDefLiveOut) {
                if (DBG) CFG_DEBUG_PRINT("CfgSimplifySSA",
                    "%s: fold-on-known-phi SKIP %s->%s (would bypass %s, whose defs are "
                    "used outside it)\n", fn->name.c_str(),
                    blockId(B->predecessors[p]).c_str(), blockId(B).c_str(),
                    blockId(B).c_str());
                continue;
            }
            threads.push_back({ B->predecessors[p], B, to, arg });
        }
    }
    if (threads.empty()) return false;

    auto caps = cfgSnapshotPhis(cfg);
    for (const Thread& t : threads) {
        if (!t.pred->irBlock) continue;
        for (auto& in : t.pred->irBlock->instructions) {
            if ((in.op == Op::X86_JMP || isFusedJcc(in.op) ||
                 (in.op >= Op::X86_JE && in.op <= Op::X86_JNS)) &&
                in.targetBlock == t.B->irBlock)
                in.targetBlock = t.to->irBlock;
        }
        if (DBG) CFG_DEBUG_PRINT("CfgSimplifySSA",
            "%s: fold-on-known-phi %s->%s edge threaded to %s (arg v%d == cmp rhs)\n",
            fn->name.c_str(), blockId(t.pred).c_str(), blockId(t.B).c_str(),
            blockId(t.to).c_str(), static_cast<int>(t.arg.num()));
    }
    cfg.rebuildEdges();
    realignSsaPhis(cfg, caps);
    return true;
}

// `t = x + c` whose every reader can read x instead: a compare of t of which only ZF is read
// (`t == K` is `x == K - c` at any width, wrap included: InstCombine's icmp eq (add X, C1),
// C2), and an add of a constant to t whose flags are dead (`t + c2` is `x + (c1 + c2)`, the
// same value and ZF/SF/PF: add (add X, C1), C2). Then every reader is rewritten and t dies.
// After TRE, is_even/is_odd is a loop testing `n - 1 == 0` and stepping `(n - 1) - 1`: both
// readers of `n - 1` dissolve, leaving `cmp n, 1` and `n - 2`, one dependent op per two steps.
// A compare is rewritten only when every reader goes (t dies): turning the latch's
// `n - 2 != 0` into `n != 2` while `n - 2` stayed live kept the phi and the stepped value
// live together, a copy on the back edge (clang keeps the post-increment test too). An add
// is ALSO rebased when t stays, because that takes it off a dependence chain -- tre_escape's
// inlined `((n - 1) - 1) - 1` becomes `n - 2`, `n - 3` in parallel (-51%) -- except where
// it feeds an index widen or an address: heapsort's `child + 1` folds into a displacement
// off `child`'s own index (`[a + child*4 + 4]`), and rebased on `r*2` it needed its own
// widen and register (+6%). Under wrapping int, sext(r*2 + 2) is not sext(child) + 1.

static bool dissolveOffsets(CFG& cfg) {
    static const bool on = kFoldEqCompareOffset.asBool();
    Function* fn = cfg.function;
    if (!on || !fn) return false;
    struct Site { CFGBlock* B; size_t idx; };
    std::unordered_map<VReg, std::vector<Site>> readers;   // one entry per reading instruction
    VRegList scratch;
    for (auto& cb : cfg.blocks) {
        if (!cb->irBlock || !cb->reachable) continue;
        const InstrVec& ins = cb->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            scratch.clear();
            InstrAccess::getUses(ins[i], scratch);
            for (size_t k = 0; k < scratch.size(); ++k) {
                const VReg u = scratch[k];
                if (u == NO_REG || std::find(scratch.begin(), scratch.begin() + k, u) != scratch.begin() + k)
                    continue;
                readers[u].push_back({ cb.get(), i });
            }
        }
    }
    // Only ZF is read before the flags die: in this block, or past its end in no successor.
    auto onlyZfRead = [&](const CFGBlock& B, size_t at) {
        const InstrVec& ins = B.irBlock->instructions;
        for (size_t k = at + 1; k < ins.size(); ++k) {
            if (InstrAccess::readsFlag(ins[k], *fn, static_cast<uint16_t>(rflag::ALL & ~rflag::ZF)))
                return false;
            if (InstrAccess::writesFlag(ins[k], *fn, rflag::ALL)) return true;
        }
        return flagsDeadAfter(B, ins.size() - 1, *fn);
    };
    auto offsetOf = [](const Instruction& in) {
        return in.op == Op::ADD_RI ? static_cast<uint64_t>(in.imm)
                                   : static_cast<uint64_t>(0) - static_cast<uint64_t>(in.imm);
    };
    auto fitsImm32 = [](int64_t v) { return v >= INT32_MIN && v <= INT32_MAX; };
    // Is v, or a value copy of it, read as an index widen or inside a memory operand?
    auto feedsAddress = [&](VReg v0) {
        std::vector<VReg> work{ v0 };
        for (size_t wi = 0; wi < work.size() && wi < 64; ++wi) {
            const VReg v = work[wi];
            auto it = readers.find(v);
            if (it == readers.end()) continue;
            for (const Site& s : it->second) {
                const Instruction& r = s.B->irBlock->instructions[s.idx];
                if (r.op == Op::MOVX_RR && r.rs1 == v) return true;
                if (memBasePos(r.op) != MemBasePos::None) {
                    const MemOperand a = memOperand(r);
                    if (const RegAddr* ra = std::get_if<RegAddr>(&a))
                        if (ra->base == v || ra->index == v) return true;
                }
                if (InstrAccess::valueCopySource(*fn, r) == v && x64::isVirtualReg(r.rd))
                    work.push_back(r.rd);
            }
        }
        return false;
    };
    bool changed = false;
    for (auto& cb : cfg.blocks) {
        if (!cb->irBlock || !cb->reachable) continue;
        for (const Instruction& t : cb->irBlock->instructions) {
            if ((t.op != Op::ADD_RI && t.op != Op::SUB_RI) || t.isRdFP() || t.size == 0 ||
                t.size > 8 || !x64::isVirtualReg(t.rd) || !x64::isVirtualReg(t.rs1))
                continue;
            // t's names: t and every value copy of it, recursively (TRE leaves
            // `mov v28, v25 ; sub v29, v28, 1`). The copies are not readers; their readers are.
            std::vector<VReg> names{ t.rd };
            std::vector<Site> sites;
            for (size_t ni = 0; ni < names.size(); ++ni) {
                auto rn = readers.find(names[ni]);
                if (rn == readers.end()) continue;
                for (const Site& s : rn->second) {
                    const Instruction& u = s.B->irBlock->instructions[s.idx];
                    if (InstrAccess::valueCopySource(*fn, u) == names[ni] && x64::isVirtualReg(u.rd) &&
                        std::find(names.begin(), names.end(), u.rd) == names.end()) {
                        names.push_back(u.rd);
                        continue;
                    }
                    sites.push_back(s);
                }
            }
            auto isName = [&](VReg v) { return std::find(names.begin(), names.end(), v) != names.end(); };
            if (sites.empty()) continue;
            struct Rewrite { Instruction* in; bool compare; int64_t imm; };
            std::vector<Rewrite> plan, rebases;
            const char* blocker = nullptr;
            const Instruction* blockedAt = nullptr;
            auto block = [&](const char* why, const Instruction& at) {
                if (!blocker) { blocker = why; blockedAt = &at; }
            };
            for (const Site& s : sites) {
                Instruction& u = s.B->irBlock->instructions[s.idx];
                // A dead pure reader reads nothing -- the copies TRE leaves behind
                // (`mov v24, v37`) before the DCE that would remove them.
                const VReg ud = InstrAccess::getDef(u);
                if (InstrAccess::isPure(u.op) && x64::isVirtualReg(ud) && !readers.count(ud)) continue;
                const bool isCmp = (u.op == Op::CMP_RI && isName(u.rs1)) ||
                                   (u.op == Op::TEST_RR && isName(u.rs1) && u.rs2 == u.rs1);
                const bool isAdd = (u.op == Op::ADD_RI || u.op == Op::SUB_RI) && isName(u.rs1) &&
                                   !u.isRdFP();
                if ((!isCmp && !isAdd) || u.size != t.size) { block("other reader", u); continue; }
                if (isCmp) {
                    const uint64_t K = u.op == Op::CMP_RI ? static_cast<uint64_t>(u.imm) : 0;
                    const int64_t imm = InstrAccess::wrapToWidth(K - offsetOf(t), t.size);
                    if (!onlyZfRead(*s.B, s.idx)) { block("compare's non-ZF flags read", u); continue; }
                    if (!fitsImm32(imm)) { block("immediate out of range", u); continue; }
                    plan.push_back({ &u, true, imm });
                } else {
                    const int64_t imm = InstrAccess::wrapToWidth(offsetOf(t) + offsetOf(u), t.size);
                    if (imm == 0 || !fitsImm32(imm)) { block("sum zero or out of range", u); continue; }
                    if (!flagsDeadAfter(*s.B, s.idx, *fn)) { block("add's flags read", u); continue; }
                    plan.push_back({ &u, false, imm });
                    if (!feedsAddress(u.rd)) rebases.push_back({ &u, false, imm });
                }
            }
            if (blocker) {
                if (cfgDebugActive())
                    CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %s stays -- %s: %s; %zu add(s) rebased\n",
                                    fn->name.c_str(), renderInstr(t).c_str(), blocker,
                                    renderInstr(*blockedAt).c_str(), rebases.size());
                plan = rebases;
            }
            if (plan.empty()) continue;
            const VReg x = t.rs1;
            for (const Rewrite& r : plan) {
                if (cfgDebugActive())
                    CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %s reads v%u past %s -> %s %lld\n",
                                    fn->name.c_str(), renderInstr(*r.in).c_str(), x.num(),
                                    renderInstr(t).c_str(), r.compare ? "cmp" : "add", (long long)r.imm);
                r.in->op = r.compare ? Op::CMP_RI : Op::ADD_RI;
                r.in->rs1 = x;
                if (r.compare) r.in->rs2 = NO_REG;
                r.in->imm = r.imm;
            }
            changed = true;
        }
    }
    return changed;
}


// A conditional branch whose UNSIGNED condition a zero operand already decides.
// `x < 0` is false for every unsigned x and `x >= 0` is true for every unsigned x,
// so `cmp X, 0 ; jb T ; jmp F` always reaches F and `cmp X, 0 ; jae T ; jmp F`
// always reaches T. No range information about X is involved, which is what makes
// this total rather than a heuristic -- the zero on the right is the whole premise.
//
// It earns its place because a bounds check against a length the compiler has
// PROVEN to be zero has exactly this shape, and that is what unswitching a loop on
// a null data pointer leaves behind: `ptr == null` implies `len == 0`, so the
// cloned null-side loop checks every index against a literal zero. Unfolded, that
// clone reaches codegen fully unrolled -- 38 instructions in a 4x-unrolled `at()`
// loop -- even though control provably leaves it at the first check.
//
// ONLY the zero-on-the-right form with JB/JAE, which is the COMPLETE decidable set
// for it: JE/JNE against zero says nothing without X's value, and the signed
// predicates (JL/JGE) are genuinely undecided. The mirrored `cmp 0, X` shape (JBE
// always, JA never) is equally sound but nothing generates it here, so it is
// declined rather than assumed -- a later reader finds a stated gap, not a bug.
//
// Dropping an edge is the point, so this maintains phis the way its siblings above
// do: snapshot pred->arg, edit, rebuildEdges, realign (a predecessor that is gone
// drops out of every phi). That is the same bookkeeping LLVM's
// ConstantFoldTerminator performs via OldDest->removePredecessor(BB).
static bool foldUnsignedCompareAgainstZero(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn) return false;
    const bool DBG = cfgDebugActive();

    // vreg -> its defining instruction, to recognize a register holding a literal
    // zero. ConstProp leaves `mov v, 0` standing as a CMP_RR operand rather than
    // folding it into a CMP_RI, so matching only the immediate form would miss the
    // case this exists for. The short local build is the idiom every pass in this
    // directory uses; there is no exported builder to reuse.
    std::unordered_map<VReg, const Instruction*> defOf;
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock || !blk->reachable) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defOf.emplace(d, &in);
        }
    }
    auto rhsIsZero = [&](const Instruction& cmp) -> bool {
        if (cmp.op == Op::CMP_RI) return cmp.imm == 0;
        if (cmp.op != Op::CMP_RR || cmp.rs2 == NO_REG) return false;
        auto it = defOf.find(cmp.rs2);
        return it != defOf.end() && it->second->op == Op::MOV_RI && it->second->imm == 0;
    };

    // Decide every block before editing any: the edits erase an instruction and
    // rebuildEdges reorders predecessors, and `defOf` holds pointers INTO the
    // instruction vectors those edits touch.
    struct Fold { CFGBlock* B; BasicBlock* keep; bool alwaysTaken; };
    std::vector<Fold> folds;
    for (auto& cb : cfg.blocks) {
        CFGBlock* B = cb.get();
        if (!B->irBlock || !B->reachable) continue;
        auto& ins = B->irBlock->instructions;
        size_t n = ins.size();
        if (n < 3) continue;
        const Instruction& jmp = ins[n - 1];
        const Instruction& jcc = ins[n - 2];
        const Instruction& cmp = ins[n - 3];
        if (jmp.op != Op::X86_JMP) continue;
        const bool isJb  = (jcc.op == Op::X86_JB);
        const bool isJae = (jcc.op == Op::X86_JAE);
        if (!isJb && !isJae) continue;
        if (!jcc.targetBlock || !jmp.targetBlock) continue;
        // Both arms already lead to one place: that is foldBranchToCommonDest's
        // case, and it keeps the block's single pred entry rather than dropping
        // an edge. Leave it to the pass that does the right bookkeeping for it.
        if (jcc.targetBlock == jmp.targetBlock) continue;
        if (!rhsIsZero(cmp)) continue;
        folds.push_back({ B, isJae ? jcc.targetBlock : jmp.targetBlock, isJae });
    }
    if (folds.empty()) return false;

    auto caps = cfgSnapshotPhis(cfg);
    for (const Fold& f : folds) {
        auto& ins = f.B->irBlock->instructions;
        if (DBG) CFG_DEBUG_PRINT("CfgSimplifySSA",
            "%s: unsigned-vs-zero branch in %s is %s -> single edge to %s\n",
            fn->name.c_str(), blockId(f.B).c_str(),
            f.alwaysTaken ? "ALWAYS taken" : "NEVER taken",
            f.keep->label.c_str());
        // Erase the Jcc rather than NOP it, so the block ends in a clean
        // `cmp ; jmp`. Erasing here renumbers nothing a phi snapshot names: phis
        // sit at the block HEAD and this is the second-to-last instruction.
        // The CMP stays for DCE, which runs after this SSA driver and retires a
        // compare whose flags no successor reads (flagsDeadAfter).
        ins.erase(ins.begin() + (ins.size() - 2));
        ins.back().targetBlock = f.keep;
    }
    cfg.rebuildEdges();
    realignSsaPhis(cfg, caps);
    return true;
}

// Each rewritten block's phis moved back to its head (stable, so their order and the order
// of everything after them hold); true when any block was rewritten.
static bool regroupPhisAtHead(const std::vector<BasicBlock*>& rewritten) {
    for (BasicBlock* bb : rewritten)
        std::stable_partition(bb->instructions.begin(), bb->instructions.end(),
                              [](const Instruction& i) { return i.op == OpRegistry::PHI; });
    return !rewritten.empty();
}

// A phi whose every input is ONE value chooses nothing: it is a copy of that value (LLVM's
// instsimplify on a phi; FoldSingleEntryPHINodes is the one-predecessor case). Inputs are
// compared by copy origin, and an input that is the phi itself (a loop carrying it
// unchanged) does not count. The value is available here: it dominates each input's def,
// each input is live out of its predecessor, so it dominates every way in.
//
// Threading and edge folds leave these behind, and as phis they stop both
// mergeBlockIntoPredecessorSSA ("B has phi") and every copy-following identity question --
// uset's second `cap == 0` test read the capacity through one, and its probe's exit
// merged two copies of one index through another.
static bool foldTrivialPhis(CFG& cfg) {
    static const bool on = kFoldTrivialPhis.asBool();
    if (!on) return false;
    const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    auto origin = [&](VReg v) { return ssaCopyOrigin(*cfg.function, v, defIns); };
    auto defOf = [&](VReg r) { return defInstrOf(defIns, r); };
    // A SELF-CARRY THROUGH WIDENS: `a` reaches the phi itself through value copies and
    // widens only (InstrAccess::traceWidenChain). The narrowest widen on the way and its
    // signedness; 0 when there is none; -1 when `a` is not such a carry, or mixes signedness.
    auto selfCarryWidth = [&](VReg a, VReg self, bool& isSigned) -> int {
        const InstrAccess::WidenChain wc =
            InstrAccess::traceWidenChain(*cfg.function, a, self, defOf, true, false);
        if (!wc.reaches || wc.mixedSign) return -1;
        isSigned = wc.isSigned;
        return wc.narrowest;
    };
    std::vector<BasicBlock*> rewritten;
    for (auto& cb : cfg.blocks) {
        CFGBlock* B = cb.get();
        if (!B->irBlock || !B->reachable || B->predecessors.empty()) continue;
        bool here = false;
        for (Instruction& in : B->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) continue;
            VReg only = NO_REG;
            bool trivial = true;
            // The narrowest widen any self-carry applies, and its signedness.
            int carryWidth = 0;
            bool carrySigned = false;
            for (VReg a : in.callArgs) {
                if (a == NO_REG) { trivial = false; break; }
                const VReg o = origin(a);
                if (a == in.rd || o == in.rd) continue;
                bool s = false;
                const int w = selfCarryWidth(a, in.rd, s);
                if (w > 0) {
                    if (carryWidth > 0 && s != carrySigned) { trivial = false; break; }
                    carryWidth = carryWidth > 0 ? std::min(carryWidth, w) : w;
                    carrySigned = s;
                    continue;
                }
                if (only == NO_REG) only = o;
                else if (o != only) { trivial = false; break; }
            }
            if (!trivial || only == NO_REG) continue;
            // A carry that re-widens the phi each iteration -- the in-place index widen
            // makes `i` one inside every loop that indexes with it -- changes nothing when
            // the entering value is ALREADY widened the same way from no more bytes:
            // sext32(sext32(x)) is sext32(x), so every iteration recomputes the entering
            // value. Otherwise the phi really does carry a different value.
            if (carryWidth > 0) {
                const Instruction* od = defOf(only);
                if (!od || od->op != Op::MOVX_RR || od->hasFlag(FLAG_SIGNED) != carrySigned ||
                    od->extendSourceBytes() > carryWidth)
                    continue;
            }
            // One input: copy THAT, not its origin. It dominates the one predecessor, so it
            // is available, and copying the origin instead extends the origin's live range
            // past the input -- a loop-exit phi of an accumulator's latch copy did exactly
            // that, and the two then interfered and ping-ponged across the back edge.
            // Several inputs are several names of `only`, and only `only` is sure to
            // dominate this block.
            const VReg src = in.callArgs.size() == 1 ? in.callArgs[0] : only;
            CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %s trivial phi v%d -> copy of v%d\n",
                            fnName, blockId(B).c_str(), static_cast<int>(in.rd.num()),
                            static_cast<int>(src.num()));
            in = Instr::copy(in.rd, src);
            here = true;
        }
        if (here) rewritten.push_back(B->irBlock);
    }
    // Phis stay contiguous at the head; the copies land right after them. Only once
    // every block is scanned: `defIns` points INTO the instruction vectors, so
    // reordering a block mid-scan leaves a later block's origin query reading
    // whatever instruction moved into its phi's slot -- a trivial copy's source
    // standing in for a real phi's value.
    return regroupPhisAtHead(rewritten);
}

// A conditional branch a strict dominator already decided: the same condition was tested
// above, and this block sits under one arm of that test (decidedByDominatingGuard). The
// branch becomes a jump to the arm it must take; the other edge and its phi args go.
// Inlining leaves chains of these -- uset's `contains` tests `cap == 0`, then inlined
// `_us_find` tests it again, with `len`'s null-pointer test beneath both.
//
// Runs in the SSA driver, which is after every loop pass, so a loop guard it folds is no
// longer anyone's to own (compare foldConstantCondBranch's loop-entry decline).
static bool foldDominatedBranches(CFG& cfg, AnalysisManager& am) {
    static const bool on = kFoldDominatedBranches.asBool();
    if (!on) return false;
    std::optional<cfg_pass_timer::Scope> phase;
    phase.emplace("Dominated::DomTree");
    // The driver's other rules edit edges between calls, so the tree is rebuilt each round.
    am.invalidate<DominanceAnalysis>();
    am.getResult<DominanceAnalysis>(cfg);
    phase.emplace("Dominated::Decide");
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
    const std::vector<int8_t> decided = decideGuardTailsByDominators(*cfg.function, cfg, defIns);
    phase.emplace("Dominated::Scan");
    static const bool verify = kVerify.asBool();
    if (verify) { CFG_PASS_TIME("Verify::GuardTail"); checkGuardTailDecisions(*cfg.function, cfg, defIns, decided); }

    // Decide every block before editing any: `defIns` points into the instruction vectors.
    struct Fold { CFGBlock* B; size_t jccIdx; size_t cmpIdx; BasicBlock* keep; };
    std::vector<Fold> folds;
    for (auto& cb : cfg.blocks) {
        CFGBlock* B = cb.get();
        if (!B->irBlock || !B->reachable || B->successors.size() != 2) continue;
        auto& ins = B->irBlock->instructions;
        if (ins.empty() || ins.back().op != Op::X86_JMP || !ins.back().targetBlock) continue;
        const Instruction* jcc = nullptr;
        const Instruction* cmp = nullptr;
        findGuardTail(B->irBlock, jcc, cmp);
        if (!jcc || !cmp || isFusedJcc(jcc->op) || !jcc->targetBlock) continue;
        if (jcc->targetBlock == ins.back().targetBlock) continue;   // foldBranchToCommonDest's
        // The tail findGuardTail finds here is the one the table was built from.
        if (decided[B->id] < 0) continue;
        const bool taken = decided[B->id] == 1;
        // Bisect handle: process-wide count, deterministic under PHORM_FORCE_RECOMPILE=1
        // and PHORM_PARALLEL_THREADS=1.
        static const int limit = kFoldDominatedLimit.asInt();
        static int seen = 0;
        if (limit >= 0 && seen >= limit) continue;
        ++seen;
        BasicBlock* keep = taken ? jcc->targetBlock : ins.back().targetBlock;
        CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: #%d %s re-tests %s, decided above -> jmp %s\n",
                        fnName, seen, blockId(B).c_str(), renderInstr(*cmp).c_str(),
                        keep->label.c_str());
        folds.push_back({ B, static_cast<size_t>(jcc - ins.data()),
                          static_cast<size_t>(cmp - ins.data()), keep });
    }
    if (folds.empty()) return false;

    phase.emplace("Dominated::Apply");
    auto caps = cfgSnapshotPhis(cfg);
    for (const Fold& f : folds) {
        auto& ins = f.B->irBlock->instructions;
        ins.back().targetBlock = f.keep;
        // A compare defines no register, and flags do not cross a block edge, so with its
        // Jcc gone nothing reads it. Phis sit at the head, so no snapshot index moves.
        ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(f.jccIdx));
        ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(f.cmpIdx));
    }
    cfg.rebuildEdges();
    realignSsaPhis(cfg, caps);
    return true;
}

// Do two vregs hold values of one register class -- the same file (GPR / XMM) and the same
// VRegClass width and signedness? A rewrite that makes one stand for the other needs it: the
// class is what makes a spill/reload truncate.
static bool sameRegClass(const Function* fn, VReg a, VReg b) {
    const Function::VRegType ta = fn->typeOf(a);
    const Function::VRegType tb = fn->typeOf(b);
    if (ta.cls != tb.cls || ta.known != tb.known) return false;
    // Both unrecorded is the same class here: neither carries a narrowing to lose.
    return !ta.known || (ta.bytes == tb.bytes && ta.isSigned == tb.isSigned);
}

// LLVM's EliminateDuplicatePHINodes (Transforms/Utils/Local.cpp): two phis in one block that
// receive the same value from every predecessor are one value, so the later becomes a copy of
// the earlier. LLVM compares incoming VALUES and constants directly; ours arrive as vregs, so
// the per-edge comparison is sameSsaValue -- the same origin through value copies, or two
// materializations of one constant. Inlining makes these: each inlined result arm defines its
// own copy of the same value, and a merge then holds one phi per caller-side name
// (string.ensure_capacity's `inline.exit.14`: `phi(0, cap)` twice).
static bool mergeDuplicatePhis(CFG& cfg) {
    static const bool on = kMergeDuplicatePhis.asBool();
    if (!on) return false;
    const Function* fn = cfg.function;
    if (!fn) return false;
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    std::vector<BasicBlock*> rewritten;
    for (auto& cb : cfg.blocks) {
        CFGBlock* B = cb.get();
        if (!B->irBlock || !B->reachable || B->predecessors.size() < 2) continue;
        std::vector<Instruction*> kept;
        bool here = false;
        for (Instruction& in : B->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) continue;
            const Instruction* same = nullptr;
            for (const Instruction* k : kept) {
                if (k->callArgs.size() != in.callArgs.size() || !sameRegClass(fn, k->rd, in.rd))
                    continue;
                bool all = true;
                for (size_t i = 0; all && i < in.callArgs.size(); ++i)
                    all = in.callArgs[i] != NO_REG &&
                          sameSsaValue(*fn, k->callArgs[i], in.callArgs[i], defIns);
                if (all) { same = k; break; }
            }
            if (!same) { kept.push_back(&in); continue; }
            CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %s duplicate phi v%d -> copy of v%d\n",
                            fn->name.c_str(), blockId(B).c_str(), static_cast<int>(in.rd.num()),
                            static_cast<int>(same->rd.num()));
            in = Instr::copy(in.rd, same->rd);
            here = true;
        }
        if (here) rewritten.push_back(B->irBlock);
    }
    // Phis stay contiguous at the head, and only after every block is scanned: `defIns`
    // points into the instruction vectors (see foldTrivialPhis).
    return regroupPhisAtHead(rewritten);
}

// LLVM SimplifyCFG's hoistCommonCodeFromSuccessors: both arms of a two-way branch, each
// entered only from it, begin by computing the same value -- compute it once above the
// branch and rename the second arm's uses to the first. Jump threading leaves this when it
// copies a merge's test into each predecessor: string.ensure_capacity's `needed + 1` ended
// up computed in both arms of the capacity test, where neither dominates the other and so
// CSE cannot merge them.
//
// Lockstep, as LLVM scans: position k of one arm against position k of the other, NOPs and
// scope markers not counted; an unmatched pair is skipped, up to kSkipLimit. A candidate is
// a value-numberable pure op (AvailableExprsAnalysis::exprKey, the key CSE matches on) with
// the same key in both arms once the arms' earlier hoists are renamed, and:
// - no operand defined by a skipped instruction (it would not exist above the branch);
// - past a skipped instruction it runs speculatively, so it must be isSpeculativeHoistOp
//   (pure and unable to trap; a division is pure but faults);
// - the flags it writes are dead after it in each arm, and at the insertion point (before
//   the branch's compare) something overwrites them before the branch reads any.
static bool hoistCommonCodeFromSuccessors(CFG& cfg) {
    static const bool on = kHoistCommonCode.asBool();
    if (!on) return false;
    Function* fn = cfg.function;
    if (!fn) return false;
    constexpr int kSkipLimit = 20;   // LLVM's simplifycfg-hoist-common-skip-limit
    auto transparent = [](Op op) { return op == OpRegistry::NOP || isScopeMarker(op); };
    auto sameClass = [&](VReg a, VReg b) { return sameRegClass(fn, a, b); };
    using Key = std::tuple<int, VReg, VReg, int64_t, int64_t, int, int, uint32_t>;
    auto keyOf = [&](const Instruction& in, Key& k) {
        Op op; VReg l, r; int64_t imm, disp; int8_t scale; uint8_t size; uint32_t flags;
        if (!AvailableExprsAnalysis::exprKey(in, *fn, op, l, r, imm, disp, scale, size, flags))
            return false;
        k = Key{static_cast<int>(op), l, r, imm, disp, scale, size, flags};
        return true;
    };

    std::unordered_map<VReg, VReg> renames;
    size_t hoisted = 0;
    for (auto& cb : cfg.blocks) {
        CFGBlock* B = cb.get();
        if (!B->irBlock || !B->reachable || B->successors.size() != 2) continue;
        CFGBlock* S[2] = { B->successors[0], B->successors[1] };
        bool shape = S[0] != S[1];
        for (CFGBlock* s : S)
            shape = shape && s && s != B && s->irBlock && s->predecessors.size() == 1 &&
                    s->predecessors[0] == B;
        if (!shape) continue;
        auto& bins = B->irBlock->instructions;
        size_t at = insertPosBeforeTerminators(bins);
        if (InstrAccess::flagFateFrom(bins, at, *fn) != InstrAccess::FlagFate::Overwritten) continue;

        std::vector<size_t> pos[2];
        for (int k = 0; k < 2; ++k)
            for (size_t i = 0; i < S[k]->irBlock->instructions.size(); ++i) {
                const Op op = S[k]->irBlock->instructions[i].op;
                if (op == OpRegistry::PHI) { shape = false; break; }
                if (!transparent(op)) pos[k].push_back(i);
            }
        if (!shape) continue;

        std::unordered_set<VReg> skippedDefs[2];
        std::unordered_map<VReg, VReg> local;   // arm 1's hoisted defs -> arm 0's
        std::vector<std::pair<size_t, size_t>> pairs;
        int skipped = 0;
        const size_t n = std::min(pos[0].size(), pos[1].size());
        for (size_t p = 0; p < n; ++p) {
            const Instruction& a = S[0]->irBlock->instructions[pos[0][p]];
            Instruction b = S[1]->irBlock->instructions[pos[1][p]];
            if (isBlockTerminator(a.op) || isBlockTerminator(b.op)) break;
            InstrAccess::forEachUseSlot(b, [&](VReg& u) {
                auto it = local.find(u);
                if (it != local.end()) u = it->second;
            });
            Key ka, kb;
            const VReg da = InstrAccess::getDef(a);
            const VReg db = InstrAccess::getDef(b);
            bool match = keyOf(a, ka) && keyOf(b, kb) && ka == kb &&
                         x64::isVirtualReg(da) && x64::isVirtualReg(db) && sameClass(da, db) &&
                         (skipped == 0 || isSpeculativeHoistOp(a.op));
            // A physical register's value can change across a skipped instruction (a call's
            // result register), so only virtual operands are hoisted.
            if (match) {
                VRegList uses;
                InstrAccess::getUses(a, uses);
                for (VReg u : uses)
                    match = match && x64::isVirtualReg(u) && !skippedDefs[0].count(u);
                uses.clear();
                InstrAccess::getUses(b, uses);
                for (VReg u : uses)
                    match = match && x64::isVirtualReg(u) && !skippedDefs[1].count(u);
            }
            match = match && flagsDeadAfter(*S[0], pos[0][p], *fn) &&
                    flagsDeadAfter(*S[1], pos[1][p], *fn);
            if (match) {
                pairs.push_back({ pos[0][p], pos[1][p] });
                local[db] = da;
                continue;
            }
            if (++skipped > kSkipLimit) break;
            for (int k = 0; k < 2; ++k) {
                const VReg d = InstrAccess::getDef(S[k]->irBlock->instructions[pos[k][p]]);
                if (d != NO_REG) skippedDefs[k].insert(d);
            }
        }
        // Out of lockstep (LLVM's GVNHoist, where SimplifyCFG's scan stops): the same value at
        // different positions -- one arm's extra ops ahead of it shift every later position, as
        // jump threading leaves when it copies a merge's test into both arms of an earlier one
        // (`b ? u : -u` beside `b ? s : -s`, atan2's sign of a pair). A pure, speculable op of arm
        // 0 pairs with any op of arm 1 of the same key whose operands, like its own, come from
        // above the branch or from ops already hoisted; repeated so a chain hoists in order.
        // Each arm's own copies are looked through (CopyProp has not run on the arms yet), so an
        // op reading `x' = copy x` compares and hoists as reading x.
        static const bool unordered = kHoistCommonUnordered.asBool();
        std::unordered_map<size_t, Instruction> resolvedA;   // arm 0's hoists, operands through copies
        if (unordered) {
            std::unordered_set<size_t> taken[2];
            for (const auto& pr : pairs) { taken[0].insert(pr.first); taken[1].insert(pr.second); }
            std::unordered_set<VReg> armDefs[2];
            std::unordered_map<VReg, VReg> copyOf[2];
            for (int k = 0; k < 2; ++k)
                for (size_t i : pos[k]) {
                    const Instruction& in = S[k]->irBlock->instructions[i];
                    const VReg d = InstrAccess::getDef(in);
                    if (d == NO_REG) continue;
                    armDefs[k].insert(d);
                    VReg s = InstrAccess::valueCopySource(*fn, in);
                    if (s == NO_REG) s = InstrAccess::fpCopySource(*fn, in);
                    if (s != NO_REG && x64::isVirtualReg(d)) copyOf[k][d] = s;
                }
            std::unordered_set<VReg> hoistedDefs[2];
            for (const auto& pr : pairs) {
                hoistedDefs[0].insert(InstrAccess::getDef(S[0]->irBlock->instructions[pr.first]));
                hoistedDefs[1].insert(InstrAccess::getDef(S[1]->irBlock->instructions[pr.second]));
            }
            auto origin = [&](int k, VReg v) {
                for (int guard = 0; guard < 64; ++guard) {
                    auto it = copyOf[k].find(v);
                    if (it == copyOf[k].end()) break;
                    v = it->second;
                }
                return v;
            };
            // `in` with its uses through the arm's copies (and arm 1's through the hoisted names),
            // or false when one of them is still computed in the arm.
            auto resolve = [&](const Instruction& in, int k, Instruction& out) {
                out = in;
                bool ok = true;
                InstrAccess::forEachUseSlot(out, [&](VReg& u) {
                    u = origin(k, u);
                    if (k == 1) {
                        auto it = local.find(u);
                        if (it != local.end()) u = it->second;
                    }
                    const bool inArm = armDefs[k].count(u) && !hoistedDefs[k].count(u) &&
                                       !(k == 1 && hoistedDefs[0].count(u));
                    ok = ok && x64::isVirtualReg(u) && !inArm;
                });
                return ok;
            };
            for (bool progress = true; progress;) {
                progress = false;
                for (size_t ia : pos[0]) {
                    if (taken[0].count(ia)) continue;
                    const Instruction& a0 = S[0]->irBlock->instructions[ia];
                    Instruction a;
                    if (isBlockTerminator(a0.op)) continue;
                    // Either arm computes it, so hoisting adds it to no path; what matters is that it
                    // cannot trap ahead of what stays in the arm. A scalar FP op cannot (a 32-byte one
                    // would extend a ymm value across the arm's legacy code: LICM's caveat).
                    const bool trapFree = isSpeculativeHoistOp(a0.op) || (isTrapFreeXmmOp(a0.op) && a0.size < 32);
                    if (!trapFree || !resolve(a0, 0, a)) {
                        CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %s unordered: %s %s\n", fn->name.c_str(),
                                        blockId(B).c_str(), renderInstr(a0).c_str(),
                                        trapFree ? "reads a value its arm computes" : "may trap");
                        continue;
                    }
                    Key ka;
                    const VReg da = InstrAccess::getDef(a);
                    if (!keyOf(a, ka) || !x64::isVirtualReg(da) || !flagsDeadAfter(*S[0], ia, *fn)) {
                        CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %s unordered: %s has no value key\n",
                                        fn->name.c_str(), blockId(B).c_str(), renderInstr(a0).c_str());
                        continue;
                    }
                    for (size_t ib : pos[1]) {
                        if (taken[1].count(ib)) continue;
                        const Instruction& b0 = S[1]->irBlock->instructions[ib];
                        Instruction b;
                        if (isBlockTerminator(b0.op) || !resolve(b0, 1, b)) continue;
                        Key kb;
                        const VReg db = InstrAccess::getDef(b);
                        if (!keyOf(b, kb) || kb != ka || !x64::isVirtualReg(db) || !sameClass(da, db) ||
                            !flagsDeadAfter(*S[1], ib, *fn))
                            continue;
                        CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %s unordered: %s pairs with %s\n",
                                        fn->name.c_str(), blockId(B).c_str(), renderInstr(a).c_str(),
                                        renderInstr(b0).c_str());
                        pairs.push_back({ia, ib});
                        resolvedA[ia] = a;
                        taken[0].insert(ia);
                        taken[1].insert(ib);
                        hoistedDefs[0].insert(da);
                        hoistedDefs[1].insert(db);
                        local[db] = da;
                        progress = true;
                        break;
                    }
                }
            }
        }
        if (pairs.empty()) continue;

        // Copy out before editing: the inserts and erases below move instructions.
        std::vector<Instruction> moved;
        for (const auto& pr : pairs) {
            auto it = resolvedA.find(pr.first);
            moved.push_back(it != resolvedA.end() ? it->second : S[0]->irBlock->instructions[pr.first]);
            CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %s hoists %s from %s and %s\n",
                            fn->name.c_str(), blockId(B).c_str(), renderInstr(moved.back()).c_str(),
                            blockId(S[0]).c_str(), blockId(S[1]).c_str());
        }
        bins.insert(bins.begin() + static_cast<std::ptrdiff_t>(at), moved.begin(), moved.end());
        for (int k = 0; k < 2; ++k) {
            auto& ins = S[k]->irBlock->instructions;
            // Highest first, so each erase leaves the rest's indices valid (an out-of-lockstep
            // pair's arm-1 index need not ascend with the pairs).
            std::vector<size_t> idx;
            for (const auto& pr : pairs) idx.push_back(k == 0 ? pr.first : pr.second);
            std::sort(idx.begin(), idx.end(), std::greater<size_t>());
            for (size_t i : idx) ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(i));
        }
        for (const auto& [from, to] : local) renames[from] = to;
        hoisted += pairs.size();
    }
    if (renames.empty()) return false;
    applyUseRenames(cfg, renames);
    CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: hoisted %zu common instruction(s)\n",
                    fn->name.c_str(), hoisted);
    return true;
}

// Indices of a block's instructions that are not NOPs.
std::vector<size_t> realInstrIndices(const BasicBlock* b) {
    std::vector<size_t> idx;
    for (size_t i = 0; i < b->instructions.size(); ++i)
        if (b->instructions[i].op != OpRegistry::NOP) idx.push_back(i);
    return idx;
}

// Two short-circuited tests: A ends `cmp ; jcc ; jmp` toward B and D, and B, entered only
// from A and holding nothing but its own `cmp ; jcc ; jmp`, goes on to D or to S.
struct TwoTestPair {
    CFGBlock* a = nullptr;
    CFGBlock* b = nullptr;
    const Instruction* aCmp = nullptr;
    const Instruction* aJcc = nullptr;
    const Instruction* bCmp = nullptr;
    const Instruction* bJcc = nullptr;
    size_t aCmpIdx = 0;
    size_t bCmpIdx = 0;
    bool aJccToB = false;   // A's jcc goes to B and its jmp to D; else the reverse
    bool bJccToS = false;   // B's jcc goes to S and its jmp to D; else the reverse
    BasicBlock* d = nullptr;
    BasicBlock* s = nullptr;
};

// The pair as ONE test of A's values (LLVM: SimplifyCFG FoldBranchToCommonDest; what makes
// two tests one is each caller's `rewrite`, which writes A's new tail -- the test and its
// jumps to S and D -- or declines). B goes unreachable. D loses B's edge, so D's phis must
// receive the same value from A and from B; S's phis take what B sent them, now from A.
template <typename Rewrite>
bool foldTwoTestBranches(CFG& cfg, const char* tag, Rewrite rewrite) {
    const CfgOfMap cfgOf = buildCfgOf(cfg);
    VRegMinter minter(cfg);
    std::vector<PhiFixup> fixups;
    std::unordered_set<const BasicBlock*> touched;
    // A's new tail replaces everything from `keep` on. Applied after the scan: a longer tail
    // can reallocate A's vector under the instruction pointers a rewrite's analyses hold.
    struct TailEdit { InstrVec* ins; size_t keep; std::vector<Instruction> tail; };
    std::vector<TailEdit> tails;
    size_t folded = 0;
    for (auto& cbA : cfg.blocks) {
        CFGBlock* A = cbA.get();
        if (!A->reachable || !A->irBlock || touched.count(A->irBlock)) continue;
        auto& ain = A->irBlock->instructions;
        const size_t n = ain.size();
        if (n < 3) continue;
        const Instruction& aJmp = ain[n - 1];
        const Instruction& aJcc = ain[n - 2];
        if (aJmp.op != Op::X86_JMP || !isCondJumpOp(aJcc.op)) continue;
        if (!aJcc.targetBlock || !aJmp.targetBlock || aJcc.targetBlock == aJmp.targetBlock) continue;
        // Which successor is the second test?
        for (int side = 0; side < 2; ++side) {
            TwoTestPair p;
            p.a = A;
            p.aCmp = &ain[n - 3];
            p.aJcc = &aJcc;
            p.aCmpIdx = n - 3;
            p.aJccToB = side == 0;
            BasicBlock* bIr = p.aJccToB ? aJcc.targetBlock : aJmp.targetBlock;
            p.d = p.aJccToB ? aJmp.targetBlock : aJcc.targetBlock;
            CFGBlock* B = cfgNode(bIr, cfgOf);
            if (!B) continue;
            if (B == A || touched.count(bIr) || B->predecessors.size() != 1 || B->predecessors[0] != A)
                continue;
            const std::vector<size_t> bi = realInstrIndices(bIr);
            if (bi.size() != 3) continue;
            const Instruction& bJcc = bIr->instructions[bi[1]];
            const Instruction& bJmp = bIr->instructions[bi[2]];
            if (!isCondJumpOp(bJcc.op) || bJmp.op != Op::X86_JMP) continue;
            // One of B's targets is D, the other is S.
            if (bJcc.targetBlock == p.d && bJmp.targetBlock != p.d) { p.s = bJmp.targetBlock; p.bJccToS = false; }
            else if (bJmp.targetBlock == p.d && bJcc.targetBlock != p.d) { p.s = bJcc.targetBlock; p.bJccToS = true; }
            else continue;
            if (!p.s || p.s == A->irBlock || p.s == bIr) continue;
            p.b = B;
            p.bCmp = &bIr->instructions[bi[0]];
            p.bJcc = &bJcc;
            p.bCmpIdx = bi[0];
            auto dit = cfgOf.find(p.d);
            auto sit = cfgOf.find(p.s);
            if (dit == cfgOf.end() || sit == cfgOf.end()) continue;
            CFGBlock* D = dit->second;
            CFGBlock* S = sit->second;
            int aSlot = -1, bSlot = -1;
            for (int i = 0; i < static_cast<int>(D->predecessors.size()); ++i) {
                if (D->predecessors[i] == A) aSlot = i;
                else if (D->predecessors[i] == B) bSlot = i;
            }
            if (aSlot < 0 || bSlot < 0) continue;
            bool phisAgree = true;
            for (const Instruction& in : p.d->instructions) {
                if (in.op != OpRegistry::PHI) continue;
                if (static_cast<size_t>(std::max(aSlot, bSlot)) >= in.callArgs.size() ||
                    in.callArgs[aSlot] != in.callArgs[bSlot]) { phisAgree = false; break; }
            }
            if (!phisAgree) continue;
            std::vector<Instruction> tail;
            if (!rewrite(p, minter, tail)) continue;

            // Record D's and S's phis against the old predecessors, then edit.
            std::vector<PhiFixup> local;
            recordPhiFixups({D, S}, tag, local);
            for (PhiFixup& f : local) {
                if (f.block == p.d) {
                    f.edges.erase(std::remove_if(f.edges.begin(), f.edges.end(),
                        [&](const std::pair<BasicBlock*, VReg>& e) { return e.first == bIr; }),
                        f.edges.end());
                } else {
                    for (auto& e : f.edges) if (e.first == bIr) e.first = A->irBlock;
                }
            }
            tails.push_back({&ain, n - 3, std::move(tail)});
            // B is unreachable once applied; removeUnreachable drops it later this round.
            for (PhiFixup& f : local) fixups.push_back(std::move(f));
            touched.insert(A->irBlock);
            touched.insert(bIr);
            touched.insert(p.d);
            touched.insert(p.s);
            ++folded;
            break;
        }
    }
    if (!folded) return false;
    for (TailEdit& e : tails) {
        e.ins->resize(e.keep);
        e.ins->insert(e.ins->end(), e.tail.begin(), e.tail.end());
    }
    cfg.rebuildEdges();
    applyPhiFixups(fixups);
    return true;
}

// foldRangeCheckBranches -- `x >= lo && x <= hi` lowers to two blocks: A tests one bound
// and falls into B, which holds nothing but the test of the other bound, and both send the
// failure to the same block D. That is one interval test on x, so A takes it as
// `t = x - lo ; cmp t, hi - lo ; jbe S ; jmp D` and B goes away (LLVM: SimplifyCFG
// FoldBranchToCommonDest merges the two conditions, InstCombine's and-of-icmps range fold
// rewrites them as one unsigned compare). atoi_loop's digit test `c >= 48 && c <= 57` is the
// shape -- two branches per byte where gcc spends one.
//
// THE INTERVALS LIVE IN ONE ORDER. A signed compare's operands are biased by the sign bit
// of the compare's width, which maps signed order onto unsigned order, so one uint64
// interval intersection serves both; the two compares must agree on signedness, since a
// signed and an unsigned bound do not make one interval. `(x - lo) u<= hi - lo` holds
// exactly when lo <= x <= hi in either order, computed at the compare's width.
//
// D loses B's edge, so D's phis must receive the same value from A and from B; S's phis
// take what B sent them, now from A.
static bool foldRangeCheckBranches(CFG& cfg) {
    static const bool on = kFoldRangeCheck.asBool();
    if (!on || !cfg.function) return false;
    const char* fnName = cfg.function->name.c_str();
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    auto origin = [&](VReg v) { return ssaCopyOrigin(*cfg.function, v, defIns); };
    struct Interval { uint64_t lo; uint64_t hi; bool empty; };
    // The values of `cmp x, imm` that take the jump `jcc` (taken) or fall to the jmp, as one
    // interval in biased-unsigned order. Width 4 or 8; false for an unordered jump.
    auto intervalFor = [](Op jcc, int64_t imm, int width, bool taken, bool& isSigned,
                          Interval& out) -> bool {
        Op j = taken ? jcc : invertJccOp(jcc);
        int kind;   // 0 <, 1 <=, 2 >, 3 >=
        switch (j) {
            case Op::X86_JL:  kind = 0; isSigned = true;  break;
            case Op::X86_JLE: kind = 1; isSigned = true;  break;
            case Op::X86_JG:  kind = 2; isSigned = true;  break;
            case Op::X86_JGE: kind = 3; isSigned = true;  break;
            case Op::X86_JB:  kind = 0; isSigned = false; break;
            case Op::X86_JBE: kind = 1; isSigned = false; break;
            case Op::X86_JA:  kind = 2; isSigned = false; break;
            case Op::X86_JAE: kind = 3; isSigned = false; break;
            default: return false;
        }
        const uint64_t mask = lowBytesMask(width);
        const uint64_t bias = isSigned ? (uint64_t(1) << (width * 8 - 1)) : 0;
        const uint64_t c = (static_cast<uint64_t>(imm) & mask) ^ bias;
        out.empty = false;
        switch (kind) {
            case 0: if (c == 0) { out.empty = true; return true; } out.lo = 0; out.hi = c - 1; break;
            case 1: out.lo = 0; out.hi = c; break;
            case 2: if (c == mask) { out.empty = true; return true; } out.lo = c + 1; out.hi = mask; break;
            default: out.lo = c; out.hi = mask; break;
        }
        return true;
    };

    return foldTwoTestBranches(cfg, "fold-range-check",
                               [&](const TwoTestPair& p, VRegMinter& minter, std::vector<Instruction>& tail) {
            const Instruction& aCmp = *p.aCmp;
            const Instruction& bCmp = *p.bCmp;
            if (aCmp.op != Op::CMP_RI || bCmp.op != Op::CMP_RI) return false;
            const int width = aCmp.operandBytes();
            if ((width != 4 && width != 8) || bCmp.operandBytes() != width) return false;
            if (origin(bCmp.rs1) != origin(aCmp.rs1)) return false;
            // Value-initialized: an empty interval sets only `empty`, and GCC cannot see that its
            // lo / hi are never read then (-Wmaybe-uninitialized under -Werror).
            Interval ia{}, ib{};
            bool sa = false, sb = false;
            if (!intervalFor(p.aJcc->op, aCmp.imm, width, p.aJccToB, sa, ia)) return false;
            if (!intervalFor(p.bJcc->op, bCmp.imm, width, p.bJccToS, sb, ib)) return false;
            if (sa != sb || ia.empty || ib.empty) return false;
            const uint64_t lo = std::max(ia.lo, ib.lo), hi = std::min(ia.hi, ib.hi);
            if (lo > hi) return false;
            // Back to the compare's own encoding, then the two immediates the test needs.
            const uint64_t mask = lowBytesMask(width);
            const uint64_t bias = sa ? (uint64_t(1) << (width * 8 - 1)) : 0;
            const uint64_t loRaw = (lo ^ bias) & mask;
            const uint64_t span = (hi - lo) & mask;
            // Width 8 reads both immediates sign-extended from 32 bits; width 4 reads them as
            // 32-bit values, so any lo or span fits there.
            const int64_t loImm = width == 8 ? static_cast<int64_t>(loRaw)
                                             : static_cast<int64_t>(static_cast<int32_t>(loRaw));
            if (width == 8 && (span > 0x7fffffffULL || loImm < INT32_MIN || loImm > INT32_MAX)) return false;
            const VReg x = aCmp.rs1;
            const VReg t = minter.mintLike(x);
            // `x - lo` spelled as the source spells it (`c - 48`), so CSE can hand the same
            // value to an arm that recomputes it.
            Instruction sub{Op::SUB_RI};
            sub.rd = t;
            sub.rs1 = x;
            sub.imm = loImm;
            sub.size = static_cast<uint8_t>(width);
            Instruction cmp{Op::CMP_RI};
            cmp.rs1 = t;
            cmp.imm = width == 8 ? static_cast<int64_t>(span) : static_cast<int64_t>(static_cast<int32_t>(span));
            cmp.size = static_cast<uint8_t>(width);
            Instruction jbe{Op::X86_JBE};
            jbe.targetBlock = p.s;
            Instruction jmp{Op::X86_JMP};
            jmp.targetBlock = p.d;
            CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %s and %s test one range -> %s ; %s\n", fnName,
                            blockId(p.a).c_str(), blockId(p.b).c_str(), renderInstr(sub).c_str(),
                            renderInstr(cmp).c_str());
            tail = {sub, cmp, jbe, jmp};
            return true;
        });
}

// foldZeroTestBranches -- `x != 0 || y != 0` lowers to two blocks: A tests x and goes to D
// when it is nonzero, else falls into B, which holds nothing but the same test of y toward
// D. D is reached exactly when `x | y` is nonzero, so A takes that one test and B goes away
// (LLVM: SimplifyCFG FoldBranchToCommonDest merges the two conditions, InstCombine folds
// `(x != 0) | (y != 0)` to `(x | y) != 0`). `x == 0 && y == 0` is the same pair, D its
// failure side. An iterator's end test is the shape -- `node != end.node || pos != end.pos`,
// end being (null, 0) -- and as two blocks it is a loop header the rotator cannot take, so
// oset's walk kept its test at the top of the loop.
//
// Reading `y` in A is sound: B holds only its compare, so `y` is defined above B, and B's
// one predecessor is A, so that def dominates A too.
bool foldZeroTestBranches(CFG& cfg, AnalysisManager& am) {
    static const bool on = kFoldZeroTest.asBool();
    if (!on || !cfg.function) return false;
    const char* fnName = cfg.function->name.c_str();
    // The zero can still be a copy of `mov v, 0` here; ConstProp folds it into the compare
    // only later. Earlier rules this round edited the CFG, so the tree is rebuilt.
    am.invalidate<DominanceAnalysis>();
    am.getResult<DominanceAnalysis>(cfg);
    ConstOperandResolver consts;
    consts.build(cfg);
    // The value `cmp`, the instruction at `idx` of `cb`, tests against zero, or NO_REG.
    auto zeroTested = [&](const CFGBlock& cb, size_t idx, const Instruction& cmp) -> VReg {
        if (cmp.op == Op::TEST_RR) return cmp.rs1 == cmp.rs2 ? cmp.rs1 : NO_REG;
        if (cmp.op == Op::CMP_RI) return cmp.imm == 0 ? cmp.rs1 : NO_REG;
        if (cmp.op != Op::CMP_RR) return NO_REG;
        int64_t k = 0;
        if (consts.resolve(cb, idx, cmp.rs2, k, 0) && k == 0) return cmp.rs1;
        if (consts.resolve(cb, idx, cmp.rs1, k, 0) && k == 0) return cmp.rs2;
        return NO_REG;
    };
    return foldTwoTestBranches(cfg, "fold-zero-test",
                               [&](const TwoTestPair& p, VRegMinter& minter, std::vector<Instruction>& tail) {
            const int width = p.aCmp->operandBytes();
            if ((width != 4 && width != 8) || p.bCmp->operandBytes() != width) return false;
            // Each block's edge to D must be its "nonzero" side.
            const Op aToD = p.aJccToB ? invertJccOp(p.aJcc->op) : p.aJcc->op;
            const Op bToD = p.bJccToS ? invertJccOp(p.bJcc->op) : p.bJcc->op;
            if (aToD != Op::X86_JNE || bToD != Op::X86_JNE) return false;
            const VReg x = zeroTested(*p.a, p.aCmpIdx, *p.aCmp);
            const VReg y = zeroTested(*p.b, p.bCmpIdx, *p.bCmp);
            if (x == NO_REG || y == NO_REG) return false;
            Instruction orI{Op::OR_RR};
            orI.rd = minter.mintLike(x);
            orI.rs1 = x;
            orI.rs2 = y;
            orI.size = static_cast<uint8_t>(width);
            Instruction cmp{Op::CMP_RI};
            cmp.rs1 = orI.rd;
            cmp.imm = 0;
            cmp.size = static_cast<uint8_t>(width);
            Instruction jne{Op::X86_JNE};
            jne.targetBlock = p.d;
            Instruction jmp{Op::X86_JMP};
            jmp.targetBlock = p.s;
            CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %s and %s test two values against zero -> %s ; %s\n",
                            fnName, blockId(p.a).c_str(), blockId(p.b).c_str(), renderInstr(orI).c_str(),
                            renderInstr(cmp).c_str());
            tail = {orI, cmp, jne, jmp};
            return true;
        });
}

// The tail `cmp ; je/jne ; jmp` of a block: the compare, and which target equality takes.
struct CompareChainLink {
    CFGBlock* blk = nullptr;
    const Instruction* cmp = nullptr;
    BasicBlock* eq = nullptr;
    BasicBlock* ne = nullptr;
    size_t cmpIdx = 0;
};

// A chain's rewrite: A keeps its first `aKeep` instructions and gains `aTail`; B1 becomes
// `b1Body`. Every block involved is `touched`, so no two edits share one.
struct CompareChainEdit {
    InstrVec* a = nullptr;
    size_t aKeep = 0;
    std::vector<Instruction> aTail{};
    InstrVec* b1 = nullptr;
    std::vector<Instruction> b1Body{};
};

// foldCompareChainToBitTest's state across every chain of one function; the phases are its
// methods, run in order by foldChainAt for each candidate head block.
struct CompareChainFold {
    CFG& cfg;
    const char* fnName = "";
    DefInstrMap defIns{};
    CfgOfMap cfgOf{};
    VRegMinter minter;
    std::vector<PhiFixup> fixups{};
    std::unordered_set<const BasicBlock*> touched{};
    std::vector<CompareChainEdit> edits{};
    size_t folded = 0;
    // Where a dying copy is read: the edits below are applied only after the walk, so one
    // index, built at the first chain reaching the check (most functions have none), serves
    // every chain's escape check.
    std::optional<MentionIndex> chainMentions{};

    explicit CompareChainFold(CFG& c);
    VReg origin(VReg v);
    CFGBlock* cfgFor(const BasicBlock* b);
    bool tailLink(CFGBlock* b, CompareChainLink& out);
    bool sameOperand(const Instruction& a, const Instruction& b);
    void collectChain(CFGBlock* A, const CompareChainLink& first, std::vector<CompareChainLink>& chain);
    bool bitTestRange(const std::vector<CompareChainLink>& chain, int width, uint64_t& lo, uint64_t& hi, uint64_t& bits);
    bool phiValueFrom(CFGBlock* M, const std::vector<const CFGBlock*>& from, std::vector<std::pair<size_t, VReg>>& out);
    bool chainRemovable(const std::vector<CompareChainLink>& chain, const std::unordered_set<const CFGBlock*>& inChain,
                        CFGBlock* T, CFGBlock* F, const std::vector<std::pair<size_t, VReg>>& tVals,
                        const std::vector<std::pair<size_t, VReg>>& fVals);
    void rewritePhiEdges(const std::vector<CompareChainLink>& chain, const std::unordered_set<const CFGBlock*>& inChain,
                         CFGBlock* A, CFGBlock* B1, BasicBlock* tIr, const std::vector<std::pair<size_t, VReg>>& tVals,
                         const std::vector<std::pair<size_t, VReg>>& fVals, std::vector<PhiFixup>& local);
    CompareChainEdit buildEdit(CFGBlock* A, CFGBlock* B1, const CompareChainLink& first, int width, uint64_t lo,
                               uint64_t hi, uint64_t bits, BasicBlock* tIr, BasicBlock* fIr);
    bool foldChainAt(CFGBlock* A);
    bool finish();
};

CompareChainFold::CompareChainFold(CFG& c)
    : cfg(c), fnName(c.function->name.c_str()), defIns(buildDefInstrMap(c)), cfgOf(buildCfgOf(c)), minter(c) {}

VReg CompareChainFold::origin(VReg v) { return ssaCopyOrigin(*cfg.function, v, defIns); }

CFGBlock* CompareChainFold::cfgFor(const BasicBlock* b) { return cfgNode(b, cfgOf); }

bool CompareChainFold::tailLink(CFGBlock* b, CompareChainLink& out) {
    auto& in = b->irBlock->instructions;
    if (in.size() < 3) return false;
    const Instruction& jmp = in[in.size() - 1];
    const Instruction& jcc = in[in.size() - 2];
    const Instruction& cmp = in[in.size() - 3];
    if (jmp.op != Op::X86_JMP || !jmp.targetBlock || !jcc.targetBlock) return false;
    if (cmp.op != Op::CMP_RI && cmp.op != Op::CMP_MI) return false;
    if (jcc.op == Op::X86_JE)       { out.eq = jcc.targetBlock; out.ne = jmp.targetBlock; }
    else if (jcc.op == Op::X86_JNE) { out.eq = jmp.targetBlock; out.ne = jcc.targetBlock; }
    else return false;
    if (out.eq == out.ne) return false;
    out.blk = b;
    out.cmp = &cmp;
    out.cmpIdx = in.size() - 3;
    return true;
}

// Do two compares read the same value: the same register (through copies), or the same
// register-addressed memory at the same width?
bool CompareChainFold::sameOperand(const Instruction& a, const Instruction& b) {
    auto findDef = [&](VReg r) { return defInstrOf(defIns, r); };
    if (a.op != b.op || a.operandBytes() != b.operandBytes()) return false;
    if (a.op == Op::CMP_RI) return origin(a.rs1) == origin(b.rs1);
    const MemOperand ma = memOperand(a), mb = memOperand(b);
    const RegAddr* ra = std::get_if<RegAddr>(&ma);
    const RegAddr* rb = std::get_if<RegAddr>(&mb);
    return ra && rb && ra->seg == rb->seg &&
           InstrAccess::traceAddrOrigin(a, findDef) == InstrAccess::traceAddrOrigin(b, findDef);
}

// Collect the chain: each next block has A's chain as its only predecessor, holds only
// copies + its tail, tests the same operand, and sends equality to the same T.
void CompareChainFold::collectChain(CFGBlock* A, const CompareChainLink& first, std::vector<CompareChainLink>& chain) {
    for (;;) {
        CFGBlock* nb = cfgFor(chain.back().ne);
        if (!nb || nb == A || touched.count(nb->irBlock) || nb->predecessors.size() != 1 ||
            nb->predecessors[0] != chain.back().blk)
            break;
        CompareChainLink l;
        if (!tailLink(nb, l) || l.eq != first.eq || !sameOperand(*l.cmp, *first.cmp)) break;
        bool onlyCopies = true;
        for (size_t i = 0; i < l.cmpIdx; ++i) {
            const Instruction& in = nb->irBlock->instructions[i];
            if (in.op != OpRegistry::NOP && InstrAccess::copySource(in) == NO_REG) { onlyCopies = false; break; }
        }
        if (!onlyCopies) break;
        chain.push_back(l);
    }
}

// The constants, at the compare's width, unsigned.
bool CompareChainFold::bitTestRange(const std::vector<CompareChainLink>& chain, int width, uint64_t& lo,
                                    uint64_t& hi, uint64_t& bits) {
    const uint64_t wmask = lowBytesMask(width);
    std::vector<uint64_t> cs;
    for (const CompareChainLink& l : chain) cs.push_back(static_cast<uint64_t>(l.cmp->imm) & wmask);
    // Every member below 64 tests the raw value against bits at their own positions -- no
    // subtract ahead of the two branches (clang's form for ws_skip: `cmp c, 32 ; ja ; bt`).
    // Otherwise the members are rebased to the smallest.
    hi = *std::max_element(cs.begin(), cs.end());
    lo = hi < 64 ? 0 : *std::min_element(cs.begin(), cs.end());
    if (hi - lo > 63) return false;
    bits = 0;
    for (uint64_t c : cs) bits |= uint64_t(1) << (c - lo);
    // The sub's immediate: width 8 reads it sign-extended from 32 bits.
    if (width == 8 && lo > 0x7fffffffULL) return false;
    return true;
}

// T's phis: every chain input traces to one value. F's: its input from the last block.
bool CompareChainFold::phiValueFrom(CFGBlock* M, const std::vector<const CFGBlock*>& from,
                                    std::vector<std::pair<size_t, VReg>>& out) {
    size_t idx = 0;
    for (const Instruction& in : M->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) { ++idx; continue; }
        VReg v = NO_REG;
        for (size_t p = 0; p < M->predecessors.size() && p < in.callArgs.size(); ++p) {
            if (std::find(from.begin(), from.end(), M->predecessors[p]) == from.end()) continue;
            const VReg o = origin(in.callArgs[p]);
            if (v == NO_REG) v = o;
            else if (v != o) return false;
        }
        if (v != NO_REG) out.push_back({idx, v});
        ++idx;
    }
    return true;
}

// Whether the chain's blocks 2..n can be dropped: their copies are read nowhere but the
// phis, and the phi inputs the new edges carry exist above the chain.
bool CompareChainFold::chainRemovable(const std::vector<CompareChainLink>& chain,
                                      const std::unordered_set<const CFGBlock*>& inChain, CFGBlock* T, CFGBlock* F,
                                      const std::vector<std::pair<size_t, VReg>>& tVals,
                                      const std::vector<std::pair<size_t, VReg>>& fVals) {
    // Copies defined in blocks 2..n die with them: no reader outside the chain but the phis.
    std::unordered_set<VReg> dying;
    for (size_t k = 1; k < chain.size(); ++k)
        for (size_t i = 0; i < chain[k].cmpIdx; ++i) {
            const VReg d = InstrAccess::getDef(chain[k].blk->irBlock->instructions[i]);
            if (d != NO_REG) dying.insert(d);
        }
    bool escapes = false;
    VRegList uses;
    const VRegList dyingList(dying.begin(), dying.end());
    if (!chainMentions) chainMentions.emplace(cfg);
    for (CFGBlock* cb : chainMentions->blocksNaming(dyingList)) {
        if (!cb->reachable || !cb->irBlock || inChain.count(cb)) continue;
        for (const Instruction& in : cb->irBlock->instructions) {
            if (in.op == OpRegistry::PHI && (cb == T || cb == F)) continue;
            uses.clear();
            InstrAccess::getAllUses(in, uses);
            for (VReg u : uses) if (dying.count(u)) { escapes = true; break; }
            if (escapes) break;
        }
        if (escapes) break;
    }
    if (escapes) return false;
    // The phi inputs the new edges carry must exist above the chain: an origin defined in
    // a dying block would leave the edge reading nothing.
    bool phiInputsSurvive = true;
    for (const auto& pv : tVals) if (dying.count(pv.second)) phiInputsSurvive = false;
    for (const auto& pv : fVals) if (dying.count(pv.second)) phiInputsSurvive = false;
    return phiInputsSurvive;
}

// Re-point the recorded phis of T and F at the new edges.
void CompareChainFold::rewritePhiEdges(const std::vector<CompareChainLink>& chain,
                                       const std::unordered_set<const CFGBlock*>& inChain, CFGBlock* A,
                                       CFGBlock* B1, BasicBlock* tIr,
                                       const std::vector<std::pair<size_t, VReg>>& tVals,
                                       const std::vector<std::pair<size_t, VReg>>& fVals,
                                       std::vector<PhiFixup>& local) {
    for (PhiFixup& f : local) {
        const bool isT = f.block == tIr;
        const auto& vals = isT ? tVals : fVals;
        VReg carried = NO_REG;
        for (const auto& pv : vals) if (static_cast<int>(pv.first) == f.idx) carried = pv.second;
        f.edges.erase(std::remove_if(f.edges.begin(), f.edges.end(),
            [&](const std::pair<BasicBlock*, VReg>& e) {
                const CFGBlock* p = cfgFor(e.first);
                return isT ? inChain.count(p) > 0 : p == chain.back().blk;
            }), f.edges.end());
        if (isT) {
            f.edges.push_back({B1->irBlock, carried});
        } else {
            f.edges.push_back({A->irBlock, carried});
            f.edges.push_back({B1->irBlock, carried});
        }
    }
}

CompareChainEdit CompareChainFold::buildEdit(CFGBlock* A, CFGBlock* B1, const CompareChainLink& first, int width,
                                             uint64_t lo, uint64_t hi, uint64_t bits, BasicBlock* tIr,
                                             BasicBlock* fIr) {
    // A: the value (loaded once for the memory form), its offset, the range check. Built
    // here, applied after the scan: rewriting A and B1 now would grow / clear vectors that
    // `defIns` points into, under a later chain's origin() and phiValueFrom queries.
    CompareChainEdit edit;
    edit.a = &A->irBlock->instructions;
    edit.aKeep = first.cmpIdx;
    edit.b1 = &B1->irBlock->instructions;
    std::vector<Instruction>& ain = edit.aTail;
    const Instruction firstCmp = *first.cmp;
    VReg value = firstCmp.rs1;
    if (firstCmp.op == Op::CMP_MI) {
        value = minter.mint(8, false);
        Instruction ld{Op::MOVX_RM};
        ld.rd = value;
        ld.size = static_cast<uint8_t>(width);
        setMemOperand(ld, memOperand(firstCmp));
        ain.push_back(ld);
    }
    const uint8_t opw = width == 8 ? 8 : 4;   // a narrower value was zero-extended into 32 bits
    VReg t = value;
    if (lo != 0) {
        t = minter.mint(opw, false);
        Instruction sub{Op::SUB_RI};
        sub.rd = t;
        sub.rs1 = value;
        sub.imm = static_cast<int64_t>(lo);
        sub.size = opw;
        ain.push_back(sub);
    }
    Instruction rng{Op::CMP_RI};
    rng.rs1 = t;
    rng.imm = static_cast<int64_t>(hi - lo);
    rng.size = opw;
    Instruction ja{Op::X86_JA};
    ja.targetBlock = fIr;
    Instruction toB1{Op::X86_JMP};
    toB1.targetBlock = B1->irBlock;
    ain.push_back(rng);
    ain.push_back(ja);
    ain.push_back(toB1);
    // B1: the membership test. Its copies are dead (checked above); it keeps nothing else.
    const VReg m = minter.mint(8, false);
    std::vector<Instruction>& bin = edit.b1Body;
    bin.push_back(Instr::mov_ri(m, static_cast<int64_t>(bits)));
    bin.push_back(Instr::bt_rr(m, t));
    Instruction jb{Op::X86_JB};
    jb.targetBlock = tIr;
    Instruction toF{Op::X86_JMP};
    toF.targetBlock = fIr;
    bin.push_back(jb);
    bin.push_back(toF);
    return edit;
}

// Try to fold the chain headed at A; true when its edit was recorded.
bool CompareChainFold::foldChainAt(CFGBlock* A) {
    if (!A->reachable || !A->irBlock || touched.count(A->irBlock)) return false;
    CompareChainLink first;
    if (!tailLink(A, first)) return false;
    const int width = first.cmp->operandBytes();
    std::vector<CompareChainLink> chain{first};
    collectChain(A, first, chain);
    if (chain.size() < 3) return false;
    BasicBlock* tIr = first.eq;
    BasicBlock* fIr = chain.back().ne;
    CFGBlock* T = cfgFor(tIr);
    CFGBlock* F = cfgFor(fIr);
    if (!T || !F || T == F) return false;
    std::unordered_set<const CFGBlock*> inChain;
    for (const CompareChainLink& l : chain) inChain.insert(l.blk);
    if (inChain.count(T) || inChain.count(F)) return false;
    // Edits apply after the scan, each against the CFG the scan saw: a second chain into the
    // same T or F would record that phi's inputs from the first chain's links, and re-install
    // them over the first's rewrite (bindgen's five copies of one `||` chain, threaded apart,
    // left their join's phi reading a copy the first fold had removed). It folds next round.
    bool overlaps = touched.count(tIr) || touched.count(fIr);
    for (const CompareChainLink& l : chain) overlaps = overlaps || touched.count(l.blk->irBlock);
    if (overlaps) {
        CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: chain at %s shares a block with one folded this round -- next round\n",
                        fnName, blockId(A).c_str());
        return false;
    }
    uint64_t lo = 0, hi = 0, bits = 0;
    if (!bitTestRange(chain, width, lo, hi, bits)) return false;

    std::vector<const CFGBlock*> chainBlocks(inChain.begin(), inChain.end());
    std::vector<std::pair<size_t, VReg>> tVals, fVals;
    if (!phiValueFrom(T, chainBlocks, tVals)) return false;
    if (!phiValueFrom(F, {chain.back().blk}, fVals)) return false;
    if (!chainRemovable(chain, inChain, T, F, tVals, fVals)) return false;

    // Record T's and F's phis against the old predecessors, then re-point the edges.
    CFGBlock* B1 = chain[1].blk;
    std::vector<PhiFixup> local;
    recordPhiFixups({T, F}, "fold-compare-chain", local);
    rewritePhiEdges(chain, inChain, A, B1, tIr, tVals, fVals, local);

    edits.push_back(buildEdit(A, B1, first, width, lo, hi, bits, tIr, fIr));
    CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: %zu-compare chain at %s -> range %llu..%llu, bt 0x%llx\n",
                    fnName, chain.size(), blockId(A).c_str(), (unsigned long long)lo,
                    (unsigned long long)hi, (unsigned long long)bits);
    for (PhiFixup& f : local) fixups.push_back(std::move(f));
    for (const CompareChainLink& l : chain) touched.insert(l.blk->irBlock);
    touched.insert(tIr);
    touched.insert(fIr);
    ++folded;
    return true;
}

// Apply every recorded edit after the scan; false when nothing folded.
bool CompareChainFold::finish() {
    if (!folded) return false;
    for (CompareChainEdit& e : edits) {
        e.a->resize(e.aKeep);
        e.a->insert(e.a->end(), e.aTail.begin(), e.aTail.end());
        e.b1->assign(e.b1Body.begin(), e.b1Body.end());
    }
    cfg.rebuildEdges();
    applyPhiFixups(fixups);
    return true;
}

// foldCompareChainToBitTest -- `x == c1 || x == c2 || ...` lowers to a chain of blocks, each
// testing one constant against the same x and sending equality to one target T, the last
// sending inequality to F. With three or more constants all within 64 of each other that is a
// membership test: `t = x - min ; cmp t, max - min ; ja F` then `bt mask, t ; jb T ; jmp F`
// (LLVM: SimplifyCFG turns the chain into a switch, SelectionDAG lowers a dense switch with
// few destinations to bit tests). ws_skip's `c == 32 || c == 9 || c == 10 || c == 13` is the
// shape -- four compares and branches per byte where clang spends two.
//
// THE COMPARED VALUE is a register (CMP_RI) or, once FoldLoadIntoAlu has folded the shared
// load into every compare, one memory operand (CMP_MI) at the same address in every block.
// The memory form is loaded once, zero-extended, in the first block; the chain blocks hold
// no store, so every compare read the same bytes.
//
// THE CHAIN BLOCKS hold nothing but the compare and its branches, plus copies of the value
// T's phi receives (each block forwards it). Those copies vanish with their blocks, so they
// may be read only inside the chain or by T's and F's phis, and the phi inputs from the chain
// must trace to one value, which the rewritten edges carry instead.
bool foldCompareChainToBitTest(CFG& cfg) {
    static const bool on = kFoldCompareChain.asBool();
    if (!on || !cfg.function) return false;
    CompareChainFold run(cfg);
    for (auto& cbA : cfg.blocks) run.foldChainAt(cbA.get());
    return run.finish();
}

bool simplifyCfgSSA(CFG& cfg, AnalysisManager& am) {
    static const bool cfgSimplifySsa = kCfgSimplifySsa.asBool();
    if (!cfgSimplifySsa) return false;
    const bool DBG = cfgDebugActive();
    const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
    bool any = false;
    const int kMaxRounds = 32;   // runaway guard
    int round = 0;
    // Under PHORM_VERIFY, strict SSA after each rule that changed something, so a broken one
    // is named rather than the pass running them all.
    static const bool verify = kVerify.asBool();
    auto checked = [&](bool did, const char* rule) {
        if (verify && did) {
            am.invalidate();
            phorm_verify::checkStrictSsa(cfg, am, rule);
        }
        return did;
    };
    for (; round < kMaxRounds; ++round) {
        // A count through the timing table: one "ms" per round.
        if (cfg_pass_timer::g_accum)
            (*cfg_pass_timer::g_accum)["SimplifyCfgSsa::Rounds(1ms=1)"] += 1000000;
        bool phi1, fold, kphi, uzero, dom, hoist, merge, unreach;
        { CFG_PASS_TIME("SimplifyCfgSsa::Phis");
          phi1 = foldTrivialPhis(cfg);          // before the merge rule, which a 1-pred phi blocks
          phi1 = mergeDuplicatePhis(cfg) || phi1; }
        checked(phi1, "SimplifyCfgSsa::Phis");
        { CFG_PASS_TIME("SimplifyCfgSsa::CommonDest");
          fold = foldBranchToCommonDest(cfg); }   // phi-safe (folded block keeps its single pred entry, renumbers nothing)
        checked(fold, "SimplifyCfgSsa::CommonDest");
        { CFG_PASS_TIME("SimplifyCfgSsa::KnownPhi");
          kphi = foldBranchOnKnownPhiInput(cfg); } // M3: thread an edge whose phi arg makes the branch constant
        checked(kphi, "SimplifyCfgSsa::KnownPhi");
        { CFG_PASS_TIME("SimplifyCfgSsa::CompareFolds");
          std::optional<cfg_pass_timer::Scope> rule;
          rule.emplace("CompareFolds::UnsignedZero");
          uzero = foldUnsignedCompareAgainstZero(cfg); // unsigned x<0 / x>=0 against a proven zero
          rule.emplace("CompareFolds::RangeCheck");
          uzero = foldRangeCheckBranches(cfg) || uzero;   // `x >= lo && x <= hi` -> one unsigned test
          rule.emplace("CompareFolds::ZeroTest");
          uzero = foldZeroTestBranches(cfg, am) || uzero;   // `x != 0 || y != 0` -> `(x | y) != 0`
          rule.emplace("CompareFolds::BitTest");
          uzero = foldCompareChainToBitTest(cfg) || uzero;   // `x == a || x == b || ...` -> range + bt
          rule.emplace("CompareFolds::DissolveOffsets");
          uzero = dissolveOffsets(cfg) || uzero; }           // `x + c` read only by `== K` / `+ c2`
        checked(uzero, "SimplifyCfgSsa::CompareFolds");
        { CFG_PASS_TIME("SimplifyCfgSsa::Dominated");
          dom = foldDominatedBranches(cfg, am); }  // a re-test a dominating guard decided
        checked(dom, "SimplifyCfgSsa::Dominated");
        { CFG_PASS_TIME("SimplifyCfgSsa::Hoist");
          hoist = hoistCommonCodeFromSuccessors(cfg); }
        checked(hoist, "SimplifyCfgSsa::Hoist");
        { CFG_PASS_TIME("SimplifyCfgSsa::Merge");
          merge = mergeBlockIntoPredecessorSSA(cfg); }
        checked(merge, "SimplifyCfgSsa::Merge");
        { CFG_PASS_TIME("SimplifyCfgSsa::Unreachable");
          unreach = removeUnreachableSSA(cfg); }
        checked(unreach, "SimplifyCfgSsa::Unreachable");
        bool changed = phi1 || fold || kphi || uzero || dom || hoist || merge || unreach;
        if (DBG && changed)
            CFG_DEBUG_PRINT("CfgSimplifySSA",
                            "%s: round %d: phi1=%d fold=%d kphi=%d uzero=%d dom=%d hoist=%d merge=%d "
                            "unreach=%d\n",
                            fnName, round, (int)phi1, (int)fold, (int)kphi, (int)uzero, (int)dom,
                            (int)hoist, (int)merge, (int)unreach);
        if (!changed) break;
        any = true;
    }
    if (DBG && any)
        CFG_DEBUG_PRINT("CfgSimplifySSA", "%s: converged after %d round(s), %zu blocks\n",
                        fnName, round, cfg.blocks.size());
    if (any) am.invalidate();
    return any;
}

bool foldTrivialPhisSSA(CFG& cfg) { return foldTrivialPhis(cfg); }

// One sweep. A fold can expose the next: `!(a > b)` is `seta v ; cmp v, 0 ; sete w ; cmp
// w, 0 ; je`, whose `w` folds first and leaves `seta v ; cmp v, 0 ; jne` for another sweep.
static bool foldSetccBranchOnce(CFG& cfg) {
    const Function* fn = cfg.function;
    // Every use of each value, once: the bool may be folded away only when the
    // re-test is its sole reader.
    std::unordered_map<VReg, int> uses;
    VRegList scratch;
    for (auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        for (const Instruction& in : bp->irBlock->instructions) {
            scratch.clear();
            InstrAccess::getUses(in, scratch);
            for (VReg u : scratch) if (u != NO_REG) ++uses[u];
        }
    }
    auto nextReal = [](const std::vector<Instruction>& ins, size_t from) {
        size_t k = from;
        while (k < ins.size() && ins[k].op == OpRegistry::NOP) ++k;
        return k;
    };
    // Where each SETcc result is defined, and the copies and extensions a bool takes on its way
    // to a test (a struct's bool field promoted by SRA reaches it as `movzx` of a byte scalar).
    // Each preserves a 0 / 1 value, so testing any of them is testing the SETcc.
    // Virtual registers only: a physical one is defined more than once (an `#asm` result
    // arrives in RAX and the return leaves in it), so a map keyed by its definition names
    // whichever def came last, not the value a given read sees.
    struct Site { CFGBlock* block; size_t idx; };
    std::unordered_map<VReg, Site> setccDef;
    std::unordered_map<VReg, VReg> boolCarrier;   // a copy / extension -> what it carries
    for (auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        const auto& ins = bp->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (jccForSetccOp(ins[i].op) != OpRegistry::NOP && x64::isVirtualReg(ins[i].rd))
                setccDef[ins[i].rd] = Site{bp.get(), i};
            if ((ins[i].op == Op::MOV_RR || ins[i].op == Op::COPY || ins[i].op == Op::MOVX_RR) &&
                x64::isVirtualReg(ins[i].rd) && x64::isVirtualReg(ins[i].rs1) && !ins[i].isRdFP())
                boolCarrier[ins[i].rd] = ins[i].rs1;
        }
    }
    const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
    bool changed = false;
    // Driven from the RE-TEST, because the bool and its test are often in different
    // blocks: an inlined `return (x & m) == 0` ends its block with the SETcc and a
    // jmp, and the caller's `if` tests it in the next. Flags must not be carried
    // across that edge -- spill, remat and phi-copy code lands on edges -- so the
    // COMPARE is re-emitted at the branch, which is what LLVM's CodeGenPrepare
    // (`sinkCmpExpression`) does for the same reason.
    for (auto& up : cfg.blocks) {
        if (!up->reachable || !up->irBlock) continue;
        auto& uIns = up->irBlock->instructions;
        for (size_t j = 0; j < uIns.size(); ++j) {
            const Instruction& t = uIns[j];
            VReg v = NO_REG;
            if (t.op == Op::CMP_RI && t.imm == 0) v = t.rs1;
            else if (t.op == Op::TEST_RR && t.rs1 == t.rs2) v = t.rs1;
            if (v == NO_REG) continue;
            // Through the carriers to the SETcc; a re-test of a carrier is a re-test of it.
            bool carried = false;
            for (int hop = 0; hop < 8 && !setccDef.count(v); ++hop) {
                auto c = boolCarrier.find(v);
                if (c == boolCarrier.end()) break;
                v = c->second;
                carried = true;
            }
            auto sd = setccDef.find(v);
            if (sd == setccDef.end()) continue;
            CFGBlock* ab = sd->second.block;
            const size_t i = sd->second.idx;
            auto& aIns = ab->irBlock->instructions;
            const Op jcc = jccForSetccOp(aIns[i].op);
            if (jcc == OpRegistry::NOP) continue;          // already folded this round
            // Why a SETcc was left alone. Silence here reads exactly like a pass that
            // never ran.
            auto decline = [&](const char* why, const Instruction* at) {
                CFG_DEBUG_PRINT("FoldSetccBranch", "%s: %s keeps v%d -- %s%s%s\n", fnName,
                                blockId(ab).c_str(), static_cast<int>(v.num()), why,
                                at ? ": " : "", at ? renderInstr(*at).c_str() : "");
            };
            // The bool's sole reader: the SETcc goes with the fold. Read elsewhere too -- a bool
            // several selects test, or one reached through a carrier -- each test is still
            // re-issued on the compare (its operands dominate every test of it) and the SETcc
            // stays for its other readers.
            const bool sole = !carried && uses[v] == 1;
            const size_t k = nextReal(uIns, j + 1);
            if (k >= uIns.size()) { decline("re-test ends its block", nullptr); continue; }
            // `v != 0` is the SETcc's own condition; `v == 0` its inverse.
            Op taken;
            if (uIns[k].op == Op::X86_JNE)     taken = jcc;
            else if (uIns[k].op == Op::X86_JE) taken = invertJccOp(jcc);
            else { decline("re-test not followed by je/jne", &uIns[k]); continue; }
            if (taken == OpRegistry::NOP) continue;
            // The compare the SETcc read: the instruction right before it.
            size_t ci = i;
            while (ci > 0 && aIns[ci - 1].op == OpRegistry::NOP) --ci;
            if (ci == 0) { decline("no compare before it", nullptr); continue; }
            const Instruction cmp = aIns[ci - 1];
            // An FP `ucomis` too: `seta v ; cmp v, 0 ; jne` is `ja`, the same flags read.
            if (!InstrAccess::isCompareOnly(cmp.op) && !isBranchCompare(cmp.op)) {
                decline("not fed by a compare", &cmp);
                continue;
            }
            // A memory compare re-read later could see a store in between.
            if (accessesMemory(cmp.op)) { decline("compare reads memory", &cmp); continue; }
            CFG_DEBUG_PRINT("FoldSetccBranch", "%s: %s branches on %s, not on v%d\n", fnName,
                            blockId(up.get()).c_str(), renderInstr(cmp).c_str(),
                            static_cast<int>(v.num()));
            uIns[j] = cmp;
            uIns[k].op = taken;
            changed = true;
            if (!sole) continue;
            aIns[i] = Instr::nop();
            // The original compare is dead unless something after the SETcc in its
            // block still reads those flags.
            bool read = false;
            for (size_t q = i + 1; q < aIns.size(); ++q) {
                if (aIns[q].op == OpRegistry::NOP) continue;
                if (InstrAccess::readsFlag(aIns[q], *fn, rflag::ALL)) { read = true; break; }
                if (InstrAccess::writesFlag(aIns[q], *fn, rflag::ALL)) break;
            }
            if (!read) aIns[ci - 1] = Instr::nop();
        }
    }
    return changed;
}

bool foldSetccBranch(CFG& cfg) {
    static const bool on = kFoldSetccBranch.asBool();
    if (!on || !cfg.function) return false;
    bool any = false;
    while (foldSetccBranchOnce(cfg)) any = true;
    return any;
}
