#include <transphorm/cfg/cfg.h>

#include <platphorm/flat_map.h>
#include <platphorm/small_vector.h>

#include <transphorm/callable_registry.h>   // CallableInfo::noReturn -- read off instr.callTarget
#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>            // kNoReturnEdges

#include <transphorm/cfg/cfg_access.h>

#include <algorithm>
#include <stdexcept>
#include <string>


// ============================================================================
// CFG::findBlock
// ============================================================================

CFGBlock* CFG::findBlock(const Strng& label) {
    for (auto& block : blocks) {
        if (block->irBlock->label == ISYM(label.c_str())) {
            return block.get();
        }
    }
    return nullptr;
}

// ============================================================================
// CFG Construction Implementation
// ============================================================================

std::unique_ptr<CFG> CFG::build(Function& func) {
    auto cfg = std::make_unique<CFG>();
    cfg->function = &func;

    CFG_DEBUG_FUNC("CFG", func.name.c_str());

    // Create CFGBlocks for each IR BasicBlock
    FlatMap<BasicBlock*, CFGBlock*> blockMap;
    for (size_t i = 0; i < func.blocks.size(); ++i) {
        auto cfgBlock = std::make_unique<CFGBlock>(func.blocks[i].get(), i);
        blockMap[func.blocks[i].get()] = cfgBlock.get();
        cfg->blocks.push_back(std::move(cfgBlock));
    }

    // Set entry block
    if (func.entryBlock) {
        cfg->entry = blockMap[func.entryBlock];
    } else if (!cfg->blocks.empty()) {
        cfg->entry = cfg->blocks[0].get();
    }

    // A CALL THAT CANNOT RETURN ENDS ITS BLOCK. Control never reaches what follows it, so the
    // instructions after it are dead and the block has no successors.
    //
    // The cost of a missing divergence notion is the EDGE, not the dead instructions. A
    // guard-then-panic block inside a loop that keeps a fall-through edge back into the loop
    // makes a call that "may return" clobber memory every iteration: `at`'s hot loop reloads
    // `arr.ptr` after the never-taken bounds-failure call, and the invariant pointer load
    // cannot be hoisted.
    //
    // Here rather than in a pass: `callTarget` is on the instruction, so no registry plumbing
    // is needed, and every later pass should see an honest CFG rather than one pass's cleanup.
    // Truncating the IR as well as dropping the edge keeps the two consistent -- a block whose
    // CFG says "no successors" must not still end in a jmp.
    {
        static const bool noReturnEdges = kNoReturnEdges.asBool();
        if (noReturnEdges) {
            for (auto& cfgBlock : cfg->blocks) {
                BasicBlock* irBlock = cfgBlock->irBlock;
                for (size_t i = 0; i < irBlock->instructions.size(); ++i) {
                    const Instruction& in = irBlock->instructions[i];
                    if (in.op != OpRegistry::CALL) continue;
                    if (!in.callTarget() || !in.callTarget()->noReturn) continue;
                    irBlock->instructions.resize(i + 1);
                    irBlock->successors.clear();
                    // TERMINATE THE BLOCK. Truncating at the call leaves it ending on a
                    // CALL, and BlockLayout BAILS ON THE WHOLE FUNCTION at the first
                    // terminator-less block -- the loop chain is lost and the fall-through
                    // layout collapses (ssa_pipeline's unreachable-block cleanup carries the
                    // same note).
                    //
                    // RETURN, not a self-JMP: a self-JMP is a self-loop that LoopAnalysis
                    // reads as a nested loop. RETURN adds no successor edge, so the block
                    // keeps the "cannot return" shape this transform exists to express.
                    //
                    // WITH ITS FRAME TEARDOWN, though it is never executed. Nothing JUMPS
                    // here -- but the address IS the return address of the call above, and on
                    // Windows the unwinder performs EPILOGUE DETECTION at the RIP it is
                    // handed. A lone `ret` in a framed function reads as a complete epilogue,
                    // so RtlVirtualUnwind would emulate it instead of applying the function's
                    // unwind codes: RSP += 8, and the exception search continues from
                    // whatever sits in that slot. No handler is then found and a panic ends
                    // in std::terminate (exit 127) rather than propagating.
                    //
                    // The canonical teardown makes the detection CORRECT rather than defeating
                    // it: the unwinder emulates a real epilogue and lands on the real return
                    // address. It is also what every other return in the function emits, so
                    // `autoSelectFrameless` rewrites it to the frameless `ADD RSP,N_f` form and
                    // RegAlloc inserts callee-saved pops before it, exactly as elsewhere.
                    irBlock->instructions.push_back(Instr::mov_rr(physGpr(x64::RSP), physGpr(x64::RBP)));
                    irBlock->instructions.push_back(Instr::pop_r(physGpr(x64::RBP)));
                    irBlock->instructions.push_back(Instr::ret());
                    break;
                }
            }
        }
    }

    // Edges from the jumps themselves, as every later rebuild reads them -- not from the
    // successor lists IRGen keeps by hand, which can miss one (a `while (a && b)`'s
    // `and.rhs -> while.body` edge), leaving analyses run before any rebuild (liveness,
    // SSA construction) a missing edge.
    cfg->rebuildEdges();

    CFG_DEBUG_PRINT("CFG", "Built CFG with %zu blocks\n", cfg->blocks.size());

    return cfg;
}

CfgOfMap buildCfgOf(const CFG& cfg) {
    CfgOfMap m;
    m.reserve(cfg.blocks.size());
    for (auto& cb : cfg.blocks) if (cb->irBlock) m[cb->irBlock] = cb.get();
    return m;
}

CFGBlock* cfgNode(const BasicBlock* b, const CfgOfMap& cfgOf) {
    auto it = cfgOf.find(b);
    return it == cfgOf.end() ? nullptr : it->second;
}

CFGBlock* CFGBlock::requireSuccessor(const CFG& cfg, const BasicBlock* target) const {
    if (CFGBlock* s = successorFor(target)) return s;
    std::string succs;
    for (const CFGBlock* s : successors) succs += " " + blockId(s);
    throw std::logic_error("requireSuccessor: " + blockId(this) + " jumps to " +
                           (target ? blockId(cfg, target) : std::string("<null>")) +
                           ", not one of its successors {" + succs + " } -- the edges are stale");
}

// ============================================================================
// CFG::rebuildEdges
// ============================================================================

// Edges are read off jump instructions. Must include the peephole-fused JCC
// variants -- otherwise an imported, peephole-optimized function loses its
// conditional-branch successors here, which then breaks the pipeline's
// edge-aware passes (Liveness, Loops, Reachability) and surfaces as
// miscompiled JIT code at the next opt level the user runs at. Function::clone
// reads them the same way.
//
// An unconditional jump (or return) terminates the block: anything after it is
// unreachable. IRGen routinely leaves a dead `X86_JMP -> if.end` after a
// `continue`/`break`'s `X86_JMP -> loop.header` (the implicit fall-out jump of
// an `if` body whose last statement is continue/break). Such dead instructions
// must be erased, not merely skipped: counting the dead jump's target as a
// successor manufactures a phantom edge (which gives SSA construction a bogus
// predecessor and plants a phi with an undefined incoming value), and a dead
// `MOV`/copy left after the live terminator would never execute, so any pass
// that inserts code "before the terminator" (e.g. phi destruction) would land
// it in dead code.
static void dropAfterTerminator(BasicBlock& bb) {
    auto& insns = bb.instructions;
    for (size_t i = 0; i < insns.size(); ++i) {
        if (endsBlockUnconditionally(insns[i].op)) {
            insns.erase(insns.begin() + (i + 1), insns.end());
            return;
        }
    }
}

// The distinct blocks `bb` jumps to, in instruction order (for a deterministic
// successor order; an unordered_set iterates in hash-dependent order), up to its
// first block-ending instruction. One or two, but for a switch.
static SmallVector<BasicBlock*, 4> jumpTargets(const BasicBlock& bb) {
    SmallVector<BasicBlock*, 4> targets;
    auto add = [&](BasicBlock* t) {
        if (t && std::find(targets.begin(), targets.end(), t) == targets.end()) targets.push_back(t);
    };
    for (const Instruction& instr : bb.instructions) {
        if (instr.op == OpRegistry::SWITCH_BR) {
            // Multi-target dispatch : default + each case in source order.
            add(instr.targetBlock());
            for (const auto& c : instr.switchCases()) add(c.target);
        } else if (isJumpOp(instr.op)) {
            add(instr.targetBlock());
        }
        if (endsBlockUnconditionally(instr.op)) break;
    }
    return targets;
}

// PHORM_VERIFY for rebuildEdgesOf: every edge list is exactly what rebuildEdges would
// build, computed without mutating anything (a verify run must not normalize code a
// plain run leaves alone).
static void checkEdgesMatchJumps(const CFG& cfg) {
    FlatMap<const BasicBlock*, CFGBlock*> blockMap;
    blockMap.reserve(cfg.blocks.size());
    for (auto& b : cfg.blocks) blockMap[b->irBlock] = b.get();
    std::vector<std::vector<CFGBlock*>> preds(cfg.numBlocks());   // by block id
    for (auto& b : cfg.blocks) {
        const auto& insns = b->irBlock->instructions;
        for (size_t i = 0; i + 1 < insns.size(); ++i)
            if (endsBlockUnconditionally(insns[i].op))
                throw std::logic_error("rebuildEdgesOf: " + blockId(b.get()) +
                                       " holds code after its terminator, which a full rebuild would erase");
        std::vector<CFGBlock*> succs;
        for (BasicBlock* t : jumpTargets(*b->irBlock)) {
            auto it = blockMap.find(t);
            if (it == blockMap.end()) continue;
            succs.push_back(it->second);
            preds[it->second->id].push_back(b.get());
        }
        if (succs != b->successors)
            throw std::logic_error("rebuildEdgesOf: the successors of " + blockId(b.get()) +
                                   " differ from its jumps'");
    }
    for (auto& b : cfg.blocks) {
        const std::vector<CFGBlock*>& want = preds[b->id];
        if (want != b->predecessors)
            throw std::logic_error("rebuildEdgesOf: the predecessors of " + blockId(b.get()) +
                                   " differ from a full rebuild's");
        if (b->irBlock->successors.size() != b->successors.size() ||
            b->irBlock->predecessors.size() != b->predecessors.size())
            throw std::logic_error("rebuildEdgesOf: the IR edge lists of " + blockId(b.get()) +
                                   " are out of step with the CFG's");
        for (size_t i = 0; i < b->successors.size(); ++i)
            if (b->irBlock->successors[i] != b->successors[i]->irBlock)
                throw std::logic_error("rebuildEdgesOf: IR successor order of " + blockId(b.get()));
        for (size_t i = 0; i < b->predecessors.size(); ++i)
            if (b->irBlock->predecessors[i] != b->predecessors[i]->irBlock)
                throw std::logic_error("rebuildEdgesOf: IR predecessor order of " + blockId(b.get()));
    }
}

void CFG::rebuildEdgesOf(const std::vector<CFGBlock*>& changed, const std::vector<CFGBlock*>& newTargets) {
    std::vector<CFGBlock*> todo;
    for (CFGBlock* c : changed)
        if (std::find(todo.begin(), todo.end(), c) == todo.end()) todo.push_back(c);
    // Out of every old successor's predecessor lists first, so a changed block that is
    // also another's target is relinked from a clean state.
    for (CFGBlock* c : todo)
        for (CFGBlock* s : c->successors) {
            auto& ps = s->predecessors;
            auto& ips = s->irBlock->predecessors;
            const auto at = std::find(ps.begin(), ps.end(), c);
            if (at == ps.end())
                throw std::logic_error("rebuildEdgesOf: " + blockId(c) + " is not a predecessor of its successor " +
                                       blockId(s));
            ips.erase(ips.begin() + (at - ps.begin()));
            ps.erase(at);
        }
    for (CFGBlock* c : todo) {
        std::vector<CFGBlock*> candidates = c->successors;
        candidates.insert(candidates.end(), newTargets.begin(), newTargets.end());
        c->successors.clear();
        c->irBlock->successors.clear();
        dropAfterTerminator(*c->irBlock);
        for (BasicBlock* t : jumpTargets(*c->irBlock)) {
            CFGBlock* s = nullptr;
            for (CFGBlock* k : candidates) if (k->irBlock == t) { s = k; break; }
            if (!s)
                throw std::logic_error("rebuildEdgesOf: " + blockId(c) + " jumps to '" +
                                       std::string(t->label.c_str()) +
                                       "', neither an old successor nor a named new target");
            c->successors.push_back(s);
            c->irBlock->successors.push_back(t);
            // A block's predecessors are in block order, as rebuildEdges lists them.
            auto& ps = s->predecessors;
            const auto pos = std::find_if(ps.begin(), ps.end(), [&](const CFGBlock* p) { return p->id > c->id; });
            const auto idx = pos - ps.begin();
            ps.insert(pos, c);
            s->irBlock->predecessors.insert(s->irBlock->predecessors.begin() + idx, c->irBlock);
        }
    }
    static const bool verify = kVerify.asBool();
    if (verify) { CFG_PASS_TIME("Verify::EdgesMatchJumps"); checkEdgesMatchJumps(*this); }
}

void CFG::rebuildEdges() {
    // Build map from BasicBlock* to CFGBlock*
    FlatMap<BasicBlock*, CFGBlock*> blockMap;
    for (auto& cfgBlock : blocks) {
        blockMap[cfgBlock->irBlock] = cfgBlock.get();
    }

    // Clear all existing edges
    for (auto& cfgBlock : blocks) {
        cfgBlock->successors.clear();
        cfgBlock->predecessors.clear();
        cfgBlock->irBlock->successors.clear();
        cfgBlock->irBlock->predecessors.clear();
    }

    for (auto& cfgBlock : blocks) {
        dropAfterTerminator(*cfgBlock->irBlock);
        for (BasicBlock* target : jumpTargets(*cfgBlock->irBlock)) {
            auto it = blockMap.find(target);
            if (it != blockMap.end()) {
                cfgBlock->successors.push_back(it->second);
                it->second->predecessors.push_back(cfgBlock.get());
                cfgBlock->irBlock->successors.push_back(target);
                target->predecessors.push_back(cfgBlock->irBlock);
            }
        }
    }

    CFG_DEBUG_PRINT("CFG", "Rebuilt edges for %zu blocks\n", blocks.size());
    // Block LABELS are not unique -- PhiDestruct mints one `phi.split` per
    // critical edge -- so a label-only edge list prints `phi.split phi.split`
    // and cannot distinguish "two different successors" (correct) from "the
    // same block twice" (a loop with no exit edge). `blockId` appends each
    // block's unique id, so the successor set is unambiguous.
    // ONE print per block, not one per successor plus a bare newline: each
    // CFG_DEBUG_PRINT prepends "[CFG] ", so building an edge line piecewise
    // stamps the prefix mid-line, and a print from another thread could land
    // between a block and its successors and split the line (the hazard
    // cfg_debug_print_bitvec also builds a whole line to avoid).
    //
    // Guarded by the flag itself, not left to CFG_DEBUG_PRINT: the macro skips only the
    // fprintf, so every rebuild would build and discard one string per block.
    if (!cfgDebugActive()) return;
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto& cfgBlock = blocks[i];
        std::string line = "  " + blockId(cfgBlock.get()) + " ->";
        for (auto* s : cfgBlock->successors) {
            line += " " + blockId(s);
        }
        CFG_DEBUG_PRINT("CFG", "%s\n", line.c_str());
    }
}

// ============================================================================
// Traversal Order Implementations
// ============================================================================

std::vector<CFGBlock*> CFG::reversePostOrder() const {
    std::vector<CFGBlock*> result = postOrder();
    std::reverse(result.begin(), result.end());
    return result;
}

std::vector<CFGBlock*> CFG::backwardSweepOrder() const {
    std::vector<CFGBlock*> result = postOrder();
    std::vector<char> in(blocks.size(), 0);
    for (CFGBlock* b : result) in[b->id] = 1;
    for (size_t p = blocks.size(); p-- > 0;)
        if (blocks[p]->reachable && !in[blocks[p]->id]) result.push_back(blocks[p].get());
    return result;
}

// Depth-first, successors in order, each block after all of its successors. An explicit
// stack, not recursion: one frame per block of depth overflowed the thread's stack on a
// function of ~11,000 blocks (a generated chain of 1,000 statements).
std::vector<CFGBlock*> CFG::postOrder() const {
    std::vector<CFGBlock*> result;
    if (!entry) return result;
    std::vector<bool> visited(blocks.size(), false);
    struct Frame { CFGBlock* block; size_t next; };
    std::vector<Frame> stack;
    result.reserve(blocks.size());
    stack.reserve(blocks.size());
    visited[entry->id] = true;
    stack.push_back({entry, 0});
    while (!stack.empty()) {
        Frame& top = stack.back();
        if (top.next < top.block->successors.size()) {
            CFGBlock* succ = top.block->successors[top.next++];
            if (succ && !visited[succ->id]) {
                visited[succ->id] = true;
                stack.push_back({succ, 0});
            }
            continue;
        }
        result.push_back(top.block);
        stack.pop_back();
    }
    return result;
}

// ============================================================================
// Debug Dump Implementation
// ============================================================================

void CFG::dump() const {
    printf("=== CFG for %s ===\n", function->name.c_str());
    printf("Blocks: %zu\n", blocks.size());

    for (const auto& block : blocks) {
        printf("\nBlock %s:\n", blockId(block.get()).c_str());

        // Predecessors
        printf("  preds: ");
        for (const CFGBlock* pred : block->predecessors) {
            printf("%s ", pred->label().c_str());
        }
        printf("\n");

        // Instructions
        printf("  instrs: %zu\n", block->irBlock->instructions.size());
        for (const auto& instr : block->irBlock->instructions) {
            printf("    %s rd=%d rs1=%d rs2=%d\n",
                   opToString(instr.op),
                   static_cast<int>(instr.rd.num()), static_cast<int>(instr.rs1.num()),
                   static_cast<int>(instr.rs2.num()));
        }

        // Successors
        printf("  succs: ");
        for (const CFGBlock* succ : block->successors) {
            printf("%s ", succ->label().c_str());
        }
        printf("\n");
    }
}

// ============================================================================
// CFG::numVars
// ============================================================================

size_t CFG::numVars() const {
    return computeMaxVReg(*this);
}

