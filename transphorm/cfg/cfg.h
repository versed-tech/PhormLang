#pragma once

// ============================================================================
// CFG for IRGen - Register-Based Control Flow Graph
// ============================================================================
//
// This is the CFG infrastructure for IRGen's register-based IR:
//
// 1. Designed for register-based IR (rd/rs1/rs2 encoding)
// 2. No SSA value-based liveness tracking (RegAlloc builds own intervals)
// 3. Simplified structure - only what's needed for register allocation pipeline
//
// Pipeline: IRGen -> CC Lowering -> RegAlloc -> Copy Elim -> x86Lowering

#include <inphorm/color_set.h>         // colorsOf / addColorsGrowing

#include <platphorm/codegen_flags.h>   // CodegenFlags (per-compile opt-aware codegen policy)

#include <transphorm/basic_block.h>
#include <transphorm/Strng.h>          // findBlock's label

#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/compact_vreg_set.h>

#include <vector>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <functional>


// The VReg-keyed container typedefs (VRegSet, VRegList, VRegToInt, ...) are
// ir_instruction.h's: they are shapes of the VReg itself, used below the CFG too.

// ============================================================================
// Dense-VReg-keyed accessors (free helpers : zero state, header-only)
// ============================================================================
//
// The dense vectors above use a sentinel-per-type ("unset" value) :
//   VRegToInt      -> -1
//   VRegToU32      ->  0
//   VRegToVRegList -> empty list
//
// Call sites do `if (vi < m.size() && m[vi] >= 0)` patterns repeatedly. These
// inline helpers fold the bounds check + sentinel test into one expression so
// the lookup reads as `vrInt::get(m, v)` instead of three lines of vector
// arithmetic. The set-with-grow variant resizes on demand for accumulator
// patterns whose universe size isn't known at construction.

namespace vrInt {
    inline int get(const VRegToInt& m, VReg v) {
        size_t vi = v.num();
        return vi < m.size() ? m[vi] : -1;
    }
    inline bool isSet(const VRegToInt& m, VReg v) {
        return get(m, v) >= 0;
    }
    inline void setGrowing(VRegToInt& m, VReg v, int val) {
        size_t vi = v.num();
        if (vi >= m.size()) m.resize(vi + 1, -1);
        m[vi] = val;
    }
}

namespace vrU32 {
    inline uint32_t get(const VRegToU32& m, VReg v) {
        size_t vi = v.num();
        return vi < m.size() ? m[vi] : 0u;
    }
    inline void setGrowing(VRegToU32& m, VReg v, uint32_t val) {
        size_t vi = v.num();
        if (vi >= m.size()) m.resize(vi + 1, 0u);
        m[vi] = val;
    }
    inline void orGrowing(VRegToU32& m, VReg v, uint32_t mask) {
        size_t vi = v.num();
        if (vi >= m.size()) m.resize(vi + 1, 0u);
        m[vi] |= mask;
    }
    inline void incGrowing(VRegToU32& m, VReg v) {
        size_t vi = v.num();
        if (vi >= m.size()) m.resize(vi + 1, 0u);
        ++m[vi];
    }
}

// A value's colours in a per-value colour table; empty past its end.
inline ColorSet colorsOf(const VRegToColors& m, VReg v) {
    const size_t vi = v.num();
    return vi < m.size() ? m[vi] : ColorSet{};
}
// Adds `colors` to value `v`'s, growing the table to reach it.
inline void addColorsGrowing(VRegToColors& m, VReg v, ColorSet colors) {
    const size_t vi = v.num();
    if (vi >= m.size()) m.resize(vi + 1);
    m[vi] |= colors;
}

namespace vrList {
    inline const std::vector<VReg>* get(const VRegToVRegList& m, VReg v) {
        size_t vi = v.num();
        return vi < m.size() ? &m[vi] : nullptr;
    }
    inline void pushGrowing(VRegToVRegList& m, VReg v, VReg val) {
        size_t vi = v.num();
        if (vi >= m.size()) m.resize(vi + 1);
        m[vi].push_back(val);
    }
}


// Forward declarations
struct Function;          // ir_core.h -- the CFG only points at its source function
struct CompileContext;    // compile_context.h -- likewise its compile context
struct CFGBlock;
struct CFG;
struct LoopInfo;

// ============================================================================
// LoopInfo - Natural loop information
// ============================================================================

struct LoopInfo {
    CFGBlock* header = nullptr;                    // Loop header block
    std::vector<CFGBlock*> blocks;                 // All blocks in the loop (including header)
    std::vector<CFGBlock*> exitBlocks;             // Blocks outside loop that are successors of loop blocks
    std::vector<CFGBlock*> backEdgeSources;        // Sources of back edges to header
    LoopInfo* parent = nullptr;                    // Enclosing loop (nullptr if top-level)
    std::vector<LoopInfo*> children;               // Nested loops
    // `blocks` as a set, by block id, kept by addBlock -- LoopAnalysis is the only writer.
    // A search of `blocks` per question would make every loop pass's membership tests O(loop).
    std::vector<bool> memberById;

    // Defined after CFGBlock.
    bool contains(const CFGBlock* block) const;
    void addBlock(CFGBlock* block);

    size_t depth() const {
        size_t d = 1;
        LoopInfo* p = parent;
        while (p) { ++d; p = p->parent; }
        return d;
    }
};

// ============================================================================
// CFGBlock - Wraps IR BasicBlock with analysis data
// ============================================================================

struct CFGBlock {
    BasicBlock* irBlock;      // Link to IR basic block
    size_t id;                // Unique block ID (for indexing into arrays)

    // Control flow edges
    std::vector<CFGBlock*> successors;
    std::vector<CFGBlock*> predecessors;

    // === Analysis Results ===

    // Reachability (set by ReachabilityAnalysis).
    // READ-ONLY for transforms : this is a CACHED ANALYSIS RESULT
    // (refreshed by `ReachabilityAnalysis` after every CFG invalidate),
    // not a writable "mark block as deleted" bit. The IR's branch
    // targets are the ground truth for what blocks are alive ; to
    // "delete" a block, clear its instructions (after which it has no
    // out-edges, the next rebuildEdges drops its in-edges from peers,
    // and ReachabilityAnalysis flips this flag on its next run).
    // Writing here directly is meaningless -- any value is overwritten
    // on the next analysis pass.
    bool reachable = false;

    // Dominance (set by DominanceAnalysis)
    //
    // DOM-TREE INTERVAL NUMBERING, not a dominator SET: `a` dominates `b` iff a's
    // interval contains b's (`a.domPre <= b.domPre && b.domPost <= a.domPost`). Two
    // ints per block answer in O(1). A per-block n-bit dominator set is O(V^2) to resize,
    // clear and copy down the tree -- on a 6,001-block function that was 44% of the
    // analysis and its only superlinear part.
    //
    // TWO SENTINEL STATES. The containment test must give the right answer in BOTH
    // directions -- as the dominator and as the dominated -- and the obvious spelling
    // gets one of them backwards: (0, UINT32_MAX) is the WIDEST interval, so it would
    // make an unreachable block dominate everything.
    //   * NOT IN THE DOM TREE (unreachable): (0, 0). As the dominator it fails, since no
    //     real block has domPost <= 0; as the dominated it fails too, since no real
    //     block has domPre <= 0 (numbering is 1-based): dominates nothing, dominated by
    //     nothing.
    //   * REACHABLE BUT WITHOUT AN IDOM -- an `if.end` after both arms return, which is
    //     unreachable in practice yet still carries a dead-fallthrough cleanup DROP that
    //     drop elaboration relies on: (UINT32_MAX, 0). Every interval contains it, so it
    //     is vacuously dominated by everything; and it dominates nothing, since no real
    //     block has domPre >= UINT32_MAX.
    // An unreachable block "dominates itself" (0 <= 0 both ways). Nothing queries a block
    // against itself for an unreachable block, and the reachable sentinel keeps
    // self-dominance.
    uint32_t domPre = 0;                     // dom-tree DFS entry number (1-based)
    uint32_t domPost = 0;                    // dom-tree DFS exit number
    CFGBlock* idom = nullptr;                // Immediate dominator
    std::vector<CFGBlock*> domChildren;      // Blocks immediately dominated by this block
    // Dominance frontier: block ids, ascending. A list, not a bit vector per block, which
    // would make every dominance computation blocks x blocks.
    std::vector<size_t> dominanceFrontier;

    // Post-dominance (set by PostDominanceAnalysis): the dual of dominance on the
    // reversed CFG rooted at a virtual exit. A post-dominates B iff every path
    // from B to a function exit (a return / no-successor block) passes through A.
    // Post-dom tree INTERVAL numbering, the dual of domPre/domPost above and with the
    // same sentinels; `postDominates` is interval containment. Rooted at the virtual
    // exit, which is not a block, so sibling roots get disjoint intervals.
    uint32_t postDomPre = 0;                 // post-dom tree DFS entry number (1-based)
    uint32_t postDomPost = 0;                // post-dom tree DFS exit number
    CFGBlock* postIdom = nullptr;            // Immediate post-dominator (null at exits/virtual root)

    // Liveness (set by LivenessAnalysis)
    CompactVRegSet liveIn;
    CompactVRegSet liveOut;

    // Available Expressions (set by AvailableExprsAnalysis)
    BitVector availIn;
    BitVector availOut;

    // Loop (set by LoopAnalysis)
    bool isLoopHeader = false;
    LoopInfo* loop = nullptr;       // Innermost containing loop

    // Branch probabilities (set by BranchProbabilityAnalysis): one entry per
    // out-edge, PARALLEL to `successors`, summing to 1.0. Ball-Larus static
    // heuristics (no profile). Empty until the analysis runs.
    std::vector<double> succProb;

    // Block frequency (set by BlockFrequencyAnalysis): relative execution
    // frequency with the function entry normalized to BlockFrequencyAnalysis::
    // kEntryFreq. A block inside a hot loop is greater; a cold error/exit arm is
    // smaller. 0 until the analysis runs.
    //
    // FIXED POINT, not double, and that is load-bearing. Layout decides by
    // comparing frequencies and frequency*probability products, and with
    // doubles two quantities that are EQUAL in intent can differ in the last
    // bits depending on how each was computed (a loop-rotation test comparing
    // 0.900000 against 0.899999 flips). Rounding to a fixed grid collapses those
    // differences to equality so `>=` means what it says. Same reason LLVM's
    // BlockFrequency is an integer (see MachineBlockPlacement's bare
    // `FallThrough2Top >= ExitFreq`, which is safe precisely because the type is
    // exact).
    uint64_t frequency = 0;

    // Constructor
    CFGBlock(BasicBlock* ir, size_t blockId)
        : irBlock(ir), id(blockId) {}

    // Get label (from IR block)
    ISymbol label() const { return irBlock->label; }

    // Check if this is an entry block (no predecessors)
    bool isEntry() const { return predecessors.empty(); }

    // Check if this is an exit block (no successors or ends with RETURN)
    bool isExit() const { return successors.empty(); }

    // The successor whose IR block is `target`, or nullptr. A terminator names
    // its destination as a BasicBlock* while every analysis works in CFGBlock*,
    // so "which successor does this jump go to" is asked constantly. Linear over
    // `successors`, which holds 1
    // or 2 entries for every block that is not a SWITCH_BR.
    CFGBlock* successorFor(const BasicBlock* target) const {
        for (CFGBlock* s : successors) if (s->irBlock == target) return s;
        return nullptr;
    }
    // successorFor where the jump's target MUST be a successor: throws, naming both blocks,
    // when it is not -- the edges disagree with the jumps.
    CFGBlock* requireSuccessor(const CFG& cfg, const BasicBlock* target) const;

    // Get terminator instruction (last instruction)
    const Instruction* terminator() const {
        if (irBlock->instructions.empty()) return nullptr;
        return &irBlock->instructions.back();
    }

    // Get mutable terminator
    Instruction* terminator() {
        if (irBlock->instructions.empty()) return nullptr;
        return &irBlock->instructions.back();
    }
};

inline bool LoopInfo::contains(const CFGBlock* block) const {
    return block && block->id < memberById.size() && memberById[block->id];
}

inline void LoopInfo::addBlock(CFGBlock* block) {
    blocks.push_back(block);
    if (block->id >= memberById.size()) memberById.resize(block->id + 1);
    memberById[block->id] = true;
}

// THE way to name a block in a trace: `while.body#4`.
//
// A LABEL ALONE IS AMBIGUOUS -- a nest emits several blocks all called
// `while.body`, so `{0,+,1}<while.body>` cannot say WHICH loop it belongs to and
// a sum of recurrences from three different loops renders as three identical
// terms (an enclosing-loop recurrence, invariant in the inner loop, reads as a
// same-loop one). `id` is unique; the label is for humans. Every trace that names
// a block should go through here.
//
// Null-safe: trace paths run on half-built and already-emptied structures.
inline std::string blockId(const CFGBlock* b) {
    if (!b) return "<null>";
    std::string s = b->irBlock ? b->irBlock->label.c_str() : "?";
    s += "#";
    s += std::to_string(b->id);
    return s;
}

// ============================================================================
// CFG - Control Flow Graph for a Function
// ============================================================================

// Incremental-liveness change-detection stash.
// Holds the previous build's per-block gen (useBeforeDef) / kill (defs) sets on
// the CFG (per-function => per-thread; survives the SsaLivenessResult drop on
// invalidate) so a rebuild can diff them to find which vregs' liveness changed.
// Target-agnostic -- gen/kill is shared between flat and regional liveness.
// Drives the changed-vreg-fraction probe (PHORM_LIVENESS_TRACE).
struct LivenessChangeStash {
    bool   valid = false;
    size_t numVars = 0, nblocks = 0;
    std::vector<uint64_t>  predSig;     // per-block predecessor-id-list hash (edges)
    std::vector<uint64_t>  streamSig;   // per-block hash of the (def,uses) instruction
                                        // sequence -- the EXACT liveness determinant.
                                        // A rebuild whose streamSig + predSig + sizes
                                        // match the previous build is a REDUNDANT flat-
                                        // liveness rebuild (IR unchanged, invalidated
                                        // anyway). Drives the PHORM_LIVENESS_TRACE
                                        // redundant-rebuild diagnostic.
};

struct CFG {
    Function* function;  // Source IR function

    // Per-compile opt-aware CODEGEN policy (frame-pointer omission, tail-call
    // reuse), stamped from PipelineConfig at the top of OptimizationPipeline::run
    // (before any pass). Every frame-mode / tco pass reads THIS, never the
    // process-global kOmitFp/kTco -- so a concurrent compile at a different opt
    // level can't flip codegen policy mid-pipeline.
    CodegenFlags codegen;
    // The compile context of the IR the function belongs to (PipelineConfig::context), stamped
    // with `codegen`; null for a CFG with no IR behind it.
    const CompileContext* context = nullptr;
    // This compile's opt level (PipelineConfig::optLevel), stamped with `codegen`; what
    // passRunsAt reads to decide each pass (opt_level_policy.md). -1 = no pipeline stamped
    // it (a harness driving SsaPipeline directly), and every pass runs.
    int optLevel = -1;

    std::vector<std::unique_ptr<CFGBlock>> blocks;
    std::vector<std::unique_ptr<LoopInfo>> loops;  // Natural loops (set by LoopAnalysis)
    // Each header's first loop in `loops` (loopWithHeader's answer), kept with `loops`.
    std::unordered_map<const BasicBlock*, LoopInfo*> loopOfHeader;
    LivenessChangeStash livenessStash_;            // liveness change-detection stash
    CFGBlock* entry = nullptr;

    // Query sizes
    size_t numBlocks() const { return blocks.size(); }

    // Compute the number of virtual registers (max VReg + 1, for BitVector sizing)
    // Delegates to computeMaxVReg()
    size_t numVars() const;

    // Get block by ID
    CFGBlock* getBlock(size_t id) {
        return (id < blocks.size()) ? blocks[id].get() : nullptr;
    }

    const CFGBlock* getBlock(size_t id) const {
        return (id < blocks.size()) ? blocks[id].get() : nullptr;
    }

    // Find block by label
    CFGBlock* findBlock(const Strng& label);

    // === Construction ===

    // Build CFG from IR Function
    static std::unique_ptr<CFG> build(Function& func);

    // Rebuild successor/predecessor edges from actual IR jump targets.
    // Transformations (DropElaboration, CCLowering) may modify jump instructions
    // without updating BasicBlock::successors. Call this before RegAlloc.
    void rebuildEdges();
    // The same, for an edit that rewrote only `changed` blocks' jumps: their own edges
    // are re-read and every other list is updated in place, in rebuildEdges' order. A
    // jump may target an old successor or a block in `newTargets`; anything else throws.
    // PHORM_VERIFY checks every list against what rebuildEdges would build.
    void rebuildEdgesOf(const std::vector<CFGBlock*>& changed, const std::vector<CFGBlock*>& newTargets);

    // === Traversal Orders ===

    // Reverse post-order (good for forward dataflow)
    std::vector<CFGBlock*> reversePostOrder() const;
    // The order a BACKWARD dataflow sweeps in: post-order (each block after its
    // successors), then any block marked reachable the walk from the entry did not visit.
    // Reverse `blocks` order is not it: edits append blocks (an unroll's copies, an edge
    // split), and a backward problem swept against the edges moves one block a sweep.
    std::vector<CFGBlock*> backwardSweepOrder() const;

    // Post-order (good for backward dataflow)
    std::vector<CFGBlock*> postOrder() const;

    // === Iteration Helpers ===

    template<typename Func>
    void forEachBlock(Func&& f) {
        for (auto& block : blocks) {
            f(block.get());
        }
    }

    template<typename Func>
    void forEachBlock(Func&& f) const {
        for (const auto& block : blocks) {
            f(block.get());
        }
    }

    template<typename Func>
    void forEachReachableBlock(Func&& f) {
        for (auto& block : blocks) {
            if (block->reachable) {
                f(block.get());
            }
        }
    }

    // === Instruction Iteration ===

    // Iterate over all instructions in the function (in block order)
    template<typename Func>
    void forEachInstruction(Func&& f) {
        for (auto& block : blocks) {
            for (auto& instr : block->irBlock->instructions) {
                f(block.get(), instr);
            }
        }
    }

    // Iterate with instruction index (useful for interval building)
    template<typename Func>
    void forEachInstructionIndexed(Func&& f) {
        size_t globalIdx = 0;
        for (auto& block : blocks) {
            for (size_t localIdx = 0; localIdx < block->irBlock->instructions.size(); ++localIdx) {
                f(block.get(), block->irBlock->instructions[localIdx], globalIdx, localIdx);
                ++globalIdx;
            }
        }
    }

    // Total instruction count across all blocks
    size_t totalInstructions() const {
        size_t count = 0;
        for (const auto& block : blocks) {
            count += block->irBlock->instructions.size();
        }
        return count;
    }

    // Debug printing
    void dump() const;

private:
    // Helper for building edges from terminator instructions
    void buildEdges();
};

// BasicBlock -> CFGBlock, for a pass that walks IR blocks. One definition, because a
// question and the trace that reports it must agree about which CFG node an IR block is.
// Built once: a block minted after it is absent.
using CfgOfMap = std::unordered_map<const BasicBlock*, CFGBlock*>;
CfgOfMap buildCfgOf(const CFG& cfg);
// The CFG node for an IR block, or null when it has none -- an unreachable block is absent
// from cfg.blocks but still present in fn->blocks. Returns the NODE, not a name: blockId is
// the one place a block gets named, and it is null-safe.
CFGBlock* cfgNode(const BasicBlock* b, const CfgOfMap& cfgOf);

// blockId for a pass that holds only the IR block (a clone map, a PhiFixup edge). Scans
// rather than taking a caller's map because a pass mints blocks as it goes, so a map built
// before its surgery is stale for exactly the blocks a reader most needs named. Linear:
// trace paths only. `label#?` is a block minted after the last rebuildEdges.
inline std::string blockId(const CFG& cfg, const BasicBlock* b) {
    if (!b) return "<null>";
    for (const auto& cb : cfg.blocks)
        if (cb->irBlock == b) return blockId(cb.get());
    return std::string(b->label.c_str()) + "#?";
}

