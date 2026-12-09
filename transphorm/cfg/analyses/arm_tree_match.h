#pragma once

// ============================================================================
// arm_tree_match.h -- two arms' values as one instruction tree on different leaves.
// ============================================================================
//
// The question both arm-merging transforms ask: are the values two branch arms compute
// (`v0` in one arm, `v1` in the other) the same tree of operations -- the same op, width,
// immediate and flags at every node, operands paired in order -- differing only in their
// leaves? A leaf is a value the caller says is no node of its arm (defined outside it, a
// constant, a phi): the arms then share it (the same value from outside, or one constant),
// or it differs and the merged tree must choose between the two.
//
// Callers:
//  - select_sink's sinkArmTree: a diamond's merge phi whose arms are one tree is that tree
//    made once in the merge, each differing leaf a phi (LLVM's SimplifyCFG sinking plus
//    InstCombine's foldSelectOpOp, recursively).
//  - the loop vectorizer's arm merging (VecPlan::MergeGroup): sibling arms emitted as one tree,
//    each differing leaf a blend under the arms' lanes.
//
// One matcher per pair of arms; several roots may be matched into it (a merge block's
// several phis), sharing nodes. Nodes are kept one-to-one (a node of arm 0 pairs with one of
// arm 1), and a value of arm 0 read at several leaf positions pairs with one value of arm 1,
// so a caller may rename operands by value.

#include <inphorm/encoder_instruction.h>   // VReg

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct Instruction;

class ArmTreeMatcher {
public:
    // What the caller knows about its arms.
    struct Hooks {
        // The node computing `v` in arm `side` (0 or 1), or null when `v` is a leaf there.
        std::function<const Instruction*(int side, VReg v)> node;
        // Whether two leaves are one value both arms read from outside.
        std::function<bool(VReg v0, VReg v1)> common;
        // The bits of constant `v`, or false.
        std::function<bool(VReg v, int64_t& bits)> constant;
        // The value a leaf of arm `side` stands for (through its copies), so leaves read through
        // different copies of one value are one leaf; unset, the leaf itself.
        std::function<VReg(int side, VReg v)> leaf;
    };
    struct Leaf {
        enum class Kind { Common, Constant, Differ };
        VReg v0;
        VReg v1;
        Kind kind;
        int64_t bits;   // a Constant's
    };
    struct Node {
        const Instruction* d0;
        const Instruction* d1;
        // Each operand, in InstrAccess::getUses order: a node (index >= 0) or a leaf (-1 - index).
        std::vector<int64_t> operands;
    };

    explicit ArmTreeMatcher(Hooks hooks);

    // Match v0 against v1, adding to the nodes and leaves found so far. Returns the root's slot
    // (a node index, or -1 - a leaf index), or NoMatch: the values are not one tree (the matcher
    // is then spent).
    int64_t match(VReg v0, VReg v1);
    static constexpr int64_t NoMatch = INT64_MIN;

    // Nodes in post-order (operands first) and leaves in the order first met.
    const std::vector<Node>& nodes() const { return nodes_; }
    const std::vector<Leaf>& leaves() const { return leaves_; }
    // The leaves whose kind is Differ, counting a pair once however many positions read it.
    size_t distinctDiffering() const;
    // Every value of arm 0 read as a leaf, with its leaf (-1 - index): several registers can
    // carry one constant leaf.
    const std::unordered_map<VReg, int64_t>& leafValues0() const { return leafOf0_; }

private:
    Hooks hooks_;
    std::vector<Node> nodes_;
    std::vector<Leaf> leaves_;
    std::unordered_map<const Instruction*, int64_t> nodeOf0_;    // arm 0's node -> its index
    std::unordered_set<const Instruction*> used1_;            // arm 1's nodes paired
    std::unordered_map<VReg, int64_t> leafOf0_;                  // arm 0's leaf value -> its leaf
    // A constant pair's leaf by its two bit patterns: a constant made at each use is one leaf.
    std::unordered_map<int64_t, std::unordered_map<int64_t, int64_t>> constLeaf_;
    bool spent_ = false;
};
