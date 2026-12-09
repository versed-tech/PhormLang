#include <transphorm/cfg/analyses/arm_tree_match.h>

#include <transphorm/ir_access.h>        // InstrAccess::getUses
#include <transphorm/ir_instruction.h>

#include <utility>

ArmTreeMatcher::ArmTreeMatcher(Hooks hooks) : hooks_(std::move(hooks)) {}

int64_t ArmTreeMatcher::match(VReg v0, VReg v1) {
    if (spent_) return NoMatch;
    const Instruction* d0 = hooks_.node(0, v0);
    const Instruction* d1 = hooks_.node(1, v1);
    if (d0 && d1) {
        if (auto it = nodeOf0_.find(d0); it != nodeOf0_.end()) {
            if (nodes_[static_cast<size_t>(it->second)].d1 != d1) spent_ = true;
            return spent_ ? NoMatch : it->second;
        }
        VRegList u0, u1;
        InstrAccess::getUses(*d0, u0);
        InstrAccess::getUses(*d1, u1);
        if (used1_.count(d1) || d0->op != d1->op || d0->size != d1->size || d0->imm != d1->imm ||
            d0->flags != d1->flags || u0.size() != u1.size()) {
            spent_ = true;
            return NoMatch;
        }
        used1_.insert(d1);
        Node n{d0, d1, {}};
        for (size_t k = 0; k < u0.size(); ++k) {
            const int64_t slot = match(u0[k], u1[k]);
            if (slot == NoMatch) return NoMatch;
            n.operands.push_back(slot);
        }
        nodes_.push_back(std::move(n));
        const int64_t me = static_cast<int64_t>(nodes_.size() - 1);
        nodeOf0_.emplace(d0, me);
        return me;
    }
    if (d0 || d1) {   // a node against a leaf: no one tree
        spent_ = true;
        return NoMatch;
    }
    if (hooks_.leaf) {
        v0 = hooks_.leaf(0, v0);
        v1 = hooks_.leaf(1, v1);
    }
    // Two constants: one leaf per pair of bit patterns, whichever registers carry them (a
    // constant is made at each use).
    int64_t b0 = 0, b1 = 0;
    if (!hooks_.common(v0, v1) && hooks_.constant(v0, b0) && hooks_.constant(v1, b1)) {
        if (auto a = constLeaf_.find(b0); a != constLeaf_.end())
            if (auto b = a->second.find(b1); b != a->second.end()) {
                leafOf0_.emplace(v0, b->second);
                return b->second;
            }
        leaves_.push_back({v0, v1, b0 == b1 ? Leaf::Kind::Constant : Leaf::Kind::Differ, b0});
        const int64_t me = -1 - static_cast<int64_t>(leaves_.size() - 1);
        constLeaf_[b0][b1] = me;
        leafOf0_.emplace(v0, me);
        return me;
    }
    if (auto it = leafOf0_.find(v0); it != leafOf0_.end()) {
        if (leaves_[static_cast<size_t>(-1 - it->second)].v1 != v1) spent_ = true;
        return spent_ ? NoMatch : it->second;
    }
    const Leaf::Kind kind = hooks_.common(v0, v1) ? Leaf::Kind::Common : Leaf::Kind::Differ;
    leaves_.push_back({v0, v1, kind, 0});
    const int64_t me = -1 - static_cast<int64_t>(leaves_.size() - 1);
    leafOf0_.emplace(v0, me);
    return me;
}

size_t ArmTreeMatcher::distinctDiffering() const {
    size_t n = 0;
    for (const Leaf& l : leaves_) n += l.kind == Leaf::Kind::Differ ? 1 : 0;
    return n;
}
