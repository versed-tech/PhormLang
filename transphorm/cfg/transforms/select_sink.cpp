#include <transphorm/cfg/transforms/select_sink.h>

#include <inphorm/ir_ops.h>   // opToString
#include <inphorm/mem_access.h>   // memBaseReg / memIndexReg
#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>   // writesMemory
#include <transphorm/op_registry.h>   // OpRegistry::PHI, renderInstr
#include <transphorm/phorm_flags.h>   // kSelectSinkTrees

#include <transphorm/cfg/analyses/arm_tree_match.h>
#include <transphorm/cfg/analyses/available_exprs.h>   // exprKey: what CSE calls one computation
#include <transphorm/cfg/analyses/mention_index.h>     // the blocks a rename reads
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>   // buildSsaDefUse
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>   // insertPosBeforeTerminators, cfgAfterPhis, replaceVRegUse
#include <transphorm/cfg/transforms/loop_invariance.h>   // constantBits, DefInstrMap
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <vector>

// The operation that produces arm value `v` in `arm`, following XMM copies (an arm
// usually hands the phi a `movsd` copy of its result) -- InstrAccess::fpCopySource, the
// step traceSsaFpOrigin takes, which valueCopySource does not, since a scalar movsd writes
// only the low lane. Every link, the operation included, must
// be read by exactly one instruction -- the next link or the phi -- so deleting the chain
// leaves no reader without its value. Null when the value is not such an op of `arm`.
static Instruction* armOp(const Function& fn, const SsaDefUse& du,
                          const std::unordered_map<VReg, const CFGBlock*>& defBlock,
                          const CFGBlock* arm, VReg v, std::vector<Instruction*>& chain) {
    for (int guard = 0; guard < 64; ++guard) {
        auto d = du.defOf.find(v);
        auto b = defBlock.find(v);
        if (d == du.defOf.end() || b == defBlock.end() || b->second != arm) return nullptr;
        if (du.uses(v) != 1) return nullptr;
        Instruction* def = d->second;
        chain.push_back(def);
        const VReg src = InstrAccess::fpCopySource(fn, *def);
        if (src == NO_REG) return InstrAccess::isSseAluRegReg(def->op) ? def : nullptr;
        v = src;
    }
    return nullptr;
}

// M's two arms when M merges a diamond: each arm entered only from one shared block,
// which branches to nothing else, and leaving only to M. (A triangle has an empty arm,
// so nothing is shared to move.)
static bool diamondArms(CFGBlock* M, CFGBlock*& A0, CFGBlock*& A1) {
    if (!M->reachable || !M->irBlock || M->predecessors.size() != 2) return false;
    A0 = M->predecessors[0];
    A1 = M->predecessors[1];
    return A0 != A1 && A0->predecessors.size() == 1 && A1->predecessors.size() == 1 &&
           A0->predecessors[0] == A1->predecessors[0] && A0->predecessors[0]->successors.size() == 2 &&
           A0->successors.size() == 1 && A1->successors.size() == 1 && A0->irBlock && A1->irBlock &&
           A0->predecessors[0]->irBlock;
}

// The instructions of `arm` other than NOPs and the trailing jump, in order.
static std::vector<Instruction*> armBody(CFGBlock* arm) {
    std::vector<Instruction*> out;
    auto& ins = arm->irBlock->instructions;
    const size_t end = InstrAccess::firstTerminatorPos(ins);
    for (size_t i = 0; i < end; ++i)
        if (ins[i].op != OpRegistry::NOP) out.push_back(&ins[i]);
    return out;
}

// Arm code both arms share, moved out of the diamond so what is left of it is a select:
//  - the leading computations both arms make alike (the same pure op over the same
//    operands, as CSE keys it: AvailableExprsAnalysis::exprKey), hoisted into the
//    branching block -- each arm computing `&c[i]` for itself is the usual case;
//  - then a store both arms end with, to one address: one store in the merge, of a phi
//    of the two values (`c ? *p = a : *p = b` is `*p = c ? a : b`).
// LLVM's SimplifyCFG (HoistThenElseCodeToIf, SinkCommonCodeFromPredecessors). Returns the
// instructions moved.
static size_t mergeArmCode(CFG& cfg) {
    Function* fn = cfg.function;
    VRegMinter minter(cfg);
    // The blocks naming each value, so a rename reads only those: built at the first rename,
    // from the IR as it then is (most functions merge nothing), and kept current after, every
    // block a merge writes into noted.
    std::optional<MentionIndex> mentions;
    std::unordered_map<VReg, VReg> renamed;     // an arm-1 def -> the hoisted arm-0 def
    auto rn = [&](VReg v) {
        auto it = renamed.find(v);
        return it == renamed.end() ? v : it->second;
    };
    size_t moved = 0;
    for (auto& mp : cfg.blocks) {
        CFGBlock* M = mp.get();
        CFGBlock *A0 = nullptr, *A1 = nullptr;
        if (!diamondArms(M, A0, A1)) continue;
        CFGBlock* H = A0->predecessors[0];
        std::vector<Instruction*> b0 = armBody(A0), b1 = armBody(A1);
        auto inArm = [&](VReg v, const std::vector<Instruction*>& body) {
            if (v == NO_REG) return false;
            for (const Instruction* in : body)
                if (in->op != OpRegistry::NOP && InstrAccess::getDef(*in) == v) return true;
            return false;
        };
        size_t k = 0;
        for (; k < b0.size() && k < b1.size(); ++k) {
            Op o0, o1;
            VReg l0, r0, l1, r1;
            int64_t i0, i1, d0, d1;
            int8_t s0, s1;
            uint8_t z0, z1;
            uint32_t f0, f1;
            if (!AvailableExprsAnalysis::exprKey(*b0[k], *fn, o0, l0, r0, i0, d0, s0, z0, f0) ||
                !AvailableExprsAnalysis::exprKey(*b1[k], *fn, o1, l1, r1, i1, d1, s1, z1, f1))
                break;
            const VReg def0 = InstrAccess::getDef(*b0[k]), def1 = InstrAccess::getDef(*b1[k]);
            if (o0 != o1 || l0 != rn(l1) || r0 != rn(r1) || i0 != i1 || d0 != d1 || s0 != s1 ||
                z0 != z1 || f0 != f1 || !x64::isVirtualReg(def0) || !x64::isVirtualReg(def1))
                break;
            auto& hins = H->irBlock->instructions;
            hins.insert(hins.begin() + static_cast<long>(insertPosBeforeTerminators(hins)), *b0[k]);
            renamed[def1] = def0;
            *b0[k] = Instr::nop();
            *b1[k] = Instr::nop();
            moved += 2;
            CFG_DEBUG_PRINT("SelectSink", "%s %s: hoisted v%d (= v%d) into %s\n", fn->name.c_str(),
                            blockId(M).c_str(), static_cast<int>(def0.num()), static_cast<int>(def1.num()),
                            blockId(H).c_str());
        }
        if (mentions) mentions->noteBlock(H);   // the hoisted computations
        if (!renamed.empty()) {
            if (!mentions) mentions.emplace(cfg);
            VRegList keys;
            for (const auto& [from, to] : renamed) keys.push_back(from);
            for (CFGBlock* b : mentions->blocksNaming(keys)) {
                if (!b->irBlock) continue;
                for (Instruction& in : b->irBlock->instructions) {
                    if (in.op == OpRegistry::PHI) {
                        for (VReg& a : in.callArgs) a = rn(a);
                        continue;
                    }
                    VRegList uses;
                    InstrAccess::getUses(in, uses);
                    for (VReg u : uses)
                        if (renamed.count(u)) replaceVRegUse(in, u, renamed.at(u));
                }
                mentions->noteBlock(b);
            }
            renamed.clear();
        }
        // The store each arm ends with: the same op, width and address, the address
        // computed outside the arms.
        Instruction* s0 = k < b0.size() ? b0.back() : nullptr;
        Instruction* s1 = k < b1.size() ? b1.back() : nullptr;
        if (!s0 || !s1 || !writesMemory(s0->op) || s0->op != s1->op || s0->size != s1->size ||
            s0->flags != s1->flags || !sameAddress(memOperand(*s0), s0->size, memOperand(*s1), s1->size) ||
            inArm(memBaseReg(*s0), b0) || inArm(memIndexReg(*s0), b0)) {
            CFG_DEBUG_PRINT("SelectSink", "%s %s: the arms do not end in one store to one address (%s | %s)\n",
                            fn->name.c_str(), blockId(M).c_str(), s0 ? renderInstr(*s0).c_str() : "-",
                            s1 ? renderInstr(*s1).c_str() : "-");
            continue;
        }
        const bool sameValue = s0->op == Op::MOV_MI ? s0->imm == s1->imm : s0->rs1 == s1->rs1;
        if (!sameValue && s0->op == Op::MOV_MI) continue;
        Instruction st = *s0;
        auto& mins = M->irBlock->instructions;
        size_t at = cfgAfterPhis(*M->irBlock);
        if (!sameValue) {
            const VReg v = minter.mintLike(s0->rs1);
            Instruction phi = Instr::phi(v, {s0->rs1, s1->rs1});
            mins.insert(mins.begin() + static_cast<long>(at++), phi);
            st.rs1 = v;
        }
        mins.insert(mins.begin() + static_cast<long>(at), st);
        if (mentions) mentions->noteBlock(M);   // the store's phi and the store
        CFG_DEBUG_PRINT("SelectSink", "%s %s: sank the arms' store %s\n", fn->name.c_str(),
                        blockId(M).c_str(), renderInstr(st).c_str());
        *s0 = Instr::nop();
        *s1 = Instr::nop();
        moved += 2;
    }
    return moved;
}

// The arms' values a phi merges, when they are one tree of scalar FP ops on different leaves
// (ArmTreeMatcher; each link read once, in its arm): the tree made once in the merge, each leaf
// the arms share read as it is (a value from outside the arms, or one constant both make, made
// again here), each other a phi of the two. Taken where it saves work: at least two operations
// merged and no more phis than operations, so a branch that stays runs one tree and a select
// if-conversion makes picks leaves instead of two computed results (acos's tails, one shape on
// different constants). `phi` is left for the caller to drop, its name now the tree's root's.
// Nodes are matched through copies and may be read several times within the tree.
bool sinkArmTree(const Function& fn, const SsaDefUse& du, const DefInstrMap& defIns,
                 const std::unordered_map<VReg, const CFGBlock*>& defBlock, VRegMinter& minter, CFGBlock* A0,
                 CFGBlock* A1, Instruction& phi, std::vector<Instruction>& treePhis,
                 std::vector<Instruction>& sunkOps) {
    static const bool on = kSelectSinkTrees.asBool();
    if (!on) return false;
    auto findDef = [&](VReg v) -> const Instruction* {
        auto it = du.defOf.find(v);
        return it == du.defOf.end() ? nullptr : it->second;
    };
    auto origin = [&](VReg v) { return InstrAccess::traceSsaFpOrigin(fn, v, findDef); };
    auto outside = [&](VReg v) {
        auto b = defBlock.find(v);
        return b == defBlock.end() || (b->second != A0 && b->second != A1);
    };
    ArmTreeMatcher::Hooks hooks;
    // A node: an SSE op or FMA of the arm, through copies; read anywhere in the tree (a shared
    // subexpression, `h` in `(ah - h) - mt` and `h + ...`).
    hooks.node = [&](int side, VReg v) -> const Instruction* {
        const Instruction* d = findDef(origin(v));
        auto b = d ? defBlock.find(InstrAccess::getDef(*d)) : defBlock.end();
        if (!d || b == defBlock.end() || b->second != (side == 0 ? A0 : A1)) return nullptr;
        const bool op = InstrAccess::isSseAluRegReg(d->op) || d->op == Op::FMA_SD_RRR || d->op == Op::FMA_SS_RRR;
        return op ? d : nullptr;
    };
    hooks.leaf = [&](int, VReg v) { return origin(v); };
    hooks.common = [&](VReg v0, VReg v1) { return v0 == v1 && outside(v0); };
    hooks.constant = [&](VReg v, int64_t& bits) {
        const Function::VRegType t = fn.typeOf(v);
        return constantBits(v, defIns, !(t.known && t.bytes == 4), bits);
    };
    ArmTreeMatcher m(hooks);
    const int64_t root = m.match(phi.callArgs[0], phi.callArgs[1]);
    const size_t phis = m.distinctDiffering();
    if (root < 0 || m.nodes().size() < 2 || phis > m.nodes().size()) return false;
    // The leaves: the shared value, the constant made here, or a phi of the two.
    const std::vector<ArmTreeMatcher::Leaf>& leaves = m.leaves();
    std::vector<VReg> leafVal(leaves.size(), NO_REG);
    for (size_t k = 0; k < leaves.size(); ++k) {
        const ArmTreeMatcher::Leaf& l = leaves[k];
        if (l.kind == ArmTreeMatcher::Leaf::Kind::Common) {
            leafVal[k] = l.v0;
        } else if (l.kind == ArmTreeMatcher::Leaf::Kind::Constant) {
            const Function::VRegType t = fn.typeOf(l.v0);
            const bool wide = !(t.known && t.bytes == 4);
            const VReg g = minter.mint(wide ? 8 : 4, false);
            leafVal[k] = minter.mintLike(l.v0);
            sunkOps.push_back(Instr::mov_ri(g, l.bits));
            Instruction mv{wide ? Op::MOVQ_XR : Op::MOVD_XR};
            mv.rd = leafVal[k];
            mv.rs1 = g;
            mv.size = wide ? 8 : 4;
            sunkOps.push_back(mv);
        } else {
            leafVal[k] = minter.mintLike(l.v0);
            treePhis.push_back(Instr::phi(leafVal[k], {l.v0, l.v1}));
        }
    }
    // The tree in post-order, each operand written into its slot; the root named as the phi was.
    std::vector<VReg> nodeVal(m.nodes().size(), NO_REG);
    for (size_t k = 0; k < m.nodes().size(); ++k) {
        const ArmTreeMatcher::Node& n = m.nodes()[k];
        Instruction op = *n.d0;
        size_t slot = 0;
        InstrAccess::forEachUseSlot(op, [&](VReg& u) {
            const int64_t s = n.operands[slot++];
            u = s >= 0 ? nodeVal[static_cast<size_t>(s)] : leafVal[static_cast<size_t>(-1 - s)];
        });
        op.rd = static_cast<int64_t>(k) == root ? phi.rd : minter.mintLike(n.d0->rd);
        nodeVal[k] = op.rd;
        sunkOps.push_back(op);
    }
    // The arms' trees are dead now the phi reads the sunk one: DCE takes them (and keeps any node
    // something else still reads).
    CFG_DEBUG_PRINT("SelectSink", "%s: v%d = one tree of %zu op(s) on %zu leaf phi(s), sunk from the arms\n",
                    fn.name.c_str(), static_cast<int>(phi.rd.num()), m.nodes().size(), phis);
    for (const ArmTreeMatcher::Leaf& l : leaves)
        CFG_DEBUG_PRINT("SelectSink", "  leaf v%d | v%d: %s\n", static_cast<int>(l.v0.num()), static_cast<int>(l.v1.num()),
                        l.kind == ArmTreeMatcher::Leaf::Kind::Common     ? "shared"
                        : l.kind == ArmTreeMatcher::Leaf::Kind::Constant ? "one constant"
                                                                         : "a phi");
    return true;
}

size_t sinkSelectArmOps(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn) return 0;
    const size_t mergedArmCode = mergeArmCode(cfg);
    // The def index (each def's instruction and block, the use counts). Rebuilt whenever a merge
    // block's instructions are replaced below: its entries point into that block's vector, and
    // a later diamond's tree match reads them (constantBits through defIns).
    std::unordered_map<VReg, const CFGBlock*> defBlock;
    SsaDefUse du;
    DefInstrMap defIns;   // constantBits' view of the defs
    auto indexDefs = [&] {
        defBlock.clear();
        du = buildSsaDefUse(cfg, [&](Instruction& in, CFGBlock& blk) {
            const VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defBlock[d] = &blk;
        });
        defIns = DefInstrMap(du.defOf.begin(), du.defOf.end());
    };
    indexDefs();
    VRegMinter minter(cfg);
    size_t sunk = 0;
    for (auto& mp : cfg.blocks) {
        CFGBlock* M = mp.get();
        CFGBlock *A0 = nullptr, *A1 = nullptr;
        if (!diamondArms(M, A0, A1)) {
            CFG_DEBUG_PRINT("SelectSink", "%s %s: not a diamond's merge\n", fn->name.c_str(),
                            blockId(M).c_str());
            continue;
        }
        auto& mins = M->irBlock->instructions;
        size_t nPhis = 0;
        while (nPhis < mins.size() && mins[nPhis].op == OpRegistry::PHI) ++nPhis;
        std::vector<Instruction> sunkOps;
        std::vector<Instruction> treePhis;   // the leaves sunkArmTree passes through the merge
        std::vector<size_t> deadPhis;        // phis whose value a sunk tree now makes
        for (size_t p = 0; p < nPhis; ++p) {
            Instruction& phi = mins[p];
            if (phi.callArgs.size() != 2) continue;
            if (sinkArmTree(*fn, du, defIns, defBlock, minter, A0, A1, phi, treePhis, sunkOps)) {
                deadPhis.push_back(p);
                ++sunk;
                continue;
            }
            std::vector<Instruction*> chain0, chain1;
            Instruction* d0 = armOp(*fn, du, defBlock, A0, phi.callArgs[0], chain0);
            Instruction* d1 = armOp(*fn, du, defBlock, A1, phi.callArgs[1], chain1);
            if (!d0 || !d1 || d0->op != d1->op || d0->size != d1->size) {
                CFG_DEBUG_PRINT("SelectSink", "%s %s v%d: arms are not one SSE op each, read only "
                                "by the phi (%s | %s)\n", fn->name.c_str(), blockId(M).c_str(),
                                static_cast<int>(phi.rd.num()), d0 ? opToString(d0->op) : "-",
                                d1 ? opToString(d1->op) : "-");
                continue;
            }
            // Operands are compared as VALUES, through copies: each arm usually reads the
            // shared value through its own copy (`movsd x139, x137` / `movsd x145, x137`),
            // the same thing if-conversion matches with traceSsaFpOrigin. The common one
            // must be defined outside the arms, and keeps its position; a commutative op
            // may pair rs1 with rs2, and the sunk op then reads it as rs1.
            auto findDef = [&](VReg v) -> const Instruction* {
                auto it = du.defOf.find(v);
                return it == du.defOf.end() ? nullptr : it->second;
            };
            auto origin = [&](VReg v) { return InstrAccess::traceSsaFpOrigin(*fn, v, findDef); };
            auto outside = [&](VReg v) {
                auto b = defBlock.find(v);
                return b == defBlock.end() || (b->second != A0 && b->second != A1);
            };
            const VReg r01 = origin(d0->rs1), r02 = origin(d0->rs2);
            const VReg r11 = origin(d1->rs1), r12 = origin(d1->rs2);
            VReg common = NO_REG, b0 = NO_REG, b1 = NO_REG;
            bool commonFirst = true;
            if (r01 == r11 && outside(r01)) {
                common = r01; b0 = r02; b1 = r12;
            } else if (r02 == r12 && outside(r02)) {
                common = r02; b0 = r01; b1 = r11; commonFirst = false;
            } else if (InstrAccess::isCommutativeSseAlu(d0->op) && r01 == r12 && outside(r01)) {
                common = r01; b0 = r02; b1 = r11;
            } else if (InstrAccess::isCommutativeSseAlu(d0->op) && r02 == r11 && outside(r02)) {
                common = r02; b0 = r01; b1 = r12;
            } else {
                CFG_DEBUG_PRINT("SelectSink", "%s %s v%d: no common operand defined outside the "
                                "arms (v%d v%d | v%d v%d)\n", fn->name.c_str(), blockId(M).c_str(),
                                static_cast<int>(phi.rd.num()), static_cast<int>(r01.num()),
                                static_cast<int>(r02.num()), static_cast<int>(r11.num()),
                                static_cast<int>(r12.num()));
                continue;
            }
            // The phi now merges the operands; the op, after the phis, takes its name.
            Instruction op = *d0;
            op.rd = phi.rd;
            const VReg q = minter.mintLike(phi.rd);
            op.rs1 = commonFirst ? common : q;
            op.rs2 = commonFirst ? q : common;
            CFG_DEBUG_PRINT("SelectSink", "%s %s: v%d = phi(%s | %s) -> %s over phi(v%d, v%d)\n",
                            fn->name.c_str(), blockId(M).c_str(), static_cast<int>(phi.rd.num()),
                            renderInstr(*d0).c_str(), renderInstr(*d1).c_str(),
                            opToString(op.op), static_cast<int>(b0.num()), static_cast<int>(b1.num()));
            phi.rd = q;
            phi.callArgs[0] = b0;
            phi.callArgs[1] = b1;
            for (Instruction* c : chain0) *c = Instr::nop();
            for (Instruction* c : chain1) *c = Instr::nop();
            sunkOps.push_back(op);
            ++sunk;
        }
        if (deadPhis.empty() && treePhis.empty() && sunkOps.empty()) continue;
        // The phis kept, then the leaves' phis, then the sunk operations.
        std::vector<Instruction> rebuilt;
        rebuilt.reserve(mins.size() + treePhis.size() + sunkOps.size());
        for (size_t p = 0; p < nPhis; ++p)
            if (std::find(deadPhis.begin(), deadPhis.end(), p) == deadPhis.end()) rebuilt.push_back(mins[p]);
        rebuilt.insert(rebuilt.end(), treePhis.begin(), treePhis.end());
        rebuilt.insert(rebuilt.end(), sunkOps.begin(), sunkOps.end());
        rebuilt.insert(rebuilt.end(), mins.begin() + static_cast<long>(nPhis), mins.end());
        mins = std::move(rebuilt);
        indexDefs();
    }
    return sunk + mergedArmCode;
}
