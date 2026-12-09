#include <transphorm/cfg/transforms/loop_version.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>     // memOperand / RegAddr -- a LEA's base, index, scale, disp
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/affine_iv.h>      // analyzeAffineIV / ConstDefIndex / resolveCopy
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/loop_copy.h>      // the whole-loop copy, makeLoopDispatch
#include <transphorm/cfg/transforms/loop_invariance.h>
#include <transphorm/cfg/vreg_minter.h>

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

extern Flag kLoopVersionShareSext;   // phorm_flags.cpp; read only here

// ============================================================================
// Loop versioning on a no-wrap predicate. See loop_version.h for the contract and why it
// is sound.
// ============================================================================
//
// WHAT THE CHECK TESTS, AND WHAT IT DOES NOT NEED TO. 32-bit `+ - *` are exact modulo
// 2^32, so `sext32` of a widened sum is its exact value exactly when the exact value of
// the SUM (the widen's operand, the root) fits int32 -- whatever its intermediate nodes
// did, wrapping included. So only roots are tested. What intermediates COULD do is
// overflow the check's own 64-bit evaluation; a static bound on every node's magnitude
// (LvNode::bound) rules that out, and a root whose bound could leave 2^62 is declined.
//
// WHERE THE CHECK RUNS. Once per entry of the versioned loop, so an inner loop of a few
// iterations (a tile) pays it far too often: measured, the fast copies win everywhere and
// the per-entry check alone lost tiled_unroll4 19%. So the PARENT of innermost loops is
// versioned when it can be: one check in its preheader covers every child's sums for every
// iteration. A sum may then also depend on the parent's IV (`k*n + j`); each node stays
// affine in each IV separately, so its extremes over the two IVs' hulls are at the four
// corners, and those are what the check evaluates.

// One node of the widened sums' 32-bit expressions, as a DAG over the IV, the parent's IV
// (when the parent is versioned), values invariant in the versioned loop, and constants,
// shared by every candidate of one loop. Every node is affine in each IV separately (a
// product of two IV-dependent nodes is refused). Nodes are in dependency order.
struct LvNode {
    enum Kind : uint8_t { Iv, OuterIv, Inv, Const, Bin, BinImm, Lea } kind = Const;
    Op op = Op::ADD_RR;        // Bin: ADD_RR / SUB_RR / IMUL_RR; BinImm: ADD_RI / SUB_RI / IMUL_RI / SHL_RI
    VReg leaf = NO_REG;        // Inv
    int64_t imm = 0;           // Const value; BinImm immediate; Lea displacement
    int a = -1, b = -1;        // operand nodes; Lea: a = base, b = index
    int scale = 1;             // Lea
    bool usesIv = false;
    bool usesOuter = false;
    // An upper bound on |exact value| over every iteration the check admits, saturating:
    // leaves are int32 (the IVs' ends are int32 +-1), and + - * shl combine the bounds.
    uint64_t bound = 0;
    using Vector = std::vector<LvNode>;
};

// Where a node's value is computed in the fast copy: invariant ones once in the versioned
// loop's preheader, parent-IV ones once per entry of the inner loop, the rest at the use.
static int lvLevel(const LvNode& n) { return n.usesIv ? 2 : n.usesOuter ? 1 : 0; }

// A signed 4->8 widen in the loop. Its operand is the root node; `base` + `offset` is the
// same value split into a node and a constant added on top, so roots that differ only in
// that constant (`base + 1 .. base + 3`) share one check.
struct LvCandidate {
    VReg widenDef = NO_REG;
    Instruction widen;         // template for every sign extension this pass emits
    int root = -1;
    int base = -1;
    int64_t offset = 0;
    using Vector = std::vector<LvCandidate>;
};

// An innermost loop whose widens are rewritten in the fast copy.
struct LvChild {
    LoopInfo* loop = nullptr;
    AffineIV iv;
    LvNode::Vector nodes;
    LvCandidate::Vector cands;
    // SCEV could not prove the IV does not wrap, so the check proves it instead (LLVM's
    // IncrementNSSW): no STEPPED value may leave int32. Then the IV runs monotonically
    // and its values stay in the hull the index checks assume.
    bool checkIvStep = false;
    // Hoisted only: the def chain that recomputes the IV's first value and bound ahead of the
    // versioned parent, when they are computed inside it (lvRematChain).
    InstrVec chain;
    using Vector = std::vector<LvChild>;
};

// What one versioning does: the loop copied, the IV of that loop when it is a PARENT
// (hoisted), and the children whose widens the copy rewrites.
struct LvPlan {
    LoopInfo* versioned = nullptr;
    bool hoisted = false;
    AffineIV outer;
    bool checkOuterStep = false;
    LvChild::Vector children;
    // Hoisted only: the parent's OWN widens, in its blocks between its children -- a
    // function of the parent's IV alone (`own.iv` is `outer`), checked at its hull's two
    // ends. naive matmul's `C[i*n + j]` store, in the j loop's latch.
    LvChild own;
};

static constexpr int kLvMaxNodes = 64;
static constexpr int kLvMaxDepth = 24;
static constexpr int kLvMaxRemat = 16;
// An invariant leaf is a sign-extended int32; an IV leaf is a hull end, int32 +- 1. A node's
// bound is never below its operands', so the root's bound bounds every intermediate: keeping
// it under 2^63 (with room for the offsets the check adds) keeps all 64-bit math exact.
// `k*n`, a parent IV times an invariant, is about 2^62.
static constexpr uint64_t kLvInvBound  = uint64_t(1) << 31;
static constexpr uint64_t kLvIvBound   = (uint64_t(1) << 31) + 1;
static constexpr uint64_t kLvRootLimit = (uint64_t(1) << 63) - (uint64_t(1) << 40);

// The 32-bit value of a constant operand: a 4-byte op reads only the low half.
static int64_t lvInt32(int64_t v) { return static_cast<int64_t>(static_cast<int32_t>(v)); }

static uint64_t lvAbs(int64_t v) {
    return v < 0 ? uint64_t(0) - static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
}
static uint64_t lvSatAdd(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
static uint64_t lvSatMul(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    return a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

static int lvPush(LvNode::Vector& nodes, LvNode n) {
    switch (n.kind) {
        case LvNode::Iv:
        case LvNode::OuterIv: n.bound = kLvIvBound; break;
        case LvNode::Inv:   n.bound = kLvInvBound; break;
        case LvNode::Const: n.bound = lvAbs(n.imm); break;
        case LvNode::Bin: {
            const uint64_t a = nodes[n.a].bound, b = nodes[n.b].bound;
            n.bound = n.op == Op::IMUL_RR ? lvSatMul(a, b) : lvSatAdd(a, b);
            n.usesIv = nodes[n.a].usesIv || nodes[n.b].usesIv;
            n.usesOuter = nodes[n.a].usesOuter || nodes[n.b].usesOuter;
            break;
        }
        case LvNode::BinImm: {
            const uint64_t a = nodes[n.a].bound;
            n.bound = n.op == Op::IMUL_RI ? lvSatMul(a, lvAbs(n.imm))
                    : n.op == Op::SHL_RI  ? lvSatMul(a, uint64_t(1) << n.imm)
                                          : lvSatAdd(a, lvAbs(n.imm));
            n.usesIv = nodes[n.a].usesIv;
            n.usesOuter = nodes[n.a].usesOuter;
            break;
        }
        case LvNode::Lea: {
            n.bound = lvSatAdd(lvSatAdd(nodes[n.a].bound,
                                        lvSatMul(nodes[n.b].bound, static_cast<uint64_t>(n.scale))),
                               lvAbs(n.imm));
            n.usesIv = nodes[n.a].usesIv || nodes[n.b].usesIv;
            n.usesOuter = nodes[n.a].usesOuter || nodes[n.b].usesOuter;
            break;
        }
    }
    nodes.push_back(n);
    return static_cast<int>(nodes.size()) - 1;
}

// What the DAG walk over one loop's widens needs. The memo makes a value two widens share
// one node. `outer` is the versioned parent, or null when the loop itself is versioned.
struct LvTreeBuild {
    const LoopInfo* loop = nullptr;
    VReg ivPhi = NO_REG;
    const LoopInfo* outer = nullptr;
    VReg outerIvPhi = NO_REG;
    const DefBlockMap* defBlk = nullptr;
    const DefInstrMap* defIns = nullptr;
    LvNode::Vector* nodes = nullptr;
    std::unordered_map<VReg, int> memo;
    const char* why = nullptr;
    // A parent's OWN widens (`loop` the parent, its IV the IV): an operand defined in one
    // of its inner loops is not a function of that IV.
    bool own = false;
};

static int lvNode(LvTreeBuild& t, VReg v, int depth);

static int lvLeafNode(LvTreeBuild& t, LvNode::Kind kind, VReg leaf) {
    LvNode n;
    n.kind = kind;
    n.leaf = leaf;
    n.usesIv = kind == LvNode::Iv;
    n.usesOuter = kind == LvNode::OuterIv;
    return lvPush(*t.nodes, n);
}

static int lvMake(LvTreeBuild& t, VReg v, int depth) {
    LvNode::Vector& nodes = *t.nodes;
    if (v == t.ivPhi) return lvLeafNode(t, LvNode::Iv, NO_REG);
    if (t.outer && v == t.outerIvPhi) return lvLeafNode(t, LvNode::OuterIv, NO_REG);
    auto bit = t.defBlk->find(v);
    const LoopInfo* scope = t.outer ? t.outer : t.loop;
    if (bit == t.defBlk->end() || !blockInLoop(bit->second, scope))
        return lvLeafNode(t, LvNode::Inv, v);
    // Inside the versioned loop: the inner loop's own work, or (hoisted) the parent's body
    // between its children -- never a sibling inner loop, whose value is not one function of
    // the two IVs.
    if (t.outer && !blockInLoop(bit->second, t.loop) && bit->second->loop != t.outer) {
        t.why = "an operand is defined in a sibling loop";
        return -1;
    }
    if (t.own && bit->second->loop != t.loop) {
        t.why = "an operand is defined in an inner loop";
        return -1;
    }
    const Instruction* dp = defInstrOf(*t.defIns, v);
    if (!dp) {
        t.why = "an in-loop operand has no single definition";
        return -1;
    }
    const Instruction& d = *dp;
    if (d.op == Op::MOV_RI) {
        LvNode n;
        n.kind = LvNode::Const;
        n.imm = lvInt32(d.imm);
        return lvPush(nodes, n);
    }
    if (d.op == Op::MOV_RR || d.op == Op::COPY) return lvNode(t, d.rs1, depth + 1);
    // Every node reads only its operands' LOW 32 BITS, and a 4->8 extension leaves those
    // unchanged -- so to this DAG the widen is a copy. The frontend reuses a widened
    // value as a 32-bit operand: inter_unroll4's `base + 1` is `add(movsxd base, 1)`.
    if (d.op == Op::MOVX_RR && d.extendSourceBytes() == 4) return lvNode(t, d.rs1, depth + 1);
    if (d.op == OpRegistry::PHI) {
        t.why = "an in-loop phi that is not an IV of the versioned loops";
        return -1;
    }
    if (d.operandBytes() != 4) {
        t.why = "an in-loop operand is not 4-byte arithmetic";
        return -1;
    }
    auto varies = [&](int n) { return nodes[n].usesIv || nodes[n].usesOuter; };
    switch (d.op) {
        case Op::ADD_RR: case Op::SUB_RR: case Op::IMUL_RR: {
            const int a = lvNode(t, d.rs1, depth + 1);
            if (a < 0) return -1;
            const int b = lvNode(t, d.rs2, depth + 1);
            if (b < 0) return -1;
            if (d.op == Op::IMUL_RR && varies(a) && varies(b)) {
                t.why = "a product of two IV-dependent values is not affine";
                return -1;
            }
            LvNode n;
            n.kind = LvNode::Bin;
            n.op = d.op;
            n.a = a;
            n.b = b;
            return lvPush(nodes, n);
        }
        case Op::ADD_RI: case Op::SUB_RI: case Op::IMUL_RI: case Op::SHL_RI:
        case Op::INC_R: case Op::DEC_R: {
            if (d.op == Op::SHL_RI && (d.imm < 0 || d.imm > 31)) {
                t.why = "a 32-bit shift count outside 0..31";
                return -1;
            }
            const int a = lvNode(t, d.rs1, depth + 1);
            if (a < 0) return -1;
            LvNode n;
            n.kind = LvNode::BinImm;
            n.a = a;
            if (d.op == Op::INC_R || d.op == Op::DEC_R) {
                n.op = Op::ADD_RI;
                n.imm = d.op == Op::INC_R ? 1 : -1;
            } else {
                n.op = d.op;
                n.imm = d.op == Op::SHL_RI ? d.imm : lvInt32(d.imm);
            }
            return lvPush(nodes, n);
        }
        case Op::LEA_R: {
            // lea r32, [base + index*scale + disp] -- the same + * arithmetic, modulo 2^32,
            // spelled as one instruction (`i*3` arrives as `[i + i*2]`). Decomposed into the
            // nodes above; a slot-form LEA is a frame address, not arithmetic.
            const MemOperand addr = memOperand(d);
            const RegAddr* ra = std::get_if<RegAddr>(&addr);
            if (!ra) {
                t.why = "a slot-form lea is an address, not arithmetic";
                return -1;
            }
            const int sc = ra->scale ? ra->scale : 1;
            if (sc != 1 && sc != 2 && sc != 4 && sc != 8) {
                t.why = "a lea scale outside 1/2/4/8";
                return -1;
            }
            // Both registers present: kept as ONE lea, re-emitted at 64 bits (exact there). A
            // decomposed `shl` + `add` computes the same value but hides the multiply from
            // operator strength reduction -- strided_sum's `i*3` stayed a per-iteration
            // `mov/shl/add` in the fast copy where the original carries a stride IV.
            if (ra->base != NO_REG && ra->index != NO_REG) {
                const int b = lvNode(t, ra->base, depth + 1);
                if (b < 0) return -1;
                const int x = lvNode(t, ra->index, depth + 1);
                if (x < 0) return -1;
                LvNode n;
                n.kind = LvNode::Lea;
                n.a = b;
                n.b = x;
                n.scale = sc;
                n.imm = ra->disp;
                return lvPush(nodes, n);
            }
            int acc = -1;
            if (ra->index != NO_REG) {
                acc = lvNode(t, ra->index, depth + 1);
                if (acc < 0) return -1;
                if (sc != 1) {
                    LvNode n;
                    n.kind = LvNode::BinImm;
                    n.op = Op::SHL_RI;
                    n.imm = sc == 2 ? 1 : sc == 4 ? 2 : 3;
                    n.a = acc;
                    acc = lvPush(nodes, n);
                }
            }
            if (ra->base != NO_REG) {
                const int b = lvNode(t, ra->base, depth + 1);
                if (b < 0) return -1;
                if (acc < 0) {
                    acc = b;
                } else {
                    LvNode n;
                    n.kind = LvNode::Bin;
                    n.op = Op::ADD_RR;
                    n.a = b;
                    n.b = acc;
                    acc = lvPush(nodes, n);
                }
            }
            if (acc < 0) {
                t.why = "a lea with neither base nor index";
                return -1;
            }
            if (ra->disp != 0) {
                LvNode n;
                n.kind = LvNode::BinImm;
                n.op = Op::ADD_RI;
                n.imm = ra->disp;
                n.a = acc;
                acc = lvPush(nodes, n);
            }
            return acc;
        }
        default:
            t.why = "an in-loop operand is not + - * shl or lea";
            return -1;
    }
}

static int lvNode(LvTreeBuild& t, VReg v, int depth) {
    if (auto it = t.memo.find(v); it != t.memo.end()) return it->second;
    if (depth > kLvMaxDepth || t.nodes->size() >= static_cast<size_t>(kLvMaxNodes)) {
        t.why = "index expression is too large";
        return -1;
    }
    const int id = lvMake(t, v, depth);
    if (id >= 0) t.memo[v] = id;
    return id;
}

// Does SCEV already prove a 4-byte value equals its exact (unwrapped) integer value? A
// recurrence only when it carries the no-wrap proof; a typed sum or product only when
// cannotWrap holds -- which answers TRUE for every other kind of node, so it cannot be
// asked alone (`i*4` is the recurrence {0,+,4}/w4, unproven, and cannotWrap says "true").
static bool lvProvenExact(ScalarEvolution& sev, const Scev* s) {
    if (!s) return false;
    if (ScalarEvolution::isAddRec(s)) return s->noWrap;
    if ((s->kind == ScevKind::Add || s->kind == ScevKind::Mul) && s->typeWidth != 0)
        return sev.cannotWrap(s);
    return false;
}

// The IV conditions both a versioned loop and a versioned parent's IV must meet: a counted
// IV whose 32-bit test is on the stepped value, so its values lie in hull{first, last the
// test admits}. Sets `checkStep` when SCEV leaves the IV's own wrap to the check.
// The function's def maps and constant facts for the recognizers, each built when first asked
// for and dropped by every versioning attempt, the only edit the pass makes. Built per
// recognition they made the pass loops x function, and most recognitions decline.
struct LvDefs {
    DefBlockMap blk;
    DefInstrMap ins;
    bool valid = false;
    std::optional<ConstDefIndex> consts;
    void ensure(CFG& cfg) {
        if (valid) return;
        blk = buildDefBlockMap(cfg);
        ins = buildDefInstrMap(cfg);
        valid = true;
    }
    const ConstDefIndex& constDefs(CFG& cfg) {
        if (!consts) consts.emplace(cfg);
        return *consts;
    }
    void drop() { valid = false; consts.reset(); }
};

static const char* lvIvShape(CFG& cfg, LoopInfo* L, ScalarEvolution& sev, LvDefs& defs,
                             AffineIV& iv, bool& checkStep) {
    if (!analyzeAffineIV(cfg, L, iv, defs.constDefs(cfg))) return "no canonical affine IV";
    if (!iv.cmpSigned || iv.cmpWidth != 4) return "latch test is not a signed 32-bit compare";
    // The hull argument needs the test on the STEPPED value: a test on the phi admits one
    // more step past the bound. Through copies: a do-while's back edge carries a copy of
    // the value its test reads.
    if (resolveCopy(L, iv.cmpLhs) != resolveCopy(L, iv.ivStepped))
        return "latch test is not on the stepped IV";
    if (!iv.boundRematChain.empty()) return "loop bound does not dominate the loop";
    if (iv.boundReg == NO_REG && !iv.boundIsConst)
        return "loop bound is neither a register nor an immediate";
    const bool ascending = iv.step > 0;
    const bool upTest = iv.cmpKind == 0 || iv.cmpKind == 1;
    if (iv.step == 0 || ascending != upTest)
        return "the step and the latch test disagree in direction";
    const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
    const Scev* rec = sev.getSCEV(iv.ivPhiResult);
    CFG_DEBUG_PRINT("LoopVersion", "%s: loop %s: IV v%d = %s (width %d, noWrap %d), step %lld, "
                    "cmp %d, bound %s\n", fn, blockId(L->header).c_str(), (int)iv.ivPhiResult.num(),
                    sev.str(rec).c_str(), rec ? rec->width : 0, rec ? (int)rec->noWrap : 0,
                    (long long)iv.step, iv.cmpKind,
                    iv.boundReg != NO_REG ? ("v" + std::to_string((int)iv.boundReg.num())).c_str()
                                          : std::to_string(iv.boundConst).c_str());
    // Everything this pass reasons about reads the IV's LOW 32 bits -- the 32-bit latch test
    // and the 4-byte index ops -- so a 64-bit recurrence compared at 32 bits (a range-for
    // over an `int` bound) is the same 32-bit sequence. Its no-wrap proof, though, is about
    // 64 bits and says nothing of the low half, so only a proven 32-bit one skips the
    // step check.
    if (!ScalarEvolution::isAddRec(rec) || (rec->width != 4 && rec->width != 8))
        return "the IV is not a 32- or 64-bit recurrence";
    checkStep = !(rec->width == 4 && rec->noWrap);
    return nullptr;
}

// Null when the innermost loop `C` has widens to rewrite (filled into `c`), else why not.
// `outer` is the versioned parent, or null when `C` itself is versioned.
static void lvCollectCands(ScalarEvolution& sev, const char* fn, const std::vector<CFGBlock*>& blocks,
                           LvTreeBuild& t, LvChild& c);

static const char* lvRecognizeChild(CFG& cfg, LoopInfo* C, LoopInfo* outer, VReg outerIvPhi,
                                    ScalarEvolution& sev, LvDefs& defs, LvChild& c) {
    if (!C->children.empty()) return "not innermost";
    c.loop = C;
    if (const char* why = lvIvShape(cfg, C, sev, defs, c.iv, c.checkIvStep)) return why;

    defs.ensure(cfg);
    LvTreeBuild t;
    t.loop = C;
    t.ivPhi = c.iv.ivPhiResult;
    t.outer = outer;
    t.outerIvPhi = outerIvPhi;
    t.defBlk = &defs.blk;
    t.defIns = &defs.ins;
    t.nodes = &c.nodes;
    lvCollectCands(sev, cfg.function ? cfg.function->name.c_str() : "?", C->blocks, t, c);
    if (c.cands.empty()) return "no widened index sum that may wrap";
    return nullptr;
}

// The widens among `blocks` whose index sum may wrap and is affine in `t`'s IVs, into `c`.
static void lvCollectCands(ScalarEvolution& sev, const char* fn, const std::vector<CFGBlock*>& blocks,
                           LvTreeBuild& t, LvChild& c) {
    for (CFGBlock* B : blocks) {
        if (!B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions) {
            if (in.op != Op::MOVX_RR || !in.hasFlag(FLAG_SIGNED) || in.extendSourceBytes() != 4)
                continue;
            LvCandidate cand;
            cand.widenDef = in.rd;
            cand.widen = in;
            t.why = nullptr;
            cand.root = lvNode(t, in.rs1, 0);
            const char* why = cand.root < 0 ? t.why : nullptr;
            const LvNode* rn = cand.root < 0 ? nullptr : &c.nodes[cand.root];
            if (!why && rn->kind != LvNode::Bin && rn->kind != LvNode::BinImm && rn->kind != LvNode::Lea)
                why = "the widened value is not a sum or product";
            if (!why && !rn->usesIv) why = "the widened value does not vary with the IV";
            if (!why && rn->bound > kLvRootLimit)
                why = "its magnitude bound could overflow the check's 64-bit arithmetic";
            // A sum SCEV already proves exact needs no predicate: ElimRedundantExt and
            // IndVarWiden widen it unconditionally.
            if (!why && lvProvenExact(sev, sev.getSCEV(in.rs1))) why = "already proven not to wrap";
            if (why) {
                CFG_DEBUG_PRINT("LoopVersion", "%s: loop %s: widen %s skipped -- %s [src %s]\n",
                                fn, blockId(t.loop->header).c_str(), renderInstr(in).c_str(), why,
                                sev.str(sev.getSCEV(in.rs1)).c_str());
                continue;
            }
            // Split off the constants added last: `base + c`.
            cand.base = cand.root;
            while (c.nodes[cand.base].kind == LvNode::BinImm &&
                   (c.nodes[cand.base].op == Op::ADD_RI || c.nodes[cand.base].op == Op::SUB_RI)) {
                const LvNode& n = c.nodes[cand.base];
                cand.offset += n.op == Op::ADD_RI ? n.imm : -n.imm;
                cand.base = n.a;
            }
            c.cands.push_back(std::move(cand));
        }
    }
}

// A value the hoisted check needs that is defined inside the parent `P`: its pure def chain,
// in dependency order, to rematerialize ahead of `P`. Each def must run on EVERY iteration
// (it dominates P's latch, so computing it once before P computes a value P also computes)
// and must not trap or read memory; its inputs must come from outside P or from the chain.
// The chain is what tiled_unroll4's inner bound needs: `j0 + ((j_end - j0) / 4) * 4`, left in
// the k loop's body although invariant there. False when `v` is not such a value.
static bool lvRematChain(CFG& cfg, const LoopInfo* P, CFGBlock* pLatch, VReg v,
                         const DefBlockMap& defBlk, const DefInstrMap& defIns,
                         InstrVec& chain, std::unordered_set<VReg>& have, int depth) {
    if (v == NO_REG || have.count(v)) return true;
    auto bit = defBlk.find(v);
    if (bit == defBlk.end() || !blockInLoop(bit->second, P)) return true;
    if (depth > kLvMaxRemat || chain.size() >= static_cast<size_t>(kLvMaxRemat)) return false;
    if (bit->second->loop != P) return false;                       // inside a child loop
    if (!DominanceAnalysis::dominates(bit->second, pLatch)) return false;
    const Instruction* dp = defInstrOf(defIns, v);
    if (!dp) return false;
    const Instruction& d = *dp;
    if (d.op == OpRegistry::PHI || !InstrAccess::isPure(d.op) || InstrAccess::isGprMemLoad(d.op))
        return false;
    if (d.op == Op::IDIV_RR || d.op == Op::UDIV_RR || d.op == Op::IMOD_RR || d.op == Op::UMOD_RR)
        return false;
    VRegList uses;
    InstrAccess::getAllUses(d, uses);
    for (VReg u : uses)
        if (!lvRematChain(cfg, P, pLatch, u, defBlk, defIns, chain, have, depth + 1)) return false;
    have.insert(v);
    chain.push_back(d);
    return true;
}

// Null when the parent `P` of innermost loops should be versioned as a whole (filled into
// `plan`), else why not.
static const char* lvRecognizeParent(CFG& cfg, LoopInfo* P, ScalarEvolution& sev, LvDefs& defs,
                                     LvPlan& plan) {
    if (P->children.empty()) return "has no inner loops";
    for (LoopInfo* C : P->children)
        if (!C->children.empty()) return "a child loop is not innermost";
    static const int64_t maxBody = kLoopVersionMaxBody.asInt();
    if (loopInstrCount(P) > 2 * maxBody) return "loop body over twice loop-version-max-body";
    if (const char* why = lvIvShape(cfg, P, sev, defs, plan.outer, plan.checkOuterStep)) return why;
    const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
    defs.ensure(cfg);
    const DefBlockMap& defBlk = defs.blk;
    const DefInstrMap& defIns = defs.ins;
    for (LoopInfo* C : P->children) {
        LvChild c;
        if (const char* why = lvRecognizeChild(cfg, C, P, plan.outer.ivPhiResult, sev, defs, c)) {
            CFG_DEBUG_PRINT("LoopVersion", "%s: parent %s: child %s not rewritten -- %s\n", fn,
                            blockId(P->header).c_str(), blockId(C->header).c_str(), why);
            continue;
        }
        // The child's range must not move with the parent's IV: the check fixes one hull for
        // the child, so its first value and its bound must be invariant in P (directly, or
        // through a chain the check can recompute).
        auto movesWithP = [&](VReg v) {
            if (v == NO_REG) return false;
            if (v == plan.outer.ivPhiResult) return true;
            auto bit = defBlk.find(v);
            return bit != defBlk.end() && bit->second->loop != nullptr &&
                   blockInLoop(bit->second, P) && bit->second->loop != P;
        };
        if (movesWithP(c.iv.ivInit) || movesWithP(c.iv.boundReg)) {
            CFG_DEBUG_PRINT("LoopVersion", "%s: parent %s: child %s not rewritten -- its range "
                            "moves with the parent's IV\n", fn, blockId(P->header).c_str(),
                            blockId(C->header).c_str());
            continue;
        }
        // A child that cannot be hoisted is left as it is -- copied, not rewritten -- rather
        // than refusing the parent: tiled_unroll4's remainder loop starts where the unrolled
        // loop stopped (a phi), and the unrolled loop is the one worth rewriting.
        std::unordered_set<VReg> have;
        bool rematOk = true;
        for (VReg v : {c.iv.ivInit, c.iv.boundReg})
            rematOk = rematOk &&
                      lvRematChain(cfg, P, plan.outer.latch, v, defBlk, defIns, c.chain, have, 0);
        if (!rematOk) {
            CFG_DEBUG_PRINT("LoopVersion", "%s: parent %s: child %s not rewritten -- its first "
                            "value or bound cannot be recomputed ahead of the parent\n", fn,
                            blockId(P->header).c_str(), blockId(C->header).c_str());
            continue;
        }
        CFG_DEBUG_PRINT("LoopVersion", "%s: parent %s: child %s rewritten, %zu instruction(s) "
                        "recomputed ahead of the parent\n", fn, blockId(P->header).c_str(),
                        blockId(C->header).c_str(), c.chain.size());
        plan.children.push_back(std::move(c));
    }
    // The parent's own widens: its blocks outside every child, its IV the only IV.
    {
        std::vector<CFGBlock*> ownBlocks;
        for (CFGBlock* B : P->blocks) {
            bool inChild = false;
            for (LoopInfo* C : P->children) inChild = inChild || C->contains(B);
            if (!inChild) ownBlocks.push_back(B);
        }
        LvTreeBuild t;
        t.loop = P;
        t.ivPhi = plan.outer.ivPhiResult;
        t.defBlk = &defBlk;
        t.defIns = &defIns;
        t.nodes = &plan.own.nodes;
        t.own = true;
        plan.own.loop = P;
        plan.own.iv = plan.outer;
        lvCollectCands(sev, fn, ownBlocks, t, plan.own);
        if (!plan.own.cands.empty())
            CFG_DEBUG_PRINT("LoopVersion", "%s: parent %s: %zu widen(s) of its own rewritten\n", fn,
                            blockId(P->header).c_str(), plan.own.cands.size());
    }
    if (plan.children.empty() && plan.own.cands.empty()) return "no child has widens to rewrite";
    plan.versioned = P;
    plan.hoisted = true;
    return nullptr;
}

// Null when the innermost loop `L` should be versioned on its own, else why not.
static const char* lvRecognizeInner(CFG& cfg, LoopInfo* L, ScalarEvolution& sev, LvDefs& defs,
                                    LvPlan& plan) {
    static const int64_t maxBody = kLoopVersionMaxBody.asInt();
    if (loopInstrCount(L) > maxBody) return "loop body over loop-version-max-body";
    LvChild c;
    if (const char* why = lvRecognizeChild(cfg, L, nullptr, NO_REG, sev, defs, c)) return why;
    plan.versioned = L;
    plan.hoisted = false;
    plan.children.push_back(std::move(c));
    return nullptr;
}

// `movsxd rd, src` -- `tmpl` is a candidate widen, so the encoding is the program's own.
static VReg lvSext(VRegMinter& minter, InstrVec& out, const Instruction& tmpl, VReg src) {
    Instruction s = tmpl;
    s.rd = minter.mint(8, true);
    s.rs1 = src;
    out.push_back(s);
    return s.rd;
}

static VReg lvAddConst(VRegMinter& minter, InstrVec& out, VReg v, int64_t c) {
    if (c == 0) return v;
    const VReg r = minter.mint(8, true);
    out.push_back(Instr::add_ri(r, v, c));
    return r;
}

// An invariant leaf's sign extension, shared by every tree emitting into one block: the
// parent's own sums and each child's index their nodes apart, so a per-tree memo extended
// `n` and `i*n` once per tree into the same preheader (tiled_unroll4: three movsxd where one
// does, each holding a register across the loop). Keyed by the leaf and the extension's
// encoding, so two differently encoded extensions of one leaf never share.
struct LvSextKey {
    uint32_t leaf;
    Op op;
    uint8_t size;
    InstrFlagBits flags;
    bool operator<(const LvSextKey& o) const {
        if (leaf != o.leaf) return leaf < o.leaf;
        if (op != o.op) return op < o.op;
        if (size != o.size) return size < o.size;
        return flags < o.flags;
    }
};
using LvSextMemo = std::map<LvSextKey, VReg>;

// 64-bit node values, computed once per level: `out[level]` is where a node of that level is
// emitted and `val[level]` its memo, so a caller resets the memo of the levels whose IV
// value changed. `iv` / `outerIv` are the IV leaves' 64-bit values. `invSext` (null: none)
// shares invariant leaves' extensions with the other trees emitting into `out[0]`.
struct LvValues {
    VRegMinter* minter = nullptr;
    const Instruction* tmpl = nullptr;
    InstrVec* out[3] = {nullptr, nullptr, nullptr};
    std::vector<VReg> val[3];
    VReg iv = NO_REG;
    VReg outerIv = NO_REG;
    LvSextMemo* invSext = nullptr;
};

static void lvResetLevel(LvValues& x, int level, size_t nodes) {
    x.val[level].assign(nodes, NO_REG);
}

static VReg lvGet(LvValues& x, const LvNode::Vector& nodes, int i) {
    const LvNode& n = nodes[i];
    const int lv = lvLevel(n);
    if (x.val[lv][i] != NO_REG) return x.val[lv][i];
    VRegMinter& minter = *x.minter;
    InstrVec& out = *x.out[lv];
    VReg r = NO_REG;
    switch (n.kind) {
        case LvNode::Iv:      r = x.iv; break;
        case LvNode::OuterIv: r = x.outerIv; break;
        case LvNode::Inv: {
            // Level 0 (an Inv node uses no IV), so `out` is out[0], the block x.invSext covers.
            if (!x.invSext) { r = lvSext(minter, out, *x.tmpl, n.leaf); break; }
            const LvSextKey key{n.leaf.num(), x.tmpl->op, x.tmpl->size, x.tmpl->flags};
            auto it = x.invSext->find(key);
            if (it != x.invSext->end()) { r = it->second; break; }
            r = lvSext(minter, out, *x.tmpl, n.leaf);
            x.invSext->emplace(key, r);
            break;
        }
        case LvNode::Const:
            r = minter.mint(8, true);
            out.push_back(Instr::mov_ri(r, n.imm));
            break;
        case LvNode::Bin: {
            const VReg a = lvGet(x, nodes, n.a), b = lvGet(x, nodes, n.b);
            r = minter.mint(8, true);
            out.push_back(n.op == Op::ADD_RR ? Instr::add_rr(r, a, b)
                        : n.op == Op::SUB_RR ? Instr::sub_rr(r, a, b)
                                             : Instr::imul_rr(r, a, b));
            break;
        }
        case LvNode::BinImm: {
            const VReg a = lvGet(x, nodes, n.a);
            r = minter.mint(8, true);
            out.push_back(n.op == Op::ADD_RI  ? Instr::add_ri(r, a, n.imm)
                        : n.op == Op::SUB_RI  ? Instr::sub_ri(r, a, n.imm)
                        : n.op == Op::IMUL_RI ? Instr::imul_ri(r, a, n.imm)
                                              : Instr::shl_ri(r, a, static_cast<uint8_t>(n.imm)));
            break;
        }
        case LvNode::Lea: {
            const VReg a = lvGet(x, nodes, n.a), b = lvGet(x, nodes, n.b);
            r = minter.mint(8, true);
            out.push_back(Instr::lea_r_indexed(r, a, b, static_cast<int8_t>(n.scale),
                                               static_cast<int32_t>(n.imm)));
            break;
        }
    }
    x.val[lv][i] = r;
    return r;
}

// Insert `instrs` before the terminator run of `blk`.
static void lvInsertBeforeTerminator(BasicBlock* blk, const InstrVec& instrs) {
    auto& v = blk->instructions;
    size_t at = v.size();
    while (at > 0 && isJumpOp(v[at - 1].op)) --at;
    v.insert(v.begin() + static_cast<long>(at), instrs.begin(), instrs.end());
}

// The block of `lc`'s copy that clones `orig`, or null.
static BasicBlock* lvCloneOf(const LoopCopy& lc, CFGBlock* orig) {
    auto it = lc.blockMap.find(orig);
    return it == lc.blockMap.end() ? nullptr : it->second;
}

// The check's view of one IV: its first value and the last its latch test admits, as
// sign-extended 64-bit values. A value defined inside the versioned parent is recomputed
// from its def chain first (lvRematChain).
struct LvHull { VReg lo = NO_REG; VReg hi = NO_REG; };

static VReg lvCheckOperand(VRegMinter& minter, InstrVec& chk, const Instruction& tmpl,
                           const InstrVec& chain, std::unordered_map<VReg, VReg>& remap, VReg v) {
    for (const Instruction& d : chain) {
        if (remap.count(d.rd)) continue;
        remap[d.rd] = minter.mintLike(d.rd);       // seeded first: cfgCloneRemap renames the def too
        chk.push_back(cfgCloneRemap(d, remap));
    }
    auto it = remap.find(v);
    return lvSext(minter, chk, tmpl, it == remap.end() ? v : it->second);
}

static LvHull lvHull(VRegMinter& minter, InstrVec& chk, const Instruction& tmpl,
                     const AffineIV& iv, const InstrVec& chain,
                     std::unordered_map<VReg, VReg>& remap) {
    LvHull h;
    h.lo = lvCheckOperand(minter, chk, tmpl, chain, remap, iv.ivInit);
    VReg bound = NO_REG;
    if (iv.boundReg != NO_REG) {
        bound = lvCheckOperand(minter, chk, tmpl, chain, remap, iv.boundReg);
    } else {
        bound = minter.mint(8, true);
        chk.push_back(Instr::mov_ri(bound, lvInt32(iv.boundConst)));
    }
    h.hi = bound;
    if (iv.cmpKind == 0 || iv.cmpKind == 2)       // `<` admits bound-1, `>` bound+1
        h.hi = lvAddConst(minter, chk, bound, iv.cmpKind == 0 ? -1 : 1);
    return h;
}

static bool lvVersion(CFG& cfg, AnalysisManager& am, const LvPlan& plan) {
    const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
    LoopInfo* V = plan.versioned;
    const std::string vName = blockId(V->header);

    LoopCopy lc;
    if (const char* why = planLoopCopy(cfg, V, lc)) {
        CFG_DEBUG_PRINT("LoopVersion", "%s: loop %s NOT versioned -- %s\n", fn, vName.c_str(), why);
        return false;
    }
    VRegMinter minter(cfg);
    if (!cloneLoopRegion(cfg, lc, CloneHeader::FreshPhis, ".lv", minter, "LoopVersion")) {
        CFG_DEBUG_PRINT("LoopVersion", "%s: loop %s NOT versioned -- the cloner refused the region\n",
                        fn, vName.c_str());
        return false;
    }
    const LoopDispatch D = makeLoopDispatch(cfg, lc, "loopversion.dispatch", "loopversion.ph",
                                            "loopversion.ph.fast", "LoopVersion");
    const Instruction& sextTmpl = plan.children.empty() ? plan.own.cands.front().widen
                                                        : plan.children.front().cands.front().widen;

    // THE CHECK. Each group's extremes at every corner of the IVs' hulls; a 64-bit value fits
    // int32 iff it equals the sign extension of its low half, so the XORs, ORed together, are
    // zero exactly when every root fits.
    //
    // Each value is tested THE MOMENT it is computed and folded into the accumulator, so it
    // dies at once. Computing every value first and testing afterwards would hold them all
    // live together -- a dozen in tiled_unroll4 -- and the allocator would evict the loop's
    // START value to make room, spilling the IV phi of BOTH copies (an IV reloaded and stored
    // every iteration).
    InstrVec chk;
    VReg acc = NO_REG;
    size_t checks = 0;
    auto fit = [&](VReg v) {
        const VReg s = lvSext(minter, chk, sextTmpl, v);
        const VReg x = minter.mint(8, true);
        chk.push_back(Instr::xor_rr(x, s, v));
        if (acc == NO_REG) {
            acc = x;
        } else {
            const VReg o = minter.mint(8, true);
            chk.push_back(Instr::or_rr(o, acc, x));
            acc = o;
        }
        ++checks;
    };
    // The largest (ascending) or smallest (descending) stepped value is a hull end plus the
    // step; when neither leaves int32, no stepped value does.
    auto stepFits = [&](const LvHull& h, int64_t step) {
        fit(lvAddConst(minter, chk, h.lo, step));
        fit(lvAddConst(minter, chk, h.hi, step));
    };
    std::unordered_map<VReg, VReg> remap;
    const InstrVec noChain;
    LvHull outerHull;
    if (plan.hoisted) {
        outerHull = lvHull(minter, chk, sextTmpl, plan.outer, noChain, remap);
        if (plan.checkOuterStep) stepFits(outerHull, plan.outer.step);
    }
    std::vector<std::map<int, std::pair<int64_t, int64_t>>> groupsOf(plan.children.size());
    for (size_t k = 0; k < plan.children.size(); ++k) {
        const LvChild& c = plan.children[k];
        // Roots that differ only in the constant added last share one check: the exact value
        // is monotone in that constant, so the smallest and the largest cover the rest.
        auto& groups = groupsOf[k];
        for (const LvCandidate& cand : c.cands) {
            auto it = groups.find(cand.base);
            if (it == groups.end()) {
                groups[cand.base] = {cand.offset, cand.offset};
            } else {
                if (cand.offset < it->second.first) it->second.first = cand.offset;
                if (cand.offset > it->second.second) it->second.second = cand.offset;
            }
        }
        const LvHull h = lvHull(minter, chk, sextTmpl, c.iv, c.chain, remap);
        if (c.checkIvStep) stepFits(h, c.iv.step);
        LvValues x;
        x.minter = &minter;
        x.tmpl = &sextTmpl;
        for (int l = 0; l < 3; ++l) {
            x.out[l] = &chk;
            lvResetLevel(x, l, c.nodes.size());
        }
        const std::vector<VReg> outerEnds = plan.hoisted ? std::vector<VReg>{outerHull.lo, outerHull.hi}
                                                         : std::vector<VReg>{NO_REG};
        for (VReg oe : outerEnds) {
            x.outerIv = oe;
            lvResetLevel(x, 1, c.nodes.size());
            for (VReg ie : {h.lo, h.hi}) {
                x.iv = ie;
                lvResetLevel(x, 2, c.nodes.size());
                for (const auto& g : groups) {
                    const VReg base = lvGet(x, c.nodes, g.first);
                    fit(lvAddConst(minter, chk, base, g.second.first));
                    if (g.second.second != g.second.first)
                        fit(lvAddConst(minter, chk, base, g.second.second));
                }
                // An IV-free base was computed at level 0 or 1 and is the same at both inner
                // ends; the memo already reuses it.
            }
        }
    }
    // The parent's own roots, a function of its IV alone: at that IV's two hull ends.
    std::map<int, std::pair<int64_t, int64_t>> ownGroups;
    for (const LvCandidate& cand : plan.own.cands) {
        auto it = ownGroups.find(cand.base);
        if (it == ownGroups.end()) {
            ownGroups[cand.base] = {cand.offset, cand.offset};
        } else {
            if (cand.offset < it->second.first) it->second.first = cand.offset;
            if (cand.offset > it->second.second) it->second.second = cand.offset;
        }
    }
    if (!ownGroups.empty()) {
        LvValues x;
        x.minter = &minter;
        x.tmpl = &sextTmpl;
        for (int l = 0; l < 3; ++l) {
            x.out[l] = &chk;
            lvResetLevel(x, l, plan.own.nodes.size());
        }
        for (VReg ie : {outerHull.lo, outerHull.hi}) {
            x.iv = ie;
            lvResetLevel(x, 2, plan.own.nodes.size());
            for (const auto& g : ownGroups) {
                const VReg base = lvGet(x, plan.own.nodes, g.first);
                fit(lvAddConst(minter, chk, base, g.second.first));
                if (g.second.second != g.second.first)
                    fit(lvAddConst(minter, chk, base, g.second.second));
            }
        }
    }
    chk.push_back(Instr::test_rr(acc, acc));
    Instruction jne{Op::X86_JNE};
    jne.targetBlock = D.origPh;                 // some root can leave int32: the original
    chk.push_back(jne);
    chk.push_back(Instr::jmp(D.clonePh));
    D.dispatch->instructions = std::move(chk);

    // THE FAST COPY, rewritten now: each widen becomes its sum computed at 64 bits from
    // sign-extended leaves, every node at its own level -- invariant ones in the copy's
    // preheader, parent-IV ones in the copied child's preheader, the rest at the use. No
    // LICM runs after this slot, so a node placed too deep would stay there.
    InstrVec phIns;
    size_t rewritten = 0;
    // One candidate's widen, in the copy, replaced by its root computed at 64 bits; the
    // IV-level nodes at the use, from `copyIv` sign-extended there. Built now, in candidate
    // order (it mints); spliced in below, every block once. Searching the copy and splicing per
    // candidate made the rewrite candidates x loop.
    std::unordered_map<VReg, InstrVec> bodyOf;   // a widen's def in the copy -> what replaces it
    std::vector<std::pair<VReg, VReg>> wanted;   // (copy def, original def), in candidate order
    auto rewrite = [&](const LvChild& c, const LvCandidate& cand, LvValues& x, VReg copyIv) {
        const VReg cd = cfgRemapReg(cand.widenDef, lc.map);
        if (bodyOf.count(cd))
            throw std::runtime_error(std::string("LoopVersion: ") + fn + ": widen v" +
                                     std::to_string((int)cand.widenDef.num()) + " (copy v" +
                                     std::to_string((int)cd.num()) + ") has no counterpart in the copy");
        InstrVec body;
        x.out[2] = &body;
        lvResetLevel(x, 2, c.nodes.size());
        x.iv = lvSext(minter, body, cand.widen, copyIv);
        const VReg root = lvGet(x, c.nodes, cand.root);
        body.push_back(Instr::mov_rr(cd, root));
        bodyOf.emplace(cd, std::move(body));
        wanted.push_back({cd, cand.widenDef});
    };
    // Each widen's FIRST counterpart, in the order the copy's blocks are walked, as a search
    // per candidate found it.
    auto spliceRewrites = [&]() {
        std::unordered_set<VReg> done;
        for (auto& kv : lc.irClone) {
            auto& ins = kv.second->instructions;
            bool any = false;
            for (const Instruction& in : ins)
                if (in.op == Op::MOVX_RR && bodyOf.count(in.rd) && !done.count(in.rd)) { any = true; break; }
            if (!any) continue;
            InstrVec next;
            next.reserve(ins.size());
            for (Instruction& in : ins) {
                auto it = in.op == Op::MOVX_RR && !done.count(in.rd) ? bodyOf.find(in.rd) : bodyOf.end();
                if (it == bodyOf.end()) { next.push_back(std::move(in)); continue; }
                next.insert(next.end(), it->second.begin(), it->second.end());
                done.insert(in.rd);
                ++rewritten;
            }
            ins = std::move(next);
        }
        for (const auto& [cd, orig] : wanted)
            if (!done.count(cd))
                throw std::runtime_error(std::string("LoopVersion: ") + fn + ": widen v" +
                                         std::to_string((int)orig.num()) + " (copy v" +
                                         std::to_string((int)cd.num()) + ") has no counterpart in the copy");
    };
    // The invariant leaves' extensions in phIns, one per leaf across the parent's own sums and
    // every child (the check keeps a memo per tree: it tests each value as it is computed so it
    // dies at once, and sharing there would stretch lifetimes for nothing).
    LvSextMemo phSext;
    static const bool shareSext = kLoopVersionShareSext.asBool();
    LvSextMemo* const sharedSext = shareSext ? &phSext : nullptr;
    if (!plan.own.cands.empty()) {
        LvValues x;
        x.minter = &minter;
        x.invSext = sharedSext;
        x.out[0] = &phIns;
        x.out[1] = &phIns;      // no node of the parent's own sums is at the outer-IV level
        for (int l = 0; l < 3; ++l) lvResetLevel(x, l, plan.own.nodes.size());
        x.tmpl = &plan.own.cands.front().widen;
        const VReg copyIv = cfgRemapReg(plan.outer.ivPhiResult, lc.map);
        for (const LvCandidate& cand : plan.own.cands) rewrite(plan.own, cand, x, copyIv);
    }
    for (const LvChild& c : plan.children) {
        BasicBlock* childPh = plan.hoisted ? lvCloneOf(lc, c.iv.preheader) : D.clonePh;
        if (!childPh)
            throw std::runtime_error(std::string("LoopVersion: ") + fn + ": child " +
                                     blockId(c.loop->header) + " has no preheader in the copy");
        InstrVec childIns;
        LvValues x;
        x.minter = &minter;
        x.invSext = sharedSext;
        x.out[0] = &phIns;
        x.out[1] = plan.hoisted ? &childIns : &phIns;
        for (int l = 0; l < 3; ++l) lvResetLevel(x, l, c.nodes.size());
        x.tmpl = &c.cands.front().widen;
        if (plan.hoisted)
            x.outerIv = lvSext(minter, childIns, *x.tmpl, cfgRemapReg(plan.outer.ivPhiResult, lc.map));
        const VReg copyIv = cfgRemapReg(c.iv.ivPhiResult, lc.map);
        for (const LvCandidate& cand : c.cands) rewrite(c, cand, x, copyIv);
        if (plan.hoisted) lvInsertBeforeTerminator(childPh, childIns);
    }
    spliceRewrites();
    lvInsertBeforeTerminator(D.clonePh, phIns);
    size_t groups = 0;
    for (const auto& g : groupsOf) groups += g.size();
    CFG_DEBUG_PRINT("LoopVersion", "%s: loop %s VERSIONED%s -- %zu child(ren), %zu widen(s) in "
                    "%zu group(s), %zu root check(s)\n", fn, vName.c_str(),
                    plan.hoisted ? " (parent)" : "", plan.children.size(), rewritten, groups, checks);

    mergeLoopCopyExits(cfg, lc, minter, "LoopVersion");
    finishLoopCopy(cfg, am, lc, minter, "LoopVersion");
    return true;
}

size_t versionLoopsOnNoWrap(CFG& cfg, AnalysisManager& am) {
    static const bool on = kLoopVersion.asBool();
    if (!on) return 0;
    am.getResult<LoopAnalysis>(cfg);
    // Headers first: a copy re-runs loop analysis, so a LoopInfo* does not survive it, and
    // the copies this pass makes must not be offered again (loop_copy.h, loopWithHeader).
    // Parents of innermost loops are tried before the loops themselves; a versioned parent's
    // children are not versioned again (the original copy runs only when the check failed).
    std::vector<BasicBlock*> parents, inner;
    for (const auto& Lp : cfg.loops) {
        if (!Lp->header || !Lp->header->irBlock) continue;
        if (Lp->children.empty()) {
            inner.push_back(Lp->header->irBlock);
            continue;
        }
        bool allInner = true;
        for (LoopInfo* C : Lp->children) allInner = allInner && C->children.empty();
        if (allInner) parents.push_back(Lp->header->irBlock);
    }
    const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
    size_t versioned = 0;
    std::unordered_set<BasicBlock*> done;
    LvDefs defs;
    for (BasicBlock* h : parents) {
        LoopInfo* P = loopWithHeader(cfg, h);
        if (!P) continue;
        auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);
        am.getResult<DominanceAnalysis>(cfg);     // lvRematChain asks what runs every iteration
        LvPlan plan;
        if (const char* why = lvRecognizeParent(cfg, P, *sev, defs, plan)) {
            CFG_DEBUG_PRINT("LoopVersion", "%s: parent %s not versioned -- %s\n", fn,
                            blockId(P->header).c_str(), why);
            continue;
        }
        std::vector<BasicBlock*> kids;
        for (LoopInfo* C : P->children) kids.push_back(C->header->irBlock);
        defs.drop();   // a versioning attempt edits the function, taken or not
        if (lvVersion(cfg, am, plan)) {
            ++versioned;
            for (BasicBlock* k : kids) done.insert(k);
        }
    }
    for (BasicBlock* h : inner) {
        if (done.count(h)) continue;
        LoopInfo* L = loopWithHeader(cfg, h);
        if (!L) continue;
        auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);
        LvPlan plan;
        if (const char* why = lvRecognizeInner(cfg, L, *sev, defs, plan)) {
            CFG_DEBUG_PRINT("LoopVersion", "%s: loop %s declined -- %s\n", fn,
                            blockId(L->header).c_str(), why);
            continue;
        }
        defs.drop();   // a versioning attempt edits the function, taken or not
        if (lvVersion(cfg, am, plan)) ++versioned;
    }
    return versioned;
}
