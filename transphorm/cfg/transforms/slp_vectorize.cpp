#include <transphorm/cfg/transforms/slp_vectorize.h>

#include <inphorm/avx_predicate.h>   // a select's FP mask predicate
#include <inphorm/ir_ops.h>          // opToString
#include <inphorm/mem_access.h>      // isMemLoad / isMemStore
#include <inphorm/vreg.h>            // kXmmBytes, kYmmBytes, kZmmBytes: SLP's tree widths
#include <inphorm/x64_regs.h>        // isVirtualReg

#include <transphorm/field_tag.h>   // fieldTagOfWidth: a widened access keeps its field
#include <transphorm/cfg_pass_timer.h>   // the driver's phases under PHORM_COMPILE_TIMINGS
#include <transphorm/frame_slot.h>        // frameSlotKind: a call's outgoing argument area
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>   // memOperand, bytesOverlap
#include <transphorm/op_registry.h>   // OpRegistry::NOP
#include <transphorm/phorm_flags.h>   // kSlpVectorize
#include <transphorm/target_isa.h>    // targetIsa(): a zmm tree at a 512-bit target

#include <transphorm/cfg/analyses/dominance.h>   // a reused lane's vector must dominate its use
#include <transphorm/cfg/analyses/escape.h>      // EscapeInfo: a block op's slot against a pointer
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/memory_location.h>   // accessesSeparated
#include <transphorm/cfg/analyses/memory_ssa.h>  // MemorySSAAnalysis: the escape facts
#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analyses/scev_expander.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>   // applyUseRenames
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>
#include <transphorm/cfg/transforms/fp_contract.h>       // fmaShapeOf: a product FpContract fuses
#include <transphorm/cfg/transforms/loop_copy.h>         // planLoopCopy / makeLoopDispatch
#include <transphorm/cfg/transforms/loop_invariance.h>   // DefInstrMap
#include <transphorm/cfg/transforms/vec_build.h>
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

// An access's register address with its registers through copies and an index's `+ c`
// folded into the displacement, so the lanes of `[B + (v + k) * 8]` line up. `ok` false
// for any other address.
struct SlpAddr {
    VReg base = NO_REG;
    VReg index = NO_REG;
    int scale = 0;
    int64_t disp = 0;
    bool ok = false;
};

// What SLP knows of the function's frame objects, for a frame slot against a pointer (a block
// op's, or a store's into a local buffer): MemorySSA's escape facts, taken at the first such
// question (MemorySSA's cost, paid only where one is asked). The watermark is the pass entry's,
// so a register SLP mints (a tree's own address) is answered as one that may reach any slot,
// whenever the facts were taken; and SLP's edits never make a slot escape.
class SlpMemoryFacts {
public:
    SlpMemoryFacts(CFG& cfg, AnalysisManager& am) : cfg_(cfg), am_(am), watermark_(cfg.function->vregWatermark()) {}

    // The escape facts, or null when MemorySSA has no frame-slot facts for the function.
    const EscapeInfo* esc() const {
        if (!taken_) {
            taken_ = true;
            esc_ = am_.getResult<MemorySSAAnalysis>(cfg_)->escInfo;
            CFG_DEBUG_PRINT("Slp", "%s: frame-slot facts %s, watermark v%zu\n", cfg_.function->name.c_str(),
                            esc_.haveFrameSlotInfo ? "taken" : "absent", watermark_);
        }
        return esc_.haveFrameSlotInfo ? &esc_ : nullptr;
    }
    size_t watermark() const { return watermark_; }

private:
    CFG& cfg_;
    AnalysisManager& am_;
    size_t watermark_;
    mutable bool taken_ = false;
    mutable EscapeInfo esc_;
};

// An address register's origin through COPY / MOV_RR (copySource) into virtual registers. (A
// copy chain grows by one per field access -- IRGen copies the index each time -- so a struct's
// last field sits a chain of copies away; an SSA copy chain cannot cycle.) Never into a physical
// register: two pointers read from RAX after two calls would share its one def entry and look
// like one base.
VReg virtualCopyOrigin(VReg r, const DefInstrMap& defIns) {
    return InstrAccess::traceSsaOriginVia(r, [&](VReg v) { return defInstrOf(defIns, v); },
                                          [](const Instruction& d) { return InstrAccess::virtualCopySource(d); });
}

Flag kSlpCallArgStores{"slp-call-arg-stores", FlagTier::Tuning, CacheImpact::ModuleOutput, false,
    "SLP may seed from stores into a call's outgoing argument area"};

Flag kSlpTranspose{"slp-transpose", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
    "SLP may bundle lane k of several recorded vectors (a transpose) and the scalar ops reading them"};

// On: measured 2026-12-21 (beast, Zen 5, core 15, one binary, 8 alternating rounds). A quaternion
// normalized in straight-line code (the norm read from the four components the tree then
// divides) was four `vdivsd` and is one `vdivpd`: 4.594 -> 2.274 ns a call, bit-identical.
Flag kSlpKeepReadLoads{"slp-keep-read-loads", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
    "a store tree whose Load leaf has lanes read by scalar code before the tree keeps those scalar loads for their readers and loads the vector beside them; =0 declines such a tree"};

Flag kSlpPermute{"slp-permute", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
    "an SLP bundle that is another node's lanes in a different order is that vector shuffled, and loads out of address order one vector load shuffled"};

Flag kSlpAlternate{"slp-alternate", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
    "an SLP bundle of FP adds and subtracts mixed is one packed add, the subtracting lanes' operand negated"};

Flag kSlpSums{"slp-sums", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
    "SLP may seed from the like operands of a balanced FP sum, (a + c) + (b + d), and add their vector in halves in the order written"};

// Whether `base` (an address's origin) is a call's outgoing argument area. The callee reads that
// area with its own widths, which this function cannot see: a by-value aggregate staged as qword
// stores and widened to a 16-byte store is read back as qwords, and loses the same-width stack
// store forwarding (vec3_forward, 24-byte arguments: +6.5% with the stores paired). LLVM's
// by-value argument is a memcpy its SLP never seeds from; our block copy lowers after SLP.
bool intoCallArgArea(VReg base, const DefInstrMap& defIns) {
    const Instruction* d = defInstrOf(defIns, base);
    if (!d || d->op != Op::LEA_R) return false;
    const MemOperand mo = memOperand(*d);
    const SlotAddr* s = std::get_if<SlotAddr>(&mo);
    if (!s) return false;
    const FrameSlotKind k = frameSlotKind(s->slot);
    return k == FrameSlotKind::OutgoingArg || k == FrameSlotKind::Shadow;
}

SlpAddr slpAddr(const Instruction& in, const DefInstrMap& defIns) {
    const MemOperand mo = memOperand(in);
    const RegAddr* ra = std::get_if<RegAddr>(&mo);
    if (!ra || ra->seg != 0) return {};
    SlpAddr a;
    a.ok = true;
    a.base = virtualCopyOrigin(ra->base, defIns);
    a.index = virtualCopyOrigin(ra->index, defIns);
    a.scale = a.index == NO_REG ? 0 : ra->scale;
    a.disp = ra->disp;
    // The index's 64-bit `+ c` (which cannot wrap): `add r, c`, `add r, k` or `lea [r + k*s + c]`
    // with `k` a constant.
    auto constant = [&](VReg r, int64_t& c) {
        const Instruction* d = defInstrOf(defIns, virtualCopyOrigin(r, defIns));
        if (!d || d->op != Op::MOV_RI) return false;
        c = d->imm;
        return true;
    };
    for (int hops = 0; hops < 8 && a.index != NO_REG; ++hops) {
        const Instruction* d = defInstrOf(defIns, a.index);
        if (!d || d->size != 8) break;
        int64_t c = 0;
        if (d->op == Op::SHL_RI && d->imm >= 0 && d->imm < 16) {
            // `[B + (x << k) * s]` is `[B + x * (s << k)]`: lanes that each shift their own copy
            // of one index line up (a key, not an encodable scale).
            a.scale <<= d->imm;
            a.index = virtualCopyOrigin(d->rs1, defIns);
        } else if (d->op == Op::ADD_RI) {
            a.disp += d->imm * a.scale;
            a.index = virtualCopyOrigin(d->rs1, defIns);
        } else if (d->op == Op::ADD_RR && constant(d->rs2, c)) {
            a.disp += c * a.scale;
            a.index = virtualCopyOrigin(d->rs1, defIns);
        } else if (d->op == Op::ADD_RR && constant(d->rs1, c)) {
            a.disp += c * a.scale;
            a.index = virtualCopyOrigin(d->rs2, defIns);
        } else if (d->op == Op::LEA_R) {
            const MemOperand lm = memOperand(*d);
            const RegAddr* la = std::get_if<RegAddr>(&lm);
            if (!la || la->seg != 0) break;
            const int64_t s = la->index == NO_REG ? 0 : la->scale;
            if (la->index != NO_REG && constant(la->index, c)) {
                a.disp += (c * s + la->disp) * a.scale;
                a.index = virtualCopyOrigin(la->base, defIns);
            } else if (la->base != NO_REG && s == 1 && constant(la->base, c)) {
                a.disp += (c + la->disp) * a.scale;
                a.index = virtualCopyOrigin(la->index, defIns);
            } else if (la->index == NO_REG) {
                a.disp += la->disp * a.scale;
                a.index = virtualCopyOrigin(la->base, defIns);
            } else {
                break;
            }
        } else {
            break;
        }
    }
    // The base's 64-bit `+ c` the same way: a fixed-width body's lanes each address their element
    // through a register of their own, `add r, 8k` of one row pointer.
    for (int hops = 0; hops < 8 && a.base != NO_REG; ++hops) {
        const Instruction* d = defInstrOf(defIns, a.base);
        if (!d || d->size != 8) break;
        int64_t c = 0;
        if (d->op == Op::ADD_RI) {
            a.disp += d->imm;
            a.base = virtualCopyOrigin(d->rs1, defIns);
        } else if (d->op == Op::ADD_RR && constant(d->rs2, c)) {
            a.disp += c;
            a.base = virtualCopyOrigin(d->rs1, defIns);
        } else if (d->op == Op::ADD_RR && constant(d->rs1, c)) {
            a.disp += c;
            a.base = virtualCopyOrigin(d->rs2, defIns);
        } else if (d->op == Op::LEA_R) {
            const MemOperand lm = memOperand(*d);
            const RegAddr* la = std::get_if<RegAddr>(&lm);
            if (!la || la->seg != 0 || la->index != NO_REG || la->base == NO_REG) break;
            a.disp += la->disp;
            a.base = virtualCopyOrigin(la->base, defIns);
        } else {
            break;
        }
    }
    return a;
}

bool sameStream(const SlpAddr& x, const SlpAddr& y) {
    return x.ok && y.ok && x.base == y.base && x.index == y.index && x.scale == y.scale;
}

// The element a tree's lanes hold: FP (f64 / f32) or integer (i64 / i32), `bytes` wide.
struct SlpElem {
    bool fp = true;
    uint8_t bytes = 8;
    bool operator==(const SlpElem& o) const { return fp == o.fp && bytes == o.bytes; }
};

// Bytes and words: a tree of them is loads, splats, constants and ops, its lanes read by its
// stores alone. The shuffles, inserts, masks and extracts here move dwords and qwords.
static bool narrowLanes(SlpElem e) { return e.bytes < 4; }

// Where a scalar the pass extracted from a vector came from: lane `lane` of `vec`, a
// `width`-byte vector holding `count` meaningful lanes of `e`, defined in `where`. EVERY extract
// the pass makes is recorded: the lane-user seed reads these --
// scalar ops over a vector's lanes, lane for lane, are a vector op on it -- and a bundle that is
// a vector's lanes in order reuses the vector (where it dominates the use).
struct SlpLaneOrigin {
    VReg vec;
    int lane;
    int count;
    SlpElem e;
    uint8_t width;
    const CFGBlock* where;
};
using SlpLaneOrigins = std::unordered_map<VReg, SlpLaneOrigin>;

// The recorded extract `r`'s value is, through FP register copies (fpCopySource), or NO_REG.
VReg laneOf(const Function& fn, VReg r, const SlpLaneOrigins& origins, const DefInstrMap& defIns) {
    const VReg v = InstrAccess::traceSsaOriginVia(r, [&](VReg x) { return defInstrOf(defIns, x); },
                                                  [&](const Instruction& d) {
                                                      return origins.count(d.rd) ? NO_REG : InstrAccess::fpCopySource(fn, d);
                                                  });
    return origins.count(v) ? v : NO_REG;
}

// The recorded lane `r`'s value is, through FP register copies (fpCopySource), or null.
const SlpLaneOrigin* laneOriginOf(const Function& fn, VReg r, const SlpLaneOrigins& origins, const DefInstrMap& defIns) {
    const VReg v = laneOf(fn, r, origins, defIns);
    return v != NO_REG ? &origins.at(v) : nullptr;
}

// The recorded vector of `e` whose lanes `vals` are, in order, defined in a block dominating
// `at`; else NO_REG. Either all its lanes (`base` 0), or one half of them when it has four or
// more -- lanes base..base+count/2-1, `base` 0 or count/2: a reduction tree's levels within one
// vector pair lane k with lane k + count/2, the low half op the high half. `src` is the first
// lane's record (the vector's width and lane count).
VReg recordedLanesOf(const Function& fn, const std::vector<VReg>& vals, SlpElem e, const SlpLaneOrigins& origins,
                     const DefInstrMap& defIns, const CFGBlock* at, int& base, const SlpLaneOrigin*& src) {
    if (vals.empty()) return NO_REG;
    const SlpLaneOrigin* first = laneOriginOf(fn, vals[0], origins, defIns);
    if (first && cfgDebugActive() && (!(first->e == e) || !DominanceAnalysis::dominates(first->where, at)))
        CFG_DEBUG_PRINT("Slp", "%s: lanes from v%d's vector v%d not reused at %s -- %s\n", fn.name.c_str(), (int)vals[0].num(),
                        (int)first->vec.num(), at ? blockId(at).c_str() : "?",
                        !(first->e == e) ? "another element type" : "its block does not dominate");
    if (!first || !(first->e == e) || !DominanceAnalysis::dominates(first->where, at)) return NO_REG;
    const int n = static_cast<int>(vals.size());
    if (n == first->count) base = 0;
    else if (first->count >= 4 && n == first->count / 2 && (first->lane == 0 || first->lane == n)) base = first->lane;
    else return NO_REG;
    for (int l = 0; l < n; ++l) {
        const SlpLaneOrigin* o = laneOriginOf(fn, vals[static_cast<size_t>(l)], origins, defIns);
        if (!o || o->vec != first->vec || o->lane != base + l) return NO_REG;
    }
    src = first;
    return first->vec;
}

// The W-byte vector of `e` whose lanes 0.. are `vals`, in order, all of them, defined in a block
// dominating `at`; else NO_REG. Such a bundle needs no gather: it IS that vector (LLVM's SLP
// reuses the vector an extract came from). A previous loop's accumulators read as a second
// loop's initial values were gathered back lane by lane, and the scalars live between the two
// loops spilled accumulators inside the first.
VReg wholeVectorOf(const Function& fn, const std::vector<VReg>& vals, SlpElem e, uint8_t W,
                   const SlpLaneOrigins& origins, const DefInstrMap& defIns, const CFGBlock* at) {
    if (vals.empty() || static_cast<int>(vals.size()) != W / e.bytes) return NO_REG;
    int base = 0;
    const SlpLaneOrigin* src = nullptr;
    const VReg v = recordedLanesOf(fn, vals, e, origins, defIns, at, base, src);
    return v != NO_REG && base == 0 && src->width == W && src->count == static_cast<int>(vals.size()) ? v : NO_REG;
}

// A phi of W-byte vectors: the vector phi a bundle of scalar phis becomes.
Instruction vectorPhi(VReg rd, const std::vector<VReg>& in, uint8_t W) {
    Instruction p = Instr::phi(rd, in);
    p.size = W;
    return p;
}

// One vector value of a tree: the VF scalars a bundle holds, lane by lane.
enum class SlpNodeKind {
    Load,        // VF loads at consecutive addresses: one vector load
    SplatLoad,   // VF loads of one address: a broadcast load
    Splat,       // one value in every lane
    Const,       // one immediate in every lane (the _RI forms' operand)
    Op,          // the same op on every lane
    Gather,      // VF values no other node makes one vector of, packed lane by lane (their
                 // defs stay where they are: LLVM's gather node)
    Carried,     // a loop's accumulator phis, lane by lane: the vector phi that replaces them
    Lanes,       // a recorded vector's lanes in order (SlpLaneOrigins, `value`), all of them or
                 // one half from lane `imm`: that vector itself, nothing emitted -- its low half
                 // read at 16 bytes -- or its high half extracted (`fromWidth`, the vector's)
    WidenLoad,   // VF floats at consecutive addresses, each converted to a double: one float
                 // vector load and VCVTPS2PD (LLVM's cast bundle; the `ds` mixed precisions)
    Cmp,         // VF compares of one form whose flags only selects read (`lanes` the compares,
                 // `packed` the scalar op, a and b its operands -- an immediate a Const node, a
                 // `test r, r` r against a Const 0): no vector of its own, its mask is each
                 // select's (LLVM's CmpInst entry, one predicate)
    Select,      // VF CMOVcc of one condition (`imm`), each on the flags of the compare right
                 // before it (node `c`): a's lane where the condition fails, b's where it holds
    GatherLoad,  // VF doubles at scattered addresses (`lanes`, element loads, in this block or a
                 // dominating one) loaded again where the tree runs, vmovsd + vmovhpd a pair: no
                 // bundle makes such loads a vector, so a lane-user tree takes them (noGather
                 // waits for a Gather). The scalar loads stay for their other readers, or DCE.
    Transpose,   // lane `imm` of VF recorded vectors (`values`, each VF lanes at the tree's
                 // width), lane l from vector l: a column of the square their lanes make
                 // (`v4set(s0[k], s1[k], s2[k], s3[k])`), as unpck and 128-bit lane shuffles
    Permute,     // node `a`'s lanes in another order (`order`, lane l from a's lane order[l]):
                 // one shuffle (LLVM's ReorderIndices / ReuseShuffleIndices)
};

struct SlpNode {
    SlpNodeKind kind;
    std::vector<const Instruction*> lanes;   // Load / SplatLoad: each lane's access (a load, or a
                                             // fused op whose memory operand it is); Op: each def
    VReg value = NO_REG;                     // Splat
    int64_t imm = 0;                         // Const
    int a = -1, b = -1;                      // Op: its operands' nodes
    Op packed = OpRegistry::NOP;             // Op: the packed form
    std::vector<VReg> values{};              // Gather: each lane's value
    std::string gathered{};                  // Gather: why no other node made it (the trace)
    bool atEntry = false;                    // Gather: every value is from outside the loop, so the pack
                                             // moves to the loop's entry (hoistInvariantPacks)
    std::vector<const Instruction*> widened{};   // WidenLoad: each lane's conversion (`lanes`
                                                 // holds the float loads)
    uint8_t fromWidth = 0;                       // Lanes: the recorded vector's bytes
    int c = -1;                                  // Select: its compare's node
    std::vector<int> order{};                    // Permute: the source lane of each lane
    // Op, an FP add some of whose lanes subtract: a bit a lane, `x - y` as `x + (-y)`, the same
    // value to the bit but a NaN's sign. (LLVM blends a packed subtract with a packed add, an
    // op more on the chain, and a product feeding both no longer fuses into either.)
    uint32_t negated = 0;
    // The node's own element where it is not the tree's (GCC's per-node vectype): a loop body's
    // i64 flags selected on an f64 compare are one graph.
    std::optional<SlpElem> elem{};
};

// Whether a node computes its lanes from scalar instructions it replaces (an Op's defs, a
// Load's loads, a WidenLoad's loads and conversions, a Cmp's compares, a Select's CMOVs); a
// splat, a constant, a gather, the carried phis and a recorded vector's lanes replace nothing.
bool replacesScalars(SlpNodeKind k) {
    switch (k) {
        case SlpNodeKind::Op:
        case SlpNodeKind::Load:
        case SlpNodeKind::WidenLoad:
        case SlpNodeKind::Cmp:
        case SlpNodeKind::Select:
            return true;
        case SlpNodeKind::SplatLoad:
        case SlpNodeKind::Splat:
        case SlpNodeKind::Const:
        case SlpNodeKind::Gather:
        case SlpNodeKind::Carried:
        case SlpNodeKind::Lanes:
        case SlpNodeKind::GatherLoad:
        case SlpNodeKind::Transpose:
        case SlpNodeKind::Permute:
            return false;
    }
    throw std::logic_error("SLP: a node of no kind");
}

// The one shuffle that puts lane order[l] of a `W`-byte vector in lane l, for elements `e`: a
// pattern every 128-bit lane repeats within itself (vshufps, vpshufd for integers: one cycle),
// or a doubles pattern each 256-bit half repeats (vpermpd). False for any other order, and for
// lanes under a dword, which neither moves.
bool permuteStep(const std::vector<int>& order, SlpElem e, uint8_t W, Op& op, int64_t& imm) {
    if (narrowLanes(e)) return false;
    auto repeats = [&](size_t block) {   // each `block` lanes name lanes of their own block, alike
        for (size_t l = 0; l < order.size(); ++l) {
            const int from = static_cast<int>(l / block * block);
            const int in = order[l] - from;
            if (in < 0 || in >= static_cast<int>(block) || in != order[l % block]) return false;
        }
        return true;
    };
    if (repeats(static_cast<size_t>(kXmmBytes / e.bytes))) {
        op = e.fp ? Op::VSHUFPS_RRRI : Op::VPSHUFD_RI;
        imm = 0;
        for (int d = 0; d < 4; ++d) {   // dword d's source: its element's, the same half of it
            const int per = e.bytes / 4;
            imm |= static_cast<int64_t>(order[static_cast<size_t>(d / per)] * per + d % per) << (2 * d);
        }
        return true;
    }
    if (e.bytes != 8 || W < kYmmBytes || !repeats(4)) return false;
    op = Op::VPERMPD_RRI;
    imm = 0;
    for (int l = 0; l < 4; ++l) imm |= static_cast<int64_t>(order[static_cast<size_t>(l)]) << (2 * l);
    return true;
}

// Whether a node reads memory: one vector load (or a broadcast's scalar load) of its lanes.
bool readsMemory(SlpNodeKind k) {
    return k == SlpNodeKind::Load || k == SlpNodeKind::SplatLoad || k == SlpNodeKind::WidenLoad;
}

// The scalar instructions a node replaces, every one deleted when it is emitted.
std::vector<const Instruction*> replacedBy(const SlpNode& n) {
    if (!replacesScalars(n.kind)) return {};
    std::vector<const Instruction*> r = n.lanes;
    if (n.kind == SlpNodeKind::WidenLoad) r.insert(r.end(), n.widened.begin(), n.widened.end());
    return r;
}

// The scalar values a node reads as it is emitted: a splat's value, a gather's lanes. Another
// node that replaces one's def would leave the read with no def, so they count as readers
// when a tree decides which scalars die (claimLanes, readOnlyBy).
std::vector<VReg> scalarReads(const SlpNode& n) {
    if (n.kind == SlpNodeKind::Splat) return {n.value};
    if (n.kind == SlpNodeKind::Gather) return n.values;
    return {};
}

// The instructions whose values ARE a node's lanes, or null: an Op's defs, a Load's loads, a
// WidenLoad's conversions, a Select's CMOVs. Two bundles of the same ones are one node
// (SlpBlock::existing); a Cmp's compares define flags, no value.
const std::vector<const Instruction*>* valueLanes(const SlpNode& n) {
    if (!replacesScalars(n.kind) || n.kind == SlpNodeKind::Cmp) return nullptr;
    return n.kind == SlpNodeKind::WidenLoad ? &n.widened : &n.lanes;
}

struct SlpTree {
    std::vector<const Instruction*> stores;   // the seed, lane order
    std::vector<SlpNode> nodes;
    int root = -1;                            // the stored values
    std::vector<int> roots{};                 // a loop body's graph: every root besides `root`
    // A store tree's lanes read past it (GCC's live lanes, LLVM's ExternalUses): each scalar
    // that holds one -- a def the tree computes or a copy of it -- with its node and lane,
    // extracted after the tree; and the scalars the tree then deletes (its members, those copies).
    struct Live {
        VReg v;
        int node;
        int lane;
    };
    std::vector<Live> live{};
    std::unordered_set<const Instruction*> dead{};
    size_t emitAt = 0;                        // the last store's index in the block
    // A straight-line store tree's loads, each node's place: right after the last of its lanes,
    // as LLVM's scheduler places a bundle, so a load crosses only its own lanes and not the
    // stores between them and emitAt (an earlier tree's of the same stream). Empty: every load
    // runs at emitAt.
    std::vector<size_t> loadAt{};
    std::set<std::pair<VReg, VReg>> pairs;    // bases that must not meet (a runtime check)
    SlpElem elem;
    uint8_t width = kYmmBytes;                // the vectors' bytes: one of slpWidths()
};

SlpElem elemOf(const SlpTree& t, const SlpNode& n) { return n.elem ? *n.elem : t.elem; }

// Where node `i`'s load runs: its own place, or the tree's.
size_t loadPlace(const SlpTree& t, size_t i) { return t.loadAt.empty() ? t.emitAt : t.loadAt[i]; }

// A lane's operand as a node is built from it: a value, the memory operand of a fused op
// (`add r, [m]`: the op itself), or an immediate.
struct SlpOperand {
    VReg v = NO_REG;
    const Instruction* mem = nullptr;
    bool isImm = false;
    int64_t imm = 0;
};

// One bundle of a loop's header phis a vector phi replaces: the phis lane by lane, their initial
// values, and the node of their latch values. Every init the same constant (an accumulator's
// zeros): one splat of these bits, not a gather of the lanes.
struct CarriedBundle {
    std::vector<VReg> phis;
    std::vector<VReg> inits;
    std::vector<VReg> latches;
    bool initConst = false;
    int64_t initBits = 0;
    int root = -1;
    SlpElem elem;
};

// A run of a store stream a loop body's graph writes: the stores in lane order, its value node.
struct StoreRun {
    std::vector<const Instruction*> stores;
    int root = -1;
    SlpElem elem;
};

// A loop's carried lanes as one graph (SlpBlock::carried, one accumulator bundle; SlpBlock::
// loopBody, every bundle and store run of a one-block loop): the nodes, the phi bundles and the
// store runs they compute, each lane read beyond the loop -- a phi or a latch value, extracted
// at the exit -- as (vreg, bundle, lane, from the phi), and each phi lane code in the loop
// outside the graph still reads, extracted after the header's phis.
struct CarriedTree {
    SlpTree t;
    std::vector<CarriedBundle> bundles;
    std::vector<StoreRun> runs;
    struct Outside {
        VReg v;
        int bundle;
        int lane;
        bool phi;
    };
    std::vector<Outside> outside;
    std::vector<Outside> loopReads;
    // What the vector phis replace: the phis, the graph's scalar ops and loads, its stores, and
    // the copies in the loop that read a lane.
    std::unordered_set<const Instruction*> dead;
};

// A seed: a plain FP store, or an integer store of a register, 1 to 8 bytes.
bool seedStore(const Instruction& in, SlpElem& e) {
    if (in.op == Op::MOVSD_MR) { e = {true, 8}; return true; }
    if (in.op == Op::MOVSS_MR) { e = {true, 4}; return true; }
    if (in.op == Op::MOV_MR && (in.size == 1 || in.size == 2 || in.size == 4 || in.size == 8)) {
        e = {false, in.size};
        return true;
    }
    return false;
}

// Whether `d` loads one element of `e`: a lane under 8 bytes is loaded by a widening `movzx` /
// `movsx` / `movsxd` too, the bytes above it unread by the lane code.
bool laneLoad(const Instruction& d, SlpElem e) {
    if (e.fp) return d.op == (e.bytes == 8 ? Op::MOVSD_RM : Op::MOVSS_RM);
    if (d.op == Op::MOV_RM) return d.size == e.bytes;
    return e.bytes < 8 && d.op == Op::MOVX_RM && d.size == e.bytes;
}

// The scalar FP ops a tree widens, lane for lane (packedOf's arithmetic; compares and
// blends are a select's, which a tree does not build).
bool slpFpOp(Op op, SlpElem e) {
    switch (op) {
        case Op::ADDSD_RR: case Op::SUBSD_RR: case Op::MULSD_RR: case Op::DIVSD_RR:
        case Op::MINSD_RR: case Op::MAXSD_RR:
            return e.fp && e.bytes == 8;
        case Op::ADDSS_RR: case Op::SUBSS_RR: case Op::MULSS_RR: case Op::DIVSS_RR:
        case Op::MINSS_RR: case Op::MAXSS_RR:
            return e.fp && e.bytes == 4;
        case Op::ANDPD_RR: case Op::ORPD_RR: case Op::XORPD_RR:   // bitwise: either width
            return e.fp;
        default:
            return false;
    }
}

// An integer lane op as the tree reads it: its packed form at the lane width (a multiply of
// bytes or of i64s has none here), and the register-register op the fused (_RM) and immediate
// (_RI) forms are.
Op slpIntPacked(Op rr, uint8_t bytes) {
    // By lane width: 1, 2, 4, 8 bytes.
    static const Op add[4] = {Op::VPADDB_RR, Op::VPADDW_RR, Op::VPADDD_RR, Op::VPADDQ_RR};
    static const Op sub[4] = {Op::VPSUBB_RR, Op::VPSUBW_RR, Op::VPSUBD_RR, Op::VPSUBQ_RR};
    static const Op mul[4] = {OpRegistry::NOP, Op::VPMULLW_RR, Op::VPMULLD_RR, OpRegistry::NOP};
    const int w = bytes == 1 ? 0 : bytes == 2 ? 1 : bytes == 4 ? 2 : bytes == 8 ? 3 : -1;
    if (w < 0) throw std::logic_error("slpIntPacked: a lane of " + std::to_string(bytes) + " bytes");
    switch (rr) {
        case Op::ADD_RR: return add[w];
        case Op::SUB_RR: return sub[w];
        case Op::AND_RR: return Op::VPAND_RR;
        case Op::OR_RR:  return Op::VPOR_RR;
        case Op::XOR_RR: return Op::VPXOR_RR;
        case Op::IMUL_RR: return mul[w];
        default: return OpRegistry::NOP;
    }
}

Op slpIntRR(Op op) {
    switch (op) {
        case Op::ADD_RR: case Op::ADD_RM: case Op::ADD_RI: return Op::ADD_RR;
        case Op::SUB_RR: case Op::SUB_RM: case Op::SUB_RI: return Op::SUB_RR;
        case Op::AND_RR: case Op::AND_RM: case Op::AND_RI: return Op::AND_RR;
        case Op::OR_RR:  case Op::OR_RM:  case Op::OR_RI:  return Op::OR_RR;
        case Op::XOR_RR: case Op::XOR_RM: case Op::XOR_RI: return Op::XOR_RR;
        case Op::IMUL_RR: case Op::IMUL_RM: case Op::IMUL_RI: return Op::IMUL_RR;
        default: return OpRegistry::NOP;
    }
}

// The widths a tree is tried at, widest first: a zmm's worth of lanes at a 512-bit target, then
// a ymm's, then an xmm's for what is left (a 16-byte struct).
const std::vector<uint8_t>& slpWidths() {
    static const std::vector<uint8_t> widths = targetIsa().vectorBits >= 512
                                                   ? std::vector<uint8_t>{kZmmBytes, kYmmBytes, kXmmBytes}
                                                   : std::vector<uint8_t>{kYmmBytes, kXmmBytes};
    return widths;
}

// Whether a node's packed op runs at `W` bytes: below a zmm every op SLP makes does; a zmm needs
// the op's EVEX form (VPAND has none: its 512-bit forms are VPANDD / VPANDQ).
bool slpOpAt(Op packed, uint8_t W) { return W != kZmmBytes || hasZmmForm(packed); }

bool commutative(Op op) {
    return op == Op::ADDSD_RR || op == Op::MULSD_RR || op == Op::ADDSS_RR || op == Op::MULSS_RR ||
           op == Op::ADD_RR || op == Op::AND_RR || op == Op::OR_RR || op == Op::XOR_RR || op == Op::IMUL_RR;
}

// No base pairs checked at run time: the trees built without a loop's version check.
static const std::set<std::pair<VReg, VReg>> kNoCheckedPairs;

// One shuffle of a transpose column (transposeSteps): `op` at `size` bytes with `imm`, over two
// operands, each an input vector (an index >= 0 into the node's `values`) or an earlier step's
// result (~index).
struct SlpShuffleStep {
    Op op;
    int a, b;
    int64_t imm;
    uint8_t size;
};

// The shuffles that make lane `k` of `n` vectors of `n` lanes of `bytes` each, W bytes wide, one
// vector, lane l from vector l; the last step's result is the column. False for a shape with no
// form here. Within each 128-bit part first, a group of as many vectors as a part has lanes:
// vunpcklpd / vunpckhpd by element at 8 bytes; at 4, vunpcklps / vunpckhps by element, then
// vunpcklpd / vunpckhpd by qword. Then the groups' parts joined: vperm2f128 at a ymm, two levels
// of vshuff64x2 at a zmm. The shuffles move bits: an integer lane takes the same ones. Column k
// shares its unpcks with every column at the same place within a part (transposeStepKeys).
bool transposeSteps(size_t n, int k, uint8_t bytes, uint8_t W, std::vector<SlpShuffleStep>& steps) {
    steps.clear();
    if ((bytes != 4 && bytes != 8) || n < 2 || n * bytes != W || k < 0 || k >= static_cast<int>(n)) return false;
    const int p = kXmmBytes / bytes;   // a part's lanes
    const int r = k % p, sel = k / p;  // k's place within its part, and the part
    const int groups = static_cast<int>(n) / p;
    for (Op op : {Op::VUNPCKLPD_RR, Op::VUNPCKHPD_RR, Op::VUNPCKLPS_RR, Op::VUNPCKHPS_RR})
        if (!slpOpAt(op, W)) return false;
    auto step = [&](Op op, int a, int b, int64_t imm, uint8_t size) {
        steps.push_back({op, a, b, imm, size});
        return ~static_cast<int>(steps.size() - 1);
    };
    std::vector<int> part;   // each group's column within each part
    for (int g = 0; g < groups; ++g) {
        if (bytes == 8) {
            part.push_back(step(r == 0 ? Op::VUNPCKLPD_RR : Op::VUNPCKHPD_RR, 2 * g, 2 * g + 1, 0, W));
            continue;
        }
        const Op ps = r < 2 ? Op::VUNPCKLPS_RR : Op::VUNPCKHPS_RR;
        const int lo = step(ps, 4 * g, 4 * g + 1, 0, W);
        const int hi = step(ps, 4 * g + 2, 4 * g + 3, 0, W);
        part.push_back(step(r % 2 == 0 ? Op::VUNPCKLPD_RR : Op::VUNPCKHPD_RR, lo, hi, 0, W));
    }
    if (groups == 1) return true;
    if (groups == 2) {   // dst's low part group 0's part `sel`, its high part group 1's
        step(Op::VPERM2F128_RRRI, part[0], part[1], sel | (2 + sel) << 4, W);
        return true;
    }
    if (groups != 4) return false;
    // vshuff64x2 takes dst's parts 0-1 from its first operand and 2-3 from its second: each pair of
    // groups' part `sel` twice, then parts 0 and 2 of each.
    const int64_t both = sel | sel << 2 | sel << 4 | sel << 6;
    const int y01 = step(Op::VSHUFF64X2_RRRI, part[0], part[1], both, W);
    const int y23 = step(Op::VSHUFF64X2_RRRI, part[2], part[3], both, W);
    step(Op::VSHUFF64X2_RRRI, y01, y23, 0 | 2 << 2 | 0 << 4 | 2 << 6, W);
    return true;
}

// Each step's identity across a tree's Transpose nodes: its op, imm and operands, an input by
// its vector, an earlier step by its own key. Two columns of one square share their unpcks.
std::vector<std::string> transposeStepKeys(const std::vector<VReg>& values, const std::vector<SlpShuffleStep>& steps) {
    std::vector<std::string> keys;
    auto operand = [&](int x) {
        return x >= 0 ? "v" + std::to_string(static_cast<int>(values[static_cast<size_t>(x)].num()))
                      : "(" + keys[static_cast<size_t>(~x)] + ")";
    };
    for (const SlpShuffleStep& s : steps)
        keys.push_back(std::to_string(static_cast<int>(s.op)) + "/" + std::to_string(s.imm) + "/" +
                       std::to_string(s.size) + ":" + operand(s.a) + "," + operand(s.b));
    return keys;
}

// The distinct shuffles a tree's Transpose nodes take, each counted once.
std::set<std::string> transposeShuffles(const SlpTree& t) {
    std::set<std::string> all;
    for (const SlpNode& n : t.nodes) {
        if (n.kind != SlpNodeKind::Transpose) continue;
        std::vector<SlpShuffleStep> steps;
        if (!transposeSteps(n.values.size(), static_cast<int>(n.imm), elemOf(t, n).bytes, t.width, steps))
            throw std::logic_error("SLP: a Transpose node of a shape transposeSteps has no form for");
        for (std::string& k : transposeStepKeys(n.values, steps)) all.insert(std::move(k));
    }
    return all;
}

// A block's trees, built bottom-up from its stores (LLVM's SLPVectorizer's shape).
struct SlpBlock {
    // `origins` (or null): the recorded lanes, a bundle of which in order is a Lanes node when
    // its vector dominates `where`, this block.
    SlpBlock(const Function& fn, const DefInstrMap& defIns, BasicBlock* blk, const std::set<std::pair<VReg, VReg>>& checked,
             const SlpLaneOrigins* origins, const CFGBlock* where, const SlpMemoryFacts& mem)
        : fn_(fn), defIns_(defIns), blk_(blk), checked_(checked), origins_(origins), where_(where), mem_(mem) {
        for (size_t i = 0; i < blk->instructions.size(); ++i) pos_[&blk->instructions[i]] = i;
    }

    // A carried bundle's initial values `vals` as one tree of this block's code at its end, as
    // LLVM's SLP builds a phi bundle's incoming operand in the predecessor: a Load bundle (clang's
    // SROA'd init, four vmovupd), or ops over loads and splats (trmm's `t * b_j`), rather than
    // packed lane by lane. No gather, every load free to move there, no base pair to check. The
    // values themselves may be read anywhere (the root is kept): the caller records them as the
    // vector's lanes. The tree in `t`, else false with the reason in `why`.
    bool initBundle(const std::vector<VReg>& vals, SlpElem e, uint8_t width, SlpTree& t, std::string& why) {
        t.elem = e;
        t.width = width;
        t.emitAt = insertPosBeforeTerminators(blk_->instructions);
        std::vector<SlpOperand> lanes(vals.size());
        for (size_t l = 0; l < vals.size(); ++l) lanes[l].v = vals[l];
        const std::unordered_set<const Instruction*> before = used_;
        t.root = node(t, lanes, why, 0);
        const bool ok = t.root >= 0 && noGather(t, why) && readOnlyBy(t, {}, t.root, true, why) &&
                        loadsMayMove(t, {}, why) && unchecked(t, why);
        used_ = before;
        return ok;
    }

    // Every tree the block's stores seed, each checked for memory order and cost. A tree
    // whose order needs a base pair outside `checked` keeps it in `pairs`.
    // Seeds: plain FP stores and integer stores of a register, by stream (and width), each
    // sorted by displacement.
    using SeedStream = std::vector<std::pair<int64_t, const Instruction*>>;
    std::vector<SeedStream> seedStreams() const {
        std::map<std::tuple<VReg, VReg, int, Op, uint8_t>, SeedStream> streams;
        for (const Instruction& in : blk_->instructions) {
            SlpElem e;
            if (!seedStore(in, e)) continue;
            const SlpAddr a = slpAddr(in, defIns_);
            if (!a.ok) continue;
            static const bool callArgStores = kSlpCallArgStores.asBool();
            if (!callArgStores && intoCallArgArea(a.base, defIns_)) {
                CFG_DEBUG_PRINT("Slp", "%s %s: no seed -- a store into a call's argument area (%s)\n",
                                fn_.name.c_str(), blk_->label.c_str(), renderInstr(in).c_str());
                continue;
            }
            streams[{a.base, a.index, a.scale, in.op, e.bytes}].push_back({a.disp, &in});
        }
        std::vector<SeedStream> out;
        for (auto& [key, list] : streams) {
            std::sort(list.begin(), list.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            out.push_back(std::move(list));
        }
        return out;
    }

    std::vector<SlpTree> trees(std::vector<std::string>& why) {
        std::vector<SlpTree> out;
        for (auto& list : seedStreams()) {
            SlpElem e;
            seedStore(*list.front().second, e);
            CFG_DEBUG_PRINT("Slp", "%s %s: a seed stream of %zu %s store(s) from %s\n", fn_.name.c_str(),
                            blk_->label.c_str(), list.size(), e.fp ? "FP" : "integer",
                            renderInstr(*list.front().second).c_str());
            const int elem = e.bytes;
            std::vector<bool> taken(list.size(), false);
            for (uint8_t width : slpWidths()) {
                const int vf = width / elem;
                if (vf < 2) continue;
                for (size_t i = 0; i + vf <= list.size(); ) {
                    bool run = !taken[i];
                    for (int l = 1; l < vf && run; ++l)
                        run = !taken[i + l] && list[i + l].first == list[i].first + l * elem;
                    if (!run) {
                        ++i;
                        continue;
                    }
                    std::vector<const Instruction*> seed;
                    for (int l = 0; l < vf; ++l) seed.push_back(list[i + l].second);
                    std::string w;
                    SlpTree t;
                    t.elem = e;
                    t.width = width;
                    if (build(seed, t, w)) {
                        out.push_back(std::move(t));
                        for (int l = 0; l < vf; ++l) taken[i + l] = true;
                        i += vf;
                    } else {
                        why.push_back(w);
                        ++i;
                    }
                }
            }
        }
        return out;
    }

    // The first accumulator bundle of a loop whose latch is this block: VF of `header`'s
    // phis of one element type, each with its
    // latch value (input `latchSlot`) computed here by one op from the phi and an operand that
    // reaches a load. That load's address orders the lanes, the order the tree's loads need: the
    // operand's first load no other accumulator reaches, since a shared one (trsm's coefficient
    // in `acc[c] -= coef * x[c]`) is every lane's splat and orders nothing.
    // `inLoop` names the loop's blocks; `exit` is its one exit block, `exitShared` when a block
    // outside the loop enters it too. False, with every bundle's reason in `why`, for none.
    bool carried(const BasicBlock& header, size_t latchSlot, const std::unordered_set<const BasicBlock*>& inLoop,
                 const BasicBlock* exit, bool exitShared, CarriedTree& out, std::vector<std::string>& why) {
        struct Lane {
            int64_t disp;
            VReg phi, init, latch;
            int64_t step;   // the ordering load's element: a widened float's 4, else the lane's
        };
        struct Acc {
            SlpElem e;
            Op op;
            VReg phi, init, latch;
            std::vector<const Instruction*> loads;
        };
        std::vector<Acc> accs;
        std::unordered_map<const Instruction*, int> reachedBy;
        for (const Instruction& p : header.instructions) {
            if (p.op != OpRegistry::PHI) break;
            if (!x64::isVirtualReg(p.rd) || p.callArgs.size() != 2) continue;
            SlpElem e;
            e.fp = InstrAccess::isXmmVirtual(p.rd, &fn_);
            if (!e.fp) {
                const Function::VRegType ty = fn_.typeOf(p.rd);
                if (!ty.known || (ty.bytes != 4 && ty.bytes != 8)) continue;
                e.bytes = ty.bytes;
            }
            const VReg lv = p.callArgs[latchSlot];
            const Instruction* d = inBlock(valueRoot(lv, e));
            if (!d) continue;
            Op op = d->op;
            if (e.fp) {
                // A bitwise op has no lane width of its own to read the accumulator's from.
                if (d->op == Op::ANDPD_RR || d->op == Op::ORPD_RR || d->op == Op::XORPD_RR) continue;
                if (slpFpOp(d->op, {true, 8})) e.bytes = 8;
                else if (slpFpOp(d->op, {true, 4})) e.bytes = 4;
                else continue;
            } else {
                op = slpIntRR(d->op);
                if (op == OpRegistry::NOP || d->size != e.bytes) continue;
            }
            // The phi in one operand; the other (or the fused access) reaches the ordering load.
            const bool rr = e.fp || d->op == op;
            Acc acc{e, op, p.rd, p.callArgs[1 - latchSlot], lv, {}};
            if (valueRoot(d->rs1, e) == p.rd) {
                if (rr) loadsReached(d->rs2, e, 0, acc.loads);
                else if (accessesMemory(d->op)) acc.loads.push_back(d);
            } else if (rr && valueRoot(d->rs2, e) == p.rd) {
                loadsReached(d->rs1, e, 0, acc.loads);
            }
            if (acc.loads.empty()) continue;
            const std::unordered_set<const Instruction*> distinct(acc.loads.begin(), acc.loads.end());
            for (const Instruction* l : distinct) ++reachedBy[l];
            accs.push_back(std::move(acc));
        }
        std::map<std::tuple<bool, uint8_t, Op, VReg, VReg, int>, std::vector<Lane>> groups;
        for (const Acc& acc : accs) {
            const auto own = std::find_if(acc.loads.begin(), acc.loads.end(),
                                          [&](const Instruction* l) { return reachedBy.at(l) == 1; });
            if (own == acc.loads.end()) continue;
            const Instruction* key = *own;
            const SlpAddr a = slpAddr(*key, defIns_);
            if (!a.ok) continue;
            const SlpElem e = acc.e;
            const int64_t step = e.fp && e.bytes == 8 && key->op == Op::MOVSS_RM ? 4 : e.bytes;
            groups[{e.fp, e.bytes, acc.op, a.base, a.index, a.scale}].push_back({a.disp, acc.phi, acc.init, acc.latch, step});
        }
        for (auto& [key, list] : groups) {
            std::sort(list.begin(), list.end(), [](const Lane& x, const Lane& y) { return x.disp < y.disp; });
            const SlpElem e{std::get<0>(key), std::get<1>(key)};
            CFG_DEBUG_PRINT("Slp", "%s %s: %zu accumulator(s) of one %s op\n", fn_.name.c_str(), blk_->label.c_str(),
                            list.size(), e.fp ? "FP" : "integer");
            const size_t tried = why.size();
            for (uint8_t width : slpWidths()) {
                const size_t vf = width / e.bytes;
                if (vf < 2) continue;
                for (size_t i = 0; i + vf <= list.size(); ++i) {
                    bool run = true;
                    for (size_t l = 1; l < vf && run; ++l)
                        run = list[i + l].step == list[i].step &&
                              list[i + l].disp == list[i].disp + static_cast<int64_t>(l) * list[i].step;
                    if (!run) continue;
                    CarriedTree c;
                    c.t.elem = e;
                    c.t.width = width;
                    c.bundles.push_back(bundleOf(list, i, vf, e));
                    std::string w;
                    if (buildCarried(c, inLoop, exit, exitShared, w)) {
                        out = std::move(c);
                        return true;
                    }
                    why.push_back(w);
                }
            }
            if (why.size() == tried) {   // no window was even tried: say what ordered the lanes
                std::string disps;
                for (const Lane& l : list) disps += (disps.empty() ? "" : ", ") + std::to_string(l.disp);
                why.push_back(std::to_string(list.size()) + " accumulators, no " + std::to_string(list[0].step) +
                              "-byte-consecutive run of ordering loads (displacements " + disps + ")");
            }
        }
        return false;
    }

    // A one-block loop's body as one graph (GCC's shared SLP graph) of W-byte vectors: its
    // roots every W/8-lane bundle of 8-byte header phis whose latch values this block computes, and
    // every W/8-lane run of its store streams; shared scalars one node, each bundle's phis one
    // Carried node. A bundle's lanes are ordered by the stores its latch values feed when there are
    // such (their displacements), else by where the unrolled body computes them. All roots or none:
    // a root left scalar would read the graph's lanes. Then claimLanes, a phi lane read elsewhere
    // in the loop allowed (extracted), a base pair that may meet given to the caller in t.pairs.
    bool loopBody(const BasicBlock& header, size_t latchSlot, const std::unordered_set<const BasicBlock*>& inLoop,
                  const BasicBlock* exit, bool exitShared, uint8_t W, CarriedTree& out, std::string& why) {
        const size_t vf = W / 8;
        const std::unordered_set<const Instruction*> before = used_;
        CarriedTree c;
        c.t.width = W;
        c.t.elem = {true, 8};
        auto fail = [&] {
            used_ = before;
            carried_.clear();
            return false;
        };
        // The store runs, and where each stored value is stored: its stream and displacement.
        std::unordered_map<VReg, std::pair<size_t, int64_t>> storedAt;
        const std::vector<SeedStream> streams = seedStreams();
        for (size_t s = 0; s < streams.size(); ++s) {
            const SeedStream& list = streams[s];
            SlpElem e;
            seedStore(*list.front().second, e);
            if (e.bytes != 8) continue;
            for (const auto& [disp, st] : list) storedAt[valueRoot(st->rs1, e)] = {s, disp};
            for (size_t i = 0; i + vf <= list.size(); i += vf) {
                bool run = true;
                for (size_t l = 1; l < vf && run; ++l) run = list[i + l].first == list[i].first + static_cast<int64_t>(l) * 8;
                if (!run) continue;
                StoreRun r;
                r.elem = e;
                for (size_t l = 0; l < vf; ++l) r.stores.push_back(list[i + l].second);
                c.runs.push_back(std::move(r));
            }
        }
        // The phi bundles: grouped by the stream they are stored to, or by element and op.
        struct Lane {
            int64_t order;
            VReg phi, init, latch;
        };
        std::map<std::tuple<bool, int64_t, int>, std::vector<Lane>> groups;   // (stored, stream or op, fp)
        for (const Instruction& p : header.instructions) {
            if (p.op != OpRegistry::PHI) break;
            if (!x64::isVirtualReg(p.rd) || p.callArgs.size() != 2) continue;
            const Function::VRegType ty = fn_.typeOf(p.rd);
            if (!ty.known || ty.bytes != 8) continue;
            const SlpElem e{InstrAccess::isXmmVirtual(p.rd, &fn_), 8};
            const VReg lv = p.callArgs[latchSlot];
            const Instruction* d = inBlock(valueRoot(lv, e));
            if (!d) continue;
            Lane ln{0, p.rd, p.callArgs[1 - latchSlot], lv};
            if (auto it = storedAt.find(valueRoot(lv, e)); it != storedAt.end()) {
                ln.order = it->second.second;
                groups[{true, static_cast<int64_t>(it->second.first), e.fp}].push_back(ln);
            } else {
                ln.order = static_cast<int64_t>(pos_.at(d));
                groups[{false, static_cast<int64_t>(d->op), e.fp}].push_back(ln);
            }
        }
        for (auto& [key, list] : groups) {
            std::sort(list.begin(), list.end(), [](const Lane& x, const Lane& y) { return x.order < y.order; });
            for (size_t i = 0; i + vf <= list.size(); i += vf) {
                if (std::get<0>(key)) {   // stored: consecutive elements
                    bool run = true;
                    for (size_t l = 1; l < vf && run; ++l) run = list[i + l].order == list[i].order + static_cast<int64_t>(l) * 8;
                    if (!run) continue;
                }
                c.bundles.push_back(bundleOf(list, i, vf, {std::get<2>(key) != 0, 8}));
            }
        }
        // With no phi bundle the store runs alone are the graph (slp-loop-body-stores): two
        // streams sharing scalars -- a fused update storing x then the y it reads -- costed and
        // emitted as one, where a tree per run charged each the other's lanes as extracts.
        static const bool storesOnly = kSlpLoopBodyStores.asBool();
        if (c.bundles.empty() && (!storesOnly || c.runs.size() < 2)) {
            why = "no " + std::to_string(vf) + "-lane bundle of 8-byte phis the block computes" +
                  (storesOnly ? ", and under two store runs" : "");
            return false;
        }
        for (const CarriedBundle& cb : c.bundles) carried_.push_back(cb.phis);
        SlpTree& t = c.t;
        for (CarriedBundle& cb : c.bundles) {
            std::vector<SlpOperand> values(vf);
            for (size_t l = 0; l < vf; ++l) {
                values[l].v = cb.latches[l];
                const Instruction* d = inBlock(valueRoot(cb.latches[l], cb.elem));
                t.emitAt = std::max(t.emitAt, pos_.at(d) + 1);
                if (const Instruction* cp = inBlock(cb.latches[l])) t.emitAt = std::max(t.emitAt, pos_.at(cp) + 1);
            }
            cb.root = node(t, values, why, 0, cb.elem);
            if (cb.root < 0) return fail();
            if (!valueLanes(t.nodes[static_cast<size_t>(cb.root)])) {   // a splat, gather, the phis...
                why = "a bundle whose latch values the loop does not compute lane by lane";
                return fail();
            }
            t.roots.push_back(cb.root);
        }
        for (StoreRun& r : c.runs) {
            std::vector<SlpOperand> values(vf);
            for (size_t l = 0; l < vf; ++l) {
                values[l].v = r.stores[l]->rs1;
                t.emitAt = std::max(t.emitAt, pos_.at(r.stores[l]) + 1);
            }
            r.root = node(t, values, why, 0, r.elem);
            if (r.root < 0) return fail();
            t.roots.push_back(r.root);
        }
        carried_.clear();
        if (t.emitAt > insertPosBeforeTerminators(blk_->instructions)) {
            why = "a root after the block's terminators";
            return fail();
        }
        if (!contractionKept(t, why)) return fail();
        if (!claimLanes(c, inLoop, exit, exitShared, true, true, why)) return fail();
        out = std::move(c);
        return true;
    }

    const Function& fn_;
    const DefInstrMap& defIns_;
    BasicBlock* blk_;
    const std::set<std::pair<VReg, VReg>>& checked_;
    const SlpLaneOrigins* origins_;
    const CFGBlock* where_;
    const SlpMemoryFacts& mem_;
    std::unordered_map<const Instruction*, size_t> pos_;
    std::unordered_set<const Instruction*> used_;   // scalars already in a node
    bool settleLoads_ = false;   // scattered double loads as GatherLoad leaves (a lane-user tree)
    // The registers the innermost loop around this block defines, while a tree that may gather values
    // from outside that loop is built; else null.
    const std::unordered_set<VReg>* loopDefs_ = nullptr;
    // While a graph over carried phis builds: each bundle's phis, by lane (a Carried node's imm
    // names its bundle).
    std::vector<std::vector<VReg>> carried_;

    // The loads an operand's computation in this block reads, depth first: element loads, or a
    // fused op's memory operand (where the walk stops).
    void loadsReached(VReg v, SlpElem e, int depth, std::vector<const Instruction*>& out) const {
        if (depth > 8 || v == NO_REG) return;
        const Instruction* d = inBlock(valueRoot(v, e));
        if (!d) return;
        if (laneLoad(*d, e) || accessesMemory(d->op)) {
            out.push_back(d);
            return;
        }
        loadsReached(d->rs1, e, depth + 1, out);
        loadsReached(d->rs2, e, depth + 1, out);
    }

    // The bundle of lanes i .. i+vf-1 of `list` (each a phi, its init and its latch value).
    template <class Lane>
    CarriedBundle bundleOf(const std::vector<Lane>& list, size_t i, size_t vf, SlpElem e) const {
        CarriedBundle cb;
        cb.elem = e;
        for (size_t l = 0; l < vf; ++l) {
            cb.phis.push_back(list[i + l].phi);
            cb.inits.push_back(list[i + l].init);
            cb.latches.push_back(list[i + l].latch);
        }
        int64_t bits = 0;   // every init one constant's bits: CarriedBundle::initConst
        cb.initConst = constantBits(cb.inits[0], defIns_, e.bytes == 8, cb.initBits);
        for (size_t l = 1; l < vf && cb.initConst; ++l)
            cb.initConst = constantBits(cb.inits[l], defIns_, e.bytes == 8, bits) && bits == cb.initBits;
        return cb;
    }

    // The one bundle of c (its phis, initial values and latch values set): the tree of its latch
    // values, reading the phis as one Carried node, its lanes claimed (claimLanes) with no read
    // of a phi lane elsewhere in the loop and no runtime check.
    bool buildCarried(CarriedTree& c, const std::unordered_set<const BasicBlock*>& inLoop, const BasicBlock* exit,
                      bool exitShared, std::string& why) {
        const std::unordered_set<const Instruction*> before = used_;
        SlpTree& t = c.t;
        auto fail = [&] {
            used_ = before;
            carried_.clear();
            return false;
        };
        std::vector<SlpOperand> values;
        for (VReg r : c.bundles[0].latches) {
            const Instruction* d = inBlock(r);
            if (!d) {
                why = "a latch value defined outside the latch";
                return fail();
            }
            // After the op that computes the lane, not the copy the phi reads: the latch's
            // copies into the phis come at the block's end in an order of their own (an
            // unrolled reduction's in REVERSE lane order), and they go with the bundle. Placed
            // after them, eight accumulators' trees would run last lane first, each pass reading
            // its two cache lines high one first -- dsdot 15% slower from DRAM.
            const Instruction* op = inBlock(valueRoot(r, t.elem));
            t.emitAt = std::max(t.emitAt, pos_.at(op ? op : d) + 1);
            SlpOperand o;
            o.v = r;
            values.push_back(o);
        }
        carried_ = {c.bundles[0].phis};
        t.root = node(t, values, why, 0);
        carried_.clear();
        if (t.root < 0) return fail();
        c.bundles[0].root = t.root;
        if (t.nodes[static_cast<size_t>(t.root)].kind != SlpNodeKind::Op) {
            why = "latch values no op computes lane by lane";
            return fail();
        }
        if (std::none_of(t.nodes.begin(), t.nodes.end(), [](const SlpNode& n) { return n.kind == SlpNodeKind::Carried; })) {
            why = "a tree that does not read its accumulators";
            return fail();
        }
        if (!pays(t, 0, 0, why)) return fail();
        if (!claimLanes(c, inLoop, exit, exitShared, false, false, why)) return fail();
        return true;
    }

    // The lanes c's graph computes, claimed (any number of bundles and store runs): each one read
    // only by the graph, its runs' stores, the phis (a latch value), copies in the loop that only
    // it reads, or beyond the loop by a phi or a latch value, which `c.outside` records for an
    // extract -- on its edge for a phi of `exit`, else at the exit, which then must be the loop's
    // alone (not `exitShared`). A phi lane other code in the loop reads is `c.loopReads` with
    // `phiLoopReads` (extracted after the header's phis: what the scalar read is, a value from
    // before the graph runs), else a decline. Then the cost again with the loads other code shares
    // kept, and the memory order: every load moves to emitAt, and with `checkedPairs` a base pair
    // that may meet is a runtime check in t.pairs rather than a decline.
    bool claimLanes(CarriedTree& c, const std::unordered_set<const BasicBlock*>& inLoop, const BasicBlock* exit,
                    bool exitShared, bool phiLoopReads, bool checkedPairs, std::string& why) {
        SlpTree& t = c.t;
        // Through copies of the lane's own register class (a one-element tree's, or a loop
        // body's 8-byte f64 / i64 lanes).
        auto elemFor = [&](VReg u) {
            return InstrAccess::isXmmVirtual(u, &fn_) == t.elem.fp ? t.elem : SlpElem{!t.elem.fp, 8};
        };
        std::unordered_set<VReg> phis;
        for (const CarriedBundle& b : c.bundles) phis.insert(b.phis.begin(), b.phis.end());
        std::unordered_set<VReg> computed;
        std::unordered_set<const Instruction*> members;
        for (const SlpNode& n : t.nodes)
            for (const Instruction* d : replacedBy(n)) {
                members.insert(d);
                if (d->rd != NO_REG) computed.insert(d->rd);   // a Cmp's compares define flags only
            }
        for (const StoreRun& r : c.runs) members.insert(r.stores.begin(), r.stores.end());
        // A lane by its vreg -- a phi, a latch value or its root's def -- as (bundle, lane, phi).
        std::unordered_map<VReg, CarriedTree::Outside> laneOf;
        for (size_t b = 0; b < c.bundles.size(); ++b) {
            const CarriedBundle& cb = c.bundles[b];
            const std::vector<const Instruction*>* rootLanes = valueLanes(t.nodes[static_cast<size_t>(cb.root)]);
            for (size_t l = 0; l < cb.phis.size(); ++l) {
                const int bi = static_cast<int>(b), li = static_cast<int>(l);
                laneOf[cb.phis[l]] = {cb.phis[l], bi, li, true};
                laneOf[cb.latches[l]] = {cb.latches[l], bi, li, false};
                if (rootLanes) laneOf[(*rootLanes)[l]->rd] = {(*rootLanes)[l]->rd, bi, li, false};
            }
        }
        std::map<VReg, CarriedTree::Outside> outside, loopReads;
        std::unordered_set<const Instruction*> dead(members);
        // A Load leaf's lanes other loop code reads too stay (one x element in several rows'
        // dots): the tree loads its own vector, the scalar load serves the rest.
        std::unordered_set<const Instruction*> leafLoads;
        for (const SlpNode& n : t.nodes)
            if (n.kind == SlpNodeKind::Load) leafLoads.insert(n.lanes.begin(), n.lanes.end());
        std::vector<VReg> sharedReads;
        std::unordered_set<const Instruction*> loopCode;
        for (const BasicBlock* b : allBlocks())
            if (inLoop.count(b))
                for (const Instruction& in : b->instructions) loopCode.insert(&in);
        for (const BasicBlock* b : allBlocks()) {
            const bool loop = inLoop.count(b) != 0;
            for (const Instruction& in : b->instructions) {
                if (members.count(&in)) continue;
                if (in.op == OpRegistry::PHI && phis.count(in.rd)) {   // reads a latch value
                    dead.insert(&in);
                    continue;
                }
                VRegList uses;
                InstrAccess::getUses(in, uses);
                for (VReg u : uses) {
                    const VReg r = valueRoot(u, elemFor(u));
                    if (!phis.count(r) && !computed.count(r)) continue;
                    if (!loop) {
                        auto it = laneOf.find(u);
                        if (it == laneOf.end()) {
                            // Through a copy made beyond the loop: that copy reads the lane itself.
                            if (!loopCode.count(defInstrOf(defIns_, u))) continue;
                            why = "a lane read beyond the loop through a copy in it (" + renderInstr(in) + ")";
                            return false;
                        }
                        if (exitShared && !(in.op == OpRegistry::PHI && b == exit)) {
                            why = "a lane read beyond an exit other blocks enter too (" + renderInstr(in) + ")";
                            return false;
                        }
                        outside[u] = it->second;
                        continue;
                    }
                    // A copy in the loop is the tree's: each of its readers is checked here too.
                    if (isRegToRegMove(in.op) && in.rd != NO_REG) {
                        dead.insert(&in);
                        continue;
                    }
                    if (leafLoads.count(defInstrOf(defIns_, r))) {
                        sharedReads.push_back(u);
                        continue;
                    }
                    if (phiLoopReads && phis.count(r)) {
                        CarriedTree::Outside o = laneOf.at(r);
                        o.v = u;
                        loopReads[u] = o;
                        continue;
                    }
                    why = "a lane read in the loop outside the tree (" + renderInstr(in) + ")";
                    return false;
                }
            }
        }
        // The graph's own splats and gathers read scalars too: a Load leaf's lane (eight rows'
        // dots splat each element of the one x vector) is a shared read, any other lane a decline.
        for (const SlpNode& n : t.nodes)
            for (VReg u : scalarReads(n)) {
                const VReg r = valueRoot(u, elemFor(u));
                if (!phis.count(r) && !computed.count(r)) continue;
                if (leafLoads.count(defInstrOf(defIns_, r))) {
                    sharedReads.push_back(u);
                    continue;
                }
                why = "a lane the graph's own splat or gather reads (v" + std::to_string(static_cast<int>(u.num())) + ")";
                return false;
            }
        // The shared loads, and the copies from them the other readers reach them through, stay:
        // not replaced, so the cost is taken again without them.
        std::unordered_set<const Instruction*> kept;
        for (VReg v : sharedReads)
            for (const Instruction* d = defInstrOf(defIns_, v); d; ) {
                dead.erase(d);
                if (leafLoads.count(d)) {
                    kept.insert(d);
                    break;
                }
                const VReg s = laneCopySource(fn_, *d, elemFor(v));
                d = s == NO_REG ? nullptr : defInstrOf(defIns_, s);
            }
        // Scalar: the run stores; vector: one store a run, and an extract a phi lane read elsewhere.
        int scalar = -static_cast<int>(kept.size()), vector = 0;
        for (const StoreRun& r : c.runs) {
            scalar += static_cast<int>(r.stores.size());
            ++vector;
        }
        vector += static_cast<int>(loopReads.size());
        if (!pays(t, scalar, vector, why)) {
            if (!kept.empty()) why += ", its shared loads kept";
            return false;
        }
        std::unordered_set<const Instruction*> seeds;
        for (const StoreRun& r : c.runs) seeds.insert(r.stores.begin(), r.stores.end());
        if (!loadsMayMove(t, seeds, why) || !storesMayMove(t, seeds, "graph", why)) return false;   // stores move to emitAt too
        if (!checkedPairs && !unchecked(t, why)) return false;
        for (const auto& [v, o] : outside) c.outside.push_back(o);
        for (const auto& [v, o] : loopReads) c.loopReads.push_back(o);
        c.dead = std::move(dead);
        c.dead.insert(seeds.begin(), seeds.end());
        return true;
    }

    // A value through its copies: FP register moves, or an integer `mov` / COPY at least as
    // wide as the lane. Only through virtual registers: a physical one is no SSA value, and its
    // def-map entry is some other def of it -- four `out()` results read from RAX after four
    // `#asm` blocks rooted at the function's return value and stored as one splat.
    VReg valueRoot(VReg v, SlpElem e) const {
        return InstrAccess::traceSsaOriginVia(v, [&](VReg r) { return defInstrOf(defIns_, r); },
                                              [&](const Instruction& d) { return laneCopySource(fn_, d, e); });
    }

    // valueRoot's step: the virtual register `d` copies a lane's value from, or NO_REG --
    // InstrAccess::fpCopySource, or an integer move at least the lane's width (a lane reads
    // no more than its bytes, so a wider move is the same lane value).
    static VReg laneCopySource(const Function& fn, const Instruction& d, SlpElem e) {
        VReg s = InstrAccess::fpCopySource(fn, d);
        if (s == NO_REG && !e.fp && (d.op == Op::MOV_RR || d.op == Op::COPY) && (d.size == 0 || d.size >= e.bytes))
            s = d.rs1;
        return s != NO_REG && x64::isVirtualReg(s) ? s : NO_REG;
    }

    // The access a lane operand loads from, if it is one: a fused op's memory operand, or a
    // value an element load in the block defines.
    const Instruction* loadOf(const SlpOperand& o, SlpElem e) const {
        if (o.mem) return o.mem;
        const Instruction* d = o.v != NO_REG ? inBlock(o.v) : nullptr;
        return d && laneLoad(*d, e) ? d : nullptr;
    }

    const Instruction* inBlock(VReg v) const {
        const Instruction* d = defInstrOf(defIns_, v);
        return d && pos_.count(d) ? d : nullptr;
    }

    // How alike two operand bundles' first lanes are, for a commutative op's reorder.
    int likeness(const SlpOperand& x, const SlpOperand& y, SlpElem e) const {
        if (x.isImm || y.isImm) return x.isImm && y.isImm && x.imm == y.imm ? 3 : 0;
        if (!x.mem && !y.mem && x.v == y.v) return 3;
        const Instruction* lx = loadOf(x, e);
        const Instruction* ly = loadOf(y, e);
        if (lx && ly) return sameStream(slpAddr(*lx, defIns_), slpAddr(*ly, defIns_)) ? 2 : 0;
        if (lx || ly || x.mem || y.mem) return 0;
        const Instruction* dx = inBlock(x.v);
        const Instruction* dy = inBlock(y.v);
        return dx && dy && (dx->op == dy->op || alternates(dx->op, dy->op)) ? 1 : 0;
    }

    // An FP add beside a subtract of one width: lanes of one packed add (SlpNode::negated).
    static bool alternates(Op x, Op y) {
        static const bool on = kSlpAlternate.asBool();
        return on && ((x == Op::ADDSD_RR && y == Op::SUBSD_RR) || (x == Op::SUBSD_RR && y == Op::ADDSD_RR) ||
                      (x == Op::ADDSS_RR && y == Op::SUBSS_RR) || (x == Op::SUBSS_RR && y == Op::ADDSS_RR));
    }

    // A lane's def read as one op: its packed form at the lane width, and its two operands.
    // False with the reason for a def no tree widens.
    bool laneOp(const Instruction& d, SlpElem e, Op& packed, SlpOperand& a, SlpOperand& b, std::string& why) const {
        if (e.fp) {
            if (!slpFpOp(d.op, e)) {
                why = "a lane op with no packed form here (" + renderInstr(d) + ")";
                return false;
            }
            packed = packedOf(d.op);
            a.v = d.rs1;
            b.v = d.rs2;
            return true;
        }
        // A shift's count is its own immediate, the node's (`imm`), not an operand node.
        if (const Op sh = packedShiftImmOf(d.op, e.bytes); sh != OpRegistry::NOP && d.size == e.bytes) {
            packed = sh;
            a.v = d.rs1;
            b.isImm = true;
            b.imm = d.imm;
            return true;
        }
        const Op rr = slpIntRR(d.op);
        packed = rr == OpRegistry::NOP ? OpRegistry::NOP : slpIntPacked(rr, e.bytes);
        if (packed == OpRegistry::NOP || d.size != e.bytes) {
            why = "an integer lane op with no packed form at " + std::to_string(e.bytes) + " bytes (" +
                  renderInstr(d) + ")";
            return false;
        }
        a.v = d.rs1;
        if (d.op == rr) {
            b.v = d.rs2;
        } else if (isMemLoad(d.op) || memBasePos(d.op) == MemBasePos::Rs2) {
            b.mem = &d;                                  // `op r, [m]`: the fused load
        } else {
            b.isImm = true;                              // `op r, imm`
            b.imm = d.imm;
        }
        return true;
    }

    int node(SlpTree& t, std::vector<SlpOperand> lanes, std::string& why, int depth) {
        return node(t, std::move(lanes), why, depth, t.elem);
    }

    // The node of `lanes`, elements `e`: the tree's, or a node's own (a select's compare reads f64
    // lanes in a graph of i64 ones).
    int node(SlpTree& t, std::vector<SlpOperand> lanes, std::string& why, int depth, SlpElem e) {
        const int i = nodeOf(t, std::move(lanes), why, depth, e);
        if (i >= 0 && !(e == t.elem) && !t.nodes[static_cast<size_t>(i)].elem) t.nodes[static_cast<size_t>(i)].elem = e;
        return i;
    }

    int nodeOf(SlpTree& t, std::vector<SlpOperand> lanes, std::string& why, int depth, SlpElem e) {
        if (depth > 32) {
            why = "a tree deeper than 32";
            return -1;
        }
        // A recorded vector's lanes in order: that vector, whatever computed it (SLP v2's Lanes
        // node -- a lane extracted from a vector is not repacked into another). All of them at
        // its own width; or one half of them, read at 16 bytes. Asked of the values AS GIVEN: an
        // extracted lane ends in a register copy (`movsd lane, <shuffle>`), which valueRoot
        // below would walk past the lane it records.
        const bool allValues = std::all_of(lanes.begin(), lanes.end(),
                                           [](const SlpOperand& o) { return o.v != NO_REG && !o.mem && !o.isImm; });
        if (allValues && origins_) {
            std::vector<VReg> given;
            for (const SlpOperand& o : lanes) given.push_back(o.v);
            int base = 0;
            const SlpLaneOrigin* src = nullptr;
            if (const VReg v = recordedLanesOf(fn_, given, e, *origins_, defIns_, where_, base, src); v != NO_REG) {
                // A half of a zmm is a ymm; of a ymm or an xmm, read at 16 bytes.
                const bool whole = static_cast<int>(given.size()) == src->count && src->width == t.width;
                const bool half = static_cast<int>(given.size()) < src->count &&
                                  t.width == (src->width == kZmmBytes ? kYmmBytes : kXmmBytes);
                if (whole || half) {
                    SlpNode n{SlpNodeKind::Lanes, {}, v, base, -1, -1};
                    n.fromWidth = src->width;
                    t.nodes.push_back(n);
                    return static_cast<int>(t.nodes.size() - 1);
                }
            }
            if (const int c = transposeOf(t, given, e); c >= 0) return c;
        }
        for (SlpOperand& o : lanes)
            if (o.v != NO_REG) o.v = valueRoot(o.v, e);
        const size_t vf = lanes.size();
        // A bundle's own carried phis: each lane its own phi, in lane order -- one Carried node,
        // the bundle in its imm (one node however many readers: existing).
        for (size_t bi = 0; bi < carried_.size(); ++bi) {
            const std::vector<VReg>& cb = carried_[bi];
            const bool any = std::any_of(lanes.begin(), lanes.end(), [&](const SlpOperand& o) {
                return o.v != NO_REG && std::find(cb.begin(), cb.end(), o.v) != cb.end();
            });
            if (!any) continue;
            for (size_t l = 0; l < vf; ++l)
                if (l >= cb.size() || lanes[l].v != cb[l]) {
                    why = "an accumulator read in another lane's place";
                    return -1;
                }
            for (size_t k = 0; k < t.nodes.size(); ++k)
                if (t.nodes[k].kind == SlpNodeKind::Carried && t.nodes[k].imm == static_cast<int64_t>(bi))
                    return static_cast<int>(k);
            t.nodes.push_back({SlpNodeKind::Carried, {}, NO_REG, static_cast<int64_t>(bi), -1, -1});
            return static_cast<int>(t.nodes.size() - 1);
        }
        std::vector<VReg> vals;
        if (allValues)
            for (const SlpOperand& o : lanes) vals.push_back(o.v);
        // An immediate in every lane: one constant (lanes of different ones are not a splat).
        if (std::any_of(lanes.begin(), lanes.end(), [](const SlpOperand& o) { return o.isImm; })) {
            for (const SlpOperand& o : lanes)
                if (!o.isImm || o.imm != lanes[0].imm) {
                    why = "lanes of different immediates";
                    return -1;
                }
            SlpNode n{SlpNodeKind::Const, {}, NO_REG, lanes[0].imm, -1, -1};
            t.nodes.push_back(n);
            return static_cast<int>(t.nodes.size() - 1);
        }
        const bool anyMem = std::any_of(lanes.begin(), lanes.end(), [](const SlpOperand& o) { return o.mem; });
        // One loaded double or float in every lane: broadcast from its address where the ISA has
        // that (no xmm form of vbroadcastsd), not loaded and then shuffled.
        const Instruction* splatLoad = !anyMem && e.fp && (t.width >= kYmmBytes || e.bytes == 4) ? loadOf(lanes[0], e) : nullptr;
        if (splatLoad && isPlainFpMove(splatLoad->op) && std::holds_alternative<RegAddr>(memOperand(*splatLoad)) &&
            std::all_of(lanes.begin(), lanes.end(), [&](const SlpOperand& o) { return o.v == lanes[0].v; })) {
            const std::vector<const Instruction*> each(vf, splatLoad);
            for (size_t i = 0; i < t.nodes.size(); ++i)
                if (t.nodes[i].kind == SlpNodeKind::SplatLoad && t.nodes[i].lanes == each) return static_cast<int>(i);
            t.nodes.push_back({SlpNodeKind::SplatLoad, each, NO_REG, 0, -1, -1});
            return static_cast<int>(t.nodes.size() - 1);
        }
        if (!anyMem && std::all_of(lanes.begin(), lanes.end(), [&](const SlpOperand& o) { return o.v == lanes[0].v; })) {
            SlpNode n{SlpNodeKind::Splat, {}, lanes[0].v, 0, -1, -1};
            t.nodes.push_back(n);
            return static_cast<int>(t.nodes.size() - 1);
        }
        // Lanes of one constant's bits, each its own register (an accumulator's zeros, one
        // per lane): that constant in every lane, not a gather of the registers.
        if (allValues) {
            int64_t bits = 0, lb = 0;
            bool same = constantBits(vals[0], defIns_, e.bytes == 8, bits);
            for (size_t l = 1; l < vf && same; ++l) same = constantBits(vals[l], defIns_, e.bytes == 8, lb) && lb == bits;
            if (same) {
                t.nodes.push_back({SlpNodeKind::Const, {}, NO_REG, bits, -1, -1});
                return static_cast<int>(t.nodes.size() - 1);
            }
        }
        // Loads: each lane a fused op's memory operand or an element load of the block.
        std::vector<const Instruction*> loads;
        for (const SlpOperand& o : lanes) loads.push_back(loadOf(o, e));
        const bool allLoads = std::all_of(loads.begin(), loads.end(), [](const Instruction* l) { return l; });
        if (anyMem && !allLoads) {
            why = "a fused load in some lanes beside other operands";
            return -1;
        }
        if (allLoads) {
            size_t breaks = 0;
            const LoadShape shape = loadShape(loads, e.bytes, breaks);
            if (shape == LoadShape::Scattered && !anyMem)
                if (const int p = permutedLoads(t, loads, e); p >= 0) return p;
            if (shape == LoadShape::Streams || shape == LoadShape::Scattered)
                if (const int g = gatherLoad(t, lanes, loads, e); g >= 0) return g;
            if (shape == LoadShape::Streams)
                return gather(t, lanes, e, "loads of different streams (" + renderInstr(*loads[breaks]) + ")", why);
            if (shape == LoadShape::Scattered)
                return gather(t, lanes, e, "loads at no consecutive addresses (" + renderInstr(*loads[0]) + ")", why);
            const bool same = shape == LoadShape::Same;
            if (!anyMem)
                if (const int built = existing(t, loads); built >= 0) return built;
            for (size_t l = 0; l < vf; ++l) {
                if (lanes[l].mem) continue;               // the fused op is its own lane's op
                if (used_.count(loads[l]) && !loadedBy(t, loads[l])) {
                    why = "a load another node holds (" + renderInstr(*loads[l]) + ")";
                    return -1;
                }
                used_.insert(loads[l]);
            }
            t.nodes.push_back({same ? SlpNodeKind::SplatLoad : SlpNodeKind::Load, loads, NO_REG, 0, -1, -1});
            return static_cast<int>(t.nodes.size() - 1);
        }
        std::vector<const Instruction*> defs;
        for (const SlpOperand& o : lanes) defs.push_back(inBlock(o.v));
        if (std::all_of(defs.begin(), defs.end(), [](const Instruction* d) { return d; })) {
            if (const int built = existing(t, defs); built >= 0) return built;
            if (const int p = permutedNode(t, defs, e); p >= 0) return p;
        }
        // Loads of another block, each a lane: a GatherLoad where they may load again here.
        if (std::none_of(defs.begin(), defs.end(), [](const Instruction* d) { return d; })) {
            std::vector<const Instruction*> outside;
            for (const SlpOperand& o : lanes) outside.push_back(o.v != NO_REG ? defInstrOf(defIns_, o.v) : nullptr);
            if (const int g = gatherLoad(t, lanes, outside, e); g >= 0) return g;
        }
        for (size_t l = 0; l < vf; ++l) {
            const Instruction* d = defs[l];
            if (!d || used_.count(d))
                return gather(t, lanes, e, std::string("lane values from outside the block or another node (v") +
                                            std::to_string(static_cast<int>(lanes[l].v.num())) + ")", why);
        }
        if (e.fp && e.bytes == 8 &&
            std::all_of(defs.begin(), defs.end(), [](const Instruction* d) { return d->op == Op::CVTSS2SD_RR; }))
            return widen(t, lanes, defs, why);
        // (A mask of lanes under a dword: select builds none.)
        if (!e.fp && !narrowLanes(e) && isCmovccRR(defs[0]->op)) return select(t, defs, why, depth, e);
        std::vector<SlpOperand> as(vf), bs(vf);
        Op packed = OpRegistry::NOP;
        uint32_t subtracts = 0;   // the lanes that do, where the bundle mixes them with adds
        const bool mixed = std::any_of(defs.begin(), defs.end(),
                                       [&](const Instruction* d) { return alternates(d->op, defs[0]->op); });
        for (size_t l = 0; l < vf; ++l) {
            Op p = OpRegistry::NOP;
            std::string opWhy;
            if (!laneOp(*defs[l], e, p, as[l], bs[l], opWhy)) return gather(t, lanes, e, opWhy, why);
            if (mixed && (p == Op::VSUBPD_RR || p == Op::VSUBPS_RR)) {
                subtracts |= 1u << l;
                p = p == Op::VSUBPD_RR ? Op::VADDPD_RR : Op::VADDPS_RR;
            }
            if (l == 0) packed = p;
            else if (p != packed)
                return gather(t, lanes, e, "lanes of different ops (" + renderInstr(*defs[0]) + ", " +
                                            renderInstr(*defs[l]) + ")", why);
            // One packed add is fused or not as a whole; the scalar lanes would round apart.
            else if ((defs[l]->flags & FLAG_FP_UNFUSED) != (defs[0]->flags & FLAG_FP_UNFUSED))
                return gather(t, lanes, e, "lanes FP contraction treats apart (" + renderInstr(*defs[0]) + ", " +
                                            renderInstr(*defs[l]) + ")", why);
        }
        if (!slpOpAt(packed, t.width)) {
            why = "no 512-bit form of " + renderInstr(*defs[0]) + "'s packed op";
            return -1;
        }
        if (isPackedShiftImm(packed)) {   // one operand, one count every lane shifts by
            for (size_t l = 1; l < vf; ++l)
                if (bs[l].imm != bs[0].imm)
                    return gather(t, lanes, e, "lanes shifting by different counts (" + renderInstr(*defs[l]) + ")", why);
            for (const Instruction* d : defs) used_.insert(d);
            const int self = static_cast<int>(t.nodes.size());
            SlpNode n{SlpNodeKind::Op, defs, NO_REG, bs[0].imm, -1, -1};
            n.packed = packed;
            t.nodes.push_back(n);
            const int a = node(t, as, why, depth + 1, e);
            if (a < 0) return -1;
            t.nodes[self].a = a;
            return self;
        }
        // Each lane that commutes takes the operand order likest the first lane's: a subtracting
        // lane's (whose order is fixed) in a mixed bundle.
        size_t ref = 0;
        while (subtracts != 0 && !(subtracts >> ref & 1)) ++ref;
        for (size_t l = 0; l < vf; ++l)
            if (l != ref && commutative(e.fp ? defs[l]->op : slpIntRR(defs[l]->op)) &&
                likeness(as[ref], bs[l], e) + likeness(bs[ref], as[l], e) >
                    likeness(as[ref], as[l], e) + likeness(bs[ref], bs[l], e))
                std::swap(as[l], bs[l]);
        for (const Instruction* d : defs) used_.insert(d);
        const int self = static_cast<int>(t.nodes.size());
        SlpNode n{SlpNodeKind::Op, defs, NO_REG, 0, -1, -1};
        n.packed = packed;
        n.negated = subtracts;
        t.nodes.push_back(n);
        const int a = node(t, as, why, depth + 1, e);
        if (a < 0) return -1;
        const int b = node(t, bs, why, depth + 1, e);
        if (b < 0) return -1;
        t.nodes[self].a = a;
        t.nodes[self].b = b;
        return self;
    }

    // `defs`, VF CMOVcc of one condition, as a Select node over a Cmp node (LLVM's Select and
    // CmpInst entries): each lane's flags those of the compare right before it in the block -- one
    // form for every lane (a register `cmp`, `cmp r, imm` of one immediate, a `test r, r`, a
    // UCOMIS), read by nothing else between -- and a condition its mask states: an integer
    // equality or signed order (VPCMPEQ / VPCMPGT), any of the UCOMIS predicates (VCMPP).
    // At zmm the mask is a k register and the blend VBLENDMPD / VBLENDMPS (emitNodes).
    int select(SlpTree& t, const std::vector<const Instruction*>& defs, std::string& why, int depth, SlpElem e) {
        const size_t vf = defs.size();
        const Op cc = defs[0]->op;
        std::vector<const Instruction*> cmps;
        for (const Instruction* d : defs) {
            if (d->op != cc || d->size != e.bytes) {
                why = "selects of different conditions or widths (" + renderInstr(*defs[0]) + ", " + renderInstr(*d) + ")";
                return -1;
            }
            const Instruction* f = nullptr;   // the last flag writer before the CMOV
            for (size_t i = pos_.at(d); i-- > 0;) {
                const Instruction& x = blk_->instructions[i];
                if (InstrAccess::flagDefs(x, fn_) != 0) {
                    f = &x;
                    break;
                }
            }
            const bool form = f && (f->op == Op::CMP_RR || f->op == Op::CMP_RI || f->op == Op::UCOMISD_RR ||
                                    f->op == Op::UCOMISS_RR || (f->op == Op::TEST_RR && f->rs1 == f->rs2));
            if (!form || (!cmps.empty() && (f->op != cmps[0]->op || f->size != cmps[0]->size ||
                                            (f->op == Op::CMP_RI && f->imm != cmps[0]->imm)))) {
                why = "a select whose flags are no compare of one form (" + renderInstr(*d) + ")";
                return -1;
            }
            cmps.push_back(f);
        }
        const bool fpCmp = cmps[0]->op == Op::UCOMISD_RR || cmps[0]->op == Op::UCOMISS_RR;
        AvxPred pr;
        const bool states = fpCmp ? ucomisJccPredicate(cmovccToJcc(cc), pr)
                                  : cc == Op::CMOVE_RR || cc == Op::CMOVNE_RR || cc == Op::CMOVG_RR || cc == Op::CMOVLE_RR ||
                                        cc == Op::CMOVL_RR || cc == Op::CMOVGE_RR;
        if (!states) {
            why = "a select condition no lane mask states (" + renderInstr(*defs[0]) + ")";
            return -1;
        }
        // The compare's operands, at the compare's own element: an FP compare's lanes are the
        // other register file's in an integer graph.
        const SlpElem ce = fpCmp ? SlpElem{true, static_cast<uint8_t>(cmps[0]->op == Op::UCOMISD_RR ? 8 : 4)}
                                 : SlpElem{false, static_cast<uint8_t>(cmps[0]->size ? cmps[0]->size : 8)};
        if (ce.bytes != e.bytes) {
            why = "a select on a compare of another width (" + renderInstr(*cmps[0]) + ")";
            return -1;
        }
        std::vector<SlpOperand> ca(vf), cb(vf), va(vf), vb(vf);
        for (size_t l = 0; l < vf; ++l) {
            ca[l].v = cmps[l]->rs1;
            if (cmps[l]->op == Op::CMP_RI) {
                cb[l].isImm = true;
                cb[l].imm = cmps[l]->imm;
            } else if (cmps[l]->op == Op::TEST_RR) {
                cb[l].isImm = true;   // `test r, r`: r against 0
                cb[l].imm = 0;
            } else {
                cb[l].v = cmps[l]->rs2;
            }
            va[l].v = defs[l]->rs1;
            vb[l].v = defs[l]->rs2;
        }
        for (const Instruction* d : defs) used_.insert(d);
        for (const Instruction* c : cmps) used_.insert(c);
        const int cmpNode = static_cast<int>(t.nodes.size());
        SlpNode cn{SlpNodeKind::Cmp, cmps, NO_REG, 0, -1, -1};
        cn.packed = cmps[0]->op;
        t.nodes.push_back(cn);
        const int x = node(t, ca, why, depth + 1, ce);
        if (x < 0) return -1;
        const int y = node(t, cb, why, depth + 1, ce);
        if (y < 0) return -1;
        t.nodes[static_cast<size_t>(cmpNode)].a = x;
        t.nodes[static_cast<size_t>(cmpNode)].b = y;
        if (!(ce == t.elem)) t.nodes[static_cast<size_t>(cmpNode)].elem = ce;
        const int self = static_cast<int>(t.nodes.size());
        SlpNode sn{SlpNodeKind::Select, defs, NO_REG, static_cast<int64_t>(cc), -1, -1};
        sn.c = cmpNode;
        t.nodes.push_back(sn);
        const int a = node(t, va, why, depth + 1, e);
        if (a < 0) return -1;
        const int b = node(t, vb, why, depth + 1, e);
        if (b < 0) return -1;
        t.nodes[static_cast<size_t>(self)].a = a;
        t.nodes[static_cast<size_t>(self)].b = b;
        return self;
    }

    // The lanes `given` as a Transpose node, or -1: lane l is lane k of recorded vector l, the
    // same k for every lane, the vectors distinct, each with as many lanes as the bundle at the
    // tree's width and recorded in a block dominating this one (a reduction of four accumulators
    // read column by column: `v4set(s00[k], s10[k], s20[k], s30[k])`). One node per column.
    int transposeOf(SlpTree& t, const std::vector<VReg>& given, SlpElem e) {
        static const bool on = kSlpTranspose.asBool();
        const size_t vf = given.size();
        if (!on || vf < 2 || static_cast<int>(vf) * e.bytes != t.width) return -1;
        std::vector<VReg> vecs;
        int k = -1;
        for (VReg g : given) {
            const SlpLaneOrigin* o = laneOriginOf(fn_, g, *origins_, defIns_);
            if (!o || !(o->e == e) || o->width != t.width || o->count != static_cast<int>(vf) ||
                !DominanceAnalysis::dominates(o->where, where_))
                return -1;
            if (k >= 0 && o->lane != k) return -1;
            k = o->lane;
            if (std::find(vecs.begin(), vecs.end(), o->vec) != vecs.end()) return -1;
            vecs.push_back(o->vec);
        }
        std::vector<SlpShuffleStep> steps;
        if (!transposeSteps(vf, k, e.bytes, t.width, steps)) return -1;
        for (size_t i = 0; i < t.nodes.size(); ++i)
            if (t.nodes[i].kind == SlpNodeKind::Transpose && t.nodes[i].imm == k && t.nodes[i].values == vecs)
                return static_cast<int>(i);
        SlpNode n{SlpNodeKind::Transpose, {}, NO_REG, k, -1, -1};
        n.values = std::move(vecs);
        n.fromWidth = t.width;
        t.nodes.push_back(std::move(n));
        return static_cast<int>(t.nodes.size() - 1);
    }

    // How a bundle of loads lies: one stream with every lane at one address (a splat) or each
    // `step` bytes past the one before (one vector load); else a different stream at lane
    // `breaks`, or scattered.
    enum class LoadShape { Consecutive, Same, Streams, Scattered };
    LoadShape loadShape(const std::vector<const Instruction*>& loads, int64_t step, size_t& breaks) const {
        const SlpAddr a0 = slpAddr(*loads[0], defIns_);
        bool same = true, consecutive = true;
        for (size_t l = 0; l < loads.size(); ++l) {
            const SlpAddr al = slpAddr(*loads[l], defIns_);
            if (!sameStream(a0, al)) {
                breaks = l;
                return LoadShape::Streams;
            }
            same = same && al.disp == a0.disp;
            consecutive = consecutive && al.disp == a0.disp + static_cast<int64_t>(l) * step;
        }
        breaks = 0;
        return same ? LoadShape::Same : consecutive ? LoadShape::Consecutive : LoadShape::Scattered;
    }

    // The node already built of exactly these scalars, lane for lane, or -1: an operand two
    // nodes read (`abs(a) = max(a, 0 - a)` reads `a` twice; `x * x` both sides) is one node
    // read twice, LLVM's SLP reusing a tree entry. The tree becomes a DAG; emitNodes emits each
    // node once.
    static int existing(const SlpTree& t, const std::vector<const Instruction*>& lanes) {
        for (size_t i = 0; i < t.nodes.size(); ++i)
            if (const auto* v = valueLanes(t.nodes[i]); v && *v == lanes) return static_cast<int>(i);
        return -1;
    }

    // Whether a node of this tree reads `load`'s address already: another may read it again (the
    // overlapping pairs of a cross product), both vector loads where the scalar one was. One
    // another tree holds may be gone when this one is emitted.
    static bool loadedBy(const SlpTree& t, const Instruction* load) {
        static const bool on = kSlpPermute.asBool();
        return on && std::any_of(t.nodes.begin(), t.nodes.end(), [&](const SlpNode& n) {
            return readsMemory(n.kind) && std::find(n.lanes.begin(), n.lanes.end(), load) != n.lanes.end();
        });
    }

    // `lanes`, each some lane of one node already built, as that node shuffled, or -1. (The node
    // is never one still being built above this bundle: of its lanes, the first in the block has
    // no operand computed from another.)
    int permutedNode(SlpTree& t, const std::vector<const Instruction*>& lanes, SlpElem e) {
        static const bool on = kSlpPermute.asBool();
        if (!on) return -1;
        for (size_t i = 0; i < t.nodes.size(); ++i) {
            const auto* v = valueLanes(t.nodes[i]);
            if (!v || !(elemOf(t, t.nodes[i]) == e)) continue;
            std::vector<int> order;
            for (const Instruction* d : lanes) {
                const auto at = std::find(v->begin(), v->end(), d);
                if (at == v->end()) break;
                order.push_back(static_cast<int>(at - v->begin()));
            }
            if (order.size() == lanes.size()) return permute(t, static_cast<int>(i), order, e);
        }
        return -1;
    }

    // `loads`, one stream's elements in some order: a Load node's lanes shuffled -- one already
    // built, or, where they are VF neighbours each read once, their own. -1 for any others.
    int permutedLoads(SlpTree& t, const std::vector<const Instruction*>& loads, SlpElem e) {
        if (const int p = permutedNode(t, loads, e); p >= 0) return p;
        static const bool on = kSlpPermute.asBool();
        if (!on || std::any_of(loads.begin(), loads.end(),
                               [&](const Instruction* l) { return used_.count(l) && !loadedBy(t, l); }))
            return -1;
        std::vector<const Instruction*> sorted = loads;
        std::sort(sorted.begin(), sorted.end(), [&](const Instruction* x, const Instruction* y) {
            return slpAddr(*x, defIns_).disp < slpAddr(*y, defIns_).disp;
        });
        size_t breaks = 0;
        if (loadShape(sorted, e.bytes, breaks) != LoadShape::Consecutive) return -1;
        std::vector<int> order;
        for (const Instruction* l : loads)
            order.push_back(static_cast<int>(std::find(sorted.begin(), sorted.end(), l) - sorted.begin()));
        Op op;
        int64_t imm;
        if (!permuteStep(order, e, t.width, op, imm)) return -1;
        used_.insert(sorted.begin(), sorted.end());
        t.nodes.push_back({SlpNodeKind::Load, sorted, NO_REG, 0, -1, -1});
        if (!(e == t.elem)) t.nodes.back().elem = e;
        return permute(t, static_cast<int>(t.nodes.size() - 1), order, e);
    }

    // Node `from`'s lanes in `order` as a Permute node, one for each order, or -1 where no one
    // shuffle makes it.
    static int permute(SlpTree& t, int from, const std::vector<int>& order, SlpElem e) {
        Op op;
        int64_t imm;
        if (!permuteStep(order, e, t.width, op, imm)) return -1;
        for (size_t i = 0; i < t.nodes.size(); ++i)
            if (t.nodes[i].kind == SlpNodeKind::Permute && t.nodes[i].a == from && t.nodes[i].order == order)
                return static_cast<int>(i);
        SlpNode n{SlpNodeKind::Permute, {}, NO_REG, 0, from, -1};
        n.order = order;
        t.nodes.push_back(std::move(n));
        return static_cast<int>(t.nodes.size() - 1);
    }

    // `cvts`, each a CVTSS2SD of a float load, as one WidenLoad: the loads one stream at
    // consecutive 4-byte addresses, each read by its conversion alone (the tree's members
    // check sees to that). At a ymm or a zmm, the floats half its width (`vcvtps2pd ymm, xmm`,
    // `vcvtps2pd zmm, ymm`); an xmm's two would be an 8-byte load, not built.
    int widen(SlpTree& t, const std::vector<SlpOperand>& lanes, const std::vector<const Instruction*>& cvts,
              std::string& why) {
        const SlpElem d64{true, 8};
        if (t.width < kYmmBytes || !slpOpAt(Op::VCVTPS2PD_RR, t.width))
            return gather(t, lanes, d64, "a widening bundle at " + std::to_string(t.width) + " bytes (vcvtps2pd from an xmm or a ymm)", why);
        const SlpElem f{true, 4};
        std::vector<const Instruction*> loads;
        for (const Instruction* c : cvts) {
            SlpOperand o;
            o.v = valueRoot(c->rs1, f);
            const Instruction* ld = loadOf(o, f);
            if (!ld || used_.count(ld))
                return gather(t, lanes, d64, "a widened lane that is not a float load (" + renderInstr(*c) + ")", why);
            loads.push_back(ld);
        }
        size_t breaks = 0;
        if (loadShape(loads, f.bytes, breaks) != LoadShape::Consecutive)
            return gather(t, lanes, d64, "widened floats at no consecutive addresses (" + renderInstr(*loads[breaks]) + ")", why);
        for (const Instruction* d : loads) used_.insert(d);
        for (const Instruction* d : cvts) used_.insert(d);
        SlpNode n{SlpNodeKind::WidenLoad, loads, NO_REG, 0, -1, -1};
        n.widened = cvts;
        t.nodes.push_back(std::move(n));
        return static_cast<int>(t.nodes.size() - 1);
    }

    // The lanes' values packed into one vector (SlpNodeKind::Gather), where no other node makes
    // one of them: each a register of the lanes' class -- a fused op's memory operand has no
    // value to pack, and is `reason` as a decline. The defs stay; the cost counts the packing.
    // Lanes under a dword are not packed: an insert each would cost more than any tree saves.
    int gather(SlpTree& t, const std::vector<SlpOperand>& lanes, SlpElem e, const std::string& reason, std::string& why) {
        static const bool on = kSlpGather.asBool();
        if (!on || narrowLanes(e)) {
            why = reason;
            return -1;
        }
        std::vector<VReg> vals;
        for (const SlpOperand& o : lanes) {
            if (o.mem || o.isImm || o.v == NO_REG || InstrAccess::isXmmVirtual(o.v, &fn_) != e.fp) {
                why = reason;
                return -1;
            }
            vals.push_back(o.v);
        }
        SlpNode n{SlpNodeKind::Gather, {}, NO_REG, 0, -1, -1};
        n.values = std::move(vals);
        n.gathered = reason;
        n.atEntry = loopDefs_ && std::none_of(n.values.begin(), n.values.end(), [&](VReg v) { return loopDefs_->count(v) != 0; });
        t.nodes.push_back(std::move(n));
        return static_cast<int>(t.nodes.size() - 1);
    }

    // `lanes`, scalar double loads of no one stream (in this block, or values defined in another:
    // `loads`), as a GatherLoad node when a lane-user tree is built (settleLoads_), else -1.
    int gatherLoad(SlpTree& t, const std::vector<SlpOperand>& lanes, const std::vector<const Instruction*>& loads,
                   SlpElem e) {
        static const bool on = kSlpTranspose.asBool();
        if (!on || !settleLoads_ || !e.fp || e.bytes != 8) return -1;
        for (size_t l = 0; l < lanes.size(); ++l)
            if (lanes[l].mem || !loads[l] || loads[l]->op != Op::MOVSD_RM || !std::holds_alternative<RegAddr>(memOperand(*loads[l])))
                return -1;
        for (size_t i = 0; i < t.nodes.size(); ++i)
            if (t.nodes[i].kind == SlpNodeKind::GatherLoad && t.nodes[i].lanes == loads) return static_cast<int>(i);
        t.nodes.push_back({SlpNodeKind::GatherLoad, loads, NO_REG, 0, -1, -1});
        return static_cast<int>(t.nodes.size() - 1);
    }

    // A GatherLoad's instructions at W bytes: a load a lane (vmovsd, vmovhpd), then the joins.
    static int gatherLoadOps(uint8_t W) {
        return W / 8 + (W == kYmmBytes ? 1 : W == kZmmBytes ? 3 : 0);
    }

    // Whether every GatherLoad lane reads at `t.emitAt` what its scalar load read: no call, side
    // effect or write that may meet it between the two, along this block back to the load's, the
    // way there one predecessor a block (a load in a dominating block reached through a branch).
    // A store of another base would need a check: no.
    bool gatherLoadsStay(const SlpTree& t, std::string& why) const {
        auto clean = [&](const BasicBlock& b, size_t from, size_t to, const Instruction& ld) {
            for (size_t i = from; i < to; ++i) {
                const Instruction& x = b.instructions[i];
                if (isJumpOp(x.op)) continue;   // a block's way out, on the path: it writes nothing
                if (fencesMove(x)) {
                    why = "a call or side effect between a gathered load and the tree (" + renderInstr(x) + ")";
                    return false;
                }
                if (isAggregateMemOp(x.op)) {
                    if (blockOpMeets(x, ld, why)) return false;
                    continue;
                }
                std::set<std::pair<VReg, VReg>> pairs;
                std::string w;
                if (writesMemory(x.op) && (mayMeet(x, ld, pairs, w) || !pairs.empty())) {
                    why = "a store between may meet a gathered load (" + renderInstr(x) + " ; " + renderInstr(ld) + ")";
                    return false;
                }
            }
            return true;
        };
        for (const SlpNode& n : t.nodes) {
            if (n.kind != SlpNodeKind::GatherLoad) continue;
            for (const Instruction* ld : n.lanes) {
                if (const auto it = pos_.find(ld); it != pos_.end()) {
                    if (!clean(*blk_, it->second + 1, t.emitAt, *ld)) return false;
                    continue;
                }
                if (!clean(*blk_, 0, t.emitAt, *ld)) return false;
                const CFGBlock* cur = where_;
                for (int depth = 0;; ++depth) {
                    if (depth > 16 || cur->predecessors.size() != 1) {
                        why = "a gathered load no single path reaches the tree from (" + renderInstr(*ld) + ")";
                        return false;
                    }
                    cur = cur->predecessors[0];
                    const auto& ins = cur->irBlock->instructions;
                    size_t at = 0;
                    while (at < ins.size() && &ins[at] != ld) ++at;
                    const bool here = at < ins.size();
                    if (!clean(*cur->irBlock, here ? at + 1 : 0, ins.size(), *ld)) return false;
                    if (here) break;
                }
            }
        }
        return true;
    }

    // The instructions packing a gather node takes (emitTree's): an integer lane's move into an
    // XMM each, the 4-byte lanes' VUNPCKLPS pairs, the VUNPCKLPD pairs, and the inserts of a ymm or zmm
    // -- each counted twice: every one runs on the one shuffle port, where the scalar ops a tree
    // replaces have three or four ALU ports. Measured (8 rounds, CPU 2, pinned, JIT, 2048
    // structs): an f64 tree with a gathered operand (3 shuffles) 115 vs 174 us, kept at either
    // weight; an i32 one (4 vmovd + 3 shuffles) 178 vs 157, +13%, which a weight of 1 took.
    static int gatherCost(const SlpTree& t, SlpElem e, size_t vf) {
        return 2 * gatherOps(t, e, vf);
    }
    static int gatherOps(const SlpTree& t, SlpElem e, size_t vf) {
        int n = e.fp ? 0 : static_cast<int>(vf);
        size_t v = vf;
        if (e.bytes == 4) {
            n += static_cast<int>(v / 2);
            v /= 2;
        }
        n += static_cast<int>(v / 2);   // the qword pairs, one xmm per 128-bit lane
        if (t.width == kYmmBytes) n += 1;   // one VINSERTF128
        if (t.width == kZmmBytes) n += 3;   // two VINSERTF128, one VINSERTF64X4
        return n;
    }

    // Whether a and b may name a common byte. Same stream: by displacement. Another base:
    // `pair` gets the two bases unless the types separate them.
    bool mayMeet(const Instruction& x, const Instruction& y, std::set<std::pair<VReg, VReg>>& pairs,
                 std::string& why) const {
        const uint8_t sx = x.size ? x.size : 8, sy = y.size ? y.size : 8;
        const SlpAddr ax = slpAddr(x, defIns_), ay = slpAddr(y, defIns_);
        if (sameStream(ax, ay)) return bytesOverlap(ax.disp, sx, ay.disp, sy);
        if (accessesSeparated(x, y)) return false;
        // A local buffer against another, or against a pointer no address of it reached: apart
        // without a check.
        {
            const auto findDef = [&](VReg v) { return defInstrOf(defIns_, v); };
            std::string frameWhy;
            if (frameAnswer(InstrAccess::traceAddrOrigin(x, findDef), x.size, InstrAccess::traceAddrOrigin(y, findDef),
                            y.size, frameWhy) == FrameAnswer::Apart) {
                CFG_DEBUG_PRINT("Slp", "%s %s: two accesses apart by the frame (%s; %s ; %s)\n", fn_.name.c_str(),
                                blk_->label.c_str(), frameWhy.c_str(), renderInstr(x).c_str(), renderInstr(y).c_str());
                return false;
            }
        }
        if (!ax.ok || !ay.ok || ax.base == NO_REG || ay.base == NO_REG || ax.base == ay.base) {
            why = "accesses of one base this order cannot tell apart (" + renderInstr(x) + ", " + renderInstr(y) + ")";
            return true;
        }
        const auto p = std::minmax(ax.base, ay.base);
        if (!checked_.count({p.first, p.second})) pairs.insert({p.first, p.second});
        return false;
    }

    bool build(const std::vector<const Instruction*>& seed, SlpTree& t, std::string& why) {
        const std::unordered_set<const Instruction*> before = used_;
        t.stores = seed;
        std::vector<SlpOperand> values;
        for (const Instruction* s : seed) {
            SlpOperand o;
            o.v = s->rs1;
            values.push_back(o);
            t.emitAt = std::max(t.emitAt, pos_.at(s));
        }
        t.root = node(t, values, why, 0);
        auto fail = [&] {
            used_ = before;
            return false;
        };
        if (t.root < 0) return fail();
        // Cost first: the scalar instructions it replaces against the vector ones it adds. It
        // reads only the tree, where the checks below walk the function: run after them, a
        // fully unrolled block's seed streams (96 stores, every window tried) paid a walk of
        // the whole function per rejected window, 1.3 s of SLP in one test's `main`.
        if (!pays(t, static_cast<int>(seed.size()), 1, why)) return fail();
        int kept = 0;
        if (!liveLanes(t, std::unordered_set<const Instruction*>(seed.begin(), seed.end()), kept, why)) return fail();
        if (narrowLanes(t.elem) && !t.live.empty()) {
            why = "a byte or word lane read past the tree (no extract of one)";
            return fail();
        }
        if ((!t.live.empty() || kept != 0) &&
            !pays(t, static_cast<int>(seed.size()) - kept, 1 + 2 * static_cast<int>(t.live.size()), why)) {
            if (!t.live.empty()) why += ", its lanes read past it extracted";
            if (kept != 0) why += ", its loads read before it kept";
            return fail();
        }
        // Memory order: every load the tree moves runs right after its last lane (loadAt), every
        // store at emitAt. A seed store after a load is the tree's own (`p.x = p.x + q.x`): the
        // vector store still follows the vector load. One before a load is the loop over the seeds
        // below.
        t.loadAt.assign(t.nodes.size(), t.emitAt);
        for (size_t i = 0; i < t.nodes.size(); ++i)
            if (readsMemory(t.nodes[i].kind)) {
                size_t at = 0;
                for (const Instruction* ld : t.nodes[i].lanes) at = std::max(at, pos_.at(ld) + 1);
                t.loadAt[i] = at;
            }
        const std::unordered_set<const Instruction*> seeds(seed.begin(), seed.end());
        if (!loadsMayMove(t, seeds, why) || !storesMayMove(t, seeds, "tree", why)) return fail();
        if (narrowLanes(t.elem) && !loadsForward(t, seeds, why)) return fail();
        return true;
    }

    // Whether no Load node reads bytes the block has just stored in smaller pieces: no one store
    // forwards to such a load, which waits for them all to reach the cache. Sixteen bytes stored
    // singly to a local and copied back took 38.5 cycles as a vector load and store, 16.5 as
    // bytes (P-core, 2026-12-23). Once a tree has packed those stores, one of them covers the
    // load. Asked of narrow lanes: a local of a few wider ones is registers by now.
    bool loadsForward(const SlpTree& t, const std::unordered_set<const Instruction*>& seeds, std::string& why) const {
        for (size_t n = 0; n < t.nodes.size(); ++n) {
            if (t.nodes[n].kind != SlpNodeKind::Load) continue;
            const SlpAddr load = slpAddr(*t.nodes[n].lanes.front(), defIns_);
            for (size_t i = t.loadAt[n]; i-- > 0; ) {
                const Instruction& x = blk_->instructions[i];
                if (!isMemStore(x.op) || seeds.count(&x)) continue;
                const SlpAddr st = slpAddr(x, defIns_);
                const uint8_t bytes = x.size ? x.size : 8;
                if (!sameStream(st, load) || !bytesOverlap(st.disp, bytes, load.disp, t.width)) continue;
                if (st.disp <= load.disp && st.disp + bytes >= load.disp + t.width) break;   // it forwards
                why = "a load of bytes just stored in smaller pieces (" + renderInstr(x) + ")";
                return false;
            }
        }
        return true;
    }

    // `vals`, lanes of the tree's element in order, as a tree of this block's code emitted at
    // `at` whose only readers are `consumers` (the phis a vector phi replaces): one edge of a
    // phi bundle (SLP v2's Phi node). False, with why, for a tree that costs more than the
    // scalars, has a lane read elsewhere, moves a load past what may write it, or needs a check.
    // A `cold` edge comes from a loop SLP versioned out, the scalar fallback a failed check runs:
    // its values may be gathered, and are not priced against the hot path's.
    bool buildValues(const std::vector<VReg>& vals, size_t at, const std::unordered_set<const Instruction*>& consumers,
                     bool cold, SlpTree& t, std::string& why) {
        const std::unordered_set<const Instruction*> before = used_;
        auto fail = [&] {
            used_ = before;
            return false;
        };
        t.emitAt = at;
        std::vector<SlpOperand> values(vals.size());
        for (size_t l = 0; l < vals.size(); ++l) values[l].v = vals[l];
        // A cold edge's values packed as they are: no tree of the fallback's own code.
        t.root = cold ? gather(t, values, t.elem, "a cold edge's lanes of another class", why) : node(t, values, why, 0);
        if (t.root < 0 || (!cold && !noGather(t, why))) return fail();
        // The edge's lanes are scalar registers live into the join, one vector register once
        // merged: a credit of one a lane, and a tie pays (a splat of the initial zeros, 1 for 4,
        // pays; a gather of scalars from elsewhere, 6, does not).
        if ((!cold && !pays(t, static_cast<int>(vals.size()) + 1, 0, why)) || !readOnlyBy(t, consumers, -1, true, why) ||
            !loadsMayMove(t, {}, why) || !unchecked(t, why))
            return fail();
        return true;
    }

    // THE LANE-USER SEED: `members`, independent scalar ops of this block in lane order
    // reading a recorded vector's lanes, as a tree whose root is those ops. Their results are what
    // the block's other code reads, so they stay readable (the caller extracts them); everything
    // else the tree computes is read only by it. A tree narrower than its register (two floats in
    // an xmm, a reduction's last half level) is only lanes and ops: a load or a constant would
    // fill lanes no member has. No gather, as at a phi edge: a lane another bundle may still make
    // a vector is waited for.
    //
    // WHERE IT GOES (`t.emitAt`): after everything it reads in this block -- the phis, its loads,
    // the defs of its splatted values and of the vectors whose lanes it takes -- and no later
    // than `latest` (the block's terminators). The members' own places do not matter: they go.
    // A reduction tree's levels interleave, each level's members between the last level's and
    // the next's readers, so neither the first member (whose operands may come later) nor the
    // last (after readers) is a place in general; the caller moves the readers above it.
    // `join` is the instructions the caller adds to put the lanes back together (a sum's).
    // `loopDefs`, when not null, lets it gather values the loop around the block does not define.
    bool buildLaneUsers(const std::vector<const Instruction*>& members, size_t latest, int join,
                        const std::unordered_set<VReg>* loopDefs, SlpTree& t, std::string& why) {
        const std::unordered_set<const Instruction*> before = used_;
        auto fail = [&] {
            used_ = before;
            return false;
        };
        std::vector<SlpOperand> values(members.size());
        for (size_t l = 0; l < members.size(); ++l) values[l].v = members[l]->rd;
        settleLoads_ = true;
        loopDefs_ = loopDefs;
        t.root = node(t, values, why, 0);
        settleLoads_ = false;
        loopDefs_ = nullptr;
        if (t.root < 0) return fail();
        const SlpNode& root = t.nodes[static_cast<size_t>(t.root)];
        if (root.kind != SlpNodeKind::Op || root.lanes != members) {
            why = "the bundle's own ops are not its root";
            return fail();
        }
        if (!noGather(t, why)) return fail();
        const bool narrow = static_cast<int>(members.size()) * t.elem.bytes != t.width;
        for (const SlpNode& n : t.nodes)
            if (narrow && n.kind != SlpNodeKind::Op && n.kind != SlpNodeKind::Lanes) {
                why = "a narrow bundle with an operand that is not lanes";
                return fail();
            }
        size_t earliest = cfgAfterPhis(*blk_);
        auto after = [&](const Instruction* d) {
            if (d) earliest = std::max(earliest, pos_.at(d) + 1);
        };
        for (const SlpNode& n : t.nodes) {
            if (n.kind == SlpNodeKind::Load || n.kind == SlpNodeKind::SplatLoad || n.kind == SlpNodeKind::WidenLoad)
                for (const Instruction* ld : n.lanes) after(ld);
            if (n.kind == SlpNodeKind::GatherLoad)   // this block's loads: read again after them
                for (const Instruction* ld : n.lanes)
                    if (pos_.count(ld)) after(ld);
            if (n.kind == SlpNodeKind::Splat || n.kind == SlpNodeKind::Lanes) after(inBlock(n.value));
            if (n.kind == SlpNodeKind::Transpose)
                for (VReg v : n.values) after(inBlock(v));
        }
        if (earliest > latest) {
            why = "no place before the block's end";
            return fail();
        }
        t.emitAt = earliest;
        // The scalars read their lanes out of the vectors: every lane but lane 0 of a Lanes leaf
        // is a shuffle the vector form does not take (a reduction's last half level is 2 adds
        // and 3 shuffles against one extract and one op). A Transpose leaf's scalars are lane k
        // of each of its vectors, each extracted as emitExtractLane does.
        int shuffles = 0;
        for (const SlpNode& n : t.nodes) {
            if (n.kind == SlpNodeKind::Lanes) shuffles += static_cast<int>(members.size()) - 1;
            if (n.kind == SlpNodeKind::Transpose)
                shuffles += static_cast<int>(n.values.size()) *
                            extractLaneOps(static_cast<int>(n.imm), elemOf(t, n).bytes == 8, n.fromWidth);
        }
        if (!pays(t, shuffles, join, why) || !readOnlyBy(t, {}, t.root, false, why) || !loadsMayMove(t, {}, why) ||
            !gatherLoadsStay(t, why) || !unchecked(t, why))
            return fail();
        return true;
    }

    // Whether the tree costs fewer instructions than the scalars: `scalar` and `vector` start
    // the counts (a seed's stores; its one vector store), nodeCost adds the nodes'.
    static bool pays(const SlpTree& t, int scalar, int vector, std::string& why) {
        nodeCost(t, scalar, vector);
        if (vector < scalar) return true;
        why = "no cheaper (" + std::to_string(vector) + " vector instructions for " + std::to_string(scalar) + ")";
        return false;
    }

    // No gathered operand: lanes a phi or lane-user bundle reads that another bundle may still
    // make a vector are waited for (the fixed point comes back). Taken early, the gather stayed
    // and repacked that vector's own extracts.
    static bool noGather(const SlpTree& t, std::string& why) {
        for (const SlpNode& n : t.nodes)
            if (n.kind == SlpNodeKind::Gather && !n.atEntry) {
                why = "a gathered operand (its lanes may be a vector after another bundle): " + n.gathered;
                return false;
            }
        return true;
    }

    // No base pair to check: a tree placed outside a store seed's loop takes no runtime check.
    static bool unchecked(const SlpTree& t, std::string& why) {
        if (t.pairs.empty()) return true;
        why = "loads a store of another base may meet (a check this does not take)";
        return false;
    }

    // Every lane value of the tree's computed nodes is read only by the tree or `consumers`
    // (its seed stores, or the phis it feeds): nothing outside needs an extract. Node `keep`'s
    // values (a lane-user bundle's own results, which are extracted) may be read anywhere; with
    // `sharedLoads`, so may a Load leaf's (the tree, which deletes nothing, loads its own vector,
    // and the scalar loads serve the other readers -- claimLanes's shared loads).
    bool readOnlyBy(const SlpTree& t, std::unordered_set<const Instruction*> members, int keep, bool sharedLoads,
                    std::string& why) const {
        std::unordered_set<VReg> computed;
        for (size_t i = 0; i < t.nodes.size(); ++i)
            for (const Instruction* d : replacedBy(t.nodes[i])) {
                members.insert(d);
                const bool shared = sharedLoads && t.nodes[i].kind == SlpNodeKind::Load;
                if (static_cast<int>(i) != keep && !shared) computed.insert(d->rd);
            }
        for (const BasicBlock* b : allBlocks()) {
            for (const Instruction& in : b->instructions) {
                if (members.count(&in)) continue;
                VRegList uses;
                InstrAccess::getUses(in, uses);
                for (VReg u : uses) {
                    if (!computed.count(valueRoot(u, t.elem))) continue;
                    if (isRegToRegMove(in.op) && in.rd != NO_REG && !anyOutsideRead(in.rd, members))
                        continue;
                    why = "a lane value read outside the tree (" + renderInstr(in) + ")";
                    return false;
                }
            }
        }
        for (const SlpNode& n : t.nodes)
            for (VReg u : scalarReads(n))
                if (computed.count(valueRoot(u, t.elem))) {
                    why = "a lane value the tree's own splat or gather reads (v" +
                          std::to_string(static_cast<int>(u.num())) + ")";
                    return false;
                }
        return true;
    }

    // Whether the graph keeps every FMA FpContract would make of the scalar code (the
    // lane-user seed's rule, for a graph): an FP add or subtract node reading a product the
    // vector form cannot fuse -- a splat of a scalar product (eight chains' one `x * y`, which
    // contracts into each chain), or a product node another node reads too -- would round that
    // product twice where the scalar form rounds once. A product node with one reader fuses as a
    // packed FMA after.
    bool contractionKept(const SlpTree& t, std::string& why) const {
        static const bool contract = kFpContract.asBool();
        if (!contract) return true;
        std::vector<int> readers(t.nodes.size(), 0);
        for (const SlpNode& n : t.nodes) {
            if (n.kind != SlpNodeKind::Op && n.kind != SlpNodeKind::Select && n.kind != SlpNodeKind::Cmp) continue;
            if (n.a >= 0) ++readers[static_cast<size_t>(n.a)];
            if (n.b >= 0 && n.b != n.a) ++readers[static_cast<size_t>(n.b)];
        }
        for (int r : t.roots) ++readers[static_cast<size_t>(r)];
        auto product = [&](const SlpNode& n) {
            if (n.kind == SlpNodeKind::Op)
                return n.packed == Op::VMULPD_RR || n.packed == Op::VMULPS_RR;
            if (n.kind != SlpNodeKind::Splat) return false;
            const Instruction* d = defInstrOf(defIns_, valueRoot(n.value, {true, 8}));
            return d && (d->op == Op::MULSD_RR || d->op == Op::MULSS_RR);
        };
        for (const SlpNode& n : t.nodes) {
            if (n.kind != SlpNodeKind::Op) continue;
            FmaShape sh;
            if (!fmaShapeOf(n.lanes.front()->op, sh)) continue;   // an FP add or subtract
            for (int o : {n.a, n.b}) {
                if (o < 0) continue;
                const SlpNode& p = t.nodes[static_cast<size_t>(o)];
                if (!product(p)) continue;
                if (p.kind == SlpNodeKind::Splat || readers[static_cast<size_t>(o)] > 1) {
                    why = "a product fp-contract fuses into each lane, which the vector form rounds twice (" +
                          renderInstr(*n.lanes.front()) + ")";
                    return false;
                }
            }
        }
        return true;
    }

    // A store tree's lanes read past it (t.live, GCC's live lanes): each lane a scalar outside the
    // tree and its seeds reads is read past the tree's place -- later in this block, or in a block
    // its def dominates -- directly or through register copies, which are the lane too (deleted
    // with the tree, their names extracted). A read before the place has no extract to take. A
    // Load leaf's lane read there (a norm computed from the components the tree then scales)
    // keeps its scalar load and that load's copies for every reader outside the tree, the
    // vector load reading the same bytes again; `kept` counts those loads, which the tree does
    // not replace. Any other lane read before the place declines (GCC keeps the scalar code
    // computing it there instead).
    bool liveLanes(SlpTree& t, std::unordered_set<const Instruction*> members, int& kept, std::string& why) const {
        std::unordered_map<VReg, std::pair<int, int>> laneOf;   // a scalar holding a lane: (node, lane)
        std::unordered_map<VReg, const Instruction*> lanesLoad;   // such a scalar -> the leaf load it is, or a copy of
        for (size_t i = 0; i < t.nodes.size(); ++i) {
            for (const Instruction* d : replacedBy(t.nodes[i])) members.insert(d);
            if (const auto* v = valueLanes(t.nodes[i]))
                for (size_t l = 0; l < v->size(); ++l) {
                    const Instruction* d = (*v)[l];
                    laneOf[d->rd] = {static_cast<int>(i), static_cast<int>(l)};
                    if (t.nodes[i].kind == SlpNodeKind::Load && isMemLoad(d->op) &&
                        (isPlainFpMove(d->op) || d->op == Op::MOV_RM))
                        lanesLoad[d->rd] = d;
                }
        }
        std::unordered_map<const Instruction*, const Instruction*> copies;   // a lane's copy -> its leaf load, or null
        std::vector<VReg> lanes;   // laneOf's scalars, its copies' as they are found
        for (const auto& [v, at] : laneOf) lanes.push_back(v);
        for (size_t i = 0; i < lanes.size(); ++i) {
            const VReg v = lanes[i];
            for (const Reader& r : readersOf(v)) {
                const Instruction& in = *r.in;
                if (members.count(&in) || copies.count(&in) || !isRegToRegMove(in.op) || in.rd == NO_REG || in.rs1 != v)
                    continue;
                laneOf[in.rd] = laneOf.at(v);
                const auto ld = lanesLoad.find(v);
                copies[&in] = ld == lanesLoad.end() ? nullptr : ld->second;
                if (ld != lanesLoad.end()) lanesLoad[in.rd] = ld->second;
                lanes.push_back(in.rd);
            }
        }
        std::set<VReg> read;
        std::unordered_set<const Instruction*> keptLoads;
        for (VReg u : lanes)
            for (const Reader& r : readersOf(u)) {
                const Instruction& in = *r.in;
                if (members.count(&in) || copies.count(&in)) continue;
                if (r.block == blk_ && pos_.at(&in) < t.emitAt) {
                    const auto ld = lanesLoad.find(u);
                    if (ld == lanesLoad.end() || !kSlpKeepReadLoads) {
                        why = "a lane value read before the tree's place (" + renderInstr(in) + ")";
                        return false;
                    }
                    keptLoads.insert(ld->second);
                    continue;
                }
                read.insert(u);
            }
        // With a lane read past it the tree deletes its scalars, and its own splats and gathers
        // read scalars too: a Load leaf's lane one packs keeps its load, as an early reader's
        // does; a computed lane declines (the loop graph's rule, its own reads as shared ones).
        if (!read.empty())
            for (const SlpNode& n : t.nodes)
                for (VReg u : scalarReads(n)) {
                    if (!laneOf.count(u)) continue;
                    const auto ld = lanesLoad.find(u);
                    if (ld == lanesLoad.end()) {
                        why = "a lane the tree's own splat or gather reads (v" + std::to_string(static_cast<int>(u.num())) + ")";
                        return false;
                    }
                    keptLoads.insert(ld->second);
                }
        t.live.clear();
        for (VReg v : read) {
            const auto ld = lanesLoad.find(v);
            if (ld != lanesLoad.end() && keptLoads.count(ld->second)) continue;   // its scalar stays
            t.live.push_back({v, laneOf.at(v).first, laneOf.at(v).second});
        }
        for (const Instruction* d : keptLoads) members.erase(d);
        t.dead = std::move(members);
        for (const auto& [copy, load] : copies)
            if (!load || !keptLoads.count(load)) t.dead.insert(copy);
        kept = static_cast<int>(keptLoads.size());
        return true;
    }

    // The scalar instructions the tree's nodes replace, and the vector ones they take. The
    // carried phis cost nothing a pass: the vector phi replaces them. A compare's mask is its
    // select's: the select takes two (the mask and the blend), the compare none. Transpose
    // columns of one square share their unpcks: each distinct shuffle counts once.
    static void nodeCost(const SlpTree& t, int& scalar, int& vector) {
        std::unordered_set<const Instruction*> replaced;   // a load two nodes read goes once
        for (const SlpNode& n : t.nodes) {
            for (const Instruction* d : replacedBy(n)) scalar += replaced.insert(d).second ? 1 : 0;
            if (n.kind == SlpNodeKind::Gather) vector += n.atEntry ? 0 : gatherCost(t, elemOf(t, n), n.values.size());
            else if (n.kind == SlpNodeKind::WidenLoad) vector += 2;   // the load and the conversion
            else if (n.kind == SlpNodeKind::GatherLoad) vector += gatherLoadOps(t.width);
            else if (n.kind == SlpNodeKind::Lanes) vector += n.imm != 0 ? 1 : 0;   // a high half's extract
            else if (n.kind == SlpNodeKind::Select) vector += 2;
            else if (n.kind != SlpNodeKind::Carried && n.kind != SlpNodeKind::Cmp && n.kind != SlpNodeKind::Transpose)
                vector += n.negated != 0 ? 2 : 1;   // the lanes' signs flipped, then the add
        }
        vector += static_cast<int>(transposeShuffles(t).size());   // each shared shuffle once
    }

    // Every load the tree moves runs at emitAt: nothing between a load and there may call out,
    // have another side effect, or write what it reads. `seeds` are the tree's own stores.
    // Whether `x`, between a memory access a tree moves and where the tree runs, stops the move
    // whatever the access's address: it enters other code (a call reads and writes memory -- its
    // own stack arguments, which the stores before it just wrote, among them) or has a side effect
    // other than a store's write, which the address overlap decides, or a register compare's
    // flags, which no memory access reads.
    // A block op (MEM_ZERO / MEM_FILL / MEM_COPY) is not a fence either: its side effect is its
    // scratch def's (op_registry: `side` keeps DCE off it), and the memory it writes or reads is
    // decided by blockOpMeets.
    static bool fencesMove(const Instruction& x) {
        const bool flagsOnly =
            (InstrAccess::isCompareOnly(x.op) || InstrAccess::isFpCompareOnly(x.op)) && !accessesMemory(x.op);
        return InstrAccess::entersOtherCode(x.op) ||
               (InstrAccess::hasSideEffects(x.op) && !isMemStore(x.op) && !flagsOnly && !isAggregateMemOp(x.op));
    }

    // Whether the block op `x` may touch the bytes the access `y` touches, in a way their order
    // decides: its destination against any `y`, and MEM_COPY's source against a `y` that writes.
    // Proved apart only without a runtime check: two parts of one slot by their byte ranges, two
    // slots, or a slot no pointer can reach against a pointer (EscapeInfo::pointerMayReachSlot).
    // Never a base pair: loop versioning's ranges count only memory-operand accesses at their
    // own size, so a check it took would leave the block's extent out.
    bool blockOpMeets(const Instruction& x, const Instruction& y, std::string& why) const {
        const int64_t extent = aggregateExtent(x);
        const char* part = "destination";
        bool meets = regionMeets(x.rs1, extent, y, why);
        if (!meets && isAggregateCopy(x.op) && writesMemory(y.op)) {
            part = "source";
            meets = regionMeets(x.rs2, extent, y, why);
        }
        if (meets) {
            why = std::string("a block op's ") + part + " may meet an access the tree moves (" + why + "; " +
                  renderInstr(x) + " ; " + renderInstr(y) + ")";
            return true;
        }
        CFG_DEBUG_PRINT("Slp", "%s %s: a block op apart from an access the tree moves (%s; %s ; %s)\n",
                        fn_.name.c_str(), blk_->label.c_str(), why.c_str(), renderInstr(x).c_str(),
                        renderInstr(y).c_str());
        why.clear();
        return false;
    }

    // Whether [reg, reg + extent) (extent < 0: unknown) may overlap what `y` accesses, with the
    // reason in `why` either way. Two pointers meet: a block op takes no runtime check.
    bool regionMeets(VReg reg, int64_t extent, const Instruction& y, std::string& why) const {
        const auto findDef = [&](VReg v) { return defInstrOf(defIns_, v); };
        return frameAnswer(InstrAccess::traceRegAddrOrigin(reg, findDef), extent,
                           InstrAccess::traceAddrOrigin(y, findDef), y.size, why) != FrameAnswer::Apart;
    }

    // Two accesses' addresses against the frame. Apart: the slot facts prove them disjoint (two
    // slots, two ranges of one slot, or a slot no pointer reaches against a pointer). Meets: one
    // slot, overlapping or not known to be apart (a size < 1 is not known), or a slot against a
    // pointer that may reach it. Unknown: neither is a slot, a question for a runtime check. Only
    // a slot against a pointer asks for the escape facts.
    enum class FrameAnswer : uint8_t { Apart, Meets, Unknown };
    FrameAnswer frameAnswer(const InstrAccess::AddrOrigin& p, int64_t pBytes, const InstrAccess::AddrOrigin& q,
                            int64_t qBytes, std::string& why) const {
        if (p.frameSlot >= 0 && q.frameSlot >= 0) {
            if (p.frameSlot != q.frameSlot) {
                why = "two slots";
                return FrameAnswer::Apart;
            }
            if (pBytes < 1 || qBytes < 1 || p.index.origin != NO_REG || q.index.origin != NO_REG) {
                why = "one slot, a range not known";
                return FrameAnswer::Meets;
            }
            const bool overlap = p.byteOffset < q.byteOffset + qBytes && q.byteOffset < p.byteOffset + pBytes;
            why = overlap ? "one slot, overlapping bytes" : "one slot, apart";
            return overlap ? FrameAnswer::Meets : FrameAnswer::Apart;
        }
        if (p.frameSlot >= 0) return pointerMayReach(p.frameSlot, q.baseReg, why) ? FrameAnswer::Meets : FrameAnswer::Apart;
        if (q.frameSlot >= 0) return pointerMayReach(q.frameSlot, p.baseReg, why) ? FrameAnswer::Meets : FrameAnswer::Apart;
        why = "two pointers";
        return FrameAnswer::Unknown;
    }

    bool pointerMayReach(int32_t slot, VReg ptr, std::string& why) const {
        if (ptr == NO_REG || !x64::isVirtualReg(ptr) || ptr.num() >= mem_.watermark()) {
            why = "a pointer the slot facts do not name";
            return true;
        }
        const EscapeInfo* esc = mem_.esc();
        if (!esc) {
            why = "no frame-slot facts";
            return true;
        }
        const bool reach = esc->pointerMayReachSlot(slot, ptr);
        why = reach ? "a pointer that may reach the slot" : "a slot no pointer reaches";
        return reach;
    }

    // Whether every store in `seeds` may move down to `t.emitAt`, where the vector store runs: no
    // fence between (a store must not cross the call that reads it as an argument: a block's
    // stores form one seed stream across the calls in it, so two calls' argument slots can pair),
    // and no access between that may meet it. `what` names the tree in the reason.
    bool storesMayMove(SlpTree& t, const std::unordered_set<const Instruction*>& seeds, const char* what,
                       std::string& why) const {
        for (const Instruction* st : seeds)
            for (size_t i = pos_.at(st) + 1; i < t.emitAt; ++i) {
                const Instruction& x = blk_->instructions[i];
                if (seeds.count(&x)) continue;
                if (fencesMove(x)) {
                    why = std::string("a call or side effect between a store and where its ") + what + " runs (" +
                          renderInstr(x) + ")";
                    return false;
                }
                if (isAggregateMemOp(x.op)) {
                    if (blockOpMeets(x, *st, why)) return false;
                    continue;
                }
                // (accessesMemory, not isMemLoad: a fused `add r, [m]` reads too.)
                if (!(accessesMemory(x.op) || writesMemory(x.op))) continue;
                if (mayMeet(x, *st, t.pairs, why)) {
                    if (why.empty())
                        why = std::string("an access between meets a store the ") + what + " moves (" + renderInstr(x) + ")";
                    return false;
                }
            }
        return true;
    }

    bool loadsMayMove(SlpTree& t, const std::unordered_set<const Instruction*>& seeds, std::string& why) const {
        for (size_t ni = 0; ni < t.nodes.size(); ++ni) {
            const SlpNode& n = t.nodes[ni];
            if (!readsMemory(n.kind)) continue;
            const size_t until = loadPlace(t, ni);
            for (const Instruction* ld : n.lanes)
                for (size_t i = pos_.at(ld) + 1; i < until; ++i) {
                    const Instruction& x = blk_->instructions[i];
                    if (seeds.count(&x)) continue;
                    if (fencesMove(x)) {
                        why = "a call or side effect between a load and where its tree runs (" + renderInstr(x) + ")";
                        return false;
                    }
                    if (isAggregateMemOp(x.op)) {
                        if (blockOpMeets(x, *ld, why)) return false;
                        continue;
                    }
                    if (writesMemory(x.op) && mayMeet(x, *ld, t.pairs, why)) {
                        if (why.empty())
                            why = "a store between meets a load the tree moves (" + renderInstr(x) + " ; " +
                                  renderInstr(*ld) + ")";
                        return false;
                    }
                }
        }
        return true;
    }

    std::vector<const BasicBlock*> allBlocks() const {
        std::vector<const BasicBlock*> v;
        for (const auto& b : fn_.blocks) v.push_back(b.get());
        return v;
    }

    // Whether a copy's value `v` is read by anything outside the tree, through further copies.
    bool anyOutsideRead(VReg v, const std::unordered_set<const Instruction*>& members) const {
        std::vector<VReg> work{v};
        std::unordered_set<VReg> seen;
        while (!work.empty()) {
            const VReg x = work.back();
            work.pop_back();
            if (!seen.insert(x).second) continue;
            for (const Reader& r : readersOf(x)) {
                if (members.count(r.in)) continue;
                if (!isRegToRegMove(r.in->op) || r.in->rd == NO_REG) return true;
                work.push_back(r.in->rd);
            }
        }
        return false;
    }

    // An instruction reading a value, a phi's operands included, and its block.
    struct Reader {
        const BasicBlock* block;
        const Instruction* in;
    };

    // The function's readers of `v`. Indexed when first asked: the function does not change under
    // an SlpBlock (slpBlock makes a new one after each tree), and a scan of it for each candidate
    // tree was 25 of the 38 s of a 1,974-row table's initializer.
    const std::vector<Reader>& readersOf(VReg v) const {
        if (!readers_) {
            readers_.emplace();
            for (const BasicBlock* b : allBlocks())
                for (const Instruction& in : b->instructions) {
                    VRegList uses;
                    InstrAccess::getUses(in, uses);
                    for (VReg u : uses) (*readers_)[u].push_back({b, &in});
                }
        }
        static const std::vector<Reader> none;
        const auto it = readers_->find(v);
        return it == readers_->end() ? none : it->second;
    }

    mutable std::optional<std::unordered_map<VReg, std::vector<Reader>>> readers_;
};

// The field tag of one access made of these: their common field at the vector's width, or 0.
static uint32_t commonFieldTag(const std::vector<const Instruction*>& lanes, uint8_t width) {
    const uint32_t tag = lanes.front()->fieldTag;
    for (const Instruction* in : lanes)
        if (in->fieldTag != tag) return 0;
    return fieldTagOfWidth(tag, width);
}

// The tree as vector code at its last store's place; the scalar stores go, and the scalar
// code that fed them is left to DCE.
// A load of `size` bytes as `op` from `lane`'s address: a load, or a fused op whose memory
// operand it is (its base in rs2), the address moved to the load's slots.
Instruction slpLoadFrom(const Instruction& lane, Op op, VReg rd, uint8_t size) {
    const MemOperand mo = memOperand(lane);
    const RegAddr* ra = std::get_if<RegAddr>(&mo);
    if (!ra) throw std::logic_error("emitTree: a lane access without a register address: " + renderInstr(lane));
    Instruction c = lane;
    c.op = op;
    c.rd = rd;
    c.rs1 = c.rs2 = c.rs3 = NO_REG;
    c.imm = 0;
    c.size = size;
    c.clearFlag(FLAG_SIGNED);
    setMemOperand(c, *ra);
    return c;
}

// The tree's nodes as vector code into `out`, operands first; `vec` holds each node's vector,
// and a node already set there (a Carried node's vector phi) is not emitted. With `placed` (one
// entry a node), a node that reads memory goes there instead, for its own place (t.loadAt).
void emitNodes(const SlpTree& t, VRegMinter& minter, InstrVec& out, std::vector<VReg>& vec,
               std::vector<InstrVec>* placed) {
    const uint8_t W = t.width;
    // An element in an XMM's lane 0 into every lane: vpbroadcastb / vpbroadcastw / vbroadcastss
    // for 1, 2 and 4 bytes (any width), vbroadcastsd for 8 at 32, `vunpcklpd x, x` for 8 at 16
    // (vbroadcastsd has no xmm form).
    auto splatXmm = [&](SlpElem e, VReg x, VReg rd) {
        if (e.bytes == 8 && W == kXmmBytes) {
            out.push_back(vop(Op::VUNPCKLPD_RR, rd, x, x, kXmmBytes));
            return;
        }
        Instruction b{e.bytes == 1   ? Op::VPBROADCASTB_RR
                      : e.bytes == 2 ? Op::VPBROADCASTW_RR
                      : e.bytes == 4 ? Op::VBROADCASTSS_RR
                                     : Op::VBROADCASTSD_RR};
        b.rd = rd;
        b.rs1 = x;
        b.size = W;
        out.push_back(b);
    };
    auto gprToXmm = [&](SlpElem e, VReg g) {   // an integer element's bits into an XMM's lane 0
        Instruction mv{e.bytes == 8 ? Op::VMOVQ_XR : Op::VMOVD_XR};
        mv.rd = minter.mintVector(kXmmBytes);
        mv.rs1 = g;
        mv.size = e.bytes == 8 ? 8 : 4;   // a lane under a dword rides in the dword's low bytes
        out.push_back(mv);
        return mv.rd;
    };
    // One xmm per 128-bit lane (`parts`, low first) into the W-byte `rd`: vinsertf128 at a ymm;
    // at a zmm two ymm, then the high one into its upper half.
    auto joinParts = [&](const std::vector<VReg>& parts, VReg rd) {
        auto ymmOf = [&](VReg lo, VReg hi, VReg into) {
            Instruction ins = vop(Op::VINSERTF128_RRRI, into, lo, hi, kYmmBytes);
            ins.imm = 1;
            out.push_back(ins);
        };
        if (W == kYmmBytes) {
            ymmOf(parts[0], parts[1], rd);
            return;
        }
        if (W != kZmmBytes) throw std::logic_error("emitNodes: 128-bit parts joined into " + std::to_string(W) + " bytes");
        const VReg lo = minter.mintVector(kYmmBytes), hi = minter.mintVector(kYmmBytes);
        ymmOf(parts[0], parts[1], lo);
        ymmOf(parts[2], parts[3], hi);
        Instruction ins = vop(Op::VINSERTF64X4_RRRI, rd, lo, hi, kZmmBytes);
        ins.imm = 1;
        out.push_back(ins);
    };
    // Node `i`'s vector with the lanes in `lanes` (a bit each) negated. A product no other node
    // reads is made again from a factor negated, so FpContract still fuses it into the add; the
    // plain one is left to DCE, or to a lane extracted from it.
    auto negatedLanes = [&](int i, uint32_t lanes) {
        const SlpNode& p = t.nodes[static_cast<size_t>(i)];
        const int per = elemOf(t, p).bytes / 4;
        int64_t signs = 0;
        for (int l = 0; l < W / (4 * per); ++l)
            if (lanes >> l & 1) signs |= int64_t{1} << (per * l + per - 1);   // the element's top dword
        auto flip = [&](VReg x) {
            Instruction v = vop(Op::VXORPS_SIGNS_RC, minter.mintVector(W), x, NO_REG, W);
            v.imm = signs;
            out.push_back(v);
            return v.rd;
        };
        int readers = 0;
        for (const SlpNode& n : t.nodes) readers += (n.a == i ? 1 : 0) + (n.b == i ? 1 : 0) + (n.c == i ? 1 : 0);
        const bool product = p.kind == SlpNodeKind::Op && (p.packed == Op::VMULPD_RR || p.packed == Op::VMULPS_RR);
        if (!product || readers != 1) return flip(vec[static_cast<size_t>(i)]);
        Instruction m = vop(p.packed, minter.mintVector(W), flip(vec[static_cast<size_t>(p.a)]),
                            vec[static_cast<size_t>(p.b)], W);
        m.flags |= p.lanes[0]->flags & FLAG_FP_UNFUSED;
        out.push_back(m);
        return m.rd;
    };
    // Operands before their users, each node once (a node two others read is reached twice); a
    // loop body's graph from each of its roots.
    std::vector<int> order;
    std::unordered_map<std::string, VReg> shuffled;   // a Transpose step's key: its result
    std::vector<char> seen(t.nodes.size(), 0);
    std::function<void(int)> post = [&](int i) {
        if (seen[static_cast<size_t>(i)]) return;
        seen[static_cast<size_t>(i)] = 1;
        const SlpNode& n = t.nodes[static_cast<size_t>(i)];
        if (n.kind == SlpNodeKind::Op || n.kind == SlpNodeKind::Cmp || n.kind == SlpNodeKind::Select) {
            if (n.kind == SlpNodeKind::Select) post(n.c);
            post(n.a);
            if (n.b >= 0) post(n.b);   // a shift has one operand
        }
        if (n.kind == SlpNodeKind::Permute) post(n.a);
        order.push_back(i);
    };
    if (t.root >= 0) post(t.root);
    for (int r : t.roots) post(r);
    for (int i : order) {
        if (vec[static_cast<size_t>(i)] != NO_REG) continue;
        const SlpNode& n = t.nodes[static_cast<size_t>(i)];
        const SlpElem e = elemOf(t, n);
        const size_t mark = out.size();
        if (n.kind == SlpNodeKind::Cmp) continue;   // its mask is each select's
        if (n.kind == SlpNodeKind::Select) {        // the condition's mask, then a blend
            const SlpNode& c = t.nodes[static_cast<size_t>(n.c)];
            const SlpElem ce = elemOf(t, c);
            const Op cc = static_cast<Op>(n.imm);
            VReg x = vec[static_cast<size_t>(n.a)], y = vec[static_cast<size_t>(n.b)];
            VReg ca = vec[static_cast<size_t>(c.a)], cb = vec[static_cast<size_t>(c.b)];
            // A zmm's compare writes a k register (no compare into a zmm), its blend the k form.
            const bool k = W == kZmmBytes;
            const VReg m = k ? minter.mintMask() : minter.mintVector(W);
            if (c.packed == Op::UCOMISD_RR || c.packed == Op::UCOMISS_RR) {
                AvxPred pr;
                if (!ucomisJccPredicate(cmovccToJcc(cc), pr))
                    throw std::logic_error("emitNodes: a select on a condition no AVX predicate states");
                const bool d = ce.bytes == 8;
                if (k) out.push_back(vcmpk(d ? Op::VCMPPD_KRRI : Op::VCMPPS_KRRI, m, ca, cb, W, static_cast<int64_t>(pr)));
                else {
                    Instruction v = vop(d ? Op::VCMPPD_RRRI : Op::VCMPPS_RRRI, m, ca, cb, W);
                    v.imm = static_cast<uint8_t>(pr);
                    out.push_back(v);
                }
            } else {
                // E / NE: a == b; G / LE: a > b; L / GE: b > a -- the second of each the complement,
                // the blend's operands traded instead.
                const bool eq = cc == Op::CMOVE_RR || cc == Op::CMOVNE_RR;
                if (cc == Op::CMOVL_RR || cc == Op::CMOVGE_RR) std::swap(ca, cb);
                if (cc == Op::CMOVNE_RR || cc == Op::CMOVLE_RR || cc == Op::CMOVGE_RR) std::swap(x, y);
                if (k) {   // VPCMP's predicates: 0 EQ, 6 NLE (signed a > b)
                    constexpr int64_t kEq = 0, kNle = 6;
                    out.push_back(vcmpk(ce.bytes == 8 ? Op::VPCMPQ_KRRI : Op::VPCMPD_KRRI, m, ca, cb, W, eq ? kEq : kNle));
                } else {
                    const Op op = eq ? (ce.bytes == 8 ? Op::VPCMPEQQ_RR : Op::VPCMPEQD_RR)
                                     : (ce.bytes == 8 ? Op::VPCMPGTQ_RR : Op::VPCMPGTD_RR);
                    out.push_back(vop(op, m, ca, cb, W));
                }
            }
            const VReg rd = minter.mintVector(W);
            if (k) {   // y where the mask is set, x elsewhere, as VBLENDV
                Instruction b = vop(e.bytes == 8 ? Op::VBLENDMPD_RR : Op::VBLENDMPS_RR, rd, x, y, W);
                b.mask = m;
                out.push_back(b);
            } else {
                out.push_back(Instr::vblendv_rr(e.bytes == 8 ? Op::VBLENDVPD_RR : Op::VBLENDVPS_RR, rd, x, y, m, W));
            }
            vec[static_cast<size_t>(i)] = rd;
            continue;
        }
        if (n.kind == SlpNodeKind::Transpose) {   // its shuffles, each shared one emitted once
            std::vector<SlpShuffleStep> steps;
            if (!transposeSteps(n.values.size(), static_cast<int>(n.imm), e.bytes, W, steps))
                throw std::logic_error("emitNodes: a Transpose node of a shape transposeSteps has no form for");
            const std::vector<std::string> keys = transposeStepKeys(n.values, steps);
            std::vector<VReg> got(steps.size(), NO_REG);
            auto operand = [&](int x) { return x >= 0 ? n.values[static_cast<size_t>(x)] : got[static_cast<size_t>(~x)]; };
            for (size_t s = 0; s < steps.size(); ++s) {
                if (const auto it = shuffled.find(keys[s]); it != shuffled.end()) {
                    got[s] = it->second;
                    continue;
                }
                Instruction sh = vop(steps[s].op, minter.mintVector(steps[s].size), operand(steps[s].a),
                                     operand(steps[s].b), steps[s].size);
                sh.imm = steps[s].imm;
                out.push_back(sh);
                got[s] = shuffled[keys[s]] = sh.rd;
            }
            vec[static_cast<size_t>(i)] = got.back();
            continue;
        }
        if (n.kind == SlpNodeKind::Lanes) {   // the vector the lanes are, or its high half
            if (n.imm == 0) {
                vec[static_cast<size_t>(i)] = n.value;
                continue;
            }
            Instruction hi = n.fromWidth == kZmmBytes
                                 ? vop(Op::VEXTRACTF64X4_RRI, minter.mintVector(kYmmBytes), n.value, NO_REG, kZmmBytes)
                             : n.fromWidth == kYmmBytes
                                 ? vop(Op::VEXTRACTF128_RRI, minter.mintVector(kXmmBytes), n.value, NO_REG, kYmmBytes)
                                 : vop(Op::VUNPCKHPD_RR, minter.mintVector(kXmmBytes), n.value, n.value, kXmmBytes);
            if (n.fromWidth != kXmmBytes) hi.imm = 1;
            out.push_back(hi);
            vec[static_cast<size_t>(i)] = hi.rd;
            continue;
        }
        const VReg rd = minter.mintVector(W);
        switch (n.kind) {
            case SlpNodeKind::Load:
                out.push_back(slpLoadFrom(*n.lanes.front(),
                                          e.fp ? (e.bytes == 8 ? Op::VMOVUPD_RM : Op::VMOVUPS_RM) : Op::VMOVDQU_RM,
                                          rd, W));
                out.back().fieldTag = commonFieldTag(n.lanes, W);
                break;
            case SlpNodeKind::SplatLoad: {   // broadcast, or the element into lane 0, then everywhere
                if (isPlainFpMove(n.lanes.front()->op) && (W >= kYmmBytes || e.bytes == 4)) {
                    out.push_back(slpLoadFrom(*n.lanes.front(), broadcastLoadOf(n.lanes.front()->op), rd, W));
                    break;
                }
                if (narrowLanes(e)) {   // no scalar XMM load of a byte or a word: through a GPR
                    const VReg g = minter.mint(8, false);
                    out.push_back(slpLoadFrom(*n.lanes.front(), Op::MOVX_RM, g, e.bytes));
                    splatXmm(e, gprToXmm(e, g), rd);
                    break;
                }
                const VReg x = minter.mintVector(kXmmBytes);
                out.push_back(slpLoadFrom(*n.lanes.front(), e.bytes == 8 ? Op::VMOVSD_RM : Op::VMOVSS_RM, x, e.bytes));
                splatXmm(e, x, rd);
                break;
            }
            case SlpNodeKind::Splat:
                splatXmm(e, e.fp ? n.value : gprToXmm(e, n.value), rd);
                break;
            case SlpNodeKind::Const: {
                const VReg g = minter.mint(8, false);
                out.push_back(Instr::mov_ri(g, n.imm));
                splatXmm(e, gprToXmm(e, g), rd);
                break;
            }
            case SlpNodeKind::Op:
                if (isPackedShiftImm(n.packed)) {   // one operand, the count its imm
                    Instruction v = vop(n.packed, rd, vec[static_cast<size_t>(n.a)], NO_REG, W);
                    v.imm = n.imm;
                    out.push_back(v);
                } else {
                    const VReg y = n.negated != 0 ? negatedLanes(n.b, n.negated) : vec[static_cast<size_t>(n.b)];
                    Instruction v = vop(n.packed, rd, vec[static_cast<size_t>(n.a)], y, W);
                    v.flags |= n.lanes[0]->flags & FLAG_FP_UNFUSED;   // the lanes agree (node)
                    out.push_back(v);
                }
                break;
            case SlpNodeKind::Gather: {   // gatherCost's instructions, in its order
                std::vector<VReg> parts;
                for (VReg v : n.values) parts.push_back(e.fp ? v : gprToXmm(e, v));
                auto pairUp = [&](Op op) {   // lanes 2k and 2k+1 into one xmm
                    std::vector<VReg> next;
                    for (size_t k = 0; k + 1 < parts.size(); k += 2) {
                        const VReg x = minter.mintVector(kXmmBytes);
                        out.push_back(vop(op, x, parts[k], parts[k + 1], kXmmBytes));
                        next.push_back(x);
                    }
                    parts = std::move(next);
                };
                if (e.bytes == 4) pairUp(Op::VUNPCKLPS_RR);
                if (W == kYmmBytes || W == kZmmBytes) {
                    pairUp(Op::VUNPCKLPD_RR);   // one xmm per 128-bit lane
                    joinParts(parts, rd);
                } else {
                    // An xmm: two qwords (two f64, or the f32 pairs) into one.
                    if (parts.size() != 2)
                        throw std::logic_error("emitTree: a 16-byte gather of " + std::to_string(n.values.size()) +
                                               " lanes");
                    out.push_back(vop(Op::VUNPCKLPD_RR, rd, parts[0], parts[1], kXmmBytes));
                }
                break;
            }
            case SlpNodeKind::GatherLoad: {   // gatherLoadOps's: each pair of doubles into an xmm, joined
                std::vector<VReg> parts;
                for (size_t k = 0; k + 1 < n.lanes.size(); k += 2) {
                    const VReg lo = minter.mintVector(kXmmBytes);
                    out.push_back(slpLoadFrom(*n.lanes[k], Op::VMOVSD_RM, lo, 8));
                    Instruction hi = slpLoadFrom(*n.lanes[k + 1], Op::VMOVHPD_RM_MEM,
                                                 W == kXmmBytes ? rd : minter.mintVector(kXmmBytes), 8);
                    hi.rs1 = lo;
                    out.push_back(hi);
                    parts.push_back(hi.rd);
                }
                if (W != kXmmBytes) joinParts(parts, rd);
                break;
            }
            case SlpNodeKind::WidenLoad: {   // the floats as one vector of half the width, each widened
                const uint8_t half = static_cast<uint8_t>(W / 2);
                const VReg x = minter.mintVector(half);
                out.push_back(slpLoadFrom(*n.lanes.front(), Op::VMOVUPS_RM, x, half));
                out.push_back(vop(Op::VCVTPS2PD_RR, rd, x, NO_REG, W));
                break;
            }
            case SlpNodeKind::Carried:
                throw std::logic_error("emitNodes: a carried node without its vector phi");
            case SlpNodeKind::Lanes:
                throw std::logic_error("emitNodes: a Lanes node reached the emitter");
            case SlpNodeKind::Permute: {
                Op op;
                int64_t imm;
                if (!permuteStep(n.order, e, W, op, imm))
                    throw std::logic_error("emitNodes: a Permute node of an order permuteStep has no form for");
                const VReg from = vec[static_cast<size_t>(n.a)];
                Instruction v = vop(op, rd, from, op == Op::VSHUFPS_RRRI ? from : NO_REG, W);
                v.imm = imm;
                out.push_back(v);
                break;
            }
            case SlpNodeKind::Transpose:
                throw std::logic_error("emitNodes: a Transpose node reached the switch");
            case SlpNodeKind::Cmp:
            case SlpNodeKind::Select:
                throw std::logic_error("emitNodes: a compare or select reached the switch");
        }
        vec[static_cast<size_t>(i)] = rd;
        if (placed && readsMemory(n.kind)) {   // its own place, not with the rest
            const auto from = out.begin() + static_cast<std::ptrdiff_t>(mark);
            (*placed)[static_cast<size_t>(i)].assign(from, out.end());
            out.erase(from, out.end());
        }
    }
}

VReg extractLane(VReg vec, int lane, SlpElem e, uint8_t W, VRegMinter& minter, InstrVec& out, VReg like);

// The tree at its last store's place, its loads each at its own (t.loadAt), the scalar stores
// gone. With lanes read past it (t.live), each is extracted after the vector store, recorded
// (origins), its readers renamed to it, and the scalar code the tree replaces deleted; else that
// code is left to DCE.
void emitTree(CFG& cfg, BasicBlock* blk, const CFGBlock* where, const SlpTree& t, VRegMinter& minter,
              SlpLaneOrigins& origins) {
    InstrVec out;
    std::vector<VReg> vec(t.nodes.size(), NO_REG);
    std::vector<InstrVec> placed(t.nodes.size());
    emitNodes(t, minter, out, vec, t.loadAt.empty() ? nullptr : &placed);
    std::map<size_t, InstrVec> loadsAt;   // a block index: the loads that run right before it
    for (size_t i = 0; i < placed.size(); ++i) {
        InstrVec& at = loadsAt[loadPlace(t, i)];
        at.insert(at.end(), placed[i].begin(), placed[i].end());
    }
    const SlpElem e = t.elem;
    const uint8_t W = t.width;
    Instruction st = *t.stores.front();
    st.op = e.fp ? packedMoveOf(st.op) : Op::VMOVDQU_MR;
    st.rs1 = vec[static_cast<size_t>(t.root)];
    st.size = W;
    st.fieldTag = commonFieldTag(t.stores, W);
    out.push_back(st);
    std::unordered_map<VReg, VReg> rename;
    for (const SlpTree::Live& lv : t.live) {
        const SlpElem le = elemOf(t, t.nodes[static_cast<size_t>(lv.node)]);
        const VReg v = vec[static_cast<size_t>(lv.node)];
        const VReg x = extractLane(v, lv.lane, le, W, minter, out, lv.v);
        origins[x] = {v, lv.lane, W / le.bytes, le, W, where};
        rename[lv.v] = x;
    }
    auto& ins = blk->instructions;
    const std::unordered_set<const Instruction*> seeds(t.stores.begin(), t.stores.end());
    const bool deleteScalars = !t.live.empty();
    InstrVec next;
    next.reserve(ins.size() + out.size());
    for (size_t i = 0; i < ins.size(); ++i) {
        if (const auto it = loadsAt.find(i); it != loadsAt.end())
            next.insert(next.end(), it->second.begin(), it->second.end());
        if (i == t.emitAt) next.insert(next.end(), out.begin(), out.end());
        if (seeds.count(&ins[i]) || (deleteScalars && t.dead.count(&ins[i]))) continue;
        next.push_back(ins[i]);
    }
    ins = std::move(next);
    if (deleteScalars) {   // dead scalars elsewhere (a copy of a lane in a later block)
        for (auto& bp : cfg.function->blocks) {
            if (bp.get() == blk) continue;
            auto& bi = bp->instructions;
            bi.erase(std::remove_if(bi.begin(), bi.end(), [&](const Instruction& in) { return t.dead.count(&in) != 0; }),
                     bi.end());
        }
        applyUseRenames(cfg, rename);
    }
}


// Lane `lane` of the W-byte vector `vec` as a scalar like `like` (a fresh name of its class), into
// `out`: the lane to the bottom of an xmm (emitExtractLane), then a scalar move -- an FP
// register copy, or vmovd / vmovq to a GPR.
VReg extractLane(VReg vec, int lane, SlpElem e, uint8_t W, VRegMinter& minter, InstrVec& out, VReg like) {
    const VReg low = emitExtractLane(vec, lane, e.bytes == 8, W, minter, out);
    const VReg rd = minter.mintLike(like);
    if (e.fp) {
        out.push_back(e.bytes == 8 ? Instr::movsd_rr(rd, low) : Instr::movss_rr(rd, low));
    } else {
        Instruction mv{e.bytes == 8 ? Op::VMOVQ_RX : Op::VMOVD_RX};
        mv.rd = rd;
        mv.rs1 = low;
        mv.size = e.bytes;
        out.push_back(mv);
    }
    return rd;
}

// A bundle of a join's phis as one vector phi (LLVM SLPVectorizer's PHI bundle): on each edge,
// predecessor t's values as the W-byte vector they already are (`already[t]`), or a tree of
// that predecessor's code at its end (`trees[t]`), or of the code of its one predecessor, which
// dominates it (`home[t]`, the block the tree runs at the end of). Emitted as `code[t]` defining
// `in[t]`.
struct JoinEdges {
    std::vector<std::vector<VReg>> vals;   // each edge's scalars, in lane order
    std::vector<VReg> already, in;
    std::vector<SlpTree> trees;
    std::vector<CFGBlock*> home;
    std::vector<InstrVec> code;
};

// Whether J is a join none of whose predecessors it dominates: its phis merge paths (a loop
// header's, over its back edge, carry a value around the loop instead).
static bool isJoin(const CFGBlock* J) {
    if (!J->irBlock || J->predecessors.size() < 2) return false;
    for (CFGBlock* P : J->predecessors)
        if (DominanceAnalysis::dominates(J, P)) return false;
    return true;
}

// The positions in J of the phis `vals` are, in their order, when every one is a phi of J, a join
// (isJoin; a loop header's back edge is a carried bundle's); else none.
std::vector<size_t> joinPhisOf(const CFGBlock* J, const std::vector<VReg>& vals) {
    if (!isJoin(J)) return {};
    const InstrVec& ins = J->irBlock->instructions;
    std::vector<size_t> at;
    for (VReg v : vals) {
        size_t p = 0;
        const size_t n = cfgAfterPhis(*J->irBlock);
        while (p < n && !(ins[p].op == OpRegistry::PHI && ins[p].rd == v)) ++p;
        if (p == n || ins[p].callArgs.size() != J->predecessors.size()) return {};
        at.push_back(p);
    }
    return at;
}

// Each edge into J of its phis at `bundle` (positions in J, in lane order): the vector its values
// already are, or the tree `build(P, B, values, tree, why)` makes of block B's code for the edge
// from P: B is P, or with `upOne` P's one predecessor when P's own code has none. False, with
// why, when an edge is neither.
template <class Build>
bool joinEdgeTrees(const Function& fn, CFGBlock* J, const std::vector<size_t>& bundle, SlpElem e, uint8_t W,
                   const SlpLaneOrigins& origins, const DefInstrMap& defs, bool upOne, Build build, JoinEdges& j,
                   std::string& why) {
    const size_t np = J->predecessors.size();
    j.vals.assign(np, std::vector<VReg>{});
    j.already.assign(np, NO_REG);
    j.trees.assign(np, SlpTree{});
    j.home.assign(np, nullptr);
    for (size_t t = 0; t < np; ++t) {
        CFGBlock* P = J->predecessors[t];
        std::vector<VReg>& vals = j.vals[t];
        for (size_t p : bundle) vals.push_back(J->irBlock->instructions[p].callArgs[t]);
        j.already[t] = wholeVectorOf(fn, vals, e, W, origins, defs, P);
        if (j.already[t] != NO_REG) continue;
        std::vector<CFGBlock*> where{P};
        if (upOne && P->predecessors.size() == 1) where.push_back(P->predecessors.front());
        for (CFGBlock* B : where) {
            j.trees[t] = SlpTree{};
            j.trees[t].elem = e;
            j.trees[t].width = W;
            why.clear();
            if (build(P, B, vals, j.trees[t], why)) {
                j.home[t] = B;
                break;
            }
        }
        if (!j.home[t]) {
            why += std::string(" -- on the edge from ") + P->irBlock->label.c_str() + " (v" +
                   std::to_string(static_cast<int>(vals[0].num())) + "..)";
            return false;
        }
    }
    return true;
}

// The edges' trees as code, every one before any block changes: a tree names instructions of
// its block, which an insert moves.
void emitJoinEdges(JoinEdges& j, VRegMinter& minter) {
    j.in = j.already;
    j.code.assign(j.trees.size(), InstrVec{});
    for (size_t t = 0; t < j.trees.size(); ++t) {
        if (j.already[t] != NO_REG) continue;
        std::vector<VReg> v(j.trees[t].nodes.size(), NO_REG);
        emitNodes(j.trees[t], minter, j.code[t], v, nullptr);
        j.in[t] = v[static_cast<size_t>(j.trees[t].root)];
    }
}

// Each edge's code, at the end of the block it was built in, before its branches: on every
// out-edge of that block, not on the edge to J alone, as GCC places an epilogue's initial vector
// ("before a cond that eventually skips the epilogue. Rely on sinking"). Fresh values, dead on
// the other edges. Not between a Jcc and the trailing JMP (cfgEdgeInsertPoint, a late pass's
// tool): there the code runs on one edge only, which the block-level dominance and available
// expressions CSE reasons with do not model -- CSE took a zero vector placed there for the
// other successor's own zeros (csum4i at 256 bits, 2026-12-18).
size_t joinEdgeInsertPos(const BasicBlock& blk) { return insertPosBeforeTerminators(blk.instructions); }

// The edges' code inserted, and a tree built a block up from its edge (`upOne`) recorded: its
// scalars are its root's lanes from the edge's block on, for another join over the same values
// (the combine block's sums feed a remainder loop's preheader and, past its guard, the exit). Not
// in the tree's own block, whose reads of the scalars come before the root.
void insertJoinEdges(const JoinEdges& j, const CFGBlock* J, SlpElem e, uint8_t W, SlpLaneOrigins& origins) {
    for (size_t t = 0; t < j.code.size(); ++t) {
        if (j.code[t].empty()) continue;
        BasicBlock* at = j.home[t]->irBlock;
        at->instructions.insert(at->instructions.begin() + static_cast<ptrdiff_t>(joinEdgeInsertPos(*at)),
                                j.code[t].begin(), j.code[t].end());
        const CFGBlock* P = J->predecessors[t];
        if (j.home[t] == P) continue;
        const int n = static_cast<int>(j.vals[t].size());
        for (int l = 0; l < n; ++l) origins[j.vals[t][static_cast<size_t>(l)]] = {j.in[t], l, n, e, W, P};
    }
}

// SLP's CSE of its own vector loads, as LLVM's SLP CSEs what it emits: trees over one stream
// -- four rows' dots reading one x -- each load it. In one block, the same vector load with no
// write or call between is one value: LoadCSE's key, its address (traceAddrOrigin) and nothing
// written since -- here the block's own order, as SLP has no MemorySSA. LoadCSE ran before SLP,
// and takes scalar loads. The loads merged.
size_t slpCseVectorLoads(CFG& cfg, BasicBlock* blk, const DefInstrMap& defIns) {
    const auto findDef = [&](VReg r) { return defInstrOf(defIns, r); };
    std::map<std::pair<Op, InstrAccess::AddrOrigin>, VReg> seen;
    std::unordered_map<VReg, VReg> rename;
    InstrVec kept;
    kept.reserve(blk->instructions.size());
    for (const Instruction& in : blk->instructions) {
        // Every writer, block ops (MEM_COPY / MEM_ZERO / MEM_FILL), DROP and #asm included: since
        // a block op no longer fences a tree's loads, two trees' loads of one stream can sit on
        // either side of one, and the second must read what it wrote.
        if (mayClobberMemory(in.op) || isCallOp(in.op)) seen.clear();
        const bool vload = in.op == Op::VMOVUPD_RM || in.op == Op::VMOVUPS_RM || in.op == Op::VMOVDQU_RM;
        if (vload && x64::isVirtualReg(in.rd)) {
            const auto [it, fresh] = seen.emplace(std::make_pair(in.op, InstrAccess::traceAddrOrigin(in, findDef)), in.rd);
            if (!fresh) {
                rename[in.rd] = it->second;
                continue;
            }
        }
        kept.push_back(in);
    }
    if (rename.empty()) return 0;
    blk->instructions = std::move(kept);
    applyUseRenames(cfg, rename);
    return rename.size();
}


// A loop's carried graph as vector phis (SlpBlock::carried, SlpBlock::loopBody): its nodes in
// `treeBlk` (the block of the latch values) with a vector store a store run, one vector phi a
// bundle, each bundle's initial values packed once at the end of the preheader, each phi lane other
// loop code reads extracted after the header's phis, and each lane read beyond the loop extracted
// -- on its edge for a phi of the exit, else after the exit's phis -- with what the vector phis
// replace (c.dead) deleted. Every lane extracted is recorded (origins).
void emitCarried(CFG& cfg, CFGBlock* H, CFGBlock* treeC, CFGBlock* pre, CFGBlock* X, size_t latchSlot,
                        const std::unordered_set<const BasicBlock*>& inLoop, const std::vector<BasicBlock*>& loopBlocks,
                        const CarriedTree& c, VRegMinter& minter, SlpLaneOrigins& origins, const SlpMemoryFacts& mem) {
    BasicBlock* treeBlk = treeC->irBlock;
    BasicBlock* header = H->irBlock;
    BasicBlock* exit = X->irBlock;
    const SlpTree& t = c.t;
    const uint8_t W = t.width;
    const size_t nb = c.bundles.size();
    std::vector<VReg> vphi(nb), vnext(nb);
    for (size_t b = 0; b < nb; ++b) vphi[b] = minter.mintVector(W);
    InstrVec body;
    std::vector<VReg> vec(t.nodes.size(), NO_REG);
    for (size_t i = 0; i < t.nodes.size(); ++i)
        if (t.nodes[i].kind == SlpNodeKind::Carried) vec[i] = vphi[static_cast<size_t>(t.nodes[i].imm)];
    emitNodes(t, minter, body, vec, nullptr);
    for (size_t b = 0; b < nb; ++b) vnext[b] = vec[static_cast<size_t>(c.bundles[b].root)];
    for (const StoreRun& r : c.runs) {   // each run one vector store, at the first's address
        Instruction st = *r.stores.front();
        st.op = r.elem.fp ? packedMoveOf(st.op) : Op::VMOVDQU_MR;
        st.rs1 = vec[static_cast<size_t>(r.root)];
        st.size = W;
        st.fieldTag = commonFieldTag(r.stores, W);
        body.push_back(st);
    }
    // A bundle's initial values: one gather node, or a splat when they are one constant, emitted as
    // a tree of its own -- on any edge into the exit from outside the loop (below).
    auto initTree = [&](const CarriedBundle& cb) {
        SlpTree g;
        g.elem = cb.elem;
        g.width = W;
        SlpNode gn{cb.initConst ? SlpNodeKind::Const : SlpNodeKind::Gather, {}, NO_REG, 0, -1, -1};
        if (cb.initConst) gn.imm = cb.initBits;
        else gn.values = cb.inits;
        g.nodes.push_back(std::move(gn));
        g.root = 0;
        return g;
    };
    for (BasicBlock* b : loopBlocks) {
        auto& ins = b->instructions;
        InstrVec next;
        next.reserve(ins.size() + (b == treeBlk ? body.size() : 0));
        for (size_t i = 0; i < ins.size(); ++i) {
            if (b == treeBlk && i == t.emitAt) next.insert(next.end(), body.begin(), body.end());
            if (!c.dead.count(&ins[i])) next.push_back(ins[i]);
        }
        if (b == treeBlk && t.emitAt >= ins.size()) next.insert(next.end(), body.begin(), body.end());
        ins = std::move(next);
    }
    // A phi lane other loop code reads: its value from before the graph runs, one extract a lane
    // after the header's phis, and the reads renamed to it.
    if (!c.loopReads.empty()) {
        InstrVec top;
        std::unordered_map<VReg, VReg> rename;
        std::map<std::pair<int, int>, VReg> made;
        for (const CarriedTree::Outside& o : c.loopReads) {
            const SlpElem e = c.bundles[static_cast<size_t>(o.bundle)].elem;
            auto [it, fresh] = made.try_emplace({o.bundle, o.lane}, NO_REG);
            if (fresh) {
                it->second = extractLane(vphi[static_cast<size_t>(o.bundle)], o.lane, e, W, minter, top, o.v);
                origins[it->second] = {vphi[static_cast<size_t>(o.bundle)], o.lane, W / e.bytes, e, W, H};
            }
            rename[o.v] = it->second;
        }
        header->instructions.insert(header->instructions.begin() + static_cast<ptrdiff_t>(cfgAfterPhis(*header)),
                                    top.begin(), top.end());
        applyUseRenames(cfg, rename);
    }
    std::unordered_map<VReg, const CarriedTree::Outside*> outside;
    for (const CarriedTree::Outside& o : c.outside) outside[o.v] = &o;
    auto vectorOf = [&](const CarriedTree::Outside& o) {
        return o.phi ? vphi[static_cast<size_t>(o.bundle)] : vnext[static_cast<size_t>(o.bundle)];
    };
    auto extract = [&](VReg v, InstrVec& out) {
        const CarriedTree::Outside& o = *outside.at(v);
        const SlpElem e = c.bundles[static_cast<size_t>(o.bundle)].elem;
        const VReg lane = extractLane(vectorOf(o), o.lane, e, W, minter, out, v);
        origins[lane] = {vectorOf(o), o.lane, W / e.bytes, e, W, o.phi ? H : treeC};
        return lane;
    };
    // An exit phi merging one lane from the loop with that lane's initial value from every edge
    // outside it (a rotated loop's zero-trip edge) merges whole vectors instead, as LLVM's
    // vectorizers leave a reduction's exit: one vector phi of the exit -- the loop's vector, and
    // the initial values packed on each outside edge -- and the lane extracted after the exit's
    // phis. Merged as scalars, every lane would be live at once on the loop's exit edge and every
    // initial value on the other: ddot with sixteen sums in a buffer has seventeen values for
    // sixteen XMM registers there, and the spiller takes three accumulators out of the loop.
    std::vector<std::pair<size_t, const CarriedTree::Outside*>> merged;   // (exit phi, its lane)
    for (size_t j = 0, n = cfgAfterPhis(*exit); j < n; ++j) {
        const Instruction& xp = exit->instructions[j];
        if (xp.callArgs.size() != X->predecessors.size()) continue;
        const CarriedTree::Outside* lane = nullptr;
        bool ok = true;
        for (size_t s = 0; ok && s < xp.callArgs.size(); ++s) {
            if (!inLoop.count(X->predecessors[s]->irBlock)) continue;
            auto it = outside.find(xp.callArgs[s]);
            ok = it != outside.end() && (!lane || lane == it->second);
            if (ok) lane = it->second;
        }
        for (size_t s = 0; ok && lane && s < xp.callArgs.size(); ++s)
            if (!inLoop.count(X->predecessors[s]->irBlock))
                ok = xp.callArgs[s] == c.bundles[static_cast<size_t>(lane->bundle)].inits[static_cast<size_t>(lane->lane)];
        if (ok && lane) merged.push_back({j, lane});
    }
    // Each bundle's initial vector, once: in the preheader, or -- when an exit phi merges its
    // vectors and the preheader's one predecessor also reaches the exit (a rotated loop's guard)
    // -- in that guard before its branches, so the loop's phi and the exit's read the one vector.
    CFGBlock* guard = pre->predecessors.size() == 1 ? pre->predecessors.front() : nullptr;
    std::vector<VReg> initVec(nb, NO_REG), wholeInit(nb, NO_REG);
    std::vector<bool> initInGuard(nb, false);
    // THE INITIAL VALUES ARE READ OFF THE CODE AS IT NOW IS. The loop's blocks were rebuilt
    // above, so `defIns` (taken before) points into vectors that have since moved: a tree walked
    // through it read freed instructions (blas_concurrency's gemm, a crash in initBundle). A map
    // taken here, and the trees built and emitted before any block below is edited, so every
    // instruction a tree names is still where the map says.
    const DefInstrMap defsNow = buildDefInstrMap(cfg);
    std::vector<SlpTree> trees(nb);
    std::vector<CFGBlock*> treeAt(nb, nullptr);
    std::vector<bool> treeBuilt(nb, false);
    std::vector<InstrVec> initCode(nb);
    std::vector<JoinEdges> joins(nb);
    std::vector<bool> joined(nb, false);
    for (size_t b = 0; b < nb; ++b) {
        const CarriedBundle& cb = c.bundles[b];
        const SlpElem e = cb.elem;
        const bool mergesHere = std::any_of(merged.begin(), merged.end(), [&](const auto& m) {
            return m.second->bundle == static_cast<int>(b);
        });
        initInGuard[b] = mergesHere && guard && !inLoop.count(guard->irBlock) && cfgPredSlot(X, guard) >= 0;
        const CFGBlock* homeC = initInGuard[b] ? guard : pre;
        // Initial values a tree of that block's code computes -- or of its one predecessor's, which
        // dominates it -- are that tree at the block's end (initBundle: a vector load of an SROA'd
        // init, a vector multiply of trmm's `t * b_j`); else the gather, here. Initial values that
        // are a whole vector's lanes in order (a previous loop's accumulators) are that vector: no
        // gather, in the home block or on any outside edge it dominates.
        wholeInit[b] = cb.initConst ? NO_REG : wholeVectorOf(*cfg.function, cb.inits, e, W, origins, defsNow, homeC);
        trees[b] = initTree(cb);
        treeAt[b] = const_cast<CFGBlock*>(homeC);
        if (!cb.initConst && wholeInit[b] == NO_REG) {
            std::vector<CFGBlock*> where{const_cast<CFGBlock*>(homeC)};
            if (homeC->predecessors.size() == 1) where.push_back(homeC->predecessors.front());
            for (CFGBlock* B : where) {
                SlpBlock lb(*cfg.function, defsNow, B->irBlock, kNoCheckedPairs, &origins, B, mem);
                SlpTree tree;
                std::string why;
                if (lb.initBundle(cb.inits, e, W, tree, why)) {
                    trees[b] = std::move(tree);
                    treeAt[b] = B;
                    treeBuilt[b] = true;
                    break;
                }
                CFG_DEBUG_PRINT("Slp", "%s %s: initial values not a tree here -- %s\n", cfg.function->name.c_str(),
                                B->irBlock->label.c_str(), why.c_str());
            }
            // Initial values that are phis of the home block, a join (a remainder loop's sums: the
            // zeros on the edge that skips the main loop, its combined accumulators on the other),
            // are a vector phi there: on each edge a tree of its predecessor's code, the values
            // free to be read elsewhere as initBundle allows (the scalar join the main loop's exit
            // also reads), rather than the phis gathered lane by lane.
            const std::vector<size_t> phis = treeBuilt[b] ? std::vector<size_t>{} : joinPhisOf(homeC, cb.inits);
            std::string why;
            auto build = [&](CFGBlock*, CFGBlock* B, const std::vector<VReg>& vals, SlpTree& t, std::string& w) {
                SlpBlock pb(*cfg.function, defsNow, B->irBlock, kNoCheckedPairs, &origins, B, mem);
                return pb.initBundle(vals, e, W, t, w);
            };
            if (!phis.empty()) {
                joined[b] = joinEdgeTrees(*cfg.function, const_cast<CFGBlock*>(homeC), phis, e, W, origins, defsNow, true,
                                          build, joins[b], why);
                CFG_DEBUG_PRINT("Slp", "%s %s: initial values %s\n", cfg.function->name.c_str(),
                                homeC->irBlock->label.c_str(),
                                joined[b] ? "a vector phi of this join" : ("not a vector phi here -- " + why).c_str());
            }
        }
        if (wholeInit[b] != NO_REG) {
            initVec[b] = wholeInit[b];
        } else if (joined[b]) {
            emitJoinEdges(joins[b], minter);
            initVec[b] = minter.mintVector(W);
        } else {
            std::vector<VReg> gv(trees[b].nodes.size(), NO_REG);
            emitNodes(trees[b], minter, initCode[b], gv, nullptr);
            initVec[b] = gv[static_cast<size_t>(trees[b].root)];
        }
    }
    // Every tree emitted: now the blocks may change.
    for (size_t b = 0; b < nb; ++b) {
        const CarriedBundle& cb = c.bundles[b];
        const SlpElem e = cb.elem;
        CFGBlock* at = treeAt[b];
        if (!initCode[b].empty()) {
            auto& home = at->irBlock->instructions;
            home.insert(home.begin() + static_cast<ptrdiff_t>(insertPosBeforeTerminators(home)), initCode[b].begin(),
                        initCode[b].end());
        }
        // A join's vector phi: its edges' code, the phi, and the scalar phis recorded as its lanes
        // (it is defined at the join's top, so they are its lanes wherever they are read).
        if (joined[b]) {
            insertJoinEdges(joins[b], at, e, W, origins);
            at->irBlock->instructions.insert(at->irBlock->instructions.begin(), vectorPhi(initVec[b], joins[b].in, W));
            for (size_t l = 0; l < cb.inits.size(); ++l)
                origins[cb.inits[l]] = {initVec[b], static_cast<int>(l), static_cast<int>(cb.inits.size()), e, W, at};
        }
        // A tree's initial values are its vector's lanes, for another edge that reads them (the
        // zero-trip edge's join a jump-threaded exit leaves: a phi bundle there takes the vector).
        // Recorded only when nothing in the tree's block reads them, since the vector is defined
        // at its end.
        if (treeBuilt[b]) {
            const std::unordered_set<VReg> lanes(cb.inits.begin(), cb.inits.end());
            bool readHere = false;
            VRegList uses;
            for (const Instruction& in : at->irBlock->instructions) {
                uses.clear();
                InstrAccess::getUses(in, uses);
                for (VReg u : uses) readHere = readHere || lanes.count(u) != 0;
            }
            if (!readHere)
                for (size_t l = 0; l < cb.inits.size(); ++l)
                    origins[cb.inits[l]] = {initVec[b], static_cast<int>(l), static_cast<int>(cb.inits.size()), e, W, at};
        }
        std::vector<VReg> inputs(2, NO_REG);
        inputs[latchSlot] = vnext[b];
        inputs[1 - latchSlot] = initVec[b];
        header->instructions.insert(header->instructions.begin() + static_cast<ptrdiff_t>(cfgAfterPhis(*header)),
                                    vectorPhi(vphi[b], inputs, W));
    }
    if (!merged.empty()) {
        // A bundle's initial vector on each outside edge into the exit.
        std::map<int, std::vector<VReg>> argsOf;
        auto argsFor = [&](int b) -> const std::vector<VReg>& {
            auto [it, fresh] = argsOf.try_emplace(b, X->predecessors.size(), NO_REG);
            if (!fresh) return it->second;
            const CarriedBundle& cb = c.bundles[static_cast<size_t>(b)];
            std::vector<VReg>& args = it->second;
            for (size_t s = 0; s < X->predecessors.size(); ++s) {
                CFGBlock* P = X->predecessors[s];
                if (inLoop.count(P->irBlock)) continue;
                if (initInGuard[static_cast<size_t>(b)] && P == guard) {
                    args[s] = initVec[static_cast<size_t>(b)];
                    continue;
                }
                const VReg whole = wholeInit[static_cast<size_t>(b)];
                // read off the code as it is: the inserts above and on earlier edges moved it
                if (whole != NO_REG &&
                    wholeVectorOf(*cfg.function, cb.inits, cb.elem, W, origins, buildDefInstrMap(cfg), P) == whole) {
                    args[s] = whole;
                    continue;
                }
                InstrVec code;
                std::vector<VReg> v(1, NO_REG);
                emitNodes(initTree(cb), minter, code, v, nullptr);
                auto& ins = P->irBlock->instructions;
                ins.insert(ins.begin() + static_cast<ptrdiff_t>(joinEdgeInsertPos(*P->irBlock)), code.begin(), code.end());
                args[s] = v[0];
            }
            return args;
        };
        // The exit's vector phi, by its source: a bundle's vector phi, or its latch's.
        std::map<std::pair<int, bool>, VReg> xv;
        InstrVec vphis, ext;
        std::unordered_map<VReg, VReg> rename;
        for (const auto& [j, o] : merged) {
            const SlpElem e = c.bundles[static_cast<size_t>(o->bundle)].elem;
            auto [it, fresh] = xv.try_emplace({o->bundle, o->phi}, NO_REG);
            if (fresh) {
                std::vector<VReg> in = argsFor(o->bundle);
                for (size_t s = 0; s < in.size(); ++s)
                    if (inLoop.count(X->predecessors[s]->irBlock)) in[s] = vectorOf(*o);
                it->second = minter.mintVector(W);
                vphis.push_back(vectorPhi(it->second, in, W));
            }
            const VReg rd = exit->instructions[j].rd;
            const VReg lane = extractLane(it->second, o->lane, e, W, minter, ext, rd);
            rename[rd] = lane;
            origins[lane] = {it->second, o->lane, W / e.bytes, e, W, X};
        }
        auto& xi = exit->instructions;
        for (auto r = merged.rbegin(); r != merged.rend(); ++r) xi.erase(xi.begin() + static_cast<ptrdiff_t>(r->first));
        xi.insert(xi.begin() + static_cast<ptrdiff_t>(cfgAfterPhis(*exit)), vphis.begin(), vphis.end());
        xi.insert(xi.begin() + static_cast<ptrdiff_t>(cfgAfterPhis(*exit)), ext.begin(), ext.end());
        applyUseRenames(cfg, rename);
    }
    // Any other exit phi's input from the loop: its lane on that edge, once per (edge, lane).
    std::map<CFGBlock*, InstrVec> edge;
    std::map<std::pair<CFGBlock*, VReg>, VReg> onEdge;
    for (size_t j = 0, n = cfgAfterPhis(*exit); j < n; ++j) {
        Instruction& xp = exit->instructions[j];
        for (size_t s = 0; s < xp.callArgs.size() && s < X->predecessors.size(); ++s) {
            CFGBlock* P = X->predecessors[s];
            if (!inLoop.count(P->irBlock) || !outside.count(xp.callArgs[s])) continue;
            auto [it, fresh] = onEdge.try_emplace({P, xp.callArgs[s]}, NO_REG);
            if (fresh) it->second = extract(xp.callArgs[s], edge[P]);
            xp.callArgs[s] = it->second;
        }
    }
    // The latch's on its exit edge (cfgEdgeInsertPoint: after a `jcc header`, before `jmp exit`):
    // the other edge is the back edge, to a header the latch does not dominate, so no code CSE
    // could hand them to runs without them. Any other exiting block dominates the loop code its
    // Jcc reaches, so its extracts go before its branches (joinEdgeInsertPos), fresh values dead
    // on the other edge, as the join edges' code does.
    const BasicBlock* latch = H->predecessors[latchSlot]->irBlock;
    for (auto& [P, code] : edge) {
        auto& ins = P->irBlock->instructions;
        const bool isLatch = P->irBlock == latch;
        const size_t at = isLatch ? cfgEdgeInsertPoint(*P->irBlock, exit) : joinEdgeInsertPos(*P->irBlock);
        if (!isLatch)
            CFG_DEBUG_PRINT("Slp", "%s: %zu exit-edge extract instr(s) in %s, an exiting block not the latch: "
                            "before its branches\n", cfg.function->name.c_str(), code.size(), P->irBlock->label.c_str());
        ins.insert(ins.begin() + static_cast<ptrdiff_t>(at), code.begin(), code.end());
    }
    // Every other read beyond the loop: one extract after the exit's phis (the exit is the loop's
    // alone, buildCarried saw to that), and the reads renamed to it.
    std::unordered_set<VReg> readBeyond;
    for (auto& bp : cfg.function->blocks) {
        if (inLoop.count(bp.get())) continue;
        for (const Instruction& in : bp->instructions) {
            VRegList uses;
            InstrAccess::getUses(in, uses);
            for (VReg u : uses)
                if (outside.count(u)) readBeyond.insert(u);
        }
    }
    InstrVec ext;
    std::unordered_map<VReg, VReg> rename;
    for (const CarriedTree::Outside& o : c.outside)
        if (readBeyond.count(o.v)) rename[o.v] = extract(o.v, ext);
    auto& xi = exit->instructions;
    xi.insert(xi.begin() + static_cast<ptrdiff_t>(cfgAfterPhis(*exit)), ext.begin(), ext.end());
    if (!rename.empty()) applyUseRenames(cfg, rename);
}

// A loop's accumulator bundles, one at a time (each emission rewrites the blocks the next reads):
// the loop has one preheader and one latch, its latch values in the header or the latch (each
// dominates the latch, where the vector phi's input must be ready), and one exit block, where the
// lanes read beyond the loop are extracted. The bundles vectorized.
// A loop the carried paths take: one preheader, one latch, one exit block (`exitShared` when a
// block outside the loop enters it too), and its blocks.
struct SlpLoopShape {
    CFGBlock* H = nullptr;
    CFGBlock* latch = nullptr;
    CFGBlock* pre = nullptr;
    CFGBlock* X = nullptr;
    size_t latchSlot = 0;
    bool exitShared = false;
    std::vector<BasicBlock*> blocks;
    std::unordered_set<const BasicBlock*> inLoop;
};

bool slpLoopShape(LoopInfo* L, SlpLoopShape& s) {
    if (!L || !L->header || L->backEdgeSources.size() != 1 || L->exitBlocks.size() != 1) return false;
    s.H = L->header;
    s.latch = L->backEdgeSources.front();
    s.X = L->exitBlocks.front();
    if (s.H->predecessors.size() != 2) return false;
    const int latchSlot = cfgPredSlot(s.H, s.latch);
    if (latchSlot < 0) return false;
    s.latchSlot = static_cast<size_t>(latchSlot);
    s.pre = s.H->predecessors[1 - s.latchSlot];
    if (L->contains(s.pre) || s.pre->successors.size() != 1) return false;
    s.exitShared = false;
    for (CFGBlock* p : s.X->predecessors)
        if (!L->contains(p)) s.exitShared = true;
    s.blocks.clear();
    s.inLoop.clear();
    for (CFGBlock* B : L->blocks) {
        s.blocks.push_back(B->irBlock);
        s.inLoop.insert(B->irBlock);
    }
    return true;
}

std::vector<BasicBlock*> versionLoop(CFG& cfg, AnalysisManager& am, LoopInfo* L, const std::vector<BasicBlock*>& blks,
                                     const std::set<std::pair<VReg, VReg>>& pairs, const DefInstrMap& defIns, bool& edited,
                                     std::set<std::pair<VReg, VReg>>& copyPairs);

// A one-block loop's body as one graph (SlpBlock::loopBody): emitted in place when no base pair
// needs a check; else the loop is versioned on those pairs and the graph built again in the checked
// copy, where it is emitted. Whether one was.
// A copy's original, the scalar fallback, joins `cold`.
size_t slpLoopBody(CFG& cfg, AnalysisManager& am, LoopInfo* L, DefInstrIndex& defs, CfgOfMap& cfgOf, bool trace,
                   SlpLaneOrigins& origins, const SlpMemoryFacts& mem, std::unordered_set<const BasicBlock*>& cold,
                   std::unordered_set<const BasicBlock*>& loops) {
    // Carried lanes as slp-carried's are, which turns both off (read live, as there).
    static const bool on = kSlpLoopBody.asBool();
    SlpLoopShape s;
    if (!on || !kSlpCarried.asBool() || !slpLoopShape(L, s) || s.latch != s.H || L->blocks.size() != 1) return 0;
    const char* fn = cfg.function->name.c_str();
    // At the widest of slpWidths() that builds (xmm excluded: two 8-byte lanes are no graph).
    auto build = [&](const SlpLoopShape& at, const std::set<std::pair<VReg, VReg>>& checked, CarriedTree& c) {
        for (uint8_t W : slpWidths()) {
            if (W == kXmmBytes) continue;
            SlpBlock b(*cfg.function, defs.map, at.H->irBlock, checked, &origins, at.H, mem);
            std::string why;
            c = CarriedTree{};
            if (b.loopBody(*at.H->irBlock, at.latchSlot, at.inLoop, at.X->irBlock, at.exitShared, W, c, why)) return true;
            if (trace)
                CFG_DEBUG_PRINT("Slp", "%s %s: no %d-byte loop-body graph -- %s\n", fn, at.H->irBlock->label.c_str(),
                                static_cast<int>(W), why.c_str());
        }
        return false;
    };
    CarriedTree c;
    if (!build(s, kNoCheckedPairs, c)) return 0;
    SlpLoopShape at = s;
    if (!c.t.pairs.empty()) {
        bool edited = false;
        std::set<std::pair<VReg, VReg>> pairs;   // the checked pairs, the copy's names
        const std::vector<BasicBlock*> copies = versionLoop(cfg, am, L, {s.H->irBlock}, c.t.pairs, defs.map, edited, pairs);
        if (edited) {
            defs = DefInstrIndex(cfg);
            cfgOf = buildCfgOf(cfg);
            am.getResult<DominanceAnalysis>(cfg);
        }
        if (copies.empty()) return 0;
        am.getResult<LoopAnalysis>(cfg);
        LoopInfo* CL = loopWithHeader(cfg, copies.front());
        if (!slpLoopShape(CL, at)) return 0;
        c = CarriedTree{};
        if (!build(at, pairs, c)) return 0;
        if (!c.t.pairs.empty())
            throw std::logic_error(std::string("slpLoopBody (") + fn + "): the checked copy's graph still needs a check");
    }
    VRegMinter minter(cfg);
    emitCarried(cfg, at.H, at.H, at.pre, at.X, at.latchSlot, at.inLoop, at.blocks, c, minter, origins, mem);
    loops.insert(at.H->irBlock);
    if (at.H != s.H) cold.insert(s.blocks.begin(), s.blocks.end());
    defs = DefInstrIndex(cfg);
    // One vector load per address, as slpCarried's: a fused update reads y for x's lane and again
    // for y's own, two scalar loads x's stores kept apart, and the graph emits every load before
    // its stores (slpCseVectorLoads stops at a write anyway).
    static const bool cseLoads = kSlpLoopBodyCse.asBool();
    if (cseLoads && slpCseVectorLoads(cfg, at.H->irBlock, defs.map) != 0) defs = DefInstrIndex(cfg);
    cfgOf = buildCfgOf(cfg);
    static const bool verify = kVerify.asBool();
    if (verify) defs.check(cfg, "SLP");
    if (trace)
        CFG_DEBUG_PRINT("Slp", "%s %s: a loop-body graph of %zu node(s): %zu phi bundle(s), %zu store run(s)%s\n", fn,
                        at.H->irBlock->label.c_str(), c.t.nodes.size(), c.bundles.size(), c.runs.size(),
                        at.H == s.H ? "" : ", in the checked copy");
    return 1;
}

size_t slpCarried(CFG& cfg, LoopInfo* L, DefInstrIndex& defs, bool trace, SlpLaneOrigins& origins,
                  const SlpMemoryFacts& mem) {
    // Read live, once a loop, so a test's FlagOverride reaches it (as loop-vectorize-flat-map).
    SlpLoopShape s;
    if (!kSlpCarried.asBool() || !slpLoopShape(L, s)) return 0;
    CFGBlock* H = s.H;
    CFGBlock* latch = s.latch;
    CFGBlock* X = s.X;
    CFGBlock* pre = s.pre;
    const size_t latchSlot = s.latchSlot;
    const bool exitShared = s.exitShared;
    const std::vector<BasicBlock*>& blocks = s.blocks;
    const std::unordered_set<const BasicBlock*>& inLoop = s.inLoop;
    std::vector<CFGBlock*> treeBlocks{H};
    if (latch != H) treeBlocks.push_back(latch);
    size_t done = 0;
    for (int round = 0; round < 64; ++round) {
        bool emitted = false;
        for (CFGBlock* tc : treeBlocks) {
            BasicBlock* tb = tc->irBlock;
            SlpBlock b(*cfg.function, defs.map, tb, kNoCheckedPairs, &origins, tc, mem);
            CarriedTree c;
            std::vector<std::string> why;
            bool found = false;
            {
                CFG_PASS_TIME("Slp::Carried.Search");
                found = b.carried(*H->irBlock, static_cast<size_t>(latchSlot), inLoop, X->irBlock, exitShared, c, why);
            }
            if (trace)
                for (const std::string& w : why)
                    CFG_DEBUG_PRINT("Slp", "%s %s: no accumulator bundle -- %s\n", cfg.function->name.c_str(),
                                    tb->label.c_str(), w.c_str());
            if (!found) continue;
            VRegMinter minter(cfg);
            { CFG_PASS_TIME("Slp::Carried.Emit");
              emitCarried(cfg, H, tc, pre, X, static_cast<size_t>(latchSlot), inLoop, blocks, c, minter, origins, mem); }
            // Every block the bundle touched, and a rename may reach any block beyond the loop.
            CFG_PASS_TIME("Slp::Carried.Reindex");
            CFG_PASS_COUNT("Slp::Carried.Reindexes(1ms=1)", 1);
            defs = DefInstrIndex(cfg);
            static const bool verify = kVerify.asBool();
            if (verify) defs.check(cfg, "SLP");
            ++done;
            emitted = true;
            if (trace)
                CFG_DEBUG_PRINT("Slp", "%s %s: %zu accumulator(s) carried as one vector phi (phis v%d.., emitted at %zu)\n",
                                cfg.function->name.c_str(), tb->label.c_str(), c.bundles[0].phis.size(),
                                static_cast<int>(c.bundles[0].phis.front().num()), c.t.emitAt);
            break;
        }
        if (!emitted) break;
    }
    if (done) {
        size_t merged = 0;
        for (CFGBlock* tc : treeBlocks) merged += slpCseVectorLoads(cfg, tc->irBlock, defs.map);
        if (merged) defs = DefInstrIndex(cfg);
        if (trace && merged)
            CFG_DEBUG_PRINT("Slp", "%s: %zu vector load(s) merged\n", cfg.function->name.c_str(), merged);
    }
    return done;
}

// Vectorize what a block's trees allow without new checks; the trees that need one are
// reported in `pairs`. The trees vectorized. `defs` is the function's, kept current: a tree
// emitted here rewrites only `blk`, which is all it re-reads. Rebuilt per block or per tree, a
// walk of the whole function each time, it would make the pass blocks x instructions (33 of
// 41 ms in regex._find_all, 680 blocks).
size_t slpBlock(CFG& cfg, BasicBlock* blk, DefInstrIndex& defs, const CfgOfMap& cfgOf,
                const std::set<std::pair<VReg, VReg>>& checked, SlpLaneOrigins& origins, const SlpMemoryFacts& mem,
                std::set<std::pair<VReg, VReg>>& pairs, bool trace) {
    size_t done = 0;
    for (int round = 0; round < 64; ++round) {
        SlpBlock b(*cfg.function, defs.map, blk, checked, &origins, cfgOf.at(blk), mem);
        std::vector<std::string> why;
        std::vector<SlpTree> trees = b.trees(why);
        if (trace)
            for (const std::string& w : why)
                CFG_DEBUG_PRINT("Slp", "%s %s: no tree -- %s\n", cfg.function->name.c_str(), blk->label.c_str(),
                                w.c_str());
        const SlpTree* ready = nullptr;
        for (const SlpTree& t : trees) {
            if (t.pairs.empty()) {
                ready = &t;
                break;
            }
            if (trace)
                for (const auto& [x, y] : t.pairs)
                    CFG_DEBUG_PRINT("Slp", "%s %s: a tree held for a check that v%d and v%d do not meet\n",
                                    cfg.function->name.c_str(), blk->label.c_str(), (int)x.num(), (int)y.num());
            pairs.insert(t.pairs.begin(), t.pairs.end());
        }
        if (!ready) break;
        VRegMinter minter(cfg);
        const bool anyLive = !ready->live.empty();
        emitTree(cfg, blk, cfgOf.at(blk), *ready, minter, origins);
        // The map points into instruction vectors, and the tree rewrote this block's -- and with
        // live lanes, deleted their copies anywhere.
        if (anyLive) defs = DefInstrIndex(cfg);
        else defs.refresh(cfgOf.at(blk));
        static const bool verify = kVerify.asBool();
        if (verify) defs.check(cfg, "SLP");
        ++done;
        if (trace)
            CFG_DEBUG_PRINT("Slp", "%s %s: a tree of %zu node(s) widened\n", cfg.function->name.c_str(),
                            blk->label.c_str(), ready->nodes.size());
    }
    // A rename may reach any block, so the whole map again -- only when one merged.
    if (done > 1 && slpCseVectorLoads(cfg, blk, defs.map)) defs = DefInstrIndex(cfg);
    return done;
}

// The [lo, hi) bytes a base's accesses in L sweep over its whole trip (entered: N >= 1), as
// SCEVs, or false. Nothing is expanded: versionLoop decides every base before it edits the IR.
bool baseRange(ScalarEvolution& sev, LoopInfo* L, VReg base, const DefInstrMap& defIns, const Scev*& lo,
                      const Scev*& hi) {
    const Scev* btc = sev.getBackedgeTakenCount(L);
    if (!btc) return false;
    const Scev* rb = nullptr;
    int64_t step = 0, minC = INT64_MAX, maxC = INT64_MIN;
    bool any = false;
    for (CFGBlock* B : L->blocks)
        for (const Instruction& in : B->irBlock->instructions) {
            if (!accessesMemory(in.op)) continue;   // a fused `add r, [m]` reads its base too
            const SlpAddr a = slpAddr(in, defIns);
            if (!a.ok || a.base != base) continue;
            const Scev* addr = sev.getAccessAddr(in);
            int64_t s = 0;
            const Scev* start = nullptr;
            if (!addr || !sev.affineInLoop(addr, L, s, start)) return false;
            const Scev* r = sev.rangeBaseOf(start);
            if (any && (r != rb || s != step)) return false;
            rb = r;
            step = s;
            minC = std::min(minC, ScalarEvolution::constOffsetOf(start));
            maxC = std::max(maxC, ScalarEvolution::constOffsetOf(start) + (in.size ? in.size : 8));
            any = true;
        }
    if (!any || step < 0) return false;
    // getBackedgeTakenCount answers the BODY executions N: the last iteration is N - 1 steps on.
    const Scev* sweep = sev.getMul({sev.getConstant(step), btc}, 0, false);
    lo = sev.getAdd({rb, sev.getConstant(minC)}, 0, false);
    hi = sev.getAdd({rb, sev.getConstant(maxC - step), sweep}, 0, false);
    return true;
}

// Whether two SCEVs are one value: the same node, or a difference that folds to 0.
bool sameScev(ScalarEvolution& sev, const Scev* a, const Scev* b) {
    if (a == b) return true;
    const Scev* d = sev.getMinus(a, b);
    return d->kind == ScevKind::Constant && d->constVal == 0;
}

// The bytes [start + lo, start + hi) a base's accesses in L touch in one iteration, `start`
// advancing by `step` -- any invariant step, a row pointer's `ld * 8` included -- or false. Two
// bases of one step stay the same distance apart on every iteration, so what a tree moves within
// one iteration is checked once before the loop: LLVM's diff check (RuntimePointerChecking's
// tryToCreateDiffCheck), where baseRange's sweep of the whole trip needs a constant step.
bool baseStep(ScalarEvolution& sev, LoopInfo* L, VReg base, const DefInstrMap& defIns, const Scev*& start,
              const Scev*& step, int64_t& lo, int64_t& hi) {
    bool any = false;
    lo = INT64_MAX;
    hi = INT64_MIN;
    for (CFGBlock* B : L->blocks)
        for (const Instruction& in : B->irBlock->instructions) {
            if (!accessesMemory(in.op)) continue;
            const SlpAddr a = slpAddr(in, defIns);
            if (!a.ok || a.base != base) continue;
            const Scev* addr = sev.getAccessAddr(in);
            const Scev* st = addr ? sev.stepIn(addr, L) : nullptr;
            const Scev* a0 = st ? sev.atIteration(addr, L, sev.getConstant(0)) : nullptr;
            if (!a0 || !sev.isLoopInvariant(st, L)) return false;
            const Scev* rb = sev.rangeBaseOf(a0);
            if (any && (rb != start || !sameScev(sev, st, step))) return false;
            start = rb;
            step = st;
            const int64_t off = ScalarEvolution::constOffsetOf(a0);
            lo = std::min(lo, off);
            hi = std::max(hi, off + (in.size ? in.size : 8));
            any = true;
        }
    return any;
}

// The loop L in a copy behind a check that the bases of `pairs` do not meet over the whole
// trip -- or, for two bases of one step, within any iteration (baseStep); the copies of `blks`,
// or empty when it cannot be versioned, and in `copyPairs` the pairs under the copy's names (a
// base the loop computes, a row pointer, is a fresh one there). `defIns` is current;
// `edited` says whether the IR changed, as it may even when no copy results (the ranges are
// expanded before the clone can fail), and then the caller's def pointers are stale.
std::vector<BasicBlock*> versionLoop(CFG& cfg, AnalysisManager& am, LoopInfo* L,
                                            const std::vector<BasicBlock*>& blks,
                                            const std::set<std::pair<VReg, VReg>>& pairs,
                                            const DefInstrMap& defIns, bool& edited,
                                            std::set<std::pair<VReg, VReg>>& copyPairs) {
    edited = false;
    copyPairs.clear();
    const char* fn = cfg.function->name.c_str();
    LoopCopy lc;
    if (const char* why = planLoopCopy(cfg, L, lc)) {
        CFG_DEBUG_PRINT("Slp", "%s: loop %s not versioned -- %s\n", fn, blockId(L->header).c_str(), why);
        return {};
    }
    auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);
    if (!sev) return {};
    // Every base's range decided -- found, and expandable at the preheader -- before any is
    // expanded, so a decline leaves the IR as it was.
    ScevExpander exp(cfg, *sev, am);
    struct Stepped {
        const Scev* start = nullptr;
        const Scev* step = nullptr;
        int64_t lo = 0, hi = 0;
    };
    std::map<VReg, std::optional<Stepped>> stepOf;
    auto stepped = [&](VReg base) -> const std::optional<Stepped>& {
        auto [it, fresh] = stepOf.try_emplace(base);
        if (fresh) {
            Stepped s;
            if (baseStep(*sev, L, base, defIns, s.start, s.step, s.lo, s.hi) && exp.canExpand(s.start, lc.preheader))
                it->second = s;
        }
        return it->second;
    };
    std::set<std::pair<VReg, VReg>> perIteration;   // pairs of one step, checked per iteration
    for (const auto& [x, y] : pairs) {
        const auto& sx = stepped(x);
        const auto& sy = stepped(y);
        if (sx && sy && sameScev(*sev, sx->step, sy->step)) perIteration.insert({x, y});
    }
    std::map<VReg, std::pair<const Scev*, const Scev*>> sweeps;
    for (const auto& [x, y] : pairs) {
        if (perIteration.count({x, y})) continue;
        for (VReg base : {x, y}) {
            if (sweeps.count(base)) continue;
            const Scev* lo = nullptr;
            const Scev* hi = nullptr;
            const bool ranged = baseRange(*sev, L, base, defIns, lo, hi);
            const char* why = !ranged                            ? "has no range over the trip"
                              : !exp.canExpand(lo, lc.preheader) ? "has a range whose low end does not expand"
                              : !exp.canExpand(hi, lc.preheader) ? "has a range whose high end does not expand"
                                                                 : nullptr;
            if (why) {
                CFG_DEBUG_PRINT("Slp", "%s: loop %s not versioned -- base v%d (against v%d) %s: [%s, %s)\n", fn,
                                blockId(L->header).c_str(), static_cast<int>(base.num()),
                                static_cast<int>((base == x ? y : x).num()), why,
                                ranged ? sev->str(lo).c_str() : "", ranged ? sev->str(hi).c_str() : "");
                return {};
            }
            sweeps[base] = {lo, hi};
        }
    }
    std::map<VReg, std::pair<VReg, VReg>> ranges;
    for (const auto& [base, s] : sweeps) {
        edited = true;
        const VReg lo = exp.expand(s.first, lc.preheader);
        const VReg hi = exp.expand(s.second, lc.preheader);
        if (lo == NO_REG || hi == NO_REG)
            throw std::logic_error(std::string("SLP versionLoop: ") + fn + ": a decided range of v" +
                                   std::to_string(static_cast<int>(base.num())) + " did not expand");
        ranges[base] = {lo, hi};
    }
    std::map<VReg, VReg> starts;
    for (const auto& [x, y] : perIteration)
        for (VReg base : {x, y}) {
            if (starts.count(base)) continue;
            edited = true;
            const VReg s = exp.expand(stepOf.at(base)->start, lc.preheader);
            if (s == NO_REG)
                throw std::logic_error(std::string("SLP versionLoop: ") + fn + ": a decided start of v" +
                                       std::to_string(static_cast<int>(base.num())) + " did not expand");
            starts[base] = s;
        }
    VRegMinter minter(cfg);
    if (!cloneLoopRegion(cfg, lc, CloneHeader::FreshPhis, ".slp", minter, "Slp")) return {};
    auto cloned = [&](VReg v) {
        auto it = lc.map.find(v);
        return it == lc.map.end() ? v : it->second;
    };
    for (const auto& [x, y] : pairs) copyPairs.insert(std::minmax(cloned(x), cloned(y)));
    std::vector<BasicBlock*> copies;
    for (BasicBlock* b : blks)
        if (lc.irClone.count(b)) copies.push_back(lc.irClone.at(b));
    const LoopDispatch D = makeLoopDispatch(cfg, lc, "slp.dispatch", "slp.ph", "slp.ph.fast", "Slp");
    // Disjoint: hiX <= loY or hiY <= loX, unsigned, for every pair; any meeting pair runs
    // the original. A pair of one step: d = startY - startX the same every iteration, Y's bytes
    // at or past X's (d >= hiX - loY) or below them (d <= loX - hiY), signed.
    InstrVec chk;
    VReg all = NO_REG;
    for (const auto& [x, y] : pairs) {
        const VReg a = minter.mint(1, false), b = minter.mint(1, false), ok = minter.mint(1, false);
        if (perIteration.count({x, y})) {
            const Stepped& sx = *stepOf.at(x);
            const Stepped& sy = *stepOf.at(y);
            const VReg d = minter.mint(8, false);
            chk.push_back(Instr::sub_rr(d, starts.at(y), starts.at(x)));
            chk.push_back(Instr::cmp_ri(d, sx.hi - sy.lo));
            chk.push_back(Instr::setge_r(a));
            chk.push_back(Instr::cmp_ri(d, sx.lo - sy.hi));
            chk.push_back(Instr::setle_r(b));
        } else {
            const auto [loX, hiX] = ranges.at(x);
            const auto [loY, hiY] = ranges.at(y);
            chk.push_back(Instr::cmp_rr(hiX, loY));
            chk.push_back(Instr::setbe_r(a));
            chk.push_back(Instr::cmp_rr(hiY, loX));
            chk.push_back(Instr::setbe_r(b));
        }
        Instruction o = Instr::or_rr(ok, a, b);
        o.size = 1;
        chk.push_back(o);
        if (all == NO_REG) {
            all = ok;
        } else {
            const VReg both = minter.mint(1, false);
            Instruction n = Instr::and_rr(both, all, ok);
            n.size = 1;
            chk.push_back(n);
            all = both;
        }
    }
    Instruction t = Instr::test_rr(all, all);
    t.size = 1;
    chk.push_back(t);
    Instruction je{Op::X86_JE};
    je.targetBlock = D.origPh;
    chk.push_back(je);
    chk.push_back(Instr::jmp(D.clonePh));
    D.dispatch->instructions = std::move(chk);
    mergeLoopCopyExits(cfg, lc, minter, "Slp");
    finishLoopCopy(cfg, am, lc, minter, "Slp");
    CFG_DEBUG_PRINT("Slp", "%s: loop versioned on %zu base pair(s)\n", fn, pairs.size());
    return copies;
}

// The lane `in` moves out of a vector, read back from emitExtractLane's shape: a scalar move
// (movss / movsd, or vmovd / vmovq to a GPR) of the vector itself (lane 0), of its lane k
// brought down by vshufps k (4-byte lanes) or vunpckhpd (8-byte), or of those within its
// 128-bit part p (vextractf128 / vextractf32x4 p). False for anything else -- a scalar copy's
// source is no vector (its type is the lane's own width).
bool extractedLaneOf(const Function& fn, const Instruction& in, const DefInstrMap& defs, const CFGBlock* where,
                     SlpLaneOrigin& o) {
    SlpElem e;
    switch (in.op) {
        case Op::MOVSS_RR: e = {true, 4}; break;
        case Op::MOVSD_RR: e = {true, 8}; break;
        case Op::VMOVD_RX: e = {false, 4}; break;
        case Op::VMOVQ_RX: e = {false, 8}; break;
        default: return false;
    }
    if (in.rs1 == NO_REG || !InstrAccess::isXmmVirtual(in.rs1, &fn)) return false;
    VReg half = in.rs1;
    int k = 0;
    if (const Instruction* d = defInstrOf(defs, half); d && d->rs1 != NO_REG && d->rs1 == d->rs2) {
        if (e.bytes == 8 && d->op == Op::VUNPCKHPD_RR) k = 1;
        else if (e.bytes == 4 && d->op == Op::VSHUFPS_RRRI && d->imm >= 1 && d->imm <= 3) k = static_cast<int>(d->imm);
        if (k != 0) half = d->rs1;
    }
    VReg v = half;
    int part = 0;
    if (const Instruction* h = defInstrOf(defs, half);
        h && (h->op == Op::VEXTRACTF128_RRI || h->op == Op::VEXTRACTF32X4_RRI) && h->rs1 != NO_REG) {
        part = static_cast<int>(h->imm);
        v = h->rs1;
    }
    const Function::VRegType t = fn.typeOf(v);
    if (!t.known || !t.xmm || (t.bytes != kXmmBytes && t.bytes != kYmmBytes && t.bytes != kZmmBytes)) return false;
    const int perPart = kXmmBytes / e.bytes, count = t.bytes / e.bytes;
    const int lane = part * perPart + k;
    if (part < 0 || lane >= count) return false;
    o = {v, lane, count, e, static_cast<uint8_t>(t.bytes), where};
    return true;
}

// THE EXTRACTS ALREADY THERE, recorded as their vectors' lanes before the seeds run, as LLVM's SLP
// reads an extractelement as a lane of a vector it may reuse. SRA's lane reads of a promoted
// buffer are such extracts: a 512-bit reduction's `float<128>` accumulators are eight zmm before
// SLP, and the tree over them (s[k] + s[k + 64] ...) read 128 lanes it did not know were lanes --
// 128 scalar adds, 112 of the lanes spilled (blas.sasum, 2026-12-18). `where` is the extract's
// own block: the vector, defined above it, is there too.
void recordExtractedLanes(CFG& cfg, const DefInstrMap& defs, SlpLaneOrigins& origins) {
    const Function& fn = *cfg.function;
    for (const auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        for (const Instruction& in : bp->irBlock->instructions) {
            SlpLaneOrigin o;
            if (in.rd != NO_REG && !origins.count(in.rd) && extractedLaneOf(fn, in, defs, bp.get(), o))
                origins.emplace(in.rd, o);
        }
    }
}

// THE LANE REDUCTION SEED (LLVM SLPVectorizer's HorizontalReduction, integer ops): a tree of
// one integer op that reassociates exactly -- add, and, or, xor -- in one block, its inner values
// read by the tree alone, whose leaves are every lane of one recorded vector once, is that
// vector folded in halves (emitLaneFold) and lane 0 moved to the root's register. A reduction's
// exit sums its accumulator's lanes in the order written ((s0 + s1) + (s2 + s3)), which as
// scalars extracts every lane first. FP is the lane-user seed's below: a float sum rounds in
// the order written, so only the pairing written is taken. Whether one tree was folded in `B`.
bool slpLaneReduceIn(CFG& cfg, CFGBlock* B, DefInstrIndex& defs, const SlpLaneOrigins& origins, bool trace) {
    const Function& fn = *cfg.function;
    auto& ins = B->irBlock->instructions;
    std::unordered_map<VReg, int> reads;
    VRegList uses;
    for (const auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        for (const Instruction& x : bp->irBlock->instructions) {
            uses.clear();
            InstrAccess::getUses(x, uses);
            for (VReg r : uses) ++reads[r];
        }
    }
    auto inBlock = [&](const Instruction* d) { return d && d >= ins.data() && d < ins.data() + ins.size(); };
    // From the block's end: a tree's root before its subtrees, which fold only what it does not.
    for (size_t i = ins.size(); i-- > 0;) {
        const Instruction& root = ins[i];
        const Op op = root.op;
        if (op != Op::ADD_RR && op != Op::AND_RR && op != Op::OR_RR && op != Op::XOR_RR) continue;
        if (root.rs1 == NO_REG || root.rs2 == NO_REG || InstrAccess::isXmmVirtual(root.rd, &fn)) continue;
        const uint8_t bytes = root.operandBytes();
        if (bytes != 4 && bytes != 8) continue;
        // The leaves: below the root, an op of its kind read only here is an inner node.
        std::vector<VReg> leaves, open{root.rs1, root.rs2};
        while (!open.empty() && leaves.size() <= 64) {
            const VReg v = open.back();
            open.pop_back();
            const Instruction* d = defInstrOf(defs.map, v);
            if (inBlock(d) && d->op == op && d->operandBytes() == bytes && d->rs1 != NO_REG && d->rs2 != NO_REG &&
                reads[v] == 1 && !laneOriginOf(fn, v, origins, defs.map)) {
                open.push_back(d->rs1);
                open.push_back(d->rs2);
            } else {
                leaves.push_back(v);
            }
        }
        const SlpLaneOrigin* first = laneOriginOf(fn, leaves.front(), origins, defs.map);
        if (!open.empty() || !first || first->e.fp || first->e.bytes != bytes ||
            first->count != static_cast<int>(leaves.size()) || first->count * bytes != first->width ||
            !DominanceAnalysis::dominates(first->where, B))
            continue;
        std::vector<bool> seen(leaves.size(), false);
        bool every = true;
        for (VReg leaf : leaves) {
            const SlpLaneOrigin* o = laneOriginOf(fn, leaf, origins, defs.map);
            every = every && o && o->vec == first->vec && o->lane >= 0 && o->lane < first->count &&
                    !seen[static_cast<size_t>(o->lane)];
            if (every) seen[static_cast<size_t>(o->lane)] = true;
        }
        // The vector defined above the root, when this block defines it.
        const Instruction* vd = defInstrOf(defs.map, first->vec);
        if (!every || (inBlock(vd) && static_cast<size_t>(vd - ins.data()) >= i)) continue;
        const Op packed = slpIntPacked(op, bytes);
        VRegMinter minter(cfg);
        InstrVec code;
        auto combine = [&](VReg rd, VReg a, VReg b, uint8_t size) { code.push_back(vop(packed, rd, a, b, size)); };
        const LaneFold fold = emitLaneFold(first->vec, first->width, true, bytes == 4, minter, code, combine);
        const VReg lane0 = minter.mintVector(kXmmBytes);
        combine(lane0, fold.lo, fold.up, kXmmBytes);
        Instruction mv{bytes == 8 ? Op::VMOVQ_RX : Op::VMOVD_RX};
        mv.rd = root.rd;
        mv.rs1 = lane0;
        mv.size = bytes;
        code.push_back(mv);
        if (trace)
            CFG_DEBUG_PRINT("Slp", "%s %s: %zu lanes of v%d reduced by %s as one fold\n", fn.name.c_str(),
                            B->irBlock->label.c_str(), leaves.size(), static_cast<int>(first->vec.num()),
                            opToString(op));
        ins.erase(ins.begin() + static_cast<ptrdiff_t>(i));
        ins.insert(ins.begin() + static_cast<ptrdiff_t>(i), code.begin(), code.end());
        defs = DefInstrIndex(cfg);
        return true;
    }
    return false;
}

// The registers the loop's blocks define.
std::unordered_set<VReg> regsDefinedIn(const LoopInfo* L) {
    std::unordered_set<VReg> out;
    for (const CFGBlock* b : L->blocks)
        if (b->irBlock)
            for (const Instruction& in : b->irBlock->instructions)
                if (const VReg r = InstrAccess::getDef(in); r != NO_REG) out.insert(r);
    return out;
}

// THE LANE-USER SEED. Scalar FP ops of one block that read a recorded
// vector's lanes, lane for lane -- `x_k = (lane k of A) op y_k` for every lane k of A -- are one
// vector op on A, whatever y is: another vector's lanes (a carried reduction's exit tree pairing
// lane k of one accumulator with lane k of another), a tree of the block's code (a half-width
// block over a loop's accumulators: `s[k] += x[i + k] * y[i + k]`), a constant. A vector's two
// halves pair the same way -- lane k with lane k + count/2 is the low half op the high half --
// which carries a tree down to two lanes. The bundle is built as a tree (SlpBlock::
// buildLaneUsers), its lanes are extracted into the ops' own registers and recorded, so the
// next level seeds too. Each lane computes exactly what its scalar did: no reassociation.
//
// The ops, `members` in lane order, must not read each other (an in-order sum over the lanes is
// a chain, no bundle), and nothing between the first and where the tree goes (after the last)
// may read one. Whether one bundle was vectorized in `B`.
bool slpLaneUserBundleIn(CFG& cfg, CFGBlock* B, DefInstrIndex& defs, SlpLaneOrigins& origins,
                         const SlpMemoryFacts& mem, bool trace) {
    const Function& fn = *cfg.function;
    BasicBlock* blk = B->irBlock;
    auto& ins = blk->instructions;
    // (op, vector, first lane, lanes): every lane of a vector, or one half of it.
    using Key = std::tuple<Op, VReg, int, int>;
    std::map<Key, std::vector<std::pair<int, size_t>>> groups;   // (lane in the bundle, index)
    std::map<Key, SlpLaneOrigin> shape;
    std::set<Key> invalid;   // a member read two of its lanes
    for (size_t i = 0; i < ins.size(); ++i) {
        const Instruction& in = ins[i];
        if (in.rs1 == NO_REG || in.rs2 == NO_REG || in.rs3 != NO_REG || !InstrAccess::isXmmVirtual(in.rd, &fn)) continue;
        std::set<Key> mine;
        for (VReg u : {in.rs1, in.rs2}) {
            const SlpLaneOrigin* o = laneOriginOf(fn, u, origins, defs.map);
            if (!o || !slpFpOp(in.op, o->e) || packedOf(in.op) == OpRegistry::NOP) continue;
            auto add = [&](int base, int m) {
                const Key k{in.op, o->vec, base, m};
                if (!mine.insert(k).second) invalid.insert(k);
                groups[k].push_back({o->lane - base, i});
                shape.emplace(k, *o);
            };
            add(0, o->count);
            if (o->count >= 4) {
                const int h = o->count / 2;
                add(o->lane < h ? 0 : h, h);
            }
        }
    }
    // Every instruction of the function that reads `v` through FP register copies, none a copy
    // itself, with its block.
    auto readersOf = [&](VReg v) {
        std::vector<std::pair<const CFGBlock*, const Instruction*>> out;
        for (const auto& bp : cfg.blocks) {
            if (!bp->reachable || !bp->irBlock) continue;
            for (const Instruction& x : bp->irBlock->instructions) {
                if (InstrAccess::fpCopySource(fn, x) != NO_REG) continue;
                VRegList uses;
                InstrAccess::getUses(x, uses);
                if (std::any_of(uses.begin(), uses.end(), [&](VReg u) {
                        return InstrAccess::traceSsaFpOrigin(fn, u, [&](VReg w) { return defInstrOf(defs.map, w); }) == v;
                    }))
                    out.push_back({bp.get(), &x});
            }
        }
        return out;
    };
    // Widest first: lane k of one vector with lane k of another is one whole-vector op, and its
    // halves' bundles, complete too, would split it into two.
    std::vector<Key> order;
    for (const auto& [key, lanes] : groups) order.push_back(key);
    std::stable_sort(order.begin(), order.end(), [](const Key& x, const Key& y) { return std::get<3>(x) > std::get<3>(y); });
    // One bundle: the ops at `idxs` of the block, in lane order, as one tree of `width` bytes of
    // `e`; `what` names its lanes in the trace. Whether it was vectorized.
    // `join` counts what putting the lanes back together adds (a sum's; 0 for lanes other code reads).
    // `loopDefs` as buildLaneUsers takes it.
    auto attempt = [&](const std::vector<size_t>& idxs, SlpElem e, uint8_t width, const std::string& what, int join,
                       const std::unordered_set<VReg>* loopDefs) {
        const int m = static_cast<int>(idxs.size());
        std::vector<const Instruction*> members;
        std::unordered_set<VReg> results;
        std::unordered_set<size_t> gone;
        for (size_t idx : idxs) {
            members.push_back(&ins[idx]);
            results.insert(ins[idx].rd);
            gone.insert(idx);
        }
        // A member that reads another's result is a chain.
        std::string why;
        auto readsOf = [&](const Instruction& x, const std::unordered_set<VReg>& vals) {
            VRegList uses;
            InstrAccess::getUses(x, uses);
            return std::any_of(uses.begin(), uses.end(), [&](VReg u) {
                return vals.count(InstrAccess::traceSsaFpOrigin(fn, u, [&](VReg v) { return defInstrOf(defs.map, v); }));
            });
        };
        for (const Instruction* mb : members)
            if (readsOf(*mb, results)) why = "a chain: a member reads another's result";
        // Products FpContract fuses into their one reader each (`sum += lane_k * w[k]`) cost the
        // scalar form nothing, and the vector form would round them twice: no bundle (LLVM's SLP
        // sees such a pair as one fmuladd, never the multiply alone).
        static const bool contract = kFpContract.asBool();
        if (why.empty() && contract) {
            bool allFuse = true;
            for (const Instruction* mb : members) {
                const auto rs = readersOf(mb->rd);
                const Instruction* reader = rs.size() == 1 ? rs[0].second : nullptr;
                FmaShape sh;
                if (!reader || rs[0].first != B || !fmaShapeOf(reader->op, sh) || sh.packed || sh.mul != mb->op ||
                    (reader->flags & FLAG_FP_UNFUSED)) {   // an add FpContract leaves unfused
                    allFuse = false;
                    break;
                }
            }
            if (allFuse) why = "products fp-contract fuses into their readers";
        }
        SlpTree t;
        t.elem = e;
        t.width = width;
        if (why.empty()) {
            SlpBlock b(fn, defs.map, blk, kNoCheckedPairs, &origins, B, mem);
            b.buildLaneUsers(members, insertPosBeforeTerminators(ins), join, loopDefs, t, why);
        }
        // What reads a member's result above the tree's place moves after it, with what reads
        // that in turn: a reduction's chain (`sum += lane_k * w[k]`, each add right after its
        // product, before the next lane's load) and the copies a join's phis read. Only XMM
        // register code moves -- no memory access, call or side effect, which would reorder
        // against the loads the tree moved, and nothing that defines the flags, which an XMM
        // result never does (a compare's flags have no XMM result) -- and a phi reads the value
        // at the block's end, not here (LLVM's SLP schedules a bundle's block the same way, its
        // users after it).
        std::vector<size_t> sunk;
        if (why.empty()) {
            std::unordered_set<VReg> moved = results;
            for (size_t j = 0; j < t.emitAt && why.empty(); ++j) {
                const Instruction& x = ins[j];
                if (gone.count(j) || x.op == OpRegistry::PHI || !readsOf(x, moved)) continue;
                if (!InstrAccess::isXmmVirtual(x.rd, &fn) || accessesMemory(x.op) || writesMemory(x.op) ||
                    InstrAccess::hasSideEffects(x.op) || InstrAccess::entersOtherCode(x.op)) {
                    why = "no place: a member's result is read before what the tree reads is defined (" +
                          renderInstr(x) + ")";
                    break;
                }
                sunk.push_back(j);
                moved.insert(x.rd);
            }
        }
        if (!why.empty()) {
            if (trace)
                CFG_DEBUG_PRINT("Slp", "%s %s: no lane-user bundle over %s -- %s\n", fn.name.c_str(),
                                blk->label.c_str(), what.c_str(), why.c_str());
            return false;
        }
        const std::string model = trace ? renderInstr(*members.front()) : std::string();
        VRegMinter minter(cfg);
        InstrVec code;
        std::vector<VReg> v(t.nodes.size(), NO_REG);
        emitNodes(t, minter, code, v, nullptr);
        const VReg R = v[static_cast<size_t>(t.root)];
        for (int l = 0; l < m; ++l) {
            const VReg rd = members[static_cast<size_t>(l)]->rd;
            const VReg lane = extractLane(R, l, e, t.width, minter, code, rd);
            origins[lane] = {R, l, m, e, t.width, B};
            code.push_back(e.bytes == 8 ? Instr::movsd_rr(rd, lane) : Instr::movss_rr(rd, lane));
        }
        // The readers above the tree's place follow it, in order.
        const size_t at = t.emitAt;
        for (size_t j : sunk) {
            code.push_back(ins[j]);
            gone.insert(j);
        }
        InstrVec next;
        next.reserve(ins.size() + code.size());
        for (size_t i = 0; i < ins.size(); ++i) {
            if (i == at) next.insert(next.end(), code.begin(), code.end());
            if (!gone.count(i)) next.push_back(ins[i]);
        }
        if (at == ins.size()) next.insert(next.end(), code.begin(), code.end());
        ins = std::move(next);
        defs.refresh(B);
        if (trace)
            CFG_DEBUG_PRINT("Slp", "%s %s: %d lane-user op(s) %s as one %d-byte tree of %zu node(s)\n", fn.name.c_str(),
                            blk->label.c_str(), m, model.c_str(), static_cast<int>(t.width), t.nodes.size());
        return true;
    };
    // Widest first again: a vector's halves (`s_m[0] + s_m[2]`, `s_m[1] + s_m[3]`) are one xmm
    // bundle each; the same ops over four accumulators, transposed, are two at the whole width.
    auto ownLanes = [&](bool halves) {
        for (const Key& key : order) {
            auto& lanes = groups.at(key);
            const int m = std::get<3>(key);
            if ((m != shape.at(key).count) != halves) continue;
            if (invalid.count(key) || static_cast<int>(lanes.size()) != m) continue;
            std::sort(lanes.begin(), lanes.end());
            bool complete = true;
            for (int l = 0; l < m; ++l) complete = complete && lanes[static_cast<size_t>(l)].first == l;
            if (!complete) continue;
            const SlpLaneOrigin& s = shape.at(key);
            std::vector<size_t> idxs;
            for (const auto& [lane, idx] : lanes) idxs.push_back(idx);
            const uint8_t width = m == s.count ? s.width : s.width == kZmmBytes ? kYmmBytes : kXmmBytes;   // a half's width
            const std::string what = "v" + std::to_string(static_cast<int>(std::get<1>(key).num())) + " (lanes " +
                                     std::to_string(std::get<2>(key)) + ".." + std::to_string(std::get<2>(key) + m - 1) + ")";
            if (attempt(idxs, s.e, width, what, 0, nullptr)) return true;
        }
        return false;
    };
    // Whether the reduction of `vecs` (`levels` lanes of `e` each) that `idxs` start reaches a
    // lane-wise op of another operand (`c[m] - d[m]`): its results, followed through the ops
    // that combine only lanes of `vecs` and their sums (the reduction's later levels, in any
    // block) and through join phis that stay vectors, meet an FP op with a packed form whose
    // other operand is not
    // the reduction's. Such an op is a lane-user bundle on the transposed vector (the Cholesky
    // panel's downstream, scalar without it: 475M against 376M cycles). Without one, every
    // result goes to scalar code (a loop's phi, a store): the vectors' own folds
    // (ownLanes(true)) make those scalars with as many instructions and a shorter chain than
    // the transpose's shuffles (a gemv row block's sums: 24 instructions either way, +2.6%
    // cycles transposed).
    auto feedsVectorOp = [&](const std::vector<size_t>& idxs, const std::vector<VReg>& vecs, SlpElem e, int levels) {
        std::unordered_set<VReg> family;
        std::vector<VReg> open;
        for (size_t i : idxs) {
            family.insert(ins[i].rd);
            open.push_back(ins[i].rd);
        }
        // A lane of `vecs`, or an FP op of two such values (the other column group's sums), at
        // most `levels` ops above the lanes: a reduction of a vector's lanes has fewer, even
        // written one lane at a time.
        std::unordered_set<VReg> outside;
        std::function<bool(VReg, int)> ofReductionAt = [&](VReg u, int depth) {
            // The lane first: a recorded extract is the copy after its shuffle, which tracing passes.
            const SlpLaneOrigin* o = laneOriginOf(fn, u, origins, defs.map);
            const VReg v = InstrAccess::traceSsaFpOrigin(fn, u, [&](VReg w) { return defInstrOf(defs.map, w); });
            if (family.count(v)) return true;
            if (outside.count(v)) return false;
            if (o) {
                const bool mine = std::find(vecs.begin(), vecs.end(), o->vec) != vecs.end();
                if (trace && !mine)
                    CFG_DEBUG_PRINT("Slp", "%s %s: v%d is lane %d of v%d, not of the transposed vectors\n",
                                    fn.name.c_str(), blk->label.c_str(), static_cast<int>(v.num()), o->lane,
                                    static_cast<int>(o->vec.num()));
                return mine;
            }
            const Instruction* d = defInstrOf(defs.map, v);
            if (!d || depth >= levels || d->op == OpRegistry::PHI || d->rs1 == NO_REG || d->rs2 == NO_REG ||
                d->rs3 != NO_REG || packedOf(d->op) == OpRegistry::NOP) {
                if (trace)
                    CFG_DEBUG_PRINT("Slp", "%s %s: v%d is not the reduction's (%s)\n", fn.name.c_str(),
                                    blk->label.c_str(), static_cast<int>(v.num()),
                                    d ? renderInstr(*d).c_str() : "no def");
                outside.insert(v);
                return false;
            }
            if (!ofReductionAt(d->rs1, depth + 1) || !ofReductionAt(d->rs2, depth + 1)) {
                outside.insert(v);
                return false;
            }
            family.insert(v);
            return true;
        };
        auto ofReduction = [&](VReg u) { return ofReductionAt(u, 0); };
        while (!open.empty()) {
            const VReg v = open.back();
            open.pop_back();
            for (const auto& [rb, x] : readersOf(v)) {
                // A join's phi carries the vector on when its phi bundle can form: every edge's
                // value a constant (the panel's zeros), a recorded lane or the reduction's own. A
                // loop-vectorized tail's result on another edge (gemv's `d[k]` after its tail
                // loop) leaves the merged values scalars.
                if (x->op == OpRegistry::PHI && isJoin(rb)) {
                    const bool carried = std::all_of(x->callArgs.begin(), x->callArgs.end(), [&](VReg a) {
                        int64_t bits = 0;
                        return laneOriginOf(fn, a, origins, defs.map) || constantBits(a, defs.map, e.bytes == 8, bits) ||
                               ofReduction(a);
                    });
                    if (carried && family.insert(x->rd).second) open.push_back(x->rd);
                    continue;
                }
                if (x->op == OpRegistry::PHI || x->rs1 == NO_REG || x->rs2 == NO_REG || x->rs3 != NO_REG ||
                    !InstrAccess::isXmmVirtual(x->rd, &fn) || packedOf(x->op) == OpRegistry::NOP)
                    continue;   // a scalar use: a phi, a store, a conversion, a call's argument
                if (!ofReduction(x->rs1) || !ofReduction(x->rs2)) {
                    if (trace) {
                        auto def = [&](VReg u) {
                            const Instruction* d = defInstrOf(defs.map, u);
                            return d ? renderInstr(*d) : std::string("none");
                        };
                        CFG_DEBUG_PRINT("Slp", "%s %s: a transposed reduction reaches a vector op in %s (%s; %s; %s)\n",
                                        fn.name.c_str(), blk->label.c_str(), rb->irBlock->label.c_str(),
                                        renderInstr(*x).c_str(), def(x->rs1).c_str(), def(x->rs2).c_str());
                    }
                    return true;
                }
                if (family.insert(x->rd).second) open.push_back(x->rd);
            }
        }
        return false;
    };
    // TRANSPOSED: ops of one form each reading lane k of a different recorded vector -- each
    // vector's own lanes combined (`s_m[0] + s_m[2]` for m = 0..3, a reduction of four
    // accumulators written column by column) -- are one vector op on the columns (Transpose
    // nodes). Grouped by op and the lanes they read, in block order, VF at a time.
    auto transposed = [&] {
        static const bool on = kSlpTranspose.asBool();
        if (!on) return false;
        using TKey = std::tuple<Op, int, int, int, uint8_t, uint8_t>;   // op, rs1's lane, rs2's (-1: none), count, width, bytes
        std::map<TKey, std::vector<std::pair<size_t, VReg>>> columns;     // each op's index and its vector
        std::map<TKey, SlpElem> columnElem;
        for (size_t i = 0; i < ins.size(); ++i) {
            const Instruction& in = ins[i];
            if (in.rs1 == NO_REG || in.rs2 == NO_REG || in.rs3 != NO_REG || !InstrAccess::isXmmVirtual(in.rd, &fn)) continue;
            const SlpLaneOrigin* a = laneOriginOf(fn, in.rs1, origins, defs.map);
            const SlpLaneOrigin* b = laneOriginOf(fn, in.rs2, origins, defs.map);
            const SlpLaneOrigin* o = a ? a : b;
            if (!o || !slpFpOp(in.op, o->e) || packedOf(in.op) == OpRegistry::NOP) continue;
            if (a && b && (!(a->e == b->e) || a->count != b->count || a->width != b->width)) continue;
            const TKey k{in.op, a ? a->lane : -1, b ? b->lane : -1, o->count, o->width, o->e.bytes};
            columns[k].push_back({i, o->vec});
            columnElem.emplace(k, o->e);
        }
        for (const auto& [key, list] : columns) {
            const size_t vf = static_cast<size_t>(std::get<3>(key));
            for (size_t c = 0; c + vf <= list.size(); c += vf) {
                std::vector<size_t> idxs;
                std::vector<VReg> vecs;
                for (size_t l = 0; l < vf; ++l) {
                    if (std::find(vecs.begin(), vecs.end(), list[c + l].second) != vecs.end()) break;
                    vecs.push_back(list[c + l].second);
                    idxs.push_back(list[c + l].first);
                }
                if (idxs.size() != vf) continue;   // two lanes of one vector: a bundle of its own lanes
                const std::string what = "lanes " + std::to_string(std::get<1>(key)) + "/" +
                                         std::to_string(std::get<2>(key)) + " of " + std::to_string(vf) +
                                         " vectors from v" + std::to_string(static_cast<int>(vecs.front().num()));
                if (!feedsVectorOp(idxs, vecs, columnElem.at(key), std::get<3>(key))) {
                    if (trace)
                        CFG_DEBUG_PRINT("Slp", "%s %s: no transposed bundle over %s -- its results reach only scalar "
                                        "code (the vectors' own folds)\n", fn.name.c_str(), blk->label.c_str(), what.c_str());
                    continue;
                }
                if (attempt(idxs, columnElem.at(key), std::get<4>(key), what, 0, nullptr)) return true;
            }
        }
        return false;
    };
    // SUMS: an FP add whose operands, 2 or 3 levels of adds down, are 4 or 8 like ops read only
    // by it -- `(a0*b0 + a2*b2) + (a1*b1 + a3*b3)`, the balanced form a small dot product is
    // written in -- starts a bundle no store or recorded lane does (LLVM's HorizontalReduction,
    // which reassociates; here the pairing is the source's). The operands take their lanes in
    // bit-reversed order, so each add above pairs lane k with lane k + half: the vector's own
    // halves fold it next (ownLanes(true)), down to two lanes and the root.
    auto sums = [&] {
        static const bool on = kSlpSums.asBool();
        if (!on) return false;
        static const bool hoist = kSlpHoistSplats.asBool();
        std::optional<std::unordered_set<VReg>> loopDefs;   // read at the first sum
        bool defsKnown = false;
        auto origin = [&](VReg u) {
            return InstrAccess::traceSsaFpOrigin(fn, u, [&](VReg w) { return defInstrOf(defs.map, w); });
        };
        auto indexOf = [&](VReg u) -> size_t {   // the block's instruction defining it, or its size
            const Instruction* d = defInstrOf(defs.map, origin(u));
            return d && d >= ins.data() && d < ins.data() + ins.size() ? static_cast<size_t>(d - ins.data()) : ins.size();
        };
        for (size_t i = ins.size(); i-- > 0;) {
            const Op add = ins[i].op;
            if (add != Op::ADDSD_RR && add != Op::ADDSS_RR) continue;
            const SlpElem e{true, static_cast<uint8_t>(add == Op::ADDSD_RR ? 8 : 4)};
            std::vector<std::vector<size_t>> levels;   // the operands 1, 2, 3 levels below the root
            std::vector<size_t> open{i};
            for (int depth = 1; depth <= 3; ++depth) {
                std::vector<size_t> next;
                for (size_t p : open) {
                    if (ins[p].op != add || ins[p].rs1 == NO_REG || ins[p].rs2 == NO_REG) break;
                    next.push_back(indexOf(ins[p].rs1));
                    next.push_back(indexOf(ins[p].rs2));
                }
                const bool like = next.size() == 2 * open.size() && next.front() < ins.size() &&
                                  slpFpOp(ins[next.front()].op, e) && packedOf(ins[next.front()].op) != OpRegistry::NOP &&
                                  std::set<size_t>(next.begin(), next.end()).size() == next.size() &&
                                  std::all_of(next.begin(), next.end(), [&](size_t x) {
                                      return x < ins.size() && ins[x].op == ins[next.front()].op &&
                                             !laneOriginOf(fn, ins[x].rd, origins, defs.map);
                                  });
                if (!like) break;
                levels.push_back(next);
                open = next;
            }
            // Values from outside the loop are packed once, at its entry, where that pack can move.
            LoopInfo* L = B->loop;
            if (levels.size() >= 2 && !defsKnown && L && hoist && loopEntryPred(L)) loopDefs = regsDefinedIn(L);
            defsKnown = defsKnown || levels.size() >= 2;
            // Four operands at least (LLVM's ReductionLimit): a pair saves one instruction, and its load
            // reads two values often just stored apart, which no store forwards (geom.norm, 4x).
            for (size_t k = levels.size(); k >= 2; --k) {
                const std::vector<size_t>& at = levels[k - 1];
                const size_t width = at.size() * e.bytes;
                const std::vector<uint8_t>& widths = slpWidths();
                if (std::find(widths.begin(), widths.end(), width) == widths.end()) continue;
                if (std::any_of(at.begin(), at.end(), [&](size_t x) { return readersOf(ins[x].rd).size() != 1; })) continue;
                std::vector<size_t> idxs(at.size());
                for (size_t l = 0; l < at.size(); ++l) {
                    size_t rev = 0;
                    for (size_t b = 0; b < k; ++b) rev |= ((l >> b) & 1) << (k - 1 - b);
                    idxs[rev] = at[l];
                }
                const std::string what = "a sum's " + std::to_string(at.size()) + " operands under v" +
                                         std::to_string(static_cast<int>(ins[i].rd.num()));
                // The lanes back to one value: a shuffle and an add a halving, for the adds between.
                if (attempt(idxs, e, static_cast<uint8_t>(width), what,
                            2 * static_cast<int>(k) - (static_cast<int>(at.size()) - 1), loopDefs ? &*loopDefs : nullptr))
                    return true;
            }
        }
        return false;
    };
    if (ownLanes(false)) return true;
    if (transposed()) return true;
    return ownLanes(true) || sums();
}

// THE PHI NODE: VF phis of a join whose inputs on one edge are a
// recorded vector's lanes, in order, become one vector phi -- LLVM SLPVectorizer's PHI bundle,
// GCC's gphi node, each with one child bundle per incoming edge. An edge's values are a
// recorded vector's lanes again (nothing emitted), or a tree of its predecessor's code built
// there (buildValues: a Const, Load, Op...). The vector phi's lanes are extracted after the
// join's phis and recorded, so a later bundle or a lane-user seed reads them as a vector; the
// scalar phis go, and the trees' scalar code, which only they read, is left to DCE. A loop
// header is not a join here: its back edge is a carried bundle (slpCarried). Whether one
// bundle was vectorized.
bool slpPhiBundleAt(CFG& cfg, CFGBlock* J, DefInstrIndex& defs, SlpLaneOrigins& origins,
                    const SlpMemoryFacts& mem, const std::unordered_set<const BasicBlock*>& cold, bool trace) {
    const Function& fn = *cfg.function;
    BasicBlock* jb = J->irBlock;
    const size_t np = J->predecessors.size();
    for (CFGBlock* P : J->predecessors)
        if (DominanceAnalysis::dominates(J, P)) return false;
    const size_t nphis = cfgAfterPhis(*jb);
    for (size_t s = 0; s < np; ++s) {
        // On edge s, the phis whose input is a lane of each recorded vector: (lane, phi).
        std::map<VReg, std::vector<std::pair<int, size_t>>> byVec;
        std::map<VReg, SlpLaneOrigin> shape;
        for (size_t p = 0; p < nphis; ++p) {
            const Instruction& ph = jb->instructions[p];
            // A phi already a vector's lane (a carried bundle's initial values) is merged.
            if (ph.op != OpRegistry::PHI || ph.callArgs.size() != np || origins.count(ph.rd)) continue;
            if (const SlpLaneOrigin* o = laneOriginOf(fn, ph.callArgs[s], origins, defs.map)) {
                // A phi of the lane's class: an FP lane's an XMM value, an integer lane's a GPR
                // of the lane's width (LLVM bundles phis of any vectorizable type). Its type's
                // width, not its size: a phi moves a whole register.
                const bool xmm = InstrAccess::isXmmVirtual(ph.rd, &fn);
                const Function::VRegType t = fn.typeOf(ph.rd);
                if (o->e.fp ? !xmm : (xmm || !t.known || t.bytes != o->e.bytes)) continue;
                byVec[o->vec].push_back({o->lane, p});
                shape.emplace(o->vec, *o);
            }
        }
        for (auto& [vec, members] : byVec) {
            const SlpLaneOrigin o = shape.at(vec);
            if (static_cast<int>(members.size()) != o.count) continue;
            std::sort(members.begin(), members.end());
            bool complete = true;
            for (size_t l = 0; l < members.size(); ++l) complete = complete && members[l].first == static_cast<int>(l);
            if (!complete) continue;
            std::vector<size_t> bundle;
            std::unordered_set<const Instruction*> consumers;
            for (const auto& m : members) {
                bundle.push_back(m.second);
                consumers.insert(&jb->instructions[m.second]);
            }
            // Each edge: the vector its values already are, or a tree of its predecessor's code
            // whose values only these phis read.
            JoinEdges edges;
            std::string why;
            auto build = [&](CFGBlock* P, CFGBlock*, const std::vector<VReg>& vals, SlpTree& t, std::string& w) {
                SlpBlock b(fn, defs.map, P->irBlock, kNoCheckedPairs, &origins, P, mem);
                return b.buildValues(vals, joinEdgeInsertPos(*P->irBlock), consumers, cold.count(P->irBlock) != 0, t, w);
            };
            if (!joinEdgeTrees(fn, J, bundle, o.e, o.width, origins, defs.map, false, build, edges, why)) {
                if (trace)
                    CFG_DEBUG_PRINT("Slp", "%s %s: no phi bundle over v%d -- %s\n", fn.name.c_str(), jb->label.c_str(),
                                    static_cast<int>(vec.num()), why.c_str());
                continue;
            }
            VRegMinter minter(cfg);
            emitJoinEdges(edges, minter);
            insertJoinEdges(edges, J, o.e, o.width, origins);
            const std::vector<VReg>& in = edges.in;
            const VReg vphi = minter.mintVector(o.width);
            InstrVec ext;
            std::unordered_map<VReg, VReg> rename;
            for (size_t l = 0; l < bundle.size(); ++l) {
                const VReg rd = jb->instructions[bundle[l]].rd;
                const VReg lane = extractLane(vphi, static_cast<int>(l), o.e, o.width, minter, ext, rd);
                origins[lane] = {vphi, static_cast<int>(l), o.count, o.e, o.width, J};
                rename[rd] = lane;
            }
            const std::unordered_set<size_t> gone(bundle.begin(), bundle.end());
            InstrVec next;
            next.reserve(jb->instructions.size() + ext.size() + 1);
            next.push_back(vectorPhi(vphi, in, o.width));
            for (size_t i = 0; i < jb->instructions.size(); ++i) {
                if (i == nphis) next.insert(next.end(), ext.begin(), ext.end());
                if (!gone.count(i)) next.push_back(jb->instructions[i]);
            }
            if (nphis == jb->instructions.size()) next.insert(next.end(), ext.begin(), ext.end());
            jb->instructions = std::move(next);
            applyUseRenames(cfg, rename);
            defs = DefInstrIndex(cfg);
            if (trace)
                CFG_DEBUG_PRINT("Slp", "%s %s: %zu phi(s) merged as one %d-byte vector phi\n", fn.name.c_str(),
                                jb->label.c_str(), bundle.size(), static_cast<int>(o.width));
            return true;
        }
    }
    return false;
}

// trace-slp: the scalar ops still reading a recorded lane when the pass ends -- what a seed on
// lane users has to work with. Grouped by (block, op, vector,
// operand position): a group covering every lane of its vector is one whole-vector op the
// lanes could have stayed in; a group of some lanes is a partial bundle. A group whose ops
// read each other is a CHAIN (an in-order sum over the lanes), which no bundle is without
// reassociating. Copies and the extracts themselves pass a lane through and are not users, nor
// is an op whose result nothing reads; a phi user is a join no Phi bundle took.
void traceLaneUsers(CFG& cfg, const SlpLaneOrigins& origins) {
    if (origins.empty() || !cfgDebugFnMatches(cfg.function->name.c_str())) return;
    const Function& fn = *cfg.function;
    const DefInstrIndex defs(cfg);
    std::set<VReg> vectors;
    for (const auto& [lane, o] : origins) vectors.insert(o.vec);
    struct Group {
        std::set<int> lanes;
        std::vector<const Instruction*> ops;
    };
    std::map<std::tuple<const CFGBlock*, Op, VReg, size_t>, Group> groups;
    size_t users = 0, phiUsers = 0;
    VRegList uses;
    // Only a user whose result something reads: one the pass's own trees replaced is still
    // here, dead, until DCE (a phi bundle's edge tree recomputes its block's lane ops).
    std::unordered_set<VReg> read;
    for (const auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        for (const Instruction& in : bp->irBlock->instructions) {
            uses.clear();
            InstrAccess::getUses(in, uses);
            read.insert(uses.begin(), uses.end());
        }
    }
    for (const auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        for (const Instruction& in : bp->irBlock->instructions) {
            if (in.op == OpRegistry::NOP || origins.count(in.rd) || InstrAccess::fpCopySource(fn, in) != NO_REG)
                continue;
            if (in.rd != NO_REG && !read.count(in.rd)) continue;
            uses.clear();
            InstrAccess::getUses(in, uses);
            bool reads = false;
            for (size_t k = 0; k < uses.size(); ++k)
                if (const SlpLaneOrigin* o = laneOriginOf(fn, uses[k], origins, defs.map)) {
                    reads = true;
                    Group& g = groups[{bp.get(), in.op, o->vec, k}];
                    g.lanes.insert(o->lane);
                    g.ops.push_back(&in);
                }
            if (!reads) continue;
            ++users;
            if (in.op == OpRegistry::PHI) ++phiUsers;
        }
    }
    size_t whole = 0, partial = 0, partialLanes = 0, chains = 0, chainLanes = 0;
    std::map<std::string, int> wholeOps;
    for (const auto& [key, g] : groups) {
        const std::set<int>& lanes = g.lanes;
        if (lanes.size() < 2) continue;
        std::set<VReg> defsOf;
        for (const Instruction* op : g.ops) defsOf.insert(op->rd);
        bool chained = false;
        for (const Instruction* op : g.ops) {
            uses.clear();
            InstrAccess::getUses(*op, uses);
            for (VReg u : uses)
                if (defsOf.count(InstrAccess::traceSsaFpOrigin(fn, u, [&](VReg v) { return defInstrOf(defs.map, v); })))
                    chained = true;
        }
        if (chained) {
            ++chains;
            chainLanes += lanes.size();
            continue;
        }
        int count = 0;
        for (const auto& [lane, o] : origins)
            if (o.vec == std::get<2>(key)) { count = o.count; break; }
        if (static_cast<int>(lanes.size()) == count) {
            ++whole;
            ++wholeOps[opToString(std::get<1>(key))];
            for (const Instruction* op : g.ops) {
                CFG_DEBUG_PRINT("Slp", "  whole-vector bundle over v%d in %s: %s\n", static_cast<int>(std::get<2>(key).num()),
                                std::get<0>(key)->irBlock->label.c_str(), renderInstr(*op).c_str());
                uses.clear();
                InstrAccess::getUses(*op, uses);
                for (VReg u : uses) {
                    const Instruction* d = defInstrOf(defs.map, u);
                    const SlpLaneOrigin* o = laneOriginOf(fn, u, origins, defs.map);
                    CFG_DEBUG_PRINT("Slp", "      operand v%d: %s%s\n", static_cast<int>(u.num()),
                                    d ? renderInstr(*d).c_str() : "(no def)",
                                    o ? (" -- lane " + std::to_string(o->lane) + " of v" +
                                         std::to_string(static_cast<int>(o->vec.num()))).c_str() : "");
                }
            }
        } else {
            ++partial;
            partialLanes += lanes.size();
        }
    }
    std::string ops;
    for (const auto& [name, n] : wholeOps) ops += " " + name + "x" + std::to_string(n);
    std::fprintf(stderr,
                 "[trace-slp] %s: %zu lanes of %zu vectors; %zu scalar users (%zu phis); "
                 "whole-vector bundles %zu (%s ); partial bundles %zu (%zu lanes); chains %zu (%zu lanes)\n",
                 fn.name.c_str(), origins.size(), vectors.size(), users, phiUsers, whole, ops.c_str(), partial,
                 partialLanes, chains, chainLanes);
}

// A pack a tree made inside a loop of values from outside it -- a splat's broadcast and the
// GPR-to-XMM lift under it, or a gather's shuffles -- moves to the loop's entry. The trees are
// emitted at their place in
// the block, so a hand-unrolled loop's `x[i + k] += a * y[i + k]` would re-broadcast `a` every
// iteration (slp-hoist-splats); LLVM gets this from the LICM it runs after unrolling and SLP.
// These ops read no memory, write no flags and cannot fault, so the entry block may run them
// on a path that skips the loop. Innermost loops first: a pack leaving one may then leave its
// parent too.
static size_t hoistInvariantPacks(CFG& cfg, AnalysisManager& am, bool trace) {
    am.invalidate();
    am.getResult<LoopAnalysis>(cfg);
    std::vector<LoopInfo*> loops;
    for (auto& Lp : cfg.loops)
        if (Lp->header) loops.push_back(Lp.get());
    std::stable_sort(loops.begin(), loops.end(), [](LoopInfo* a, LoopInfo* b) { return a->depth() > b->depth(); });
    auto isPack = [](const Instruction& in) {
        switch (in.op) {
            case Op::VBROADCASTSS_RR: case Op::VBROADCASTSD_RR: case Op::VMOVQ_XR: case Op::VMOVD_XR:
                return in.rs2 == NO_REG;
            case Op::VUNPCKLPD_RR: case Op::VUNPCKLPS_RR: case Op::VINSERTF128_RRRI: case Op::VINSERTF64X4_RRRI:
                return in.rs2 != NO_REG;
            default:
                return false;
        }
    };
    size_t moved = 0;
    for (LoopInfo* L : loops) {
        CFGBlock* pre = loopEntryPred(L);
        if (!pre || !pre->irBlock) continue;
        std::unordered_set<VReg> definedIn = regsDefinedIn(L);
        for (bool again = true; again;) {
            again = false;
            for (CFGBlock* b : L->blocks) {
                if (!b->irBlock) continue;
                InstrVec& ins = b->irBlock->instructions;
                for (size_t i = 0; i < ins.size(); ++i) {
                    const VReg a = ins[i].rs1, c = ins[i].rs2;
                    if (!isPack(ins[i]) || !x64::isVirtualReg(a) || definedIn.count(a)) continue;
                    if (c != NO_REG && (!x64::isVirtualReg(c) || definedIn.count(c))) continue;
                    const Instruction s = ins[i];
                    ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(i));
                    InstrVec& pins = pre->irBlock->instructions;
                    pins.insert(pins.begin() + static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(pins)), s);
                    definedIn.erase(s.rd);
                    ++moved;
                    again = true;
                    if (trace)
                        CFG_DEBUG_PRINT("Slp", "%s: %s out of loop@%s to %s\n", cfg.function->name.c_str(),
                                        renderInstr(s).c_str(), blockId(L->header).c_str(), blockId(pre).c_str());
                    --i;
                }
            }
        }
    }
    if (moved) am.invalidate();
    return moved;
}

Flag kSlpSinkExtracts{"slp-sink-extracts", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                      "after SLP, a lane extract is made again just before its first reader in its block"};

// EACH LANE AT ITS READER, as LLVM's SLP inserts an out-of-tree extract before its user. The
// pass extracts a vector's lanes where it ends (a loop's accumulators at the top of its exit),
// and SRA's copies of a by-value buffer stand between each lane and the op reading it; extracted
// there, every lane is live at once (a 64-lane in-order sum spilled 52). So each recorded extract
// read by a non-copy op later in its own block is made again just before the first such reader,
// which with the ones after it reads the new lane, through the copies it read before; the old
// extract and the copies are left to DCE. A lane read only by a phi or another block keeps its
// place. The ops read no memory, write no flags and cannot fault, and the vector, defined above
// the old extract, dominates the new one: only where the lane is made moves, never an op over it.
static size_t sinkLaneExtracts(CFG& cfg, SlpLaneOrigins& origins, bool trace) {
    const Function& fn = *cfg.function;
    DefInstrIndex defs(cfg);
    VRegMinter minter(cfg);
    size_t moved = 0;
    VRegList uses;
    for (auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        InstrVec& ins = bp->irBlock->instructions;
        std::unordered_map<VReg, size_t> defAt;   // each recorded extract this block defines
        for (size_t i = 0; i < ins.size(); ++i)
            if (ins[i].rd != NO_REG && origins.count(ins[i].rd)) defAt.emplace(ins[i].rd, i);
        if (defAt.empty()) continue;
        const size_t body = cfgAfterPhis(*bp->irBlock);
        auto realReader = [&](size_t i) { return i >= body && InstrAccess::fpCopySource(fn, ins[i]) == NO_REG; };
        std::unordered_map<VReg, size_t> first;   // its first non-copy reader past the extract
        for (size_t i = body; i < ins.size(); ++i) {
            if (!realReader(i)) continue;
            uses.clear();
            InstrAccess::getUses(ins[i], uses);
            for (VReg r : uses) {
                const VReg x = laneOf(fn, r, origins, defs.map);
                const auto d = x != NO_REG ? defAt.find(x) : defAt.end();
                if (d != defAt.end() && d->second + 1 < i) first.emplace(x, i);
            }
        }
        if (first.empty()) continue;
        std::vector<std::pair<size_t, VReg>> order;
        for (const auto& [x, i] : first) order.emplace_back(i, x);
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first < b.first : a.second.num() < b.second.num();
        });
        std::unordered_map<size_t, InstrVec> made;   // the new extracts, by the reader they precede
        std::unordered_map<VReg, VReg> fresh;
        for (const auto& [i, x] : order) {
            const SlpLaneOrigin o = origins.at(x);
            fresh[x] = extractLane(o.vec, o.lane, o.e, o.width, minter, made[i], x);
        }
        // The readers renamed before the inserts move the instructions laneOf's index points at.
        for (size_t i = body; i < ins.size(); ++i) {
            if (!realReader(i)) continue;
            InstrAccess::forEachUseSlot(ins[i], [&](VReg& v) {
                const VReg x = laneOf(fn, v, origins, defs.map);
                const auto f = x != NO_REG ? fresh.find(x) : fresh.end();
                if (f != fresh.end() && first.at(x) <= i) v = f->second;
            });
        }
        for (const auto& [x, nx] : fresh) {
            SlpLaneOrigin o = origins.at(x);
            o.where = bp.get();
            origins[nx] = o;
        }
        InstrVec next;
        next.reserve(ins.size() + 4 * made.size());
        for (size_t i = 0; i < ins.size(); ++i) {
            if (auto m = made.find(i); m != made.end()) next.insert(next.end(), m->second.begin(), m->second.end());
            next.push_back(ins[i]);
        }
        ins = std::move(next);
        moved += fresh.size();
        if (trace)
            CFG_DEBUG_PRINT("Slp", "%s: %zu lane extract(s) of %s made again at their first reader\n", fn.name.c_str(),
                            fresh.size(), blockId(bp.get()).c_str());
    }
    return moved;
}

size_t runSlpVectorizer(CFG& cfg, AnalysisManager& am, std::unordered_set<const BasicBlock*>& loops) {
    static const bool on = kSlpVectorize.asBool();
    if (!on || !cfg.function) return 0;
    const bool trace = cfgDebugActive();
    size_t done = 0;
    // Blocks of innermost loops first, which may version; then every other block, in place.
    am.getResult<LoopAnalysis>(cfg);
    // A recorded lane is reused only where its vector's block dominates the use.
    am.getResult<DominanceAnalysis>(cfg);
    std::vector<BasicBlock*> loopBlocks;
    std::vector<CFGBlock*> headBlocks;
    for (auto& Lp : cfg.loops)
        if (Lp->children.empty() && Lp->header) {
            headBlocks.push_back(Lp->header);
            for (CFGBlock* B : Lp->blocks) loopBlocks.push_back(B->irBlock);
        }
    // In dominator-tree preorder, so a loop whose lanes a later loop reads (its accumulators as
    // that loop's initial values) has recorded them first.
    std::sort(headBlocks.begin(), headBlocks.end(), [](const CFGBlock* x, const CFGBlock* y) { return x->domPre < y->domPre; });
    std::vector<BasicBlock*> heads;
    for (CFGBlock* h : headBlocks) heads.push_back(h->irBlock);
    DefInstrIndex defs(cfg);
    CfgOfMap cfgOf = buildCfgOf(cfg);
    SlpLaneOrigins origins;   // every lane the pass extracts, for the Lanes node and the seeds
    const SlpMemoryFacts mem(cfg, am);   // the watermark now, the escape facts when first asked
    recordExtractedLanes(cfg, defs.map, origins);
    // The loops SLP versioned out, whose vectorized copies run when the check passes: the scalar
    // fallback, an edge from which a phi bundle may gather.
    std::unordered_set<const BasicBlock*> cold;
    for (BasicBlock* h : heads) {
        LoopInfo* L = loopWithHeader(cfg, h);
        if (!L) continue;
        // A one-block loop's whole body first, its carried lanes and stores as one graph. Versioning
        // recomputes the loops, so the loop is looked up again.
        size_t body = 0;
        { CFG_PASS_TIME("Slp::LoopBody");
          body = slpLoopBody(cfg, am, L, defs, cfgOf, trace, origins, mem, cold, loops); }
        if (body != 0) {
            done += body;
            continue;
        }
        L = loopWithHeader(cfg, h);
        if (!L) continue;
        const size_t before = done;
        // Its accumulators first: a bundle's tree is the latch values', which a store seed never is.
        { CFG_PASS_TIME("Slp::Carried");
          done += slpCarried(cfg, L, defs, trace, origins, mem); }
        std::vector<BasicBlock*> blocks;
        for (CFGBlock* B : L->blocks) blocks.push_back(B->irBlock);
        // Each block's trees that need a base pair checked: the loop versions once on all of
        // them, and those blocks' copies run their trees behind the check.
        std::set<std::pair<VReg, VReg>> pairs;
        std::vector<BasicBlock*> needing;
        for (BasicBlock* b : blocks) {
            CFG_PASS_TIME("Slp::LoopBlocks");
            std::set<std::pair<VReg, VReg>> mine;
            done += slpBlock(cfg, b, defs, cfgOf, kNoCheckedPairs, origins, mem, mine, trace);
            if (!mine.empty()) needing.push_back(b);
            pairs.insert(mine.begin(), mine.end());
        }
        if (done != before) loops.insert(h);
        if (pairs.empty()) continue;
        L = loopWithHeader(cfg, h);
        bool edited = false;
        std::set<std::pair<VReg, VReg>> copyPairs;
        std::vector<BasicBlock*> copies;
        if (L) {
            CFG_PASS_TIME("Slp::VersionLoop");
            copies = versionLoop(cfg, am, L, needing, pairs, defs.map, edited, copyPairs);
        }
        // The copies' blocks and the dispatch are new, and versioning rewires blocks around
        // the loop: read again whole, once per loop versioning edited -- a clone that failed
        // after the ranges were expanded included, or the next loop reads freed instructions.
        if (edited) {
            CFG_PASS_TIME("Slp::RereadAfterVersion");
            defs = DefInstrIndex(cfg);
            cfgOf = buildCfgOf(cfg);
            am.getResult<DominanceAnalysis>(cfg);   // versioning invalidated it (finishLoopCopy)
        }
        size_t inCopies = 0;
        for (BasicBlock* copy : copies) {
            CFG_PASS_TIME("Slp::Copies");
            std::set<std::pair<VReg, VReg>> left;
            inCopies += slpBlock(cfg, copy, defs, cfgOf, copyPairs, origins, mem, left, trace);
        }
        if (inCopies != 0) {
            cold.insert(blocks.begin(), blocks.end());
            loops.insert(copies.front());   // the checked copy's header
        }
        done += inCopies;
    }
    // THE DRIVER: every block in reverse post-order, so the vectors a block's
    // producers make exist when it is reached -- a join merges lanes its predecessors' trees
    // recorded, a lane user reads lanes a join merged. Each block takes its phi bundles, its
    // store trees (outside an innermost loop, whose trees ran under versioning above), then its
    // lane users, as long as one is found. A bundle records lanes an EARLIER block may read only
    // through a back edge or a later join's phi, so the sweep repeats until one finds nothing.
    // With no lane recorded there is nothing a second sweep could find.
    const std::unordered_set<BasicBlock*> inLoops(loopBlocks.begin(), loopBlocks.end());
    const bool laneUsers = kSlpLaneRepack.asBool();
    const std::vector<CFGBlock*> rpo = cfg.reversePostOrder();
    for (int sweep = 0; sweep < 64; ++sweep) {
        CFG_PASS_TIME("Slp::Sweep");
        if (cfg_pass_timer::g_accum) (*cfg_pass_timer::g_accum)["Slp::Sweeps(1ms=1)"] += 1000000;
        size_t found = 0;
        for (CFGBlock* B : rpo) {
            if (!B->irBlock || !B->reachable) continue;
            if (B->predecessors.size() >= 2) {
                CFG_PASS_TIME("Slp::Sweep.PhiBundles");
                while (slpPhiBundleAt(cfg, B, defs, origins, mem, cold, trace)) ++found;
            }
            if (!inLoops.count(B->irBlock)) {
                CFG_PASS_TIME("Slp::Sweep.Blocks");
                std::set<std::pair<VReg, VReg>> pairs;
                found += slpBlock(cfg, B->irBlock, defs, cfgOf, kNoCheckedPairs, origins, mem, pairs, trace);
            }
            if (laneUsers) {
                CFG_PASS_TIME("Slp::Sweep.LaneUsers");
                while (slpLaneUserBundleIn(cfg, B, defs, origins, mem, trace)) ++found;
                while (!origins.empty() && slpLaneReduceIn(cfg, B, defs, origins, trace)) ++found;
            }
        }
        done += found;
        if (found == 0 || origins.empty()) break;
    }
    static const bool sinkExtracts = kSlpSinkExtracts.asBool();
    if (sinkExtracts && !origins.empty()) {
        CFG_PASS_TIME("Slp::SinkExtracts");
        const size_t sunk = sinkLaneExtracts(cfg, origins, trace);
        if (sunk) am.invalidate();
        done += sunk;
    }
    static const bool traceSlp = kTraceSlp.asBool();
    if (traceSlp) traceLaneUsers(cfg, origins);
    static const bool hoistSplats = kSlpHoistSplats.asBool();
    if (done && hoistSplats) { CFG_PASS_TIME("Slp::HoistSplats"); hoistInvariantPacks(cfg, am, trace); }
    return done;
}
