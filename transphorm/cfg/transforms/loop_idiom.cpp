#include <transphorm/cfg/transforms/loop_idiom.h>

#include <inphorm/vreg_map.h>

#include <platphorm/flat_map.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>              // writesMemory: the mask idiom stores nothing
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>
#include <transphorm/target_isa.h>

#include <transphorm/cfg/analyses/affine_iv.h>        // analyzeAffineIV / latchIvCompare / latchContinueJcc
#include <transphorm/cfg/analyses/const_operand.h>    // ConstOperandResolver -- the guards' block-local constants
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>
#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analyses/scev_expander.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>                     // phi snapshot / prune / realign / collapse
#include <transphorm/cfg/transforms/cfg_simplify.h>                 // decideConstantBranch
#include <transphorm/cfg/transforms/dominating_condition.h>         // decidedByDominatingGuard
#include <transphorm/cfg/transforms/lane_logic.h>                   // LaneFn, LaneLogic: a mask's bit from its tests
#include <transphorm/cfg/transforms/loop_deletion.h>                // collectLoopDefs / anyDefUsedOutsideLoop
#include <transphorm/cfg/transforms/loop_invariance.h>              // DefBlockMap / DefInstrMap / vregInvariantInLoop
#include <transphorm/cfg/transforms/vec_build.h>                    // vop, vcmpk

#include <algorithm>
#include <bit>        // std::countr_zero: an element's shift
#include <cstdint>    // INT64_MAX: a copy's byte count
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// See loop_idiom.h for the contract.

// What a strided idiom (a fill or a copy) reads off its loop: a counted unit-step IV, the
// dedicated preheader, the one exit, the element and the address stride, and the trip.
struct StridedLoop {
    LoopInfo* L = nullptr;
    CFGBlock* pre = nullptr;        // dedicated preheader: `jmp header`, nothing else
    CFGBlock* exit = nullptr;
    CFGBlock* latch = nullptr;      // the exit's only loop predecessor
    AffineIV iv;
    uint8_t cmpWidth = 8;           // the latch test's width: the IV's arithmetic width
    bool inclusive = false;         // `<=` / `>=` continue test
    int64_t elem = 0;               // bytes written per iteration
    int64_t stride = 0;             // address advance per iteration: +elem or -elem
    bool constTrip = false;
    int64_t trip = 0;
};

// One loop the pass will turn into a fill, everything the rewrite needs read off
// the unmodified IR.
struct FillSite : StridedLoop {
    const Scev* start = nullptr;    // the address iteration 0 stores to
    VReg value = NO_REG;            // the stored value (MOV_MR)
    bool valueIsImm = false;        // ... or a constant (MOV_MI, or a MOV_RI-defined value)
    int64_t valueImm = 0;
};

// One loop the pass will turn into a copy: what iteration 0 writes and reads.
struct CopySite : StridedLoop {
    const Scev* dstStart = nullptr;
    const Scev* srcStart = nullptr;
    // The fewest bytes handed to memcpy. A struct element's loop copies field by field and
    // loses to the call from the copy tiers' boundary; a scalar element's loop is widened by
    // the vectorizer and beats the call's ~3.4 ns floor to ~768 bytes (measured on Zen 5,
    // scripts/repro/copyn/crossover.phorm).
    int64_t minBytes = 0;
};

const char* fnNameOf(const CFG& cfg) {
    return cfg.function ? cfg.function->name.c_str() : "?";
}

bool isLoopControl(const Instruction& in) {
    return isJumpOp(in.op) || in.op == Op::CMP_RR || in.op == Op::CMP_RI;
}

// Whether `in` may do more than compute a value or steer the loop: write memory, call.
bool hasEffectInLoop(const Instruction& in) {
    if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP || isLoopControl(in)) return false;
    return InstrAccess::hasSideEffects(in.op) || writesMemory(in.op) || isAggregateMemOp(in.op);
}

// The recognizers' view of the function, one for all three until one of them edits it. Each
// part is built at the first question it answers: most functions have no counted loop, and
// most counted loops are turned down on their shape, before SCEV or a def index is asked.
class IdiomScan {
public:
    CFG& cfg;
    const char* const fn;   // the function's name, for traces

    IdiomScan(CFG& c, AnalysisManager& am) : cfg(c), fn(fnNameOf(c)), am_(am) {
        am.getResult<LoopAnalysis>(c);
        am.getResult<DominanceAnalysis>(c);
    }

    // L's counted affine IV into `out`; false when it has none.
    bool affineIv(LoopInfo* L, AffineIV& out) {
        auto it = ivs_.find(L);
        if (it == ivs_.end()) {
            if (!constDefs_) constDefs_.emplace(cfg);
            std::optional<AffineIV> found(std::in_place);
            if (!analyzeAffineIV(cfg, L, *found, *constDefs_)) found.reset();
            it = ivs_.emplace(L, std::move(found)).first;
        }
        if (!it->second) return false;
        out = *it->second;
        return true;
    }
    ScalarEvolution& sev() {
        if (!sev_) sev_ = am_.getResult<ScalarEvolutionAnalysis>(cfg);
        return *sev_;
    }
    ScevExpander& exp() {
        if (!exp_) exp_.emplace(cfg, sev(), am_);
        return *exp_;
    }
    const DefBlockMap& defBlk() {
        if (!defBlk_) defBlk_.emplace(buildDefBlockMap(cfg));
        return *defBlk_;
    }
    const DefInstrMap& defIns() {
        if (!defIns_) defIns_.emplace(buildDefInstrMap(cfg));
        return *defIns_;
    }
    // Who reads a value after its loop. The sites are applied only after the queries.
    const MentionIndex& mentions() {
        if (!mentions_) mentions_.emplace(cfg);
        return *mentions_;
    }

private:
    AnalysisManager& am_;
    std::optional<ConstDefIndex> constDefs_;
    FlatMap<LoopInfo*, std::optional<AffineIV>> ivs_;
    std::shared_ptr<ScalarEvolution> sev_;
    std::optional<ScevExpander> exp_;
    std::optional<DefBlockMap> defBlk_;
    std::optional<DefInstrMap> defIns_;
    std::optional<MentionIndex> mentions_;
};

// Is L a strided idiom's loop: innermost, a counted IV stepping by one, a dedicated
// preheader, and one exit, from the latch? Fills `s`'s loop fields and returns null when it
// is; otherwise the reason it is not, for the decline trace.
const char* recognizeStridedLoop(IdiomScan& scan, LoopInfo* L, StridedLoop& s) {
    s.L = L;
    if (!L->children.empty()) return "not innermost";
    if (!scan.affineIv(L, s.iv)) return "no counted affine IV";
    const AffineIV& iv = s.iv;
    if (iv.step != 1 && iv.step != -1) return "IV step is not +1 or -1";
    if (!iv.boundRematChain.empty()) return "the bound is defined inside the loop";
    if (iv.cmpLhs != iv.ivStepped) return "the latch does not test the stepped IV";

    // A DEDICATED preheader: the guard goes in front of the loop, so the block it
    // replaces must do nothing but enter it.
    s.pre = iv.preheader;
    if (!s.pre || !s.pre->irBlock || s.pre->successors.size() != 1 ||
        s.pre->irBlock->instructions.empty() ||
        s.pre->irBlock->instructions.back().op != Op::X86_JMP)
        return "no dedicated preheader";

    // One exit, left from the latch alone.
    s.exit = iv.exit;
    s.latch = iv.latch;
    if (!s.exit || !s.exit->irBlock) return "no exit block";
    for (CFGBlock* b : L->blocks)
        for (CFGBlock* succ : b->successors)
            if (!L->contains(succ) && (succ != s.exit || b != s.latch))
                return "more than one exit edge";
    return nullptr;
}

// Can the element count be computed ahead of the loop? Nothing the loop computes may be read
// after it (the idiom's path never runs it), the latch must test the stepped IV toward its
// bound, and the trip must be a constant or the loop provably entered. Sets the trip fields;
// null, or the reason it is not.
const char* recognizeStridedTrip(IdiomScan& scan, StridedLoop& s) {
    LoopInfo* L = s.L;
    const AffineIV& iv = s.iv;
    {
        VRegSet defs;
        collectLoopDefs(L, defs);
        if (anyDefUsedOutsideLoop(scan.mentions(), L, defs)) return "a loop value is used after the loop";
    }

    const Instruction* latchCmp = latchIvCompare(L, s.latch->irBlock, iv.ivStepped);
    if (!latchCmp) return "the latch does not compare the stepped IV exactly once";
    s.cmpWidth = (latchCmp->size == 0) ? 8 : latchCmp->size;
    const Op contOp = latchContinueJcc(s.latch->irBlock, L->header->irBlock);
    if (contOp == OpRegistry::NOP) return "the latch has no invertible conditional";
    const auto cmp = static_cast<OrderedCmp>(iv.cmpKind);
    s.inclusive = (cmp == OrderedCmp::Le || cmp == OrderedCmp::Ge);
    if ((iv.step > 0) != (cmp == OrderedCmp::Lt || cmp == OrderedCmp::Le))
        return "the latch test does not run toward the bound";

    ScalarEvolution& sev = scan.sev();
    const ScevTripCount tc = sev.getTripCount(L);
    if (tc.kind == ScevTripCount::Exact) {
        s.constTrip = true;
        s.trip = tc.trip;
        if (s.trip < 1) return "a constant trip count of zero";
        return nullptr;
    }

    // The count formula assumes the loop is entered, and the preheader only says it
    // is ENTERED, not that the continue test held there: a do-while runs once past its
    // bound. Require the rotated loop's own entry guard (or a SCEV proof).
    if (sev.isProvablyEntered(L)) return nullptr;
    Instruction entry = iv.boundIsConst ? Instr::cmp_ri(iv.ivInit, iv.boundConst)
                                        : Instr::cmp_rr(iv.ivInit, iv.boundReg);
    entry.size = latchCmp->size;
    bool taken = false;
    if (!decidedByDominatingGuard(*scan.cfg.function, L->header, entry, contOp, scan.defIns(), taken) || !taken)
        return "entry is not proven (no dominating guard on the continue test)";
    return nullptr;
}

// Is L a fill loop? Fills `s` and returns null when it is; otherwise the reason it
// is not, for the decline trace.
const char* recognizeFill(IdiomScan& scan, LoopInfo* L, int64_t minElems, FillSite& s) {
    if (const char* why = recognizeStridedLoop(scan, L, s)) return why;

    // The body: exactly one store, and nothing else that touches memory or has an
    // effect (LLVM's mayLoopAccessLocation, answered conservatively: ANY other access
    // may alias the filled range).
    const Instruction* store = nullptr;
    CFGBlock* storeBlock = nullptr;
    for (CFGBlock* b : L->blocks) {
        if (!b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP || isLoopControl(in))
                continue;
            if (in.op == Op::MOV_MR || in.op == Op::MOV_MI) {
                if (store) return "more than one store";
                store = &in;
                storeBlock = b;
                continue;
            }
            if (InstrAccess::hasSideEffects(in.op)) {
                CFG_DEBUG_PRINT("LoopIdiom", "  fill: `%s` has an effect (a fill stores through MOV_MR / MOV_MI)\n",
                                renderInstr(in).c_str());
                return "an instruction with a side effect";
            }
            if (accessesMemory(in.op) || isAggregateMemOp(in.op))
                return "another memory access";
        }
    }
    if (!store) return "no store";
    if (!DominanceAnalysis::dominates(storeBlock, s.latch))
        return "the store does not run every iteration";

    s.elem = store->operandBytes();
    if (s.elem != 1 && s.elem != 2 && s.elem != 4 && s.elem != 8) return "store width";
    if (store->op == Op::MOV_MI) {
        s.valueIsImm = true;
        s.valueImm = store->imm;
    } else {
        s.value = store->rs1;
        if (!x64::isVirtualReg(s.value)) return "the stored value is a machine register";
        const Instruction* d = defInstrOf(scan.defIns(), s.value);
        if (d && d->op == Op::MOV_RI) {
            // A constant is invariant wherever it is materialized -- including the
            // loop's own `mov v, K`, which the fill path never runs.
            s.valueIsImm = true;
            s.valueImm = d->imm;
        } else {
            if (!vregInvariantInLoop(s.value, L, scan.defBlk())) return "the stored value varies";
            if (!scan.exp().availableAt(s.value, s.pre)) return "the stored value is not available ahead of the loop";
        }
    }

    // The address: `start + stride*i` with |stride| the store's width, so the
    // iterations write one contiguous run.
    ScalarEvolution& sev = scan.sev();
    const Scev* addr = sev.getAccessAddr(*store);
    if (!addr || !sev.affineInLoop(addr, L, s.stride, s.start)) return "the address is not affine in the loop";
    if (s.stride != s.elem && s.stride != -static_cast<int64_t>(s.elem))
        return "the address does not advance by the store's width";
    // The first address must be computable ahead of the loop: its terms all dominate
    // the preheader (a frame-slot address materialized inside the body does not).
    if (!scan.exp().canExpand(s.start, s.pre)) return "the start address cannot be computed ahead of the loop";

    if (const char* why = recognizeStridedTrip(scan, s)) return why;
    if (s.constTrip && s.trip < minElems) return "a constant fill below the size threshold";
    return nullptr;
}

// A load and a store that move a value's bytes unchanged at one width: a GPR mov, or a scalar
// SSE / VEX move. An extending load (MOVX_RM: an `int` element loaded as a sign-extended
// value) counts too: its `size` is the memory width, and a store of that width writes back
// exactly the bytes it read (the caller compares the two widths).
bool isPlainCopyPair(Op ld, Op st) {
    return ((ld == Op::MOV_RM || ld == Op::MOVX_RM) && st == Op::MOV_MR) ||
           (ld == Op::MOVSD_RM && st == Op::MOVSD_MR) ||
           (ld == Op::MOVSS_RM && st == Op::MOVSS_MR) || (ld == Op::VMOVSD_RM && st == Op::VMOVSD_MR) ||
           (ld == Op::VMOVSS_RM && st == Op::VMOVSS_MR);
}

// Is L a copy loop: its body one MEM_COPY of an element, or a plain load whose value only a
// store of the same width takes, both addresses advancing by the element the same way, and
// nothing else touching memory or with an effect? Fills `s` and returns null when it is;
// otherwise the reason it is not, for the decline trace. Overlap is the run time's question
// (formCopyIdioms keeps the loop for ranges that meet); a compile-time trip below the memcpy
// tier keeps the loop here.
const char* recognizeCopy(IdiomScan& scan, LoopInfo* L, CopySite& s) {
    if (const char* why = recognizeStridedLoop(scan, L, s)) return why;

    const Instruction* block = nullptr;
    const Instruction* load = nullptr;
    const Instruction* store = nullptr;
    CFGBlock* writeBlock = nullptr;
    for (CFGBlock* b : L->blocks) {
        if (!b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP || isLoopControl(in))
                continue;
            if (in.op == OpRegistry::MEM_COPY) {
                if (block || load || store) return "more than one memory access";
                block = &in;
                writeBlock = b;
                continue;
            }
            if (isMemLoad(in.op)) {
                if (load || block) return "more than one load";
                load = &in;
                continue;
            }
            if (isMemStore(in.op)) {
                if (store || block) return "more than one store";
                store = &in;
                writeBlock = b;
                continue;
            }
            if (InstrAccess::hasSideEffects(in.op)) {
                CFG_DEBUG_PRINT("LoopIdiom", "  copy: `%s` has an effect\n", renderInstr(in).c_str());
                return "an instruction with a side effect";
            }
            if (accessesMemory(in.op) || isAggregateMemOp(in.op))
                return "another memory access";
        }
    }
    if (!writeBlock) return "no store";
    if (!DominanceAnalysis::dominates(writeBlock, s.latch))
        return "the store does not run every iteration";

    const Scev* dstAddr = nullptr;
    const Scev* srcAddr = nullptr;
    if (block) {
        if (block->imm <= 0) return "an empty element copy";
        if (!x64::isVirtualReg(block->rs1) || !x64::isVirtualReg(block->rs2))
            return "a copy address is a machine register";
        s.elem = block->imm;
        s.minBytes = static_cast<int64_t>(copyTierMemcpyMin());
        dstAddr = scan.sev().getSCEV(block->rs1);
        srcAddr = scan.sev().getSCEV(block->rs2);
    } else {
        if (!load) return "a store of no load";
        if (!isPlainCopyPair(load->op, store->op)) {
            CFG_DEBUG_PRINT("LoopIdiom", "  copy: `%s` ; `%s`\n", renderInstr(*load).c_str(),
                            renderInstr(*store).c_str());
            return "the load and the store are not one plain move";
        }
        if (store->rs1 != load->rd) return "the store does not store the loaded value";
        if (load->operandBytes() != store->operandBytes()) return "the load and the store differ in width";
        // The loaded value goes to the store and nowhere else: the copy's path never loads it.
        VRegList uses;
        for (CFGBlock* b : L->blocks) {
            if (!b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions) {
                if (&in == store) continue;
                uses.clear();
                InstrAccess::getUses(in, uses);
                if (std::find(uses.begin(), uses.end(), load->rd) != uses.end())
                    return "the loaded value is used besides the store";
            }
        }
        s.elem = load->operandBytes();
        static const int64_t scalarMin = kCopyIdiomScalarMinBytes.asInt();
        s.minBytes = scalarMin;
        dstAddr = scan.sev().getAccessAddr(*store);
        srcAddr = scan.sev().getAccessAddr(*load);
    }

    // Both addresses `start + stride*i`, one stride, |stride| the element: the iterations
    // write one contiguous run and read another.
    int64_t srcStride = 0;
    ScalarEvolution& sev = scan.sev();
    if (!dstAddr || !sev.affineInLoop(dstAddr, L, s.stride, s.dstStart))
        return "the destination is not affine in the loop";
    if (!srcAddr || !sev.affineInLoop(srcAddr, L, srcStride, s.srcStart))
        return "the source is not affine in the loop";
    if (s.stride != s.elem && s.stride != -s.elem) return "the destination does not advance by the element";
    if (srcStride != s.stride) return "the source does not advance as the destination does";
    if (!scan.exp().canExpand(s.dstStart, s.pre) || !scan.exp().canExpand(s.srcStart, s.pre))
        return "a start address cannot be computed ahead of the loop";

    if (const char* why = recognizeStridedTrip(scan, s)) return why;
    if (s.constTrip && s.trip > INT64_MAX / s.elem) return "a constant byte count that overflows";
    if (s.constTrip && s.trip * s.elem < s.minBytes) return "a constant copy below its memcpy threshold";
    return nullptr;
}

// Append to `out` the element count, as a value available at the end of the preheader.
VReg emitCount(const StridedLoop& s, ScevExpander& exp, InstrVec& out) {
    VReg count = NO_REG;
    if (s.constTrip) {
        count = exp.mint();
        out.push_back(Instr::mov_ri(count, s.trip));
    } else {
        // span = bound - init (ascending) or init - bound, at the IV's width, then
        // zero-extended: the true count is below 2^width and its top bit may be set.
        VReg bound = s.iv.boundReg;
        if (s.iv.boundIsConst) {
            bound = exp.mint();
            out.push_back(Instr::mov_ri(bound, s.iv.boundConst));
        }
        const VReg init = s.iv.ivInit;
        VReg span = exp.mint();
        out.push_back(s.iv.step > 0 ? Instr::sub_rr(span, bound, init)
                                    : Instr::sub_rr(span, init, bound));
        out.back().size = s.cmpWidth;
        if (s.cmpWidth < 8) {
            const VReg wide = exp.mint();
            Instruction ext;
            ext.op = Op::MOVX_RR;     // no FLAG_SIGNED: zero-extend
            ext.rd = wide;
            ext.rs1 = span;
            ext.size = s.cmpWidth;
            out.push_back(ext);
            span = wide;
        }
        count = span;
        if (s.inclusive) {
            count = exp.mint();
            out.push_back(Instr::add_ri(count, span, 1));
            out.back().size = 8;
        }
    }
    return count;
}

// Append to `out` `n * elem` bytes: a shift for a power of two, else a multiply.
VReg emitTimesElem(VReg n, int64_t elem, ScevExpander& exp, InstrVec& out) {
    const VReg r = exp.mint();
    if ((elem & (elem - 1)) == 0)
        out.push_back(Instr::shl_ri(r, n, static_cast<uint8_t>(std::countr_zero(static_cast<uint64_t>(elem)))));
    else
        out.push_back(Instr::imul_ri(r, n, elem));
    out.back().size = 8;
    return r;
}

// Append to `out` the lowest address the loop touches through the address whose iteration-0
// value is `addr0`: addr0 itself going up, addr0 - (count-1)*elem going down, which is where
// the forward block operation starts.
VReg emitLowAddress(const StridedLoop& s, VReg addr0, VReg count, ScevExpander& exp, InstrVec& out) {
    if (s.stride > 0) return addr0;
    const VReg m1 = exp.mint(), base = exp.mint();
    out.push_back(Instr::sub_ri(m1, count, 1));
    out.back().size = 8;
    const VReg off = emitTimesElem(m1, s.elem, exp, out);
    out.push_back(Instr::sub_rr(base, addr0, off));
    out.back().size = 8;
    return base;
}

// ---- The mask-build idiom (loop_idiom.h) ------------------------------------

// The most tables one test looks bytes up in: Teddy's four bytes, a low and a high half each.
constexpr size_t kMaxNibbleLookups = 8;

// Half of the byte at start + k as the index into a 16-entry byte table of the frame. The frame is
// mapped whole, so all 16 entries can be loaded whichever the loop reads.
struct NibbleLookup {
    const Scev* start = nullptr;
    VReg loadReg = NO_REG;          // the byte load's result
    bool high = false;              // byte >> 4, not byte & 15
    SlotAddr table;                 // its entry 0
};

// One test the loop branches on, of the byte at start + k: an equality, `(byte | orImm) == rhs`; its
// high bit, `byte >= 0x80`; or table entries that, ANDed together, are not zero.
struct MaskTerm {
    bool    highBit = false;        // the high-bit test, not an equality: no rhs
    const Scev* start = nullptr;    // the byte the term reads is start + k
    bool    hasOr = false;          // the case fold: the byte ORed with a constant first
    int64_t orImm = 0;
    bool    rhsIsImm = false;
    int64_t rhsImm = 0;
    VReg    rhs = NO_REG;           // loop-invariant, available ahead of the loop
    VReg    loadReg = NO_REG;       // the byte load's result: where the source reads it
    std::vector<NibbleLookup> lookups;   // when not empty, the test, and only this

    // The same test of the same byte.
    bool sameAs(const MaskTerm& o) const {
        return lookups.empty() && o.lookups.empty() && highBit == o.highBit && start == o.start &&
               hasOr == o.hasOr && orImm == o.orImm && rhsIsImm == o.rhsIsImm && rhsImm == o.rhsImm && rhs == o.rhs;
    }
};

// One of the masks a loop builds.
struct BuiltMask {
    VReg phi = NO_REG;              // the header phi
    VReg join = NO_REG;             // the latch-edge value: the mask after one iteration
    uint8_t width = 8;              // of its narrowest update, in bytes
    int root = -1;                  // the node of MaskSite::logic that computes its bits
};

// One loop the pass recognizes as building masks, `mask |= size_t(1) << k` on some outcomes of its tests.
struct MaskSite {
    LoopInfo* L = nullptr;
    AffineIV iv;
    int64_t trip = 0;               // 16, 32 or 64: the window, one bit per byte
    std::vector<MaskTerm> terms;    // the tests, by the number LaneFn knows them by
    std::vector<BuiltMask> masks;
    LaneLogic logic;                // what computes the masks' bits from the tests
};

// The most ANDs of tests one mask's bit may be the OR of.
constexpr size_t kMaxMaskProducts = 16;
// The most blocks a loop building masks may have: a test, an update and a join for each term.
constexpr size_t kMaxMaskBlocks = 4 * kMaxLaneTests;

// On which outcomes of the tests an iteration runs a block, and where it goes from there.
struct BlockGate {
    LaneFn runs;
    LaneFn jumps;                          // of those, where its conditional branch is taken
    const BasicBlock* taken = nullptr;     // null without one
    const BasicBlock* next = nullptr;

    LaneFn goesTo(const BasicBlock* to) const {
        LaneFn f;
        if (taken == to) f = f | jumps;
        if (next == to) f = f | (runs & ~jumps);
        return f;
    }
};
using BlockGates = FlatMap<const CFGBlock*, BlockGate>;

// The value `v` is, looking through copies and zero-extensions: the def that
// computes it. Null when it has no def inside the function.
const Instruction* throughCopies(VReg v, const DefInstrMap& defIns) {
    return defThroughCopies(v, defIns, true);
}

// Is `v` zero on every path: a `mov 0` through copies, or a phi whose every argument is? The
// phi is what jump threading leaves when it copies a block in front of a loop's preheader
// (simd_scan's second mask loop starts from phi(0, 0) once the outer loop's entry guard is
// threaded). `depth` bounds a walk through phis, which may cycle.
static bool provablyZero(VReg v, const DefInstrMap& defIns, int depth) {
    const Instruction* d = throughCopies(v, defIns);
    if (!d) return false;
    if (d->op == Op::MOV_RI) return d->imm == 0;
    if (d->op != OpRegistry::PHI || depth == 0 || d->callArgs.empty()) return false;
    for (VReg a : d->callArgs)
        if (!provablyZero(a, defIns, depth - 1)) return false;
    return true;
}

// A term's left side: a byte loaded at `start + k`, optionally ORed with a
// constant. Fills `t` and returns null, or the reason it is not one.
const char* matchByteExpr(VReg x, LoopInfo* L, ScalarEvolution& sev,
                          const DefInstrMap& defIns, MaskTerm& t) {
    // Walked by hand rather than through throughCopies: a zero-extend FROM ONE
    // BYTE (the `u8(...)` cast) makes a sign-extending load's value the raw byte
    // again, so it is what admits a signed load (`u8(input[pos + k])` over a
    // `char*`). A wider zero-extend over a sign-extended byte keeps the sign bits.
    bool byteZext = false;
    const Instruction* d = nullptr;
    for (int hops = 0; hops < 8; ++hops) {
        auto it = defIns.find(x);
        d = (it == defIns.end()) ? nullptr : it->second;
        if (!d) break;
        if (d->op == Op::MOV_RR || d->op == Op::COPY) { x = d->rs1; continue; }
        if (d->op == Op::MOVX_RR && !(d->flags & FLAG_SIGNED)) {
            if (d->size == 1) byteZext = true;
            x = d->rs1;
            continue;
        }
        if (d->op == Op::OR_RI && !t.hasOr) {
            t.hasOr = true;
            t.orImm = d->imm;
            x = d->rs1;
            continue;
        }
        break;
    }
    if (!d || (d->op != Op::MOVX_RM && d->op != Op::MOV_RM))
        return "a compared value that is not a (case-folded) byte load";
    if ((d->flags & FLAG_SIGNED) && !byteZext)
        return "a sign-extended byte compared without a u8 cast";
    if (d->operandBytes() != 1) return "a compared load that is not one byte";
    t.loadReg = d->rd;
    const Scev* addr = sev.getAccessAddr(*d);
    int64_t stride = 0;
    if (!addr || !sev.affineInLoop(addr, L, stride, t.start)) return "a byte address not affine in the loop";
    if (stride != 1) return "a byte address that does not advance by one per iteration";
    return nullptr;
}

// The address of a nibble lookup, taken apart into the table and the index. `v` is a sum of the
// slot's address, constants and one index; `narrow` once the walk is inside an index computed below
// 64 bits, where a constant has to stay small for the sum not to wrap. False when it is not one.
bool splitTableAddress(VReg v, const DefInstrMap& defIns, bool narrow, int depth,
                       std::optional<SlotAddr>& base, int64_t& offset, const Instruction*& index) {
    const Instruction* d = defInstrOf(defIns, v);
    if (!d || depth == 0) return false;
    switch (d->op) {
        case Op::MOV_RR: case Op::COPY:
            return splitTableAddress(d->rs1, defIns, narrow, depth - 1, base, offset, index);
        case Op::MOVX_RR:   // of either sign: the entry's index is below 128 (matchNibbleLookup)
            return splitTableAddress(d->rs1, defIns, true, depth - 1, base, offset, index);
        case Op::ADD_RI:
            offset += d->imm;
            if (narrow && (d->imm < 0 || d->imm > 112)) return false;
            return splitTableAddress(d->rs1, defIns, narrow, depth - 1, base, offset, index);
        case Op::ADD_RR:
            return splitTableAddress(d->rs1, defIns, narrow, depth - 1, base, offset, index) &&
                   splitTableAddress(d->rs2, defIns, narrow, depth - 1, base, offset, index);
        case Op::LEA_R: {
            const std::optional<SlotAddr> slot = slotAddress(*d);
            if (!slot || base || narrow) return false;
            base = slot;
            return true;
        }
        case Op::AND_RI: case Op::SHR_RI:
            if (index || d->imm != (d->op == Op::AND_RI ? 15 : 4)) return false;
            index = d;
            return true;
        default:
            return false;
    }
}

// Is the byte loaded by `load` an entry of a 16-entry table of the frame, picked by half of the byte at
// start + k? Fills `t` and returns null, or the reason it is not.
const char* matchNibbleLookup(const Instruction& load, LoopInfo* L, ScalarEvolution& sev,
                              const DefInstrMap& defIns, NibbleLookup& t) {
    if ((load.op != Op::MOVX_RM && load.op != Op::MOV_RM) || load.operandBytes() != 1 || load.hasFlag(FLAG_SIGNED))
        return "a looked-up value that is not a byte load";
    const MemOperand at = memOperand(load);
    const RegAddr* addr = std::get_if<RegAddr>(&at);
    if (!addr || addr->seg != 0 || addr->base == NO_REG || (addr->index != NO_REG && addr->scale > 1))
        return "a table entry whose address is not a base and an index";
    std::optional<SlotAddr> base;
    int64_t offset = addr->disp;
    const Instruction* index = nullptr;
    const bool split = splitTableAddress(addr->base, defIns, false, 12, base, offset, index) &&
                       (addr->index == NO_REG || splitTableAddress(addr->index, defIns, false, 12, base, offset, index));
    if (!split || !base || !index) return "an entry that is not `table[byte & 15]` or `table[byte >> 4]`, the table a local buffer";
    // A Local's index is its distance below the frame's base: the 16 entries lie in the locals.
    t.table = *base;
    t.table.offset += static_cast<int32_t>(offset);
    if (!isLocalFrameSlot(t.table.slot) || t.table.offset < 0 ||
        t.table.offset + 16 > static_cast<int64_t>(frameSlotIndex(t.table.slot)))
        return "a table that is not within the function's locals";
    t.high = index->op == Op::SHR_RI;
    MaskTerm byte;
    if (const char* why = matchByteExpr(index->rs1, L, sev, defIns, byte)) return why;
    if (byte.hasOr) return "a case-folded byte looked up in a table";
    t.start = byte.start;
    t.loadReg = byte.loadReg;
    return nullptr;
}

// `v` as table entries ANDed together, appended to `out`; null, or the reason it is not that.
const char* matchNibbleLookups(VReg v, LoopInfo* L, ScalarEvolution& sev, const DefInstrMap& defIns,
                               std::vector<NibbleLookup>& out) {
    const Instruction* d = throughCopies(v, defIns);
    if (!d) return "a tested value with no definition";
    if (d->op == Op::AND_RR) {
        if (const char* why = matchNibbleLookups(d->rs1, L, sev, defIns, out)) return why;
        return matchNibbleLookups(d->rs2, L, sev, defIns, out);
    }
    if (out.size() == kMaxNibbleLookups) return "more tables than fit the registers";
    NibbleLookup t;
    if (const char* why = matchNibbleLookup(*d, L, sev, defIns, t)) return why;
    out.push_back(t);
    return nullptr;
}

// The compared value of the equality `cmp` into `t`; null, or why the vector cannot compare with it.
const char* matchComparedValue(IdiomScan& scan, const MaskSite& s, const Instruction& cmp, MaskTerm& t) {
    const DefInstrMap& defIns = scan.defIns();
    if (cmp.op == Op::CMP_RI) {
        t.rhsIsImm = true;
        t.rhsImm = cmp.imm;
    } else {
        t.rhs = cmp.rs2;
        if (const Instruction* k = throughCopies(t.rhs, defIns); k && k->op == Op::MOV_RI) {
            t.rhsIsImm = true;
            t.rhsImm = k->imm;
        }
    }
    if (!t.rhsIsImm) {
        if (!vregInvariantInLoop(t.rhs, s.L, scan.defBlk())) return "a byte compared with a value that varies";
        if (!scan.exp().availableAt(t.rhs, s.iv.preheader)) return "a compared value not available ahead of the loop";
    }
    // EXACTNESS. The vector compares a byte lane with the low byte of the
    // broadcast value. The loop compares at the compare's width the byte (0..255, ORed
    // with the fold constant) with the whole value -- the same answer only
    // when the compare is one byte wide, or the value is itself a byte: a
    // constant in 0..255, or an unsigned one-byte value (the class the spiller
    // already relies on, reloading it zero-extended).
    if (t.hasOr && (t.orImm < 0 || t.orImm > 255)) return "a case-fold constant that is not a byte";
    if (cmp.size == 1) return nullptr;
    if (t.rhsIsImm) return t.rhsImm < 0 || t.rhsImm > 255 ? "a compared constant outside 0..255" : nullptr;
    // A one-byte unsigned value, or one zero-extended from a byte: the
    // implicit `u8 -> int` widening at the compare writes a fresh
    // register (coerce-widen-value), whose class is the wide type but
    // whose value is the byte's. The widening is the first def behind the
    // copies (throughCopies steps past it, to whatever made the byte) or
    // stands behind a wider one. Of a `u8` parameter it is by now a move from
    // the byte's class to the wide one (elimRedundantExt), with no def behind
    // it: there the type at the moves' origin says what the value is.
    const VReg origin = InstrAccess::traceCopyOrigin(t.rhs, [&](VReg r) { return defInstrOf(defIns, r); });
    const Function::VRegType rt = scan.cfg.function->typeOf(origin);
    const Instruction* nearest = defInstrOf(defIns, origin);
    auto fromByte = [](const Instruction* wd) {
        return wd && (wd->op == Op::MOVX_RR || wd->op == Op::MOVX_RM) &&
               wd->size == 1 && !wd->hasFlag(FLAG_SIGNED);
    };
    const bool byteType = rt.known && rt.bytes == 1 && !rt.isSigned;
    if (byteType || fromByte(nearest) || fromByte(throughCopies(t.rhs, defIns))) return nullptr;
    CFG_DEBUG_PRINT("LoopIdiom", "  mask build: compared value v%d is `%s`, of %d bytes%s\n",
                    static_cast<int>(t.rhs.num()),
                    nearest ? renderInstr(*nearest).c_str() : "no def",
                    rt.known ? static_cast<int>(rt.bytes) : -1, rt.isSigned ? " signed" : "");
    return "a compared value not proven to fit a byte";
}

// The test `cmp ; jcc` makes, into `t`, and whether the branch is taken where it holds; null, or why it
// is no test of a byte.
const char* matchMaskTest(IdiomScan& scan, const MaskSite& s, const Instruction& cmp, const Instruction& jcc,
                          MaskTerm& t, bool& takenWhenHolds) {
    if (cmp.op != Op::CMP_RR && cmp.op != Op::CMP_RI) return "a branch that does not follow a compare";
    ScalarEvolution& sev = scan.sev();
    const DefInstrMap& defIns = scan.defIns();
    // A HIGH-BIT TEST: the byte against 0x80, unsigned (`p[k] >= 0x80` or `< 0x80`).
    t.highBit = (jcc.op == Op::X86_JB || jcc.op == Op::X86_JAE) && cmp.op == Op::CMP_RI &&
                (cmp.imm == 0x80 || (cmp.size == 1 && cmp.imm == -0x80));
    if (!t.highBit && jcc.op != Op::X86_JE && jcc.op != Op::X86_JNE)
        return "a branch that is not an equality or high-bit test";
    if (!t.highBit && cmp.op == Op::CMP_RI && cmp.imm == 0) {
        // Table entries ANDed together, a test that holds where they are NOT zero.
        const char* why = matchNibbleLookups(cmp.rs1, s.L, sev, defIns, t.lookups);
        if (!why) {
            takenWhenHolds = jcc.op == Op::X86_JNE;
            return nullptr;
        }
        CFG_DEBUG_PRINT("LoopIdiom", "  mask build: no table lookup -- %s\n", why);
        t.lookups.clear();
    }
    takenWhenHolds = t.highBit ? jcc.op == Op::X86_JAE : jcc.op == Op::X86_JE;
    if (const char* why = matchByteExpr(cmp.rs1, s.L, sev, defIns, t)) return why;
    if (!t.highBit) return matchComparedValue(scan, s, cmp, t);
    // No compared value. A byte's high bit is the same at every compare width (a
    // zero-extended byte and a sign-extended one are at or above 0x80 exactly when
    // bit 7 is set); a case fold that sets the bit would decide the test itself.
    return t.hasOr && (t.orImm & 0x80) != 0 ? "a case-fold constant that sets the high bit" : nullptr;
}

// Where block `b` goes, and on which outcomes, into its gate `g`, whose `runs` is known; a test not seen
// before joins the site's. Null, or why the block is no part of a mask build.
const char* readBranch(IdiomScan& scan, MaskSite& s, const CFGBlock* b, BlockGate& g) {
    const InstrVec& ins = b->irBlock->instructions;
    if (b == s.iv.latch) return nullptr;   // its branch is the loop's own
    if (ins.empty() || ins.back().op != Op::X86_JMP) return "a block that does not end in a jump";
    g.next = ins.back().targetBlock();
    const size_t n = ins.size();
    if (n < 2 || !isCondJumpOp(ins[n - 2].op)) return nullptr;
    if (n < 3) return "a branch that does not follow a compare";
    MaskTerm t;
    bool takenWhenHolds = false;
    if (const char* why = matchMaskTest(scan, s, ins[n - 3], ins[n - 2], t, takenWhenHolds)) return why;
    const auto known = std::find_if(s.terms.begin(), s.terms.end(), [&](const MaskTerm& u) { return u.sameAs(t); });
    const int number = static_cast<int>(known - s.terms.begin());
    if (known == s.terms.end()) {
        if (number == kMaxLaneTests) return "more tests than a mask takes";
        s.terms.push_back(t);
    }
    const LaneFn holds = LaneFn::test(number);
    g.taken = ins[n - 2].targetBlock();
    g.jumps = g.runs & (takenWhenHolds ? holds : ~holds);
    return nullptr;
}

// The gate of each of the loop's blocks, each after the blocks that lead to it.
const char* gateBlocks(IdiomScan& scan, MaskSite& s, BlockGates& gates) {
    const std::vector<CFGBlock*>& blocks = s.L->blocks;
    if (blocks.size() > kMaxMaskBlocks) return "more blocks than a mask build's";
    while (gates.size() < blocks.size()) {
        const size_t before = gates.size();
        for (const CFGBlock* b : blocks) {
            if (gates.count(b)) continue;
            BlockGate g;
            bool ready = true;
            if (b == s.L->header) g.runs = LaneFn::always();
            else
                for (const CFGBlock* p : b->predecessors) {
                    auto from = gates.find(p);
                    if (from == gates.end()) { ready = false; break; }
                    g.runs = g.runs | from->second.goesTo(b->irBlock);
                }
            if (!ready) continue;
            if (const char* why = readBranch(scan, s, b, g)) return why;
            gates.emplace(b, g);
        }
        if (gates.size() == before) return "a cycle within an iteration";
    }
    return nullptr;
}

// THE LOADS MUST HAPPEN ON EVERY ITERATION. The idiom reads all of a term's bytes; a
// term reached only when an earlier one held (`a && b`, the
// short circuit) reads its byte only there, and a byte the source never reads
// may sit on a page that is not mapped. gcc's rule (tree-if-conv.cc
// ifcvt_memrefs_wont_trap): a conditional load may become unconditional only
// when the same reference is read unconditionally in the loop -- here, by a term
// at the same address -- or lies within a known array bound,
// which a raw pointer never does. Unconditional = its block dominates the latch.
// The addresses have to be computable ahead of the loop, too.
const char* checkMaskLoads(IdiomScan& scan, const MaskSite& s) {
    FlatSet<const Scev*> always;
    std::vector<std::pair<const Scev*, VReg>> loads;
    for (const MaskTerm& t : s.terms) {
        if (t.lookups.empty()) loads.emplace_back(t.start, t.loadReg);
        for (const NibbleLookup& l : t.lookups) loads.emplace_back(l.start, l.loadReg);
    }
    for (const auto& [start, load] : loads) {
        auto at = scan.defBlk().find(load);
        if (at != scan.defBlk().end() && s.L->contains(at->second) &&
            DominanceAnalysis::dominates(at->second, s.iv.latch))
            always.insert(start);
    }
    for (const auto& [start, load] : loads) {
        if (!scan.exp().canExpand(start, s.iv.preheader)) return "a byte address not computable ahead of the loop";
        if (always.count(start)) continue;
        CFG_DEBUG_PRINT("LoopIdiom", "  mask build: byte[%s + k] is loaded where not every iteration reaches\n",
                        scan.sev().str(start).c_str());
        return "a byte the source reads only on some outcomes of an earlier compare (a short-circuit load)";
    }
    return nullptr;
}

// The outcomes no byte gives: equal to two constants, or to one whose high bit is another.
LaneFn impossibleOutcomes(const std::vector<MaskTerm>& terms) {
    LaneFn f;
    for (size_t i = 0; i < terms.size(); ++i)
        for (size_t j = 0; j < terms.size(); ++j) {
            const MaskTerm& a = terms[i];
            const MaskTerm& b = terms[j];
            if (i == j || !a.rhsIsImm || !b.lookups.empty() || a.start != b.start ||
                a.hasOr != b.hasOr || a.orImm != b.orImm)
                continue;
            const LaneFn equal = LaneFn::test(static_cast<int>(i)), other = LaneFn::test(static_cast<int>(j));
            if (b.highBit) f = f | (equal & ((a.rhsImm & 0x80) != 0 ? ~other : other));
            else if (b.rhsIsImm && ((a.rhsImm ^ b.rhsImm) & 0xFF) != 0) f = f | (equal & other);
        }
    return f;
}

// Is `v` the bit `1 << k`?
bool isBitOfIteration(VReg v, const MaskSite& s, const DefInstrMap& defIns) {
    const Instruction* shl = throughCopies(v, defIns);
    if (!shl || shl->op != Op::SHL_RR || shl->rs2 != s.iv.ivPhiResult) return false;
    const Instruction* one = throughCopies(shl->rs1, defIns);
    return one && one->op == Op::MOV_RI && one->imm == 1;
}

// On which outcomes a value the iteration gives mask `m` has bit k, into `out`: the mask as it came in has
// not, one just ORed with `1 << k` has, and a phi has it where the edge taken brings one that does.
// `m.width` is narrowed to each update's. Null, or why `v` is no such value.
const char* bitOfValue(IdiomScan& scan, const MaskSite& s, const BlockGates& gates, VReg v, BuiltMask& m,
                       VRegMap<LaneFn>& known, LaneFn& out) {
    const Instruction* d = throughCopies(v, scan.defIns());
    if (!d) return "a mask from outside the loop";
    if (d->rd == m.phi) { out = LaneFn{}; return nullptr; }
    if (auto it = known.find(d->rd); it != known.end()) { out = it->second; return nullptr; }
    if (d->op == Op::OR_RR) {
        const DefInstrMap& defIns = scan.defIns();
        const VReg mask = isBitOfIteration(d->rs2, s, defIns) ? d->rs1
                        : isBitOfIteration(d->rs1, s, defIns) ? d->rs2 : NO_REG;
        if (mask == NO_REG) return "the ORed bit is not `1 << k`";
        if (const char* why = bitOfValue(scan, s, gates, mask, m, known, out)) return why;
        m.width = std::min<uint8_t>(m.width, d->size == 0 ? 8 : d->size);
        out = LaneFn::always();
    } else if (d->op == OpRegistry::PHI) {
        auto at = scan.defBlk().find(d->rd);
        const CFGBlock* join = at == scan.defBlk().end() ? nullptr : at->second;
        if (!join || !s.L->contains(join) || join == s.L->header) return "a mask from outside the iteration";
        if (d->callArgs.size() != join->predecessors.size()) return "a malformed phi";
        LaneFn any;
        for (size_t p = 0; p < d->callArgs.size(); ++p) {
            LaneFn arg;
            if (const char* why = bitOfValue(scan, s, gates, d->callArgs[p], m, known, arg)) return why;
            any = any | (arg & gates.find(join->predecessors[p])->second.goesTo(join->irBlock));
        }
        out = any;
    } else {
        return "the mask is not updated by an OR";
    }
    known.emplace(d->rd, out);
    return nullptr;
}

// Is L a mask-build loop? Fills `s` and returns null when it is; otherwise the
// reason it is not, for the decline trace.
const char* recognizeMaskBuild(IdiomScan& scan, LoopInfo* L, MaskSite& s) {
    s.L = L;
    if (!L->children.empty()) return "not innermost";
    if (!scan.affineIv(L, s.iv)) return "no counted affine IV";
    const AffineIV& iv = s.iv;
    if (iv.step != 1 || !iv.initIsConst || iv.initConst != 0) {
        CFG_DEBUG_PRINT("LoopIdiom", "  mask build: IV init %s, step %lld\n",
                        iv.initIsConst ? std::to_string(iv.initConst).c_str() : "not constant",
                        (long long)iv.step);
        return "the IV is not {0,+,1}";
    }
    if (iv.cmpLhs != iv.ivStepped) {
        CFG_DEBUG_PRINT("LoopIdiom", "  mask build: latch tests v%d, not the stepped IV v%d\n",
                        (int)iv.cmpLhs.num(), (int)iv.ivStepped.num());
        return "the latch does not test the stepped IV";
    }
    s.trip = constantTrip(iv);
    if (s.trip != 16 && s.trip != 32 && s.trip != 64) return "the trip is not a constant 16, 32 or 64";
    if (!iv.preheader || !iv.latch || !iv.exit) return "no preheader, latch or exit";
    // A DEDICATED preheader: the replacement takes its `jmp header`.
    if (!iv.preheader->irBlock || iv.preheader->successors.size() != 1 ||
        iv.preheader->irBlock->instructions.empty() ||
        iv.preheader->irBlock->instructions.back().op != Op::X86_JMP)
        return "no dedicated preheader";
    for (CFGBlock* b : L->blocks)
        for (CFGBlock* succ : b->successors)
            if (!L->contains(succ) && (succ != iv.exit || b != iv.latch))
                return "more than one exit edge";

    // The header: the IV phi and the masks, each entering as 0.
    size_t preIdx = SIZE_MAX, latchIdx = SIZE_MAX;
    for (size_t p = 0; p < L->header->predecessors.size(); ++p) {
        if (L->header->predecessors[p] == iv.preheader) preIdx = p;
        if (L->header->predecessors[p] == iv.latch) latchIdx = p;
    }
    if (preIdx == SIZE_MAX || latchIdx == SIZE_MAX) return "the header's edges are not preheader and latch";
    for (const Instruction& in : L->header->irBlock->instructions) {
        if (in.op != OpRegistry::PHI || in.rd == iv.ivPhiResult) continue;
        if (in.callArgs.size() <= std::max(preIdx, latchIdx)) return "a malformed header phi";
        if (!provablyZero(in.callArgs[preIdx], scan.defIns(), 4)) return "the mask does not start at 0";
        BuiltMask m;
        m.phi = in.rd;
        m.join = in.callArgs[latchIdx];
        s.masks.push_back(m);
    }
    if (s.masks.empty()) return "no value carried besides the IV";

    // The tests an iteration branches on, and on which of their outcomes each mask's bit is set.
    BlockGates gates;
    if (const char* why = gateBlocks(scan, s, gates)) return why;
    if (s.terms.empty()) return "no compare before the mask update";
    const LaneFn cannotHappen = impossibleOutcomes(s.terms);
    for (BuiltMask& m : s.masks) {
        VRegMap<LaneFn> known;
        LaneFn set;
        if (const char* why = bitOfValue(scan, s, gates, m.join, m, known, set)) return why;
        if (m.width * 8 < s.trip) return "the mask is narrower than the window";
        m.root = s.logic.add(set, cannotHappen, kMaxMaskProducts);
        if (m.root < 0) return "a mask bit that depends on no byte, or on too many outcomes";
    }
    if (const char* why = checkMaskLoads(scan, s)) return why;

    // Nothing else happens: no store, no call, no effect. The phis and the loop's
    // own compares and branches are the shape just matched.
    for (CFGBlock* b : L->blocks)
        for (const Instruction& in : b->irBlock->instructions) {
            if (hasEffectInLoop(in)) {
                CFG_DEBUG_PRINT("LoopIdiom", "  mask build: `%s` has an effect\n", renderInstr(in).c_str());
                return "an instruction with a side effect";
            }
        }

    // Nothing but the masks is used after the loop.
    VRegSet defs;
    collectLoopDefs(L, defs);
    for (const BuiltMask& m : s.masks) defs.erase(m.join);
    if (anyDefUsedOutsideLoop(scan.mentions(), L, defs)) return "a loop value besides the masks is used after the loop";
    return nullptr;
}

// ---- What every idiom former shares --------------------------------------------

// The loops `recognize` takes, each with what it read off them; `refusal` words the trace of the others.
template <typename Site, typename Recognize>
std::vector<Site> sitesOf(IdiomScan& scan, const char* refusal, Recognize recognize) {
    std::vector<Site> sites;
    for (auto& Lp : scan.cfg.loops) {
        Site s;
        if (const char* why = recognize(Lp.get(), s))
            CFG_DEBUG_PRINT("LoopIdiom", "%s: loop@%s %s -- %s\n", scan.fn, blockId(Lp->header).c_str(), refusal, why);
        else
            sites.push_back(std::move(s));
    }
    return sites;
}

// The loops a batch of sites replaces go away, or stop dominating the code after them, when
// the batch is applied, so nothing they define may be handed to another site's expansion: a
// second fill of one buffer otherwise starts at the address the first loop computed in its
// body. `kept` holds the values of the sites' loops that outlive them.
template <typename Sites>
void retireSiteLoops(ScevExpander& exp, const Sites& sites, const std::vector<VReg>& kept) {
    VRegSet defs;
    for (const auto& s : sites) collectLoopDefs(s.L, defs);
    for (VReg v : kept) defs.erase(v);
    exp.forget(defs);
}

// A former's last step once its loops are rewired: the CFG pruned to what is still reachable,
// the phis realigned to the snapshot `caps`, the phis the rewiring made trivial collapsed at
// each surviving exit, and the cleared blocks terminated.
template <typename Rewires>
void finishIdiomRewires(CFG& cfg, std::vector<PhiArgsByPred>& caps, const Rewires& rewires) {
    const FlatSet<CFGBlock*> reach = cfgPruneUnreachable(cfg);
    cfgRealignPhis(caps, [&](CFGBlock* b) { return reach.count(b) != 0; });
    {
        std::vector<CFGBlock*> exits;
        for (const auto& r : rewires)
            if (reach.count(r.exit)) exits.push_back(r.exit);
        MentionIndex mentions(cfg);
        collapseTrivialPhis(cfg, exits, mentions);
    }
    cfgTerminateCleared(cfg, reach);
}

// One strided idiom's rewiring: the preheader now ends in the branches to `work` (the block
// holding the fill or the copy, which jumps to the exit) and, when `versioned`, to `loopPre`
// (a new preheader entering the kept loop).
struct StridedRewire {
    CFGBlock* pre;
    CFGBlock* header;
    CFGBlock* latch;
    CFGBlock* exit;
    NewCfgBlock work;
    NewCfgBlock loopPre;
    bool versioned;
};

// Append `cmp ; jcc taken ; jmp otherwise` to `out`, the compare at 8 bytes. `hint` is
// FLAG_BRANCH_UNLIKELY / FLAG_BRANCH_LIKELY for the jcc, or 0 to leave it to the heuristics.
void appendBranch(InstrVec& out, Instruction cmp, Op jcc, BasicBlock* taken, BasicBlock* otherwise,
                  InstrFlagBits hint) {
    cmp.size = 8;
    out.push_back(cmp);
    Instruction j{jcc};
    j.setTargetBlock(taken);
    if (hint) j.setFlag(hint);
    out.push_back(j);
    out.push_back(Instr::jmp(otherwise));
}

// The CFG after the strided idioms' instructions are in place: each work block joins its
// exit, a versioned loop is entered through its new preheader, and a statically replaced
// loop falls away.
void rewireStridedIdioms(CFG& cfg, const std::vector<StridedRewire>& rewires) {
    std::vector<PhiArgsByPred> caps = cfgSnapshotPhis(cfg);
    for (const StridedRewire& r : rewires)
        for (PhiArgsByPred& c : caps) {
            if (c.blk == r.exit) {
                // The work path carries what the loop's exit edge did: no loop value is
                // live out, so that is a value from before the loop.
                auto it = c.in.find(r.latch);
                c.in[r.work.cfgb] = (it != c.in.end()) ? it->second : NO_REG;
            }
            if (r.versioned && c.blk == r.header) {
                auto it = c.in.find(r.pre);
                c.in[r.loopPre.cfgb] = (it != c.in.end()) ? it->second : NO_REG;
            }
        }
    finishIdiomRewires(cfg, caps, rewires);
}

// The fill idiom (loop_idiom.h): how many loops became one.
size_t formFillIdioms(IdiomScan& scan) {
    static const int64_t minElems = kFillIdiomMinElems.asInt();
    CFG& cfg = scan.cfg;
    const char* fn = scan.fn;

    const std::vector<FillSite> sites = sitesOf<FillSite>(
        scan, "declined", [&](LoopInfo* L, FillSite& s) { return recognizeFill(scan, L, minElems, s); });
    if (sites.empty()) return 0;
    ScevExpander& exp = scan.exp();
    retireSiteLoops(exp, sites, {});

    // ---- Instructions first: every expansion lands in a preheader, before the CFG
    //      changes (the expander's window), and the preheader's `jmp header` is
    //      replaced by the version branch.
    std::vector<StridedRewire> rewires;
    for (const FillSite& s : sites) {
        const VReg addr0 = exp.expand(s.start, s.pre);
        if (addr0 == NO_REG)
            throw std::runtime_error(std::string("formFillIdioms (") + fn +
                                     "): the start address did not expand at the preheader");
        InstrVec pre;
        const VReg count = emitCount(s, exp, pre);
        const VReg base = emitLowAddress(s, addr0, count, exp, pre);
        VReg value = s.value;
        if (s.valueIsImm) {
            value = exp.mint();
            pre.push_back(Instr::mov_ri(value, s.valueImm));
        }

        StridedRewire r{ s.pre, s.L->header, s.latch, s.exit,
                         cfgMakeBlock(cfg, "fill.do"), NewCfgBlock{nullptr, nullptr}, !s.constTrip };
        Instruction fill;
        fill.op = OpRegistry::MEM_FILL;
        fill.rs1 = base;
        fill.rs2 = count;
        fill.rs3 = value;
        fill.size = static_cast<uint8_t>(s.elem);   // 1, 2, 4 or 8 (recognizeFill)
        r.work.ir->instructions.push_back(fill);
        r.work.ir->instructions.push_back(Instr::jmp(s.exit->irBlock));

        auto& pins = s.pre->irBlock->instructions;
        pins.pop_back();                                   // the `jmp header`
        pins.insert(pins.end(), pre.begin(), pre.end());
        if (r.versioned) {
            // Short fills keep the loop: `rep stos` has a flat startup cost (~22 ns
            // measured, bench/micro/fill_crossover.phorm) that the unrolled loop, at
            // a store per element, only exceeds past ~80 elements of any width.
            r.loopPre = cfgMakeBlock(cfg, "fill.loop.preheader");
            r.loopPre.ir->instructions.push_back(Instr::jmp(s.L->header->irBlock));
            appendBranch(pins, Instr::cmp_ri(count, minElems), Op::X86_JAE, r.work.ir, r.loopPre.ir, 0);
        } else {
            pins.push_back(Instr::jmp(r.work.ir));
        }
        CFG_DEBUG_PRINT("LoopIdiom", "%s: loop@%s -> mem_fill %u-byte x %s%s, stride %lld\n",
                        fn, blockId(s.L->header).c_str(), (unsigned)s.elem,
                        s.constTrip ? std::to_string(s.trip).c_str() : "runtime count",
                        s.constTrip ? "" : " (versioned at the size threshold)",
                        (long long)s.stride);
        rewires.push_back(r);
    }

    rewireStridedIdioms(cfg, rewires);
    return rewires.size();
}

// The copy idiom (loop_idiom.h): how many loops became one.
size_t formCopyIdioms(IdiomScan& scan) {
    CFG& cfg = scan.cfg;
    const char* fn = scan.fn;

    const std::vector<CopySite> sites = sitesOf<CopySite>(
        scan, "not a copy", [&](LoopInfo* L, CopySite& s) { return recognizeCopy(scan, L, s); });
    if (sites.empty()) return 0;
    ScevExpander& exp = scan.exp();
    retireSiteLoops(exp, sites, {});

    std::vector<StridedRewire> rewires;
    for (const CopySite& s : sites) {
        const VReg dst0 = exp.expand(s.dstStart, s.pre);
        const VReg src0 = exp.expand(s.srcStart, s.pre);
        if (dst0 == NO_REG || src0 == NO_REG)
            throw std::runtime_error(std::string("formCopyIdioms (") + fn +
                                     "): a start address did not expand at the preheader");
        InstrVec pre;
        const VReg count = emitCount(s, exp, pre);
        // The byte count and the low addresses only the copy path needs: computed in the
        // first overlap test's block, which every path to the copy passes, so a short run
        // pays the size test alone, made on the count.
        const NewCfgBlock below = cfgMakeBlock(cfg, "copy.disjoint.below");
        const NewCfgBlock above = cfgMakeBlock(cfg, "copy.disjoint.above");
        InstrVec& onCopy = below.ir->instructions;
        const VReg bytes = emitTimesElem(count, s.elem, exp, onCopy);
        const VReg dst = emitLowAddress(s, dst0, count, exp, onCopy);
        const VReg src = emitLowAddress(s, src0, count, exp, onCopy);

        // The loop is always kept: below the memcpy tier, where the copy tiers (and the
        // unroller) beat the call's startup, and for ranges that meet, where a block copy
        // reads bytes the loop has already written.
        StridedRewire r{ s.pre, s.L->header, s.latch, s.exit, cfgMakeBlock(cfg, "copy.do"),
                         cfgMakeBlock(cfg, "copy.loop.preheader"), true };
        Instruction copy;
        copy.op = OpRegistry::MEM_COPY_N;
        copy.rs1 = dst;
        copy.rs2 = src;
        copy.rs3 = bytes;
        copy.size = 8;
        r.work.ir->instructions.push_back(copy);
        r.work.ir->instructions.push_back(Instr::jmp(s.exit->irBlock));
        r.loopPre.ir->instructions.push_back(Instr::jmp(s.L->header->irBlock));

        // Disjoint: the destination ends at or below the source, or the source at or below
        // the destination. Unsigned, as addresses are.
        const VReg dstEnd = exp.mint(), srcEnd = exp.mint();
        onCopy.push_back(Instr::add_rr(dstEnd, dst, bytes));
        onCopy.back().size = 8;
        appendBranch(onCopy, Instr::cmp_rr(dstEnd, src), Op::X86_JBE, r.work.ir, above.ir, 0);
        above.ir->instructions.push_back(Instr::add_rr(srcEnd, src, bytes));
        above.ir->instructions.back().size = 8;
        appendBranch(above.ir->instructions, Instr::cmp_rr(srcEnd, dst), Op::X86_JBE, r.work.ir, r.loopPre.ir, 0);

        auto& pins = s.pre->irBlock->instructions;
        pins.pop_back();                                   // the `jmp header`
        pins.insert(pins.end(), pre.begin(), pre.end());
        if (s.constTrip)
            pins.push_back(Instr::jmp(below.ir));        // above the threshold (recognizeCopy)
        else   // count * elem >= minBytes exactly when count >= ceil(minBytes / elem)
            // Marked unlikely so the short run's loop falls through: a taken branch is ~15% of
            // a 4-element copy and nothing beside a memcpy past the threshold.
            appendBranch(pins, Instr::cmp_ri(count, (s.minBytes + s.elem - 1) / s.elem), Op::X86_JAE,
                         below.ir, r.loopPre.ir, FLAG_BRANCH_UNLIKELY);
        CFG_DEBUG_PRINT("LoopIdiom", "%s: loop@%s -> mem_copy_n %lld-byte x %s, stride %lld\n",
                        fn, blockId(s.L->header).c_str(), (long long)s.elem,
                        s.constTrip ? std::to_string(s.trip).c_str() : "runtime count",
                        (long long)s.stride);
        rewires.push_back(r);
    }
    rewireStridedIdioms(cfg, rewires);
    return rewires.size();
}

// The test `t`, or its complement, as the trace words it.
std::string maskTestText(const MaskTerm& t, bool negated, const ScalarEvolution& sev) {
    std::string text = "(";
    for (const NibbleLookup& l : t.lookups) {
        if (text.size() > 1) text += " & ";
        text += "table" + std::to_string(&l - t.lookups.data()) + "[byte[" + sev.str(l.start) + " + k]" +
                (l.high ? " >> 4]" : " & 15]");
    }
    if (!t.lookups.empty()) return text + (negated ? ") == 0" : ") != 0");
    text += "byte[" + sev.str(t.start) + " + k]";
    if (t.hasOr) text += " | " + std::to_string(t.orImm);
    if (t.highBit) return text + (negated ? ") < 0x80" : ") >= 0x80");
    return text + (negated ? ") != " : ") == ") +
           (t.rhsIsImm ? std::to_string(t.rhsImm) : "v" + std::to_string(t.rhs.num()));
}

// What node `n` of the site's logic computes, as the trace words it.
std::string maskNodeText(const MaskSite& s, int n, const ScalarEvolution& sev) {
    const LaneNode& node = s.logic.nodes[n];
    if (node.kind == LaneNode::Kind::Test) return maskTestText(s.terms[node.a], node.negated, sev);
    auto operand = [&](int k) {   // an OR within an AND, or an AND within an OR, in brackets
        const LaneNode::Kind kind = s.logic.nodes[k].kind;
        const std::string text = maskNodeText(s, k, sev);
        return kind == LaneNode::Kind::Test || kind == node.kind ? text : "[" + text + "]";
    };
    return operand(node.a) + (node.kind == LaneNode::Kind::And ? " && " : " || ") + operand(node.b);
}

// Every loop recognized as a mask build, each traced; `replace` only words the trace.
std::vector<MaskSite> collectMaskSites(IdiomScan& scan, bool replace) {
    std::vector<MaskSite> sites = sitesOf<MaskSite>(
        scan, "not a mask build", [&](LoopInfo* L, MaskSite& s) { return recognizeMaskBuild(scan, L, s); });
    if (!cfgDebugActive()) return sites;
    for (const MaskSite& s : sites) {
        std::string bits;
        for (const BuiltMask& m : s.masks)
            bits += (bits.empty() ? "bit k = " : "; bit k = ") + maskNodeText(s, m.root, scan.sev());
        CFG_DEBUG_PRINT("LoopIdiom", "%s: loop@%s -> %s: mask build, %lld bytes into %zu mask(s), %s\n",
                        scan.fn, blockId(s.L->header).c_str(), replace ? "replaced" : "would replace",
                        (long long)s.trip, s.masks.size(), bits.c_str());
    }
    return sites;
}

// A mask's value after its loop, and the register that holds it now.
struct MaskValue {
    VReg join = NO_REG;
    VReg mask = NO_REG;
};

struct MaskRewire {
    CFGBlock* pre = nullptr;
    CFGBlock* exit = nullptr;
    CFGBlock* latch = nullptr;
    LoopInfo* L = nullptr;
    std::vector<MaskValue> masks;
};

// A loop's preheader: the one predecessor of its header outside it, entering
// nothing else. Null when there is none.
CFGBlock* maskPreheaderOf(LoopInfo* P) {
    CFGBlock* found = nullptr;
    for (CFGBlock* p : P->header->predecessors) {
        if (P->contains(p)) continue;
        if (found || p->successors.size() != 1 || !p->irBlock) return nullptr;
        found = p;
    }
    return found;
}
// WHERE A BROADCAST GOES: the preheader of the outermost loop around the mask
// loop in which its source byte is invariant and available -- so a scan loop
// that rebuilds the mask per window broadcasts once, as regex_native does with
// its prebuilt vectors. `src` NO_REG is a constant, invariant everywhere, or with
// `fromMemory` a table of the frame, which stays inside a loop that writes memory.
CFGBlock* maskBroadcastHome(const MaskSite& s, VReg src, bool fromMemory, const DefBlockMap& defBlk,
                            const char* fn) {
    CFGBlock* home = s.iv.preheader;
    CFGBlock* srcDef = nullptr;
    if (src != NO_REG) {
        auto it = defBlk.find(src);
        srcDef = (it == defBlk.end()) ? nullptr : it->second;
    }
    static const bool hoistOn = kLoopIdiomMaskHoist.asBool();
    static const std::string hoistOnly = kLoopIdiomMaskHoistOnly.asStr();
    const bool hoist = hoistOn && (hoistOnly.empty() ||
                                   std::string(fn).find(hoistOnly) != std::string::npos);
    // GUARANTEED EXECUTION, as LICM's non-speculative hoist: out of P only when
    // the mask loop runs on EVERY iteration of P (its preheader dominates each
    // of P's latches). A mask build on one arm of a branch -- _batch_region picks
    // one of three per mode -- hoisted out anyway makes its broadcast loop-
    // carried for all of them, and the allocator then rebuilds it on the back
    // edge every iteration: +12% on the exact-mode literal scan, which never
    // reads the folded mode's 0x20 constants it was paying for.
    // The witness is the preheader, or the mask loop's own constant entry guard
    // when that guard always enters: the `cmp 0, 32 ; jge` of a `for 0..32`
    // still stands here (it is decided once the loop is gone, in decideMaskLoopGuards), and its
    // never-taken arm would otherwise keep the preheader from dominating
    // anything -- memmem's scan loop included.
    CFGBlock* witness = s.iv.preheader;
    if (witness->predecessors.size() == 1) {
        CFGBlock* g = witness->predecessors[0];
        bool taken = false;
        const ConstOperandResolver blockOnly;   // unbuilt: the guard's own constants, mid-rewrite
        if (decideConstantBranch(*g, blockOnly, taken)) {
            const auto& gin = g->irBlock->instructions;
            const BasicBlock* chosen = taken ? gin[gin.size() - 2].targetBlock()
                                             : gin[gin.size() - 1].targetBlock();
            if (chosen == witness->irBlock) witness = g;
        }
    }
    auto everyIteration = [&](const LoopInfo* P) {
        for (CFGBlock* latch : P->backEdgeSources)
            if (!DominanceAnalysis::dominates(witness, latch)) return false;
        return true;
    };
    auto mayWrite = [](const LoopInfo* P) {
        for (CFGBlock* b : P->blocks)
            for (const Instruction& in : b->irBlock->instructions)
                if (hasEffectInLoop(in)) return true;
        return false;
    };
    if (!hoist) return home;
    // A call inside P does not stop the hoist of a value: the spiller recomputes a
    // broadcast after a call instead of spilling it (BeladySpiller's 32-byte
    // split), which is what made memmem's hoist past its memcmp a win.
    for (LoopInfo* P = s.L->parent; P; P = P->parent) {
        CFGBlock* ph = maskPreheaderOf(P);
        if (!ph) break;
        if (srcDef && (P->contains(srcDef) || !DominanceAnalysis::dominates(srcDef, ph)))
            break;
        if (!everyIteration(P)) break;
        if (fromMemory && mayWrite(P)) break;
        home = ph;
    }
    return home;
}

// One mask loop's vector code, appended at the end of its preheader (or, for a hoisted
// broadcast, its home), which then jumps to the exit with the mask; records the rewire.
void emitMaskBuild(const MaskSite& s, ScevExpander& exp, const DefBlockMap& defBlk, const char* fn,
                   std::vector<MaskRewire>& rewires) {
    CFGBlock* pre = s.iv.preheader;
    // A window of 64 is one vector whose compares land in k masks, or two halves of 32.
    const bool kMasks = s.trip == 64 && targetIsa().vectorBits == 512;
    const uint8_t W = static_cast<uint8_t>(kMasks ? 64 : std::min<int64_t>(s.trip, 32));
    InstrVec out;
    // A byte in every lane: VMOVD then VPBROADCASTB, both VEX (AVX2, which the
    // backend already assumes). NO legacy-SSE instruction anywhere in this
    // code: one issued while a ymm upper half is dirty pays the SSE/AVX
    // transition (a legacy MOVD after a 256-bit broadcast costs ~100 ns a
    // window). The pair goes to the
    // broadcast's home, ahead of its terminators.
    auto bcastInto = [&](VReg gpr, InstrVec& into) {
        const VReg x = exp.mintVector(16);
        Instruction mv{Op::VMOVD_XR};
        mv.rd = x;
        mv.rs1 = gpr;
        mv.size = 4;
        into.push_back(mv);
        const VReg b = exp.mintVector(W);
        Instruction bc{Op::VPBROADCASTB_RR};
        bc.rd = b;
        bc.rs1 = x;
        bc.size = W;
        into.push_back(bc);
        return b;
    };
    auto placeAt = [&](CFGBlock* home, const InstrVec& code) {
        if (home == pre) { out.insert(out.end(), code.begin(), code.end()); return; }
        auto& ins = home->irBlock->instructions;
        ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(ins)),
                   code.begin(), code.end());
    };
    auto bcast = [&](VReg gpr) {
        CFGBlock* home = maskBroadcastHome(s, gpr, false, defBlk, fn);
        InstrVec code;
        const VReg b = bcastInto(gpr, code);
        placeAt(home, code);
        return b;
    };
    // One broadcast per constant byte: the case-folded first and last terms both
    // OR 0x20, and two copies of the same vector cost a register and a rebuild.
    FlatMap<int64_t, VReg> immBcast;
    auto bcastImm = [&](int64_t imm) {
        const int64_t byte = imm & 0xFF;
        if (auto it = immBcast.find(byte); it != immBcast.end()) return it->second;
        CFGBlock* home = maskBroadcastHome(s, NO_REG, false, defBlk, fn);
        InstrVec code;
        const VReg g = exp.mint();
        code.push_back(Instr::mov_ri(g, byte));
        const VReg b = bcastInto(g, code);
        placeAt(home, code);
        immBcast.emplace(byte, b);
        return b;
    };
    auto vex3 = [&](Op op, VReg a, VReg b) {   // VEX three-operand, W bytes
        const Instruction i = vop(op, exp.mintVector(W), a, b, W);
        out.push_back(i);
        return i.rd;
    };
    auto cmpk = [&](VReg a, VReg b, int predicate) {   // signed bytes: 0 EQ, 1 LT, 6 GT
        const Instruction i = vcmpk(Op::VPCMPB_KRRI, exp.mintMask(), a, b, W, predicate);
        out.push_back(i);
        return i.rd;
    };
    // The addresses expand straight into the preheader (before its jmp).
    FlatMap<const Scev*, VReg> addrs;
    auto addAddress = [&](const Scev* start) {
        if (addrs.count(start)) return;
        const VReg a = exp.expand(start, pre);
        if (a == NO_REG)
            throw std::runtime_error(std::string("formMaskBuildIdioms (") + fn +
                                     "): a byte address did not expand at the preheader");
        addrs.emplace(start, a);
    };
    for (const MaskTerm& t : s.terms) {
        if (t.lookups.empty()) addAddress(t.start);
        for (const NibbleLookup& l : t.lookups) addAddress(l.start);
    }
    // What each term compares with, and its tables, each in every 128-bit lane, where VPSHUFB looks its
    // lane's bytes up.
    std::vector<VReg> orB(s.terms.size(), NO_REG), rhsB(s.terms.size(), NO_REG);
    std::vector<std::vector<VReg>> tables(s.terms.size());
    for (size_t i = 0; i < s.terms.size(); ++i) {
        const MaskTerm& t = s.terms[i];
        if (t.hasOr) orB[i] = bcastImm(t.orImm);
        if (!t.lookups.empty()) rhsB[i] = bcastImm(0);
        else if (!t.highBit) rhsB[i] = t.rhsIsImm ? bcastImm(t.rhsImm) : bcast(t.rhs);
        for (const NibbleLookup& l : t.lookups) {
            Instruction ld{W == 16 ? Op::VMOVDQU_RM : Op::VBROADCASTI128_RM};
            ld.rd = exp.mintVector(W);
            ld.size = W;
            setMemOperand(ld, l.table);
            placeAt(maskBroadcastHome(s, NO_REG, true, defBlk, fn), InstrVec{ld});
            tables[i].push_back(ld.rd);
        }
    }
    // Lanes in a vector or a k mask: those that hold, or with `inverted` those that do not. A vector
    // compare gives only equality, so its complement stays inverted until an ANDN takes it as it is or
    // the finished bits are flipped.
    struct Lanes {
        VReg reg = NO_REG;
        bool inverted = false;
    };
    FlatMap<const Scev*, VReg> loaded;   // the W bytes of this half of the window, each address loaded once
    std::vector<VReg> compared;          // a term's compare, which both it and its complement read
    auto bytesAt = [&](const Scev* start, int32_t at) {
        if (auto it = loaded.find(start); it != loaded.end()) return it->second;
        Instruction ld{Op::VMOVDQU_RM};   // size picks VEX.128 / VEX.256 / EVEX.512
        ld.rd = exp.mintVector(W);
        ld.size = W;
        setMemOperand(ld, RegAddr{addrs.find(start)->second, NO_REG, 0, at, 0});
        out.push_back(ld);
        loaded.emplace(start, ld.rd);
        return ld.rd;
    };
    // The entries term i looks up, ANDed together.
    auto lookedUp = [&](size_t i, int32_t at) {
        const VReg lowHalf = bcastImm(15);
        VReg acc = NO_REG;
        for (size_t k = 0; k < tables[i].size(); ++k) {
            const NibbleLookup& t = s.terms[i].lookups[k];
            VReg half = bytesAt(t.start, at);
            if (t.high) {   // a shift of words: the mask below drops the bits from the byte above
                Instruction down = vop(Op::VPSRLW_RRI, exp.mintVector(W), half, NO_REG, W);
                down.imm = 4;
                out.push_back(down);
                half = down.rd;
            }
            const VReg entry = vex3(Op::VPSHUFB_RR, tables[i][k], vex3(Op::VPAND_RR, half, lowHalf));
            acc = acc == NO_REG ? entry : vex3(Op::VPAND_RR, acc, entry);
        }
        return acc;
    };
    // The lanes where term i holds, or where it does not, among the W bytes `at` into the window.
    auto lanesOf = [&](size_t i, bool negated, int32_t at) {
        const MaskTerm& t = s.terms[i];
        const bool table = !t.lookups.empty();
        VReg lhs = compared[i];
        if (lhs == NO_REG || kMasks || t.highBit) {
            lhs = table ? lookedUp(i, at) : bytesAt(t.start, at);
            if (t.hasOr) lhs = vex3(Op::VPOR_RR, lhs, orB[i]);
        }
        // A high-bit term compares its bytes, as signed, with 0 (set: 0 > byte) or with
        // 0xFF = -1 (clear: byte > -1).
        if (t.highBit) {
            const VReg bound = bcastImm(negated ? 0xFF : 0);
            if (kMasks) return Lanes{cmpk(lhs, bound, negated ? 6 : 1), false};
            return Lanes{negated ? vex3(Op::VPCMPGTB_RR, lhs, bound) : vex3(Op::VPCMPGTB_RR, bound, lhs), false};
        }
        const bool wantsUnequal = table != negated;   // looked-up entries hold where they are not zero
        if (kMasks) return Lanes{cmpk(lhs, rhsB[i], wantsUnequal ? 4 : 0), false};
        if (compared[i] == NO_REG) compared[i] = vex3(Op::VPCMPEQB_RR, lhs, rhsB[i]);
        return Lanes{compared[i], wantsUnequal};
    };
    // Two nodes ANDed or ORed. An OR is the complement of the complements' AND.
    auto joined = [&](LaneNode::Kind kind, Lanes a, Lanes b) {
        const bool either = kind == LaneNode::Kind::Or;
        if (kMasks) {
            out.push_back(Instr::k_rrr(either ? Op::KORQ_KKK : Op::KANDQ_KKK, exp.mintMask(), a.reg, b.reg));
            return Lanes{out.back().rd, false};
        }
        const bool notA = a.inverted != either, notB = b.inverted != either;
        if (notA && notB) return Lanes{vex3(Op::VPOR_RR, a.reg, b.reg), !either};
        if (notA) return Lanes{vex3(Op::VPANDN_RR, a.reg, b.reg), either};   // ~a & b
        if (notB) return Lanes{vex3(Op::VPANDN_RR, b.reg, a.reg), either};
        return Lanes{vex3(Op::VPAND_RR, a.reg, b.reg), either};
    };
    // Every mask's bits for one half of the window after the other, the later half's above the earlier's.
    std::vector<Lanes> lanes(s.logic.nodes.size());
    MaskRewire r{pre, s.iv.exit, s.iv.latch, s.L, {}};
    for (int32_t at = 0; at < s.trip; at += W) {
        loaded.clear();
        compared.assign(s.terms.size(), NO_REG);
        for (size_t n = 0; n < lanes.size(); ++n) {
            const LaneNode& node = s.logic.nodes[n];
            lanes[n] = node.kind == LaneNode::Kind::Test ? lanesOf(node.a, node.negated, at)
                                                         : joined(node.kind, lanes[node.a], lanes[node.b]);
        }
        for (size_t i = 0; i < s.masks.size(); ++i) {
            const VReg bits = exp.mint();
            const VReg from = lanes[s.masks[i].root].reg;
            if (kMasks) {
                out.push_back(Instr::kmovq_rk(bits, from));
            } else {
                // VPMOVMSKB at both widths: size 16 encodes `vpmovmskb r32, xmm`.
                Instruction mm{Op::VPMOVMSKB_YMM_RR};
                mm.rd = bits;
                mm.rs1 = from;
                mm.size = W;
                out.push_back(mm);
            }
            if (at == 0) {
                r.masks.push_back(MaskValue{s.masks[i].join, bits});
                continue;
            }
            Instruction up = Instr::shl_ri(exp.mint(), bits, W);
            up.size = 8;
            out.push_back(up);
            Instruction both = Instr::or_rr(exp.mint(), r.masks[i].mask, up.rd);
            both.size = 8;
            out.push_back(both);
            r.masks[i].mask = both.rd;
        }
    }
    for (size_t i = 0; i < s.masks.size(); ++i) {
        if (!lanes[s.masks[i].root].inverted) continue;
        Instruction flip = Instr::xor_ri(exp.mint(), r.masks[i].mask, s.trip == 16 ? 0xFFFF : -1);
        flip.size = s.trip == 64 ? 8 : 4;
        out.push_back(flip);
        r.masks[i].mask = flip.rd;
    }
    // No vzeroupper here: a hoisted broadcast stays live across this point, and
    // vzeroupper would zero its upper half. finalizeYmmFunction places one at
    // each call and exit where the uppers may be dirty.

    auto& pins = pre->irBlock->instructions;
    pins.pop_back();                                   // the `jmp header`
    pins.insert(pins.end(), out.begin(), out.end());
    pins.push_back(Instr::jmp(s.iv.exit->irBlock));
    rewires.push_back(std::move(r));
}

// AND THE GUARD, now that its loop is gone. A `for 0..N` with constant N enters
// through `cmp 0, N ; jge exit ; jmp preheader`, which foldConstantCondBranch
// deliberately leaves for the unroller and LoopGuardElim -- but with the loop
// replaced neither will ever see it, and left alone it is a dead compare and
// branch inside the enclosing scan loop on every window. Decided by the same
// test (operands constant above the compare in its block); the phis of the arm
// that loses the edge realign from the phi snapshot, and the compare's
// constants are DCE's.
void decideMaskLoopGuards(const std::vector<MaskRewire>& rewires) {
    const ConstOperandResolver blockOnly;   // unbuilt: each guard's own constants, mid-rewrite
    for (const MaskRewire& r : rewires) {
        if (r.pre->predecessors.size() != 1) continue;
        CFGBlock* g = r.pre->predecessors[0];
        bool taken = false;
        if (!decideConstantBranch(*g, blockOnly, taken)) continue;
        auto& gin = g->irBlock->instructions;
        const size_t n = gin.size();
        if (gin[n - 2].targetBlock() != r.pre->irBlock && gin[n - 1].targetBlock() != r.pre->irBlock)
            continue;
        if (taken) gin[n - 1].setTargetBlock(gin[n - 2].targetBlock());
        gin.erase(gin.begin() + static_cast<std::ptrdiff_t>(n - 2));
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("LoopIdiom", "  %s: mask loop's guard decided -> %s\n",
                            blockId(g).c_str(), taken ? "taken" : "fallthrough");
    }
}

// The mask-build idiom (loop_idiom.h): how many loops became vector code. `replace` false only
// recognizes: under the CFG debug trace it prints, per loop, the decline reason or what it
// would replace.
size_t formMaskBuildIdioms(IdiomScan& scan, bool replace) {
    CFG& cfg = scan.cfg;
    static const std::string only = kLoopIdiomMaskOnly.asStr();
    if (!only.empty() && std::string(cfg.function->name.c_str()).find(only) == std::string::npos)
        replace = false;

    std::vector<MaskSite> sites = collectMaskSites(scan, replace);
    if (!replace || sites.empty()) return 0;
    std::vector<VReg> kept;
    for (const MaskSite& s : sites)
        for (const BuiltMask& m : s.masks) kept.push_back(m.join);
    retireSiteLoops(scan.exp(), sites, kept);

    // ---- Instructions first: the vector code lands at the end of each preheader
    //      (the expander's window, before the CFG changes), which then jumps to the
    //      exit with the mask instead of entering the loop.
    std::vector<MaskRewire> rewires;
    for (const MaskSite& s : sites) emitMaskBuild(s, scan.exp(), scan.defBlk(), scan.fn, rewires);

    // ---- Then the values and the CFG. Every use of a mask's latch value after
    //      the loop reads the computed mask; the exit's phis take it on the new
    //      edge from the preheader; the loop, now unreachable, falls away.
    for (const MaskRewire& r : rewires)
        for (auto& blk : cfg.blocks) {
            if (!blk->irBlock || r.L->contains(blk.get())) continue;
            for (Instruction& in : blk->irBlock->instructions)
                for (const MaskValue& m : r.masks) replaceVRegUse(in, m.join, m.mask);
        }
    std::vector<PhiArgsByPred> caps = cfgSnapshotPhis(cfg);
    for (const MaskRewire& r : rewires)
        for (PhiArgsByPred& c : caps)
            if (c.blk == r.exit) {
                auto it = c.in.find(r.latch);
                c.in[r.pre] = (it != c.in.end()) ? it->second : NO_REG;
            }
    decideMaskLoopGuards(rewires);
    finishIdiomRewires(cfg, caps, rewires);
    return rewires.size();
}

bool formLoopIdioms(CFG& cfg, AnalysisManager& am) {
    static const bool maskOn = kLoopIdiomMask.asBool();
    static const bool fillOn = kLoopIdiomFill.asBool();
    static const bool copyOn = kLoopIdiomCopy.asBool();
    if (!cfg.function) return false;
    bool changed = false;
    std::optional<IdiomScan> scan(std::in_place, cfg, am);
    auto edited = [&]() {
        changed = true;
        am.invalidate(ChangeKind::Cfg);
        scan.emplace(cfg, am);   // what the edit left, with fresh analyses
    };
    if ((maskOn || cfgDebugActive()) && formMaskBuildIdioms(*scan, maskOn) != 0) edited();
    if (fillOn && formFillIdioms(*scan) != 0) edited();
    if (copyOn && formCopyIdioms(*scan) != 0) changed = true;
    return changed;
}
