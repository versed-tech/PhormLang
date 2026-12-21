#include <transphorm/cfg/transforms/loop_carried_load.h>

#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/affine_iv.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>                 // a value's def and uses, by its blocks
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>                    // insertPosBeforeTerminators (hoist point)
#include <transphorm/cfg/verify.h>                                 // phorm_verify::enabled
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <vector>
#include <optional>

namespace {

bool isPlainLoad(Op op) { return op == Op::MOV_RM || op == Op::MOVX_RM; }

// Every op that reads or writes memory: `isMemLoad || isMemStore` misses the ARITH_RM
// reads (base in rs2) and MEM_COPY / MEM_ZERO (no base position at all).
bool touchesMemory(Op op) {
    return accessesMemory(op) || isAggregateMemOp(op);
}

} // namespace

std::vector<DependencyRunner> LoopCarriedLoad::dependencies() {
    return { CFG2_ANALYSIS_DEP(LoopAnalysis) };
}

// What the header's first load and last store were proven to be: the canonical
// addresses, the loaded and stored values, and the byte stride of one iteration.
struct LclCandidate {
    int firstMem = -1;
    int lastMem = -1;
    RegAddr regL{};
    InstrAccess::AddrOrigin aL{};
    InstrAccess::AddrOrigin aS{};
    VReg result = NO_REG;
    VReg stored = NO_REG;
    int64_t sc = 0;
};

// The pass's working state across loops: the mention index, the vreg minter and
// whether anything changed.
struct LoopCarriedLoadRun {
    CFG& cfg;
    VRegMinter minter;
    std::optional<MentionIndex> mentionsBuilt{};
    bool changed = false;

    explicit LoopCarriedLoadRun(CFG& c) : cfg(c), minter(c) {}

    MentionIndex& mentions();
    bool narrowUsesOnly(VReg r, uint8_t w);
    void decline(CFGBlock* H, const LoopIV& iv, const char* why);
    const char* matchAccesses(InstrVec& ins, LclCandidate& c);
    const char* proveCarried(const LoopIV& iv, const Instruction& L, LclCandidate& c);
    void promote(LoopInfo* Lp, LoopIV& iv, CFGBlock* H, CFGBlock* preheader, const LclCandidate& c);
    bool tryIv(LoopInfo* Lp, LoopIV& iv);
};

// Strict SSA: one def per vreg. A def or a use is read from the blocks naming the value,
// never through a pointer kept across an edit: a promotion's inserts into a preheader
// and a header can reallocate those vectors. The index is built at the first question
// (most loops are declined before one) and kept current instead of rebuilt -- each
// promotion notes the blocks it writes and adds its rename.
MentionIndex& LoopCarriedLoadRun::mentions() {
    if (!mentionsBuilt) mentionsBuilt.emplace(cfg);
    return *mentionsBuilt;
}

// Every use narrow? (InstrAccess::readsAtMostBytes, as in store_to_load): an extending
// load whose result is only read narrowly did not need to extend, which is
// what lets the RAW stored value be carried instead of a re-extended one.
bool LoopCarriedLoadRun::narrowUsesOnly(VReg r, uint8_t w) {
    bool any = false;
    for (CFGBlock* b : mentions().blocksOf(r)) {
        if (!b->reachable || !b->irBlock) continue;
        for (const Instruction& U : b->irBlock->instructions) {
            VRegList uses;
            InstrAccess::getUses(U, uses);
            if (std::find(uses.begin(), uses.end(), r) == uses.end()) continue;
            any = true;
            if (!InstrAccess::readsAtMostBytes(U, r, w)) return false;
        }
    }
    return any;
}

// Every decline names its reason: a pass that traces only when it fires
// cannot tell "declined" from "never reached".
void LoopCarriedLoadRun::decline(CFGBlock* H, const LoopIV& iv, const char* why) {
    CFG_DEBUG_PRINT("LoopCarriedLoad", "  %s: loop@%s iv v%d: decline -- %s\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    blockId(H).c_str(), static_cast<int>(iv.phiResult.num()), why);
}

// The body must be the header plus latch blocks that touch no memory,
// so nothing can write the location between the store and the next
// iteration's load.
//
// isMemLoad/isMemStore rather than accessesMemory, and DELIBERATELY:
// the question here is what can WRITE the location, and an
// intervening READ cannot invalidate a forwarded store.
//
// That the narrow pair answers exactly that question is true by
// construction, not by inspecting rows: isMemStore(op) IS
// `memBasePos(op) == Rd`, so "writes memory" and isMemStore are the
// same predicate. The ops accessesMemory adds are by definition the
// ones that are neither, and test_mem_access_class.cpp pins that
// every one of them is Rs2-base -- a family that therefore cannot
// contain a write. So widening here would buy no correctness while
// making a bail-out test (and the firstMem/lastMem anchors below)
// strictly more conservative.
bool lclNonHeaderBlockTouchesMemory(LoopInfo* Lp, CFGBlock* H) {
    bool otherMem = false;
    for (CFGBlock* b : Lp->blocks) {
        if (b == H || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (touchesMemory(in.op) || InstrAccess::entersOtherCode(in.op) ||
                in.op == Op::ASM_BLOCK) { otherMem = true; break; }
        if (otherMem) break;
    }
    return otherMem;
}

// The header's first memory access must be a plain indexed load and its last an
// indexed store, both over the same canonical address. Returns the decline reason, or
// nullptr with `c` filled.
const char* LoopCarriedLoadRun::matchAccesses(InstrVec& ins, LclCandidate& c) {
    // First memory access must be the load; last must be the store.
    int firstMem = -1, lastMem = -1;
    bool sawCall = false;
    for (size_t i = 0; i < ins.size(); ++i) {
        const Instruction& in = ins[i];
        if (InstrAccess::entersOtherCode(in.op) || in.op == Op::ASM_BLOCK) {
            sawCall = true; break;
        }
        if (!touchesMemory(in.op)) continue;
        if (firstMem < 0) firstMem = static_cast<int>(i);
        lastMem = static_cast<int>(i);
    }
    if (sawCall) return "the header calls or runs #asm";
    if (firstMem < 0 || lastMem <= firstMem) {
        return "the header has fewer than two memory accesses";
    }

    Instruction& L = ins[firstMem];
    Instruction& S = ins[lastMem];
    if (!isPlainLoad(L.op) || !isMemStore(S.op)) {
        return "first access is not a plain load or last is not a store";
    }
    const MemOperand addrL = memOperand(L);
    const MemOperand addrS = memOperand(S);
    const RegAddr* regL = std::get_if<RegAddr>(&addrL);
    const RegAddr* regS = std::get_if<RegAddr>(&addrS);
    if (!regL || !regS || regL->index == NO_REG || regS->index == NO_REG) {
        return "load or store is not indexed";
    }

    // THE WHOLE ADDRESS, canonicalized. Base, index, scale and a BYTE
    // offset all come from the shared InstrAccess::traceAddrOrigin, so a
    // `mov` of the base, or the two accesses reaching it through separate
    // widens of one value, cannot make one pointer look like two and stop
    // the promotion.
    //
    // traceAddrOrigin normalizes to bytes, so the ordering-immunity below
    // holds, and it carries a width guard: a 32-bit add ZERO-EXTENDS into
    // the 64-bit register, so at the wrap point the value the SIB indexes
    // with is not `i + imm` at all. (All three FoldAddrModes runs precede
    // this pass's one call site, so the constant is normally already in the
    // disp; the guard matters if this pass moves earlier.)
    auto findDefFn = [&](VReg r) -> const Instruction* { return mentions().lastDef(r).in; };
    const InstrAccess::AddrOrigin aL = InstrAccess::traceAddrOrigin(L, findDefFn);
    const InstrAccess::AddrOrigin aS = InstrAccess::traceAddrOrigin(S, findDefFn);
    // The OBJECT, not just the base register: a slot-form or slot-LEA address has
    // an empty base and names its object by frameSlot, so two different stack
    // buffers compare equal on `base` alone -- and this pass then carried one
    // buffer's store into the other's load (selftest carried_load_slots).
    if (aL.base != aS.base || aL.frameSlot != aS.frameSlot) {
        return "load and store name different base objects";
    }
    if (aL.index != aS.index) return "different index values";
    if (aL.size != aS.size || aL.size == 0) return "different access widths";
    if (aL.scale != aS.scale) return "different scales";
    if (L.isRdFP() || S.isRsFP()) return "floating-point access";
    const VReg result = L.rd, stored = S.rs1;
    if (!x64::isVirtualReg(result) || !x64::isVirtualReg(stored)) {
        return "load result or stored value is not a virtual register";
    }

    c.firstMem = firstMem;
    c.lastMem = lastMem;
    c.regL = *regL;
    c.aL = aL;
    c.aS = aS;
    c.result = result;
    c.stored = stored;
    return nullptr;
}

// THE PROOF: iteration k+1 reads what iteration k wrote. Returns the decline reason,
// or nullptr with `c.sc` set.
const char* LoopCarriedLoadRun::proveCarried(const LoopIV& iv, const Instruction& L, LclCandidate& c) {
    // Done in BYTES, because a constant offset from the IV can sit in
    // EITHER half of the address -- in the index (`[p + (iv-1)*4]`) or
    // in the displacement (`[p + iv*4 - 4]`) -- and foldAddressModes
    // moves it from the first form to the second. Comparing index
    // offsets alone, with `L.disp == S.disp` as a side condition, would see
    // those two spellings of one address as unrelated and stop promoting
    // (prefix_sum keeps its per-iteration reload: 45.8 -> 79.1us). Byte
    // offsets make the two spellings equal by
    // construction, so no ordering between the passes is load-bearing.
    // Both addresses must be indexed by THE LOOP'S OWN IV for "one
    // iteration apart" to mean anything; equal-but-unrelated indices would
    // satisfy the arithmetic below while stepping by something else.
    if (c.aL.index.origin != iv.phiResult) return "index is not the loop's IV";
    // The preheader rewrite below re-emits the load as
    // `[base + init*scale + byteOffset]`, so the two things it needs from
    // the canonical form have to be expressible:
    //
    //   * NO WIDEN ON THE INDEX. With `extSig != 0` the canonical index is
    //     `movx(iv)`, and substituting the raw `iv.init` for it would drop
    //     the extension.
    //   * THE BYTE OFFSET MUST FIT A 32-BIT disp, which is the field it is
    //     about to be written into. Folding a constant out of the index
    //     multiplies it by the scale, so a large index constant can leave a
    //     byte offset that a displacement cannot hold.
    if (c.aL.index.extSig != 0) return "the index is widened";
    if (c.aL.baseRegOffset < INT32_MIN || c.aL.baseRegOffset > INT32_MAX) {
        return "byte offset does not fit a disp";
    }
    c.sc = c.aL.scale ? c.aL.scale : 1;
    if (c.aL.byteOffset + iv.step * c.sc != c.aS.byteOffset) {
        return "the load does not read what the previous iteration stored";
    }

    // Carrying the raw stored value is only right when the load's
    // extension is unobservable.
    if (!narrowUsesOnly(c.result, L.size)) return "the load's extension is observed";
    return nullptr;
}

// Exactly one entry edge and at least one back edge. nullptr when there is no
// unique preheader.
CFGBlock* lclUniquePreheader(LoopInfo* Lp, CFGBlock* H) {
    CFGBlock* preheader = nullptr;
    bool multiEntry = false;
    for (CFGBlock* p : H->predecessors) {
        const bool inLoop = Lp->contains(p);
        if (inLoop) continue;
        if (preheader) { multiEntry = true; break; }
        preheader = p;
    }
    if (multiEntry || !preheader || !preheader->irBlock) return nullptr;
    return preheader;
}

// Load the first iteration's element in the preheader, carry the stored value around
// the back edge in a header phi, and rewrite the old load's uses to the phi.
void LoopCarriedLoadRun::promote(LoopInfo* Lp, LoopIV& iv, CFGBlock* H, CFGBlock* preheader,
                                 const LclCandidate& c) {
    auto& ins = H->irBlock->instructions;
    const Instruction& L = ins[c.firstMem];
    const VReg result = c.result;
    const VReg stored = c.stored;
    const InstrAccess::AddrOrigin& aL = c.aL;
    const InstrAccess::AddrOrigin& aS = c.aS;

    // Preheader: load the element the first iteration would have read.
    //
    // Built from the CANONICAL address with the IV replaced by its initial
    // value -- `[base + init*scale + byteOffset]`. The byte offset already
    // carries every constant the index had, so there is nothing left to add.
    //
    // `insertPosBeforeTerminators`: this must run on every path into the
    // loop, so the group start comes from firstTerminatorPos, past a drop
    // interleaved between the Jcc and the jmp.
    InstrVec& pre = preheader->irBlock->instructions;
    size_t at = insertPosBeforeTerminators(pre);
    const VReg preVal = minter.mintLike(result);
    Instruction pl = L;                 // same op/size/flags
    pl.rd    = preVal;
    // The register byteOffset is relative to, which is L's base only when no
    // constant was folded off it. It feeds L's base, so it is available here.
    RegAddr preAddr = c.regL;           // L's segment
    preAddr.base  = aL.baseReg;
    preAddr.index = iv.init;
    preAddr.scale = static_cast<int8_t>(aL.scale);
    preAddr.disp  = static_cast<int32_t>(aL.baseRegOffset);
    setMemOperand(pl, preAddr);
    pre.insert(pre.begin() + static_cast<long>(at), { pl });

    // Header phi carrying the stored value around the back edge.
    std::vector<VReg> args;
    args.reserve(H->predecessors.size());
    for (CFGBlock* p : H->predecessors)
        args.push_back(Lp->contains(p) ? stored : preVal);
    const VReg carried = minter.mintLike(result);
    Instruction ph = Instr::phi(carried, args);
    ph.size = L.size;
    const size_t phiEnd = cfgAfterPhis(*H->irBlock);
    ins.insert(ins.begin() + static_cast<long>(phiEnd), ph);

    // The load moved by one slot when the phi went in.
    ins[static_cast<size_t>(c.firstMem) + 1] = Instr::nop();

    mentions().noteBlock(preheader);
    mentions().noteBlock(H);

    // RE-READ the blocks to rewrite uses, never through a pointer taken
    // before the two inserts above: inserting into a vector both shifts its
    // elements and may REALLOCATE it. Pointers collected earlier would rewrite
    // the wrong instructions and leave the load's result used with its def
    // deleted.
    //
    // callArgs is included because that is where a PHI keeps its inputs
    // and a CALL its arguments. The new phi is rewritten too: when the store
    // writes back the loaded value itself (`a[i+2] = a[i+1]`, an overlapping
    // copy), its back-edge argument is the load's result, and what the next
    // iteration reads is then the phi's own value.
    for (CFGBlock* b2 : mentions().blocksOf(result)) {
        if (!b2->reachable || !b2->irBlock) continue;
        mentions().add(b2, carried);
        for (Instruction& in2 : b2->irBlock->instructions) {
            if (in2.rs1 == result) in2.rs1 = carried;
            if (in2.rs2 == result) in2.rs2 = carried;
            if (in2.rs3 == result) in2.rs3 = carried;
            for (VReg& arg : in2.callArgs)
                if (arg == result) arg = carried;
            // `rd` is a USE on a store (the base address), so it needs
            // rewriting too -- see the twin note in load_cse.cpp.
            if (in2.rd == result && InstrAccess::getDef(in2) != in2.rd)
                in2.rd = carried;
        }
    }

    CFG_DEBUG_PRINT("LoopCarriedLoad",
        "  %s: carried v%d across the back edge (load iv%+lld bytes, "
        "store iv%+lld bytes, step %+lld elems x%lld)\n",
        cfg.function->name.c_str(), static_cast<int>(result.num()),
        static_cast<long long>(aL.byteOffset), static_cast<long long>(aS.byteOffset),
        static_cast<long long>(iv.step), static_cast<long long>(c.sc));
    changed = true;
    if (phorm_verify::enabled()) mentions().checkCovers(cfg, "LoopCarriedLoad");
}

// Try to promote the load carried by one IV of `Lp`. True when it promoted (the caller
// stops at one promotion per loop).
bool LoopCarriedLoadRun::tryIv(LoopInfo* Lp, LoopIV& iv) {
    CFGBlock* H = iv.header;
    if (!H || !H->irBlock || iv.step == 0) return false;
    auto& ins = H->irBlock->instructions;

    if (lclNonHeaderBlockTouchesMemory(Lp, H)) {
        decline(H, iv, "a non-header loop block touches memory");
        return false;
    }

    LclCandidate c;
    if (const char* why = matchAccesses(ins, c)) { decline(H, iv, why); return false; }
    if (const char* why = proveCarried(iv, ins[c.firstMem], c)) { decline(H, iv, why); return false; }

    CFGBlock* preheader = lclUniquePreheader(Lp, H);
    if (!preheader) { decline(H, iv, "no unique preheader"); return false; }

    promote(Lp, iv, H, preheader, c);
    return true;
}

bool LoopCarriedLoad::run(CFG& cfg, AnalysisManager& am) {
    Function* fn = cfg.function;
    if (!fn) return false;
    am.getResult<LoopAnalysis>(cfg);
    // No local debug flag: CFG_DEBUG_PRINT already tests cfgDebugActive()
    // itself, so a `trace` variable here would only ever be dead.

    // ONE minter for the pass, seeded once. It owns the clamp to
    // `kFirstVirtualReg` -- a mint below it silently becomes a machine register,
    // because virtuals and physregs share one index space -- plus the high-water publish and the
    // class carry. See vreg_minter.h.
    LoopCarriedLoadRun state(cfg);

    for (auto& Lp : cfg.loops) {
        std::vector<LoopIV> ivs;
        collectAffineIVs(cfg, Lp.get(), ivs);
        for (LoopIV& iv : ivs) {
            if (state.tryIv(Lp.get(), iv)) break;      // one promotion per loop; re-run to find more
        }
    }

    if (state.changed) am.invalidate(ChangeKind::Instrs);
    return state.changed;
}
