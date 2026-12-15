#include <transphorm/cfg/transforms/store_to_load.h>

#include <inphorm/x64_regs.h>   // x64::kFirstVirtualReg

#include <platphorm/flag_registry.h>   // Flag

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>                    // isAggregateMemOp
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>                    // kStlCrossBlock

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/memory_ssa.h>
#include <transphorm/cfg/cfg_access.h>   // forEachReachableInstrUses
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>                       // cfgAfterPhis
#include <transphorm/cfg/vreg_minter.h>                 // the phi a fully-available load becomes

#include <algorithm>
#include <climits>
#include <cstdio>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>

Flag kStlNarrowLoad{"stl-narrow-load", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                    "store-to-load: forward a load lying inside a wider integer store as a shift of the stored register"};

std::vector<DependencyRunner> StoreToLoad::dependencies() {
    // Dominance for the store-dominates-load check; MemorySSA (and the
    // ReachingDefs/Escape it needs) is fetched lazily in run() via getResult.
    return { CFG2_ANALYSIS_DEP(DominanceAnalysis) };
}

// The decline traces below render addresses with describeMemoryLocation
// (memory_location.h) -- the same renderer LICM's promotion traces use, so the
// two passes can never disagree about how an address reads. Declines are traced,
// not only successes: "why did StoreToLoad not fire here" is the question it gets
// asked (sha1's W expansion reloads a word the same block stored 3 instrs back).

// The pass's state over one function, and its steps (StoreToLoad::run is the driver).
struct StlRun {
    CFG& cfg;
    const MemorySSAResult& mssa;
    VRegMinter& minter;
    bool stlTrace{};
    const char* stlFn{};
    // Uses of each vreg, to decide whether a forwarded value still needs its
    // extension. Built here rather than shared: the pass already walks the
    // function once and the map is only consulted for loads it can forward.
    std::unordered_map<VReg, std::vector<const Instruction*>> usesOf{};
    std::unordered_map<VReg, const CFGBlock*> defBlockOf{};   // for forwardRegion
    // Memory-phi forwards, applied after the walk: inserting the phi shifts the block's
    // instruction indices, which MemorySSA's (block, index) keys still name.
    struct PhiForward { CFGBlock* blk; int idx; Instruction phi; Instruction rep; };
    std::vector<PhiForward> phiForwards{};
    // The shift ahead of a load forwarded from inside a wider store, inserted after the walk
    // for the same reason.
    struct FieldShift { CFGBlock* blk; int idx; Instruction shift; };
    std::vector<FieldShift> fieldShifts{};
    bool changed{};

    void collectUses();
    bool narrowUsesOnly(VReg r, uint8_t w) const;
    bool blocksForward(CFGBlock* B, int j, const MemoryLocation& want) const;
    bool forwardRegion(CFGBlock* S, CFGBlock* L, const CFGBlock* storedDef,
                       std::vector<CFGBlock*>& region, bool& loadBlockInRegion,
                       std::string& why) const;
    bool valueSurvives(const MemoryAccess* S, CFGBlock* P, int upTo,
                       const MemoryLocation& want, std::string& why) const;
    const char* buildForward(const Instruction& st, const Instruction& ld, VReg value, bool wholeStore,
                             Instruction& rep) const;
    void forwardMemoryPhi(const MemoryAccess* U, const MemoryAccess* clob);
    void forwardFromStore(const MemoryAccess* U, const MemoryAccess* clob);
    void applyPhiForwards();
};

void StlRun::collectUses() {
    forEachReachableInstrUses(cfg, [&](const CFGBlock* b, const Instruction& in, const VRegList& uses) {
        for (VReg u : uses)
            if (u != NO_REG) usesOf[u].push_back(&in);
        const VReg d = InstrAccess::getDef(in);
        if (d != NO_REG) defBlockOf[d] = b;
    });
}

// Does every use of `r` read at most `w` bytes of it? An extending load whose
// result is only ever consumed narrowly does not need to extend: the widen
// costs a cycle ON THE FORWARDED DEPENDENCY CHAIN, which is the whole reason
// forwarding was worth doing. A use as a memory BASE or INDEX reads the full
// 64 bits and forces the extension to stay.
bool StlRun::narrowUsesOnly(VReg r, uint8_t w) const {
    auto it = usesOf.find(r);
    if (it == usesOf.end() || it->second.empty()) return false;
    for (const Instruction* U2 : it->second)
        if (!InstrAccess::readsAtMostBytes(*U2, r, w)) return false;
    return true;
}

// Does the instruction at (B, j) block forwarding a store across it to a load
// of `want`? ONE definition, used for the same-block scan and the cross-block
// one alike -- a second copy of this test is how the two cases would come to
// disagree about what an intervening `#asm` means.
bool StlRun::blocksForward(CFGBlock* B, int j, const MemoryLocation& want) const {
    const Instruction& mid = B->irBlock->instructions[j];
    if (isCallOp(mid.op)) {
        // A CALL blocks UNLESS the location is a frame slot whose address
        // never left the function, in which case the callee has no way to name
        // it. That is a DIFFERENT AND STRONGER proof than the alias() verdict
        // this scan deliberately refuses to trust: it does not depend on
        // resolving two addresses to a common root, only on whether anything
        // ever handed the address out. So an `#asm` memwrite whose declared
        // base resolves to a different root than the load (ruled NoAlias)
        // cannot be forwarded over through this path.
        //
        // Needed IN ADDITION to the same refinement in walkClobber: the walk
        // decides which clobber this pass is handed, and this scan decides
        // whether to trust it. Relaxing only one leaves the other blocking.
        return mssa.callCanReach(want);
    }
    if (mid.op == Op::ASM_BLOCK) return true;
    // A struct copy or fill writes memory as a store does: the walk can step past one on
    // alias()'s word (its destination, MemoryAccess::writeLoc), which this scan does not
    // take, so it is tested here like a store, by what it writes. Two different frame
    // slots are also proof enough -- two distinct objects, named in the instruction -- and
    // a copy between locals is what an inlined struct argument or result leaves behind.
    const bool aggregate = isAggregateMemOp(mid.op);
    if (!aggregate && !isMemStore(mid.op)) return false;
    // An intervening store blocks UNLESS it is disjoint from the load by
    // index identity -- same base, same index vreg and scale, ranges that
    // cannot overlap for any value of the index. That test is purely
    // syntactic: it asks nothing of escape analysis or root provenance,
    // which is what this scan exists to avoid trusting (an `#asm`
    // memwrite whose declared base resolves to a different root than the
    // load is ruled NoAlias). An unrolled body stores
    // to every neighbouring element between the store that holds the
    // value and the load that wants it, so without this the scan rejects
    // every forward the walk just proved -- sha1's W expansion reloads
    // w[i] because copy 2 stored to w[i+1] in between.
    // Two bounded spans in one object are the same kind of proof: a
    // same-base store at another field (the end() sentinel's three stores
    // sit between its first store and the load of it) never blocks.
    const MemoryAccess* midAcc = mssa.accessFor(B, j);
    const MemoryLocation* written =
        !midAcc ? nullptr : midAcc->hasWriteLoc ? &midAcc->writeLoc : &midAcc->loc;
    if (written && !written->wildcard &&
        (disjointByIndexIdentity(*written, want) || disjointWithinBase(*written, want)))
        return false;
    if (aggregate && written && !written->wildcard && written->frameSlot >= 0 &&
        want.frameSlot >= 0 && written->frameSlot != want.frameSlot)
        return false;
    return true;
}

// THE REGION the stored value must survive: every block from which the load
// is reachable WITHOUT passing the store's block. With the store dominating the
// load, every path from one to the other lies inside it, so scanning it whole
// is the proof clobberFor's optimistic walk skips -- a back-edge store sits in
// the region and blocks.
//
// Declined when the region re-enters the store's block, or holds the def of
// the stored value: either lets the store or its value run again, so the
// vreg at the load need not be what memory holds. `loadBlockInRegion` says the
// load's own block recurs, so ALL of it can run between the two.
bool StlRun::forwardRegion(CFGBlock* S, CFGBlock* L, const CFGBlock* storedDef,
                           std::vector<CFGBlock*>& region, bool& loadBlockInRegion,
                           std::string& why) const {
    static const bool crossBlock = kStlCrossBlock.asBool();
    const size_t kMaxRegionBlocks = 64;  // a budget, in LLVM's MaxUsesToExplore spirit
    region.clear();
    loadBlockInRegion = false;
    if (!crossBlock) { why = "stl-cross-block off"; return false; }
    if (!DominanceAnalysis::dominates(S, L)) { why = "store does not dominate"; return false; }
    std::unordered_set<CFGBlock*> seen;
    std::vector<CFGBlock*> stk(L->predecessors.begin(), L->predecessors.end());
    while (!stk.empty()) {
        CFGBlock* b = stk.back();
        stk.pop_back();
        if (b == S || !seen.insert(b).second) continue;
        if (!b->reachable) continue;          // on no executed path
        if (!b->irBlock) { why = "no IR in " + blockId(b); return false; }
        if (b == storedDef) { why = "value defined in " + blockId(b); return false; }
        for (CFGBlock* s : b->successors)
            if (s == S) { why = "re-enters the store from " + blockId(b); return false; }
        if (b == L) loadBlockInRegion = true;
        else region.push_back(b);
        if (region.size() > kMaxRegionBlocks) { why = "over budget"; return false; }
        for (CFGBlock* p : b->predecessors) stk.push_back(p);
    }
    return true;
}

// Does the value store `S` wrote still sit in its location at (P, upTo) -- before the
// instruction at `upTo` of P, or at P's end with INT_MAX? ONE proof for both callers:
// a load reached from a dominating store, and a predecessor edge of a load's memory
// phi. Same block: the store comes first and nothing between blocks. Across blocks:
// the store dominates P, and the tail of the store's block, every block of the
// forwarding region, and the head of P are all scanned (see VERIFY LOCALLY in
// forwardFromStore).
bool StlRun::valueSurvives(const MemoryAccess* S, CFGBlock* P, int upTo,
                           const MemoryLocation& want, std::string& why) const {
    const Instruction& st = S->block->irBlock->instructions[S->instrIndex];
    CFGBlock* blockedIn = nullptr;
    int blockedAt = -1;
    auto scanRange = [&](CFGBlock* B, int lo, int hi) {
        if (blockedAt >= 0 || !B || !B->irBlock) return;
        const int n = static_cast<int>(B->irBlock->instructions.size());
        if (hi > n) hi = n;
        for (int j = lo; j < hi; ++j)
            if (blocksForward(B, j, want)) { blockedIn = B; blockedAt = j; return; }
    };
    if (S->block == P) {
        if (S->instrIndex >= upTo) {
            why = "store is at a later position (block '" + blockId(P) + "' idx " +
                  std::to_string(S->instrIndex) + " vs " + std::to_string(upTo) + ")";
            return false;
        }
        scanRange(P, S->instrIndex + 1, upTo);
    } else {
        auto dit = defBlockOf.find(st.rs1);
        const CFGBlock* storedDef = (dit != defBlockOf.end()) ? dit->second : nullptr;
        std::vector<CFGBlock*> region;
        bool loadBlockInRegion = false;
        if (!forwardRegion(S->block, P, storedDef, region, loadBlockInRegion, why)) {
            why = "no forwarding region from store '" + blockId(S->block) + "' idx " +
                  std::to_string(S->instrIndex) + " to '" + blockId(P) + "': " + why;
            return false;
        }
        scanRange(S->block, S->instrIndex + 1, INT_MAX);
        for (CFGBlock* mb : region) scanRange(mb, 0, INT_MAX);
        scanRange(P, 0, loadBlockInRegion ? INT_MAX : upTo);
    }
    if (blockedAt >= 0) {
        why = "intervening memory op in '" + blockId(blockedIn) + "' at [" +
              std::to_string(blockedAt) + "] " +
              renderInstr(blockedIn->irBlock->instructions[blockedAt]);
        return false;
    }
    return true;
}

// Load `ld` of a sub-qword width, forwarded from register `value`: `value` cut to the load's
// width and extended as the load would have extended it. A sized MOV_RR is no such cut: the
// interpreter copies the whole register and a coalesced copy keeps it whole in the JIT, so
// the bits above the width, which the load never read, would reach its readers. A plain
// load zero-extends.
static Instruction narrowingMove(const Instruction& ld, VReg value) {
    Instruction rep;
    rep.op = Op::MOVX_RR;
    rep.rd = ld.rd;
    rep.rs1 = value;
    rep.size = ld.size;
    if (ld.op == Op::MOVX_RM && ld.hasFlag(FLAG_SIGNED)) rep.setFlag(FLAG_SIGNED);
    return rep;
}

// The instruction that replaces load `ld` when it reads `value`, which a store `st`
// wrote (for a memory phi, one store per edge and `value` the new phi). Null `why`
// means `rep` is set. `wholeStore`: the load reads exactly the bytes the store wrote;
// otherwise it reads `value`'s low bytes, a field the caller shifted down out of a wider
// integer store.
const char* StlRun::buildForward(const Instruction& st, const Instruction& ld, VReg value, bool wholeStore,
                                 Instruction& rep) const {
    // REGISTER CLASS must match: the two classes share the virtual-register index
    // space, so nothing downstream would catch a MOV_RR between an XMM source and a
    // GPR destination. It surfaced as `structs_selftest`'s "float struct for-loop
    // mutation: got 105 want 205", a float read back as an integer.
    const bool ldFP = ld.isRdFP() || ld.isResultFP();
    const bool stFP = st.isRsFP() || st.isRdFP();
    if (ldFP != stFP) return "FP/GPR class mismatch";
    const VReg stored = st.rs1;
    if (stored == NO_REG || stored.num() < x64::kFirstVirtualReg ||
        ld.rd == NO_REG || ld.rd.num() < x64::kFirstVirtualReg)
        return "physreg operand";
    // The store must WRITE every byte the load READS. MustAlias already fixes offset
    // and size equal, so this is a belt-and-braces check on the instruction widths.
    if (wholeStore && st.size != ld.size) return "width differs from the store's";
    if (!wholeStore && (ldFP || st.op != Op::MOV_MR)) return "a field of a store that is not an integer register's";
    // Preserve the load's WIDTH SEMANTICS. A plain load of the full width is a
    // straight copy; an extending load (MOVX_RM) must keep extending, or a narrow
    // store's value would arrive un-widened and the high bits would be whatever the
    // producer left there. Carrying size + FLAG_SIGNED over to MOVX_RR reproduces
    // exactly what the load would have done.
    if (ldFP) {
        // A scalar FP load reads exactly the stored scalar; the copy moves the register.
        const bool sd = ld.op == Op::MOVSD_RM && st.op == Op::MOVSD_MR;
        const bool ss = ld.op == Op::MOVSS_RM && st.op == Op::MOVSS_MR;
        // An SSE ALU op whose right operand FoldLoadIntoAlu took from this location: its
        // register form reads the stored value, which a store of its precision wrote.
        const Op rr = InstrAccess::sseAluRegMemToRegReg(ld.op);
        const Op precisionStore = InstrAccess::isSseAluRegRegSingle(rr) ? Op::MOVSS_MR : Op::MOVSD_MR;
        if (sd || ss) {
            rep = Instr::copy(ld.rd, value);
        } else if (rr != ld.op && st.op == precisionStore) {
            rep = Instr::sse_rr(rr, ld.rd, ld.rs1, value);
        } else {
            return "FP load/store form not handled";
        }
    } else if (!wholeStore) {
        // A FIELD of a wider register: the bytes above it are the next field's, so the read
        // has to cut them off as the load did, with an extension both engines execute. A
        // sized register move is no such thing: emitted it is `mov r32, r32`, which clears
        // the upper half, but the interpreter copies the whole register, and a peephole that
        // knows the emitted form then drops the extension that follows it (`u64(p.lo) * 3`
        // read `p.hi` into the product under the interpreter at -O2).
        if (ld.op != Op::MOVX_RM && !(ld.op == Op::MOV_RM && ld.size == 4)) return "a field's load form not handled";
        rep = narrowingMove(ld, value);
    } else if (ld.op == Op::MOVX_RM && narrowUsesOnly(ld.rd, ld.size)) {
        // Extension not observable: a plain copy, which CopyProp then retires
        // entirely, leaving the recurrence one instruction per element instead of two.
        rep = Instr::mov_rr(ld.rd, value);
        rep.size = ld.size;
    } else if (ld.op == Op::MOVX_RM || (ld.op == Op::MOV_RM && ld.size < 8)) {
        // A plain narrow load too: the store wrote only its width of the register, and the
        // bits above it can still be live (a struct value held in one register keeps its
        // next field there), so it is cut like a field.
        rep = narrowingMove(ld, value);
    } else if (ld.op == Op::MOV_RM) {
        // Qword: the store wrote all 64 bits of the register, the load reads
        // all 64 of them -- the plain copy is exact.
        rep = Instr::mov_rr(ld.rd, value);
        rep.size = ld.size;
    } else {
        return "load form not handled";
    }
    return nullptr;
}

// A MEMORY PHI IN THE LOAD'S OWN BLOCK whose every incoming state is a store to
// this location: the value arrives from each predecessor in a register, so the
// load is a phi of the stored values (LLVM GVN's fully-available load, gcc's PRE).
// The loop case is atax's `tmp[i] += A[i][j] * x[j]`: the preheader stores 0.0,
// the latch stores the sum, and only loads lie between, so the running sum need
// not round-trip through memory every iteration. The phi's operands are the exact
// reaching states, not clobberFor's optimistic walk, and each one is re-proven by
// valueSurvives, as a single store is.
void StlRun::forwardMemoryPhi(const MemoryAccess* U, const MemoryAccess* clob) {
    const Instruction& ld = U->block->irBlock->instructions[U->instrIndex];
    std::vector<VReg> args;
    const Instruction* firstStore = nullptr;
    std::string why;
    for (size_t k = 0; k < clob->phiOperands.size() && why.empty(); ++k) {
        const MemoryAccess* in = clob->phiOperands[k];
        CFGBlock* pred = k < U->block->predecessors.size() ? U->block->predecessors[k] : nullptr;
        if (!in || in->kind != MemoryAccessKind::Def || in->loc.wildcard || !pred ||
            !in->block || !in->block->irBlock || in->instrIndex < 0) {
            why = "an incoming state is not a store";
            break;
        }
        const Instruction& st = in->block->irBlock->instructions[in->instrIndex];
        if (!isMemStore(st.op) ||
            alias(U->loc, in->loc, &mssa.escInfo) != AliasResult::MustAlias) {
            why = "incoming store from '" + blockId(pred) + "' (" + renderInstr(st) + ", " +
                  describeMemoryLocation(in->loc) + ") does not write this location";
            break;
        }
        Instruction probe;
        if (const char* bad = buildForward(st, ld, st.rs1, /*wholeStore=*/true, probe)) { why = bad; break; }
        if (!valueSurvives(in, pred, INT_MAX, U->loc, why)) break;
        if (!firstStore) firstStore = &st;
        args.push_back(st.rs1);
    }
    // Nothing between the block's entry and the load may write it either.
    if (why.empty()) {
        for (int j = 0; j < U->instrIndex; ++j)
            if (blocksForward(U->block, j, U->loc)) {
                why = "intervening memory op at [" + std::to_string(j) + "] " +
                      renderInstr(U->block->irBlock->instructions[j]);
                break;
            }
    }
    if (!why.empty() || !firstStore) {
        if (stlTrace)
            CFG_DEBUG_PRINT("StoreToLoad", "%s: skip load %s : memory phi: %s\n",
                            stlFn, describeMemoryLocation(U->loc).c_str(), why.c_str());
        return;
    }
    PhiForward pf{U->block, U->instrIndex, Instruction(), Instruction()};
    const VReg merged = minter.mintLike(ld.rd);
    pf.phi = Instr::phi(merged, args);
    pf.phi.size = ld.size;
    buildForward(*firstStore, ld, merged, /*wholeStore=*/true, pf.rep);
    CFG_DEBUG_PRINT("StoreToLoad", "  %s: forward %s memory phi of %zu stores -> load '%s'[%d]: v%d <- phi v%d\n",
                    stlFn, describeMemoryLocation(U->loc).c_str(), args.size(),
                    blockId(U->block).c_str(), U->instrIndex,
                    static_cast<int>(ld.rd.num()), static_cast<int>(merged.num()));
    phiForwards.push_back(pf);
}

void StlRun::forwardFromStore(const MemoryAccess* U, const MemoryAccess* clob) {
    // Otherwise only a real store forwards. LiveOnEntry has no stored value at all;
    // a wildcard Def is an opaque call; a phi elsewhere is a value that merges above
    // this block (partial availability: load-PRE proper).
    if (!clob || clob->kind != MemoryAccessKind::Def) {
        if (stlTrace)
            CFG_DEBUG_PRINT("StoreToLoad", "%s: skip load %s : clobber is %s, not a Def\n",
                            stlFn, describeMemoryLocation(U->loc).c_str(),
                            !clob ? "none"
                                  : (clob->kind == MemoryAccessKind::Phi ? "a Phi"
                                                                         : "LiveOnEntry"));
        return;
    }
    if (clob->loc.wildcard || !clob->block || !clob->block->irBlock ||
        clob->instrIndex < 0) {
        if (stlTrace)
            CFG_DEBUG_PRINT("StoreToLoad", "%s: skip load %s : clobber loc %s unusable\n",
                            stlFn, describeMemoryLocation(U->loc).c_str(), describeMemoryLocation(clob->loc).c_str());
        return;
    }

    // The SAME address, not merely an overlapping one -- or a load lying wholly INSIDE a wider
    // store: a small struct or enum that arrived in a register is stored whole and read back a
    // field at a time, and each field is that register's bytes `fieldAt` up (LLVM GVN's load
    // from a clobbering store). The shift that brings a field down writes flags, where the
    // load it replaces wrote none.
    const AliasResult ar = alias(U->loc, clob->loc, &mssa.escInfo);
    static const bool narrowOn = kStlNarrowLoad.asBool();
    int64_t fieldAt = 0;
    int64_t fieldEnd = 0;
    const bool inside = narrowOn && ar != AliasResult::MustAlias && U->loc.size < clob->loc.size &&
                        exactOverlapWithin(clob->loc, U->loc, fieldAt, fieldEnd) &&
                        fieldEnd - fieldAt == static_cast<int64_t>(U->loc.size) &&
                        (fieldAt == 0 || flagsDeadAfter(*U->block, static_cast<size_t>(U->instrIndex), *cfg.function));
    if (ar != AliasResult::MustAlias && !inside) {
        if (stlTrace)
            CFG_DEBUG_PRINT("StoreToLoad",
                            "%s: skip load %s : vs store %s is %s, need MustAlias or a load inside the store\n",
                            stlFn, describeMemoryLocation(U->loc).c_str(), describeMemoryLocation(clob->loc).c_str(),
                            ar == AliasResult::NoAlias ? "NoAlias" : "MayAlias");
        return;
    }

    const Instruction& st = clob->block->irBlock->instructions[clob->instrIndex];
    Instruction& ld = U->block->irBlock->instructions[U->instrIndex];
    if (!isMemStore(st.op)) {
        if (stlTrace)
            CFG_DEBUG_PRINT("StoreToLoad", "%s: skip load %s : clobber is not a store (%s)\n",
                            stlFn, describeMemoryLocation(U->loc).c_str(), renderInstr(st).c_str());
        return;
    }

    // A store's source is rs1 (`MOV_MR rd=base rs1=value rs2=index`).
    const VReg stored = st.rs1;
    const VReg result = ld.rd;
    Instruction rep;
    if (const char* bad = buildForward(st, ld, stored, !inside, rep)) {
        if (stlTrace)
            CFG_DEBUG_PRINT("StoreToLoad", "%s: skip load %s : %s (%s <- %s)\n",
                            stlFn, describeMemoryLocation(U->loc).c_str(), bad,
                            renderInstr(ld).c_str(), renderInstr(st).c_str());
        return;
    }

    // WHICH STORE'S VALUE IS IN THIS LOCATION -- not "is anything clobbering
    // it", which is what `clobberFor` is built for. That difference is a
    // SOUNDNESS limit, not a simplification: `clobberFor` walks THROUGH
    // transparent MemoryPhis using back-edge optimism, exactly right for
    // LICM's yes/no question (optimism errs safe there) and WRONG here. A Def
    // in a dominating block can be the answer on the first iteration and
    // stale on every one after, because the back edge carries a different
    // store the optimistic walk looked past.
    //
    // Trusting the walk across a join can forward a stale value over an enum
    // tag load, and the program then reads a payload of the wrong variant. So
    // the walk's answer is never trusted: the store must dominate the load, and
    // every block a path between them can cross (`forwardRegion`) is re-scanned
    // below. A back-edge store lies in that region, so that shape is refused, while a
    // store before a loop forwards to a load inside it when nothing in the
    // loop writes the location (the end() sentinel read on every iteration).
    //
    // VERIFY LOCALLY that nothing between the store and the load touches
    // memory, instead of taking clobberFor's word for it.
    //
    // clobberFor SKIPS any Def its alias() call rules NoAlias, and that
    // judgement can be wrong for a value question in ways it is not for the
    // yes/no question LICM asks. E.g. `#asm ... memwrite(p, 4)` between
    // `*p = 0` and `int r = *p`: after inlining, the asm's declared base and
    // the load can resolve to DIFFERENT roots, alias() answers NoAlias, and the
    // walk steps straight past the asm and hands back the `*p = 0` store.
    //
    // A same-block scan costs a few instructions and needs no alias proof at
    // all: an intervening store, call, or asm block simply declines. Loads
    // are transparent, which is the whole case this pass exists for.
    // Across a chain the scan spans three pieces: the tail of the clobber's
    // block, every intermediate block whole, and the head of the load's. Same
    // per-instruction test throughout -- it is `blocksForward`, so the
    // cross-block case cannot drift from the same-block one. `valueSurvives` holds
    // both halves, shared with the memory-phi case.
    const bool sameBlock = (clob->block == U->block);
    std::string why;
    if (!valueSurvives(clob, U->block, U->instrIndex, U->loc, why)) {
        if (stlTrace)
            CFG_DEBUG_PRINT("StoreToLoad", "%s: skip load %s : %s\n",
                            stlFn, describeMemoryLocation(U->loc).c_str(), why.c_str());
        return;
    }

    // The FUNCTION, both ENDPOINTS and the LOCATION, not just the two vregs.
    // A bare `v52 <- v48` cannot be attributed to a function at all, so a
    // wrong forward is unfindable in a whole-module trace -- and whether the
    // store and load are in the same block is the first thing to know about
    // one, since that is what separates the long-standing behaviour from the
    // single-predecessor-chain extension.
    CFG_DEBUG_PRINT("StoreToLoad",
                    "  %s: forward %s store '%s'[%d] -> load '%s'[%d]: v%d <- v%d (%s%s)\n",
                    stlFn, describeMemoryLocation(U->loc).c_str(),
                    blockId(clob->block).c_str(), clob->instrIndex,
                    blockId(U->block).c_str(), U->instrIndex,
                    static_cast<int>(result.num()), static_cast<int>(stored.num()),
                    ld.op == Op::MOVX_RM ? "extending" : "plain",
                    sameBlock ? "" : ", cross-block chain");
    if (inside && fieldAt != 0) {
        // The field's bytes, brought down to the register's low end; the load's own form
        // then reads them there.
        const VReg field = minter.mint(8, false);
        Instruction shift = Instr::shr_ri(field, stored, static_cast<uint8_t>(fieldAt * 8));
        shift.size = 8;
        fieldShifts.push_back({U->block, U->instrIndex, shift});
        buildForward(st, ld, field, /*wholeStore=*/false, rep);
        CFG_DEBUG_PRINT("StoreToLoad", "      a field %lld bytes into the stored v%d, through v%d\n",
                        static_cast<long long>(fieldAt), static_cast<int>(stored.num()), static_cast<int>(field.num()));
    }
    ld = rep;
    changed = true;
}

// The deferred edits: every load rewrite first, by its recorded index, then the insertions,
// so none moves an index another rewrite still needs: the field shifts, last index first
// within a block, then the phis at each block's head.
void StlRun::applyPhiForwards() {
    for (const PhiForward& pf : phiForwards)
        pf.blk->irBlock->instructions[static_cast<size_t>(pf.idx)] = pf.rep;
    std::sort(fieldShifts.begin(), fieldShifts.end(), [](const FieldShift& a, const FieldShift& b) {
        return a.blk != b.blk ? a.blk->id < b.blk->id : a.idx > b.idx;
    });
    for (const FieldShift& f : fieldShifts) {
        auto& ins = f.blk->irBlock->instructions;
        ins.insert(ins.begin() + f.idx, f.shift);
    }
    for (const PhiForward& pf : phiForwards) {
        auto& ins = pf.blk->irBlock->instructions;
        ins.insert(ins.begin() + static_cast<long>(cfgAfterPhis(*pf.blk->irBlock)), pf.phi);
        changed = true;
    }
}

bool StoreToLoad::run(CFG& cfg, AnalysisManager& am) {
    auto mssaPtr = am.getResult<MemorySSAAnalysis>(cfg);
    const MemorySSAResult& mssa = *mssaPtr;
    am.getResult<DominanceAnalysis>(cfg);                 // dom tree for dominates()

    // Runs on strict-SSA IR (SSA pipeline, beside LoadCSE), which is what makes
    // two accesses naming the same index vreg the same address -- see the
    // MustAlias rule in memory_location.cpp. On post-RA IR a vreg is no longer
    // one value and this pass would be unsound.
    VRegMinter minter(cfg);
    StlRun r{cfg, mssa, minter};
    r.stlTrace = cfgDebugActive();
    r.stlFn = cfg.function ? cfg.function->name.c_str() : "?";
    r.collectUses();

    for (const auto& accPtr : mssa.accesses) {
        const MemoryAccess* U = accPtr.get();
        if (U->kind != MemoryAccessKind::Use) continue;
        if (U->loc.wildcard || U->loc.size == 0 || !hasKnownBase(U->loc)) {
            if (r.stlTrace)
                CFG_DEBUG_PRINT("StoreToLoad", "%s: skip load %s : unusable location\n",
                                r.stlFn, describeMemoryLocation(U->loc).c_str());
            continue;
        }
        if (!U->block || !U->block->irBlock || U->instrIndex < 0) continue;

        const MemoryAccess* clob = mssa.clobberFor(U);
        static const bool memoryPhi = kStlMemoryPhi.asBool();
        if (memoryPhi && clob && clob->kind == MemoryAccessKind::Phi && clob->block == U->block)
            r.forwardMemoryPhi(U, clob);
        else
            r.forwardFromStore(U, clob);
    }
    r.applyPhiForwards();

    if (r.changed) am.invalidate(ChangeKind::Instrs);
    return r.changed;
}
