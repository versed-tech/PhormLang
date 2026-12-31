#include <transphorm/cfg/transforms/wide_scan.h>

#include <inphorm/ir_ops.h>
#include <inphorm/mem_access.h>                   // accessesMemory
#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>                     // x64::isVirtualReg

#include <platphorm/flat_map.h>

#include <transphorm/frame_slot.h>                      // makeFrameSlot: the walk's mask slots
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ir_operand_shape.h>                // requireXmmRdRs1: vexOp's op fixes its classes
#include <transphorm/mem_operand.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>
#include <transphorm/target_isa.h>

#include <transphorm/cfg/analyses/affine_iv.h>      // findEqualityBranch
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>  // collapseTrivialPhis's index
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>
#include <transphorm/cfg/transforms/loop_invariance.h>   // DefInstrMap / defThroughCopies
#include <transphorm/cfg/transforms/scan_loop_split.h>   // scanPathOf
#include <transphorm/cfg/transforms/ssa_rename.h>        // the carried values' SSA repair
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

static const char* const kTag = "WideScan";

static Flag kWideScanRunningOr{"wide-scan-running-or", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "wide scan: OR each window's vector mask into one register as it is made and compute the masks again on a hit, "
    "instead of holding every window's"};

static Flag kWideScanPlainWindows{"wide-scan-plain-windows", FlagTier::Tuning, CacheImpact::ModuleOutput, 32,
    "wide scan: windows the plain loop runs, from each entry, before it hands off to the wide loop; 0 enters the "
    "wide loop at once where it handles its candidates too"};

Flag kWideScanPlainHalves{"wide-scan-plain-halves", FlagTier::Tuning, CacheImpact::ModuleOutput, 128,
    "wide scan: wide-scan-plain-windows where a window is longer than the target's vector, its test already "
    "several vectors' OR: the wide loop gains less there, and pays only on a long run without a hit"};

Flag kWideScanMaxStep{"wide-scan-max-step", FlagTier::Tuning, CacheImpact::ModuleOutput, 64,
    "wide scan: the longest window, in bytes, whose scan is widened; a longer one is tested window by window; "
    "0: one vector of the target's"};

int64_t vectorBytes() { return std::max(targetIsa().vectorBits / 8, 32); }

// The windows of `step` bytes a plain loop runs before it hands off to a wide one of U: where it
// goes first whatever the flag says (no candidate loop), an iteration's worth.
int plainWindowsFor(int U, int64_t step) {
    static const int one = static_cast<int>(kWideScanPlainWindows.asInt());
    static const int halves = static_cast<int>(kWideScanPlainHalves.asInt());
    const int plain = one > 0 && step > vectorBytes() ? halves : one;
    return plain > 0 ? plain : U;
}

// Pages: the granule a mapped byte vouches for (wide_scan.h, LOADS).
static const int64_t kPage = 4096;

struct WideLoad {
    size_t  pathIdx = 0;     // the block on the scan path holding it
    size_t  instrIdx = 0;    // its index there
    int64_t span = 0;        // bytes the U windows read from its window-w address
};

struct WideScanPlan {
    LoopInfo* L = nullptr;
    CFGBlock* header = nullptr;     // H, with the one phi: the window IV
    CFGBlock* preheader = nullptr;  // P: H's one predecessor outside L, jumping only to H
    CFGBlock* test = nullptr;       // T: `m != 0` leaves L, `m == 0` goes to the latch
    CFGBlock* latch = nullptr;      // Lt: steps the IV and tests the next window
    CFGBlock* exit = nullptr;       // X: Lt's exit
    CFGBlock* cand = nullptr;       // Ce: where `m != 0` goes
    std::vector<CFGBlock*> path;    // H .. T
    VReg iv = NO_REG;
    VReg ivEntry = NO_REG;          // the IV's value from P
    VReg ivNext = NO_REG;           // the IV's value from Lt
    int64_t step = 0;               // S
    int64_t latchOff = 0;           // c: the latch continues while iv + c <=u bound
    VReg bound = NO_REG;            // Bd, invariant in L
    VReg mask = NO_REG;             // the value T tests against 0
    std::vector<VReg> maskVecs;     // when mask is movemasks alone: their vectors, ORed instead
    uint8_t vecBytes = 0;
    const Instruction* testCmp = nullptr;
    FlatSet<const Instruction*> skip;   // the test, and in vector mode the movemasks and their readers
    std::vector<WideLoad> loads;    // the loads a look-ahead may carry past a page

    // A window of several vectors: its mask is their movemasks joined.
    bool joined() const { return maskVecs.size() > 1; }
    bool movesMask(const Instruction& in) const {
        return in.op == Op::VPMOVMSKB_YMM_RR &&
               std::find(maskVecs.begin(), maskVecs.end(), in.rs1) != maskVecs.end();
    }

    // THE CANDIDATE LOOP (wide_scan.h): P is the header of the loop around L, entered once
    // and latched once from `outerLatch`; `candBlocks` is the candidate path -- every
    // block from Ce up to the outer latch, return blocks included -- writing no memory.
    // W runs it for each of its windows with a candidate, in order, and carries the outer
    // header's other phis (`carried`, each with its value on the latch edge) through.
    bool candLoop = false;
    CFGBlock* outerLatch = nullptr;
    std::vector<CFGBlock*> candBlocks;
    std::vector<VReg> candReads;    // the scan path's values the candidate path reads (the IV included)
    struct Carried { VReg rd; VReg back; uint8_t bytes; };
    std::vector<Carried> carried;
};

// No effect a wider look-ahead or a candidate path run inside W could reorder: no call, no
// store, no side effect besides a compare or a jump.
static const Instruction* firstEffect(const CFGBlock* b) {
    for (const Instruction& in : b->irBlock->instructions) {
        if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP) continue;
        if (isCallOp(in.op) || writesMemory(in.op) ||
            (InstrAccess::hasSideEffects(in.op) && !isJumpOp(in.op) && !InstrAccess::isCompareOnly(in.op)))
            return &in;
    }
    return nullptr;
}

// WideScanPlan::candLoop for the planned scan loop: nullptr and the fields set, or why
// not. Its absence is not a decline: W then enters L at the first window of an iteration
// with a candidate, which is all a loop that returns on its first hit needs.
static const char* planCandLoop(CFG& cfg, WideScanPlan& p) {
    LoopInfo* L = p.L;
    CFGBlock* P = p.preheader;
    LoopInfo* O = L->parent;
    if (!O) return "no loop around the scan";
    if (O->header != P) return "the scan's preheader is not the outer loop's header";
    if (P->predecessors.size() != 2 || O->backEdgeSources.size() != 1)
        return "the outer header is not entered once and latched once";
    CFGBlock* OL = O->backEdgeSources[0];
    CFGBlock* entry = P->predecessors[0] == OL ? P->predecessors[1] : P->predecessors[0];
    if (!entry || !entry->irBlock || O->contains(entry)) return "no outer entry block";

    // The outer header's phis: the IV's entry value, and the values the loop carries.
    bool ivFound = false;
    for (const Instruction& in : P->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) continue;
        VReg back = NO_REG;
        for (size_t k = 0; k < in.callArgs.size() && k < P->predecessors.size(); ++k)
            if (P->predecessors[k] == OL) back = in.callArgs[k];
        if (back == NO_REG) return "an outer phi without a latch value";
        if (in.rd == p.ivEntry) { ivFound = true; continue; }
        p.carried.push_back(WideScanPlan::Carried{ in.rd, back, static_cast<uint8_t>(in.operandBytes()) });
    }
    if (!ivFound) return "the scan's IV does not enter from the outer header";

    // The candidate path: Ce and everything it reaches before the outer latch.
    FlatSet<CFGBlock*> in;
    std::vector<CFGBlock*> work{ p.cand };
    bool reachesLatch = false;
    while (!work.empty()) {
        CFGBlock* b = work.back();
        work.pop_back();
        if (b == OL) { reachesLatch = true; continue; }
        if (in.count(b)) continue;
        if (b == P || L->contains(b)) return "the candidate path re-enters the scan or the outer header";
        if (!b->irBlock) return "the candidate path reaches a block with no code";
        if (!O->contains(b) && !b->successors.empty()) return "the candidate path leaves the loop to shared code";
        in.insert(b);
        for (CFGBlock* s : b->successors) work.push_back(s);
    }
    if (!reachesLatch) return "the candidate path does not return to the outer latch";
    for (CFGBlock* b : in)
        for (CFGBlock* q : b->predecessors)
            if (!in.count(q) && !(b == p.cand && q == p.test)) return "the candidate path is entered from the side";
    for (CFGBlock* q : OL->predecessors)
        if (!in.count(q)) return "the outer latch is reached from outside the candidate path";
    in.insert(OL);
    // No effect W's next window could miss. A block that returns is exempt: control never
    // comes back to W from it, so nothing W computed is read after it.
    for (CFGBlock* b : in)
        if (const Instruction* e = b->successors.empty() ? nullptr : firstEffect(b)) {
            CFG_DEBUG_PRINT(kTag, "  candidate loop: `%s` at %s\n", renderInstr(*e).c_str(), blockId(b).c_str());
            return "the candidate path has an effect (a store or a call)";
        }

    // Its values are read only inside it, by the outer header's phis, and by L's exit's
    // phis -- the edges the copy does not take or takes by name. And it does not read the
    // outer header's IV: inside W that name is the window W was entered at, not the one
    // whose candidate the copy handles (L's IV, which it may read, is remapped per window).
    VRegSet defs;
    for (CFGBlock* b : in)
        for (const Instruction& i : b->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(i);
            if (x64::isVirtualReg(d)) defs.insert(d);
            VRegList us;
            InstrAccess::getAllUses(i, us);
            for (VReg u : us)
                if (u == p.ivEntry) return "the candidate path reads the outer header's IV";
        }
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock || in.count(blk.get())) continue;
        for (const Instruction& i : blk->irBlock->instructions) {
            if (i.op == OpRegistry::PHI && (blk.get() == P || blk.get() == p.exit)) continue;
            VRegList us;
            InstrAccess::getAllUses(i, us);
            for (VReg u : us)
                if (defs.count(u)) return "a candidate-path value is read past the loop";
        }
    }
    for (auto& blk : cfg.blocks)
        if (in.count(blk.get()) && blk.get() != OL) p.candBlocks.push_back(blk.get());   // OL is copied apart
    // What it reads of the scan path: each window's entry hands these to the one copy.
    VRegSet pathDefs{ p.iv };
    for (CFGBlock* b : p.path)
        for (const Instruction& i : b->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(i);
            if (x64::isVirtualReg(d)) pathDefs.insert(d);
        }
    VRegSet reads;
    for (CFGBlock* b : in)
        for (const Instruction& i : b->irBlock->instructions) {
            VRegList us;
            InstrAccess::getAllUses(i, us);
            for (VReg u : us)
                if (pathDefs.count(u) && reads.insert(u).second) p.candReads.push_back(u);
        }
    std::sort(p.candReads.begin(), p.candReads.end());
    p.outerLatch = OL;
    p.candLoop = true;
    return nullptr;
}

const char* readScanLatch(const BasicBlock* again, const CFGBlock* Lt, VReg iv, VReg ivNext,
                          const DefInstrMap& defIns,
                          const VRegMap<VReg>& alongScan, int U, ScanLatch& out) {
    // The def a value has on the scan cycle: through copies, and through a latch phi to its
    // input on the scan's edge. `v` ends at the value the def defines.
    auto scanDef = [&](VReg& v) -> const Instruction* {
        for (int k = 0; k < 16; ++k) {
            if (auto a = alongScan.find(v); a != alongScan.end()) { v = a->second; continue; }
            const Instruction* d = defThroughCopies(v, defIns, false);
            if (d && d->op == OpRegistry::PHI) {
                if (auto a = alongScan.find(d->rd); a != alongScan.end()) { v = a->second; continue; }
                v = d->rd;
            }
            return d;
        }
        return nullptr;
    };
    // `v` is the IV plus a sum of constants: `cur + 31` on the stepped `cur + 32` is the IV
    // plus 63.
    auto ivPlus = [&](VReg v, int64_t& off) -> bool {
        off = 0;
        for (int depth = 0; depth < 8; ++depth) {
            if (v == iv) return true;
            const Instruction* d = scanDef(v);
            if (v == iv) return true;
            if (!d || d->op != Op::ADD_RI || d->operandBytes() != 8) return false;
            off += d->imm;
            v = d->rs1;
        }
        return false;
    };
    // next = iv + S, read off the defs (exact) at full width -- a narrower IV wraps where
    // these bounds do not.
    int64_t step = 0;
    if (!ivPlus(ivNext, step) || step <= 0) return "the latch does not step the IV by a positive constant";
    out.step = step;
    const auto& lins = Lt->irBlock->instructions;
    if (lins.size() < 3) return "the latch has no compare and branch";
    const Instruction& ljmp = lins[lins.size() - 1];
    const Instruction& ljcc = lins[lins.size() - 2];
    const Instruction& lcmp = lins[lins.size() - 3];
    if (ljmp.op != Op::X86_JMP || lcmp.op != Op::CMP_RR || lcmp.operandBytes() != 8)
        return "the latch is not a full-width `cmp; jcc; jmp`";
    const bool contJbe = ljcc.op == Op::X86_JBE && ljcc.targetBlock() == again;
    const bool exitJa  = ljcc.op == Op::X86_JA && ljmp.targetBlock() == again;
    if (!contJbe && !exitJa) return "the latch does not continue on `<=u`";
    if (!ivPlus(lcmp.rs1, out.latchOff)) return "the latch does not compare the IV plus a constant";
    out.bound = lcmp.rs2;
    // K and the entry guard as imm32 compares.
    const int64_t K = out.step * (U - 1) + out.latchOff - out.step;
    if (K < 0 || K + out.step * U > 0x7fffffff || out.step * plainWindowsFor(U, out.step) + out.latchOff > 0x7fffffff)
        return "the window bound does not fit an imm32";
    return nullptr;
}

// The vectors whose movemasks make up v, each shifted to its place and ORed in: v is nonzero
// exactly when one of them has a lane set. Returns the bits v may have set, counted from its
// lowest, or 0 where v is built any other way or an op could drop a bit.
int movemaskParts(VReg v, const DefInstrMap& defIns, std::vector<VReg>& vecs, uint8_t& bytes) {
    const Instruction* d = defInstrOf(defIns, v);
    if (!d || vecs.size() > 8) return 0;
    int bits = 0;
    if (d->op == Op::VPMOVMSKB_YMM_RR) {
        if (bytes != 0 && bytes != d->size) return 0;
        bytes = d->size;
        vecs.push_back(d->rs1);
        return d->size;
    }
    if (d->op == Op::MOV_RR || d->op == Op::COPY) {
        bits = movemaskParts(d->rs1, defIns, vecs, bytes);
    } else if (d->op == Op::SHL_RI && d->imm >= 0 && d->imm < 64) {
        bits = movemaskParts(d->rs1, defIns, vecs, bytes);
        if (bits != 0) bits += static_cast<int>(d->imm);
    } else if (d->op == Op::OR_RR) {
        const int a = movemaskParts(d->rs1, defIns, vecs, bytes);
        const int b = a != 0 ? movemaskParts(d->rs2, defIns, vecs, bytes) : 0;
        bits = b != 0 ? std::max(a, b) : 0;
    }
    return bits <= 8 * d->size ? bits : 0;
}

static const char* planWideScan(CFG& cfg, LoopInfo* L, ScalarEvolution& sev,
                                const DefInstrMap& defIns, int U, WideScanPlan& p) {
    for (auto& other : cfg.loops)
        if (other->parent == L) return "not innermost";
    CFGBlock* H = L->header;
    CFGBlock* Lt = nullptr;
    CFGBlock* P = nullptr;
    if (const char* why = singleLatchAndPreheader(L, Lt, P)) return why;
    if (P->successors.size() != 1) return "the preheader also branches elsewhere";

    // One phi: the window IV.
    const Instruction* phi = nullptr;
    for (const Instruction& in : H->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) continue;
        if (phi) return "the header carries a value besides the window IV";
        phi = &in;
    }
    if (!phi) return "no window IV";
    p.iv = phi->rd;
    for (size_t k = 0; k < phi->callArgs.size() && k < H->predecessors.size(); ++k) {
        if (H->predecessors[k] == P) p.ivEntry = phi->callArgs[k];
        if (H->predecessors[k] == Lt) p.ivNext = phi->callArgs[k];
    }
    if (p.ivEntry == NO_REG || p.ivNext == NO_REG) return "the IV phi lacks its preheader or latch value";

    CFGBlock* T = nullptr;
    if (const char* why = scanPathOf(L, T, p.path)) return why;
    EqualityBranch eb;
    if (!findEqualityBranch(T, eb) || eb.rhsReg != NO_REG || eb.rhsConst != 0)
        return "the test is not `m == 0`";
    if (eb.equalTarget != Lt) return "the `m == 0` edge does not go to the latch";
    if (L->contains(eb.notEqualTarget)) return "the `m != 0` edge stays in the loop (split it first)";
    if (Lt->predecessors.size() != 1) return "the latch is reached from more than the test";
    for (const Instruction& in : Lt->irBlock->instructions)
        if (in.op == OpRegistry::PHI) return "the latch has a phi";
    p.mask = eb.lhs;

    ScanLatch sl;
    if (const char* why = readScanLatch(H->irBlock, Lt, p.iv, p.ivNext, defIns, {}, U, sl)) return why;
    static const int64_t maxStep = kWideScanMaxStep.asInt();
    const int64_t longest = maxStep != 0 ? maxStep : vectorBytes();
    if (sl.step > longest) return "the window is longer than wide-scan-max-step";
    p.step = sl.step;
    p.latchOff = sl.latchOff;
    p.bound = sl.bound;
    if (!sev.isLoopInvariant(sev.getSCEV(p.bound), L)) return "the latch bound varies in the loop";
    CFGBlock* X = Lt->successors[0] == H ? Lt->successors[1] : Lt->successors[0];
    if (Lt->successors.size() != 2 || !X || L->contains(X)) return "the latch does not branch back and out";

    // Every instruction on the path: what the window clones skip, and the loads they carry.
    {
        const auto& tins = T->irBlock->instructions;
        for (size_t k = tins.size(); k-- > 0;)
            if (isJumpOp(tins[k].op)) continue;
            else { p.testCmp = &tins[k]; break; }
        if (!p.testCmp || !InstrAccess::isCompareOnly(p.testCmp->op)) return "the test does not end in a compare";
        p.skip.insert(p.testCmp);
    }
    // The mask: movemasks alone let W OR the vectors and move once.
    const int maskBits = movemaskParts(p.mask, defIns, p.maskVecs, p.vecBytes);
    if (maskBits == 0 || maskBits > 8 * p.testCmp->size) p.maskVecs.clear();
    VRegSet skipped;   // in vector mode: the movemasks and what reads them
    for (size_t bi = 0; bi < p.path.size(); ++bi) {
        const auto& ins = p.path[bi]->irBlock->instructions;
        for (size_t k = 0; k < ins.size(); ++k) {
            const Instruction& in = ins[k];
            if (in.op == OpRegistry::PHI || isJumpOp(in.op) || &in == p.testCmp) continue;
            if (!p.maskVecs.empty()) {
                VRegList us;
                InstrAccess::getAllUses(in, us);
                bool reads = p.movesMask(in);
                for (VReg u : us) reads = reads || skipped.count(u);
                if (reads) {
                    p.skip.insert(&in);
                    if (const VReg d = InstrAccess::getDef(in); d != NO_REG) skipped.insert(d);
                    // W0 clones a joined mask's whole path, a load off the mask included: that one
                    // goes on to the address checks, which refuse it.
                    if (!p.joined() || !accessesMemory(in.op)) continue;
                }
            }
            if (!accessesMemory(in.op)) continue;
            if (writesMemory(in.op)) return "the scan path stores";
            const Scev* addr = sev.getAccessAddr(in);
            int64_t stride = 0;
            const Scev* start = nullptr;
            if (!addr || !sev.affineInLoop(addr, L, stride, start))
                return "a load whose address is not affine in the scan";
            if (stride < 0) return "a load that walks backwards";
            if (stride == 0) continue;   // the same bytes every window: window w reads them
            const MemOperand mo = memOperand(in);
            const RegAddr* ra = std::get_if<RegAddr>(&mo);
            if (!ra || ra->base == NO_REG || ra->seg != 0) return "a load not addressed off a register";
            const int64_t span = stride * (U - 1) + in.operandBytes();
            if (span > kPage) return "a load whose U windows span more than a page";
            p.loads.push_back(WideLoad{ bi, k, span });
        }
    }
    // W leaves through a copy of the latch for its last window (WXL), which computes the
    // latch's values again but none of the path's.
    VRegSet pathDefs;
    for (CFGBlock* b : p.path)
        for (const Instruction& in : b->irBlock->instructions)
            if (const VReg d = InstrAccess::getDef(in); x64::isVirtualReg(d) && d != p.iv && b != Lt)
                pathDefs.insert(d);
    for (const Instruction& in : Lt->irBlock->instructions) {
        VRegList us;
        InstrAccess::getAllUses(in, us);
        for (VReg u : us)
            if (pathDefs.count(u)) return "the latch reads a value of the scan path";
    }

    p.header = H;
    p.preheader = P;
    p.test = T;
    p.latch = Lt;
    p.exit = X;
    p.cand = eb.notEqualTarget;
    p.L = L;

    static const bool candOn = kWideScanCandLoop.asBool();
    if (!candOn) {
        CFG_DEBUG_PRINT(kTag, "%s: loop %s: no candidate loop -- wide-scan-cand is off\n",
                        cfg.function->name.c_str(), blockId(H).c_str());
    } else if (const char* why = planCandLoop(cfg, p)) {
        p.carried.clear();
        CFG_DEBUG_PRINT(kTag, "%s: loop %s: no candidate loop -- %s\n", cfg.function->name.c_str(),
                        blockId(H).c_str(), why);
    }
    return nullptr;
}

namespace {

// One scalar op at full width.
Instruction full(Instruction in) {
    in.size = 8;
    return in;
}

Instruction vexOp(Op op, VReg rd, VReg rs1, VReg rs2, uint8_t bytes) {
    opshape::requireXmmRdRs1(op, "vexOp");
    Instruction i{op};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    i.size = bytes;
    return i;
}

Instruction moveMask(VReg rd, VReg vec, uint8_t bytes) {
    Instruction mm{Op::VPMOVMSKB_YMM_RR};
    mm.rd = rd;
    mm.rs1 = vec;
    mm.size = bytes;
    return mm;
}

// Balanced OR of `vals` (pairs first, for the parallelism gcc's reduction keeps).
VReg orTree(std::vector<VReg> vals, bool vector, uint8_t bytes, VRegMinter& minter, InstrVec& out) {
    while (vals.size() > 1) {
        std::vector<VReg> next;
        for (size_t k = 0; k + 1 < vals.size(); k += 2) {
            const VReg d = vector ? minter.mintVector(bytes) : minter.mint(8, false);
            out.push_back(vector ? vexOp(Op::VPOR_RR, d, vals[k], vals[k + 1], bytes)
                                 : full(Instr::or_rr(d, vals[k], vals[k + 1])));
            next.push_back(d);
        }
        if (vals.size() % 2) next.push_back(vals.back());
        vals.swap(next);
    }
    return vals[0];
}

} // namespace

// applyWideScan's state: the plan, the blocks it builds and the names they share.
struct WideScanBuild {
    CFG& cfg;
    AnalysisManager& am;
    const WideScanPlan& p;
    const int U;
    VRegMinter& minter;

    BasicBlock* hdr{};
    BasicBlock* pre{};
    bool vec{};
    int64_t S{};
    int64_t K{};
    std::vector<PhiFixup> fixups{};
    NewCfgBlock WG{}, WPH{}, WS{};
    std::vector<NewCfgBlock> WC{};   // one page check per load after the first
    NewCfgBlock WI{}, WIL{}, WSX{};
    std::vector<NewCfgBlock> WF{};
    NewCfgBlock WSE{}, WXL{}, LJ{};
    VReg w{}, x{}, xn{}, wnS{}, eNext{}, wlast{}, j{}, lim{};
    bool lFirst{};
    int plainW{};                   // the windows L runs before it hands off
    bool entryBound{};
    NewCfgBlock LC{};
    VReg eIv{};
    VReg limE{};
    std::vector<VReg> masks{}, atSerial{};
    VReg anyMask{};
    bool remask{};                  // W keeps no window's mask: W0 computes them again
    std::vector<PhiFixup> added{};
    std::vector<std::pair<BasicBlock*, VReg>> exits{};
    NewCfgBlock WKL{};
    VRegMap<VReg> fixed{};          // the path's values every window shares, and W's copies of them
    FlatSet<const Instruction*> fixedIns{};

    void setup();
    void buildFixed(BasicBlock* at);
    void testExit(BasicBlock* at, VReg m, BasicBlock* hit, BasicBlock* next);
    void cloneFor(VReg base, const std::vector<VReg>& want, bool whole, InstrVec& out,
                  VRegMap<VReg>& M);
    VReg windowAt(VReg base, int k, BasicBlock* at, VReg& ivk);
    VReg posOf(VReg base, int k, BasicBlock* at);
    VReg maskAt(VReg base, int k, BasicBlock* at);
    void buildStrips();
    void buildWideLoop();
    void buildCandidateLoop();
    void buildSerialAndBound();
    void buildEntry();
    void wire();
    void repairCarried();
};

void WideScanBuild::setup() {
    hdr = p.header->irBlock;
    pre = p.preheader->irBlock;
    vec = !p.maskVecs.empty();
    S = p.step;
    K = S * (U - 1) + p.latchOff - S;

    recordPhiFixups({ p.header, p.exit }, kTag, fixups);

    WG  = cfgMakeBlock(cfg, "wide.guard");
    WPH = cfgMakeBlock(cfg, "wide.preheader");
    WS  = cfgMakeBlock(cfg, "wide.strip");          // per strip: the page bound
    for (size_t k = 1; k < p.loads.size(); ++k) WC.push_back(cfgMakeBlock(cfg, "wide.page"));
    WI  = cfgMakeBlock(cfg, "wide.header");         // the wide loop
    WIL = cfgMakeBlock(cfg, "wide.latch");
    WSX = cfgMakeBlock(cfg, "wide.strip.end");
    // A strip that starts within a span of a page end: the same U windows one at a time,
    // each exiting on its own mask, so every load is one the windows before it let the
    // program reach -- L's own order.
    for (int k = 0; k < U; ++k) WF.push_back(cfgMakeBlock(cfg, "wide.serial"));
    WSE = cfgMakeBlock(cfg, "wide.serial.end");
    WXL = cfgMakeBlock(cfg, "wide.bound");          // L's latch, for W's last window
    LJ  = cfgMakeBlock(cfg, "wide.exit");

    w = minter.mintLike(p.iv);       // the strip's first window
    x = minter.mintLike(p.iv);       // the wide loop's
    xn = minter.mintLike(p.iv);
    wnS = minter.mintLike(p.iv);     // past a serial strip
    eNext = minter.mintLike(p.iv);   // the window after W's last
    wlast = minter.mintLike(p.iv);
    j = minter.mintLike(p.iv);
    lim = minter.mint(8, false);

    // L goes first and earns W. Every entry -- the first, and each return from L's candidate
    // path -- runs L, which hands its next window to W after plainW of them (LC, below).
    // Without the candidate loop, re-entering W straight after a candidate would re-test windows
    // the iteration that found it already passed, and where hits are dense that is the whole
    // cost (regex's `the` over prose: 0.75x of the plain scan). With it, a function that scans
    // to its next match is entered once a match, and one that finds it in the first windows
    // would pay for U of them, the bitmap and the walk. W, once reached, keeps its candidates.
    lFirst = !p.candLoop || kWideScanPlainWindows.asInt() > 0;
    plainW = plainWindowsFor(U, p.step);
    // How L hands off after plainW windows: a counter on its latch (wide.count), or its latch
    // comparing with a bound set once per entry and a hand-off block on its exit edge.
    static const bool entryBoundFlag = kWideScanEntryBound.asBool();
    entryBound = entryBoundFlag;
    if (lFirst) LC = cfgMakeBlock(cfg, entryBound ? "wide.handoff" : "wide.count");
    eIv = lFirst ? p.ivNext : p.ivEntry;   // where W starts
}

// `m` (a vector in vector mode) zero -> `next`, else `hit`.
void WideScanBuild::testExit(BasicBlock* at, VReg m, BasicBlock* hit, BasicBlock* next) {
    if (vec) {
        const VReg mm = minter.mint(8, false);
        at->instructions.push_back(moveMask(mm, m, p.vecBytes));
        m = mm;
    }
    at->instructions.push_back(full(Instr::cmp_ri(m, 0)));
    at->instructions.push_back(Instr::jne(hit));
    at->instructions.push_back(Instr::jmp(next));
}

// What the scan path computes without the window's position -- the needle's bytes and their
// splats, where the loop loads them itself -- is built once, into `at` ahead of W, and every
// window reads it: a copy a window is more values than LICM's pressure gate lets out of W.
// L's window at W's entry runs these same loads, and nothing on W's way stores.
void WideScanBuild::buildFixed(BasicBlock* at) {
    VRegSet varying{ p.iv };
    for (CFGBlock* b : p.path)
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP || isJumpOp(in.op)) continue;
            const VReg d = InstrAccess::getDef(in);
            bool varies = !x64::isVirtualReg(d) || p.skip.count(&in) || InstrAccess::hasSideEffects(in.op) ||
                          InstrAccess::flagUses(in, *cfg.function) != 0;
            VRegList us;
            InstrAccess::getAllUses(in, us);
            for (VReg u : us) varies = varies || varying.count(u);
            if (varies) {
                if (d != NO_REG) varying.insert(d);
                continue;
            }
            cfgMintDef(in, fixed, minter);
            at->instructions.push_back(cfgCloneRemap(in, fixed));
            fixedIns.insert(&in);
        }
}

// Clone the part of the scan path that computes `want` (all of it when `want` is
// empty) for the window at `base`, into `out`, every def renamed; `M` maps the
// originals to the clones. A backward slice, so a strip head computing only the
// loads' addresses does not compute the window. `whole`: every instruction but the
// test's compare -- the mask's movemask and copies included, for a candidate path that
// reads them.
void WideScanBuild::cloneFor(VReg base, const std::vector<VReg>& want, bool whole, InstrVec& out,
                             VRegMap<VReg>& M) {
    std::vector<const Instruction*> all;
    for (CFGBlock* b : p.path)
        for (const Instruction& in : b->irBlock->instructions)
            if (in.op != OpRegistry::PHI && !isJumpOp(in.op) && in.op != OpRegistry::NOP &&
                !fixedIns.count(&in) && (whole ? &in != p.testCmp : !p.skip.count(&in)))
                all.push_back(&in);
    FlatSet<const Instruction*> keep;
    if (want.empty()) {
        keep.insert(all.begin(), all.end());
    } else {
        VRegSet need(want.begin(), want.end());
        for (size_t k = all.size(); k-- > 0;) {
            if (!need.count(InstrAccess::getDef(*all[k]))) continue;
            keep.insert(all[k]);
            VRegList us;
            InstrAccess::getAllUses(*all[k], us);
            need.insert(us.begin(), us.end());
        }
    }
    M = fixed;
    M[p.iv] = base;
    for (const Instruction* in : all) {
        if (!keep.count(in)) continue;
        cfgMintDef(*in, M, minter);
        out.push_back(cfgCloneRemap(*in, M));
    }
}

// The position of window k of the iteration at `base`.
VReg WideScanBuild::posOf(VReg base, int k, BasicBlock* at) {
    if (k == 0) return base;
    const VReg pos = minter.mintLike(p.iv);
    at->instructions.push_back(full(Instr::add_ri(pos, base, S * k)));
    return pos;
}

// Window k of the iteration at `base`, cloned into `at`: its mask (vector or scalar; where
// the window is several vectors, their OR), and in `ivk` the window's position.
VReg WideScanBuild::windowAt(VReg base, int k, BasicBlock* at, VReg& ivk) {
    ivk = posOf(base, k, at);
    InstrVec wk;
    VRegMap<VReg> M;
    cloneFor(ivk, {}, false, wk, M);
    at->instructions.insert(at->instructions.end(), wk.begin(), wk.end());
    if (!vec) return cfgRemapReg(p.mask, M);
    std::vector<VReg> parts;
    for (VReg v : p.maskVecs) parts.push_back(cfgRemapReg(v, M));
    return orTree(parts, true, p.vecBytes, minter, at->instructions);
}

// Window k's mask as the scan path leaves it, in a general register.
VReg WideScanBuild::maskAt(VReg base, int k, BasicBlock* at) {
    InstrVec wk;
    VRegMap<VReg> M;
    cloneFor(posOf(base, k, at), { p.mask }, true, wk, M);
    at->instructions.insert(at->instructions.end(), wk.begin(), wk.end());
    return cfgRemapReg(p.mask, M);
}

void WideScanBuild::buildStrips() {
    // WG / WPH: enter only with room for two iterations, at a w all U windows clear. The
    // compare is SIGNED: it also turns away a bound of 2^63 or more, below which no w
    // (<= lim) plus SU can wrap.
    WG.ir->instructions.push_back(full(Instr::cmp_ri(p.bound, K + S * U)));
    WG.ir->instructions.push_back(Instr::jl(LJ.ir));
    WG.ir->instructions.push_back(Instr::jmp(WPH.ir));
    buildFixed(WPH.ir);
    WPH.ir->instructions.push_back(full(Instr::sub_ri(lim, p.bound, K)));
    WPH.ir->instructions.push_back(full(Instr::cmp_rr(eIv, lim)));
    WPH.ir->instructions.push_back(Instr::ja(LJ.ir));
    WPH.ir->instructions.push_back(Instr::jmp(WS.ir));

    // WS: a strip from w. Each load's address at w (its slice of the path, not the
    // window); a load within `span` of its page end sends the strip serial, else it
    // bounds the strip: the wide loop may run while x <= w + (4096 - span - off), where
    // the load's offset in its page, rising by SU per iteration, has not reached the
    // end. limE = min(lim, every such bound). wide_scan.h, LOADS.
    WS.ir->instructions.push_back(Instr::phi(w, {}));
    limE = lim;
    for (size_t k = 0; k < p.loads.size(); ++k) {
        const WideLoad& ld = p.loads[k];
        const Instruction& orig = p.path[ld.pathIdx]->irBlock->instructions[ld.instrIdx];
        const MemOperand mo = memOperand(orig);
        const RegAddr* ra = std::get_if<RegAddr>(&mo);
        if (!ra || ra->base == NO_REG || ra->seg != 0)
            throw std::logic_error(std::string("wide-scan: ") + cfg.function->name.c_str() +
                                   ": a planned load lost its register address at " + blockId(p.path[ld.pathIdx]));
        BasicBlock* at = (k == 0) ? WS.ir : WC[k - 1].ir;
        InstrVec slice;
        VRegMap<VReg> M;
        std::vector<VReg> want{ ra->base };
        if (ra->index != NO_REG) want.push_back(ra->index);
        cloneFor(w, want, false, slice, M);
        at->instructions.insert(at->instructions.end(), slice.begin(), slice.end());
        const VReg baseR = cfgRemapReg(ra->base, M);
        const VReg idxR = cfgRemapReg(ra->index, M);
        const VReg a = minter.mint(8, false), off = minter.mint(8, false);
        at->instructions.push_back(full(idxR != NO_REG
            ? Instr::lea_r_indexed(a, baseR, idxR, ra->scale ? ra->scale : 1, ra->disp)
            : Instr::lea_r(a, baseR, ra->disp)));
        at->instructions.push_back(full(Instr::and_ri(off, a, kPage - 1)));
        // bound = w + (4096 - span) - off, exact in modular arithmetic whenever the check
        // below passes; limE = min(limE, bound), unsigned. Ahead of the check, whose
        // compare must be the last flag write before its jump; on the rare failing path
        // it is computed for nothing.
        const VReg room = minter.mint(8, false), bnd = minter.mint(8, false), lo = minter.mint(8, false);
        at->instructions.push_back(full(Instr::sub_rr(room, w, off)));
        at->instructions.push_back(full(Instr::add_ri(bnd, room, kPage - ld.span)));
        at->instructions.push_back(full(Instr::cmp_rr(limE, bnd)));
        Instruction mn{Op::CMOVA_RR};   // lo = limE > bnd ? bnd : limE
        mn.rd = lo;
        mn.rs1 = limE;
        mn.rs2 = bnd;
        at->instructions.push_back(full(mn));
        limE = lo;
        at->instructions.push_back(full(Instr::cmp_ri(off, kPage - ld.span)));
        Instruction rare = Instr::ja(WF[0].ir);   // once per page per load
        rare.setFlag(FLAG_BRANCH_UNLIKELY);
        at->instructions.push_back(rare);
        at->instructions.push_back(Instr::jmp(k + 1 < p.loads.size() ? WC[k].ir : WI.ir));
    }
    if (p.loads.empty()) WS.ir->instructions.push_back(Instr::jmp(WI.ir));
}

void WideScanBuild::buildWideLoop() {
    // WI / WIL: the wide loop. U windows, the masks ORed, one test; the latch compares
    // the next x with the strip's bound only -- the bounds check and every page check
    // are in limE. One step, one latch: x is an affine recurrence the later passes reduce.
    // A window's position is read only inside WI (its addresses), so nothing W's exits
    // need keeps one live across the loop.
    WI.ir->instructions.push_back(Instr::phi(x, {}));
    atSerial.assign(U, NO_REG);
    // Vector masks go into one running OR, each window's register free for the next: eight held
    // for a tree, and for a hit to read, are more than the six vector registers a Win64 function
    // may use without saving, and the function around W, entered once a match, saves them on
    // every call. A hit computes them again (W0). Scalar masks keep the tree, whose
    // general registers are not the scarce ones.
    static const bool runningOr = kWideScanRunningOr.asBool();
    remask = vec && runningOr;
    for (int k = 0; k < U; ++k) {
        VReg ivk = NO_REG;
        const VReg m = windowAt(x, k, WI.ir, ivk);
        if (!remask) {
            masks.push_back(m);
        } else if (k == 0) {
            anyMask = m;
        } else {
            const VReg acc = minter.mintVector(p.vecBytes);
            WI.ir->instructions.push_back(vexOp(Op::VPOR_RR, acc, anyMask, m, p.vecBytes));
            anyMask = acc;
        }
    }
    if (!remask) anyMask = orTree(masks, vec, p.vecBytes, minter, WI.ir->instructions);

    exits = { { WG.ir, eIv }, { WPH.ir, eIv } };
    if (lFirst) exits.push_back({ pre, p.ivEntry });
    if (p.candLoop) {
        buildCandidateLoop();
    } else {
        // No candidate loop: L takes the iteration from its first window, and finds the one.
        testExit(WI.ir, anyMask, LJ.ir, WIL.ir);
        exits.push_back({ WI.ir, x });
    }
    WIL.ir->instructions.push_back(full(Instr::add_ri(xn, x, S * U)));
    WIL.ir->instructions.push_back(full(Instr::cmp_rr(xn, limE)));
    WIL.ir->instructions.push_back(Instr::jbe(WI.ir));
    WIL.ir->instructions.push_back(Instr::jmp(WSX.ir));
    // WSX: the strip is done; the next one starts at xn if every window of it is in
    // bounds (no wrap: see WG).
    WSX.ir->instructions.push_back(full(Instr::cmp_rr(xn, lim)));
    WSX.ir->instructions.push_back(Instr::jbe(WS.ir));
    WSX.ir->instructions.push_back(Instr::jmp(WXL.ir));
}

// THE CANDIDATE LOOP: a BITMAP of the windows with a candidate, walked lowest
// first, and one copy of the candidate path -- native's shape. W0 builds the bitmap
// from the U masks. WT is the walk's one header: an empty
// bitmap goes on to W's latch; else WP takes k = tzcnt, recomputes window k at
// x + k*S (the scan path cloned at that position, its mask and anything else the
// candidate path reads) and enters the copy. The copy's way back to the outer latch
// becomes WKL: the carried values re-defined under their own names (the SSA repair
// below threads them) and the bitmap's lowest bit cleared.
//
// NOT A DISPATCH CHAIN. A window index reached through a compare chain (cmp k, 0; je;
// cmp k, 1; je; ...) is predictable only while the predictor is trained: on memmem
// (`foo`, sherlock 1 MB) it swings 50-93 us a round once other work runs between the
// calls, where native's tzcnt walk holds 45. One header still: resuming straight at a
// window from the copy would make the cycle enterable at several blocks, irreducible.
void WideScanBuild::buildCandidateLoop() {
    NewCfgBlock W0 = cfgMakeBlock(cfg, "wide.cand.first");
    NewCfgBlock WT = cfgMakeBlock(cfg, "wide.cand.walk");
    NewCfgBlock WP = cfgMakeBlock(cfg, "wide.cand");
    WKL = cfgMakeBlock(cfg, "wide.cand.next");
    testExit(WI.ir, anyMask, W0.ir, WIL.ir);
    // A hit is rare, and both of its arms stay in the loop, so no heuristic can tell:
    // marked, or layout puts the candidate loop in line and the wide loop takes two
    // branches an iteration.
    WI.ir->instructions[WI.ir->instructions.size() - 2].setFlag(FLAG_BRANCH_UNLIKELY);

    // The windows' masks, kept for the walk: U eight-byte slots of a new local area, as
    // IRGen's allocStack would grow it. Window k's at [RBP - base + 8k]. A load from
    // here replaces recomputing the window (two loads of the subject, the compares,
    // the movemask) for each window the walk visits.
    cfg.function->stackSize = (cfg.function->stackSize + 8 * size_t(U) + 7) & ~size_t(7);
    const uint32_t maskBase = static_cast<uint32_t>(cfg.function->stackSize);
    auto maskSlot = [&](int k) {
        return makeFrameSlot(FrameSlotKind::Local, maskBase - 8u * static_cast<uint32_t>(k));
    };

    // W0: bit k = (mask_k != 0) = ((-mask_k | mask_k) >> 63), shifted to k and ORed;
    // and each mask stored to its slot.
    VReg bm0 = NO_REG;
    for (int k = 0; k < U; ++k) {
        VReg ivk = NO_REG;
        VReg mk = p.joined() ? maskAt(x, k, W0.ir) : remask ? windowAt(x, k, W0.ir, ivk) : masks[k];
        if (vec && !p.joined()) {
            const VReg mm = minter.mint(8, false);
            W0.ir->instructions.push_back(moveMask(mm, mk, p.vecBytes));
            mk = mm;
        }
        W0.ir->instructions.push_back(Instr::mov_mr_slot(maskSlot(k), mk, 8));
        const VReg ng = minter.mint(8, false), any = minter.mint(8, false), bit = minter.mint(8, false);
        W0.ir->instructions.push_back(full(Instr::neg_r(ng, mk)));
        W0.ir->instructions.push_back(full(Instr::or_rr(any, ng, mk)));
        W0.ir->instructions.push_back(full(Instr::shr_ri(bit, any, 63)));
        VReg at = bit;
        if (k) {
            at = minter.mint(8, false);
            W0.ir->instructions.push_back(full(Instr::shl_ri(at, bit, static_cast<uint8_t>(k))));
        }
        if (bm0 == NO_REG) { bm0 = at; continue; }
        const VReg acc = minter.mint(8, false);
        W0.ir->instructions.push_back(full(Instr::or_rr(acc, bm0, at)));
        bm0 = acc;
    }
    W0.ir->instructions.push_back(Instr::jmp(WT.ir));

    // WT: the walk's header; an empty bitmap is W's next iteration.
    const VReg bm = minter.mint(8, false), bmNext = minter.mint(8, false), bmLow = minter.mint(8, false);
    WT.ir->instructions.push_back(Instr::phi(bm, {}));
    WT.ir->instructions.push_back(full(Instr::cmp_ri(bm, 0)));
    WT.ir->instructions.push_back(Instr::je(WIL.ir));
    WT.ir->instructions.push_back(Instr::jmp(WP.ir));
    addPhiFixup(added, WT.ir, 0, "wide-cand-walk", { { W0.ir, bm0 }, { WKL.ir, bmNext } });

    // WP: window k = tzcnt(bm), recomputed at its position.
    const VReg kWin = minter.mint(8, false), kS = minter.mint(8, false), pos = minter.mintLike(p.iv);
    {
        Instruction tz{Op::TZCNT_RR};
        tz.rd = kWin;
        tz.rs1 = bm;
        WP.ir->instructions.push_back(full(tz));
    }
    if (S > 0 && (S & (S - 1)) == 0) {
        uint8_t sh = 0;
        while ((int64_t(1) << sh) < S) ++sh;
        WP.ir->instructions.push_back(full(Instr::shl_ri(kS, kWin, sh)));
    } else {
        WP.ir->instructions.push_back(full(Instr::imul_ri(kS, kWin, S)));
    }
    WP.ir->instructions.push_back(full(Instr::add_rr(pos, x, kS)));
    // Window k's mask, from its slot; then the movemask's copies (vector mode) built
    // from it, as the scan path builds them. Only what else the candidate path reads
    // of the scan path is recomputed at `pos`.
    const VReg slots = minter.mint(8, false), slotOff = minter.mint(8, false);
    const VReg slotAt = minter.mint(8, false), mLoaded = minter.mint(8, false);
    WP.ir->instructions.push_back(Instr::lea_r_slot(slots, maskSlot(0)));
    WP.ir->instructions.push_back(full(Instr::shl_ri(slotOff, kWin, 3)));
    WP.ir->instructions.push_back(full(Instr::add_rr(slotAt, slots, slotOff)));
    WP.ir->instructions.push_back(Instr::load_rm(mLoaded, slotAt, 0, 8, false));
    VRegMap<VReg> chain = fixed;
    if (vec && !p.joined()) {
        for (CFGBlock* b : p.path)
            for (const Instruction& in : b->irBlock->instructions) {
                if (!p.skip.count(&in) || &in == p.testCmp) continue;
                if (p.movesMask(in)) {
                    chain[in.rd] = mLoaded;
                    continue;
                }
                const VReg d = InstrAccess::getDef(in);
                if (x64::isVirtualReg(d)) chain[d] = minter.mintLike(d);
                WP.ir->instructions.push_back(cfgCloneRemap(in, chain));
            }
    } else {
        chain[p.mask] = mLoaded;
    }
    std::vector<VReg> others;
    for (VReg u : p.candReads)
        if (u != p.iv && !chain.count(u)) others.push_back(u);
    VRegMap<VReg> slice;
    if (!others.empty()) {
        InstrVec sl;
        cloneFor(pos, others, p.joined(), sl, slice);   // a joined mask's halves among them
        WP.ir->instructions.insert(WP.ir->instructions.end(), sl.begin(), sl.end());
    }
    VRegMap<VReg> MC;
    for (VReg u : p.candReads)
        MC[u] = (u == p.iv) ? pos : chain.count(u) ? chain.at(u) : cfgRemapReg(u, slice);

    // The candidate path and the outer latch, copied.
    std::vector<CFGBlock*> cset = p.candBlocks;
    cset.push_back(p.outerLatch);
    FlatMap<BasicBlock*, BasicBlock*> CB;
    for (CFGBlock* b : cset) {
        const std::string label = std::string("wide.c.") + b->irBlock->label.c_str();
        CB[b->irBlock] = cfgMakeBlock(cfg, label.c_str()).ir;
    }
    for (CFGBlock* b : cset)
        for (const Instruction& in : b->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (x64::isVirtualReg(d)) MC[d] = minter.mintLike(d);
        }
    for (CFGBlock* b : cset) {
        BasicBlock* nb = CB.at(b->irBlock);
        const bool isLatch = b == p.outerLatch;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                std::vector<std::pair<BasicBlock*, VReg>> edges;
                for (size_t k = 0; k < in.callArgs.size() && k < b->predecessors.size(); ++k) {
                    BasicBlock* q = b->predecessors[k]->irBlock;
                    if (CB.count(q)) edges.push_back({ CB.at(q), cfgRemapReg(in.callArgs[k], MC) });
                    else if (b == p.cand) edges.push_back({ WP.ir, cfgRemapReg(in.callArgs[k], MC) });
                }
                addPhiFixup(added, nb, static_cast<int>(nb->instructions.size()), "wide-cand-phi", edges);
                nb->instructions.push_back(Instr::phi(MC.at(in.rd), {}));
                continue;
            }
            if (isLatch && isJumpOp(in.op)) continue;   // the latch's branches become WKL's
            Instruction c = cfgCloneRemap(in, MC);
            if (c.targetBlock()) {
                auto t = CB.find(c.targetBlock());
                if (t == CB.end())
                    throw std::logic_error(std::string("wide-scan: ") + cfg.function->name.c_str() +
                                           ": the candidate path jumps out of its own blocks at " + blockId(b));
                c.setTargetBlock(t->second);
            }
            nb->instructions.push_back(c);
        }
        if (isLatch) nb->instructions.push_back(Instr::jmp(WKL.ir));
    }
    WP.ir->instructions.push_back(Instr::jmp(CB.at(p.cand->irBlock)));

    // WKL: each carried value as the outer latch would have handed it back, and the
    // window just handled cleared from the bitmap; back to the walk's header.
    for (const WideScanPlan::Carried& c : p.carried) {
        const VReg v = cfgRemapReg(c.back, MC);
        if (v == c.rd) continue;
        Instruction mv = Instr::mov_rr(c.rd, v);
        mv.size = c.bytes;
        WKL.ir->instructions.push_back(mv);
    }
    WKL.ir->instructions.push_back(full(Instr::sub_ri(bmLow, bm, 1)));
    WKL.ir->instructions.push_back(full(Instr::and_rr(bmNext, bm, bmLow)));
    WKL.ir->instructions.push_back(Instr::jmp(WT.ir));
}

void WideScanBuild::buildSerialAndBound() {
    // WF / WSE: the serial strip, then on by U windows like the wide one.
    for (int k = 0; k < U; ++k)
        testExit(WF[k].ir, windowAt(w, k, WF[k].ir, atSerial[k]), LJ.ir, k + 1 < U ? WF[k + 1].ir : WSE.ir);
    WSE.ir->instructions.push_back(full(Instr::add_ri(wnS, w, S * U)));
    WSE.ir->instructions.push_back(full(Instr::cmp_rr(wnS, lim)));
    WSE.ir->instructions.push_back(Instr::jbe(WS.ir));
    WSE.ir->instructions.push_back(Instr::jmp(WXL.ir));

    // WXL: W stops with every window before eNext done -- tested, and with the candidate
    // loop, its candidates handled -- so L must not see the last of them again. This is
    // L's own latch for that last window: on to L at the next one if it is in bounds,
    // else out through L's exit with the values L's latch would give it.
    WXL.ir->instructions.push_back(Instr::phi(eNext, {}));
    WXL.ir->instructions.push_back(full(Instr::sub_ri(wlast, eNext, S)));
    VRegMap<VReg> ML;
    ML[p.iv] = wlast;
    for (const Instruction& in : p.latch->irBlock->instructions) {
        const VReg d = InstrAccess::getDef(in);
        if (x64::isVirtualReg(d)) ML[d] = minter.mintLike(d);
    }
    for (const Instruction& in : p.latch->irBlock->instructions) {
        Instruction c = cfgCloneRemap(in, ML);
        if (c.targetBlock() == hdr) c.setTargetBlock(LJ.ir);
        WXL.ir->instructions.push_back(c);
    }
    exits.push_back({ WXL.ir, cfgRemapReg(p.ivNext, ML) });
    for (PhiFixup& f : fixups) {
        if (f.block != p.exit->irBlock) continue;
        VReg fromLatch = NO_REG;
        for (const auto& e : f.edges)
            if (e.first == p.latch->irBlock) fromLatch = e.second;
        f.edges.push_back({ WXL.ir, cfgRemapReg(fromLatch, ML) });
    }
}

void WideScanBuild::buildEntry() {
    // LJ: the scan loop's new entry.
    LJ.ir->instructions.push_back(Instr::phi(j, {}));
    if (lFirst && entryBound) {
        // L runs window j, and after window iv continues while iv + c <= Bd. Comparing
        // with Bd' = min(Bd, j + S(N-2) + c) instead, N = plainW, it runs exactly windows j ..
        // j + (N-1)S before leaving -- native's latch, one compare a window. LC, on the
        // exit edge, compares with Bd once: still in bounds is the hand-off to W from L's
        // next window, else L's real exit. LJ dominates the latch, so Bd' needs no phi.
        auto& lins = p.latch->irBlock->instructions;
        if (lins.size() < 3 || lins[lins.size() - 3].op != Op::CMP_RR ||
            lins[lins.size() - 3].rs2 != p.bound)
            throw std::logic_error(std::string("wide-scan: ") + cfg.function->name.c_str() +
                                   ": the scan latch no longer compares with its bound at " + blockId(p.latch));
        const VReg reach = minter.mint(8, false), bdE = minter.mint(8, false);
        LJ.ir->instructions.push_back(full(Instr::add_ri(reach, j, S * (plainW - 2) + p.latchOff)));
        LJ.ir->instructions.push_back(full(Instr::cmp_rr(p.bound, reach)));
        Instruction mn{Op::CMOVA_RR};   // bdE = Bd > reach ? reach : Bd
        mn.rd = bdE;
        mn.rs1 = p.bound;
        mn.rs2 = reach;
        LJ.ir->instructions.push_back(full(mn));
        Instruction& lcmp = lins[lins.size() - 3];
        const VReg lhs = lcmp.rs1;
        lcmp.rs2 = bdE;
        BasicBlock* realExit = nullptr;
        for (size_t k = lins.size() - 2; k < lins.size(); ++k)
            if (lins[k].targetBlock() && lins[k].targetBlock() != hdr) {
                realExit = lins[k].targetBlock();
                lins[k].setTargetBlock(LC.ir);
            }
        if (realExit != p.exit->irBlock)
            throw std::logic_error(std::string("wide-scan: ") + cfg.function->name.c_str() +
                                   ": the scan latch's exit is not the loop exit at " + blockId(p.latch));
        LC.ir->instructions.push_back(full(Instr::cmp_rr(lhs, p.bound)));
        LC.ir->instructions.push_back(Instr::ja(realExit));
        LC.ir->instructions.push_back(Instr::jmp(WG.ir));
        for (PhiFixup& f : fixups) {
            if (f.block != realExit) continue;
            for (auto& e : f.edges)
                if (e.first == p.latch->irBlock) e.first = LC.ir;
        }
    }
    // LC: L's latch, where its continue edge went -- one more window cleared since L was
    // entered; after plainW of them, W from L's next window (eIv is L's stepped IV).
    const VReg cnt = minter.mint(8, false), cntNext = minter.mint(8, false), cntZero = minter.mint(8, false);
    if (lFirst && !entryBound) {
        LJ.ir->instructions.push_back(full(Instr::mov_ri(cntZero, 0)));
        bool retargeted = false;
        for (Instruction& in : p.latch->irBlock->instructions)
            if (in.targetBlock() == hdr) { in.setTargetBlock(LC.ir); retargeted = true; }
        if (!retargeted)
            throw std::logic_error(std::string("wide-scan: ") + cfg.function->name.c_str() +
                                   ": the scan latch has no edge to its header at " + blockId(p.latch));
        LC.ir->instructions.push_back(full(Instr::add_ri(cntNext, cnt, 1)));
        LC.ir->instructions.push_back(full(Instr::cmp_ri(cntNext, plainW)));
        LC.ir->instructions.push_back(Instr::jb(hdr));
        LC.ir->instructions.push_back(Instr::jmp(WG.ir));
        hdr->instructions.insert(hdr->instructions.begin(), Instr::phi(cnt, {}));
        addPhiFixup(added, hdr, 0, "wide-count", { { LJ.ir, cntZero }, { LC.ir, cntNext } });
        // The fixups recorded the header's phis at their old positions, by the latch.
        for (PhiFixup& f : fixups) {
            if (f.block != hdr) continue;
            ++f.idx;
            for (auto& e : f.edges)
                if (e.first == p.latch->irBlock) e.first = LC.ir;
        }
    }
    LJ.ir->instructions.push_back(Instr::jmp(hdr));
}

// The new blocks' phis and the preheader retargeted, then the edges rebuilt and every
// fixup applied.
void WideScanBuild::wire() {
    addPhiFixup(added, WS.ir, 0, "wide-strip", { { WPH.ir, eIv }, { WSX.ir, xn }, { WSE.ir, wnS } });
    addPhiFixup(added, WI.ir, 0, "wide-header",
                { { p.loads.empty() ? WS.ir : WC.empty() ? WS.ir : WC.back().ir, w }, { WIL.ir, xn } });
    addPhiFixup(added, WXL.ir, 0, "wide-bound", { { WSX.ir, xn }, { WSE.ir, wnS } });
    for (int k = 0; k < U; ++k) exits.push_back({ WF[k].ir, atSerial[k] });
    addPhiFixup(added, LJ.ir, 0, "wide-exit", exits);
    bool rewired = false;
    for (PhiFixup& f : fixups) {
        if (f.block != hdr) continue;
        for (auto& e : f.edges)
            if (e.first == pre) { e.first = LJ.ir; e.second = j; rewired = true; }
    }
    if (!rewired)
        throw std::logic_error(std::string("wide-scan: ") + cfg.function->name.c_str() +
                               ": the IV phi has no preheader edge at " + blockId(p.header));
    for (Instruction& in : pre->instructions)
        if (in.targetBlock() == hdr) in.setTargetBlock(lFirst ? LJ.ir : WG.ir);

    cfg.rebuildEdges();
    applyPhiFixups(fixups);
    applyPhiFixups(added);
}

// THE CARRIED VALUES. Each outer-header phi now has a second def, in WKL; placing phis
// at the iterated dominance frontier of the two and renaming by dominance (the shared
// SSA updater, as a block copy repairs its values) threads it through the candidate
// loop, the wide loop, the strips and L's entry, wherever it is live.
void WideScanBuild::repairCarried() {
    if (p.candLoop && !p.carried.empty()) {
        am.invalidate(ChangeKind::Cfg);
        am.getResult<ReachabilityAnalysis>(cfg);
        am.getResult<DominanceAnalysis>(cfg);
        std::vector<std::pair<VReg, BitVector>> rows;
        VRegSet carriedSet;
        for (const WideScanPlan::Carried& c : p.carried) {
            BitVector bv(cfg.blocks.size());
            bv.set(p.preheader->id);
            bv.set(WKL.cfgb->id);
            rows.emplace_back(c.rd, std::move(bv));
            carriedSet.insert(c.rd);
        }
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        // Only where the outer header dominates: both defs are there, so every merge they
        // need is. Past it -- L's exit, also reached by a path that skips the loop -- a
        // placed phi would read the value undefined along that path (it takes it as an
        // argument of its existing phi instead).
        const CFGBlock* outerH = p.preheader;
        const PhiPlacement pp = placePhisAtIDFSparse(cfg, rows, [outerH](VReg, const CFGBlock* b) {
            return DominanceAnalysis::dominates(outerH, b);
        });
        renameDominatorTree(cfg, pp, minter, [&](VReg v) { return carriedSet.count(v) != 0; }, {}, {});
        std::vector<CFGBlock*> placed;
        for (const auto& kv : pp.origVars) placed.push_back(kv.first);
        MentionIndex mentions(cfg);
        collapseTrivialPhis(cfg, placed, mentions);
    }
}

void applyWideScan(CFG& cfg, AnalysisManager& am, const WideScanPlan& p, int U, VRegMinter& minter) {
    WideScanBuild b{cfg, am, p, U, minter};
    b.setup();
    b.buildStrips();
    b.buildWideLoop();
    b.buildSerialAndBound();
    b.buildEntry();
    b.wire();
    b.repairCarried();
}

size_t widenScanLoops(CFG& cfg, AnalysisManager& am) {
    static const bool on = kWideScan.asBool();
    static const int U = static_cast<int>(kWideScanWindows.asInt());
    if (!cfg.function) return 0;
    // Recognition also runs with the flag off under PHORM_CFG_DEBUG, as the split's does.
    if (!on && !cfgDebugActive()) return 0;
    if (U < 2 || U > 16)
        throw std::invalid_argument("wide-scan-windows must be 2..16, got " + std::to_string(U));
    if (kWideScanPlainWindows.asInt() < 0 || kWideScanPlainWindows.asInt() > 256)
        throw std::invalid_argument("wide-scan-plain-windows must be 0..256");
    if (kWideScanPlainHalves.asInt() < 1 || kWideScanPlainHalves.asInt() > 256)
        throw std::invalid_argument("wide-scan-plain-halves must be 1..256");
    const char* fname = cfg.function->name.c_str();
    am.getResult<LoopAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    auto sev = am.getResult<ScalarEvolutionAnalysis>(cfg);
    if (!sev) return 0;
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    std::vector<WideScanPlan> plans;
    for (auto& Lp : cfg.loops) {
        WideScanPlan p;
        if (const char* why = planWideScan(cfg, Lp.get(), *sev, defIns, U, p)) {
            CFG_DEBUG_PRINT(kTag, "%s: loop %s declined -- %s\n", fname, blockId(Lp->header).c_str(), why);
            continue;
        }
        CFG_DEBUG_PRINT(kTag, "%s: loop %s: scan %s..%s, step %lld, continue while iv + %lld <= v%d, "
                        "%s mask, %zu page check(s), %s%s\n",
                        fname, blockId(p.header).c_str(), blockId(p.header).c_str(), blockId(p.test).c_str(),
                        (long long)p.step, (long long)p.latchOff, (int)p.bound.num(),
                        p.joined() ? "joined vector" : !p.maskVecs.empty() ? "vector" : "scalar", p.loads.size(),
                        p.candLoop ? ("candidate loop over " + std::to_string(p.candBlocks.size()) +
                                      " block(s), " + std::to_string(p.carried.size()) + " carried value(s)").c_str()
                                   : "no candidate loop",
                        on ? "" : " -- flag off, not applied");
        plans.push_back(std::move(p));
    }
    if (!on || plans.empty()) return 0;
    // Each plan edits its own loop's entry, latch exit and candidate path, and adds blocks;
    // scan loops are innermost and their outer loops disjoint, so no two plans share a block.
    VRegMinter minter(cfg);
    for (const WideScanPlan& p : plans) {
        applyWideScan(cfg, am, p, U, minter);
        CFG_DEBUG_PRINT(kTag, "%s: loop %s widened: %d windows per iteration%s\n",
                        fname, blockId(p.header).c_str(), U, p.candLoop ? ", candidates inside" : "");
    }
    am.invalidate(ChangeKind::Cfg);
    return plans.size();
}
