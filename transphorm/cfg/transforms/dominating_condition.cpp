#include <transphorm/cfg/transforms/dominating_condition.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/affine_iv.h>   // evalConstJcc
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cc_lowering.h>   // NarrowParam

#include <stdexcept>
#include <string>
#include <unordered_map>

// ============================================================================
// Dominating conditions -- see dominating_condition.h for the contract.
// ============================================================================

void findGuardTail(const BasicBlock* blk, const Instruction*& jcc, const Instruction*& cmp) {
    jcc = nullptr;
    cmp = nullptr;
    const auto& ins = blk->instructions;
    for (size_t k = ins.size(); k-- > 0; ) {
        const Op o = ins[k].op;
        if (o == OpRegistry::NOP || o == Op::X86_JMP) continue;
        if (!jcc) {
            // `isCondJumpOp`, not a hand-rolled Jcc list: it already covers the fused
            // CMP_*_J* forms as well, and op_registry is where that question is answered.
            if (!isCondJumpOp(o)) break;
            jcc = &ins[k];
            continue;
        }
        cmp = &ins[k];
        break;
    }
}

// Are two origins one value: the same name, or two materializations of one constant?
static bool sameOriginValue(VReg ox, VReg oy, const DefInstrMap& defIns) {
    if (ox == oy) return true;
    if (ox == NO_REG || oy == NO_REG) return false;
    const Instruction* dx = defInstrOf(defIns, ox);
    const Instruction* dy = defInstrOf(defIns, oy);
    return dx && dy && dx->op == Op::MOV_RI && dy->op == Op::MOV_RI &&
           dx->imm == dy->imm && dx->size == dy->size;
}

bool sameSsaValue(const Function& fn, VReg x, VReg y, const DefInstrMap& defIns) {
    return sameOriginValue(ssaCopyOrigin(fn, x, defIns), ssaCopyOrigin(fn, y, defIns), defIns);
}

// A compare operand's origin: `v` through value copies, and through narrow register copies at
// least as wide as the compare (`readBytes`), which hand on every byte it reads. Two fields
// forwarded out of one stored register (a tag read twice) arrive as two such copies of it.
static VReg compareOperandOrigin(const Function& fn, VReg v, uint8_t readBytes, const DefInstrMap& defIns) {
    VReg o = ssaCopyOrigin(fn, v, defIns);
    if (readBytes == 0 || readBytes >= 8) return o;
    for (int hop = 0; hop < 8 && o != NO_REG; ++hop) {
        const Instruction* d = defInstrOf(defIns, o);
        if (!d || d->op != Op::MOV_RR || d->isRdFP() || d->isRsFP() || d->size < readBytes ||
            InstrAccess::virtualCopySource(*d) == NO_REG)
            return o;
        o = ssaCopyOrigin(fn, d->rs1, defIns);
    }
    return o;
}

// sameSsaValue's three cases, as data: one origin, two materializations of one constant, or
// no register on either side.
SsaValueKey ssaValueKey(const Function& fn, VReg v, const DefInstrMap& defIns) {
    SsaValueKey k;
    const VReg o = ssaCopyOrigin(fn, v, defIns);
    if (o == NO_REG) return k;
    const Instruction* d = defInstrOf(defIns, o);
    if (d && d->op == Op::MOV_RI) {
        k.kind = 2;
        k.size = d->size;
        k.payload = static_cast<uint64_t>(d->imm);
    } else {
        k.kind = 1;
        k.payload = static_cast<uint64_t>(o.num());
    }
    return k;
}

size_t SsaValueKeyHash::operator()(const SsaValueKey& k) const {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](uint64_t x) { h ^= x + 0x9e3779b97f4a7c15ULL; h *= 1099511628211ULL; };
    mix(k.kind); mix(k.size); mix(k.payload);
    return static_cast<size_t>(h);
}

bool sameCondition(const Function& fn, const Instruction& a, const Instruction& b,
                   const DefInstrMap& defIns) {
    if (a.op != b.op || a.imm != b.imm || a.size != b.size) return false;
    auto same = [&](VReg x, VReg y) {
        return sameOriginValue(compareOperandOrigin(fn, x, a.size, defIns),
                               compareOperandOrigin(fn, y, b.size, defIns), defIns);
    };
    return same(a.rs1, b.rs1) && same(a.rs2, b.rs2);
}

// Does the edge D->s dominate `at`?
static bool edgeDominates(const CFGBlock* D, const CFGBlock* s, const CFGBlock* at) {
    if (!DominanceAnalysis::dominates(s, at)) return false;
    for (const CFGBlock* p : s->predecessors)
        if (p != D && !DominanceAnalysis::dominates(s, p)) return false;
    return true;
}

// Can a branch on `cmp` with `jccOp` be decided by a dominating guard at all?
static bool decidable(const Instruction& cmp, Op jccOp) {
    return InstrAccess::isCompareOnly(cmp.op) && !accessesMemory(cmp.op) &&
           !isFusedJcc(jccOp);
}

// A compare of one value with itself decides its own branch, with no guard above it:
// `x - x` is 0 whatever x is, so every condition reads as it does for equal constants.
// Inlining leaves these (regex's `_find_all` compared a position with itself after its
// two arguments became one value), and one survived to the emitted code as `cmp r9, r9`.
// An integer CMP_RR only: a float compare of x with itself is unordered when x is NaN.
static bool selfCompareDecides(const Function& fn, const Instruction& cmp, Op jccOp,
                               const DefInstrMap& defIns, bool& taken) {
    if (cmp.op != Op::CMP_RR || cmp.rs1 == NO_REG || isFusedJcc(jccOp)) return false;
    if (!sameSsaValue(fn, cmp.rs1, cmp.rs2, defIns)) return false;
    return evalConstJcc(jccOp, 0, 0, taken);
}

// D's own guard, when D has one a block it dominates could be decided by.
static bool dominatorGuard(const CFGBlock* D, const Instruction*& djcc, const Instruction*& dcmp) {
    djcc = nullptr;
    dcmp = nullptr;
    if (!D->irBlock || D->successors.size() != 2) return false;
    const CFGBlock* s0 = D->successors[0];
    const CFGBlock* s1 = D->successors[1];
    if (!s0 || !s1 || s0 == s1) return false;
    findGuardTail(D->irBlock, djcc, dcmp);
    return djcc && dcmp && !isFusedJcc(djcc->op);
}

// Does one of D's two edges dominate `at`? Then `guardTaken` says whether it is the edge
// D's guard `djcc` takes.
static bool dominatingGuardEdge(const CFGBlock* D, const Instruction& djcc, const CFGBlock* at,
                                bool& guardTaken) {
    for (const CFGBlock* s : { D->successors[0], D->successors[1] }) {
        if (!edgeDominates(D, s, at)) continue;
        guardTaken = s->irBlock == djcc.targetBlock();
        return true;
    }
    return false;
}

// Every value a guard could bound, filed under its key: what edgeBoundsSigned can accept, and
// more (filing a guard too often costs a rejected try; filing it too rarely changes an
// answer). A compare's operands, and the source of either one's sign extension (standsFor),
// and for a sign-bit test the AND's operands and their copies and widenings, as far as the
// test walks them.
SignedGuardIndex buildSignedGuardIndex(const Function& fn, const CFG& cfg, const DefInstrMap& defIns,
                                       const std::vector<NarrowParam>& narrowParams) {
    SignedGuardIndex idx;
    for (const NarrowParam& p : narrowParams) {
        const int bits = 8 * p.width;
        idx.paramRange[p.v] = p.isSigned
            ? std::pair<int64_t, int64_t>{ -(int64_t(1) << (bits - 1)), (int64_t(1) << (bits - 1)) - 1 }
            : std::pair<int64_t, int64_t>{ 0, (int64_t(1) << bits) - 1 };
    }
    auto file = [&](VReg v, const CFGBlock* D) {
        std::vector<const CFGBlock*>& blocks = idx.byValue[ssaValueKey(fn, v, defIns)];
        if (blocks.empty() || blocks.back() != D) blocks.push_back(D);
    };
    for (const auto& bp : cfg.blocks) {
        const CFGBlock* D = bp.get();
        const Instruction* jcc;
        const Instruction* cmp;
        if (!dominatorGuard(D, jcc, cmp)) continue;
        for (VReg y : { cmp->rs1, cmp->rs2 }) {
            if (y == NO_REG) continue;
            file(y, D);
            const Instruction* d = defInstrOf(defIns, ssaCopyOrigin(fn, y, defIns));
            if (d && d->op == Op::MOVX_RR) file(d->rs1, D);
        }
        const Instruction* t = defInstrOf(defIns, ssaCopyOrigin(fn, cmp->rs1, defIns));
        if (!t || (t->op != Op::AND_RI && t->op != Op::AND_RR)) continue;
        for (VReg a : { t->rs1, t->op == Op::AND_RR ? t->rs2 : NO_REG }) {
            for (int k = 0; k <= 4 && a != NO_REG; ++k) {
                file(a, D);
                const Instruction* ad = defInstrOf(defIns, a);
                if (!ad || (ad->op != Op::MOV_RR && ad->op != Op::MOVX_RR)) break;
                a = ad->rs1;
            }
        }
    }
    return idx;
}

// Does D's guard (`djcc` on `dcmp`) decide a branch on `cmp` with `jccOp` at `at`?
static bool guardDecides(const Function& fn, const CFGBlock* D, const Instruction& djcc,
                         const Instruction& dcmp, const CFGBlock* at, const Instruction& cmp,
                         Op jccOp, const DefInstrMap& defIns, bool& taken) {
    if (djcc.op != jccOp && djcc.op != invertJccOp(jccOp)) return false;
    if (!sameCondition(fn, dcmp, cmp, defIns)) return false;
    bool guardTaken = false;
    if (!dominatingGuardEdge(D, djcc, at, guardTaken)) return false;
    taken = djcc.op == jccOp ? guardTaken : !guardTaken;
    return true;
}

// `v` read at `size` bytes as a signed value.
static int64_t signedAt(int64_t v, uint8_t size) {
    if (size >= 8) return v;
    const int shift = 64 - 8 * size;
    return static_cast<int64_t>(static_cast<uint64_t>(v) << shift) >> shift;
}

static int64_t signedMaxAt(uint8_t size) {
    return size >= 8 ? INT64_MAX : (int64_t(1) << (8 * size - 1)) - 1;
}

static int64_t signedMinAt(uint8_t size) {
    return size >= 8 ? INT64_MIN : -(int64_t(1) << (8 * size - 1));
}

// a + k as a signed value at `size` bytes, false when it would wrap.
static bool addWithin(int64_t a, int64_t k, uint8_t size, int64_t& out) {
    if (k > 0 ? a > signedMaxAt(size) - k : a < signedMinAt(size) - k) return false;
    out = a + k;
    return true;
}

// A one-sided signed bound on a value at its width: x <= limit (`upper`), or x >= limit.
struct SignedBound { bool upper; int64_t limit; };

struct SignedRange { int64_t lo; int64_t hi; };

static const int kStructuralRangeDepth = 4;

// What r's definition alone says about its signed value at `size` bytes: a constant, an
// extension from fewer bytes, a narrow parameter (which arrives extended, guards.paramRange),
// or one of those plus or minus a constant that cannot wrap.
// The unroller's main-loop bound is `sext(hi) - (U-1)*step`, under SMAX(4) by the step.
static SignedRange structuralRange(const Function& fn, VReg r, uint8_t size, const DefInstrMap& defIns,
                                   const SignedGuardIndex& guards, int depth) {
    const SignedRange full{ signedMinAt(size), signedMaxAt(size) };
    if (r == NO_REG) return full;
    const VReg origin = ssaCopyOrigin(fn, r, defIns);
    const Instruction* d = defInstrOf(defIns, origin);
    if (!d) {
        const auto p = guards.paramRange.find(origin);
        if (p == guards.paramRange.end() || p->second.first < full.lo || p->second.second > full.hi) {
            CFG_DEBUG_PRINT("SignedBound", "    range of v%u at %d bytes: origin v%u has no definition and %s\n",
                            r.num(), (int)size, origin.num(),
                            p == guards.paramRange.end() ? "is no narrow parameter" : "its parameter range leaves the window");
            return full;
        }
        return { p->second.first, p->second.second };
    }
    if (d->isRdFP() || d->isRsFP()) return full;
    if (d->op == Op::MOV_RI) {
        const int64_t k = signedAt(d->imm, size);
        return { k, k };
    }
    // An extending load says of its result what an extending move does (an `int` read from a
    // struct: the bound of a loop whose count is a field).
    if (d->op == Op::MOVX_RR || d->op == Op::MOVX_RM) {
        const uint8_t w = d->extendSourceBytes();
        if (w >= size) return full;
        if (d->hasFlag(FLAG_SIGNED)) return { signedMinAt(w), signedMaxAt(w) };
        return { 0, static_cast<int64_t>((uint64_t(1) << (8 * w)) - 1) };
    }
    if ((d->op == Op::ADD_RI || d->op == Op::SUB_RI) && d->size == size && depth > 0) {
        int64_t k = signedAt(d->imm, size);
        if (d->op == Op::SUB_RI) {
            if (k == signedMinAt(size)) return full;
            k = -k;
        }
        const SignedRange s = structuralRange(fn, d->rs1, size, defIns, guards, depth - 1);
        SignedRange out;
        if (!addWithin(s.lo, k, size, out.lo) || !addWithin(s.hi, k, size, out.hi)) return full;
        return out;
    }
    // A move at least as wide as the read hands over those bytes whatever the two names'
    // classes: a narrow parameter's widen, downgraded to a copy, is one (ssaCopyOrigin stops
    // at it, the class changing, since the two are not one value at every width).
    if (d->size >= size && depth > 0)
        if (const VReg src = InstrAccess::virtualCopySource(*d); src != NO_REG)   // COPY / MOV_RR
            return structuralRange(fn, src, size, defIns, guards, depth - 1);
    CFG_DEBUG_PRINT("SignedBound", "    range of v%u at %d bytes: no rule for its definition %s (size %d)\n",
                    r.num(), (int)size, renderInstr(*d).c_str(), (int)d->size);
    return full;
}

static bool boundAt(const Function& fn, const CFGBlock* at, VReg x, uint8_t size, SignedBound b,
                    const DefInstrMap& defIns, const DefBlockMap& defBlk,
                    const SignedGuardIndex& guards, int phiDepth);

// The other side of a compare at S bytes, when its definition is WIDER: its S-byte reading
// is its value only while that value stays inside the S-byte window, and where structure
// alone leaves an end open (the unroller's 64-bit `sext(hi) - 7` under a 4-byte latch
// compare), the guards dominating `from` may close it -- there, `sext(lo) < bound`.
static SignedRange narrowReadRange(const Function& fn, const CFGBlock* from, VReg r, uint8_t S,
                                   const DefInstrMap& defIns, const DefBlockMap& defBlk,
                                   const SignedGuardIndex& guards, int depth) {
    const SignedRange full{ signedMinAt(S), signedMaxAt(S) };
    const Instruction* d = defInstrOf(defIns, ssaCopyOrigin(fn, r, defIns));
    if (!d || d->isRdFP() || (d->op != Op::ADD_RI && d->op != Op::SUB_RI) || d->size <= S || depth <= 0)
        return full;
    const SignedRange w = structuralRange(fn, r, d->size, defIns, guards, kStructuralRangeDepth);
    const bool loIn = w.lo >= full.lo ||
        boundAt(fn, from, r, d->size, SignedBound{false, full.lo}, defIns, defBlk, guards, depth - 1);
    const bool hiIn = w.hi <= full.hi ||
        boundAt(fn, from, r, d->size, SignedBound{true, full.hi}, defIns, defBlk, guards, depth - 1);
    if (const Instruction* src = defInstrOf(defIns, ssaCopyOrigin(fn, d->rs1, defIns)); true)
        CFG_DEBUG_PRINT("SignedBound", "   wide operand v%u = %s (of %s): by structure [%lld,%lld], inside the %d-byte "
                        "window low=%d high=%d\n", r.num(), renderInstr(*d).c_str(),
                        src ? renderInstr(*src).c_str() : "<no def>", (long long)w.lo, (long long)w.hi, (int)S,
                        (int)loIn, (int)hiIn);
    if (!loIn || !hiIn) return full;
    return { w.lo > full.lo ? w.lo : full.lo, w.hi < full.hi ? w.hi : full.hi };
}

// On the edge where `jcc` on `cmp` went `taken`, does x satisfy `b` at `size` bytes?
// `from` is the block that ends in `jcc`; `depth` bounds the guard queries on the other side.
// The compare may be WIDER than x's width. Its operand then stands for x when it is x
// sign-extended from `size` bytes (the unroller's entry guard compares `sext(lo)`), or is x
// itself with a structural range that keeps it inside the `size`-byte window (its latch
// compares the 64-bit IV), so that reading it at `size` bytes changes nothing.
static bool edgeBoundsSigned(const Function& fn, const CFGBlock* from, const Instruction& jcc,
                             const Instruction& cmp, bool taken, VReg x, uint8_t size,
                             SignedBound b, const DefInstrMap& defIns, const DefBlockMap& defBlk,
                             const SignedGuardIndex& guards, int depth) {
    auto reject = [&](const char* why) {
        CFG_DEBUG_PRINT("SignedBound", "  edge %s/%s taken=%d x=v%u size=%d %s %lld: REJECT %s\n",
                        renderInstr(cmp).c_str(), renderInstr(jcc).c_str(), (int)taken,
                        x.num(), (int)size, b.upper ? "<=" : ">=", (long long)b.limit, why);
        return false;
    };
    const uint8_t S = cmp.size;
    if (S < size) return reject("cmp narrower than x");
    if (!decidable(cmp, jcc.op)) return reject("undecidable");
    const Op holds = taken ? jcc.op : invertJccOp(jcc.op);
    // A SIGN-BIT TEST: on the edge where `(a & M) == 0`, with M holding bit 8*size-1 and `a`
    // carrying x's low `size` bytes, x is non-negative at `size` bytes -- a floor of 0.
    // regex's DFA step tests `(v & 0x80000000) != 0` for a cold transition and then widens
    // the row `int(v)` with a sign extension that, past the test, is a zero extension
    // (LLVM's CorrelatedValuePropagation makes the same rewrite).
    if (!b.upper && holds == Op::X86_JE &&
        ((cmp.op == Op::CMP_RI && cmp.imm == 0) || (cmp.op == Op::TEST_RR && cmp.rs1 == cmp.rs2))) {
        const Instruction* t = defInstrOf(defIns, ssaCopyOrigin(fn, cmp.rs1, defIns));
        int64_t mask = 0;
        VReg a = NO_REG;
        if (t && t->op == Op::AND_RI && !t->isRdFP()) {
            mask = t->imm;
            a = t->rs1;
        } else if (t && t->op == Op::AND_RR && !t->isRdFP()) {
            for (int k = 0; k < 2 && a == NO_REG; ++k) {
                const VReg m = k ? t->rs1 : t->rs2;
                const Instruction* md = defInstrOf(defIns, ssaCopyOrigin(fn, m, defIns));
                if (md && md->op == Op::MOV_RI) { mask = md->imm; a = k ? t->rs2 : t->rs1; }
            }
        }
        const int bit = 8 * size - 1;
        if (a == NO_REG || t->size < size || !((uint64_t(mask) >> bit) & 1))
            return reject("not a sign-bit mask test of x");
        // `a` is x, or copies or zero extensions of it that keep its low `size` bytes.
        for (int k = 0; k < 4 && !sameSsaValue(fn, a, x, defIns); ++k) {
            const Instruction* ad = defInstrOf(defIns, a);
            if (!ad || ad->isRdFP() || ad->isRsFP()) return reject("mask operand not x");
            const bool keeps = (ad->op == Op::MOV_RR && ad->size >= size) ||
                               (ad->op == Op::MOVX_RR && !ad->hasFlag(FLAG_SIGNED) &&
                                ad->extendSourceBytes() >= size);
            if (!keeps) return reject("mask operand not x");
            a = ad->rs1;
        }
        if (!sameSsaValue(fn, a, x, defIns)) return reject("mask operand not x");
        CFG_DEBUG_PRINT("SignedBound", "  edge %s taken=%d x=v%u size=%d: sign bit clear -> x >= 0\n",
                        renderInstr(cmp).c_str(), (int)taken, x.num(), (int)size);
        return b.limit <= 0;
    }
    if (cmp.op != Op::CMP_RR && cmp.op != Op::CMP_RI) return reject("not cmp");
    // Does the S-byte operand y stand for x? `exact`: its value IS x's at `size` bytes;
    // otherwise it is x itself, read wider, and needs the window check below.
    auto standsFor = [&](VReg y, bool& exact) {
        if (sameSsaValue(fn, y, x, defIns)) { exact = S == size; return true; }
        const Instruction* d = defInstrOf(defIns, ssaCopyOrigin(fn, y, defIns));
        if (d && d->op == Op::MOVX_RR && d->hasFlag(FLAG_SIGNED) && !d->isRdFP() &&
            !d->isRsFP() && d->extendSourceBytes() == size && sameSsaValue(fn, d->rs1, x, defIns)) {
            exact = true;
            return true;
        }
        return false;
    };
    // The relation with x on the left: `x rel other`, and what bounds the other side.
    Op rel = OpRegistry::NOP;
    bool exact = false;
    SignedRange R{ signedMinAt(S), signedMaxAt(S) };
    VReg other = NO_REG;
    if (standsFor(cmp.rs1, exact)) {
        rel = holds;
        if (cmp.op == Op::CMP_RI) R.lo = R.hi = signedAt(cmp.imm, S);
        else other = cmp.rs2;
    } else if (cmp.op == Op::CMP_RR && standsFor(cmp.rs2, exact)) {
        rel = swapJccOperands(holds);
        other = cmp.rs1;
    } else {
        return reject("x not an operand");
    }
    if (other != NO_REG) {
        R = structuralRange(fn, other, S, defIns, guards, kStructuralRangeDepth);
        if (R.lo == signedMinAt(S) && R.hi == signedMaxAt(S))
            R = narrowReadRange(fn, from, other, S, defIns, defBlk, guards, depth);
    }
    // The bound the edge puts on the operand, at S bytes.
    int64_t bound = 0;
    if (b.upper) {
        if (rel != Op::X86_JL && rel != Op::X86_JLE) return reject("relation bounds the other side");
        if (rel == Op::X86_JL && R.hi == signedMinAt(S)) return true;   // y < SMIN: never taken
        bound = rel == Op::X86_JL ? R.hi - 1 : R.hi;
    } else {
        if (rel != Op::X86_JG && rel != Op::X86_JGE) return reject("relation bounds the other side");
        if (rel == Op::X86_JG && R.lo == signedMaxAt(S)) return true;   // y > SMAX: never taken
        bound = rel == Op::X86_JG ? R.lo + 1 : R.lo;
    }
    CFG_DEBUG_PRINT("SignedBound", "  edge %s taken=%d x=v%u size=%d: other [%lld,%lld] -> x %s %lld (%s)\n",
                    renderInstr(cmp).c_str(), (int)taken, x.num(), (int)size,
                    (long long)R.lo, (long long)R.hi, b.upper ? "<=" : ">=", (long long)bound,
                    exact ? "exact" : "wide");
    if (!exact) {
        // x itself compared wider: the edge bounds one side, x's definition must bound the
        // other, and both must land inside the `size`-byte window.
        const SignedRange own = structuralRange(fn, x, S, defIns, guards, kStructuralRangeDepth);
        if (b.upper ? (own.lo < signedMinAt(size) || bound > signedMaxAt(size))
                    : (own.hi > signedMaxAt(size) || bound < signedMinAt(size)))
            return reject("wide operand may leave the narrow window");
    }
    return b.upper ? bound <= b.limit : bound >= b.limit;
}

// On the edge P->H, does x satisfy `b`? By P's own guard on that edge, else on every path
// into P.
static bool boundOnEdge(const Function& fn, const CFGBlock* P, const CFGBlock* H, VReg x,
                        uint8_t size, SignedBound b, const DefInstrMap& defIns,
                        const DefBlockMap& defBlk, const SignedGuardIndex& guards, int phiDepth) {
    const Instruction* jcc;
    const Instruction* cmp;
    if (dominatorGuard(P, jcc, cmp) &&
        edgeBoundsSigned(fn, P, *jcc, *cmp, H->irBlock == jcc->targetBlock(), x, size, b, defIns,
                         defBlk, guards, phiDepth))
        return true;
    return boundAt(fn, P, x, size, b, defIns, defBlk, guards, phiDepth);
}

static bool boundAt(const Function& fn, const CFGBlock* at, VReg x, uint8_t size, SignedBound b,
                    const DefInstrMap& defIns, const DefBlockMap& defBlk,
                    const SignedGuardIndex& guards, int phiDepth) {
    // By x's own definition (structuralRange): a constant needs no guard, and has none filed.
    // A loop that starts at a literal enters its unrolled body with one, so without this the
    // header phi's entry edge proved nothing and no copy's `i + k` past the latch's own
    // headroom was known not to wrap.
    if (const SignedRange own = structuralRange(fn, x, size, defIns, guards, kStructuralRangeDepth);
        b.upper ? own.hi <= b.limit : own.lo >= b.limit) {
        CFG_DEBUG_PRINT("SignedBound", " boundAt %s x=v%u size=%d: its definition gives [%lld,%lld], %s %lld\n",
                        blockId(at).c_str(), x.num(), (int)size, (long long)own.lo, (long long)own.hi,
                        b.upper ? "<=" : ">=", (long long)b.limit);
        return true;
    }
    // The guards filed under x's value that strictly dominate `at` (SignedGuardIndex): the
    // dominators the idom walk would have tried that can say anything about x.
    if (auto it = guards.byValue.find(ssaValueKey(fn, x, defIns)); it != guards.byValue.end()) {
        for (const CFGBlock* D : it->second) {
            if (D == at || !DominanceAnalysis::dominates(D, at)) continue;
            const Instruction* djcc;
            const Instruction* dcmp;
            if (!dominatorGuard(D, djcc, dcmp)) continue;
            bool guardTaken = false;
            if (!dominatingGuardEdge(D, *djcc, at, guardTaken)) continue;
            if (edgeBoundsSigned(fn, D, *djcc, *dcmp, guardTaken, x, size, b, defIns, defBlk, guards,
                                 phiDepth))
                return true;
        }
    }
    // Through an add that moves x AWAY from the bound: `x = y - k` is at least `lo` where y is
    // at least `lo + k`, and `x = y + k` at most `hi` where y is at most `hi - k`. x then lies
    // between the bound and y, so it cannot wrap, at any op width from `size` up. The
    // unroller's copies index `k - 1 - j` off an IV that only the loop's own test bounds.
    if (const Instruction* d = defInstrOf(defIns, ssaCopyOrigin(fn, x, defIns));
        d && !d->isRdFP() && !d->isRsFP() && (d->op == Op::ADD_RI || d->op == Op::SUB_RI) &&
        d->size >= size && d->imm == signedAt(d->imm, size) &&
        !(d->op == Op::SUB_RI && d->imm == signedMinAt(size))) {
        const int64_t k = d->op == Op::SUB_RI ? -d->imm : d->imm;
        int64_t limit;
        if ((b.upper ? k > 0 : k < 0) && addWithin(b.limit, -k, size, limit) &&
            boundAt(fn, at, d->rs1, size, SignedBound{b.upper, limit}, defIns, defBlk, guards, phiDepth))
            return true;
    }
    if (phiDepth == 0) return false;
    const VReg o = ssaCopyOrigin(fn, x, defIns);
    const Instruction* phi = defInstrOf(defIns, o);
    auto hb = defBlk.find(o);
    CFG_DEBUG_PRINT("SignedBound", " boundAt %s x=v%u origin=v%u def=%s depth=%d\n",
                    blockId(at).c_str(), x.num(), o.num(),
                    phi ? renderInstr(*phi).c_str() : "<none>", phiDepth);
    if (!phi || phi->op != OpRegistry::PHI || hb == defBlk.end()) return false;
    const CFGBlock* H = hb->second;
    if (H->predecessors.size() != phi->callArgs.size()) return false;
    for (size_t i = 0; i < phi->callArgs.size(); ++i)
        if (!boundOnEdge(fn, H->predecessors[i], H, phi->callArgs[i], size, b, defIns, defBlk, guards,
                         phiDepth - 1))
            return false;
    return true;
}

static const int kBoundPhiDepth = 2;

bool provenSignedHeadroom(const Function& fn, const CFGBlock* at, VReg x, uint8_t size, int64_t c,
                          const DefInstrMap& defIns, const DefBlockMap& defBlk,
                          const SignedGuardIndex& guards) {
    if (c <= 0 || size == 0 || size > 8) return false;
    const int64_t smax = size >= 8 ? INT64_MAX : (int64_t(1) << (8 * size - 1)) - 1;
    return boundAt(fn, at, x, size, SignedBound{true, smax - c}, defIns, defBlk, guards, kBoundPhiDepth);
}

bool provenSignedAtLeast(const Function& fn, const CFGBlock* at, VReg x, uint8_t size, int64_t lo,
                         const DefInstrMap& defIns, const DefBlockMap& defBlk,
                         const SignedGuardIndex& guards) {
    if (size == 0 || size > 8) return false;
    return boundAt(fn, at, x, size, SignedBound{false, lo}, defIns, defBlk, guards, kBoundPhiDepth);
}

bool decidedByDominatingGuard(const Function& fn, const CFGBlock* at, const Instruction& cmp,
                              Op jccOp, const DefInstrMap& defIns, bool& taken) {
    if (!decidable(cmp, jccOp)) return false;
    if (selfCompareDecides(fn, cmp, jccOp, defIns, taken)) return true;
    for (const CFGBlock* D = at->idom; D; D = D->idom) {
        const Instruction* djcc;
        const Instruction* dcmp;
        if (!dominatorGuard(D, djcc, dcmp)) continue;
        if (guardDecides(fn, D, *djcc, *dcmp, at, cmp, jccOp, defIns, taken)) return true;
    }
    return false;
}

namespace {

// A condition as sameCondition sees it: two compares match exactly when their keys are
// equal. An operand is its copy origin, or for a materialized constant its value and width
// (sameSsaValue's two ways to be one value), or nothing.
struct ConditionKey {
    uint32_t op;
    uint32_t size;
    int64_t imm;
    uint32_t tag[2];       // 0 no register, 1 a value's origin, 2 a constant
    uint64_t payload[2];   // the origin, or the constant
    uint32_t constSize[2];
    bool operator==(const ConditionKey& o) const {
        return op == o.op && size == o.size && imm == o.imm &&
               tag[0] == o.tag[0] && tag[1] == o.tag[1] &&
               payload[0] == o.payload[0] && payload[1] == o.payload[1] &&
               constSize[0] == o.constSize[0] && constSize[1] == o.constSize[1];
    }
};

struct ConditionKeyHash {
    size_t operator()(const ConditionKey& k) const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&h](uint64_t x) { h ^= x + 0x9e3779b97f4a7c15ULL; h *= 1099511628211ULL; };
        mix(k.op); mix(k.size); mix(static_cast<uint64_t>(k.imm));
        for (int i = 0; i < 2; ++i) { mix(k.tag[i]); mix(k.payload[i]); mix(k.constSize[i]); }
        return static_cast<size_t>(h);
    }
};

ConditionKey conditionKey(const Function& fn, const Instruction& cmp, const DefInstrMap& defIns) {
    ConditionKey k{};
    k.op = static_cast<uint32_t>(cmp.op);
    k.size = cmp.size;
    k.imm = cmp.imm;
    const VReg operands[2] = { cmp.rs1, cmp.rs2 };
    for (int i = 0; i < 2; ++i) {
        const VReg o = compareOperandOrigin(fn, operands[i], cmp.size, defIns);
        if (o == NO_REG) continue;   // tag 0
        const Instruction* d = defInstrOf(defIns, o);
        if (d && d->op == Op::MOV_RI) {
            k.tag[i] = 2;
            k.payload[i] = static_cast<uint64_t>(d->imm);
            k.constSize[i] = d->size;
        } else {
            k.tag[i] = 1;
            k.payload[i] = o.num();
        }
    }
    return k;
}

}  // namespace

std::vector<int8_t> decideGuardTailsByDominators(const Function& fn, const CFG& cfg,
                                                 const DefInstrMap& defIns) {
    std::vector<int8_t> decided(cfg.blocks.size(), -1);
    struct Guard { const CFGBlock* D; const Instruction* jcc; const Instruction* cmp; };
    std::unordered_map<ConditionKey, std::vector<Guard>, ConditionKeyHash> inScope;
    // A GUARD IS IN SCOPE UNDER ITS EDGES ONLY: in the subtree of a dominator child C of D that
    // is D's successor with every other predecessor of C dominated by C (edgeDominates), not in
    // all of D's subtree. Elsewhere -- a diamond's join and everything below it -- neither
    // edge dominates, and guardDecides would refuse it. Scoped to the whole subtree, every
    // repeat of one inlined test stayed in the table past its join, and each block tried them
    // all: 31 ms and growth exponent 1.51 on a generated program of container calls. The
    // table now holds only guards that can decide, innermost first as before.
    // Explicit stack: a chain of diamonds makes the dominator tree as deep as the function.
    struct Frame {
        const CFGBlock* B;
        size_t child;
        const ConditionKey* pushed;      // the parent's guard, put in scope for this subtree
        const Instruction* jcc;          // B's own guard, offered to the children under its edges
        const Instruction* cmp;
        const ConditionKey* key;
    };
    std::vector<Frame> stack;
    for (const auto& root : cfg.blocks) {
        if (!root->reachable || root->idom) continue;
        stack.push_back({ root.get(), 0, nullptr, nullptr, nullptr, nullptr });
        bool entering = true;
        while (!stack.empty()) {
            Frame& f = stack.back();
            if (entering) {
                const CFGBlock* B = f.B;
                // Asked before B's own guard goes in: only STRICT dominators decide B.
                const Instruction* jcc = nullptr;
                const Instruction* cmp = nullptr;
                if (B->irBlock) findGuardTail(B->irBlock, jcc, cmp);
                bool selfTaken = false;
                if (jcc && cmp && decidable(*cmp, jcc->op)
                    && selfCompareDecides(fn, *cmp, jcc->op, defIns, selfTaken)) {
                    decided[B->id] = selfTaken ? 1 : 0;
                } else if (jcc && cmp && decidable(*cmp, jcc->op)) {
                    auto it = inScope.find(conditionKey(fn, *cmp, defIns));
                    if (it != inScope.end()) {
                        for (size_t g = it->second.size(); g-- > 0; ) {
                            const Guard& gd = it->second[g];
                            bool taken = false;
                            if (guardDecides(fn, gd.D, *gd.jcc, *gd.cmp, B, *cmp, jcc->op,
                                             defIns, taken)) {
                                decided[B->id] = taken ? 1 : 0;
                                break;
                            }
                        }
                    }
                }
                const Instruction* djcc;
                const Instruction* dcmp;
                if (dominatorGuard(B, djcc, dcmp)) {
                    // The key lives in the table from here; its list may be empty between
                    // children. unordered_map keys are stable across inserts.
                    f.key = &inScope.try_emplace(conditionKey(fn, *dcmp, defIns)).first->first;
                    f.jcc = djcc;
                    f.cmp = dcmp;
                }
                entering = false;
            }
            if (f.child < f.B->domChildren.size()) {
                const CFGBlock* C = f.B->domChildren[f.child++];
                const ConditionKey* pushed = nullptr;
                if (f.key && (C == f.B->successors[0] || C == f.B->successors[1]) &&
                    edgeDominates(f.B, C, C)) {
                    inScope.find(*f.key)->second.push_back({ f.B, f.jcc, f.cmp });
                    pushed = f.key;
                }
                stack.push_back({ C, 0, pushed, nullptr, nullptr, nullptr });
                entering = true;
                continue;
            }
            // The parent's guard leaves scope with this subtree. Keys are never erased: two
            // frames on the stack can hold one key (a test repeated under its own edge), and
            // the outer frame's pointer must outlive the inner frame.
            if (f.pushed) inScope.find(*f.pushed)->second.pop_back();
            stack.pop_back();
        }
    }
    return decided;
}

void checkGuardTailDecisions(const Function& fn, const CFG& cfg, const DefInstrMap& defIns,
                             const std::vector<int8_t>& decided) {
    for (const auto& bp : cfg.blocks) {
        const CFGBlock* B = bp.get();
        if (!B->reachable) continue;
        const Instruction* jcc = nullptr;
        const Instruction* cmp = nullptr;
        if (B->irBlock) findGuardTail(B->irBlock, jcc, cmp);
        int8_t walk = -1;
        bool taken = false;
        if (jcc && cmp && decidedByDominatingGuard(fn, B, *cmp, jcc->op, defIns, taken))
            walk = taken ? 1 : 0;
        if (walk != decided[B->id])
            throw std::logic_error("checkGuardTailDecisions: block " + std::to_string(B->id) +
                                   " in '" + fn.name.c_str() + "': dominator-tree table says " +
                                   std::to_string(decided[B->id]) + ", the idom walk says " +
                                   std::to_string(walk));
    }
}
